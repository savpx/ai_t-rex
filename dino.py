"""DQN-агент для Chrome Dino (T-Rex Runner).

Управление идёт напрямую через объекты игры (startJump / setDuck / setSpeedDrop),
а не через нажатия клавиш. Шаг синхронизирован с кадром, поэтому решение
принимается без джиттера, а столкновение не проскакивает между опросами.

Схема принятия решения:

1. Сеть DQN оценивает три действия по состоянию игры.
2. Маска прогоняет каждое действие через копию физики игры (гравитация,
   DROP_VELOCITY, speedDrop, коллизионные боксы) и оставляет варианты с
   максимальным временем жизни.

Маска не играет вместо сети: пока впереди чисто, доступны все три действия и
сеть сама учится таймингу. Маска лишь не даёт погибнуть из-за случайного
исследовательского выбора — именно это делает обучение быстрым, а игру
стабильной.
"""

import csv
import math
import os
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from playwright.sync_api import sync_playwright

# ============================================================
# НАСТРОЙКИ
# ============================================================

GAME_URL = "https://wayou.github.io/t-rex-runner/"

# --- Режим ---
# Проверить модель:      TRAIN_MODE = False, LOAD_MODEL = True,  SAVE_MODEL = любой
# Продолжить обучение:   TRAIN_MODE = True,  LOAD_MODEL = True,  SAVE_MODEL = True
# Обучить с нуля:        TRAIN_MODE = True,  LOAD_MODEL = False, SAVE_MODEL = True
TRAIN_MODE = False  # 1
LOAD_MODEL = True  # 2
SAVE_MODEL = False  # 3

MODEL_FILE = "dino_model.pth"
BEST_MODEL_FILE = "best_model.pth"
TRAIN_STATS = "training_stats.csv"
EVAL_STATS = "eval_stats.csv"

MAX_EPISODES = 0  # 0 = без ограничения
MAX_STEPS = 20000  # предохранитель на эпизод

SAVE_EVERY = 5
EVAL_EVERY = 10
EVAL_EPISODES = 2
HEADLESS = False

# --- Обучение ---
LEARNING_RATE = 5e-4
GAMMA = 0.99
TAU = 0.005  # мягкое обновление target-сети

BATCH_SIZE = 64
MEMORY_SIZE = 50_000
WARMUP = 1000

EPSILON_START = 0.30
EPSILON_MIN = 0.02
EPSILON_DECAY = 0.9995  # за шаг обучения

# --- Награды ---
STEP_REWARD = 0.5
OBSTACLE_REWARD = 5.0
CRASH_PENALTY = -100.0

# --- Прогноз безопасности ---
HORIZON = 150  # кадров: хватает на прыжок, посадку и следующее препятствие
LANDING_PAD = 2  # кадров после посадки; затем решение снова за сетью

# --- Константы игры (Runner.config / Trex.config / Obstacle.types) ---
ACCELERATION = 0.001
GRAVITY = 0.6
JUMP_VELOCITY = 10.0  # старт: -(10 + speed / 10)
DROP_VELOCITY = -5.0
MIN_JUMP_HEIGHT = 30.0  # Trex.MIN_JUMP_HEIGHT
MAX_JUMP_Y = 30.0  # Trex.MAX_JUMP_HEIGHT (абсолютный y)
SPEED_DROP_COEFFICIENT = 3.0
MAX_SPEED = 13.0

DINO_WIDTH = 44
DINO_WIDTH_DUCK = 59
DINO_HEIGHT = 47

DINO_BOXES = {
    "run": ((22, 0, 17, 16), (1, 18, 30, 9), (10, 35, 14, 8),
            (1, 24, 29, 5), (5, 30, 21, 4), (9, 34, 15, 4)),
    "duck": ((1, 18, 55, 25),),
}

OBSTACLE_TYPES = {
    "CACTUS_SMALL": dict(width=17, height=35,
                         boxes=((0, 7, 5, 27), (4, 0, 6, 34), (10, 4, 7, 14))),
    "CACTUS_LARGE": dict(width=25, height=50,
                         boxes=((0, 12, 7, 38), (8, 0, 7, 49), (13, 10, 10, 38))),
    "PTERODACTYL": dict(width=46, height=40,
                        boxes=((15, 15, 16, 5), (18, 21, 24, 6), (2, 14, 4, 3),
                               (6, 10, 4, 7), (10, 8, 6, 9))),
}

ACT_RUN, ACT_JUMP, ACT_DUCK = 0, 1, 2
ACTIONS = 3
FEATURES = 12

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# JS-МОСТ
# ============================================================

JS_INSTALL = """
() => {
    const r = window.Runner?.instance_;
    if (!r || !r.tRex) return false;

    const ids = new WeakMap();
    let nextId = 1;

    const read = () => {
        const dino = r.tRex;
        const list = [];
        for (const o of (r.horizon?.obstacles || [])) {
            if (o.remove || !o.typeConfig) continue;
            if (o.xPos + o.width < dino.xPos) continue;
            if (!ids.has(o)) ids.set(o, nextId++);
            list.push({
                id: ids.get(o),
                type: o.typeConfig.type,
                top: o.yPos,
                height: o.typeConfig.height,
                width: o.width,
                offset: o.speedOffset || 0,
                dist: o.xPos - dino.xPos
            });
        }
        list.sort((a, b) => a.dist - b.dist);
        return {
            crashed: r.crashed,
            score: Math.round(r.distanceRan),
            speed: r.currentSpeed,
            ground: dino.groundYPos,
            y: dino.yPos,
            vy: dino.jumpVelocity,
            jumping: dino.jumping,
            ducking: dino.ducking,
            obstacles: list.slice(0, 3),
            ids: list.map(o => o.id)
        };
    };

    // Повторяет обработку клавиш Runner.onKeyDown / onKeyUp.
    // setSpeedDrop вызывается только на переходе: повторный вызов каждый кадр
    // сбрасывает jumpVelocity в 1 и подвешивает динозавра в воздухе.
    const apply = (action) => {
        const dino = r.tRex;
        if (action === 1) {
            if (!dino.jumping) {
                if (dino.ducking) dino.setDuck(false);  // встать и прыгнуть
                dino.startJump(r.currentSpeed);
            }
        } else if (action === 2) {
            if (dino.jumping) {
                if (!dino.speedDrop) dino.setSpeedDrop();
            } else {
                dino.setDuck(true);
            }
        } else {
            dino.speedDrop = false;
            if (dino.ducking) dino.setDuck(false);
        }
    };

    window.__dino = {
        read,
        reset: () => {
            if (r.raqId) { cancelAnimationFrame(r.raqId); r.raqId = 0; }
            r.activated = true;
            r.restart();
            r.tRex.jumpCount = 2;                     // отключает intro-анимацию
            r.runningTime = r.config.CLEAR_TIME + 1;  // препятствия с первого кадра
            return read();
        },
        step: (action) => new Promise(resolve => {
            apply(action);
            requestAnimationFrame(() => resolve(read()));
        })
    };
    return true;
}
"""


class Game:
    """Один round-trip протокола на кадр."""

    def __init__(self, page):
        self.page = page

    def reset(self):
        return self.page.evaluate("() => window.__dino.reset()")

    def step(self, action):
        return self.page.evaluate("(a) => window.__dino.step(a)", action)


# ============================================================
# ФИЗИКА (копия index.js)
# ============================================================

def js_round(value):
    """Math.round из JS: -10.5 -> -10."""
    return math.floor(value + 0.5)


def overlaps(ax, ay, aw, ah, bx, by, bw, bh):
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def obstacle_boxes(obstacle):
    """Боксы препятствия с учётом склейки кактусов (size > 1)."""
    boxes = [list(box) for box in OBSTACLE_TYPES[obstacle["type"]]["boxes"]]
    base = OBSTACLE_TYPES[obstacle["type"]]["width"]

    if len(boxes) == 3 and obstacle["width"] > base:
        boxes[1][2] = obstacle["width"] - boxes[0][2] - boxes[2][2]
        boxes[2][0] = obstacle["width"] - boxes[2][2]

    return boxes


def hits(dino, obstacle):
    """Точная проверка столкновения (checkForCollision из index.js)."""
    if obstacle["dist"] + obstacle["width"] < 0:
        return False

    ox, oy = obstacle["dist"] + 1, obstacle["top"] + 1
    ow, oh = obstacle["width"] - 2, obstacle["height"] - 2

    dx, dy = 1, dino["y"] + 1
    dw = (DINO_WIDTH_DUCK if dino["ducking"] else DINO_WIDTH) - 2
    dh = DINO_HEIGHT - 2

    if not overlaps(dx, dy, dw, dh, ox, oy, ow, oh):
        return False

    for tx, ty, tw, th in DINO_BOXES["duck" if dino["ducking"] else "run"]:
        for bx, by, bw, bh in obstacle_boxes(obstacle):
            if overlaps(dx + tx, dy + ty, tw, th, ox + bx, oy + by, bw, bh):
                return True

    return False


def apply_action(dino, action):
    """Эффект действия за один кадр (как в JS-мосте)."""
    if action == ACT_JUMP:
        if dino["jumping"]:
            return
        dino["ducking"] = False
        dino["jumping"] = True
        dino["vy"] = -(JUMP_VELOCITY + dino["speed"] / 10.0)
        dino["reached"] = False
        dino["speed_drop"] = False
    elif action == ACT_DUCK:
        if dino["jumping"]:
            if not dino["speed_drop"]:
                dino["speed_drop"] = True
                dino["vy"] = 1.0
        else:
            dino["ducking"] = True
    else:
        dino["speed_drop"] = False
        dino["ducking"] = False


def update_jump(dino):
    """Trex.updateJump."""
    if not dino["jumping"]:
        return

    factor = SPEED_DROP_COEFFICIENT if dino["speed_drop"] else 1.0
    dino["y"] += js_round(dino["vy"] * factor)
    dino["vy"] += GRAVITY

    if dino["y"] < dino["ground"] - MIN_JUMP_HEIGHT or dino["speed_drop"]:
        dino["reached"] = True

    # endJump(): после минимальной высоты падение не медленнее DROP_VELOCITY
    if (dino["reached"] or dino["speed_drop"]) and dino["y"] < MAX_JUMP_Y:
        if dino["vy"] < DROP_VELOCITY:
            dino["vy"] = DROP_VELOCITY

    if dino["y"] >= dino["ground"]:
        dino["y"] = dino["ground"]
        dino["vy"] = 0.0
        dino["jumping"] = False
        dino["reached"] = False
        # speedDrop, доживший до земли, превращается в приседание
        if dino["speed_drop"]:
            dino["speed_drop"] = False
            dino["ducking"] = True


def scroll_step(speed, obstacle):
    """Пикселей за кадр: у птиц скорость смещена на случайный speedOffset ±0.8."""
    offset = obstacle.get("offset", 0.0) if isinstance(obstacle, dict) else 0.0
    return max(1.0, float(math.floor(speed + offset)))


def lifespan(action, info, horizon=HORIZON):
    """Сколько кадров проживёт динозавр, если сейчас сделать action.

    Летим по физике без решений и смотрим столкновения. После приземления
    проверка длится ещё LANDING_PAD кадров: если и там чисто, прыжок
    считается отработавшим, и следующий выбор снова делает сеть.
    """
    dino = {
        "y": info["y"], "vy": info["vy"],
        "jumping": info["jumping"], "ducking": info["ducking"],
        "reached": False, "speed_drop": False,
        "speed": info["speed"], "ground": info["ground"],
    }

    obstacles = [dict(o) for o in info["obstacles"]]
    apply_action(dino, action)
    landed_at = None

    for frame in range(horizon):
        update_jump(dino)

        for obstacle in obstacles:
            obstacle["dist"] -= scroll_step(dino["speed"], obstacle)

        obstacles = [o for o in obstacles if o["dist"] + o["width"] >= 0]

        if not obstacles:
            return horizon

        # игра проверяет столкновение только с ближайшим препятствием
        if hits(dino, obstacles[0]):
            return frame

        if not dino["jumping"]:
            landed_at = frame if landed_at is None else landed_at
            if frame > landed_at + LANDING_PAD:
                return horizon  # прыжок отработал, дальше решает сеть

        dino["speed"] = min(MAX_SPEED, dino["speed"] + ACCELERATION)

    return horizon


def available_actions(info):
    """Маска: действия с максимальным временем жизни по прогнозу.

    - Путь свободен — все три действия равны, выбор полностью за сетью.
    - Препятствие близко — остаются только реально спасающие действия.
    - Позиция безнадёжна — остаются самые долгие варианты, чтобы сеть не
      выбирала заведомо более раннюю смерть.

    DUCK в воздухе включает speedDrop и обрушивает прыжок: это нужно только
    против птицы, поэтому в остальных случаях в воздухе не предлагается.
    """
    if info["crashed"]:
        return (ACT_RUN,)

    actions = [ACT_RUN]

    if not info["jumping"] or is_bird(info["obstacles"][:1]):
        actions.append(ACT_DUCK)

    if not info["jumping"]:
        actions.append(ACT_JUMP)

    scores = {action: lifespan(action, info) for action in actions}
    best = max(scores.values())

    return tuple(action for action in actions if scores[action] == best)


def is_bird(obstacles):
    return bool(obstacles) and obstacles[0]["type"] == "PTERODACTYL"


def action_mask(actions):
    mask = np.zeros(ACTIONS, dtype=np.bool_)
    mask[list(actions)] = True
    return mask


# ============================================================
# СОСТОЯНИЕ
# ============================================================

def frames_to(obstacle, info):
    if not obstacle:
        return 1.0
    step = scroll_step(info["speed"], obstacle)
    return min(1.0, max(obstacle["dist"], 0) / step / HORIZON)


def encode(info):
    obstacles = info["obstacles"]
    first = obstacles[0] if obstacles else None
    second = obstacles[1] if len(obstacles) > 1 else None

    return np.array([
        info["speed"] / MAX_SPEED,
        frames_to(first, info),
        float(first is not None and first["type"] == "CACTUS_SMALL"),
        float(first is not None and first["type"] == "CACTUS_LARGE"),
        float(first is not None and first["type"] == "PTERODACTYL"),
        (first["top"] / 150.0) if first else 0.0,
        (first["width"] / 76.0) if first else 0.0,
        frames_to(second, info),
        float(info["jumping"]),
        float(info["ducking"]),
        min(1.0, max(0.0, (info["ground"] - info["y"]) / 90.0)),
        max(-1.0, min(1.0, info["vy"] / 12.0)),
    ], dtype=np.float32)


# ============================================================
# НЕЙРОСЕТЬ
# ============================================================

class DQN(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURES, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, ACTIONS),
        )

    def forward(self, state):
        return self.net(state)


class Agent:
    """Double DQN с маской действий и мягким обновлением target-сети."""

    def __init__(self, training):
        self.training = training
        self.online = DQN().to(DEVICE)
        self.target = DQN().to(DEVICE)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=LEARNING_RATE)
        self.memory = deque(maxlen=MEMORY_SIZE)

        self.epsilon = EPSILON_START
        self.episode = 0
        self.step = 0
        self.best = 0.0

    # ---------- выбор действия ----------

    def act(self, state, actions):
        if self.training and random.random() < self.epsilon:
            return random.choice(actions)

        with torch.no_grad():
            values = self.online(torch.as_tensor(state, device=DEVICE))

        masked = torch.full((ACTIONS,), -torch.inf, device=DEVICE)
        masked[list(actions)] = values[list(actions)]
        return int(masked.argmax())

    # ---------- обучение ----------

    def remember(self, state, action, reward, next_state, done, mask):
        self.memory.append((state, action, reward, next_state, done, mask))

    def learn(self):
        if len(self.memory) < max(BATCH_SIZE, WARMUP):
            return None

        states, actions, rewards, next_states, dones, masks = zip(
            *random.sample(self.memory, BATCH_SIZE)
        )

        def tensor(values, dtype):
            return torch.as_tensor(np.asarray(values), dtype=dtype, device=DEVICE)

        states = tensor(states, torch.float32)
        actions = tensor(actions, torch.long).unsqueeze(1)
        rewards = tensor(rewards, torch.float32)
        next_states = tensor(next_states, torch.float32)
        dones = tensor(dones, torch.float32)
        masks = tensor(masks, torch.bool)

        current_q = self.online(states).gather(1, actions).squeeze(1)

        with torch.no_grad():
            online_next = self.online(next_states).masked_fill(~masks, -1e9)
            best_next = online_next.argmax(dim=1, keepdim=True)
            next_q = self.target(next_states).gather(1, best_next).squeeze(1)
            expected_q = rewards + GAMMA * (1.0 - dones) * next_q

        loss = F.smooth_l1_loss(current_q, expected_q)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()

        with torch.no_grad():
            for target, online in zip(self.target.parameters(), self.online.parameters()):
                target.lerp_(online, TAU)

        self.step += 1
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

        return loss.item()

    # ---------- чекпоинты ----------

    def save(self, path):
        tmp = path + ".tmp"
        torch.save({
            "model": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "episode": self.episode,
            "step": self.step,
            "features": FEATURES,
        }, tmp)
        os.replace(tmp, path)

    def load(self, path):
        if not os.path.exists(path):
            return False

        try:
            checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
        except Exception as error:
            raise RuntimeError(f"Не удалось прочитать {path}: {error}") from error

        if checkpoint.get("features") != FEATURES:
            raise RuntimeError(
                f"{path} несовместим с текущим состоянием "
                f"({checkpoint.get('features')} != {FEATURES}). Удали файл."
            )

        self.online.load_state_dict(checkpoint["model"])
        self.target.load_state_dict(checkpoint["target"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = float(checkpoint["epsilon"])
        self.episode = int(checkpoint["episode"])
        self.step = int(checkpoint["step"])
        return True


# ============================================================
# ЭПИЗОД
# ============================================================

def run_episode(game, agent, learn):
    info = game.reset()
    state = encode(info)
    mask = available_actions(info)
    known = set(info["ids"])

    total_reward = 0.0
    passed = 0
    steps = 0
    losses = []
    started = time.time()

    while steps < MAX_STEPS:
        action = agent.act(state, mask)
        info = game.step(action)
        steps += 1

        if info["crashed"]:
            total_reward += CRASH_PENALTY

            if learn:
                agent.remember(
                    state, action, CRASH_PENALTY,
                    np.zeros(FEATURES, dtype=np.float32), True,
                    action_mask((ACT_RUN,)),
                )
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
            break

        current = set(info["ids"])
        crossed = len(known - current)
        passed += crossed

        reward = STEP_REWARD + OBSTACLE_REWARD * crossed
        total_reward += reward

        next_state = encode(info)
        next_mask = available_actions(info)

        if learn:
            agent.remember(
                state, action, reward, next_state, False,
                action_mask(next_mask),
            )
            loss = agent.learn()
            if loss is not None:
                losses.append(loss)

        state, mask, known = next_state, next_mask, current

    return {
        "score": info["score"],
        "steps": steps,
        "reward": total_reward,
        "passed": passed,
        "epsilon": agent.epsilon,
        "loss": float(np.mean(losses)) if losses else 0.0,
        "seconds": round(time.time() - started, 1),
        "finished": not info["crashed"],
    }


# ============================================================
# СТАТИСТИКА
# ============================================================

STATS_HEADER = [
    "episode", "steps", "score", "reward",
    "passed", "epsilon", "loss", "seconds", "finished",
]


def write_stats(path, episode, result):
    fresh = True

    if os.path.exists(path) and os.path.getsize(path):
        with open(path, encoding="utf-8") as file:
            header = file.readline().strip().lstrip("\ufeff").split(",")
        fresh = header != STATS_HEADER

    with open(path, "w" if fresh else "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if fresh:
            writer.writerow(STATS_HEADER)
        writer.writerow([
            episode,
            result["steps"],
            result["score"],
            round(result["reward"], 2),
            result["passed"],
            round(result["epsilon"], 4),
            round(result["loss"], 6),
            result["seconds"],
            int(result["finished"]),
        ])


def log_episode(title, episode, result):
    print(
        f"[{title}] эпизод {episode}: "
        f"очки {result['score']}, шаги {result['steps']}, "
        f"препятствий {result['passed']}, "
        f"награда {result['reward']:.1f}, "
        f"epsilon {result['epsilon']:.3f}, "
        f"ошибка {result['loss']:.5f}, "
        f"{result['seconds']} c"
    )


# ============================================================
# ЦИКЛЫ
# ============================================================

def evaluate(game, agent, episodes=1):
    scores = []

    for _ in range(episodes):
        result = run_episode(game, agent, learn=False)
        agent.episode += 1
        scores.append(result["score"])
        write_stats(EVAL_STATS, agent.episode, result)
        log_episode("ПРОВЕРКА", agent.episode, result)

    return float(np.mean(scores))


def train(game, agent):
    while not MAX_EPISODES or agent.episode < MAX_EPISODES:
        result = run_episode(game, agent, learn=True)
        agent.episode += 1

        write_stats(TRAIN_STATS, agent.episode, result)
        log_episode("ОБУЧЕНИЕ", agent.episode, result)

        if agent.episode % SAVE_EVERY == 0 and SAVE_MODEL:
            agent.save(MODEL_FILE)
            print(f"[МОДЕЛЬ] сохранена: {MODEL_FILE}")

        if agent.episode % EVAL_EVERY == 0:
            average = evaluate(game, agent, EVAL_EPISODES)

            if average > agent.best:
                agent.best = average
                if SAVE_MODEL:
                    agent.save(BEST_MODEL_FILE)
                print(f"[МОДЕЛЬ] лучший результат {average:.0f} -> {BEST_MODEL_FILE}")


def evaluate_forever(game, agent):
    while True:
        evaluate(game, agent, 1)


# ============================================================
# БРАУЗЕР
# ============================================================

LAUNCH_ARGS = [
    "--disable-extensions",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
]


def open_page(playwright):
    print("[БРАУЗЕР] открываем игру...")

    options = {"headless": HEADLESS, "args": LAUNCH_ARGS}

    try:
        browser = playwright.chromium.launch(channel="chrome", **options)
    except Exception:
        browser = playwright.chromium.launch(**options)

    page = browser.new_page(viewport={"width": 800, "height": 600})
    page.goto(GAME_URL, wait_until="networkidle", timeout=60000)
    page.wait_for_function("() => window.Runner?.instance_?.tRex", timeout=20000)

    if not page.evaluate(JS_INSTALL):
        raise RuntimeError("Не удалось подключиться к объекту Runner.")

    print("[БРАУЗЕР] игра готова.")
    return browser, page


# ============================================================
# MAIN
# ============================================================

def main():
    print(f"[УСТРОЙСТВО] {DEVICE}")

    agent = Agent(training=TRAIN_MODE)

    if LOAD_MODEL:
        path = MODEL_FILE
        if not TRAIN_MODE and os.path.exists(BEST_MODEL_FILE):
            path = BEST_MODEL_FILE

        if agent.load(path):
            print(f"[МОДЕЛЬ] загружена: {path} (эпизодов {agent.episode})")
        elif TRAIN_MODE:
            print("[МОДЕЛЬ] файла нет — обучение с нуля.")
        else:
            print("[МОДЕЛЬ] файла нет — агент будет играть почти случайно.")
    elif not TRAIN_MODE:
        print("[МОДЕЛЬ] загрузка отключена — агент будет играть почти случайно.")

    browser = None

    try:
        with sync_playwright() as playwright:
            browser, page = open_page(playwright)
            game = Game(page)
            print(f"[РЕЖИМ] {'обучение' if TRAIN_MODE else 'проверка модели'}")

            if TRAIN_MODE:
                train(game, agent)
            else:
                evaluate_forever(game, agent)

    except KeyboardInterrupt:
        print("\n[ОСТАНОВКА] прервано пользователем.")

    except Exception as error:
        print(f"\n[ОШИБКА] {type(error).__name__}: {error}")

    finally:
        if TRAIN_MODE and SAVE_MODEL:
            try:
                agent.save(MODEL_FILE)
                print(f"[МОДЕЛЬ] сохранена: {MODEL_FILE}")
            except Exception as error:
                print(f"[ОШИБКА] сохранение: {error}")

        if browser:
            browser.close()

        print("[ЗАВЕРШЕНИЕ] работа окончена.")


if __name__ == "__main__":
    main()
