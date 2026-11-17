
import os
import json
import csv
import time
import random

import numpy as np
from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError


# ============================================================
# НАСТРОЙКИ
# ============================================================

GAME_URL = "https://wayou.github.io/t-rex-runner/"

MAX_EPISODES = 1000          # 0 = бесконечно

TRAIN_MODE = True         # Обучение / проверка модели
LOAD_MODEL = True         # Загружать существующую модель
SAVE_MODEL = True         # Сохранять модель

MODEL_FILE = "q_table.json"
STATS_FILE = "training_stats.csv"

SAVE_EVERY = 5

ALPHA = 0.12
GAMMA = 0.95

EPSILON_START = 0.2
EPSILON_MIN = 0.03
EPSILON_DECAY = 0.999

STEP_DELAY = 0.05
DECISION_DISTANCE = 40

STEP_REWARD = 0.01
PASS_REWARD = 20.0
CRASH_PENALTY = -100.0

ACTIONS = 3
# 0 — ничего
# 1 — прыжок
# 2 — приседание

DISTANCE_THRESHOLDS = [5, 8, 11, 14, 18, 24, 32, 40]

q_table = {}


# ============================================================
# МОДЕЛЬ
# ============================================================

def state_key(state):
    return ",".join(map(str, state))


def get_q_values(state):
    key = state_key(state)

    if key not in q_table:
        q_table[key] = np.zeros(ACTIONS, dtype=np.float32)

    return q_table[key]


def load_model():
    global q_table

    if not LOAD_MODEL:
        print("[МОДЕЛЬ] Загрузка отключена.")
        return

    if not os.path.exists(MODEL_FILE):
        print("[МОДЕЛЬ] Файл не найден. Начинаем с нуля.")
        return

    try:
        with open(MODEL_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        q_table = {
            key: np.array(values, dtype=np.float32)
            for key, values in data.items()
            if isinstance(values, list) and len(values) == ACTIONS
        }

        print(f"[МОДЕЛЬ] Загружено состояний: {len(q_table)}")

    except (OSError, ValueError, TypeError) as error:
        print(f"[ОШИБКА] Загрузка модели: {error}")
        q_table = {}


def save_model():
    if not SAVE_MODEL:
        return

    temp_file = MODEL_FILE + ".tmp"

    data = {
        key: values.tolist()
        for key, values in q_table.items()
    }

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(data, file, separators=(",", ":"))

    os.replace(temp_file, MODEL_FILE)

    print(f"[МОДЕЛЬ] Сохранено состояний: {len(q_table)}")


# ============================================================
# СОСТОЯНИЕ ИГРЫ
# ============================================================

def distance_bucket(distance, speed):
    if distance is None:
        return len(DISTANCE_THRESHOLDS)

    frames = max(0, distance) / max(speed, 1)

    for index, threshold in enumerate(DISTANCE_THRESHOLDS):
        if frames <= threshold:
            return index

    return len(DISTANCE_THRESHOLDS)


def obstacle_type(obstacle):
    if obstacle is None:
        return 0

    return {
        "CACTUS_SMALL": 1,
        "CACTUS_LARGE": 2,
        "PTERODACTYL": 3
    }.get(obstacle["type"], 0)


def bird_height(obstacle):
    if obstacle is None or obstacle["type"] != "PTERODACTYL":
        return 0

    if obstacle["y"] >= 90:
        return 1

    if obstacle["y"] >= 70:
        return 2

    return 3


def build_state(info):
    obstacles = info["obstacles"]
    speed = info["speed"]

    first = obstacles[0] if obstacles else None
    distance = first["distance"] if first else None

    speed_level = (
        0 if speed < 7.5
        else 1 if speed < 10.5
        else 2
    )

    dino_height = max(
        0,
        min(7, round((127 - info["dino_y"]) / 10))
    )

    return (
        distance_bucket(distance, speed),
        obstacle_type(first),
        bird_height(first),
        speed_level,
        int(info["jumping"]),
        int(info["ducking"]),
        dino_height
    )


def get_state(page):
    info = page.evaluate("""
    () => {
        const runner = window.Runner?.instance_;

        if (!runner) {
            return {status: "NO_RUNNER"};
        }

        if (runner.crashed) {
            return {
                status: "DEAD",
                score: runner.distanceRan
            };
        }

        if (!runner.playing) {
            return {status: "NOT_PLAYING"};
        }

        const dino = runner.tRex;
        const obstacles = runner.horizon?.obstacles || [];

        if (!window.__qAgentStore) {
            window.__qAgentStore = {
                ids: new WeakMap(),
                nextId: 1
            };
        }

        const store = window.__qAgentStore;

        const detected = obstacles
            .filter(o => !o.remove && o.typeConfig)
            .map(o => {
                if (!store.ids.has(o)) {
                    store.ids.set(o, store.nextId++);
                }

                return {
                    id: store.ids.get(o),
                    type: o.typeConfig.type,
                    x: o.xPos,
                    y: o.yPos,
                    width: o.width,
                    distance: o.xPos - dino.xPos - dino.config.WIDTH
                };
            })
            .filter(o => o.distance + o.width >= 0)
            .sort((a, b) => a.distance - b.distance);

        const first = detected[0] || null;

        return {
            status: "OK",
            speed: runner.currentSpeed,
            score: runner.distanceRan,
            jumping: dino.jumping,
            ducking: dino.ducking,
            dino_y: dino.yPos,
            obstacles: detected,
            obstacle_ids: detected.map(o => o.id),
            nearest_frames: first
                ? Math.max(0, first.distance) / Math.max(runner.currentSpeed, 1)
                : null
        };
    }
    """)

    if info["status"] != "OK":
        return None, info

    return build_state(info), info


# ============================================================
# ВЫБОР ДЕЙСТВИЯ
# ============================================================

def available_actions(info):
    frames = info["nearest_frames"]

    if frames is None or frames > DECISION_DISTANCE:
        return [0]

    obstacle = info["obstacles"][0]

    if obstacle["type"] in ("CACTUS_SMALL", "CACTUS_LARGE"):
        if info["jumping"]:
            return [0]
        return [0, 1]

    if obstacle["type"] == "PTERODACTYL":
        if bird_height(obstacle) in (1, 2):
            return [0, 2]

    return [0]


def choose_action(state, info, epsilon):
    actions = available_actions(info)

    if TRAIN_MODE and random.random() < epsilon:
        return random.choice(actions)

    values = get_q_values(state)

    masked = np.full(ACTIONS, -np.inf, dtype=np.float32)
    masked[actions] = values[actions]

    best_value = np.max(masked)
    best_actions = np.flatnonzero(masked == best_value)

    return int(random.choice(best_actions.tolist()))


# ============================================================
# УПРАВЛЕНИЕ
# ============================================================

def apply_action(page, action, held_action):
    if held_action == 2 and action != 2:
        page.keyboard.up("ArrowDown")

    if action == 1:
        page.keyboard.press("Space")
        return 0

    if action == 2:
        if held_action != 2:
            page.keyboard.down("ArrowDown")
        return 2

    return 0


def release_keys(page):
    for key in ("Space", "ArrowDown"):
        try:
            page.keyboard.up(key)
        except Exception:
            pass


# ============================================================
# Q-LEARNING
# ============================================================

def update_q_table(state, action, reward, next_state=None, terminal=False):
    values = get_q_values(state)

    if terminal:
        target = reward
    else:
        target = reward + GAMMA * np.max(get_q_values(next_state))

    values[action] += ALPHA * (target - values[action])


def calculate_reward(previous_ids, current_ids):
    passed = len(previous_ids - current_ids)
    return STEP_REWARD + passed * PASS_REWARD, passed


# ============================================================
# ЗАПУСК И ПЕРЕЗАПУСК ИГРЫ
# ============================================================

def start_game(page, first_episode):
    release_keys(page)

    if first_episode:
        canvas = page.locator("canvas.runner-canvas")
        canvas.wait_for(state="visible", timeout=15000)
        canvas.click()
        page.keyboard.press("Space")

    else:
        # Перезапуск напрямую через API игры.
        result = page.evaluate("""
        () => {
            const runner = window.Runner?.instance_;

            if (!runner) return "NO_RUNNER";

            if (runner.crashed) {
                runner.restart();
                return "RESTARTED";
            }

            if (!runner.playing && runner.paused) {
                runner.play();
                return "RESUMED";
            }

            if (runner.playing) {
                return "ALREADY_RUNNING";
            }

            return "UNKNOWN_STATE";
        }
        """)

        if result == "NO_RUNNER":
            raise RuntimeError("Игровой объект Runner не найден.")

        if result == "UNKNOWN_STATE":
            raise RuntimeError("Не удалось определить состояние игры.")

    page.wait_for_function("""
        () => {
            const runner = window.Runner?.instance_;
            return runner && runner.playing && !runner.crashed;
        }
    """, timeout=15000)

    time.sleep(0.2)

    state, info = get_state(page)

    if state is None:
        raise RuntimeError(f"Не удалось получить состояние: {info}")

    return state, info


# ============================================================
# СТАТИСТИКА
# ============================================================

def save_statistics(episode, steps, score, reward, epsilon, passed):
    new_file = not os.path.exists(STATS_FILE)

    with open(STATS_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if new_file:
            writer.writerow([
                "Эпизод",
                "Шаги",
                "Очки",
                "Награда",
                "Исследование",
                "Препятствия пройдены"
            ])

        writer.writerow([
            episode,
            steps,
            round(score, 2),
            round(reward, 2),
            round(epsilon, 4),
            passed
        ])


# ============================================================
# ОБУЧЕНИЕ
# ============================================================

def train(page):
    episode = 0
    first_episode = True
    epsilon = EPSILON_START if TRAIN_MODE else 0.0

    while not MAX_EPISODES or episode < MAX_EPISODES:
        episode += 1

        print(f"\\n========== ЭПИЗОД {episode} ==========")

        # Ошибка перезапуска не должна молча завершать обучение.
        try:
            state, info = start_game(page, first_episode)
            first_episode = False

        except (PlaywrightTimeoutError, RuntimeError) as error:
            print(f"[ПЕРЕЗАПУСК] Не удалось начать эпизод: {error}")
            print("[ПЕРЕЗАПУСК] Повторная попытка через 2 секунды.")
            time.sleep(2)
            continue

        previous_ids = set(info["obstacle_ids"])
        held_action = 0

        steps = 0
        total_reward = 0.0
        passed_total = 0

        while True:
            action = choose_action(state, info, epsilon)

            held_action = apply_action(page, action, held_action)
            time.sleep(STEP_DELAY)

            next_state, next_info = get_state(page)
            steps += 1

            # Столкновение завершает только текущий эпизод.
            if next_info["status"] == "DEAD":
                reward = CRASH_PENALTY
                total_reward += reward

                if TRAIN_MODE:
                    update_q_table(
                        state, action, reward, terminal=True
                    )

                score = next_info["score"]
                release_keys(page)
                break

            # Восстановление при временной остановке игры.
            if next_info["status"] == "NOT_PLAYING":
                try:
                    page.evaluate("""
                    () => {
                        const runner = window.Runner?.instance_;
                        if (runner && !runner.crashed && runner.paused) {
                            runner.play();
                        }
                    }
                    """)
                    time.sleep(0.1)
                    next_state, next_info = get_state(page)
                except Exception as error:
                    print(f"[ИГРА] Ошибка восстановления: {error}")
                    continue

            if next_state is None:
                print(f"[ИГРА] Не удалось прочитать состояние: {next_info}")
                continue

            current_ids = set(next_info["obstacle_ids"])

            reward, passed = calculate_reward(
                previous_ids, current_ids
            )

            total_reward += reward
            passed_total += passed

            if TRAIN_MODE:
                update_q_table(
                    state, action, reward, next_state
                )

            state = next_state
            info = next_info
            previous_ids = current_ids

        print(f"Очки: {score:.0f}")
        print(f"Шаги: {steps}")
        print(f"Препятствий пройдено: {passed_total}")
        print(f"Суммарная награда: {total_reward:.2f}")
        print(f"Вероятность исследования: {epsilon:.4f}")
        print(f"Изучено состояний: {len(q_table)}")

        save_statistics(
            episode, steps, score,
            total_reward, epsilon, passed_total
        )

        if TRAIN_MODE:
            epsilon = max(
                EPSILON_MIN,
                epsilon * EPSILON_DECAY
            )

        if episode % SAVE_EVERY == 0:
            save_model()


# ============================================================
# MAIN
# ============================================================

def main():
    load_model()

    browser = None
    page = None

    try:
        with sync_playwright() as p:
            print("[БРАУЗЕР] Открываем игру...")

            browser = p.chromium.launch(
                channel="chrome",
                headless=False,
                args=["--disable-extensions"]
            )

            page = browser.new_page(
                viewport={"width": 800, "height": 600}
            )

            page.goto(
                GAME_URL,
                wait_until="networkidle",
                timeout=60000
            )

            page.wait_for_function("""
                () => window.Runner &&
                      window.Runner.instance_ &&
                      window.Runner.instance_.tRex
            """, timeout=20000)

            time.sleep(1)

            print("[БРАУЗЕР] Игра загружена.")
            print(
                "[РЕЖИМ] " +
                ("Обучение" if TRAIN_MODE else "Проверка модели")
            )

            train(page)

    except KeyboardInterrupt:
        print("\\n[ОСТАНОВКА] Обучение остановлено пользователем.")

    except Exception as error:
        print(f"\\n[ОШИБКА] {type(error).__name__}: {error}")

    finally:
        if page:
            release_keys(page)

        if SAVE_MODEL:
            try:
                save_model()
            except OSError as error:
                print(f"[ОШИБКА] Не удалось сохранить модель: {error}")

        if browser:
            browser.close()

        print("[ЗАВЕРШЕНИЕ] Работа программы окончена.")


if __name__ == "__main__":
    main()
