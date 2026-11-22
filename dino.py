import asyncio
import copy
import gzip
import itertools
import os
import pickle
import random
import sys
import time

import neat
from playwright.async_api import async_playwright

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# --------------------------------------------------------------------------
# Настройки
# --------------------------------------------------------------------------

TRAIN_MODE = False        # True — обучение, False — только показать лучшего
LOAD_MODEL = True       # True — продолжить с neat-checkpoint.pkl
SAVE_MODEL = True        # сохранять чекпоинт и лучший геном
GENERATIONS = 300        # сколько поколений обучить
GAMES = 25                # сколько окон Chrome открыть для обучения
HEADLESS = True         # True — без окон (не видно, но быстрее)
RUN_SECONDS = 2400          # предел одного забега, сек (0 — без предела)
CHECKPOINT_EVERY = 1     # чекпоинт после каждого забега (0 — только в конце поколения)
OBSTACLE_BONUS = 150.0   # премия к fitness за пройденное препятствие
DUCK_BONUS = 1000.0      # премия за птеродактиля, пройденного в приседе
DUCK_REQUIRED_BONUS = 5000.0  # дополнительно за среднего птеродактиля
                              # (y=75), которого нельзя перепрыгнуть
FAIR_COURSES = True      # все геномы поколения играют одну и ту же трассу
SHOW_FINAL = True        # показать лучшего после обучения
FINAL_RUNS = 3           # сколько забегов показать в финале

GAME_URL = "https://wayou.github.io/t-rex-runner/"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "neat_config.txt")
CHECKPOINT_FILE = os.path.join(BASE_DIR, "neat-checkpoint.pkl")
BEST_FILE = os.path.join(BASE_DIR, "best_genome.pkl")

VIEWPORT = {"width": 620, "height": 210}
POLL_SECONDS = 0.2       # как часто Python проверяет состояние забега
RECYCLE_AFTER = 100      # перезагружать страницу каждые N забегов

# --------------------------------------------------------------------------
# Код, который живёт внутри страницы с игрой
# --------------------------------------------------------------------------

READY_JS = (
    "() => !!(window.Runner && window.Runner.instance_"
    " && window.Runner.instance_.tRex && window.Runner.instance_.horizon)"
)

SETUP_JS = r"""
() => {
    const r = window.Runner && window.Runner.instance_;
    if (!r || !r.tRex || !r.horizon) return false;

    // Игра ставит себя на паузу при потере фокуса и при изменении
    // размера окна. Нам это не нужно: забег не должен замирать.
    r.onVisibilityChange = function () {};
    r.adjustDimensions = function () {};
    r.playSound = function () {};            // звук не нужен

    const box = document.getElementById("messageBox");
    if (box) box.style.display = "none";
    r.containerEl.style.width = r.dimensions.WIDTH + "px";
    r.containerEl.style.height = r.dimensions.HEIGHT + "px";
    r.containerEl.style.transform = "";

    // Точные формулы активаций и агрегаций neat-python.
    const clamp = (z, k) => Math.max(-60, Math.min(60, k * z));
    const ACT = {
        tanh: z => Math.tanh(clamp(z, 2.5)),
        sigmoid: z => 1 / (1 + Math.exp(-clamp(z, 5))),
        relu: z => z > 0 ? z : 0,
        identity: z => z,
        abs: z => Math.abs(z),
        sin: z => Math.sin(clamp(z, 5)),
        square: z => z * z,
        cube: z => z * z * z,
    };
    const AGG = {
        sum: v => v.reduce((s, x) => s + x, 0),
        mean: v => v.length ? v.reduce((s, x) => s + x, 0) / v.length : 0,
        max: v => v.length ? Math.max(...v) : 0,
        min: v => v.length ? Math.min(...v) : 0,
    };

    let net = null;
    let label = "";
    let passed = 0;
    let ducked = 0;
    let duckedRequired = 0;
    let frame = 0;
    let nextUpdate = 0;

    // Детерминированный ГПСЧ: все геномы поколения играют одну трассу.
    const nativeRandom = Math.random;
    const mulberry32 = (a) => () => {
        a |= 0; a = a + 0x6D2B79F5 | 0;
        let t = Math.imul(a ^ a >>> 15, 1 | a);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };

    const distance = () => {
        const raw = r.distanceRan || 0;
        return r.distanceMeter.getActualDistance(Math.ceil(raw));
    };

    // 12 сенсоров; порядок совпадает с num_inputs в neat_config.txt.
    // Сенсор 6 — приседание. Прыжок виден по высоте (сенсор 10) и
    // по сенсору 11, поэтому старые геномы не меняют поведение.
    const sense = () => {
        const t = r.tRex;
        const obs = r.horizon.obstacles;
        const ahead = [];
        for (const o of obs) {
            if (o.xPos + o.width >= t.xPos) ahead.push(o);
            if (ahead.length === 2) break;
        }
        const a = ahead[0] || null;
        const b = ahead[1] || null;
        const type = a ? a.typeConfig.type : "";
        return [
            a ? Math.min(1, Math.max(0, (a.xPos - t.xPos) / 400)) : 1,
            a ? Math.min(1, a.width / 100) : 0,
            a ? Math.min(1, a.yPos / 150) : 0,
            a ? Math.min(1, a.typeConfig.height / 60) : 0,
            type === "CACTUS_SMALL" ? 1 : 0,
            t.ducking ? 1 : 0,
            type === "PTERODACTYL" ? 1 : 0,
            b ? Math.min(1, Math.max(0, (b.xPos - t.xPos) / 400)) : 1,
            a ? Math.min(1, a.gap / 400) : 1,
            Math.min(1, Math.max(0, (t.groundYPos - t.yPos) / 100)),
            t.jumping ? 1 : 0,
            Math.min(1, r.currentSpeed / 13),
        ];
    };

    // Решение принимает только сеть: максимум из трёх выходов.
    const decide = () => {
        const xs = sense();
        const values = {};
        net.inputs.forEach((id, i) => { values[id] = xs[i]; });
        for (const n of net.nodes) {
            const sums = n.links.map(([src, w]) => (values[src] || 0) * w);
            values[n.id] = ACT[n.act](n.bias + n.resp * AGG[n.agg](sums));
        }
        const out = net.outputs.map(id => values[id] || 0);
        // Как и раньше: выход 0 — прыжок, 1 — присесть, 2 — бежать.
        const action = out[0] >= out[1] && out[0] >= out[2] ? 1
            : (out[1] >= out[2] ? 2 : 0);

        const t = r.tRex;
        if (action === 1) {
            if (!t.jumping && !t.ducking) t.startJump(r.currentSpeed);
        } else if (action === 2) {
            if (!t.jumping && !t.ducking) t.setDuck(true);
        } else if (t.ducking) {
            t.setDuck(false);
        }
    };

    const track = () => {
        const t = r.tRex;
        for (const o of r.horizon.obstacles) {
            // Запоминаем присед, пока птеродактиль ещё пересекается с
            // динозавром. Встать безопасно можно раньше, чем снаряд
            // полностью уедет за левый край, поэтому проверка только
            // в момент __passed пропускала настоящие нырки.
            if (o.typeConfig.type === "PTERODACTYL" && t.ducking &&
                o.xPos < t.xPos + t.config.WIDTH &&
                o.xPos + o.width > t.xPos) {
                o.__ducked = true;
                // Средний птеродактиль (yPos=75) нельзя перепрыгнуть:
                // его проходит только присед. Низкий (yPos=100) наоборот
                // надо перепрыгивать, присед от него не спасает.
                if (Math.abs(o.yPos - 75) <= 5) o.__duckRequired = true;
            }
            if (!o.__passed && o.xPos + o.width < t.xPos) {
                o.__passed = true;
                passed++;
                if (o.__ducked) {
                    ducked++;
                    if (o.__duckRequired) duckedRequired++;
                }
            }
        }
    };

    // Игра рассчитана на 60 обновлений в секунду: скорость растёт за кадр,
    // а не за секунду. На 144/170 Гц она бы ускорялась. Поэтому пропускаем
    // лишние кадры экрана, но не трогаем физику и реальное время.
    const FRAME_MS = 1000 / 60;
    const originalUpdate = r.update;
    r.update = function () {
        const now = performance.now();
        if (nextUpdate && now + 0.5 < nextUpdate) {
            r.updatePending = false;
            r.scheduleNextUpdate();
            return;
        }
        if (!nextUpdate || now - nextUpdate > 200) nextUpdate = now;
        nextUpdate += FRAME_MS;

        if (net) decide();
        originalUpdate.call(this);
        track();
        if (frame++ % 10 === 0) {
            document.title = label + " · " + Math.round(distance()) +
                " · " + passed;
        }
    };

    const reset = () => {
        r.stop();
        r.playing = true;
        r.crashed = false;
        r.paused = false;
        r.activated = true;
        r.playingIntro = false;
        r.tRex.playingIntro = false;
        r.runningTime = 0;
        r.distanceRan = 0;
        r.invertTimer = 0;
        r.invertTrigger = false;
        r.gameOverPanel = null;
        r.setSpeed(r.config.SPEED);
        r.currentSpeed = r.config.SPEED;
        r.time = performance.now();
        r.distanceMeter.reset(0);
        r.horizon.reset();
        // Horizon.reset() не чистит историю типов: без этого новый
        // забег начинается с «хвостом» предыдущего и трассы геномов
        // внутри поколения перестают быть одинаковыми.
        r.horizon.obstacleHistory = [];
        r.tRex.reset();
        r.tRex.xPos = r.tRex.config.START_X_POS;
        r.tRex.yPos = r.tRex.groundYPos;
        r.containerEl.classList.remove("crashed");
        r.containerEl.style.webkitAnimation = "";
        r.invert(true);
        r.clearCanvas();
        passed = 0;
        ducked = 0;
        duckedRequired = 0;
        frame = 0;
        nextUpdate = 0;
        document.title = label + " · 0 · 0";
        r.update();
    };

    window.__start = function (data) {
        net = data.net;
        label = data.label || "";
        for (const n of net.nodes) {
            if (!ACT[n.act] || !AGG[n.agg]) {
                throw new Error("неизвестная активация/агрегация: " +
                    n.act + "/" + n.agg);
            }
        }
        Math.random = (data.seed === null || data.seed === undefined)
            ? nativeRandom : mulberry32(data.seed >>> 0);
        reset();
        return true;
    };

    window.__stop = function () { r.stop(); };
    window.__stats = function () {
        return {
            crashed: !!r.crashed,
            distance: distance(),
            raw: r.distanceRan || 0,
            passed: passed,
            ducked: ducked,
            ducked_required: duckedRequired,
            speed: r.currentSpeed,
        };
    };
    return true;
}
"""

START_JS = "(data) => window.__start(data)"
STOP_JS = "() => window.__stop()"
STATS_JS = "() => window.__stats()"

# --------------------------------------------------------------------------
# Геном NEAT -> описание сети для страницы
# --------------------------------------------------------------------------

def genome_to_net(genome, config):
    network = neat.nn.FeedForwardNetwork.create(genome, config)
    return {
        "inputs": [int(k) for k in network.input_nodes],
        "outputs": [int(k) for k in network.output_nodes],
        "nodes": [
            {
                "id": int(node),
                "act": act.__name__.replace("_activation", ""),
                "agg": agg.__name__.replace("_aggregation", ""),
                "bias": float(bias),
                "resp": float(response),
                "links": [[int(src), float(weight)] for src, weight in links],
            }
            for node, act, agg, bias, response, links in network.node_evals
        ],
    }


# --------------------------------------------------------------------------
# Браузеры
# --------------------------------------------------------------------------

BASE_ARGS = [
    "--mute-audio",
    "--disable-extensions",
    "--disable-infobars",
    "--no-first-run",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
    "--disable-features=CalculateNativeWinOcclusion",
]


def chrome_args(index=0, demo=False):
    args = list(BASE_ARGS)
    if demo:
        args += ["--window-size=860,440", "--window-position=80,60"]
    elif not HEADLESS:
        args += [
            "--window-size=636,300",
            f"--window-position={30 + index * 42},{24 + index * 30}",
        ]
    return args


async def open_game(playwright, index=0, demo=False):
    browser = await playwright.chromium.launch(
        channel="chrome",
        headless=False if demo else HEADLESS,
        args=chrome_args(index, demo),
    )
    viewport = {"width": 820, "height": 360} if demo else VIEWPORT
    page = await browser.new_page(viewport=viewport)
    await page.goto(GAME_URL, wait_until="domcontentloaded")
    await page.wait_for_function(READY_JS, timeout=30000)
    if not await page.evaluate(SETUP_JS):
        raise RuntimeError("игра не загрузилась")
    return browser, page


class Worker:
    """Одно окно Chrome, которое последовательно прогоняет геномы."""

    def __init__(self, index, playwright):
        self.index = index
        self.playwright = playwright
        self.browser = None
        self.page = None
        self.episodes = 0
        self.on_page = 0

    async def ensure(self):
        if (self.browser is not None and self.browser.is_connected()
                and self.page is not None and not self.page.is_closed()):
            return self.page
        await self.close()
        self.browser, self.page = await open_game(
            self.playwright, self.index
        )
        self.on_page = 0
        return self.page

    async def close(self):
        if self.browser is not None:
            try:
                await self.browser.close()
            except Exception:
                pass
        self.browser = None
        self.page = None

    async def play(self, net, label, seconds, seed=None):
        """Один забег в реальном времени. При сбое окно пересоздаётся."""
        last_error = None
        for _ in range(2):
            try:
                page = await self.ensure()
                await page.evaluate(
                    START_JS, {"net": net, "label": label, "seed": seed}
                )
                deadline = time.monotonic() + seconds if seconds else None
                while True:
                    await asyncio.sleep(POLL_SECONDS)
                    stats = await page.evaluate(STATS_JS)
                    if stats["crashed"]:
                        break
                    if deadline is not None and time.monotonic() >= deadline:
                        await page.evaluate(STOP_JS)
                        stats = await page.evaluate(STATS_JS)
                        break
                self.episodes += 1
                self.on_page += 1
                if self.on_page >= RECYCLE_AFTER:
                    self.page = None
                    try:
                        await page.close()
                    except Exception:
                        pass
                return stats
            except Exception as error:
                last_error = error
                await self.close()
        raise RuntimeError(f"окно {self.index}: {last_error}")


# --------------------------------------------------------------------------
# Оценка поколения
# --------------------------------------------------------------------------

async def evaluate(config, workers, genomes, generation, on_finish=None):
    total = len(genomes)
    done = sum(1 for _, genome in genomes if genome.fitness is not None)
    if done:
        print(
            f"  Поколение {generation + 1}: уже оценено {done}/{total}, "
            "продолжаю с неоценённых.",
            flush=True,
        )

    course_seed = None
    if FAIR_COURSES:
        course_seed = (generation * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF

    queue = asyncio.Queue()
    for item in genomes:
        if item[1].fitness is None:
            queue.put_nowait(item)

    async def drain(worker):
        nonlocal done
        while True:
            try:
                gid, genome = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                net = genome_to_net(genome, config)
                stats = await worker.play(
                    net, f"#{gid}", RUN_SECONDS, course_seed
                )
                ducked = int(stats.get("ducked", 0))
                ducked_required = int(stats.get("ducked_required", 0))
                genome.fitness = float(
                    stats["raw"] + OBSTACLE_BONUS * stats["passed"]
                    + DUCK_BONUS * ducked
                    + DUCK_REQUIRED_BONUS * ducked_required
                )
                genome.passed = int(stats["passed"])
                genome.ducked = ducked
                genome.ducked_required = ducked_required
                # steps — это ровно счётчик из правого верхнего угла игры.
                # Имя не должно совпадать с методом genome.distance() в NEAT.
                genome.steps = float(stats["distance"])
                done += 1
                print(
                    f"  [Поколение {generation + 1}] {done}/{total} | "
                    f"геном #{gid:<4} | шаги {stats['distance']:>8.0f} | "
                    f"препятствий {stats['passed']:>4} | "
                    f"нырков {ducked:>4} (обяз. {ducked_required:>3}) | "
                    f"fitness {genome.fitness:>10.0f}",
                    flush=True,
                )
            except Exception as error:
                genome.fitness = 0.0
                genome.ducked = 0
                genome.ducked_required = 0
                done += 1
                print(
                    f"  [Поколение {generation + 1}] {done}/{total} | "
                    f"геном #{gid} сбой: {error}",
                    flush=True,
                )
            if on_finish is not None:
                on_finish(genome, done, total)

    await asyncio.gather(*(drain(worker) for worker in workers))


# --------------------------------------------------------------------------
# Сохранение и загрузка
# --------------------------------------------------------------------------

def load_best():
    if not os.path.exists(BEST_FILE):
        return None
    try:
        with open(BEST_FILE, "rb") as handle:
            return pickle.load(handle)
    except Exception as error:
        print(f"Не удалось прочитать {os.path.basename(BEST_FILE)}: {error}")
        return None


def save_best(genome):
    temp = BEST_FILE + ".tmp"
    try:
        with open(temp, "wb") as handle:
            pickle.dump(genome, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temp, BEST_FILE)
        print(
            f"  Сохранён лучший геном: {os.path.basename(BEST_FILE)} "
            f"(fitness {float(getattr(genome, 'fitness', 0) or 0):.0f}, "
            f"шаги {float(getattr(genome, 'steps', 0) or 0):.0f}, "
            f"нырков {int(getattr(genome, 'ducked', 0) or 0)}, "
            f"обязательных {int(getattr(genome, 'ducked_required', 0) or 0)})",
            flush=True,
        )
    except Exception as error:
        print(f"  Не удалось сохранить лучший геном: {error}", flush=True)
    finally:
        if os.path.exists(temp):
            try:
                os.remove(temp)
            except OSError:
                pass


def save_checkpoint(population, generation):
    temp = CHECKPOINT_FILE + ".tmp"
    # itertools.count не кладём в файл: на Python 3.14 это перестанет
    # поддерживаться. При загрузке счётчик всё равно восстановит
    # sync_node_indexer().
    node_indexer = getattr(
        population.config.genome_config, "node_indexer", None
    )
    population.config.genome_config.node_indexer = None
    try:
        with gzip.open(temp, "wb", compresslevel=5) as handle:
            pickle.dump(
                (generation, population.config, population.population,
                 population.species, random.getstate()),
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        os.replace(temp, CHECKPOINT_FILE)
        print(f"  Сохранён чекпоинт, поколение {generation + 1}", flush=True)
    except Exception as error:
        print(f"  Не удалось сохранить чекпоинт: {error}", flush=True)
    finally:
        population.config.genome_config.node_indexer = node_indexer
        if os.path.exists(temp):
            try:
                os.remove(temp)
            except OSError:
                pass


def build_config():
    if not os.path.exists(CONFIG_FILE):
        raise FileNotFoundError(f"нет файла настроек {CONFIG_FILE}")
    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        CONFIG_FILE,
    )


# --------------------------------------------------------------------------
# Обучение
# --------------------------------------------------------------------------

def sync_node_indexer(population):
    """Не даёт новым скрытым узлам совпасть с уже существующими ID.

    После restore_checkpoint у нового конфига node_indexer пустой, а в
    популяции уже есть узлы с большими номерами. Без синхронизации
    mutate_add_node может упасть на assert.
    """
    max_node = max(
        (max(genome.nodes, default=-1)
         for genome in population.population.values()),
        default=-1,
    )
    start = max(population.config.genome_config.num_outputs, max_node + 1)
    population.config.genome_config.node_indexer = itertools.count(start)


def genome_signature(genome):
    """Структура генома без fitness — для поиска дубликатов."""
    return (
        tuple(sorted(
            (key, round(node.bias, 6), round(node.response, 6),
             node.activation, node.aggregation)
            for key, node in genome.nodes.items()
        )),
        tuple(sorted(
            (key, round(conn.weight, 6), conn.enabled)
            for key, conn in genome.connections.items()
        )),
    )


def inject_best(population, best):
    """Возвращает рекордный геном в популяцию (глобальный элитизм)."""
    if best is None or best.fitness is None:
        return False
    signature = genome_signature(best)
    if any(
        genome_signature(genome) == signature
        for genome in population.population.values()
    ):
        return False

    clone = copy.deepcopy(best)
    try:
        clone.key = next(population.reproduction.genome_indexer)
    except Exception:
        clone.key = max(population.population, default=0) + 1

    if population.population:
        # Убираем худшего по fitness, а не геном с максимальным ключом:
        # max(key) удалял случайного нового потомка, а слабейший оставался.
        def rank(genome):
            # Известный плохой геном хуже неизвестного потомка.
            if genome.fitness is None:
                return (1, 0.0)
            return (0, genome.fitness)

        victim = min(
            population.population,
            key=lambda key: rank(population.population[key]),
        )
        population.population.pop(victim, None)
    population.population[clone.key] = clone
    return True


def next_generation(population, best=None):
    """Создаёт новое поколение так же, как population.run в neat-python."""
    generation = population.generation
    sync_node_indexer(population)
    try:
        population.population = population.reproduction.reproduce(
            population.config,
            population.species,
            population.config.pop_size,
            generation,
        )
        if not population.species.species:
            print("  Все виды вымерли; создаю популяцию заново.")
            population.population = population.reproduction.create_new(
                population.config.genome_type,
                population.config.genome_config,
                population.config.pop_size,
            )
    except RuntimeError as error:
        print(f"  Слишком много видов ({error}); создаю популяцию заново.")
        population.species.species.clear()
        population.population = population.reproduction.create_new(
            population.config.genome_type,
            population.config.genome_config,
            population.config.pop_size,
        )
    if inject_best(population, best):
        print("  Рекордный геном возвращён в популяцию.", flush=True)
    sync_node_indexer(population)
    population.species.speciate(
        population.config, population.population, generation
    )
    population.generation = generation + 1
    # Элитные геномы переходят в новое поколение с прошлым fitness.
    # Сбрасываем оценки, чтобы чекпоинт можно было продолжить корректно.
    for genome in population.population.values():
        genome.fitness = None
        genome.passed = 0
        genome.ducked = 0
        genome.ducked_required = 0
        genome.steps = 0.0
    ancestors = getattr(population.reproduction, "ancestors", None)
    if ancestors is not None:
        ancestors.clear()


async def train(playwright):
    config = build_config()
    if LOAD_MODEL and os.path.exists(CHECKPOINT_FILE):
        population = neat.Checkpointer.restore_checkpoint(
            CHECKPOINT_FILE, config
        )
        print(f"Продолжаю с поколения {population.generation + 1}.")
    else:
        population = neat.Population(config)
        print("Создана новая популяция.")
        if SAVE_MODEL:
            save_checkpoint(population, population.generation)

    best = None
    best_score = 0.0
    if LOAD_MODEL:
        loaded = load_best()
        if loaded is not None and loaded.fitness is not None:
            best = loaded
            best_score = float(loaded.fitness)
            print(f"Прошлый рекорд: {best_score:.0f}.")

    workers = [Worker(i, playwright) for i in range(GAMES)]
    print(f"Открываю окон Chrome: {GAMES}.")
    if RUN_SECONDS:
        print(f"Предел одного забега: {RUN_SECONDS} с.")
    else:
        print("Предел забега отключён: если динозавр не разобьётся, "
              "поколение не закончится.")
    if FAIR_COURSES:
        print("Все геномы поколения играют одну и ту же трассу.")
    try:
        await asyncio.gather(*(worker.ensure() for worker in workers))
        total = len(population.population)
        print("Все окна готовы. Играем в реальном времени.")
        print(f"В поколении {total} забегов. "
              f"Прогресс виден как [Поколение 1] 1/{total}.")

        while population.generation < GENERATIONS:
            generation = population.generation
            started = time.perf_counter()
            print(
                f"\n=== Поколение {generation + 1}/{GENERATIONS} ===",
                flush=True,
            )

            def on_finish(genome, done, total):
                nonlocal best, best_score
                if genome.fitness > best_score:
                    best_score = float(genome.fitness)
                    best = copy.deepcopy(genome)
                    if SAVE_MODEL:
                        save_best(best)
                if (SAVE_MODEL and CHECKPOINT_EVERY > 0
                        and done % CHECKPOINT_EVERY == 0):
                    save_checkpoint(population, generation)

            await evaluate(
                config, workers, list(population.population.items()),
                generation, on_finish,
            )

            leader = max(
                population.population.values(), key=lambda g: g.fitness
            )
            mean = sum(
                g.fitness for g in population.population.values()
            ) / len(population.population)
            if leader.fitness > best_score:
                best_score = float(leader.fitness)
                best = copy.deepcopy(leader)
                if SAVE_MODEL:
                    save_best(best)

            elapsed = (time.perf_counter() - started) / 60.0
            print(
                f"Итог поколения {generation + 1}: "
                f"лучший {leader.fitness:.0f} "
                f"(шаги {getattr(leader, 'steps', 0):.0f}, "
                f"препятствий {getattr(leader, 'passed', 0)}, "
                f"нырков {getattr(leader, 'ducked', 0)}, "
                f"обязательных {getattr(leader, 'ducked_required', 0)}) | "
                f"средний {mean:.0f} | рекорд {best_score:.0f} | "
                f"{elapsed:.1f} мин",
                flush=True,
            )

            if generation + 1 >= GENERATIONS:
                break
            next_generation(population, best)
            if SAVE_MODEL:
                save_checkpoint(population, population.generation)

        if SAVE_MODEL:
            save_checkpoint(population, population.generation)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("\nОбучение остановлено.")
        if SAVE_MODEL:
            save_checkpoint(population, population.generation)
        raise
    finally:
        await asyncio.gather(*(worker.close() for worker in workers))
    return best


# --------------------------------------------------------------------------
# Показ лучшего в реальном времени
# --------------------------------------------------------------------------

async def watch(playwright, genome, config, runs):
    if genome is None:
        return
    net = genome_to_net(genome, config)
    record = float(getattr(genome, "fitness", 0) or 0)
    steps = float(getattr(genome, "steps", 0) or 0)
    obstacles = int(getattr(genome, "passed", 0) or 0)
    ducked = int(getattr(genome, "ducked", 0) or 0)
    ducked_required = int(getattr(genome, "ducked_required", 0) or 0)
    print(f"Лучший геном: fitness {record:.0f}, шаги {steps:.0f}, "
          f"препятствий {obstacles}, нырков {ducked} "
          f"(обязательных {ducked_required}).")
    browser, page = await open_game(playwright, demo=True)
    print(f"Показ лучшего динозавра: забегов {runs}. "
          "Закройте окно или нажмите Ctrl+C, чтобы остановить.")
    try:
        for run in range(1, runs + 1):
            await page.evaluate(
                START_JS, {"net": net, "label": f"Лучший · забег {run}"}
            )
            while True:
                await asyncio.sleep(POLL_SECONDS)
                stats = await page.evaluate(STATS_JS)
                if stats["crashed"]:
                    break
            print(
                f"  Забег {run}: шаги {stats['distance']:.0f}, "
                f"препятствий {stats['passed']}, "
                f"нырков {stats.get('ducked', 0)} "
                f"(обязательных {stats.get('ducked_required', 0)})",
                flush=True,
            )
            await asyncio.sleep(1.0)
    except Exception as error:
        print(f"Показ остановлен: {error}")
    finally:
        try:
            await browser.close()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Точка входа
# --------------------------------------------------------------------------

async def run(playwright):
    if not TRAIN_MODE:
        genome = load_best()
        if genome is None:
            print(f"Нет файла {os.path.basename(BEST_FILE)}.")
            print("Сначала запустите обучение (TRAIN_MODE = True).")
            return
        await watch(playwright, genome, build_config(), FINAL_RUNS)
        return

    try:
        best = await train(playwright)
    except (KeyboardInterrupt, asyncio.CancelledError):
        best = None
    if best is None:
        best = load_best()

    if SHOW_FINAL and best is not None:
        print("\nПоказываю лучшего динозавра.")
        await watch(playwright, best, build_config(), FINAL_RUNS)


async def main_async():
    async with async_playwright() as playwright:
        await run(playwright)


def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nПрервано.")


if __name__ == "__main__":
    main()
