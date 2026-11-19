import argparse
import asyncio
import copy
import gzip
import os
import pickle
import random
import sys
import time
from itertools import count

import neat
import neat.nn
from playwright.async_api import async_playwright

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# --------------------------------------------------------------------------
# Настройки
# --------------------------------------------------------------------------

GAME_URL = "https://wayou.github.io/t-rex-runner/"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "neat_config.txt")
CHECKPOINT_FILE = os.path.join(BASE_DIR, "neat-checkpoint.pkl")
BEST_FILE = os.path.join(BASE_DIR, "best_genome.pkl")

TRAIN_MODE = False         # True - обучение, False - только показать лучшего
LOAD_MODEL = True          # продолжать с сохранения, если файл есть
SAVE_MODEL = False          # сохранять чекпоинт и лучший геном

GENERATIONS = 100         # сколько поколений считать
GAMES =  15              # сколько браузеров Chrome работают параллельно
HEADLESS = True            # True - браузеры обучения не видны
MAX_STEPS = 10000000          # предел кадров на один забег (защита от вечного бега)
OBSTACLE_BONUS = 150.0     # премия за каждое пройденное препятствие


DISTANCE_COEFFICIENT = 0.025
EPISODE_TIMEOUT = 100000.0    # страховка: сколько ждать один забег, секунд


CHUNK_FRAMES = 250_000        # кадров за один вызов браузера
CHUNK_TIMEOUT = 120.0         # страховка на одну порцию, секунд
PAGE_RECYCLE_EPISODES = 1000  # пересоздавать страницу каждые N забегов (0 - выкл.)


DEMO_RUNS = 5              # сколько забегов показать в режиме демонстрации
DEMO_MAX_STEPS = 500000      # предел кадров на один забег (~100 с при 60 fps)

SHOW_EVERY = 0             # показывать рекордсмена раз в N поколений
SHOW_RUNS = 1              # сколько забегов показывать за один показ
SHOW_TIMEOUT = 1000000.0       # страховка на один показ, секунд

SHOW_FINAL = False          # True - показать лучшего динозавра в конце
FINAL_RUNS = 2             # сколько забегов показать в итоге


DRAW_WHILE_TRAINING = False

# --------------------------------------------------------------------------
# Код, который внедряется в страницу с игрой
# --------------------------------------------------------------------------

# Готовность игры: ждём, пока страница создаст объект Runner.
READY_JS = (
    "() => !!(window.Runner && window.Runner.instance_"
    " && window.Runner.instance_.tRex && window.Runner.instance_.horizon)"
)

# Подготовка страницы: помощники, сенсоры, сброс, исполнение сети.
SETUP_JS = r"""
(opts) => {
    const runner = window.Runner && window.Runner.instance_;
    if (!runner || !runner.tRex || !runner.horizon) {
        return "NO_RUNNER";
    }

    // --- Отключаем собственную петлю игры, чтобы шагать вручную. ---
    // Настоящий rAF сохраняем: он нужен показу в реальном времени.
    if (opts.killLoop) {
        window.__realRAF = window.requestAnimationFrame.bind(window);
        runner.stop();                              // отменяет pending rAF
        window.requestAnimationFrame = function () { return 0; };
        runner.scheduleNextUpdate = function () {};
    }

    // --- Замораживаем часы: дельта времени задаём сами. ---
    // Настоящие часы сохраняем отдельно: они нужны показу, чтобы шаг
    // физики совпадал с реальным временем на любом мониторе.
    window.__realNow = performance.now.bind(performance);
    if (opts.freezeClock) {
        window.__clock = 0;
        const frozen = function () { return window.__clock; };
        try {
            Object.defineProperty(performance, "now", {
                value: frozen, configurable: true, writable: true
            });
        } catch (e) {
            performance.now = frozen;
        }
    }

    // --- Отрисовку можно выключить: физика от неё не зависит. ---
    if (opts.stubDrawing) {
        const ctx = runner.canvasCtx;
        ["drawImage", "clearRect", "fillRect", "fill", "beginPath", "moveTo",
         "lineTo", "stroke", "save", "restore", "translate", "scale",
         "fillText", "arc", "closePath", "rect", "setTransform"
        ].forEach(function (name) { ctx[name] = function () {}; });
    }

    // --- Звук в обучении не нужен. ---
    // Каждый playSound создаёт AudioBufferSourceNode в графе WebAudio;
    // на длинных забегах это лишняя нативная память и работа.
    if (opts.muteSound) {
        runner.playSound = function () {};
    }

    runner.config.CLEAR_TIME = opts.clearTime || 500;

    // --- Активации и агрегации: точные копии neat-python 2.0. ---
    const clampZ = function (z, k) { return Math.max(-60.0, Math.min(60.0, k * z)); };
    const rel = function (x) { return Math.min(1, Math.max(0, x)); };
    window.__act = {
        tanh: function (z) { return Math.tanh(clampZ(z, 2.5)); },
        sigmoid: function (z) { return 1.0 / (1.0 + Math.exp(-clampZ(z, 5.0))); },
        relu: function (z) { return z > 0.0 ? z : 0.0; },
        clamped: function (z) { return Math.max(-1.0, Math.min(1.0, z)); },
        identity: function (z) { return z; },
        gauss: function (z) {
            const t = Math.max(-3.4, Math.min(3.4, z));
            return Math.exp(-5.0 * t * t);
        },
        sin: function (z) { return Math.sin(clampZ(z, 5.0)); },
        abs: function (z) { return Math.abs(z); },
        hat: function (z) { return Math.max(0.0, 1 - Math.abs(z)); },
        square: function (z) { return z * z; },
        cube: function (z) { return z * z * z; },
        lelu: function (z) { return z > 0.0 ? z : 0.005 * z; },
        elu: function (z) { return z > 0.0 ? z : Math.exp(z) - 1; },
        selu: function (z) { return z > 0.0 ? 1.0507009873554805 * z : 1.7580993408473766 * (Math.exp(z) - 1); },
        softplus: function (z) { return 0.2 * Math.log(1 + Math.exp(clampZ(z, 5.0))); },
        inv: function (z) { return z === 0 ? 0.0 : 1.0 / z; },
        log: function (z) { return Math.log(Math.max(1e-7, z)); },
        exp: function (z) { return Math.exp(Math.max(-60.0, Math.min(60.0, z))); }
    };
    window.__agg = {
        sum: function (v) { let s = 0.0; for (let i = 0; i < v.length; i++) s += v[i]; return s; },
        mean: function (v) {
            if (!v.length) return 0.0;
            let s = 0.0; for (let i = 0; i < v.length; i++) s += v[i];
            return s / v.length;
        },
        max: function (v) { return v.length ? Math.max.apply(null, v) : 0.0; },
        min: function (v) { return v.length ? Math.min.apply(null, v) : 0.0; },
        product: function (v) {
            let p = 1.0; for (let i = 0; i < v.length; i++) p *= v[i]; return p;
        },
        maxabs: function (v) {
            if (!v.length) return 0.0;
            let best = v[0];
            for (let i = 1; i < v.length; i++) {
                if (Math.abs(v[i]) > Math.abs(best)) best = v[i];
            }
            return best;
        },
        median: function (v) {
            if (!v.length) return 0.0;
            const s = v.slice().sort(function (a, b) { return a - b; });
            const m = Math.floor(s.length / 2);
            return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
        }
    };

    // --- Сеть приходит из Python как список нейронов в топологическом порядке. ---
    // Горячий цикл не должен каждый кадр искать агрегацию по имени и
    // создавать массивы: коды и функции готовим один раз на установке сети.
    const AGG_SUM = 0, AGG_MEAN = 1, AGG_MAX = 2, AGG_MIN = 3;
    const AGG_KIND = { sum: AGG_SUM, mean: AGG_MEAN, max: AGG_MAX, min: AGG_MIN };
    window.__net = null;
    window.__values = {};
    window.__senseBuf = [];
    window.__outBuf = [];
    window.__installNet = function (net) {
        const nodes = net.nodes;
        for (let n = 0; n < nodes.length; n++) {
            const node = nodes[n];
            node.kind = AGG_KIND[node.agg];
            if (node.kind === undefined) node.kind = -1;   // редкая агрегация
            node.fn = window.__act[node.act];
        }
        window.__senseBuf = new Array(net.inputs.length);
        window.__outBuf = new Array(net.outputs.length);
        // Старые значения не нужны: каждый кадр сеть пересчитывает всё
        // заново. Без сброса объект копил бы id узлов всех прошлых сетей.
        window.__values = {};
        window.__net = net;
        return true;
    };
    window.__activate = function (xs) {
        const net = window.__net;
        if (!net) return [0.0, 0.0, 0.0];
        const values = window.__values;
        const inputs = net.inputs;
        for (let i = 0; i < inputs.length; i++) values[inputs[i]] = xs[i];
        const nodes = net.nodes;
        for (let n = 0; n < nodes.length; n++) {
            const node = nodes[n];
            const links = node.links;
            const len = links.length;
            let s = 0.0;
            if (node.kind === AGG_SUM) {
                for (let i = 0; i < len; i++) {
                    s += (values[links[i][0]] || 0.0) * links[i][1];
                }
            } else if (node.kind === AGG_MEAN) {
                if (len) {
                    for (let i = 0; i < len; i++) {
                        s += (values[links[i][0]] || 0.0) * links[i][1];
                    }
                    s /= len;
                }
            } else if (node.kind === AGG_MAX) {
                if (len) {
                    s = -Infinity;
                    for (let i = 0; i < len; i++) {
                        const v = (values[links[i][0]] || 0.0) * links[i][1];
                        if (v > s) s = v;
                    }
                }
            } else if (node.kind === AGG_MIN) {
                if (len) {
                    s = Infinity;
                    for (let i = 0; i < len; i++) {
                        const v = (values[links[i][0]] || 0.0) * links[i][1];
                        if (v < s) s = v;
                    }
                }
            } else {
                // product / maxabs / median в конфиге не используются,
                // но старый путь оставляем для совместимости.
                const ins = new Array(len);
                for (let i = 0; i < len; i++) {
                    ins[i] = (values[links[i][0]] || 0.0) * links[i][1];
                }
                s = window.__agg[node.agg](ins);
            }
            values[node.id] = node.fn(node.bias + node.resp * s);
        }
        const outs = net.outputs;
        const res = window.__outBuf;
        for (let i = 0; i < outs.length; i++) res[i] = values[outs[i]];
        return res;
    };

    // --- 12 сенсоров. Порядок совпадает с num_inputs в neat_config.txt. ---
    // В массиве препятствий первым может лежать уже пройденное, поэтому
    // ищем именно ближайшее препятствие впереди динозавра.
    window.__ahead = function () {
        const r = window.Runner.instance_;
        const obs = r.horizon.obstacles;
        const dinoX = r.tRex.xPos;
        const found = [];
        for (let i = 0; i < obs.length; i++) {
            if (obs[i].xPos + obs[i].width >= dinoX) found.push(obs[i]);
            if (found.length === 2) break;
        }
        return found;
    };

    window.__sense = function () {
        const r = window.Runner.instance_;
        const t = r.tRex;
        // Один проход по препятствиям без промежуточных массивов:
        // ищем ближайшие два, которые ещё не остались позади.
        const obs = r.horizon.obstacles;
        const dinoX = t.xPos;
        let a = null;
        let b = null;
        for (let i = 0; i < obs.length; i++) {
            const o = obs[i];
            if (o.xPos + o.width >= dinoX) {
                if (a === null) {
                    a = o;
                } else {
                    b = o;
                    break;
                }
            }
        }
        const type = a ? a.typeConfig.type : "";
        // Буфер переиспользуется: на 10 млн кадров это миллионы
        // сэкономленных массивов и меньше работы сборщику мусора.
        const buf = window.__senseBuf;
        buf[0] = a ? rel((a.xPos - t.xPos) / 400) : 1;            // 1 дистанция до препятствия
        buf[1] = a ? Math.min(1, a.width / 100) : 0;              // 2 ширина
        buf[2] = a ? Math.min(1, a.yPos / 150) : 0;               // 3 высота препятствия
        buf[3] = a ? Math.min(1, a.typeConfig.height / 60) : 0;   // 4 габарит
        buf[4] = type === "CACTUS_SMALL" ? 1 : 0;                 // 5 кактус малый
        buf[5] = type === "CACTUS_LARGE" ? 1 : 0;                 // 6 кактус большой
        buf[6] = type === "PTERODACTYL" ? 1 : 0;                  // 7 птеродактиль
        buf[7] = b ? rel((b.xPos - t.xPos) / 400) : 1;            // 8 дистанция до второго
        buf[8] = a ? Math.min(1, a.gap / 400) : 1;                // 9 зазор после первого
        buf[9] = rel((t.groundYPos - t.yPos) / 100);              // 10 высота прыжка
        buf[10] = t.jumping ? 1 : 0;                              // 11 в прыжке
        buf[11] = Math.min(1, r.currentSpeed / 13);               // 12 скорость игры
        return buf;
    };

    // --- Решение сети превращаем в нажатие. ---
    window.__applyAction = function () {
        const r = window.Runner.instance_;
        const t = r.tRex;
        const out = window.__activate(window.__sense());
        let action = 0;
        if (out[0] >= out[1] && out[0] >= out[2]) action = 1;
        else if (out[1] >= out[2]) action = 2;

        if (action === 1) {
            if (!t.jumping && !t.ducking) t.startJump(r.currentSpeed);
        } else if (action === 2) {
            if (!t.jumping && !t.ducking) t.setDuck(true);
        } else if (t.ducking) {
            t.setDuck(false);
        }
    };

    // --- Дистанция в тех же единицах, что и счётчик на экране. ---
    // r.distanceRan - это сырые "пиксели" игры. DistanceMeter переводит их
    // в видимый счёт коэффициентом COEFFICIENT (0.025), поэтому 53991
    // пикселей - это 1350 на табло. Показываем именно видимое значение.
    window.__realDistance = function () {
        const r = window.Runner.instance_;
        if (!r) return 0;
        const meter = r.distanceMeter;
        const raw = r.distanceRan || 0;
        if (meter && meter.getActualDistance) {
            return meter.getActualDistance(Math.ceil(raw));
        }
        return raw;
    };

    // --- Счёт пройденных препятствий: метим каждый объект один раз. ---
    // Считаем, что препятствие пройдено, когда его правый край оказался
    // левее динозавра. Вызывается и до, и после шага физики, поэтому
    // объект успевает быть помечен до удаления из массива.
    window.__passed = 0;
    window.__track = function () {
        const r = window.Runner.instance_;
        const obs = r.horizon.obstacles;
        const dinoX = r.tRex.xPos;
        for (let i = 0; i < obs.length; i++) {
            const o = obs[i];
            if (o.__passed) continue;
            if (o.xPos + o.width < dinoX) {
                o.__passed = true;
                window.__passed++;
            }
        }
    };

    // --- Полный сброс забега без перезагрузки страницы. ---
    window.__reset = function () {
        const r = window.Runner.instance_;
        r.stop();
        r.playing = true;
        r.crashed = false;
        r.paused = false;
        r.activated = true;
        r.playingIntro = false;
        r.tRex.playingIntro = false;
        r.runningTime = 0;
        r.distanceRan = 0;
        // Штатный путь: setSpeed выставляет и currentSpeed, и msPerFrame.
        if (r.setSpeed) r.setSpeed(r.config.SPEED);
        r.currentSpeed = r.config.SPEED;
        r.time = 0;
        r.invertTimer = 0;
        r.invertTrigger = false;
        r.gameOverPanel = null;
        r.invert(true);
        r.containerEl.classList.remove("crashed");
        r.containerEl.style.webkitAnimation = "";
        r.distanceMeter.reset(0);
        r.horizon.reset();
        r.tRex.reset();
        // Без intro-анимации динозавр остаётся в x = 0, а yPos после
        // crash указывает в воздух - оба значения ставим явно, иначе
        // показ выглядит так, будто динозавр висит над землёй.
        r.tRex.xPos = r.tRex.config.START_X_POS;
        r.tRex.yPos = r.tRex.groundYPos;
        r.clearCanvas();
        window.__clock = 0;
        window.__passed = 0;
        return true;
    };

    window.__advance = function (dt) {
        window.__track();               // до шага физики
        window.__clock += dt;
        window.Runner.instance_.update();
        window.__track();               // и после него
    };

    // --- Забег порциями. ---
    // Обучение устанавливает сеть один раз, а кадры гоняет порциями:
    // страница не блокируется на миллионы кадров подряд, и между
    // вызовами браузер успевает собрать мусор.
    window.__label = "";
    window.__startEpisode = function (net, label) {
        window.__installNet(net);
        window.__label = label || "";
        window.__reset();
        return true;
    };
    window.__runFrames = function (maxFrames) {
        const r = window.Runner.instance_;
        const dt = 1000 / 60;
        const applyAction = window.__applyAction;
        const advance = window.__advance;
        let frames = 0;
        for (let i = 0; i < maxFrames; i++) {
            applyAction();
            advance(dt);
            frames++;
            if (r.crashed) break;
        }
        const distance = window.__realDistance();
        document.title = (window.__label || "") + ": " +
            Math.round(distance) + " / " + window.__passed;
        return {
            frames: frames,
            crashed: !!r.crashed,
            distance: distance,          // в единицах табло
            rawDistance: r.distanceRan,  // в пикселях игры (для fitness)
            passed: window.__passed,
            speed: r.currentSpeed
        };
    };

    return "OK";
}
"""

# Один забег целиком внутри браузера (отладочный/совместимый путь).
RUN_EPISODE_JS = r"""
(args) => {
    window.__startEpisode(args.net, args.label);
    return window.__runFrames(args.maxFrames);
}
"""

# Рабочий путь обучения: старт забега, затем порции кадров.
START_EPISODE_JS = r"""
(args) => window.__startEpisode(args.net, args.label)
"""

RUN_CHUNK_JS = r"""
(maxFrames) => window.__runFrames(maxFrames)
"""


EXPAND_JS = r"""
() => {
    const r = window.Runner.instance_;
    r.containerEl.style.width = r.dimensions.WIDTH + "px";
    r.containerEl.style.height = r.dimensions.HEIGHT + "px";
    r.containerEl.style.transform = "";
    return { width: r.dimensions.WIDTH, height: r.dimensions.HEIGHT };
}
"""


DEMO_START_JS = r"""
(args) => {
    const net = args.net;
    const dt = 1000 / 60;               // тот же шаг, что при обучении
    const raf = window.__realRAF || window.requestAnimationFrame.bind(window);
    window.__installNet(net);

    const box = document.getElementById("messageBox");
    if (box) box.style.display = "none";

    const r = window.Runner.instance_;
    r.containerEl.style.width = r.dimensions.WIDTH + "px";
    r.containerEl.style.height = r.dimensions.HEIGHT + "px";
    if (r.setArcadeMode) r.setArcadeMode();

    window.__demoRuns = 0;
    window.__demoBest = 0;
    window.__demoLast = 0;
    window.__demoLastPassed = 0;
    window.__demoDone = false;
    window.__demoStop = false;

    let runIndex = 0;
    let frames = 0;

    const finishRun = function () {
        const shown = window.__realDistance();
        window.__demoRuns = runIndex + 1;
        window.__demoLast = shown;
        window.__demoLastPassed = window.__passed;
        if (shown > window.__demoBest) window.__demoBest = shown;
    };

    // Привязка к настоящему времени. На мониторе 120/144 Гц requestAnimationFrame
    // вызывается чаще 60 раз в секунду, и фиксированный шаг на каждый вызов
    // разгонял бы игру. Поэтому физика догоняет реальное время: за один
    // кадр экрана проходим столько шагов 1/60 c, сколько реально прошло.
    const realNow = window.__realNow || function () { return Date.now(); };
    let last = realNow();
    let carry = 0;

    const step = function () {
        if (window.__demoStop) {
            window.__demoDone = true;
            return;
        }
        const rr = window.Runner.instance_;

        if (rr.crashed || frames >= args.maxFrames) {
            finishRun();
            runIndex++;
            if (runIndex >= args.runs) {
                window.__demoDone = true;   // всё показали
                return;
            }
            frames = 0;
            last = realNow();
            carry = 0;
            window.__reset();               // сразу новый забег
            raf(step);
            return;
        }

        const now = realNow();
        carry += Math.min(now - last, 100);  // защита от скачков после сна
        last = now;

        // Обычно 1 шаг за кадр; при 120 Гц - 0 или 1, при просадках - больше.
        while (carry >= dt) {
            window.__applyAction();
            window.__advance(dt);
            frames++;
            carry -= dt;
            if (window.Runner.instance_.crashed || frames >= args.maxFrames) break;
        }
        raf(step);
    };

    window.__reset();
    raf(step);

    return { started: true };
}
"""

DEMO_STATS_JS = r"""
() => {
    const r = window.Runner.instance_;
    return {
        runs: window.__demoRuns || 0,
        best: window.__demoBest || 0,
        last: window.__demoLast || 0,
        lastPassed: window.__demoLastPassed || 0,
        distance: window.__realDistance(),
        passed: window.__passed || 0,
        speed: r.currentSpeed,
        done: !!window.__demoDone,
        crashed: !!r.crashed
    };
}
"""

# --------------------------------------------------------------------------
# Перенос генома в браузер
# --------------------------------------------------------------------------

LAUNCH_ARGS = [
    "--mute-audio",
    "--disable-extensions",
    "--disable-infobars",
    "--no-first-run",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
    "--disable-background-timer-throttling",
    "--disable-features=CalculateNativeWinOcclusion",
]

VIEWPORT = {"width": 560, "height": 260}


def genome_to_net(genome: "neat.DefaultGenome", config: "neat.Config") -> dict:
    """Собирает описание сети для браузера (нейроны уже в нужном порядке)."""
    network = neat.nn.FeedForwardNetwork.create(genome, config)
    nodes = []
    for node_id, activation, aggregation, bias, response, links in network.node_evals:
        nodes.append({
            "id": node_id,
            "act": activation.__name__.replace("_activation", ""),
            "agg": aggregation.__name__.replace("_aggregation", ""),
            "bias": float(bias),
            "resp": float(response),
            "links": [[int(k), float(w)] for k, w in links],
        })
    return {
        "inputs": [int(k) for k in network.input_nodes],
        "outputs": [int(k) for k in network.output_nodes],
        "nodes": nodes,
    }


# --------------------------------------------------------------------------
# Рабочий: один браузер Chrome = один поток забегов
# --------------------------------------------------------------------------

class Worker:
    """Один процесс Chrome, который последовательно прогоняет геномы."""

    def __init__(self, index: int, browser, playwright=None) -> None:
        self.index = index
        self.browser = browser
        self.playwright = playwright
        self.page = None
        self.episodes = 0
        self.frames = 0
        self.episodes_on_page = 0

    async def relaunch(self) -> None:
        """Поднимает упавший браузер, чтобы обучение не остановилось."""
        if self.browser is not None:
            try:
                await self.browser.close()
            except Exception:  # noqa: BLE001
                pass
        self.browser = None
        self.page = None
        if self.playwright is None:
            raise RuntimeError("браузер закрыт")
        self.browser = await self.playwright.chromium.launch(
            channel="chrome", headless=HEADLESS, args=worker_args(self.index)
        )

    async def _new_page(self):
        page = await self.browser.new_page(viewport=VIEWPORT)
        await page.goto(GAME_URL, wait_until="domcontentloaded")
        await page.wait_for_function(READY_JS, timeout=30000)
        status = await page.evaluate(SETUP_JS, {
            "killLoop": True,
            "freezeClock": True,
            "stubDrawing": not DRAW_WHILE_TRAINING,
            "muteSound": True,
            "clearTime": 500,
        })
        if status != "OK":
            raise RuntimeError(f"страница {self.index}: игра не готова")
        self.episodes_on_page = 0
        return page

    async def ensure_page(self):
        if self.page is not None and not self.page.is_closed():
            return self.page
        if self.browser is None or not self.browser.is_connected():
            await self.relaunch()
        self.page = await self._new_page()
        return self.page

    async def close_page(self) -> None:
        page, self.page = self.page, None
        if page is None:
            return
        try:
            # Если рендерер завис в длинном JS, close() может не вернуться.
            await asyncio.wait_for(page.close(), timeout=10.0)
        except Exception:  # noqa: BLE001
            pass

    async def play(self, net: dict, label: str) -> dict:
        """Один забег. При сбое страница пересоздаётся и попытка повторяется."""
        last_error = None
        for _ in range(2):
            try:
                page = await self.ensure_page()
                await page.evaluate(START_EPISODE_JS, {
                    "net": net,
                    "label": label,
                })
                # Гоним забег порциями. Это не меняет физику или fitness:
                # просто браузер чаще возвращает управление и успевает
                # освобождать память между вызовами.
                total_frames = 0
                result = None
                deadline = time.monotonic() + EPISODE_TIMEOUT
                chunk = max(1, int(CHUNK_FRAMES))
                while total_frames < MAX_STEPS:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise asyncio.TimeoutError(
                            f"забег дольше {EPISODE_TIMEOUT:.0f} с")
                    budget = min(chunk, MAX_STEPS - total_frames)
                    result = await asyncio.wait_for(
                        page.evaluate(RUN_CHUNK_JS, budget),
                        timeout=min(CHUNK_TIMEOUT, remaining),
                    )
                    total_frames += int(result["frames"])
                    if result["crashed"] or int(result["frames"]) <= 0:
                        break
                if result is None:
                    raise RuntimeError("забег не выполнился")
                result["frames"] = total_frames
                self.episodes += 1
                self.frames += total_frames
                self.episodes_on_page += 1
                # Периодически отдаём страницу сборщику мусора целиком.
                if (PAGE_RECYCLE_EPISODES
                        and self.episodes_on_page >= PAGE_RECYCLE_EPISODES):
                    await self.close_page()
                return result
            except Exception as error:  # noqa: BLE001 - нужен любой сбой страницы
                last_error = error
                await self.close_page()
                if self.browser is None or not self.browser.is_connected():
                    try:
                        await self.relaunch()
                    except Exception:  # noqa: BLE001
                        pass
        raise RuntimeError(f"браузер {self.index}: {last_error}")


# --------------------------------------------------------------------------
# Оценка поколения
# --------------------------------------------------------------------------

async def evaluate_population(config, workers, genomes, verbose=True) -> int:
    """Раздаёт геномы свободным браузерам и пишет результат в genome.fitness."""
    queue: asyncio.Queue = asyncio.Queue()
    for item in genomes:
        queue.put_nowait(item)

    errors = 0

    async def drain(worker: Worker) -> None:
        nonlocal errors
        while True:
            try:
                gid, genome = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                net = genome_to_net(genome, config)
                result = await worker.play(net, f"Геном {gid}")
                # Для fitness берём пиксели игры: так уже посчитаны все
                # сохранённые рекорды, и шкала не сломается. На экран и в
                # консоль при этом выводится "человеческая" дистанция.
                raw = result.get("rawDistance", result["distance"])
                genome.fitness = float(raw + OBSTACLE_BONUS * result["passed"])
                # Статистика забега. Храним прямо в геноме: так она уедет
                # в best_genome.pkl и её можно показать рядом с рекордом.
                genome.passed = int(result["passed"])
                genome.frames = int(result["frames"])
                genome.shown_distance = float(result["distance"])
            except Exception as error:  # noqa: BLE001
                errors += 1
                genome.fitness = 0.0
                if verbose and errors <= 3:
                    print(f"  Сбой забега: {error}")

    await asyncio.gather(*(drain(worker) for worker in workers))
    return errors


# --------------------------------------------------------------------------
# Сохранение и загрузка
# --------------------------------------------------------------------------

def save_checkpoint(pop, generation: int) -> None:
    """Пишет чекпоинт в формате neat-python (его же и читаем)."""
    try:
        with gzip.open(CHECKPOINT_FILE, "wb", compresslevel=5) as handle:
            pickle.dump(
                (generation, pop.config, pop.population, pop.species,
                 random.getstate()),
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"  Сохранено: {os.path.basename(CHECKPOINT_FILE)} "
              f"(поколение {generation})")
    except Exception as error:  # noqa: BLE001
        print(f"  Не удалось сохранить чекпоинт: {error}")


def save_best(genome, fitness: float) -> None:
    # Страховка от затирания рекорда: если на диске уже лежит геном
    # с большим результатом, новый не пишем. Иначе случайный запуск
    # с LOAD_MODEL = False обнулял бы многочасовое обучение.
    existing = load_best()
    if existing is not None and existing.fitness is not None:
        if float(existing.fitness) > fitness:
            print(f"  Рекорд на диске выше ({existing.fitness:.0f} > "
                  f"{fitness:.0f}), файл не перезаписываю.")
            return
    try:
        with open(BEST_FILE, "wb") as handle:
            pickle.dump(genome, handle, protocol=pickle.HIGHEST_PROTOCOL)
        steps = int(getattr(genome, "passed", 0) or 0)
        print(f"  Сохранён лучший геном: {os.path.basename(BEST_FILE)} "
              f"(результат {fitness:.0f}, шагов {steps})")
    except Exception as error:  # noqa: BLE001
        print(f"  Не удалось сохранить лучший геном: {error}")


def load_best() -> "neat.DefaultGenome | None":
    if not os.path.exists(BEST_FILE):
        return None
    try:
        with open(BEST_FILE, "rb") as handle:
            return pickle.load(handle)
    except Exception as error:  # noqa: BLE001
        print(f"Не удалось прочитать {os.path.basename(BEST_FILE)}: {error}")
        return None


def build_config() -> "neat.Config":
    if not os.path.exists(CONFIG_FILE):
        raise FileNotFoundError(f"нет файла настроек {CONFIG_FILE}")
    return neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        CONFIG_FILE,
    )


def rebase_node_indexer(config, population) -> None:

    max_node = max(
        (max(genome.nodes) for genome in population.population.values()
         if genome.nodes),
        default=config.genome_config.num_outputs - 1,
    )
    config.genome_config.node_indexer = count(max_node + 1)


# --------------------------------------------------------------------------
# Браузеры
# --------------------------------------------------------------------------

def worker_args(index: int) -> list:
    """Аргументы Chrome для окна номер index."""
    args = list(LAUNCH_ARGS)
    if not HEADLESS:
        # Каскад: окна смещаются лесенкой, все заголовки на виду.
        args.append(f"--window-size={VIEWPORT['width'] + 16},"
                    f"{VIEWPORT['height'] + 80}")
        args.append(f"--window-position={30 + index * 46},{24 + index * 34}")
    return args


def show_args() -> list:
    """Аргументы Chrome для окна показа: крупное окно поверх остальных."""
    args = list(LAUNCH_ARGS)
    args.append("--window-size=820,520")
    args.append("--window-position=60,40")
    return args


async def launch_browsers(playwright, count: int):
    """Запускает браузеры по очереди и убирает уже открытые при сбое.

    gather здесь опасен: если один launch упадёт, остальные браузеры
    останутся висеть без ссылок и продолжат занимать память.
    """
    browsers = []
    try:
        for index in range(count):
            browsers.append(await playwright.chromium.launch(
                channel="chrome", headless=HEADLESS, args=worker_args(index)
            ))
    except Exception:
        for browser in browsers:
            try:
                await browser.close()
            except Exception:  # noqa: BLE001
                pass
        raise
    return browsers


async def open_workers(playwright, browsers):
    workers = [
        Worker(i, browser, playwright) for i, browser in enumerate(browsers)
    ]
    await asyncio.gather(*(worker.ensure_page() for worker in workers))
    return workers


# --------------------------------------------------------------------------
# Обучение
# --------------------------------------------------------------------------

async def train(playwright) -> None:
    config = build_config()
    if LOAD_MODEL and os.path.exists(CHECKPOINT_FILE):
        population = neat.Checkpointer.restore_checkpoint(CHECKPOINT_FILE, config)
        rebase_node_indexer(config, population)
        print(f"Продолжаем с сохранения, поколение {population.generation}.")
    else:
        population = neat.Population(config)
        rebase_node_indexer(config, population)
        print("Создана новая популяция нейросетей.")

    if population.generation >= GENERATIONS:
        print(f"Лимит поколений уже достигнут ({GENERATIONS}).")
        print("Увеличьте GENERATIONS или удалите neat-checkpoint.pkl, "
              "чтобы начать с нуля.")
        return

    # Рекорд храним отдельно от популяции: чекпоинт его не сохраняет.
    # Важно: копируем геном, иначе его fitness перезапишется при
    # следующей оценке (элитные особи переходят в новое поколение).
    best_ever = None
    best_score = -1.0
    best_steps = 0
    if LOAD_MODEL:
        loaded = load_best()
        if loaded is not None and loaded.fitness is not None:
            best_ever = copy.deepcopy(loaded)
            best_score = float(loaded.fitness)
            # В старых файлах этих полей нет - не падаем, а показываем 0.
            best_steps = int(getattr(loaded, "passed", 0) or 0)
            print(f"Прошлый рекорд: {best_score:.0f} "
                  f"(шагов {best_steps})")

    show_window = ShowWindow()
    browsers = []
    workers = []

    print(f"Запускаю браузеры: {GAMES} шт., Chrome"
          f"{' (без окон)' if HEADLESS else ''}.")
    try:
        browsers = await launch_browsers(playwright, GAMES)
        workers = await open_workers(playwright, browsers)
        print("Браузеры готовы. Начинаем обучение.")

        if SHOW_EVERY:
            print(f"Показ рекордсмена: каждые {SHOW_EVERY} поколений, "
                  f"по {SHOW_RUNS} забегов.")

        while population.generation < GENERATIONS:
            generation = population.generation
            started = time.perf_counter()

            items = list(population.population.items())
            await evaluate_population(config, workers, items)
            best = max(population.population.values(), key=lambda g: g.fitness)
            mean = sum(g.fitness for g in population.population.values()) / len(items)

            if best.fitness > best_score:
                best_score = float(best.fitness)
                best_steps = int(getattr(best, "passed", 0) or 0)
                best_ever = copy.deepcopy(best)
                improved = True
            else:
                improved = False

            species_count = len(population.species.species)
            elapsed = time.perf_counter() - started
            print(
                f"Поколение {generation + 1}/{GENERATIONS} | "
                f"лучший {best.fitness:.0f} "
                f"(шагов {int(getattr(best, 'passed', 0) or 0)}) | "
                f"средний {mean:.0f} | "
                f"рекорд {best_score:.0f} (шагов {best_steps}) | "
                f"видов {species_count} | "
                f"{elapsed:.1f} с"
            )

            if SAVE_MODEL:
                # Сохраняем именно рекордсмена, а не лидера текущего поколения.
                if improved:
                    save_best(best_ever, best_score)
                population.best_genome = best_ever
                save_checkpoint(population, generation + 1)

            # Живой показ рекордсмена: раз в SHOW_EVERY поколений.
            if SHOW_EVERY and best_ever is not None:
                if (generation + 1) % SHOW_EVERY == 0:
                    await show_window.show(
                        playwright, config, best_ever,
                        runs=SHOW_RUNS,
                        title=f"поколение {generation + 1}",
                    )

            
            try:
                population.population = population.reproduction.reproduce(
                    population.config,
                    population.species,
                    population.config.pop_size,
                    generation,
                )
            except RuntimeError as error:
                print(f"  Видов слишком много ({error}).")
                print("  Сбрасываю состав видов и продолжаю обучение.")
                population.species.species = {}
                population.population = population.reproduction.create_new(
                    population.config.genome_type,
                    population.config.genome_config,
                    population.config.pop_size,
                )

            if not population.species.species:
                print("  Все виды вымерли, популяция создана заново.")
                population.population = population.reproduction.create_new(
                    population.config.genome_type,
                    population.config.genome_config,
                    population.config.pop_size,
                )
            population.species.speciate(
                population.config, population.population, generation
            )
            population.generation = generation + 1

            # neat-python копит пары родителей в ancestors и никогда их не
            # читает. На длинном обучении это медленно растущая память.
            ancestors = getattr(population.reproduction, "ancestors", None)
            if ancestors is not None:
                ancestors.clear()

        if best_ever is not None and SHOW_FINAL:
            # Закрываем невидимые браузеры обучения, чтобы не мешали показу.
            for browser in browsers:
                try:
                    await browser.close()
                except Exception:  # noqa: BLE001
                    pass
            print("\nПоказываю чему научился лучший динозавр.")
            await show_window.show(
                playwright, config, best_ever,
                runs=FINAL_RUNS,
                title="итог",
            )

    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")

    finally:
        # Сбой на любом этапе не должен оставлять Chrome-процессы жить
        # после завершения Python: иначе следующие запуски копят память.
        frames = sum(worker.frames for worker in workers)
        episodes = sum(worker.episodes for worker in workers)
        print(f"\nВсего забегов: {episodes}, кадров: {frames:,}".replace(",", " "))
        if best_ever is not None:
            print(f"Лучший результат за всё время: {best_score:.0f} "
                  f"(шагов {best_steps})")

        for browser in browsers:
            try:
                await browser.close()
            except Exception:  # noqa: BLE001
                pass
        await show_window.close()


# --------------------------------------------------------------------------
# Демонстрация лучшего генома
# --------------------------------------------------------------------------

async def open_game_page(playwright, width: int = 800, height: int = 400):
    
    browser = await playwright.chromium.launch(
        channel="chrome", headless=False, args=show_args()
    )
    page = await browser.new_page(viewport={"width": width, "height": height})
    await page.goto(GAME_URL, wait_until="domcontentloaded")
    await page.wait_for_function(READY_JS, timeout=30000)
    await page.evaluate(SETUP_JS, {
        "killLoop": True,
        "freezeClock": True,
        "stubDrawing": False,
        "clearTime": 1200,
    })
    await page.evaluate(EXPAND_JS)
    return browser, page


async def play_visible(
    page, net: dict, runs: int, title: str, max_frames: int = None
) -> float:
    """Гоняет сеть в видимом окне до `runs` забегов. Возвращает лучший забег.

    Один кадр физики на один кадр экрана: забег идёт в реальном времени,
    как будто играет живой человек.
    """
    await page.wait_for_function(READY_JS, timeout=30000)
    await page.evaluate(DEMO_START_JS, {
        "net": net,
        "runs": runs,
        "maxFrames": max_frames or DEMO_MAX_STEPS,
    })

    seen_runs = 0
    best_run = 0.0
    while True:
        await asyncio.sleep(0.4)
        stats = await page.evaluate(DEMO_STATS_JS)
        if stats["runs"] > seen_runs:
            seen_runs = stats["runs"]
            best_run = max(best_run, stats["last"])
            print(
                f"  {title} {seen_runs}/{runs}: "
                f"дистанция {stats['last']:.0f}, "
                f"препятствий {stats['lastPassed']}"
            )
        done = await page.evaluate("() => !!window.__demoDone")
        if done:
            return best_run


async def demo(playwright) -> None:
    config = build_config()
    genome = load_best()
    if genome is None:
        print(f"Нет файла {os.path.basename(BEST_FILE)}.")
        print("Сначала запустите обучение (TRAIN_MODE = True).")
        return

    net = genome_to_net(genome, config)
    print("Открываю Chrome и показываю лучшего динозавра.")
    print("Показ идёт в реальном времени, 60 fps. "
          "Чтобы остановить, закройте окно или нажмите Ctrl+C.")

    best_run = 0.0
    browser = None
    try:
        browser, page = await open_game_page(playwright)
        best_run = await play_visible(page, net, DEMO_RUNS, "Забег")
    except KeyboardInterrupt:
        print("\nДемонстрация остановлена пользователем.")
    except Exception as error:  # noqa: BLE001 - окно могли закрыть вручную
        if "closed" in str(error).lower():
            print("\nОкно закрыто.")
        else:
            print(f"\nПоказ прерван: {error}")
    finally:
        if browser is not None:
            try:
                await browser.close()
            except Exception:  # noqa: BLE001
                pass

    if best_run:
        print(f"Лучший забег: {best_run:.0f}")


class ShowWindow:
    

    def __init__(self) -> None:
        self.browser = None
        self.page = None

    async def ensure(self, playwright):
        """Возвращает живое окно, поднимая его при необходимости."""
        alive = (
            self.page is not None
            and not self.page.is_closed()
            and self.browser is not None
            and self.browser.is_connected()
        )
        if alive:
            return self.page
        await self.close()
        self.browser, self.page = await open_game_page(playwright)
        return self.page

    async def show(self, playwright, config, genome, runs: int, title: str) -> None:
        if genome is None:
            return
        net = genome_to_net(genome, config)
        print(f"  [{title}] показываю рекордсмена, забегов: {runs}")
        # Две попытки: первое окно иногда открывается, когда страница
        # ещё не готова, и window.Runner на миг отсутствует.
        for attempt in range(1, 3):
            try:
                page = await self.ensure(playwright)
                await asyncio.wait_for(
                    play_visible(page, net, runs, f"[{title}] забег"),
                    timeout=SHOW_TIMEOUT,
                )
                return
            except asyncio.TimeoutError:
                print(f"  [{title}] показ прерван по таймауту "
                      f"{SHOW_TIMEOUT:.0f} с.")
                return
            except KeyboardInterrupt:
                print(f"  [{title}] показ остановлен пользователем.")
                return
            except Exception as error:  # noqa: BLE001 - показ не должен ломать обучение
                await self.close()
                if attempt == 2:
                    print(f"  [{title}] не удалось показать: {error}")
                else:
                    print(f"  [{title}] повтор после сбоя окна: {error}")

    async def close(self) -> None:
        if self.browser is not None:
            try:
                await self.browser.close()
            except Exception:  # noqa: BLE001
                pass
        self.browser = None
        self.page = None


# --------------------------------------------------------------------------
# Проверка среды без обучения
# --------------------------------------------------------------------------

async def check(playwright) -> None:
    config = build_config()
    population = neat.Population(config)
    gid, genome = next(iter(population.population.items()))
    genome.fitness = 0.0

    print("Проверка: 1 браузер, 1 забег случайной сети.")
    browsers = await launch_browsers(playwright, 1)
    worker = Worker(0, browsers[0], playwright)
    try:
        net = genome_to_net(genome, config)
        started = time.perf_counter()
        result = await worker.play(net, f"Геном {gid}")
        elapsed = time.perf_counter() - started
        print(
            f"Сеть: нейронов {len(net['nodes'])}, "
            f"входов {len(net['inputs'])}, выходов {len(net['outputs'])}"
        )
        print(
            f"Забег: кадров {result['frames']}, "
            f"время {elapsed:.2f} с, "
            f"дистанция {result['distance']:.0f} "
            f"({result.get('rawDistance', 0):.0f} px), "
            f"препятствий {result['passed']}"
        )
        print("Среда работает.")
    finally:
        await browsers[0].close()


# --------------------------------------------------------------------------
# Точка входа
# --------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Обучение динозавра нейросетью NEAT в браузерах Chrome."
    )
    parser.add_argument("--train", action="store_true",
                        help="запустить обучение, даже если TRAIN_MODE = False")
    parser.add_argument("--demo", action="store_true",
                        help="только показать лучшего динозавра")
    parser.add_argument("--check", action="store_true",
                        help="быстрая проверка среды без обучения")
    parser.add_argument("--headless", action="store_true",
                        help="запустить Chrome без окон")
    parser.add_argument("--games", type=int, default=None,
                        help="сколько браузеров использовать")
    parser.add_argument("--generations", type=int, default=None,
                        help="сколько поколений считать")
    parser.add_argument("--show-every", type=int, default=None,
                        help="показывать рекордсмена в окне раз в N поколений "
                             "(0 - не показывать)")
    parser.add_argument("--show-runs", type=int, default=None,
                        help="сколько забегов показывать за один показ")
    return parser.parse_args()


async def run(args: argparse.Namespace) -> None:
    global HEADLESS, GAMES, GENERATIONS, SHOW_EVERY, SHOW_RUNS

    if args.headless:
        HEADLESS = True
    if args.games is not None:
        GAMES = max(1, args.games)
    if args.generations is not None:
        GENERATIONS = max(1, args.generations)
    if args.show_every is not None:
        SHOW_EVERY = max(0, args.show_every)
    if args.show_runs is not None:
        SHOW_RUNS = max(1, args.show_runs)

    async with async_playwright() as playwright:
        if args.check:
            await check(playwright)
        elif args.demo:
            await demo(playwright)
        elif args.train or TRAIN_MODE:
            await train(playwright)
        else:
            await demo(playwright)


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nПрервано.")
    except FileNotFoundError as error:
        print(f"Ошибка: {error}")
    except Exception as error:  # noqa: BLE001
        print(f"Ошибка: {error}")
        print("Проверьте, что установлены Chrome и playwright.")


if __name__ == "__main__":
    main()
