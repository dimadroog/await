# README — AI NES Learning

> **Единая точка входа** для разработки и AI-агентов.  
> **Цель:** платформа для обучения AI прохождению игр NES/Famicom.  
> **Пилот:** [GAME_RUSHN_ATTACK.md](GAME_RUSHN_ATTACK.md) (Rush'n Attack M1).  
> **Обучение:** curiosity-driven learning = **RND** — [CURIOSITY_CONCEPT](CURIOSITY_CONCEPT.md). Платформа: [DESIGN](DESIGN.md), [SCRIPTS](SCRIPTS.md).

Слои документации (не смешивать):

| Слой | Смысл | Документы |
| ---- | ----- | --------- |
| **A — платформа** | Контракт кода и операторский каркас | [DESIGN](DESIGN.md), [SCRIPTS](SCRIPTS.md), [GLOSSARY](GLOSSARY.md) (env/bridge/пути), fceux, правила агента |
| **B — обучение** | Закон обучения: RND, один train-контур | [CURIOSITY_CONCEPT](CURIOSITY_CONCEPT.md), [TRAIN_ANALYSIS](TRAIN_ANALYSIS.md) (лог SB3) |

---

## Документы

### A — платформа (контракт)

| Документ | Фокус |
| -------- | ----- |
| **[DESIGN.md](DESIGN.md)** | Pluggable Core, слоты, дерево репо / git A–B–C, гигиена · [регистрация скриптов](DESIGN.md#регистрация-скриптов-в-scriptsmd) |
| **[SCRIPTS.md](SCRIPTS.md)** | Каталог CLI: назначение и флаги entry point'ов (без замеров / журналов) |
| **[GLOSSARY.md](GLOSSARY.md)** | Единый словарь (алфавитный порядок) |
| **[tasks/TASK_BLANK.md](tasks/TASK_BLANK.md)** | Каркас задач: open в `tasks/`; закрытые — удалять (без `ISSUE_*`) |
| **[GAME_RUSHN_ATTACK.md](GAME_RUSHN_ATTACK.md)** | Пилот: env/actions; CP в YAML — опц. метрика, не закон обучения |

Правила AI-агента (Cursor): [pluggable-core](../.cursor/rules/pluggable-core.mdc) · [agent-communication](../.cursor/rules/agent-communication.mdc) · [artifact-hygiene](../.cursor/rules/artifact-hygiene.mdc).

### B — обучение (RND)

| Документ | Фокус |
| -------- | ----- |
| **[CURIOSITY_CONCEPT.md](CURIOSITY_CONCEPT.md)** | Закон обучения: RND, один контур, поверхность вмешательства |
| **[TRAIN_ANALYSIS.md](TRAIN_ANALYSIS.md)** | Чтение таблицы SB3 (`train/` / `time/`); блок `rnd/` — [CURIOSITY §6](CURIOSITY_CONCEPT.md#6-метрики-rnd-в-stdout-train) |

**Open:** [TASK_OPERATOR_LAUNCHER](tasks/TASK_OPERATOR_LAUNCHER.md) — операторский GUI (фасад CLI).

---

<a id="порядок-разработки"></a>

## Порядок разработки

| Фокус | Документ |
| ----- | -------- |
| Платформа (bridge, env, CLI) | [DESIGN](DESIGN.md), [SCRIPTS](SCRIPTS.md) |
| Обучение RND | [CURIOSITY_CONCEPT](CURIOSITY_CONCEPT.md) |

`run_inference` и `attempts.jsonl` — [пул поколения](GLOSSARY.md#пул-поколения); `--live` — операторский просмотр в окне FCEUX (без записи пула).

<a id="состав-проекта"></a>

## Состав проекта (кратко)

| Класс | Примеры | Где |
| ----- | ------- | --- |
| **Код и конфиги** | `src/`, `scripts/`, `fceux/lua/`, `game.yaml`, `routes.yaml` | `wait/`, **в git** |
| **Portable в проекте** | FCEUX 2.6.6 (`fceux/portable/`) | `wait/`, **не в git** — распаковка вручную ([fceux/README.md](../fceux/README.md)) |
| **Данные и артефакты** | ROM, models (`genN`), save states, логи | `games/…`, **не в git** |
| **Python-стек** | PyTorch, SB3, gymnasium… | `.venv/` в `wait/`, **не в git**; ставится из `requirements.txt` |
| **Окружение хоста** | Windows 10, Python 3.11, Git, драйвер NVIDIA (опц.) | системная установка |

Полная матрица артефактов — [DESIGN.md § Структура](DESIGN.md#структура-репозитория). Скрипты — [SCRIPTS.md](SCRIPTS.md).

**Агенты:**  
- CLI add·remove·change — [DESIGN § Регистрация скриптов](DESIGN.md#регистрация-скриптов-в-scriptsmd).  
- Объёмная работа — [TASK_BLANK](tasks/TASK_BLANK.md).

## Железо (хост, 2026-07-05)

| Ресурс | Состав | ML |
| ------ | ----- | -- |
| CPU | Intel **i7-3770** @ 3.40 GHz (4C/8T) | PPO на CPU; live/pool inference |
| RAM | 2×8 GB Kingston DDR3-1600 (16 GB) | 4–8 parallel env |
| GPU | **GTX 650** 1 GB | PyTorch CPU-only |
| SSD | Kingston SA400S37 480 GB | модели, логи |
| МП | MSI **H61M-P20/W8** (MS-7788) | — |
| ОС | Windows 10 Pro, build **19045** | Платформа проекта |

БП заменён при апгрейде (2026-07); модель/мощность из OS не читаются.  
Апгрейд: i3-3210 → **i7-3770**.

Правила нагрузки: не раздувать `n_envs` без запаса RAM; см. предупреждения `train_ppo` / [TRAIN_ANALYSIS](TRAIN_ANALYSIS.md).

---

## Следующий шаг

Окружение: `scripts/setup_all.ps1` · проверка: `python scripts/verify_env.py` · `.venv`: `scripts/setup_venv.ps1`.  
Пилот: [GAME](GAME_RUSHN_ATTACK.md). Обучение: [CURIOSITY_CONCEPT](CURIOSITY_CONCEPT.md).
