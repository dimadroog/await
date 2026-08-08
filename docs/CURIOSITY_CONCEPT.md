# CURIOSITY_CONCEPT — закон обучения

> **Статус:** закон обучения репозитория (слой B).  
> **Платформа (слой A):** [DESIGN](DESIGN.md), [SCRIPTS](SCRIPTS.md).

---

## 1. Зачем RND

Цель — снизить необходимость человеческого вмешательства в цикл обучения: агент исследует среду за счёт **intrinsic**-сигнала, а не заранее размеченного extrinsic-маршрута (CP / `hot_zone` / подражание демо).

Контракт платформы: Pluggable Core, `BaseNesEnv.step → reward=0.0`, схемы наград только как Decorator в `src/rewards/`, CLI через фасады `scripts/` / operator launcher.

---

## 2. Thesis в одном абзаце

В этом репозитории **curiosity-driven learning = RND** (Random Network Distillation): intrinsic-награда — ошибка predictor относительно фиксированной random target-сети. Обучение идёт **одним** train-контуром (`train_ppo` + env_factory + фасады). Это **не** ключ `reward_profile` поверх CP. Отказ от закона обучения — **git**; откат поколения модели (`genN`) — вкладка Rollback / `--rollback`.

---

## 3. Что считается законом (и что нет)

| Да | Нет |
| -- | --- |
| RND как доминирующий сигнал обучения | CP-`reward_profile` как руль train |
| Один контур: `train_ppo` + фасады | Параллельный путь эталон → BC → CP → `hot_zone` |
| Extrinsic CP — опциональная метрика / слабый сигнал, явная смесь в Decorator | Скрытая сумма наград в `BaseNesEnv.step` |
| Novelty не кормить (или сильно даунскейлить) на title/intro по `phase_id` | Игро-пороги / room id пилота в `src/` |
| BC отсутствует в коде и UI | Параллельный ICM «на всякий» |
| ICM — только после **явного** критерия отказа RND | Приёмка «все CP миссии» как DoD обучения |

---

## 4. Поверхность вмешательства оператора

| Не входит в основной режим train | Как устроено |
| -------------------------------- | ------------ |
| Behavioral cloning / demos | Контура нет |
| `hot_zone` / сегментные task YAML как руль | Дефолт: `--rnd`, `extrinsic_coef=0`; `reward_profile` опционален |
| Обязательный runbook эталона как путь обучения | Save states — инфраструктура стенда |
| Два закона обучения | Один `train_ppo`; смена закона — git |

| Ручной каркас | Зачем |
| ------------- | ----- |
| Выбор game / mission / workspace, старт train или inference | Контекст оператора |
| Железо, FCEUX portable, bridge, preflight | Стенд |
| Save states / ROM (не в git) | Bootstrap env |
| Rollback поколения `genN` (GUI / `--rollback`) | Откат артефакта модели |
| Слабый extrinsic / `reward_profile` при осознанном override | Наблюдение, не двигатель |
| Чтение лога (`rnd/…`) и стоп при схлопе политики | Операционный контроль |

Два смысла *rollback*: (1) git — смена закона обучения; (2) Rollback в GUI — откат `models/genN.zip`.

---

## 5. Куда класть реализацию (кратко)

| Что | Куда |
| --- | ---- |
| RND / intrinsic | Decorator в `src/rewards/` (нейтрально к игре) |
| Подключение | `env_factory` / `train_ppo` через конфиг; без литералов id игры/миссии в `src/` |
| Фазы title/intro | уважать `phase_id` / маски из env; пороги пилота — в плагине |
| CLI → GUI | флаги `train_ppo` = поля operator launcher |
| Метрики | stdout: блок `rnd/` в таблице SB3; см. §6 |

Детали слота Decorator — [DESIGN §3](DESIGN.md#3-награды--только-decorator). Термины — [GLOSSARY](GLOSSARY.md): [curiosity-driven learning](GLOSSARY.md#curiosity-driven-learning), [intrinsic reward](GLOSSARY.md#intrinsic-reward), [RND](GLOSSARY.md#rnd).

---

## 6. Метрики RND в stdout train

При `--rnd` (default on) после каждого rollout в таблице Stable-Baselines3 — секция **`rnd/`** (поля PPO/`time/` — [TRAIN_ANALYSIS](TRAIN_ANALYSIS.md)):

| Ключ | Смысл |
| ---- | ----- |
| `rnd/intrinsic_mean` | среднее [intrinsic](GLOSSARY.md#intrinsic-reward) за шаги rollout (после phase scale) |
| `rnd/extrinsic_mean` | среднее extrinsic (даже при `extrinsic_coef=0`) |
| `rnd/prediction_error_mean` | среднее MSE predictor↔target |

Код: `src/train/rnd_metrics_callback.py`. Источник — `info` из [`RndIntrinsicWrapper`](../src/rewards/rnd_wrapper.py).

---

## 7. Связь с документами

| Документ | Роль |
| -------- | ---- |
| Этот файл | Закон обучения (слой B) |
| [DESIGN](DESIGN.md) / [SCRIPTS](SCRIPTS.md) | Слой A |
| [GAME_RUSHN_ATTACK](GAME_RUSHN_ATTACK.md) | Пилот (env); CP — опц. метрика |
| [TASK_OPERATOR_LAUNCHER](tasks/TASK_OPERATOR_LAUNCHER.md) | Фасад тех же флагов CLI |
