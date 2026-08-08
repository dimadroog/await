# TASK_CURIOSITY_TRAIN — миграция обучения на curiosity-driven learning

**Статус:** open  
**Приоритет:** high  
**Ветка:** `task/curiosity-train` — проработку этой задачи выполнять только в этой ветке.  
**Зависит от:** слой A ([DESIGN](../DESIGN.md), [SCRIPTS](../SCRIPTS.md), bridge/env); пилот `games/rushn_attack` как стенд, без переноса игро-правил в ядро  
**Файлы:** `src/rewards/`, `src/train/env_factory.py`, `src/train/train_ppo.py`, `src/train/phase_aware_ppo.py`, `docs/DESIGN.md` (слот Decorator), `docs/GLOSSARY.md`, опц. новый концепт-док слоя B форка  
**Контекст в чат:** этот файл + шпаргалка ниже; **не** `docs/tasks/archive/`; baseline [ML_CONCEPT](../ML_CONCEPT.md) — справочник «как было», не закон нового обучения

Каркас: [TASK_BLANK.md](TASK_BLANK.md)

### Цель

Снизить необходимость человеческого вмешательства в цикл обучения (ручные сегменты, `hot_zone`, частые дообучения, опора на эталон/BC как основной путь), переведя контур train с доминирующей extrinsic CP-награды на curiosity-driven learning: агент получает intrinsic-сигнал (новизна состояния / ошибка предсказания), а не только заранее размеченные CP. Сохранить контракт платформы: Pluggable Core, `BaseNesEnv.step → reward=0.0`, новая схема наград = Decorator в `src/rewards/`, CLI через фасады `scripts/`.

### Шпаргалка для агента (порядок чтения)

| Файл | Зачем |
| ---- | ----- |
| Этот TASK | Цель, чеклист, DoD, антискоуп |
| [README](../README.md) слои A/B | платформа vs baseline ML; archive не подключать |
| [DESIGN § награды Decorator](../DESIGN.md#3-награды--только-decorator) + слоты | куда класть intrinsic wrapper |
| [pluggable-core.mdc](../../.cursor/rules/pluggable-core.mdc) | нет `if game_id`, игро-пороги только в плагине |
| [artifact-hygiene.mdc](../../.cursor/rules/artifact-hygiene.mdc) | smoke/bench → `tmp/`, не `games/.../models/` |
| `src/rewards/checkpoint_wrapper.py` | текущий extrinsic baseline (ориентир слота, не копировать в intrinsic) |
| `src/train/env_factory.py`, `train_ppo.py` | обвязка vec-env и entry train |
| [SCRIPTS.md](../SCRIPTS.md) | при смене CLI — регистрация по DESIGN |
| [TRAIN_ANALYSIS.md](../TRAIN_ANALYSIS.md) | что сейчас в stdout; intrinsic-метрики — отдельно в форке |

Пилот для прогонов: `games/rushn_attack/missions/m1/` (env/actions); приёмка CP из GAME §5 **не** является DoD этой задачи.

### Чеклист сессии

- [ ] Зафиксировать thesis форка: 1–2 стр. (или секция в новом `docs/` слое B форка) — что такое curiosity здесь, зачем меньше вмешательства оператора, чем не является (не «ещё один reward_profile CP»)
- [ ] Выбрать механизм intrinsic (например RND / ICM / аналог) и критерии отказа; записать решение в «Заметки»
- [ ] Описать слот в DESIGN: Decorator intrinsic рядом с (или вместо доминирования) `CheckpointRewardWrapper`; комбинация extrinsic+intrinsic — явный контракт, не скрытая сумма в `step`
- [ ] Добавить статьи в [GLOSSARY](../GLOSSARY.md): curiosity-driven learning, intrinsic reward (и выбранный алгоритм)
- [ ] Реализовать нейтральный wrapper в `src/rewards/` (без room/CP/heuristics пилота в ядре)
- [ ] Подключить wrapper в `env_factory` / `train_ppo` через конфиг (workspace / YAML миссии / CLI) — без литералов `rushn_attack`/`m1` в `src/`
- [ ] Метрики в stdout train: extrinsic vs intrinsic, novelty / prediction error (минимум для оператора без ручного разбора FM2)
- [ ] Короткий smoke/bench-прогон на пилоте (`tmp/bench/` или quarantine); убедиться, что обучение стартует без обязательного BC и без ручного `hot_zone`
- [ ] Сравнить «поверхность вмешательства» с baseline: что остаётся ручным (старт миссии, железо), что уходит (сегменты/профили наград)
- [ ] При смене публичного CLI — алгоритм регистрации → [SCRIPTS.md](../SCRIPTS.md)
- [ ] Обновить [README](../README.md) «Порядок разработки»: статус форка = эта задача, не «подготовка без линии»

### Критерий готовности (DoD)

- [ ] Train-контур форка может обучаться с доминирующим intrinsic-сигналом на пилоте без обязательного BC и без ручного переключения `hot_zone` / сегментных task YAML как основного режима
- [ ] Новая схема наград — Decorator в `src/rewards/`; `BaseNesEnv.step` по-прежнему `reward=0.0`
- [ ] Ядро без игро-специфики пилота; конфиг/хуки — в плагине или нейтральном YAML
- [ ] Оператор видит intrinsic-метрики в логе train (документированы)
- [ ] Статьи глоссария + слот DESIGN обновлены; archive baseline не объявлен законом обучения форка
- [ ] Чеклист выше закрыт или явно перенесён в follow-up TASK (не «молча отложено»)

### Не делать (антискоуп)

- Не тащить `docs/tasks/archive/` и playlist/эфир/ablation baseline как DoD форка
- Не делать приёмку «все CP M1 как в GAME §5» обязательным критерием этой миграции
- Не править награду внутри `BaseNesEnv.step`
- Не копировать `src/train/` / `src/stream/` под «curiosity-ветку игры»
- Не зашивать RND/ICM-пороги и room id Rush'n Attack в `src/`
- Не раздувать TASK операторским GUI ([TASK_OPERATOR_LAUNCHER](TASK_OPERATOR_LAUNCHER.md) — отдельно)
- Не коммитить ROM, веса, save states, `.venv`

### Заметки / гипотезы

- **Зачем форк:** baseline extrinsic PPO + эталон + CP хорошо для контролируемого пилота, но требует оператора на границе прогресса (дообучение, профили наград, демо). Curiosity должен дать исследование без заранее размеченного маршрута награды.
- **Платформа уже готова:** bridge, env, vec-env, multi-head по `phase_id` — наследуем; меняем thesis награды и метрики обучения.
- **Extrinsic CP** можно оставить опциональным сигналом/метрикой прогресса, но не единственным двигателем градиента.
- Решение по алгоритму (RND vs ICM vs …) — зафиксировать здесь после первого исследовательского прохода.
