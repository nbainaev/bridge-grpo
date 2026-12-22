# STATUS: NOT RUN / PREPARED ONLY

This directory is a prepared research package, **not a completed scientific experiment**. The new DSBM-IMF base has not been pretrained, and none of the five adaptation tasks has been run as a research sweep. No base-quality result, fine-tuning metric, algorithm ranking, or full-training runtime is available.

The package's supplied software-validation report records **117/117 unit/integration tests** and **19/19 bounded smoke checks** passing. These tests establish software-path checks only; they do not establish that the learned bridge is useful or that any RL method improves it. The bounded smoke uses tiny test settings and is not a scientific run.

## Research runs still to perform

1. **Pretrain three bases from scratch**, separately:
   - `configs/pretrain_1to7.json` (1→7)
   - `configs/pretrain_7to9.json` (7→9)
   - `configs/pretrain_1to79.json` (1→{7,9})
2. **Run base-quality validation** for each checkpoint before adaptation. Record endpoint fidelity, class accuracy, diversity, source preservation, both-direction diagnostics, convergence traces and runtime. Reject or repair a base that fails the documented quality gate; do not silently proceed.
3. **Run the five adaptation tasks** with the prepared algorithm suite and precommitted seeds:
   - `configs/task_7_thick.json` — 7 with high mean ink
   - `configs/task_7_rare.json` — rare high-ink 7
   - `configs/task_7_slant.json` — slanted 7
   - `configs/task_9_thick.json` — thick 9 after 7→9 pretraining
   - `configs/task_79_select9.json` — select class 9 from a 7/9 mixture
4. **Compare the seven configured adapters** (AM, DPOK, EA-GRPO, EA→GRPO, Flow-GRPO, GRPO-LOO, RAM-local) under the task-specific protocol, and run the privileged oracle only as a separately labelled comparison where configured.
5. **Aggregate and audit** all successful, failed, missing, non-finite and outlier runs; report uncertainty at the pretrained-base level. Do not treat controller seeds sharing a base as independent base replications.

## How to run (from this directory)

Use this subproject's own `pyproject.toml` and genuine `uv.lock`; do not replace or merge them into the repository-root lockfile.

```bash
uv sync --locked
uv run --locked bridge-mnist --help
uv run --locked python scripts/check.py
uv run --locked bridge-mnist --threads 2 smoke --output reports/smoke
uv run --locked bridge-mnist plan --config configs/suite.json
```

The commands above are package checks/planning only. They do not launch research pretraining or an RL sweep.

When ready to conduct research, use the explicit workflow below. These are **future research commands** and have not been executed during this repository integration.

```bash
# 1. Train the evaluators once from the configured FIT data.
uv run --locked bridge-mnist train-evaluators \\
  --config configs/evaluators.json --output runs/shared/evaluators

# 2. Pretrain each base independently (run one at a time).
uv run --locked bridge-mnist pretrain --config configs/pretrain_1to7.json --output runs/bases/1to7
uv run --locked bridge-mnist pretrain --config configs/pretrain_7to9.json --output runs/bases/7to9
uv run --locked bridge-mnist pretrain --config configs/pretrain_1to79.json --output runs/bases/1to79

# 3. Validate each base before any adaptation.
uv run --locked bridge-mnist validate-base --config configs/pretrain_1to7.json \\
  --base runs/bases/1to7 --evaluators runs/shared/evaluators --output runs/quality/1to7
# Repeat for 7to9 and 1to79 with their matching paths.

# 4. Calibrate each task threshold on its declared validation split, then run
#    the task-specific finetune configs only after the base passes its quality gate.
uv run --locked bridge-mnist calibrate-task --config configs/task_7_thick.json \\
  --base runs/bases/1to7 --evaluators runs/shared/evaluators \\
  --quality runs/quality/1to7 --output runs/calibration/task_7_thick
uv run --locked bridge-mnist finetune --config configs/finetune_grpo_loo.json \\
  --base runs/bases/1to7 --evaluators runs/shared/evaluators --task configs/task_7_thick.json \\
  --quality runs/quality/1to7 --output runs/task_7_thick/grpo_loo
```

The full intended matrix is declared in `configs/suite.json`; inspect it with `bridge-mnist plan --config configs/suite.json` before expanding seeds or launching the seven adapter families. Repeat calibration and fine-tuning for each of the five task configs with the pretraining base declared by that task. The `finetune_*` configs provide the seven adapter recipes. The oracle is privileged and must remain separately labelled. Use unique output directories for every base/seed/method/task combination; never overwrite previous runs.

# bridge-grpo: MNIST с DSBM, обучаемым с нуля

Модульный набор для **предобучения Diffusion Schrödinger Bridge Matching (DSBM-IMF)** и последующего fine-tuning по терминальной бинарной награде. Это самостоятельная MNIST-ветка проекта `bridge-grpo`: исходный мост обучается на реальных FIT source/target данных, затем замораживается; RL обучает только небольшой CNN-контроллер.

**Статус поставки:** код, конфиги, unit/integration tests. Исследовательские pretrain/RL-прогоны в этой версии **не запускались**. Выполнены только ограниченные проверки. Готовых весов, старого SB-Flow checkpoint и прежнего scaler здесь нет. Исторические результаты предыдущего пилота сохранены отдельно и не относятся к новой базе.

## Зачем эта постановка

Представим мост, переводящий эскизы котиков в реалистичные изображения разных пород. После предобучения target-примеры больше недоступны, но остаётся оценщик «подходит / не подходит»: нужная порода, цвет шерсти или иной признак. Нужно адаптировать уже обученный транспорт по этому сигналу, сохраняя исходные входы и качество генерации.

В MNIST этот вопрос можно проверять дешевле и точнее: мост умеет переводить единицы в семёрки, а новый оценщик принимает только семёрки с выбранным визуальным признаком. RL получает **только FIT-источники, замороженный мост и оценки конечных изображений**. Реальные target-примеры доступны при общем предобучении и обучении оценщика; после этого они доступны только явно privileged supervised-сравнению и независимой оценке.

Предыдущий небольшой checkpoint давал неоднородное качество; небольшой прирост reward у EA сопровождался повышенным KL и не улучшал расстояние до реальных target-признаков. Поэтому в этой версии сначала проверяется база, затем адаптация. Подробности и исторические агрегаты: [PREVIOUS_PILOT.md](docs/PREVIOUS_PILOT.md), [previous_pilot.json](reports/previous_pilot.json).

## Быстрый старт: только проверка пакета

Python 3.10–3.12. Команды выполнять из корня распакованного проекта. Перед `audit-data`, smoke и обучением восстановите проверяемые массивы из исходного ZIP по [инструкции](../../README.md#mnist-data-setup). Git и архив кода не содержат датасет. `plan` и unit-тесты доступны без него.

```bash
uv sync --frozen
uv run --frozen bridge-mnist --help
uv run --frozen bridge-mnist audit-data
uv run --frozen python scripts/check.py
uv run --frozen bridge-mnist --threads 2 smoke --output reports/smoke
uv run --frozen bridge-mnist plan --config configs/suite.json
```

`uv.lock` создан реальным resolver'ом. На Linux/Windows настроен официальный CPU index PyTorch. `uv sync` устанавливает зависимости, но не запускает обучение. Для существующей среды достаточно установить пакет через `python -m pip install -e . --no-deps`, если PyTorch, NumPy и Pillow уже доступны. Для GPU следует осознанно выбрать соответствующую сборку PyTorch и поменять `device` в конфиге; проверка этой поставки проведена на CPU.

`smoke` имеет фиксированные малые лимиты: 16×16, U-Net width 4, четыре проекции DSBM по два обновления, два обновления каждого оценщика, один маленький батч каждого адаптера. Все временные веса помечены `test_only` и удаляются. Это проверка композиции компонентов, а не измерение MNIST accuracy. `plan` и `check-config` не читают изображения и ничего не обучают.

## Что находится в пакете

| Файл / каталог | Назначение |
|---|---|
| `src/bridge_mnist/models.py` | Time-conditioned U-Net и малый residual CNN |
| `src/bridge_mnist/dsbm.py` | Alternating DSBM-IMF, endpoint coupling, resume |
| `src/bridge_mnist/sde.py` | Стандартный EM, Gaussian log-prob ratios, KL |
| `src/bridge_mnist/rl.py` | GRPO-LOO, EA-варианты и адаптации published baselines |
| `src/bridge_mnist/oracle.py` | Privileged supervised matching того же контроллера |
| `data.py`, `evaluators.py`, `rewards.py` | FIT/VAL/TEST, два оценщика, фиксированные признаки |
| `metrics.py`, `validation.py` | SW1, AUC, редкие исходы, допуск базы |
| `workflow.py`, `cli.py` | Явные этапы обучения, оценки и сохранения артефактов |
| `analysis.py` | Агрегация будущих запусков с сохранением неудач и выбросов |
| `configs/` | 18 JSON-рецептов и матрица seeds; это предлагаемые настройки |
| `tests/`, `scripts/check.py` | Ограниченные проверки с JSON-отчётом |
| `data/mnist/` | Игнорируемый локальный каталог для восстановленного MNIST |
| `docs/` | Математика, протокол, происхождение данных и методов |
| `reports/` | Результаты software checks и отдельно исторические агрегаты |

## База: настоящий цикл DSBM-IMF

Алгоритмический источник — [Shi et al., Diffusion Schrödinger Bridge Matching, Algorithm 1](https://arxiv.org/html/2303.16852v3#S4); [авторский репозиторий](https://github.com/yuyang-shi/dsbm-pytorch). Код реализован независимо. Архитектура, конечная сетка времени и бюджеты здесь собственные, поэтому пакет не заявляет побитовое воспроизведение авторского MNIST-эксперимента.

Два независимых time-conditioned U-Net инициализируются случайно. Сначала endpoint coupling независима: \(\pi_0=\mu\otimes\nu\). Внутри reciprocal projection условные состояния получают аналитически:

\[
X_t=(1-t)x_0+t x_1+\sigma\sqrt{t(1-t)}\,\epsilon,
\qquad b_{\mathrm{BB}}(X_t,t)=\frac{x_1-X_t}{1-t}.
\]

Далее чередуются backward matching, backward rollout из **настоящего target-распределения**, forward matching и forward rollout из **настоящего source-распределения**. Полученные endpoint-пары обновляют coupling. В каждом направлении аргумент сети — возрастающее elapsed time; backward меняет роли endpoints, без второго переворота времени.

Главные настройки: 32×32, fixed normalization \(x=2p-1\), `sigma=0.4`, `steps=30`, U-Net **408 257 параметров на направление**, всего **816 514**. Matching использует левую сетку \(k/N\); точка \(t=1\) исключена. Основная функция потерь — coordinate-mean MSE drift, делённая на \(\sigma^2\), без неявного временного взвешивания. Опциональное `loss_weighting="endpoint"` явно меняет finite-network objective.

Сэмплер везде использует

\[
X_{k+1}=X_k+h b_\phi(X_k,t_k)+\sigma\sqrt h\,\epsilon_k.
\]

Последний шаг тоже стохастический. State clipping внутри динамики отсутствует. Clipping в `[0,1]` выполняется только перед оценщиком и визуализацией; его величина записывается. На конечной сетке и при конечном обучении точное соблюдение маргиналов не гарантируется: это проверяется отдельно.

Подробнее: [DSBM.md](docs/DSBM.md).

## Задачи

| Конфиг задачи | Предобучение | Терминальное событие |
|---|---|---|
| `task_7_thick.json` | `pretrain_1to7.json` | Класс 7 и mean ink ≥ 80%-квантили base-generated VAL |
| `task_7_rare.json` | Та же база 1→7 | Класс 7 и mean ink ≥ 97%-квантили; rare-success сценарий |
| `task_7_slant.json` | Та же база 1→7 | Класс 7 и фиксированный right-slant ≥ 0.15 |
| `task_9_thick.json` | `pretrain_7to9.json` | Класс 9 и высокий mean ink |
| `task_79_select9.json` | `pretrain_1to79.json` | После target-микса 7/9 с массами 50/50 принимать класс 9 |

Mean ink — средняя интенсивность, прокси площади штриха. Увеличение цифры или лишние линии тоже повышают его; поэтому рост одного reward не означает улучшения качества. Slant — \(-\operatorname{cov}(u,v)/(\operatorname{var}(v)+10^{-4})\), координата \(v\) растёт вниз: положительное значение соответствует наклону верхней части вправо.

Для каждого base/task фиксируется один критерий:

\[
R(y)=\mathbf1\{\arg\max C_R(y)\in\mathcal C\}
     \mathbf1\{a(y)\ge\tau\}.
\]

Класс-only задача не использует второй индикатор. Порог калибруется на **сгенерированных VAL-выходах**, затем сохраняется с hash базы, оценщика, split и спецификации. Real target FIT-примеры в калибровке RL-критерия не используются. Квантиль задаёт событие на calibration-выборке; он не гарантирует 3% или 20% успеха на новой выборке или в каждой source-группе.

Недостаточно сказать «reward терминальный»: дифференцируемый терминальный reward тоже возможен. Здесь недифференцируемость задаётся argmax, индикаторами и detached/no-grad интерфейсом. Промежуточных **задачных** наград нет. KL остаётся отдельной регуляризацией.

## Fine-tuning и бейзлайны

Обучается только CNN \(v_\theta\): 2→12→12→1, **1 645 параметров**, нулевой выход при инициализации. Общая замороженная база используется всеми методами. Единицы контроллера одинаковы:

\[
X_{k+1}=X_k+h b_0+\sigma h v_\theta+\sigma\sqrt h\,\epsilon_k,
\quad
\mathrm{KL}_k=\frac h2\|v_\theta\|^2.
\]

Norm/KL суммируют все пиксели. Для rollout под старым контроллером:

\[
\log\frac{p_\theta}{p_{\mathrm{old}}}
=\sqrt h\,\epsilon_k^\top(v_\theta-v_{\mathrm{old}})
-\frac h2\|v_\theta-v_{\mathrm{old}}\|^2.
\]

| Метод | Доступ к задаче | Статус реализации |
|---|---|---|
| GRPO-LOO | Только бинарный terminal reward | Наш основной вариант; leave-one-out advantage |
| EA-GRPO | Тот же бит | Четыре pilot + четыре proposal; biased exploration heuristic |
| EA→GRPO | Тот же бит | Отключает и proposals, и EA bonus по расписанию |
| DPOK adapter | Тот же бит | Policy/KL objective; локальный IS-surrogate для повторных epochs |
| Flow-GRPO adapter | Тот же бит | Group-standardized advantage и PPO clipping на данном SDE |
| RAM-local | Тот же бит | Локальный вариант с reference-map VJP из appendix RAM |
| AM, privileged | Гладкий terminal proxy и его производная | Отдельный доступ к информации |
| GT matching, privileged | Реальные FIT target pixels | Supervised one-sided matching того же checkpoint/controller |

Published источники: [DPOK](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html), [Flow-GRPO](https://arxiv.org/html/2505.05470v1), [Reinforce Adjoint Matching, Appendix C.6](https://arxiv.org/html/2605.10759v2#A3.SS6), [Adjoint Matching](https://arxiv.org/html/2409.08861v5). Это **адаптации к общей DSBM-параметризации**, с перечисленными отличиями, а не результаты авторских implementations. Основной endpoint-noising алгоритм RAM и ODE-to-SDE преобразование Flow-GRPO здесь не подменяются локальными адаптерами под тем же названием.

EA не получает дополнительной задачной награды за промежуточные состояния. Он меняет sampling предложения и advantage для терминальных успехов. Полной поправки importance sampling для смещённых proposals нет; оптимизационное смещение отражено в документации. Если весь батч имеет нулевой reward и нулевой контроллер, задачи не возникает из ничего — это проверяет отдельный тест.

GT comparator получает real TRAIN FIT-подмножество, удовлетворяющее **тому же frozen hard criterion**, плюс истинной target-метке. Оно не перекалибрует порог. Это разрешённый supervised matching fine-tuning, а не второй полный alternating DSBM, и не гарантированный upper bound. Число target exposures и отсутствие training reward queries показываются отдельно.

Формулы всех адаптеров и границы переносимости: [RL.md](docs/RL.md).

## Пример будущего запуска

Следующие команды **действительно запускают обучение**, в отличие от `plan`. Они приведены для воспроизведения и не выполнялись при сборке пакета.

```bash
uv run --frozen bridge-mnist train-evaluators \
  --config configs/evaluators.json --output runs/evaluators

uv run --frozen bridge-mnist pretrain \
  --config configs/pretrain_1to7.json --output runs/base_1to7

uv run --frozen bridge-mnist validate-base \
  --config configs/pretrain_1to7.json \
  --base runs/base_1to7/checkpoint.pt \
  --evaluators runs/evaluators/evaluators.pt --output runs/base_1to7/validation

uv run --frozen bridge-mnist calibrate-task \
  --config configs/task_7_thick.json \
  --base runs/base_1to7/checkpoint.pt \
  --evaluators runs/evaluators/evaluators.pt \
  --quality runs/base_1to7/validation/quality.json --output runs/task_7_thick

uv run --frozen bridge-mnist finetune \
  --config configs/finetune_grpo_loo.json \
  --base runs/base_1to7/checkpoint.pt \
  --evaluators runs/evaluators/evaluators.pt \
  --task runs/task_7_thick/task.json \
  --quality runs/base_1to7/validation/quality.json --output runs/grpo_seed2101

uv run --frozen bridge-mnist oracle \
  --config configs/oracle_matching.json \
  --base runs/base_1to7/checkpoint.pt \
  --evaluators runs/evaluators/evaluators.pt \
  --task runs/task_7_thick/task.json \
  --quality runs/base_1to7/validation/quality.json --output runs/oracle_seed2101

uv run --frozen bridge-mnist evaluate \
  --config configs/finetune_grpo_loo.json \
  --base runs/base_1to7/checkpoint.pt \
  --evaluators runs/evaluators/evaluators.pt \
  --task runs/task_7_thick/task.json \
  --controller runs/grpo_seed2101/controller.pt \
  --partition test --output runs/grpo_seed2101/test
```

Для оценки замороженной базы опустить `--controller`. Для остальных методов заменить только fine-tuning config, сохранив base/evaluator/task. Для rare-задачи перекалибровать `task_7_rare.json` **до** сравнений. Для resume использовать тот же config и `--resume PATH`: DSBM сохраняется на границах проекций, контроллер — на границах батчей. Остановка посередине незаписанного этапа означает повтор его незавершённой части; это не mid-step resume.

## Плановые бюджеты, ещё не измеренные результаты

| Этап / запуск | Настройка |
|---|---:|
| Каждый классификатор | 1 200 optimizer updates, batch 128, выбор по VAL |
| Один base pretrain | 6 циклов / 12 проекций; первая 10 000, остальные по 5 000 updates |
| Всего base optimizer updates | 65 000 |
| Base matching examples | 4 160 000 |
| Base coupling rollout trajectories | 225 280, по 30 шагов |
| Один RL / AM запуск | 200 свежих батчей × 4 источника × 8 путей |
| Training hard reward queries | 6 400 |
| Optimizer updates | 800: четыре epochs на каждом свежем батче |
| VAL evaluation reward queries | 2 816 дополнительно |
| GT matching | 6 400 target exposures, 800 updates, 0 training reward queries |

Setup/calibration/reference-filtering расходы учитываются отдельно. AM имеет дополнительный smooth reward и backward pass через оценщик; RAM/AM используют base VJP. Равные query/update budgets не означают равный wall time или FLOPs. Фактические счётчики записываются при будущих запусках. Время tiny smoke не является оценкой времени этого pretrain.

`suite.json` задаёт три base seeds и три controller seeds. Начинать следует с одной базы и одной задачи; полная матрица не запускается автоматически. Квантиль, вычисленный заново на другой базе, может задавать другой численный порог. Поэтому агрегатор не должен объединять такие task hashes как идентичную задачу; для чистой межбазовой проверки нужен общий заранее зафиксированный threshold.

## Качество базы и метрики

`validate-base` использует только VAL и проверяет **оба направления**, качество двух оценщиков, долю целевого класса, gap относительно реальных VAL-изображений, SW1, clipping и class-mass TV. Default допуск: class accuracy ≥0.90, gap ≤0.05, SW1 ≤max(3×real-real SW1,0.05), clipping MAE ≤0.02, class TV ≤0.10, evaluator accuracy и каждая указанная class accuracy ≥0.95. Это заранее объявленный, на этой базе ещё не проверенный допуск; изменение thresholds требует отдельного зафиксированного VAL-протокола.

Непрошедшая база выдаёт метрики и exit code 2; fine-tuning отклоняет её. Нельзя заменить проверку `passed=True`: metrics/gates пересчитываются, hash связывает разрешение с конкретными weights/evaluator/data. Smoke checkpoints отклоняются независимо от размера полученного reward.

Далее фиксируются:

- Hard reward, независимый class/attribute success, mean ink/slant и class mass.
- SW1 в признаках **другого** frozen CNN; normalization/projections оценены только на FIT. Эмпирическое одномерное W1 считается точно и для разных размеров выборок.
- Path KL, clipping, конечность, расходы на sampling, VJP, reward и optimizer.
- AUC по train queries, полным query расходам, updates и времени; у GT AUC по нулевой training-query оси не определён.
- Mixed/all-fail/all-success группы и распределение условной вероятности успеха по источникам.
- Фиксированные source→output сетки; failed attempts и конечные outliers сохраняются.

Validation во время обучения не передаёт target-изображения в RL optimizer. TEST открывается только явной финальной evaluation-командой. Исторически этот MNIST TEST уже просматривался в предыдущем исследовании; процедурное разделение нового кода не превращает его в никогда не виденную исследователем выборку.

После настоящих запусков их можно собрать явно, включая ожидаемый, но отсутствующий путь:

```bash
uv run --frozen bridge-mnist summarize \
  --inputs runs/grpo_seed2101/summary.json runs/ea_seed2101/summary.json \
  --output reports/comparison
```

Агрегатор сохраняет missing/failed, учитывает актуальный `status.json` и failure history, не убирает конечные выбросы и сопоставляет методы только по одинаковым base/task/seed bindings. VAL summaries и TEST evaluations не смешиваются. При малом числе seeds выводятся наблюдаемый разброс и число наблюдений, без заявления о доказанном превосходстве.

## Исходное распределение и тильт

Все исходные source-группы сохраняются, включая полностью неуспешные. При фиксированном \(X_0\sim\mu\) идеальная conditional KL-regularized задача даёт

\[
\frac{dQ^*(\tau\mid x_0)}{dP_0(\tau\mid x_0)}
=\frac{\exp(R(X_1)/\beta)}{Z(x_0)}.
\]

Нормировочная константа зависит от source. Это не автоматически глобальный endpoint tilt \(p_0(y)e^{R(y)/\beta}/Z\). Поэтому в этом пакете нет заявления о перенесённом из 2D «точном TSBM corrector» или гарантированном совпадении нового endpoint-распределения с реальным подтипом. Реальные targets, base-quality и сохранение source sampling оцениваются явно.

## Документация и ограничения

- [DSBM.md](docs/DSBM.md): алгоритм, модели, дискретизация и resume.
- [RL.md](docs/RL.md): математические определения и отличия адаптеров от опубликованных алгоритмов.
- [PROTOCOL.md](docs/PROTOCOL.md): доступ к данным, бюджеты, quality gates, seeds и тильт.
- [PROVENANCE.md](data/PROVENANCE.md): происхождение offline subset, hashes и лицензия MNIST.
- [TEST_REPORT.md](reports/TEST_REPORT.md): фактически выполненные проверки этой поставки.

Код распространяется под MIT; dataset имеет отдельную атрибуцию и условия, указанные в `data/PROVENANCE.md`. NPZ содержат все цифры 1/7/9 и ограниченные подвыборки остальных, а не полный ten-class MNIST. Исследовательское качество from-scratch базы, преимущества EA, runtime большого pretrain и переносимость на GPU этой поставкой не установлены.
