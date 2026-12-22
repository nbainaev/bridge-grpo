# MNIST DSBM: код, конфиги и проверка запуска

**22 декабря 2026 года. Подготовлен самостоятельный пакет для предобучения DSBM с нуля и последующего RL fine-tuning. Полноценные исследовательские эксперименты не запускались.** Выполнены 117 unit/integration tests, ограниченный real-MNIST smoke и проверка установки финального wheel.

Основная поставка — `dsbm.zip`. Внутри находится каталог `mnist_dsbm` с модульным Python-пакетом, 18 JSON-конфигами, тестами, математической документацией, `pyproject.toml`, настоящим `uv.lock`, offline MNIST и сохранёнными результатами проверок. В архиве нет pretrained checkpoint, прежнего scaler, сырых траекторий или новых научных результатов. Исторические агрегаты предыдущего пилота сохранены отдельно и помечены как результаты другой модели.

## 1. Что изменено относительно предыдущего пилота

Ранее использовался небольшой готовый SB-Flow checkpoint с неоднородным качеством. Его sampler имел шум, пропорциональный `dt`, и детерминированный последний шаг. Новый пакет не использует его веса или нормировку.

Теперь реализован **DSBM-IMF** по [Diffusion Schrödinger Bridge Matching, Shi et al., Algorithm 1](https://arxiv.org/html/2303.16852v3#S4). Это независимая реализация алгоритма; архитектура и бюджет не выдаются за точное воспроизведение авторского MNIST-эксперимента.

Есть две независимо инициализируемые CNN для forward и backward drift. Начальная coupling независима. В каждом цикле выполняются backward matching, backward rollout от настоящих target-примеров, forward matching на обновлённых endpoint-парах и forward rollout от настоящих source-примеров. При refresh coupling сохраняется соответствующий истинный endpoint-anchor. Внутренние состояния reciprocal bridge сэмплируются аналитически, а не берутся как будто неизменные старые rollout interiors.

Для пары endpoints:

\[
X_t=(1-t)x_0+t x_1+\sigma\sqrt{t(1-t)}\,\epsilon,
\qquad b_{\mathrm{BB}}(X_t,t)=\frac{x_1-X_t}{1-t}.
\]

Backward использует те же формулы со сменой endpoint-ролей и собственным возрастающим elapsed time. Matching-time выбирается на конечной левой сетке `k / steps`; сингулярная точка `t=1` исключена.

| Компонент | Основной конфиг |
|---|---:|
| MNIST изображение | 32×32, 1 канал |
| Нормировка | Фиксированная `2*pixels−1` |
| Forward U-Net | 408 257 параметров |
| Backward U-Net | 408 257 параметров |
| Residual controller | 1 645 параметров |
| Коэффициент диффузии | `sigma=0.4` |
| EM steps | 30 |
| Начальное состояние моделей | Случайные веса |

Динамика использует стандартный Euler–Maruyama:

\[
X_{k+1}=X_k+h b_\phi(X_k,t_k)+\sigma\sqrt h\,\epsilon_k.
\]

Дисперсия каждого шага равна `sigma**2*h`, включая последний. State clipping внутри процесса отсутствует. Переход к `[0,1]` с clipping делается только перед оценщиком и при визуализации; искажение от clipping измеряется.

## 2. Предложенные задачи

| Задача | База | Бинарное терминальное событие |
|---|---|---|
| Основная ink | 1→7 | Класс 7 и mean ink выше 80%-квантили base-generated VAL |
| Rare ink | Та же 1→7 | Класс 7 и mean ink выше 97%-квантили |
| Наклон | Та же 1→7 | Класс 7 и фиксированный right-slant ≥0.15 |
| Другая геометрия | 7→9 | Класс 9 и высокий mean ink |
| Перераспределение классов | 1→смесь 7/9, 50/50 | Принимать только класс 9 |

Mean ink — средняя интенсивность/площадь штриха. Это простой визуальный признак, который можно повысить артефактами или размером цифры, поэтому он сопровождается независимой оценкой качества. Slant определяется интенсивностными моментами: `−cov(u,v)/(var(v)+1e−4)`, где вертикальная координата растёт вниз.

Для RL награда имеет вид

\[
R(y)=\mathbf1\{\arg\max C_R(y)\in\mathcal C\}
     \mathbf1\{a(y)\ge\tau\}.
\]

У задачи выбора класса второй индикатор отсутствует. Оценщик заморожен. Hard-reward интерфейс работает под `no_grad` и возвращает detached 0/1. Никаких промежуточных задачных наград нет. Само расположение reward в конце не делает его недифференцируемым: здесь это обеспечивают индикаторы, argmax и интерфейс вычисления.

Порог фиксируется до сравнения методов на сгенерированных VAL-выходах. Real FIT targets не используются для его подбора. Отдельная новая группа rollout оценивает rare-success: общий успех, долю mixed/all-fail групп и разброс вероятности успеха по источникам. Квантиль на calibration-выборке не означает заданную вероятность успеха для каждого входа.

## 3. Методы fine-tuning

Во всех сравнениях база заморожена, обучается один и тот же малый residual CNN. Его единицы согласованы с sampler:

\[
X_{k+1}=X_k+h b_0+\sigma h v_\theta+\sigma\sqrt h\,\epsilon_k,
\qquad \mathrm{KL}_k=\frac h2\|v_\theta\|^2.
\]

KL суммирует все координаты изображения. Gaussian log-ratio вычисляется с фактической дисперсией перехода, а не с перенесённой из старого sampler константой.

| Метод | Информация при адаптации | Как обозначается |
|---|---|---|
| GRPO-LOO | Только hard terminal reward | Проектный вариант |
| EA-GRPO | Тот же hard reward | Проектная эвристика exploration |
| EA→GRPO | Тот же hard reward | Проектное расписание полного выключения EA |
| DPOK | Тот же hard reward | Адаптация policy/KL objective и локального IS-surrogate |
| Flow-GRPO | Тот же hard reward | Адаптация group-standardized PPO objective |
| RAM-local | Тот же hard reward | Локальный вариант с reference-map VJP из appendix |
| AM | Гладкая награда и её производная | Privileged, отдельная информационная постановка |
| GT matching | Реальные FIT target pixels | Privileged supervised matching |

Литературные источники: [DPOK](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html), [Flow-GRPO](https://arxiv.org/html/2505.05470v1), [Reinforce Adjoint Matching](https://arxiv.org/html/2605.10759v2), [Adjoint Matching](https://arxiv.org/html/2409.08861v5). В документации явно перечислены отличия от опубликованных алгоритмов. RAM-local не выдаётся за основной endpoint-noising RAM, а Flow-GRPO adapter — за полную исходную flow-model процедуру.

EA использует четыре обычных pilot и четыре дополнительных пути для каждого source; при полном провале pilots шум proposals смещается. Полной коррекции behavior importance weights нет, поэтому это **смещённая эвристика**, а не обещанный несмещённый estimator. Исходные группы не удаляются и не пересэмплируются по успеху.

Ground-truth comparator получает реальные TRAIN FIT-изображения с истинной target-меткой, проходящие тот же frozen hard criterion. Порог не изменяется. Обучается тот же controller поверх того же checkpoint через supervised one-sided Brownian matching. Это не второй полный alternating DSBM и не гарантированный upper bound. Число target exposures и дополнительная информация показываются отдельно.

## 4. Бюджеты будущих запусков

Это значения в конфигурациях, а не выполненная работа:

| Этап | Предложенный бюджет |
|---|---:|
| Каждый классификатор | 1 200 updates, batch 128 |
| Один base DSBM | 6 циклов / 12 проекций |
| Первая проекция | 10 000 updates |
| Остальные проекции | По 5 000 updates |
| Всего base updates | 65 000 |
| Matching examples | 4 160 000 |
| Coupling rollouts | 225 280 ×30 steps |
| Один RL/AM метод | 200 batches ×4 sources ×8 paths |
| Training hard queries | 6 400 |
| Updates каждого метода | 800, четыре epochs на свежий batch |
| Дополнительные VAL queries | 2 816 |
| GT matching | 6 400 target exposures, 800 updates |

AM дополнительно вычисляет smooth reward и производные; RAM/AM используют base VJP. Setup, calibration, filtering и evaluation расходы записываются отдельно. Равный query budget не означает равный compute. Длительность полноценного pretrain здесь не измерялась.

`suite.json` содержит три base seeds и три controller seeds. Разброс между controller seeds при одной базе отделён от неопределённости предобучения. Разные task hashes и разные пороги не объединяются в одну задачу: для чистой межбазовой проверки нужен общий фиксированный threshold.

## 5. Протокол качества и данных

Offline NPZ взяты из предоставленного архива и проверены по SHA256. Используются все цифры 1/7/9 и ограниченные подвыборки остальных классов. TRAIN детерминированно делится на FIT/VAL; TEST допускается только для финальной оценки. Оценщики обучаются отдельно на FIT и выбираются по VAL. После этого они заморожены. RL optimizer не принимает target-loader.

Перед запуском адаптации база должна пройти VAL gate в обоих направлениях: class accuracy, gap относительно реальных примеров, SW1 на независимых frozen features, class proportions, clipping и отсутствие нечисловых исходов. Проверяются и оба классификатора. `test_only` checkpoint отклоняется независимо от его метрик.

Основные дальнейшие результаты: hard reward, независимый class/attribute success, feature SW1, path KL, clipping, редкие групповые исходы и AUC по обращениям к оценщику, updates и времени. SW1 для разных размеров выборок вычисляется как точное эмпирическое одномерное W1 по фиксированным направлениям. У oracle query AUC по нулевой training-query оси не определён.

Агрегатор сохраняет missing/failed, failure history и finite outliers, показывает `n`, mean, sample SD и min/max, строит парные разности с GRPO по совпадающим seeds и артефактам. Он не маскирует последнюю неудачную попытку старым успешным summary и не объединяет VAL с TEST.

## 6. Что фактически проверено

**117/117 unit/integration tests прошли, failures=0, errors=0, skipped=0.** Полный список и hashes исходных модулей — `reports/unit_tests.json`. Основные проверки:

- EM variance и стохастический final step; точные Gaussian log-prob/KL.
- Brownian targets, направления времени, alternating coupling refresh и обучение обеих сетей.
- Восстановление optimizer/RNG/cache и совпадающее CPU-продолжение.
- Работа всех адаптеров и GT matching; замороженные base/evaluators; strict binary detached reward.
- Active PPO clipping при нескольких epochs без дополнительных hard calls.
- Отсутствие выдуманного задачного сигнала при all-fail; корректный EA→GRPO switch.
- Data provenance, FIT/VAL/TEST guards, quality admission и защита от перепутанных checkpoints/configs.
- CLI help/plan/dispatch; production U-Net forward на 32×32; проверка числа параметров.
- Агрегация с сохранением неудач, выбросов и корректной единицей seed-неопределённости.

Отдельный smoke на настоящем offline MNIST прошёл **19/19 checks**. Он ограничен 16×16, U-Net width 4, восемью DSBM updates, двумя updates каждого оценщика и одним маленьким батчем каждого метода. Его время внутри функции — примерно **2.45 с** на двух CPU threads. Это не оценка скорости исследовательского pretrain. В данном микробатче hard-reward группы оказались вырожденными, поэтому соответствующие policy weights не изменились; этот факт записан честно. Ненулевые policy updates отдельно проверены синтетическими unit tests. Временные smoke weights удалены.

Финальный wheel собран, установлен в отдельную временную venv без установки dependencies; установленный CLI прошёл help, plan, data audit и import workflow/analysis. `uv lock --check --offline` успешен. Проверенная среда: Python 3.12.16, Torch 2.16.0+cpu, NumPy 2.3.5, Pillow 13.0.0. Core versions Python 3.12 lock соответствуют этой среде. Полная свежая установка зависимостей через `uv sync`, GPU и другие Python runtimes не проверялись.

## 7. Запуск у себя

Из корня распакованного `mnist_dsbm`:

```bash
uv sync --frozen
uv run --frozen python scripts/check.py
uv run --frozen bridge-mnist --threads 2 smoke --output reports/smoke
uv run --frozen bridge-mnist plan --config configs/suite.json
```

Эти команды устанавливают среду, проверяют код и показывают план. Команды настоящего обучения приведены отдельно в README: `train-evaluators`, `pretrain`, `validate-base`, `calibrate-task`, `finetune`, `oracle`, `evaluate`. Автоматического запуска всей матрицы нет.

Математика DSBM находится в `docs/DSBM.md`, формулы каждого RL/AM/RAM/oracle — в `docs/RL.md`, полный протокол — в `docs/PROTOCOL.md`, происхождение данных — в `data/PROVENANCE.md`, подробный отчёт проверок — в `reports/TEST_REPORT.md`.

## 8. Что остаётся научным вопросом

Пакет проверяет реализацию и запуск, но пока не устанавливает качество новой базы, сходимость DSBM, пользу EA, оптимальный метод, достаточность выбранных budgets или runtime полного обучения. Контроллер с фиксированным source распределением также не объявляется точным глобальным TSBM corrector:

\[
\frac{dQ^*(\tau\mid x_0)}{dP_0(\tau\mid x_0)}
=\frac{\exp(R(X_1)/\beta)}{Z(x_0)}
\]

содержит source-dependent normalizer. Это отличается от глобального endpoint tilt с одной константой. Следующий исследовательский этап должен сначала подтвердить качество from-scratch базы, затем сравнить адаптацию на общей задаче. Исторический MNIST TEST уже просматривался ранее; новая процедурная изоляция не делает его никогда не виденным исследователем набором.
