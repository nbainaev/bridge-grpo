# DSBM-IMF: постановка и реализация

## Статус

Независимая компактная реализация **DSBM-IMF** с порядком проекций Algorithm 1 работы [Shi, De Bortoli, Campbell, Doucet, Diffusion Schrödinger Bridge Matching](https://arxiv.org/abs/2303.16852). Проверен также [репозиторий авторов](https://github.com/yuyang-shi/dsbm-pytorch). Код авторов и старого SB-Flow checkpoint сюда не копировался. Сеть и численные настройки собственные; точное воспроизведение опубликованных MNIST результатов не заявляется.

Два независимых time-conditioned U-Net обучаются с нуля на **FIT** тензорах исходного и целевого распределений. Pretrain строит мост между полными распределениями до выбора подтипа для RL. В этом модуле нет classifier reward. Данные уже должны быть разделены и нормированы загрузчиком.

Опорный процесс: \(dX_t=\sigma dW_t\), горизонт 1, постоянное \(\sigma>0\). Идеальная SB-задача минимизирует KL траекторной меры к опорному процессу при заданных обеих концевых маргиналях. В конечной реализации проекции и интегрирование приближённые; точное совпадение обеих маргиналей и сходимость не предполагаются.

## Время и regression target

Обе сети принимают **elapsed time** \(\tau\), возрастающее от 0 до 1 вдоль своего направления. Для backward физическое время \(t=1-\tau\). При обратном моделировании не следует дополнительно подавать `1-tau` в сеть.

Для физических концов \((x_0,x_1)\) выбираем \((a,b)=(x_0,x_1)\) для forward и \((a,b)=(x_1,x_0)\) для backward. Свежий Brownian reciprocal bridge sample и regression target:

\[
z_\tau=(1-\tau)a+\tau b+\sigma\sqrt{\tau(1-\tau)}\epsilon,
\quad\epsilon\sim\mathcal N(0,I),\qquad
u^\star_\tau=\frac{b-z_\tau}{1-\tau}.
\]

`brownian_bridge_batch` возвращает `state`, `target_drift`, `time`, `physical_time`, `start`, `end`, `noise`. Точка `tau=1` отклоняется, а не скрывается clamp. `sigma` в interpolation и rollout одинаков.

Время равномерно выбирается из левой сетки \(\{0,1/K,\ldots,(K-1)/K\}\): конечная квадратура временного интеграла. При `loss_weighting: none` минимизируется

\[
\mathcal L=\mathbb E\frac{\|b_\theta(z_\tau,\tau)-u^\star_\tau\|^2}{D\sigma^2},\qquad D=CHW.
\]

Деление на размерность — постоянная нормировка supervised loss; оно **не переносится в RL KL**. Опциональный `loss_weighting: endpoint` домножает residual на \(1-\tau\), а квадрат ошибки — на \((1-\tau)^2\). Это другая взвешенная задача для конечной сети; безграничный pointwise minimizer при положительных весах тот же. Вариант не включается неявно.

## Порядок проекций

Первая endpoint coupling — независимая пара из исходного и целевого FIT распределений. Один цикл:

1. Обучить backward drift на Brownian bridge samples текущей coupling.
2. Запустить backward SDE из **реальных target FIT**: новая coupling `(generated_source, real_target)`.
3. Обучить forward drift на новых Brownian bridge samples этой coupling.
4. Запустить forward SDE из **реальных source FIT**: следующая coupling `(real_source, generated_target)`.

После первой проекции пары связаны Markov rollout противоположного направления. Внутренние точки старых rollout не используются как обучающие bridge samples: reciprocal projection заново строит промежуточные точки по двум концам.

В коде coupling генерируется при начале следующей проекции. После последней проекции лишний неиспользуемый кэш не генерируется. `cache_refresh_updates > 0` обновляет кэш внутри проекции той же неизменной противоположной сетью; её hash до/после проверяется. Первая backward проекция при refresh снова получает независимые FIT пары.

`first_projection_updates` задаёт бюджет первой backward регрессии; последующие используют `updates_per_projection`. Параметры каждого направления и его Adam state сохраняются между циклами.

## Sampler и likelihood

`sde.em_rollout` использует стандартный Euler–Maruyama на **всех** шагах:

\[
x_{k+1}=x_k+h b_0(x_k,kh)+\sigma h v_\theta(x_k,kh)
+\sigma\sqrt h\xi_k,\qquad h=1/K.
\]

В pretrain \(v=0\). В RL базовый drift заморожен, только малый residual controller выдаёт \(v\) в единицах диффузионного контроля. Последний шаг имеет ту же дисперсию \(\sigma^2h\), что и остальные. Нет clamp состояния или детерминированного последнего шага. Это отличается от прежнего лёгкого SB-Flow sampler с дисперсией, пропорциональной \(h^2\).

KL управляемого перехода к базовому равен \(h\|v\|^2/2\), с суммой по **всем пикселям и каналам**. Сумма по шагам и ожидание по управляемому процессу дают дискретный path KL. Per-pixel mean не является этим KL.

Для old-policy innovation \(\xi_k\) и \(\Delta v=v_{new}-v_{old}\):

\[
\log\frac{p_{new}(x_{k+1}\mid x_k)}{p_{old}(x_{k+1}\mid x_k)}
=\sqrt h\langle\xi_k,\Delta v\rangle-\frac h2\|\Delta v\|^2.
\]

Если EA использует proposal со сдвинутым шумом, sampler возвращает поданный innovation; proposal importance weight остаётся обязанностью RL метода. Sampler не объявляет proposal исходной политикой и не исправляет веса автоматически.

## Сети, checkpoint и стоимость

`TimeUNet` содержит два пространственных downsampling уровня, bottleneck, skip connections и временные residual blocks. Forward и backward сети раздельные. `ResidualController` — три convolution слоя с временным каналом и нулевым последним слоем; при инициализации он оставляет генератор неизменным.

```python
trainer = train_dsbm(source_fit, target_fit, config,
                     output_dir="runs/pretrain", resume=None,
                     max_projections=None)
loaded = load_checkpoint("runs/pretrain/checkpoint.pt", device="cpu")
drift = loaded.forward_model
```

`max_projections` — верхняя граница **суммарного** количества проекций. Возобновление поддержано на границах проекций. Checkpoint хранит обе сети, оба Adam состояния, частные RNG, счётчики, историю, endpoint cache, metadata, `test_only`, исходную конфигурацию и fingerprints FIT тензоров. Resume с другими FIT данными или несовместимыми настройками отклоняется. Формат старого SB-Flow checkpoint несовместим.

На той же CPU/software конфигурации тестируется побитово одинаковое продолжение после границы проекции. Это не обещание совпадения между разными GPU/версиями. `wall_seconds` включает регрессию и все cache rollout, но не запись checkpoint и подготовку данных; внешний runner дополнительно измеряет полное время команды. NFE выражен числом **образцов × вызовов drift**; optimizer steps записываются отдельно.

## DSBM и RL tilt

Pretrain DSBM и reward fine-tuning — разные задачи. Из этих модулей не следует, что RL controller решает TSBM или точно сохраняет целевую маргиналь base.

При неизменном source и условном KL-regularized RL оптимальный условный path law имеет вид

\[
P^*(d\tau\mid x_0)=\frac{e^{R(\tau)/\beta}P_0(d\tau\mid x_0)}{Z(x_0)}.
\]

Глобальный tilt \(P_0(d\tau)e^{R(\tau)/\beta}/Z\) в общем случае меняет source через множитель \(Z(x_0)\). Нельзя отождествлять их без проверки этого множителя. Этот пакет не переносит 2D формулы корректора на изображения автоматически.

## Проверки

`tests/test_dsbm.py` выполняет ограниченные синтетические проверки, включая две полные пары backward/forward проекций на 8×8. Проверяются variance interpolation и EM, шум последнего шага, отсутствие state clipping, Gaussian ratio, суммирование KL, elapsed time backward, обновление обеих сетей, настоящие anchors, неизменность противоположной сети и точное продолжение после сохранения.

Это проверки реализации и запуска. Они не измеряют качество MNIST, не подбирают гиперпараметры и не являются проведёнными исследовательскими экспериментами.
