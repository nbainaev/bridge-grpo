# Протокол исследования: terminal black-box fine-tuning моста

Дата: 22 декабря 2026 года. Документ описывает реализованный протокол `core.py`, `train.py`, `evaluation.py`, `run_study.py`; численные результаты приведены отдельно. Используется один архивный checkpoint нашей реализации 20-stage DSBM. Это не новый запуск предобучения и не авторская реализация TSBM.

## 1. Мотивация и доступная информация

Предобученный мост уже переносит исходные состояния в целевой домен. После предобучения исходный target dataset недоступен, но доступны source inputs, генератор и внешняя оценка конечного результата. Например, переводчик изображений должен чаще выдавать кошек нужного окраса, получая только ответ «подходит / не подходит».

Black-box reward не означает обучение без градиентов параметров. Запрещена производная оценщика по результату генерации. Все task rewards вычисляются только на endpoint; промежуточного task shaping нет. KL остаётся отдельной регуляризацией генератора. Оригинальный [TSBM, §7](https://arxiv.org/html/2609.34642v1#S7) прямо называет недифференцируемые награды направлением дальнейшей работы. Это мотивирует исследование, но не устанавливает уникальность нашей идеи.

Source — четыре гауссианы с весами 1/4, стандартным отклонением 0.19 и центрами \((-2.6,\pm1.2),(-1.4,\pm1.2)\). Black-box интерфейс:

\[
r(y)=-5\,\mathbf1\{y_2\leq0\},\qquad\beta=1.
\]

Target coordinates известны только evaluator. Optimizer не получает новые target samples, плотности, проекционные квантили или желаемые mode masses.

## 2. Что означает правильный tilt

Пусть \(P\) — фактический frozen sampler, \(q_1\) — его endpoint law. Основной target:

\[
q_1^r(y)=q_1(y)e^{r(y)}/Z,\qquad
\min_{Q:Q_0=p_0,\,Q_1=q_1^r}\mathrm{KL}(Q\|P).
\]

Обычная KL-регуляризованная оптимизация terminal reward при фиксированном source вместо этого даёт conditional tilt:

\[
Q^*(dy\mid x)=P(dy\mid x)e^{r(y)}/Z(x),\quad
Z(x)=\mathbb E_P[e^{r(X_1)}\mid X_0=x].
\]

При зависимости endpoints его конечная маргиналь вообще отличается от \(q_1^r\). Поэтому нужны отдельная проверка conditional bias и bridge corrector; высокий reward не гарантирует нужное соотношение мод.

Основная оценка строится по 65 536 независимым frozen endpoints для каждого из val/test splits с весами \(e^r\). Идеальная исходная GMM и её tilt — дополнительные диагностические targets. У идеальной смеси finite-tilt веса пропорциональны \((e^{-5},e^{-5},1,1)\), то есть примерно \((0.00335,0.00335,0.49665,0.49665)\). Это не строгое удаление двух мод. Actual checkpoint может иметь другие начальные массы; его правильный tilt также не обязан давать 50/50. Ничтожное пересечение Gaussian tails с противоположной полуплоскостью отмечено в metadata evaluator.

## 3. Общая динамика и scalar corrector

Используются 40 Euler steps, \(h=1/40\), \(\sigma=0.75\):

\[
X_{n+1}=X_n+h[b(X_n,t_n)+\sigma u_\theta(X_n,t_n)]
+\sigma\sqrt h\epsilon_n.
\]

Frozen drift — MLP ширины 128; controller — MLP ширины 64 с двумя SiLU-слоями и 4 546 параметрами, нулевой выход при старте. Все методы имеют одну controller architecture.

Corrector параметризован скалярным \(H_a(y)=\varphi(y)^\top a\): пять полиномов и двадцать softplus features. Центр/масштаб калибруются только по frozen generations. Коэффициенты находятся ridge-регрессией, \(\lambda=10^{-3}\):

\[
\min_a\mathbb E\left\|\nabla H_a(Y)-(X_0-Y)/\sigma^2\right\|^2
+\lambda\|a\|^2.
\]

Начальный \(H_0\) оценивается по frozen pairs. Через каждые 25 training batches corrector обновляется по 1 024 новым pairs текущего контроллера. Из [TSBM, Eq.15](https://arxiv.org/html/2609.34642v1#S3) используется scalar terminal return

\[
\widetilde R=r(X_N)+\beta[H_0(X_N)-H_a(X_N)].
\]

Scalar parametrization — адаптация для RL, которому нужны значения return, а не только vector score. Ограниченная feature basis даёт приближённый corrector; точное выполнение marginal constraint не обещается.

## 4. Шесть контроллеров

Обозначим \(c_n=\tfrac12h\|u_{\rm old}(X_n,t_n)\|^2\),
\(V_n=\widetilde R-\beta\sum_{k>n}c_k\),
\(\operatorname{LOO}(v_i)=\frac G{G-1}(v_i-\bar v)\).
Все rollout states и targets при update detached. При \(d_n=\sqrt h(u_\theta-u_{\rm old})\):

\[
\log\rho_n=\epsilon_n^\top d_n-\tfrac12\|d_n\|^2.
\]

1. **DPOK-style SB adapter.** Один on-policy Adam update на batch, terminal LOO advantage без suffix KL; loss \(-A\log\pi_\theta+\beta h\|u_\theta\|^2/2\). Это специализация policy-gradient/KL принципа [DPOK, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html), а не буквальная репликация image training. Практический DPOK surrogate опускает occupancy-gradient KL, как описано в статье.

2. **Flow-GRPO-style SB adapter.** \(A_i=(\widetilde R_i-\overline{\widetilde R})/(s+10^{-4})\), одинаковый для всех timesteps. Loss: отрицательный clipped surrogate с \(\operatorname{clip}(\rho,0.8,1.2)\) плюс \(\beta\,\mathrm{kl\_scale}\,h\|u_\theta\|^2/2\). Основа — [Flow-GRPO, Eq.4–5](https://arxiv.org/html/2505.05470v1#S4); его специальный ODE-to-SDE conversion здесь не нужен. Group standardization меняет эффективную температуру исходной награды.

3. **RAM-local.** Регрессия к \((I+hDb)^\top\epsilon_n\operatorname{LOO}(V_n)/(\beta\sqrt h)\), по [RAM, Appendix C.6](https://arxiv.org/html/2605.10759v2#A3.SS6). Используется frozen reference Jacobian; текущий cost исключён из suffix. Это опубликованный local estimator с finite-step approximation, не основной analytic-noising image-RAM.

4. **GRPO с suffix return.** Тот же clipped surrogate, но \(A_{in}=\operatorname{LOO}(V_{in})\), без деления на std. Текущий KL дифференцируется в loss. Это исследовательская модификация advantage.

5. **EA-GRPO.** Четыре обычных pilot paths; если все неуспешны, ещё четыре пути получают случайный согласованный drift shift амплитуды 3 с sinusoidal time envelope. Успешным exploratory paths добавляется advantage bonus 5. Для них применяется shifted innovation в ratio без behavior importance weight. Это явно **смещённый off-policy surrogate**, без гарантии оптимизации исходного KL objective. Всего остаётся восемь trajectories на input.

6. **AM-TSBM с privileged smooth reward.** Используется \(r_\kappa(y)=-5\operatorname{sigmoid}(-\kappa y_2)\). Терминальная производная \(r_\kappa/\beta+H_0-H_a\) распространяется через frozen drift lean-adjoint; controller регрессирует в adjoint target. Основа — [оригинальный AM](https://arxiv.org/abs/2409.08861) и TSBM. Это иной обучающий oracle с gradient access; итоговые метрики одинаковые.

Дополнительно выполняется **no-corrector ablation** GRPO: fitting вычисляется для равного бюджета, но его результат не применяется. Она не представляется опубликованным baseline.

## 5. Бюджет, tuning и оценка

Каждый основной run: 150 batches × 12 inputs × 8 paths = **14 400 terminal task evaluations**, **576 000 controller SDE transitions**. Шесть corrector refreshes добавляют **245 760 transitions**, всего **821 760**. AM дополнительно использует производные smooth oracle. При \(E\) epochs число optimizer updates равно \(150E\); DPOK имеет \(E=1\). Равенство trajectories не означает равенства Adam updates или wall time: все бюджеты отчётны отдельно.

Общий calibration использует 8 192 frozen paths для нормировки features и 4 096 для initial corrector. Этот общий setup cost отделён от per-method обучения. Evaluation cost также отделён: 1 024 paths в начале и каждые 10 batches, отдельная финальная оценка по 8 192 paths.

Tuning: шесть конфигураций на метод, seeds 31/32, **75 batches**, выбор минимального validation SW1-AUC. Для DPOK меняется LR; Flow-GRPO — LR и KL scale; AM — LR и sigmoid steepness; остальных — LR и epochs. Всего 72 tuning runs. Основное сравнение — десять новых seeds 101–110, шесть методов плюс no-corrector: 70 runs по **150 batches**. У no-corrector используются выбранные параметры GRPO.

**Ограничение:** гиперпараметры выбирались на половинном горизонте. Это может благоприятствовать быстрому началу и не оптимизирует настройки для всех 150 batches. Количество tuning trials одинаково, вычислительные затраты trial различаются. Все десять seeds используют один pretrained checkpoint, поэтому интервалы описывают только неопределённость fine-tuning, не предобучения.

Основные метрики: SW1 по 32 направлениям до actual frozen tilt и нормированный trapezoidal AUC по reward queries и total training transitions; меньше — лучше. Дополнительно: mode-TV, mode masses, hard success, path KL, source-to-output matrix и held-out corrector error. CondSNIS с \(K=8,32,128\) оценивается отдельно как inference baseline с \(K\)-кратной стоимостью; его candidate-index KL не выдаётся за path-law KL.
