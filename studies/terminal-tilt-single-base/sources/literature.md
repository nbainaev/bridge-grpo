# RL fine-tuning шрёдингеровского моста: источники и границы сравнения

Проверено по первичным источникам 22 декабря 2026 года. Эта записка фиксирует происхождение алгоритмов и необходимые адаптации к текущему эксперименту. Она не утверждает воспроизведение результатов авторов на изображениях и не устанавливает уникальность предлагаемого направления.

## 1. Постановка текущего исследования

После предобучения доступны замороженная модель моста, возможность получать исходные состояния и внешний оценщик конечного результата. Исходный target dataset для fine-tuning недоступен. Под «безградиентной наградой» понимается отсутствие доступа к производной оценщика по изображению или состоянию; параметры модели по-прежнему обучаются градиентным методом.

Пусть замороженный процесс имеет закон \(P\), исходную маргиналь \(p_0\) и фактически генерируемую конечную маргиналь \(q_1\). Требуемый результат адаптации:

\[
q_1^r(y)=\frac{q_1(y)\exp(r(y)/\beta)}{Z},
\qquad
Q^*=\arg\min_{Q:Q_0=p_0,\,Q_1=q_1^r}\mathrm{KL}(Q\|P).
\]

Здесь \(r\) может быть бинарным индикатором. Все оценки выполнения задачи выдаются после получения конечного результата. KL — отдельная регуляризация изменения генератора, а не промежуточный штраф среды.

В опыте 4→2 гауссианы полезно разделять идеальную смесь, использованную при предобучении, и распределение реального checkpoint. Fine-tuning не должен получать сэмплы новой целевой смеси. Для оценки разрешён независимый пул генераций frozen checkpoint, перевзвешенный \(\exp(r/\beta)\). Сравнение с идеальной смесью остаётся дополнительной метрикой ошибки предобучения.

Для бинарной награды конечной силы подавленные моды сохраняют ненулевой вес. Равные награды для двух мод не обеспечивают пропорцию 50/50, если их исходные вероятности различаются. Это следует непосредственно из определения tilt; проверка только процента «успешных» сэмплов недостаточна.

## 2. Проверенная библиография

| Алгоритм | Работа и статус | Первичный источник / авторский код |
|---|---|---|
| TSBM | Kholkin, Burnaev, Korotin. *Tilted Schrödinger Bridge Matching*. Препринт, 2026; принятие на конференцию здесь не подтверждено. | [arXiv 2609.34642](https://arxiv.org/abs/2609.34642), [авторская страница со статусом Preprint](https://akorotin.netlify.app/publication/kholkin-2026-tilted/) |
| RAM | Bergmeister, Jegelka, Nüsken, Domingo-Enrich, Pidstrigach. *Reinforce Adjoint Matching: Scaling RL Post-Training of Diffusion and Flow-Matching Models*. NeurIPS 2026. | [arXiv 2605.10759](https://arxiv.org/abs/2605.10759), [Microsoft Research: venue](https://www.microsoft.com/en-us/research/publication/reinforce-adjoint-matching-scaling-rl-post-training-of-diffusion-and-flow-models/), [код](https://github.com/AndreasBergmeister/ram) |
| DPOK | Fan et al. *DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models*. NeurIPS 2023. | [официальные proceedings](https://papers.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract-Conference.html), [код](https://github.com/google-research/google-research/tree/master/dpok) |
| Flow-GRPO | Liu et al. *Flow-GRPO: Training Flow Matching Models via Online RL*. NeurIPS 2025. | [официальные proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3a10c46572628d58cb44fb705f25cbbf-Abstract-Conference.html), [код](https://github.com/yifan123/flow_grpo) |
| AM | Domingo-Enrich, Drozdzal, Karrer, Chen. *Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control*. ICLR 2025. | [официальные proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/852f50969a9e523ec41d26f2f68bd456-Abstract-Conference.html), [arXiv 2409.08861](https://arxiv.org/abs/2409.08861) |
| CondSNIS | Conditional self-normalized importance sampling, описанный как baseline в Appendix B.3 статьи TSBM. | [TSBM, Appendix B.3](https://arxiv.org/html/2609.34642v1#A2.SS3) |

Отдельный официальный репозиторий **Tilted** TSBM при проверке статьи, авторской страницы и доступного GitHub-профиля [Sergei Kholkin](https://github.com/SKholkin) не найден. Это означает «не подтверждён», а не доказанное отсутствие кода. В Appendix E авторы ссылаются на [dsbm-pytorch](https://github.com/yuyang-shi/dsbm-pytorch) для предобучения изображений. Репозиторий [Twisted Schrödinger Bridge Matching](https://github.com/maxencenoble/twisted-sb-matching) относится к другой работе; совпадение сокращения TSBM не делает его реализацией Tilted TSBM.

## 3. Оригинальный TSBM и адаптация corrector

В [TSBM, §3–4, Eq.15–21](https://arxiv.org/html/2609.34642v1#S4) frozen drift \(b\) дополняется управлением:

\[
dX_t=[b_t(X_t)+\sigma_tu_t(X_t)]dt+\sigma_t dW_t.
\]

AM-контроллер получает терминальный lean-adjoint

\[
\widetilde a_1=-\nabla r(X_1)+h_k(X_1)-h_{\rm old}(X_1),
\qquad
\dot{\widetilde a}_t=-Db_t(X_t)^\top\widetilde a_t,
\]

и минимизирует \(\mathbb E\int\|u_t+\sigma_t\widetilde a_t\|^2dt\). Corrector обучается на endpoint pairs текущего контроллера:

\[
\min_h\mathbb E\|h(X_1)-\nabla_y\log p^R(X_1\mid X_0)\|^2.
\]

При Wiener reference на единичном интервале target равен \(-(X_1-X_0)/\sigma^2\). Target dataset после предобучения не требуется. Теоретическая эквивалентность опирается на корректный исходный мост и сформулированные в статье предположения.

Для нашего policy-gradient алгоритма необходим **скалярный** terminal return. Поэтому выбирается \(h_\psi=\nabla H_\psi\) и используется

\[
r_{\rm eff}(y)=r(y)+\beta[H_{\rm old}(y)-H_k(y)].
\]

Это адаптация параметризации для estimator без градиента reward. Она не является отдельным опубликованным «GRPO-TSBM». Vector-corrector произвольной формы нельзя автоматически интерпретировать как градиент некоторого потенциала. Аддитивная константа потенциала сокращается в advantage.

## 4. Основной RAM и RAM-local — разные режимы

### Основной масштабируемый RAM

В [авторском объяснении RAM](https://bergmeister.ai/ram/) чистый endpoint обозначен \(X_0\), шумовой конец — \(X_1\). После генерации endpoint используется аналитическое noising:

\[
X_t=(1-t)X_0+t\epsilon,\qquad\epsilon\sim\mathcal N(0,I),
\]

\[
L_{\rm RAM}=\mathbb E\left\|v_\theta(X_t,t)-\operatorname{sg}\left[
v_{\rm ref}(X_t,t)+r(X_0)\{\epsilon-X_0-v_\theta(X_t,t)\}
\right]\right\|^2.
\]

Производная reward не нужна. Одному endpoint соответствуют несколько дешёвых noising-сэмплов. Однако главный алгоритм отбрасывает path-cost correction: в общем случае его fixed point лишь в первом порядке по силе reward совпадает с KL optimum. Gaussian noising и соответствующий Bayes bridge-score — существенная часть вывода. Перенос этой формулы на произвольный non-memoryless source-to-target мост не обосновывается одной заменой линейной интерполяции.

[Официальный README](https://github.com/AndreasBergmeister/ram) указывает `scripts/training_sd3.py` как основной алгоритм и содержит конфигурации SD3.5M для GenEval, OCR и PickScore. Это источник реализации image-RAM, а не готовый generic-SB adapter.

### Опубликованный local estimator

[RAM, Appendix C.4–C.6](https://arxiv.org/html/2605.10759v2#A3.SS6) содержит отдельный local вариант с SDE rollout. В наших forward-time обозначениях:

\[
X_{n+1}=X_n+h[b_n(X_n)+\sigma u_n(X_n)]+\sigma\sqrt h\epsilon_n,
\]

\[
V_{n+1}=r_{\rm eff}(X_N)/\beta-
\frac12\sum_{k>n}h\|u_k(X_k)\|^2,
\]

\[
u_n^{\rm target}=
\frac{V_{n+1}}{\sqrt h}(I+hDb_n(X_n))^\top\epsilon_n.
\]

Регрессия идёт в detached target; Jacobian берётся у frozen reference до перехода. Текущий KL cost исключён из suffix, дополнительного \(u_{\rm old}\) в target нет. Поэтому baseline следует подписывать **RAM-local, Appendix C.6, adapted to SB**, а не главным RAM. Local cancellation выводится у continuous-time fixed point с ошибкой дискретизации; finite-step равенство точному policy gradient не гарантировано.

## 5. DPOK и Flow-GRPO как опубликованные RL-контроли

**DPOK** использует online policy gradient для diffusion transitions и KL-регуляризацию относительно pretrained модели; reward gradient не требуется. Это опубликованный представитель обычного policy optimization, который нужен для проверки, даёт ли групповая оценка advantage дополнительную пользу. Источник: [DPOK, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract-Conference.html).

Для bridge с Gaussian steps естественные likelihoods имеют вид

\[
\pi_\theta(X_{n+1}\mid X_n)
=\mathcal N\bigl(X_n+h[b_n+\sigma u_\theta],\sigma^2hI\bigr).
\]

Отсюда выводятся \(\nabla_\theta\log\pi_\theta\) и аналитический step-KL \(h\|u_\theta\|^2/2\). Это наша специализация к данной динамике. Если реализация меняет baseline, time weighting или KL gradient estimator авторов, эти изменения должны быть явно перечислены в отчёте; название DPOK не означает побитовое воспроизведение авторского training script.

**Flow-GRPO** в [§3–4](https://arxiv.org/html/2505.05470#S4) задаёт terminal-only task reward, группы генераций на один condition, нормировку reward по среднему и стандартному отклонению, clipped transition ratios и KL к reference. Обозначая ratio через \(\rho_{in}\):

\[
A_i=\frac{R_i-\overline R}{s_R+\varepsilon},
\qquad
L=-\mathbb E\min[\rho_{in}A_i,
\operatorname{clip}(\rho_{in},1-\eta,1+\eta)A_i]
+\beta\,\mathbb E\mathrm{KL}_n.
\]

Исходная работа также содержит специальный ODE-to-SDE conversion и denoising reduction. Наш bridge уже стохастический, поэтому используется его собственный transition kernel. Корректная подпись — **Flow-GRPO update adapted to SB**, а не полная репликация Flow-GRPO. LOO без деления на std — отдельная исследовательская модификация advantage.

## 6. AM и CondSNIS: два необходимых дополнительных сравнения

В [оригинальном AM, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/852f50969a9e523ec41d26f2f68bd456-Abstract-Conference.html) SOC сводится к регрессии с adjoint target. Для текущей задачи нужен AM-контроллер именно внутри TSBM, с differentiable reward и corrector. Это контроль с дополнительной информацией. Плавная награда похожего смысла не является тем же black-box objective; совпадение конечного критерия оценки не делает доступ к обучающему сигналу одинаковым.

Для CondSNIS каждому фиксированному \(x_0\) генерируются \(K\) кандидатов \(y_j\sim P(\cdot\mid x_0)\), затем выбирается один с вероятностью пропорциональной \(e^{r(y_j)/\beta}\). Этот inference baseline полезен при \(K=8,32,128\); его стоимость равна \(K\) генерациям и \(K\) reward queries на один output. Нужно показывать ESS и долю групп без положительного кандидата.

При \(K\to\infty\) получаем conditional tilt:

\[
q_{\rm cond}(y)=\int p_0(x)
\frac{P(y\mid x)e^{r(y)/\beta}}
{\mathbb E_P[e^{r(X_1)/\beta}\mid X_0=x]}dx.
\]

Он сохраняет каждый вход, но вообще отличается от глобального marginal tilt. Поэтому увеличение \(K\) само по себе не устраняет соответствующий систематический сдвиг. Этот эффект и необходимость corrector должны оцениваться отдельно от эффективности оптимизатора.

## 7. Что обосновывает направление и что ещё предстоит доказать

В [TSBM, §7, Limitations and future work](https://arxiv.org/html/2609.34642v1#S7) авторы прямо указывают требование differentiable reward и называют расширение на nondifferentiable rewards будущим направлением, ссылаясь на RAM. Это конкретное литературное основание для исследования. Оно не доказывает, что только наша работа решает задачу, или что простое присоединение GRPO уже является достаточным научным вкладом.

Проверяемая гипотеза текущего этапа: terminal black-box reward позволяет адаптировать pretrained bridge без target dataset, а bridge-aware correction улучшает соответствие требуемой конечной маргинали при сохранении source distribution. Отдельная гипотеза — выбранный estimator достигает этого при меньшем числе reward queries или вычислений. Первая не следует из второй: высокая награда может сопровождаться потерей одной из разрешённых мод.

Поэтому нужны learning curves и AUC ошибок распределения, endpoint mode masses, разброс по seeds, query/transition/update budgets и wall time. Нужно также измерять frozen-model error и качество corrector на held-out endpoint pairs. Публикационный вывод потребует устойчивости на нескольких source-target couplings и rewards, а затем проверки на настоящей задаче domain translation.
