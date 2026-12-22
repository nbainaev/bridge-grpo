# Аудит поправки CPU runtime и готовность финальной проверки

## Вывод

Блокирующего нарушения зафиксированного научного протокола не обнаружено.
Поправка в `runtime_amendment.json` соответствует сохранённым оригиналам и
текущим конфигурациям: меняется только поле `threads`, с 2 на 1, у seeds 2102 и
2103. Seed 2101 остаётся с двумя потоками. Число workers — три. Проверка была
read-only относительно моделей, scientific code, данных и training configs;
обучение, inference и reward queries в рамках этого аудита не запускались.

## Проверенные свидетельства

SHA256 всех шести записей верхнего уровня `main_code_lock.json` совпадают:
`core15.py`, `train15.py`, `evaluation15.py`, `oracle15.py`, `task_config.json`,
`design15.json`. Научный код и исходный design не переписаны.

В manifest перечислены ровно 18 изменений: 16 main configs (восемь методов ×
два seeds) и два конфига отдельного длинного oracle. Для каждого изменения:

- Сохранённый оригинал совпадает с `old_sha256` и соответствующим первоначальным
  main/oracle lock.
- Текущий файл совпадает с `new_sha256`.
- Полный словарный diff равен исключительно `threads: 2 → 1`.

Все восемь main configs seed 2101 сохранили оригинальные hashes. Скрипт
`oracle_long15.py` и его seed 2101 config также совпадают с первоначальным
`oracle_long_design_lock.json`. Длинный oracle остаётся отдельной заранее
описанной диагностикой, а не изменением бюджета main.

Manifest датирован **22 декабря 2026, 21:05:52, Москва**. На момент проверки
доступны семь завершённых main JSON: шесть для seed 2101 и DPOK для seed 2102.
У всех неизменный base hash, исходный runner hash, 60 updates, 1920 training
hard queries и 896 evaluation queries. Их фактические configs совпадают с
текущими файлами после добавления dataclass defaults. Отсутствующие в коротком
config поля `clip`, `grad_clip`, `controller_width`, `eval_seed`,
`save_checkpoints` — ожидаемые defaults, не скрытые изменения.

Приближённое начало завершённого DPOK seed 2102, восстановленное как mtime JSON
минус записанная total duration, — 21:17:49.75. Его первый checkpoint также
позже amendment. Это согласуется с изменением allocation до его старта;
mtime-оценка не выдаётся за независимо записанный точный process-start timestamp.

## Что подтверждает timing probe

`results/thread_probe.json` содержит порядок 1/2/2/1, два измерения на каждый
вариант, 32 траектории × 30 шагов, ноль updates и reward queries. Медианы:

| PyTorch threads | Wall time, с | Process CPU time, с |
|---|---:|---:|
| 1 | 4.2303 | 1.2673 |
| 2 | 4.3013 | 3.1556 |

Отношение process CPU time равно 2.4900. Это не ускорение обучения по wall time
в 2.49 раза: wall time почти одинаков, измерения сделаны при конкурентной
нагрузке и на конкретном коротком workload. Общая длительность main и сумма
per-run durations — другие величины.

`results/thread_compatibility.json` показывает точное совпадение normalized и
pixel outputs на восьми фиксированных FIT inputs, конечность и нулевые reward
queries/updates. Этот ограниченный forward check не доказывает побитовую
идентичность всех training trajectories или градиентов при разных allocation.
`threads` означает вызов `torch.set_num_threads`; это настройка PyTorch intra-op,
не обещание, что весь процесс никогда не создаёт других служебных потоков.

## Честность документации

Текущий `report_protocol15.md` уже раскрывает распределение потоков по seeds,
причину поправки, отсутствие reward-driven выбора, сохранение исходных configs
и ограниченный смысл compatibility check. `audit15_claims.md` содержит отдельную
последующую поправку. Его прежний абзац «три workers по два потока» описывает
исходный план и должен читаться вместе с этой поправкой.

В итоговом комплекте нельзя цитировать историческое утверждение
`design15.json` «all main configs fixed» без исключения для runtime amendment.
Научные параметры, данные, updates и query budgets остались зафиксированы;
runtime config действительно изменён после начала серии. Также seed и число
потоков теперь связаны: сравнения методов внутри seed имеют одинаковый
allocation, но межseed-разброс потенциально включает численные различия
исполнения. Эти уточнения не требуют менять или повторять обучение.

Отдельная деталь для финальной интерпретации: `analyze15.py` использует два
PyTorch-потока для matched frozen-base evaluation. Одинаковые inputs/noise
seeds сохраняют парность задания, но для seeds 2102/2103 нельзя дополнительно
утверждать идентичность allocation с controller evaluation или побитовую
идентичность backend execution. Повторные вычисления для этого аудита не нужны.

## Checklist финального аудита после завершения

1. Проверить ровно 24 main попытки, восемь методов × три seeds; не исключать
   failed runs или конечные outliers. Длинный oracle хранить отдельно.
2. Проверить scientific hashes, оригиналы configs и все разрешённые runtime
   diffs. Сравнивать record configs с нормализованными defaults, а не наивно с
   коротким JSON. Не смешивать raw-file SHA задачи и canonical-JSON SHA record.
3. Сверить общий frozen base, 1645 trainable parameters, source pool и
   initialization hashes внутри каждого seed.
4. Для completed RL/AM проверить 60 updates, 1920 hard-scored trajectories,
   55 680 stochastic и 1920 deterministic rollout transitions. Отдельно сверить
   дополнительные RAM/AM VJP, AM smooth queries и реальные oracle exposures.
5. Проверить trace 0/20/40/60, 128 evaluation samples на checkpoint и 384 final
   samples, общие evaluation inputs внутри seed и источники matched base.
6. Пересчитать AUC из сохранённых JSON: у GT query AUC отсутствует, у AM hard
   query AUC диагностический, full-budget AUC не выдумывается для failure.
   Time AUC не считать сравнением при едином wall-clock deadline.
7. Проверить расписание EA→GRPO и первые десять общих EA batches; совпадение
   scalar logs не приравнивать к проверке всех тензоров весов.
8. Сверить aggregate/CSV/таблицы с индивидуальными records, uncertainty по трём
   controller seeds и полное сохранение экстремальных KL/SW1/quality outcomes.
9. Проверить, что итоговый отчёт и архив содержат runtime amendment, исходные
   locks, тестовую историческую оговорку и ограничения global tilt/TSBM.

Финальная проверка всех 24 записей на этом этапе ещё не выполнена: серия
продолжалась. Этот документ не утверждает её завершения или итогового
превосходства какого-либо метода.

## Дополнение: что сравнивается при одном update

Повторная проверка train15.py подтверждает: каждый batch свежий, current policy
в момент единственного gradient evaluation совпадает с old policy. Поэтому
$\rho=1$, clipping неактивно, а

\[
\left.\nabla_\theta\rho_\theta\right|_{\theta=\theta_{\rm old}}
=\left.\nabla_\theta\log\pi_\theta\right|_{\theta=\theta_{\rm old}}.
\]

При одинаковом advantage score-function части DPOK и clipped GRPO имеют один
градиент в этой точке; явный текущий KL у них также одинаков. В реализации
единственное различие этих advantages:

\[
A_k^{\rm DPOK}=\operatorname{LOO}(R),\qquad
A_k^{\rm GRPO}=\operatorname{LOO}
\left(R-\beta\sum_{\ell>k}\tfrac12\|u_\ell\|^2\right).
\]

При нулевом начальном контроллере future KL равен нулю, и первые градиенты
совпадают при общей случайности. Если будущая control cost мало различается
внутри source-группы, LOO почти убирает и её вклад: близость DPOK и GRPO-LOO в
таком режиме ожидаема. Это не тождество на всём обучении: future-KL term и
последующая динамика Adam могут приводить к расхождениям. Flow-GRPO дополнительно
стандартизует reward и поэтому не сводится к той же шкале advantage.

В README.md, methods15.md, report_protocol15.md, design15.json и предыдущих
audit-документах явно указано, что multi-epoch PPO/trust-region reuse не
проверяются. В шаблоне report15.py полного сравнения PPO-алгоритмов также не
заявлено. При публикации численной секции отдельно следует сохранить эту
оговорку рядом с названиями адаптеров. Близкие результаты не означают, что
полные опубликованные DPOK/GRPO/PPO recipes эквивалентны.

## Дополнение: source heterogeneity, mixed groups и тильт

Обозначим $p(x)=P_0(R=1\mid X_0=x)$, $\bar p=\mathbb E_\mu p(X_0)$.
Для $G$ условно независимых продолжений одного источника вероятность получить
разные бинарные награды в группе равна

\[
P_{\rm mixed}
=1-\mathbb E_\mu\!\left[(1-p(X_0))^G+p(X_0)^G\right].
\]

Она не определяется одной маргинальной долей $\bar p$. Для $G\ge2$ выпуклость
подынтегрального выражения даёт

\[
P_{\rm mixed}\le 1-(1-\bar p)^G-\bar p^G.
\]

Правая часть соответствует однородному $p(x)$; heterogeneity способна заметно
уменьшить число информативных групп. Это population-формула при указанной
условной независимости, а не точное тождество для небольшой эмпирической серии.

В существующем source_tilt_diagnostic.json использованы те же 64 validation
группы × 8 paths, без новых reward calls. При $\bar p=18/512$ однородная формула
даёт 24.90% mixed groups, наблюдалось 7.81%. Из 18 успешных paths 14 (77.78%)
пришлись всего на два источника; хотя успех был у шести source-групп,
эмпирический source ESS после hard acceptance равен 3.12 против исходных 64.
Это иллюстрация концентрации при гипотетическом rejection/reweighting; сам
RL sampler продолжает выбирать исходные примеры равномерно.

Независимая по смыслу диагностика ink_variation.json содержит 16 validation
источников × 8 продолжений: средний within-source SD mean ink — 0.00473,
медианный — 0.00483, SD source means — 0.01572. У 10/16 источников среднее
значение ниже порога более чем на три их sample SD. Это согласуется с сильной
зависимостью атрибута от входа. Однако восемь продолжений мало для оценки
хвостов; «три SD» не является Gaussian tail bound. Кроме того, ink — только
атрибут, тогда как полный reward включает ещё классификацию. В исходной
диагностике 128 attribute evaluations, ноль hard-reward queries и updates;
для этого дополнения никаких новых генераций не выполнялось.

Та же heterogeneity объясняет различие целей. Для бинарного reward

\[
Z(x)=1-p(x)+p(x)e^{1/\beta},\qquad
\frac{dP^*_{\rm fixed\ source}}{dP_0}(\omega)
=\frac{e^{R(X_N)/\beta}}{Z(X_0)}.
\]

Глобальное совместное перевзвешивание без условного знаменателя меняет source
marginal пропорционально $\mu(dx)Z(x)$, тогда как fixed-source objective
сохраняет $\mu$. Поэтому его выходная маргиналь вообще отличается от
$\nu_{\rm global}(dy)\propto e^{R(y)/\beta}\nu_0(dy)$.
Это не доказательство принципиальной недостижимости global target при
фиксированном source: другая coupling/two-marginal процедура может решать
отдельную задачу. И это не доказательство $p(x)=0$ для источников без успеха
в восьми samples. Вывод ограничен различием objectives и наблюдаемой
неоднородностью; полнота TSBM или успех image-corrector не заявляются.

## Финальный аудит завершённой main-серии

После завершения pipeline проверены **все 24/24 main records**. Все имеют
status completed; численных failures и пропущенных попыток нет. Машинный
результат сохранён в [results/audit_final15.json](results/audit_final15.json);
воспроизводимый auditor — [audit_records15.py](audit_records15.py).
Проверены 1787 условий согласованности, нарушений не найдено. Это проверки
сохранённых файлов/метаданных/арифметики, а не 1787 новых экспериментов.

Подтверждены неизменность всех scientific/task/design hashes, исходных
checkpoint/scaler bytes и разрешённые runtime diffs. Все record configs
соответствуют текущим файлам после добавления dataclass defaults; у всех
внутри seed одинаковы initialization hash и allocation. Общая база имеет
один неизменный recorded state hash, контроллер — 1645 параметров.

По архивным TRAIN labels/original indices независимо восстановлены 5394 FIT
source-идентичности и их hash. Все 471 oracle identity входят в FIT и имеют
истинный label 7; их hash совпадает во всех oracle records. Сам атрибут и
приём frozen classifier повторно не вычислялись: проверены сохранённые
результаты предшествующего отбора, partition, threshold и связанные counters.

| Счётчик всей main-серии | Подтверждённое значение |
|---|---:|
| Optimizer updates | 1440 |
| Training hard-scored trajectories | 40 320 |
| Из них hard queries для обучения RL | 34 560 |
| Из них диагностические hard scores AM | 5760 |
| Evaluation hard queries | 21 504 |
| Дополнительные smooth evaluations AM | 5760 |
| Target-image exposures GT matching | 5760 |
| Classifier calls при подготовке GT subsets | 1443 |
| Rollout transitions при обучении | 1 209 600 |
| Base forward examples при обучении | 1 434 240 |
| Дополнительные base VJP examples | 218 880 |

У каждого завершённого RL/AM run ровно 60 updates, 1920 hard-scored trajectories
и 896 evaluation queries. GT matching имеет те же 60 updates, 1920 target
exposures и ноль training reward queries. Его query AUC остаётся undefined.
Во всех 24 запусках AUC пересчитаны непосредственно по сохранённым traces:
расхождений нет. Learning-curve/final sample counts, query/time axes и
source hashes внутри seed согласованы. Saved checkpoints 20/40/60 и final
присутствуют; их модели при аудите не десериализовывались.

Расписание EA→GRPO соответствует объявленному. Первые десять EA и EA→GRPO
batches имеют точное совпадение проверяемых scalar/index logs во всех трёх
seeds; это не независимая проверка промежуточных тензоров весов. Все finite
конечные значения, в том числе потенциальные outliers, остаются в исходных
records и в audit summary.

Точный main pipeline wall time равен **5344.343835772001 с**. Сумма training
durations составляет 10949.485 с, evaluation durations — 4645.097 с;
сумма total durations отдельных процессов — 15636.384 с. Эти суммы не
приравниваются ни к wall time всей серии, ни к измеренному CPU time.

Данный финальный аудит относится только к завершённому main. Отдельный
400-update oracle и последующие plots/analysis/packaging здесь не объявляются
завершёнными или проверенными. Новых моделей, генераций, optimizer updates
и reward calls в ходе аудита не было. Ранее описанные ограничения
checkpoint/TSBM, PPO, evaluator uncertainty, TEST exposure и runtime allocation
сохраняются независимо от успешного прохождения проверок файлов.
