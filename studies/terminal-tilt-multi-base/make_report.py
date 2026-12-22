"""Render the completed study from validated aggregate results only."""
import json,statistics,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
NAMES={'dpok':'DPOK','flow_grpo':'Flow-GRPO objective','ram_local':'RAM-local',
       'grpo':'GRPO-LOO','ea_grpo':'EA fixed','ea_anneal':'EA → GRPO','am':'AM, smooth oracle'}
ORDER=list(NAMES)

def main():
    s=json.loads((ROOT/'results/summary.json').read_text())
    selected=json.loads((ROOT/'results/selected.json').read_text())
    methods=s['main']['per_method'];pairs=s['main']['paired'];mech=s['mechanism']
    raw_main={m:[json.loads(p.read_text()) for p in (ROOT/'results/main').glob(m+'_b*.json')]
              for m in ORDER}
    good_main={m:[r for r in rows if r.get('status')!='failed'] for m,rows in raw_main.items()}
    med_auc={m:statistics.median(r['auc_sw1_queries'] for r in rows) for m,rows in good_main.items()}
    med_final={m:statistics.median(r['final']['sw1'] for r in rows) for m,rows in good_main.items()}
    def metric(m,k): return methods[m]['metrics'][k]['grand_mean']
    def range_metric(m,k):
        z=methods[m]['metrics'][k];v=[x['mean'] for x in z['per_base'].values()]
        return f"{z['grand_mean']:.4f} [{min(v):.4f}; {max(v):.4f}]"
    def interval(x): return f"{x['mean']:+.4f}; 95% CI [{x['ci95_low']:+.4f}; {x['ci95_high']:+.4f}]"
    table='| Метод | Завершено | AUC: среднее [диапазон баз] | AUC: медиана runs | Конечный SW1: среднее [диапазон баз] | SW1: медиана runs | Верхняя область |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for m in ORDER:
        table+=f"| {NAMES[m]} | {methods[m]['completion']['successful']}/30 | {range_metric(m,'auc_sw1_queries')} | {med_auc[m]:.4f} | {range_metric(m,'final_sw1')} | {med_final[m]:.4f} | {100*metric(m,'final_upper'):.2f}% |\n"
    base_table='| Метод | AUC base401 | AUC base402 | AUC base403 |\n|---|---:|---:|---:|\n'
    for m in ORDER:
        v=methods[m]['metrics']['auc_sw1_queries']['per_base']
        base_table+=f"| {NAMES[m]} | {v['401']['mean']:.4f} | {v['402']['mean']:.4f} | {v['403']['mean']:.4f} |\n"
    pair_table='| Парное сравнение, левый минус правый | Оба завершены | AUC: разность и CI по 3 базам | Конечный SW1: разность и CI по 3 базам |\n|---|---:|---:|---:|\n'
    reliability_table='| Сравнение | Победы левого по AUC среди общих завершений | Только левый завершён | Только правый завершён | Оба failed |\n|---|---:|---:|---:|---:|\n'
    for key in ['ea_grpo_minus_grpo','ea_grpo_minus_ram_local','ea_anneal_minus_grpo','ea_anneal_minus_ram_local','ea_anneal_minus_ea_grpo']:
        p=pairs[key];states=list(p['failure_aware_by_base'].values())
        total=lambda k:sum(v[k] for v in states)
        pair_table+=f"| {NAMES[p['left']]} − {NAMES[p['right']]} | {total('both_completed')}/30 | {interval(p['metrics']['auc_sw1_queries']['cluster_level'])} | {interval(p['metrics']['final_sw1']['cluster_level'])} |\n"
        reliability_table+=f"| {NAMES[p['left']]} / {NAMES[p['right']]} | {total('both_completed_left_lower_auc')}/{total('both_completed')} | {total('left_completed_right_failed')} | {total('left_failed_right_completed')} | {total('both_failed')} |\n"
    mechanism_table='| Диагностический вариант | AUC, mean ± controller CI | Конечный SW1 |\n|---|---:|---:|\n'
    for label in ['ea_full','ea_drift_only','split_only','grpo_matched','ea_warm']:
        m=mech['per_label'][label];a=m['metrics']['auc_sw1_queries'];f=m['metrics']['final_sw1']
        mechanism_table+=f"| {m['name']} | {a['mean']:.4f} ± {a['ci95_half_width']:.4f} | {f['mean']:.4f} ± {f['ci95_half_width']:.4f} |\n"
    bonus=mech['paired']['ea_full_minus_ea_drift_only']['metrics']['auc_sw1_queries']
    drift=mech['paired']['ea_drift_only_minus_split_only']['metrics']['auc_sw1_queries']
    split=mech['paired']['split_only_minus_grpo_matched']['metrics']['auc_sw1_queries']
    params='| Метод | LR | Epochs/batch | Дополнительные параметры |\n|---|---:|---:|---|\n'
    for m in ORDER:
        p=selected[m]['parameters'];extra={k:v for k,v in p.items() if k not in ['lr','epochs']}
        if m=='ea_anneal': extra.update(ea_start=25,ea_end=50)
        params+=f"| {NAMES[m]} | {p['lr']} | {p['epochs']} | {extra} |\n"
    mode_table='| База | Массы исходного выхода | Массы требуемого тильта | SW1 базы к ideal GMM |\n|---|---|---|---:|\n'
    for b in ['401','402','403']:
        q=json.loads((ROOT/'bases'/b/'evaluation_refs.json').read_text())['splits']['test']
        a='/'.join(f'{100*v:.2f}' for v in q['actual_base_mode_masses']);z='/'.join(f'{100*v:.2f}' for v in q['actual_tilt_mode_masses'])
        mode_table+=f"| {b} | {a}% | {z}% | {q['sw1_base_vs_ideal']:.4f} |\n"
    trigger='| Вариант | Batches1–25 | 26–49 | 50–100 | 101–300 |\n|---|---:|---:|---:|---:|\n'
    for m in ['ea_grpo','ea_anneal']:
        w=methods[m]['diagnostic_windows']
        trigger+=f"| {NAMES[m]} | "+' | '.join(f"{100*w[k]['metrics']['exploration_trigger_fraction']['grand_mean']:.3f}%" for k in ['1_25','26_49','50_100','101_300'])+' |\n'
    reductions={m:100*(1-metric('ea_grpo','auc_sw1_queries')/metric(m,'auc_sw1_queries')) for m in ['grpo','ram_local']}
    warm=pairs['ea_anneal_minus_ea_grpo']['metrics']['auc_sw1_queries']['cluster_level']
    warm_claim=('У warm-start AUC ниже на всех трёх базах.' if pairs['ea_anneal_minus_ea_grpo']['metrics']['auc_sw1_queries']['lower_error_base_count']==3
                else 'Warm-start не имеет одинакового преимущества по AUC на всех трёх базах.')
    failure_rows=[];recorded_queries=0
    for phase in ['tune','main','mechanism']:
        for path in (ROOT/'results'/phase).glob('*.json'):
            run=json.loads(path.read_text())
            if run.get('status')=='failed':
                f=run['failure'];recorded_queries+=f['queries']
                failure_rows.append(f"| {phase} | {path.stem} | {f['batch']} | {f['queries']} | {f['message']} |")
            else: recorded_queries+=run['query_count']
    failure_table='| Фаза | Конфигурация/seed | Batch сбоя | Scored paths до сбоя | Причина |\n|---|---|---:|---:|---|\n'+'\n'.join(failure_rows)
    first_batch={}
    for label in ['ea_full','ea_drift_only','split_only']:
        rows=[json.loads((ROOT/'results/mechanism'/f'{label}_s{seed}.json').read_text())['batch_diagnostics'][0]
              for seed in range(41,49)]
        triggered=sum(round(x['exploration_trigger_fraction']*12) for x in rows)
        successes=sum(round(x['exploration_success_fraction']*12*4) for x in rows)
        all_failed=sum(round(x['all_fail_group_fraction']*12) for x in rows)
        first_batch[label]=dict(pilot_failed_groups=triggered,proposal_paths=4*triggered,
            proposal_successes=successes,proposal_success_fraction=successes/(4*triggered),
            groups_with_at_least_one_proposal_success=triggered-all_failed,
            group_success_fraction=(triggered-all_failed)/triggered,
            note='Descriptive count from first batch before any controller update, one legacy base.')
    assert first_batch['ea_full']==first_batch['ea_drift_only']
    (ROOT/'results/first_batch_mechanism.json').write_text(json.dumps(first_batch,indent=2))
    before=first_batch['split_only'];after=first_batch['ea_full']
    vec=json.loads((ROOT/'results/vectorization.json').read_text())
    vector_table='| База | Состояние controller | Доля fail groups | Отношение SDE transitions | Sequential/speculative time |\n|---|---|---:|---:|---:|\n'
    for row in vec['rows']:
        vector_table+=f"| {row['base_id']} | {row['controller']} | {100*row['failed_group_fraction']:.2f}% | {row['sde_transition_ratio']:.3f} | {row['ratio_mean_seconds']:.3f}× |\n"
    main_counts=s['attempt_counts']['main'];mechanism_counts=s['attempt_counts']['mechanism']
    task_definition=r'''### Постановка задачи

Пусть \(P_b\) — закон путей предобученного моста с исходной маргиналью \(\mu\), а \(\nu_b\) — его фактическая выходная маргиналь. При fine-tuning доступны входы из \(\mu\), генерации модели и терминальный оценщик; исходные target-данные не используются оптимизаторами. Основная целевая маргиналь:

\[
R(y)=-5\,\mathbf 1\{y_2\le0\},\qquad
\nu_b^R(dy)=\frac{e^{R(y)/\beta}}{Z_b}\nu_b(dy),\qquad \beta=1.
\]

Цель bridge-адаптации — сохранить исходную маргиналь и приблизить выход к этому тильту, выбирая близкий к базе закон путей. Простая оптимизация reward−path-KL при фиксированном источнике в общем случае даёт условный тильт для каждого входа, а не требуемый глобальный тильт выходной маргинали. Поэтому используется общий для методов приближённый TSBM corrector. Его конечномерная реализация не гарантирует точное достижение маргинального ограничения.

Обучаемая добавка к замороженному drift задаёт дискретный процесс

\[
X_{n+1}=X_n+h\big[b_b(X_n,t_n)+\sigma u_\theta(X_n,t_n)\big]
        +\sigma\sqrt h\,\epsilon_n,\qquad
h=1/40,\quad \sigma=0.75.
\]

У всех методов одинаковые 4 546 обучаемых параметров контроллера. Задачная награда выдаётся только в конце, её градиент не вычисляется. Условный Gaussian KL шага \(h\|u_\theta\|^2/2\) учитывается как отдельный регуляризатор. Единственное исключение по доступу к reward-градиенту — явно выделенный AM со сглаженной наградой. Полные формулы всех objectives и corrector находятся в [methods.md](methods.md).
'''
    report=f'''# RL fine-tuning диффузионных мостов: исследование 14

**22 декабря 2026. Новая серия: 144 tuning attempts (141 завершённая тренировка и3 численных сбоя), 210 основных и40 диагностических запусков; три новых независимо предобученных DSBM.**

## 1. Вопрос и краткий результат

Проверяли, переносится ли ранний эффект EA на независимо обученные мосты, можно ли после него полностью перейти к обычному GRPO и необходим ли дополнительный exploration bonus. Все численные результаты ниже взяты из завершённых запусков и проверены по конфигам/бюджетам.

Файнтюнинг выполнен через одинаковый trainable residual controller поверх замороженного base drift. Это общее ограничение ёмкости для всех сравниваемых алгоритмов, а не переобучение всех параметров базового DSBM.

Средний AUC ошибки среди завершённых запусков EA fixed составляет {metric('ea_grpo','auc_sw1_queries'):.4f}; у GRPO — {metric('grpo','auc_sw1_queries'):.4f}. Описательное относительное уменьшение составляет {reductions['grpo']:.1f}%; это не ускорение wall-clock. У RAM-local средний AUC {metric('ram_local','auc_sw1_queries'):.4f} определяется редким сильным выбросом, поэтому рядом обязательно приводится медиана {med_auc['ram_local']:.4f}. Интерпретировать отношение этих средних как сотни раз более быстрое обучение EA было бы неверно.

Основная серия: **{main_counts['successful']}/{main_counts['attempts']} завершённых запусков**, численных сбоев{main_counts['failed']}. Диагностика механизма: {mechanism_counts['successful']}/{mechanism_counts['attempts']}. Ни один неудачный тестовый seed не заменён новым; настройки после начала main не менялись.

Для EA→GRPO AUC равен {metric('ea_anneal','auc_sw1_queries'):.4f}. {warm_claim} Парная разность warm−fixed: {interval(warm)}. Точность финала рассматривается отдельно: отсутствие статистически убедительного различия не является доказательством эквивалентности.

{task_definition}

## 2. Что изменилось по сравнению с исследованием13

1. Добавлены три независимо обученных base checkpoints, вместо единственного сохранённого моста. Исходная задача та же: четыре гауссовы моды и терминальный бинарный оценщик.
2. Горизонт fine-tuning увеличен с150 до300 batches. Настройки выбирались тоже на300 batches; исчезла прежняя разница между коротким tuning и полным обучением.
3. Каждый из шести настраиваемых методов получил12 конфигураций ×2 validation seeds. Для RAM/GRPO/EA расширен диапазон LR до.008 и epochs до8. Для Flow-GRPO проверены KL scales от.001 до3, с сохранением прежней конфигурации в сетке. Конфигурации с численным сбоем хотя бы на одном validation seed не могли быть выбраны.
4. Tuning использовал только старый checkpoint. Новые базы не участвовали в подборе RL hyperparameters. На каждой новой базе проведено10 controller seeds с одинаковыми seeds между методами.
5. EA→GRPO использует те же выбранные LR/epochs, что fixedEA. Его расписание25→50 зафиксировано до основных запусков, без дополнительного поиска по тесту.

Новый протокол предобучения длиннее старого и использует стратифицированные mode draws; это не чистое изменение только случайного seed относительно study13. Внутри новой основной серии все методы используют одинаковые три базы.

## 3. Основные результаты

В квадратных скобках — **минимальное и максимальное среднее по трём базам**, не доверительный интервал. На каждую базу выделено10 controller seeds; если run численно провалился, accuracy вычисляется только по остальным с явным учётом этого сбоя. Общее среднее даёт базам равные веса.

Столбец завершения учитывает все30 попыток. При наличии численных сбоев соответствующие accuracy-метрики условны на завершение и могут быть смещены отбором устойчивых seeds; неудачные runs не заменяются и не получают выдуманного конечного SW1. Если все30 runs завершены, такого отбора нет.

{table}

Медианы — описательные показатели по завершённым controller runs, не новый критерий выбора настроек и не замена заранее выбранного среднего AUC. При RAM с29 завершениями числа runs по базам немного различаются; средние выше по-прежнему дают трём базам равные веса.

### Редкие выбросы нельзя скрывать средним или медианой

У RAM, base402/seed209, AUC равен1395.2304: SW1 временно поднимался до20925.58 на batch260, затем финальная ошибка вернулась к0.10698. Это **завершённый, конечный, но неустойчивый run**, он сохранён в среднем. Другой RAM run, base402/seed204, численно разошёлся на batch130; его финальный AUC не определён.

У GRPO, base402/seed204, финальный SW1 равен3.41234 и pathKL77956.5; это также конечный результат, не исключённый из таблицы. Поэтому средний финал GRPO существенно хуже его медианы. Эти выбросы показывают ограничение подбора по двум validation seeds, особенно для агрессивных LR/epochs. Они не доказывают, что устойчиво настроенные RAM/GRPO не способны конкурировать с EA.

У GRPO, base403/seed202, на batch153 зарегистрирована бесконечная норма градиента в операции gradient clipping. Такой эпизод может влиять на обновление: при бесконечной норме коэффициент clipping становится нулевым. Это предупреждение о численной устойчивости, а не исключительно проблема отображения метрики. Loss, сохранённые endpoint metrics и конечная модель остались конечными; по принятому критерию завершения run сохранён в таблице с явным warning. Повтор с теми же seed/config восстановил запись после ошибки JSON-сериализации; поведение clipping и optimizer не изменялось, повтор не учитывается как независимый результат.

SW1 — sliced Wasserstein1 по32 фиксированным направлениям до тильта фактической замороженной модели. AUC — нормированная трапецеидальная площадь по числу training terminal evaluations; меньше лучше. Кривые оцениваются по1024 отдельным входам в16 точках; финал — по8192 свежим входам. Величины AUC и конечного SW1 имеют различную Monte Carlo погрешность.

{base_table}

![Основные графики](bridge14.png)

![Все завершённые запуски и численные выбросы](stability.png)

### Парные различия и неопределённость

Сначала для каждого checkpoint усредняются разности между методами по одинаковым controller seeds. Затем вычисляется exploratory Student-t интервал по **трём независимым base-level разностям**, df=2. Это ограниченная внешняя репликация. Нельзя представлять30 controller runs как30 независимо предобученных мостов.

{pair_table}

Сравнения точности при сбоях условны на завершение обоих методов; неопределённые AUC не подменены штрафом. Отдельный описательный учёт всех пар:

{reliability_table}

Полные per-base mean/SD, условные интервалы по controller seeds, оценки последней трети кривой и все парные различия доступны в `results/summary.json` и CSV. Интервалы не включают всю неопределённость конечного evaluation reference. Множественные сравнения являются исследовательскими, без заявления подтверждённого универсального превосходства.

## 4. Что именно выключается у EA

В старой серии доля групп, запускавших exploration, была22.8% на batches1–25 и1.9% на26–50, затем ноль во всех10 seeds. Поэтому утверждение, что fixedEA обязательно продолжал применять shifted sampling до конца, было бы неверным.

При этом остаётся другая схема advantage: у EA четыре pilot trajectories используют LOO4, а оставшиеся четыре — средний pilot return. Обычный GRPO использует LOO8. Простое обнуление amplitude/bonus не превращает EA в стандартный GRPO.

Новый warm-start полностью сохраняет EA на1–25, линейно уменьшает amplitude и bonus на26–49 и с50 выполняет обычный GRPO: одна vectorized rollout, исходные innovations, LOO8. Состояния Adam и корректора сохраняются.

Фактические средние доли групп с exploration trigger в новой основной серии:

{trigger}

Для warm-start поздний ноль задан расписанием. Для fixedEA он, если появляется, возникает из самого успеха обычных pilots. Проверяется именно реальная активация, а не только номинальный коэффициент расписания.

EA остаётся смещённым surrogate в те моменты, когда используются exploratory paths без полной поправки поведения. Последующий on-policy sampling не доказывает строгую сходимость к точному исходному optimum: остаются PPO clipping, повторные epochs и приближённый corrector.

## 5. Причинная диагностика: нужен ли bonus

Отдельно на старой validation базе выполнены8 новых controller seeds. Все варианты используют одинаковые LR/epochs выбранного EA; дополнительного tuning не было. Это наши диагностические абляции, а не новые опубликованные baseline-модели.

{mechanism_table}

Парные AUC-разности на одной фиксированной базе:

- FullEA − drift-only: **{interval(bonus)}**.
- Drift-only − split-only: **{interval(drift)}**.
- Split-only − GRPO с тем же optimizer: **{interval(split)}**.

Первое сравнение изолирует бонус при сохранённых exploratory sampling и grouping. Второе проверяет возмущение drift при сохранённой схеме4+4. Третье проверяет саму схему baseline. Их результаты не доказывают перенос механизма на другие задачи; новые базы использовались для основной серии, а не для выбора абляций.

### Exploration до любого обновления

По первым batches восьми диагностических seeds имеется{after['pilot_failed_groups']} групп, в которых все4 pilots провалились. На тех же начальных состояниях и случайных innovations обычные последующие предложения дали{before['proposal_successes']}/{before['proposal_paths']} успехов ({100*before['proposal_success_fraction']:.2f}%), а предложения со случайным drift —{after['proposal_successes']}/{after['proposal_paths']} ({100*after['proposal_success_fraction']:.2f}%). Доля таких групп, получивших хотя бы один успех, изменилась с{100*before['group_success_fraction']:.2f}% до{100*after['group_success_fraction']:.2f}%.

FullEA и drift-only дают здесь одинаковые исходы: bonus ещё не мог повлиять на модель. Это описательная проверка механизма на одной базе, без утверждения независимости всех proposal paths. Сырые траектории для неё не потребовались — использованы сохранённые aggregate counts.

Для ориентира: при независимой вероятности успеха p=.01 вероятность получить различающиеся бинарные награды в обычной группе G=8 составляет1−p^8−(1−p)^8≈7.7%. В начале обучения, когда correction и control cost равны нулю, полностью одинаковые награды не дают содержательного task advantage. EA меняет сами сэмплы, а bonus затем меняет вес успешных exploratory outcomes. Отдельная перенастройка LR для drift-only не проводилась, поэтому сравнение бонуса условно на одинаковый выбранный optimizer, а не доказывает превосходство над оптимально настроенным вариантом без бонуса.

## 6. Почему target остаётся тильтом реальной модели

{mode_table}

Порядок мод: нижняя левая, нижняя правая, верхняя левая, верхняя правая. Бинарная награда равна0 на обеих верхних модах и−5 внизу; она сохраняет относительные веса приемлемых мод. Поэтому exact50/50 не следует автоматически даже из более аккуратного претрейна. При конечном штрафе остаётся малая нижняя масса.

Основная метрика соответствует задаче изменения фактического pretrained output law. Ошибка до идеальной finite-tilt GMM также сохранена, но не подменяет основную. Чтобы требовать строго50/50, нужен явно заданный баланс масс или достаточно откалиброванная база.

## 7. Модели и опубликованные источники

Использованы опубликованные алгоритмические ядра DPOK, Flow-GRPO, localRAM из AppendixC.6 и AM. Код — независимая2D реализация их адаптаций на общем Gaussian Euler sampler, не запуск авторских image-generation репозиториев. Общий scalar corrector приближает TSBM outer correction. GRPO-LOO, fixedEA и warm-start — исследуемые адаптации.

RAM-local не следует путать с основным RAM, использующим analytic noising: для него нужны дополнительные структурные предположения. У localRAM сохранён опубликованный Jacobian target и его O(h) finite-step approximation. В этой серии N остаётся40; исследование N40→80 здесь не проводилось.

Flow-GRPO нормирует effective return, включающий correction. Когда task reward одинакова внутри группы, даже небольшой CV noise получает почти единичный масштаб после деления на std. Это конкретная особенность переноса, а не доказанная ошибка исходной статьи. Расширение KL сетки само по себе не доказывает оптимальность настроек.

AM использует sigmoid reward и её градиент. Его строка означает привилегированное сравнение при другой гладкой функции, а не обучение на той же black-box ступеньке. Слабый результат конкретного адаптера нельзя переносить на исходный метод вообще.

- [DSBM, NeurIPS2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/c428adf74782c2092d254329b6b02482-Abstract.html).
- [DPOK, NeurIPS2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html).
- [Flow-GRPO](https://arxiv.org/html/2505.05470v1), Eq4–6 и AppendixB.2.
- [RAM](https://arxiv.org/html/2605.10759v2), AppendixC.6.
- [AM](https://arxiv.org/abs/2409.08861).
- [TSBM](https://arxiv.org/html/2609.34642v1).

Математические формулы sampler, KL, scalar corrector, objectives и расписания приведены полностью в `methods.md`.

## 8. Выбранные настройки и затраты

{params}

Выделенный бюджет одного основного run:300×12×8=**28,800 scored training paths**,1,152,000 controller SDE transitions.12 corrector refreshes по1024 paths добавляют491,520 transitions; всего1,643,520. При численном сбое расход меньше и сохранён отдельно. Число optimizer updates завершённого run —300×epochs. Равный path budget не означает равного числа обновлений или одинакового wall time.

AM дополнительно вычисляет28,800 smooth terminal scores с gradient access: hard scores в его строке служат общим diagnostics, а smooth oracle используется для обновления. Shared setup для каждой базы:8192 paths на feature calibration и4096 на начальный corrector. Два evaluation reference pools по65,536 frozen generations на базу; большие reference arrays исключены из архива.

Всего394 уникальные controller attempts, включая tuning и механизм-диагностику. Завершённые run имеют одинаковое число scored paths; численные сбои заканчиваются раньше, а tuning и main имеют разные финальные evaluation budgets. Сохранённые attempts содержат{recorded_queries:,} training hard-score evaluations. Три исходных сбоя и одна ошибка сериализации диагностической нормы были повторены для восстановления записей: это дополнительная вычислительная стоимость, не независимые научные результаты и не замена seed успешным. Время процессов сохранено, но при concurrent workers не выдаётся за специальный hardware benchmark.

### Численная устойчивость

{failure_table}

Настройки, разошедшиеся на validation, присутствуют в таблице tuning как `eligible:false`; их AUC не подменён выдуманным числом. Тестовые сбои не меняют выбранную настройку. В частности, провал RAM на агрессивной конфигурации — результат данной реализации и сетки, не утверждение о принципиальной нестабильности всего опубликованного семейства RAM.

## 9. Дополнительная векторизация EA

Реализован speculative sampler: сначала вычисляются все8 обычных путей группы, оцениваются только4 pilots, затем для failed groups пересчитываются последние4 пути с теми же innovations и exploratory drift. Отброшенные обычные proposals не вызывают reward oracle. Сохраняются8 reward queries на input, но SDE transitions увеличиваются с8BN до8BN+4FN, где F — число failed groups.

В шести контрольных случаях sequential и speculative samplers дали одинаковые paths, controls, rewards, innovations и masks (максимальное отличие0.0). Отдельно проверено, что oracle вызывается только для retained endpoints. Это проверка реализации на данных случаях, не обещание побитового совпадения на любом устройстве.

После окончания всех обучений проведён sampler microbenchmark: CPU,1 thread,12 inputs×8 paths,24 ABBA blocks,4 batches на block; inputs/noise/directions заданы до timed sections. Использованы cold controller и обученный EA controller seed201 для каждой базы.

{vector_table}

Отношение времени больше1 означает выигрыш speculative sampler. На старте он добавляет около23% SDE transitions и не даёт устойчивого ускорения. На обученных controllers при отсутствии pilot failures он ускоряет sampler примерно в1.45–1.62 раза без дополнительных transitions. Это не end-to-end ускорение RL и не GPU benchmark. Новый sampler реализован и проверен отдельно; основные210 запусков использовали прежний sampler, чтобы проверка расписания EA не смешивалась с изменением исполнения.

## 10. Проверки и ограничения

Проверки Gaussian likelihood ratio/KL, аналитического score gradient для бинарной награды,25 производных scalar features и finite-stepRAM прошли. Новая проверка EA cutoff0 воспроизводит GRPO побитово по controller/corrector и evaluation curves; фактически подсчитанные reward calls совпадают. Основные парные EA-prefixes до25-го batch также проверяются при сводке.

Ограничения: одна геометрия задачи, только три независимо предобученные базы, HPO на одном legacy checkpoint и двух seeds; конечномерный corrector, аппроксимация localRAM, смещённый exploratory surrogate и privilegedAM. Результаты не являются проверкой навигации с препятствиями или генерации изображений. Изменение шага SDE потребует новых references и calibration, а не сравнения со старым тильтом.

## 11. Воспроизведение

`README.md` содержит команды для pretraining, подготовки отдельных base references, tuning, main и diagnostics. Архив включает веса, все конфиги, код, агрегированные результаты и график. Raw trajectories, endpoint pools, reference caches, console logs и Python caches исключены. `manifest.json` содержит состав и SHA256 файлов.
'''
    report=re.sub(r'(?<=[А-Яа-яЁё])(?=\d)|(?<=\d)(?=[А-Яа-яЁё])',' ',report)
    (ROOT/'bridge14.md').write_text(report)
    print('Written',ROOT/'bridge14.md','characters',len(report))

if __name__=='__main__':main()
