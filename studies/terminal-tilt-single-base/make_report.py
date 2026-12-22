"""Build a self-contained Russian research report from aggregate metrics."""
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
s=json.loads((ROOT/'results/summary.json').read_text())
diag=json.loads((ROOT/'diagnostic_conditional.json').read_text())
snis=json.loads((ROOT/'snis_test.json').read_text())
selection=json.loads((ROOT/'results/selected.json').read_text())
refs=json.loads((ROOT/'evaluation_refs.json').read_text())['splits']['test']

def metric(m,k):return s['methods'][m]['metrics'][k]
def ci(m,k,digits=3):
    a=metric(m,k);return f"{a['mean']:.{digits}f} ± {a['ci95_half_width']:.{digits}f}"

names={'dpok':'DPOK + корректор','flow_grpo':'Flow-GRPO objective + корректор',
       'ram_local':'RAM-local (Appendix C.6) + корректор','grpo':'GRPO-LOO + корректор',
       'ea_grpo':'EA-GRPO + корректор','am':'AM + гладкая награда + корректор',
       'nocorr':'GRPO-LOO без корректора (диагностика)'}
out=[r'''# RL fine-tuning предобученного моста: исследование 13

**Дата: 22 декабря 2026.** Завершён новый эксперимент, а не только обзор литературы.

## Основной результат

На одном сохранённом DSBM checkpoint проведены **72 валидационных запуска и 70 основных запусков**: шесть методов и контроль без корректора, по десять новых controller seeds. Терминальная задача — перевести вероятность в верхние две из четырёх гауссовых мод, используя только бинарный ответ внешнего оценщика.

EA-GRPO заметно ускоряет уменьшение ошибки требуемой маргинали. По конечной точности преимущество перед RAM-local и GRPO-LOO не установлено. Главный эффект — скорость обучения, а не доказанное улучшение асимптотической точности. EA использует смещённый off-policy surrogate; строгой гарантии решения исходной задачи у этой модификации нет.

Ещё два результата важны для постановки: реальный предобученный мост не выдаёт строго равные моды, а условное reward-перевзвешивание существенно отличается от требуемого глобального тильта. Поэтому одного увеличения средней награды недостаточно для оценки bridge fine-tuning.

## 1. Что именно сравнивалось

Опубликованные алгоритмические ядра: **DPOK** (NeurIPS 2023), **Flow-GRPO** (NeurIPS 2025), **RAM-local** из Appendix C.6 RAM (NeurIPS 2026). Они перенесены на Gaussian Euler transitions нашего моста и получили один и тот же scalar TSBM corrector. Это независимая 2D реализация опубликованных формул, **не запуск авторских image-generation репозиториев и не опубликованные модели с названиями «DPOK-TSBM» или «RAM-TSBM»**.

GRPO-LOO и EA-GRPO — исследуемые адаптации. Контроль без корректора — диагностическая абляция, не литературный baseline. AM использует исходный lean-adjoint механизм TSBM с гладким oracle и имеет дополнительную информацию: его строка не означает обучение на той же недифференцируемой награде.

Источники: [DPOK](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fc65fab891d83433bd3c8d966edde311-Abstract.html), [Flow-GRPO](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3a10c46572628d58cb44fb705f25cbbf-Abstract-Conference.html), [RAM](https://arxiv.org/html/2605.10759v2), [TSBM](https://arxiv.org/html/2609.34642v1). TSBM здесь — проверенный препринт, конференционный статус не подтверждён.

## 2. Основное сравнение

Главная метрика — нормированная площадь под кривой ошибки sliced Wasserstein-1 (SW1) относительно **тильта фактической замороженной модели**. Ниже лучше. AUC считается по числу training terminal evaluations; отдельно сохранён AUC по суммарным controller/corrector SDE transitions. Финальная оценка использует 8192 свежие траектории с независимыми исходными состояниями; кривые — 1024 траектории в 16 точках.

В таблице mean ± половина 95% Student-t CI по десяти controller seeds. Интервалы условны на один pretrained checkpoint и фиксированный evaluation reference; неопределённость претрейна в них не входит.

| Метод | SW1 AUC ↓ | Финальный SW1 ↓ | Верхняя область | Path KL |
|---|---:|---:|---:|---:|''']
for m in ['dpok','flow_grpo','ram_local','am','grpo','ea_grpo','nocorr']:
    out.append(f"| {names[m]} | {ci(m,'auc_sw1_queries')} | {ci(m,'final_sw1')} | {100*metric(m,'final_upper')['mean']:.2f}% | {metric(m,'final_kl')['mean']:.3f} |")
pg=s['paired_comparisons']['ea_grpo_minus_grpo']
pr=s['paired_comparisons']['ea_grpo_minus_ram_local']
out.append(f'''
Относительное снижение среднего AUC у EA: **{100*pg['auc_sw1_queries']['relative_reduction_of_means']:.1f}% против GRPO-LOO** и **{100*pr['auc_sw1_queries']['relative_reduction_of_means']:.1f}% против RAM-local**. EA выигрывает AUC во всех десяти парных seed-сравнениях с обоими методами. Это не означает такое же ускорение wall-clock времени.

Разность конечного SW1 «EA − GRPO» равна {pg['final_sw1']['mean']:.4f}, 95% CI [{pg['final_sw1']['ci95_low']:.4f}, {pg['final_sw1']['ci95_high']:.4f}]. Для «EA − RAM» CI [{pr['final_sw1']['ci95_low']:.4f}, {pr['final_sw1']['ci95_high']:.4f}]. Оба интервала включают ноль: **конечное превосходство не показано**.

Без корректора GRPO заканчивает с SW1 {metric('nocorr','final_sw1')['mean']:.3f} и верхней массой {100*metric('nocorr','final_upper')['mean']:.1f}%; с корректором — SW1 {metric('grpo','final_sw1')['mean']:.3f} и {100*metric('grpo','final_upper')['mean']:.1f}%. Начальные состояния сэмплируются из одного и того же source distribution. Это поддерживает необходимость коррекции маргинали, но не доказывает точность её конечномерной реализации.

![Результаты исследования](bridge13.png)

## 3. Почему прежняя интерпретация «4×25% → 2×50%» была неточной

На 65 536 независимых генерациях frozen checkpoint получены:

| Распределение | Нижняя левая | Нижняя правая | Верхняя левая | Верхняя правая |
|---|---:|---:|---:|---:|''')
for name,key in [('Реальный выход модели','actual_base_mode_masses'),('Тильт реального выхода','actual_tilt_mode_masses')]:
    out.append('| '+name+' | '+' | '.join(f'{100*v:.3f}%' for v in refs[key])+' |')
out.append('| Идеальная finite-tilt GMM | 0.335% | 0.335% | 49.665% | 49.665% |')
out.append(f'''
Для бинарной награды R=0 в верхней области и R=−5 в нижней равная награда сохраняет относительные вероятности двух верхних мод. Следовательно, тильт текущего checkpoint должен быть примерно 44/56, а не ровно 50/50. Дополнительно при конечном штрафе −5 остаётся ненулевая нижняя масса; точное исключение нижних мод — другой предел/ограничение.

SW1 предобученной модели до идеальной четырёхмодовой GMM: **{refs['sw1_base_vs_ideal']:.5f}**. SW1 её настоящего тильта до идеальной finite-tilt GMM: **{refs['sw1_tilt_vs_ideal']:.5f}**. Поэтому прежняя метрика к идеальной GMM смешивала ошибку претрейна и ошибку fine-tuning. Сейчас обе метрики сохранены раздельно.

Ровное 50/50 требует либо лучше откалиброванного претрейна, либо явно заданного ограничения на массы/различающей моды терминальной оценки. Один ответ «любая из этих двух мод подходит» такого ограничения не задаёт. В этой серии требование 50/50 **не объявляется выполненным**.

## 4. Почему задача специфична для мостов

Пусть p(x) — вероятность получить приемлемый endpoint у frozen bridge при данном входе x, a=exp(−5), Z(x)=a+(1−a)p(x). Обычный conditional tilt и глобальная желаемая маргиналь дают разные вероятности успеха:

```text
Conditional: E_source[p(x) / Z(x)]
Global:      E_source[p(x)] / E_source[Z(x)]
```

В отдельной диагностике взяты 512 фиксированных source inputs и вложенные наборы до 1024 кандидатов на вход. Ни один контроллер не обучался. Для уменьшения шума оценивалась weighted success probability, без дополнительного выбора одного endpoint.

| Кандидатов на вход | Conditional upper | Global upper | Группы без успеха |
|---:|---:|---:|---:|''')
for r in diag['results']:
    out.append(f"| {r['K']} | {100*r['conditional_upper_plugin']:.2f}% | {100*r['global_marginal_tilt_upper_plugin']:.2f}% | {100*r['zero_success_groups']:.2f}% |")
r=diag['results'][-1]
out.append(f'''
При K=1024 нижние исходные моды имеют base success около 1%, верхние — около 99%. Почти все группы уже содержат успешные кандидаты, но conditional success остаётся около 78%. Это не доказательство сходимости K→∞. Однако одновременные 95% Clopper–Pearson интервалы с Bonferroni-коррекцией по 512 фиксированным входам дают нижнюю границу разрыва global−conditional **{100*r['global_minus_conditional_gap_conservative_lower95_fixed_sources']:.2f} процентного пункта**. Утверждение относится к фиксированному набору входов, а не автоматически ко всей популяции source samples.

Если вместо условного перевзвешивания глобально отбирать целые траектории по награде, source law меняется пропорционально Z(x). В этой диагностике массы исходных мод стали бы примерно 0.92/0.82/45.26/53.00%: низкоуспешные входы почти исчезают. **Нужно одновременно сохранять источник и менять конечную маргиналь.** Это конкретная мотивация bridge-specific fine-tuning, а не только общего RL для генерации.

### Опубликованный inference baseline CondSNIS

Conditional SNIS взят из TSBM Appendix B.3. Для каждого входа генерируется K candidates и выбирается один с вероятностями, пропорциональными exp(R). Он не обучает модель и решает условную задачу, поэтому его нельзя представлять как optimizer той же глобальной маргинальной цели.

| K | SW1 к global target | Upper | Reward queries для 1024 outputs |
|---:|---:|---:|---:|''')
for a in snis['results']:
    out.append(f"| {a['K']} | {a['sw1']:.4f} | {100*a['upper']:.2f}% | {a['reward_queries']:,} |")
out.append(r'''
Для выбранных CondSNIS траекторий не записывается фиктивная KL=0: после ресэмплинга распределение изменилось, хотя proposal sampler использовал нулевое добавочное управление.

## 5. Как понимать результаты методов

**EA-GRPO.** Четыре обычных pilot trajectories проверяют, появляется ли успех. Если все провалились, следующие четыре получают случайный согласованный по времени drift perturbation. Направление не задаётся к цели. Успешная exploratory trajectory получает дополнительный advantage bonus; отдельного imitation loss здесь нет. Это помогает получать различающий сигнал из областей, где обычная группа полностью проваливается. Код использует только возвращённую terminal reward, а не расстояние до target centers.

Полученный surrogate смещён: exploratory behavior law не исправляется полным trajectory importance weight, а bonus дополнительно меняет обновление. Быстрая ранняя динамика поэтому ещё не является гарантией правильного fixed point. Это ключевой риск для дальнейшего исследования.

**RAM-local.** В этом эксперименте он сопоставим с GRPO по конечной точности и несколько лучше по среднему AUC. Он является реальным опубликованным local-вариантом, но не основным RAM с аналитическим Gaussian noising для SD3.5. Последний нельзя без доказательства перенести на произвольный non-memoryless bridge.

**Flow-GRPO.** Здесь перенос его group-standardized objective почти сохраняет исходную модель. Он использует другую нормировку advantage: фиксированный численный коэффициент KL не означает тот же raw-reward temperature. KL scale отдельно подбиралась из 0.3/1/3, выбран 3. Это результат конкретного адаптера и короткой validation selection, а не утверждение, что исходный Flow-GRPO вообще не работает с black-box reward.

**AM.** Используется sigmoid-аппроксимация ступеньки; steepness подбиралась из 2/5/10. Она имеет другие градиенты и другой точный reward tilt. Некоторые seed обучаются хорошо, другие не успевают перейти между модами за заданный бюджет. Прежний AM с точной аналитической density reward решал ещё одну привилегированную задачу и сюда автоматически не переносится.

## 6. Проверки реализации и стоимость

Проверены аналитический policy gradient для одного Gaussian шага со ступенчатой наградой, likelihood ratio, Gaussian KL, все 25 производных scalar potential features, отсутствие autograd через hard reward и масштабы RAM-local. Аналитический binary-reward gradient 0.28661343; Monte Carlo 0.28680590 ± 0.00029977 SE, отклонение 0.642 SE. Ошибка Gaussian log ratio 3.59e−15; KL 4.02e−16; feature gradients 2.38e−7.

Отдельно воспроизведено ожидаемое finite-step смещение RAM-local: при линейном reference Jacobian множитель 1+hκ приводит к ошибке O(h). Оно записано как ограничение метода, а не скрыто изменением опубликованной формулы.

На основной запуск приходится 14 400 terminal scored outputs, 576 000 controller transitions и 245 760 corrector transitions, всего 821 760 после общего setup. DPOK получает 150 optimizer updates, остальные выбранные конфигурации — 600; updates/FLOPs не заявляются одинаковыми. Для AM hard-score diagnostics и smooth reward/gradient — разные виды доступа.

Общий setup: 8192 calibration paths + 4096 initial-corrector paths = 491 520 SDE transitions. Отдельно строятся два evaluation reference pool по 65 536 reward evaluations. Валидация, финальные оценки, CondSNIS и conditional diagnostic имеют собственные расходы и не включены в training query axes. В частности, conditional diagnostic потребовал 524 288 reward evaluations и 20 971 520 transitions. При человеческом grader эти расходы нельзя считать бесплатными.

Wall-clock времена сохранены, но измерялись при трёх конкурентных CPU workers и не служат строгим аппаратным benchmark. Использован векторизованный rollout по batch×group; временная SDE-рекурсия последовательна. Ускорение относительно прежней serial branching реализации в этом исследовании не измерялось.

## 7. Ограничения и следующий тест

Один pretrained checkpoint, одна 2D геометрия, десять controller seeds. Исходный checkpoint взят из прежнего архива; качество претрейна заново оценено, но сам претрейн в этой серии не повторялся. Scalar corrector конечномерный, 25 features с ridge; точное выполнение маргинального ограничения и теорема сходимости TSBM не переносятся автоматически на нашу оптимизацию.

Каждый метод получил шесть validation configurations и два seed, но validation training длился 75 batches, а main — 150. Это одинаковый бюджет перебора, не исчерпывающий hyperparameter search. Выбор по короткому AUC может предпочитать чрезмерно консервативную конфигурацию. Результаты остаются пилотными, несмотря на увеличение числа seed.

Следующий приоритетный тест — ранний EA exploration с последующим отключением bonus и переходом к обычному корректному on-policy update. Нужно проверить, сохраняется ли выигрыш AUC при уменьшении конечного смещения. Параллельная проверка — published full-horizon RAM и уменьшение Euler step, чтобы отделить ограничения Local RAM от преимуществ exploration. Далее нужны независимые pretrained checkpoints и задача с действительно равными двумя конечными массами. Перенос на изображения и навигацию в этой серии не выполнен.

## 8. Полная постановка и формулы реализованных моделей

Ниже приведён математический протокол, сверенный с кодом.
''')
protocol=(ROOT/'protocol.md').read_text()
protocol=protocol[protocol.index('## 1.'):]
protocol=re.sub(r'^## (\d+)\. (.*)$',lambda m:'### 8.'+m[1]+'. '+m[2],protocol,flags=re.M)
out.append(protocol)
out.append(r'''
## 9. Воспроизведение и состав архива

Все новые конфиги и агрегированные результаты включены. `models/base.pt` — точный frozen checkpoint; `environment.json` хранит его SHA-256 и версии библиотек. `sources/legacy_pretraining.py` — неизменённый исторический источник претрейна; его старые navigation-функции не используются новым fine-tuning. Для воспроизведения новой серии надо использовать текущие `core.py`, `train.py`, `evaluation.py`, а не запускать legacy navigation routines.

```bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python checks.py
python train.py --context
python evaluation.py --prepare
python run_study.py --phase tune --workers 3
python run_study.py --phase main --workers 3
python evaluation.py --snis
python diagnose_conditional.py
python summarize.py
python make_report.py
```

Скрипты пропускают уже существующие result JSON. Для повторного обучения перенести `results/tune` и `results/main` в другой каталог или распаковать чистую рабочую копию без этих результатов. Не подменять frozen checkpoint, оставляя старые context/reference caches.

Архив содержит код, конфиги, checkpoint и обученные контроллеры, отчёт, литературную проверку, JSON/CSV агрегированных метрик и график. **Raw trajectories, endpoint pools, reference caches, Monte Carlo samples и консольные логи исключены.** Evaluation caches детерминированно пересоздаются командой `evaluation.py --prepare`. Полный перечень файлов и SHA-256 находятся в `manifest.json`.
''')
(ROOT/'bridge13.md').write_text('\n'.join(out),encoding='utf8')
print('Saved',ROOT/'bridge13.md')
