"""Render numerical tables only after all 24 predeclared main attempts exist.

No training or model evaluation is performed. Main scientific metrics are
validated by analyze15.load_runs and computed from actual run records. Optional
longer oracle runs are reported separately and never enter the matched ranking.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
from analyze15 import ROOT, METHODS, SEEDS, SCALAR_METRICS, load_runs, build_summary, scalar_stats

RU_NAMES={
    'dpok':'DPOK, адаптация','flow_grpo':'Flow-GRPO objective','ram_local':'RAM-local',
    'grpo':'GRPO-LOO','ea_grpo':'EA-GRPO','ea_anneal':'EA → GRPO',
    'am':'AM, гладкий oracle','gt_matching':'GT matching, реальные target-данные',
}
WINDOWS=[('1–10',1,10),('11–19',11,19),('20–60',20,60)]
RATE_FIELDS=['mixed_reward_group_fraction','all_fail_group_fraction','all_success_group_fraction',
    'reward_mean','exploration_trigger_fraction','ea_weight']
NUMERIC_FIELDS=['gradient_norm','advantage_sd','sampled_path_control_cost',
    'sampled_path_control_cost_max','control_rms','exploration_shift_energy','loss']
PAIR_METRICS=[('final','reward','Финальный R, п.п.',100.,'положительный'),
    ('final','independent_success','Финальный независимый успех, п.п.',100.,'положительный'),
    ('final','sw1_real_subtype','Финальный SW1 к реальному подтипу',1.,'отрицательный'),
    ('final','sw1_global','Финальный SW1 к глобальному тильту',1.,'отрицательный'),
    ('auc_reward_queries','reward','AUC R по queries, п.п.',100.,'положительный'),
    ('auc_reward_queries','independent_success','AUC независимого успеха, п.п.',100.,'положительный'),
    ('auc_reward_queries','sw1_real_subtype','AUC SW1 к реальному подтипу',1.,'отрицательный'),
    ('auc_reward_queries','sw1_global','AUC SW1 к глобальному тильту',1.,'отрицательный')]


def finite(x: Any) -> bool:
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(float(x))


def number(x, digits=4, scale=1.):
    return '—' if x is None else f'{float(x)*scale:.{digits}f}'


def stats_cell(stats, digits=4, scale=1., limits=True):
    if not stats or stats.get('n',0)==0:return '—'
    value=number(stats['mean'],digits,scale)
    if stats.get('sd') is not None:value+=' ± '+number(stats['sd'],digits,scale)
    else:value+=' (n=1)'
    if limits:value+=f" [{number(stats['min'],digits,scale)}; {number(stats['max'],digits,scale)}]"
    return value


def interval_cell(stats,digits=4,scale=1.):
    if not stats or stats.get('ci95_low') is None:return 'не определён'
    return f"[{number(stats['ci95_low'],digits,scale)}; {number(stats['ci95_high'],digits,scale)}]"


def table(headers,rows):
    def cell(value):return str(value).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(cell,headers))+' |',
        '| '+' | '.join(['---']+['---:']*(len(headers)-1))+' |']+
        ['| '+' | '.join(map(cell,row))+' |' for row in rows])+'\n'


def mechanism_per_run(run,label,start,end):
    rows=[row for row in run.get('batch_diagnostics',[]) if start<=int(row['batch'])<=end]
    metrics={}
    for key in RATE_FIELDS+NUMERIC_FIELDS:
        observed=[float(row[key]) for row in rows if finite(row.get(key))]
        metrics[key]=dict(mean=float(np.mean(observed)) if observed else None,
            observed_records=len(observed),missing_records=len(rows)-len(observed))
    gradients=[float(row['gradient_norm']) for row in rows if finite(row.get('gradient_norm'))]
    zero=sum(value==0.0 for value in gradients)
    paths_rows=[row for row in rows if finite(row.get('exploratory_paths'))]
    paths=sum(int(row['exploratory_paths']) for row in paths_rows)
    successes=sum(int(row.get('exploratory_successes',0)) for row in paths_rows)
    assert 0<=successes<=paths
    score_rows=[row for row in rows if finite(row.get('scored_paths'))]
    scored=sum(int(row['scored_paths']) for row in score_rows)
    rewarded=sum(int(row.get('reward_successes',0)) for row in score_rows)
    return dict(seed=run['config']['seed'],status=run['status'],window=label,start=start,end=end,
        expected_update_records=end-start+1,recorded_update_records=len(rows),
        metrics=metrics,zero_gradient_records=zero,gradient_records=len(gradients),
        zero_gradient_fraction=zero/len(gradients) if gradients else None,
        exploratory_successes=successes,exploratory_paths=paths,
        exploratory_success_fraction=successes/paths if paths else None,
        proposal_field_records=len(paths_rows),scored_paths=scored,reward_successes=rewarded,
        logged_training_reward_fraction=rewarded/scored if scored else None,
        ea_branch_active_records=sum(bool(row.get('ea_branch_active',False)) for row in rows),
        note='Actual saved diagnostic records only; a failing update may be absent from these logs while its queries remain counted in costs.')


def mechanism_summary(runs):
    methods={}
    for method in METHODS:
        windows={}
        for label,start,end in WINDOWS:
            individual=[mechanism_per_run(run,label,start,end) for run in runs[method].values()]
            aggregate={key:scalar_stats([r['metrics'][key]['mean'] for r in individual
                if r['metrics'][key]['mean'] is not None]) for key in RATE_FIELDS+NUMERIC_FIELDS}
            zero_stats=scalar_stats([r['zero_gradient_fraction'] for r in individual if r['zero_gradient_fraction'] is not None])
            paths=sum(r['exploratory_paths'] for r in individual);success=sum(r['exploratory_successes'] for r in individual)
            windows[label]=dict(start=start,end=end,per_seed=individual,metrics=aggregate,
                observed_seeds=sum(r['recorded_update_records']>0 for r in individual),
                recorded_update_records=sum(r['recorded_update_records'] for r in individual),
                expected_update_records=3*(end-start+1),zero_gradient_fraction=zero_stats,
                zero_gradient_records=sum(r['zero_gradient_records'] for r in individual),
                gradient_records=sum(r['gradient_records'] for r in individual),
                exploratory_successes=success,exploratory_paths=paths,
                exploratory_success_fraction=success/paths if paths else None,
                proposal_success_fraction_by_seed=scalar_stats([r['exploratory_success_fraction'] for r in individual if r['exploratory_success_fraction'] is not None]),
                ea_branch_active_records=sum(r['ea_branch_active_records'] for r in individual),
                logged_reward_successes=sum(r['reward_successes'] for r in individual),
                logged_scored_paths=sum(r['scored_paths'] for r in individual))
        first=[]
        for seed,run in runs[method].items():
            logs=run.get('batch_diagnostics',[])
            reward_positive=[int(row['batch']) for row in logs if finite(row.get('reward_successes')) and row['reward_successes']>0]
            nonzero_gradient=[int(row['batch']) for row in logs if finite(row.get('gradient_norm')) and row['gradient_norm']>0]
            zero_gradient=[row for row in logs if finite(row.get('gradient_norm')) and row['gradient_norm']==0]
            scored=sum(int(row.get('scored_paths',0)) for row in logs)
            first.append(dict(seed=seed,status=run['status'],first_positive_reward_batch=min(reward_positive) if reward_positive else None,
                hard_reward_logging_applicable=any('reward_successes' in row for row in logs),
                first_nonzero_gradient_batch=min(nonzero_gradient) if nonzero_gradient else None,
                zero_gradient_updates=len(zero_gradient),recorded_update_records=len(logs),
                recorded_scored_paths=scored,actual_training_reward_queries=run['costs']['training_reward_queries'],
                scored_query_logging_gap=run['costs']['training_reward_queries']-scored))
        methods[method]=dict(windows=windows,first_signals=first)
    prefix=[]
    fields=['reward_successes','mixed_reward_group_fraction','loss','gradient_norm','advantage_sd',
            'sampled_path_control_cost','pilot_failed_groups','exploratory_successes','exploration_shift_energy']
    for seed in SEEDS:
        left={row['batch']:row for row in runs['ea_grpo'][seed].get('batch_diagnostics',[]) if row['batch']<=10}
        right={row['batch']:row for row in runs['ea_anneal'][seed].get('batch_diagnostics',[]) if row['batch']<=10}
        overlap=sorted(set(left)&set(right));differences=[];close=True
        for batch in overlap:
            for key in fields:
                a=left[batch].get(key);b=right[batch].get(key)
                if a!=b:
                    near=finite(a) and finite(b) and math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-8)
                    close=close and near;differences.append(dict(batch=batch,field=key,left=a,right=b,within_tolerance=near))
        prefix.append(dict(seed=seed,shared_batches=overlap,complete_first10=len(overlap)==10,
            exact_scalar_logs_equal=not differences,scalar_logs_close=close,differences=differences,
            note='Comparison of saved scalar diagnostics; not a claim that intermediate model tensors were checkpointed and compared.'))
    return dict(study='mnist15',schema_version=1,methods=methods,ea_first10_prefix_checks=prefix,
        windows=[dict(label=label,start=start,end=end) for label,start,end in WINDOWS],
        policy='Within-run window averages are first computed over observed update logs; mean/SD then describe controller seeds. Failed partial logs are retained and exposure counts shown.',
        zero_gradient_caveat='A zero gradient norm does not imply a zero parameter update: Adam momentum/state may still move parameters.',
        proposal_caveat='Successful-proposal ratios are descriptive counts. Proposal trajectories share inputs and are not independent Bernoulli observations. A zero denominator is undefined, not zero success.',
        mode_definition='Full EA at1–10, taper at11–19, ordinary GRPO at20–60 for EA→GRPO; fixed EA keeps its own branch.')


def final_tables(summary):
    first=[];second=[]
    base=summary.get('matched_frozen_base')
    entries=[]
    if base:entries.append(('Замороженная база, matched final','3 оценки',base['summary']))
    for method in METHODS:
        d=summary['methods'][method];entries.append((RU_NAMES[method],f"{d['completed']}/3",d['final']))
    for name,count,metrics in entries:
        first.append([name,count,stats_cell(metrics['reward'],2,100),stats_cell(metrics['independent_success'],2,100),
            stats_cell(metrics['independent_class'],2,100),stats_cell(metrics['ink'],4)])
        second.append([name,stats_cell(metrics['sw1_real_subtype']),stats_cell(metrics['sw1_global']),
            stats_cell(metrics['sw1_real_class']),stats_cell(metrics['kl'],3),stats_cell(metrics['feature_spread'],4)])
    return table(['Метод','Завершено','Hard R, %','Независимый успех, %','Независимый класс, %','Mean ink'],first)+'\n'+table(
        ['Метод','SW1: реальный подтип ↓','SW1: глобальный тильт ↓','SW1: реальный класс ↓','Path KL','Разброс признаков'],second)


def j_hard_table(summary):
    rows=[];base=summary['diagnostic_j_hard']['frozen_base']
    if base:
        rows.append(['Замороженная база, matched final',f"{base['n']} оценки",stats_cell(base),'—'])
    for method in METHODS:
        item=summary['methods'][method];diagnostic=item['diagnostic_j_hard']
        rows.append([RU_NAMES[method],f"{item['completed']}/3",stats_cell(diagnostic['final']),
            stats_cell(diagnostic['matched_base_delta'])])
    return table(['Метод','Завершено','J_hard ↑','Δ J_hard к matched base ↑'],rows)


def auc_tables(summary):
    pieces=[]
    for axis,title in [('reward_queries','AUC по обучающим обращениям к hard-оценщику'),('updates','AUC по числу обновлений'),('seconds','Нормированный AUC по времени обучения')]:
        rows=[]
        for method in METHODS:
            d=summary['methods'][method];a=d['auc'][axis]
            if a is None:values=['не определён']*4
            else:values=[stats_cell(a[key],2 if key in ['reward','independent_success'] else 4,100 if key in ['reward','independent_success'] else 1)
                         for key in ['reward','independent_success','sw1_real_subtype','sw1_global']]
            rows.append([RU_NAMES[method],f"{d['completed']}/3",*values])
        pieces.append('### '+title+'\n\n'+table(['Метод','Завершено','AUC R, % ↑','AUC независимого успеха, % ↑','AUC SW1: подтип ↓','AUC SW1: тильт ↓'],rows))
    return '\n'.join(pieces)


def all_seed_tables(runs):
    outcomes=[];distribution=[]
    for method in METHODS:
        for seed in SEEDS:
            r=runs[method][seed];f=r.get('final') or {};a=(r.get('auc') or {}).get('reward_queries') or {}
            status='завершён' if r['status']=='completed' else f"сбой, batch {r['failure'].get('batch','?')}"
            outcomes.append([RU_NAMES[method],seed,status,number(f.get('reward'),2,100),
                number(f.get('independent_success'),2,100),number(f.get('independent_class'),2,100),number(f.get('ink'))])
            distribution.append([RU_NAMES[method],seed,r['config']['threads'],number(f.get('sw1_real_subtype')),number(f.get('sw1_global')),
                number(f.get('kl'),3),number(a.get('reward'),2,100),number(a.get('sw1_real_subtype')),number(r['costs']['training_seconds'],1)])
    return table(['Метод','Seed','Статус','Hard R, %','Независимый успех, %','Независимый класс, %','Mean ink'],outcomes)+'\n'+table(
        ['Метод','Seed','CPU threads','SW1: подтип','SW1: тильт','Path KL','Query AUC R, %','Query AUC SW1: подтип','Обучение, с'],distribution)


def paired_tables(summary):
    rows=[]
    for pair_name in ['ea_grpo_minus_grpo','ea_anneal_minus_grpo','ea_anneal_minus_ea_grpo','ea_grpo_minus_ram_local']:
        pair=summary['paired'][pair_name]
        for category,key,title,scale,sign in PAIR_METRICS:
            stats=pair['metrics'][key][category]
            rows.append([f"{RU_NAMES[pair['left']]} − {RU_NAMES[pair['right']]}",title,
                f"{pair['n']} / {pair['df'] if pair['df'] is not None else '—'}",
                number(stats['mean'],2 if scale==100 else 4,scale),interval_cell(stats,2 if scale==100 else 4,scale),sign])
    return table(['Парное сравнение','Метрика','n / df','Средняя разность','Exploratory 95% CI','Знак в пользу левого'],rows)


def cost_tables(summary,runs):
    rows=[];work=[];total=[]
    for method in METHODS:
        d=summary['methods'][method];c=d['costs_all_attempts'];s=d['cost_totals_all_attempts']
        rows.append([RU_NAMES[method],stats_cell(c['optimizer_updates'],0,limits=False),
            stats_cell(c['training_reward_queries'],0,limits=False),stats_cell(c['eval_reward_queries'],0,limits=False),
            stats_cell(c['training_seconds'],1),stats_cell(c['evaluation_seconds'],1),stats_cell(c['total_seconds'],1)])
        work.append([RU_NAMES[method],stats_cell(c['controller_rollout_transitions'],0,limits=False),
            stats_cell(c['base_drift_evaluations'],0,limits=False),stats_cell(c['base_vjp_examples'],0,limits=False),
            stats_cell(c['controller_forward_examples'],0,limits=False),stats_cell(c['smooth_reward_evaluations'],0,limits=False),
            stats_cell(c['target_sample_exposures'],0,limits=False),stats_cell(c['oracle_setup_classifier_evaluations'],0,limits=False)])
        total.append([RU_NAMES[method],s['training_reward_queries'],s['learning_hard_reward_queries'],s['diagnostic_hard_reward_queries'],
            s['eval_reward_queries'],s['smooth_reward_evaluations'],s['target_sample_exposures'],number(s['training_seconds'],1)])
    return table(['Метод','Обновлений/run','Hard training queries/run','Eval queries/run','Обучение, с/run','Evaluation, с/run','Весь процесс, с/run'],rows)+'\n'+table(
        ['Метод','Rollout-переходов/run','Base forward examples/run','Base VJP examples/run','Controller forward examples/run','Smooth oracle/run','Target exposures/run','Oracle subset scores/run'],work)+'\n'+table(
        ['Метод','Σ hard training','Σ hard learning','Σ hard diagnostics','Σ evaluation','Σ smooth oracle','Σ target exposures','Σ training durations, с'],total)


def mechanism_tables(mechanism):
    windows=[];proposals=[];signals=[]
    for method in METHODS:
        item=mechanism['methods'][method]
        for label,_,_ in WINDOWS:
            w=item['windows'][label]
            windows.append([RU_NAMES[method],label,f"{w['recorded_update_records']}/{w['expected_update_records']}",
                stats_cell(w['metrics']['mixed_reward_group_fraction'],2,100),
                stats_cell(w['metrics']['all_fail_group_fraction'],2,100),
                stats_cell(w['zero_gradient_fraction'],2,100),
                f"{w['zero_gradient_records']}/{w['gradient_records']}"])
            if method in ('ea_grpo','ea_anneal'):
                ratio=number(w['exploratory_success_fraction'],2,100)
                proposals.append([RU_NAMES[method],label,f"{w['ea_branch_active_records']}/{w['recorded_update_records']}",
                    stats_cell(w['metrics']['exploration_trigger_fraction'],2,100),
                    f"{w['exploratory_successes']}/{w['exploratory_paths']}",ratio,
                    stats_cell(w['metrics']['exploration_shift_energy'],3)])
        for row in item['first_signals']:
            first_r=(str(row['first_positive_reward_batch']) if row['first_positive_reward_batch'] is not None else
                     'не наблюдался' if row['hard_reward_logging_applicable'] else 'не применимо')
            first_g=str(row['first_nonzero_gradient_batch']) if row['first_nonzero_gradient_batch'] is not None else 'не наблюдался'
            signals.append([RU_NAMES[method],row['seed'],first_r,first_g,
                f"{row['zero_gradient_updates']}/{row['recorded_update_records']}",row['scored_query_logging_gap']])
    return table(['Метод','Batches','Записанных обновлений','Mixed groups, %','All-fail groups, %','Zero-grad updates, %','Zero-grad: число/логов'],windows)+'\n'+table(
        ['Вариант EA','Batches','EA-ветка: обновлений/логов','Trigger groups, %','Успешные proposals / proposals','Успех proposals, %','Средняя shift energy'],proposals)+'\n'+table(
        ['Метод','Seed','Первый hard-success batch','Первый ненулевой gradient batch','Zero-grad / логов','Queries без update-log'],signals)


def failure_table(runs):
    rows=[]
    for method in METHODS:
        for seed,run in runs[method].items():
            if run['status']=='failed':
                failure=run['failure'];partial=(run.get('partial_auc') or {}).get('reward_queries') or {}
                rows.append([RU_NAMES[method],seed,failure.get('batch'),
                    run['costs']['optimizer_updates'],run['costs']['training_reward_queries'],
                    run['trace'][-1]['batch'] if run.get('trace') else '—',number(partial.get('reward'),2,100),failure.get('message')])
    return table(['Метод','Seed','Batch сбоя','Обновлений до сбоя','Hard queries','Последний curve batch','Partial AUC R, %','Причина'],rows) if rows else 'Численных сбоев в основных 24 попытках не зарегистрировано. Это не означает отсутствия конечных выбросов или гарантированной устойчивости вне данного бюджета.\n'


def optional_long_oracle():
    entries=[]
    for path in sorted((ROOT/'results/oracle_long').glob('*.json')):
        run=json.loads(path.read_text())
        if not (isinstance(run.get('config'),dict) and run['config'].get('method')=='gt_matching'):
            raise ValueError(f'Unexpected non-run JSON in oracle_long: {path}')
        assert run['status'] in ('completed','failed'),path
        assert run['costs']['training_reward_queries']==0,path
        assert (run.get('auc') or {}).get('reward_queries') is None,path
        if run['status']=='completed':
            assert run['base_hash_before']==run['base_hash_after'],path
            for key in SCALAR_METRICS:assert finite(run['final'][key]),(path,key)
        entries.append((path,run))
    if not entries:
        return 'Отдельные расширенные oracle-запуски в `results/oracle_long/` отсутствуют.\n'
    rows=[];costs=[]
    for path,run in entries:
        f=run.get('final') or {};cfg=run['config'];c=run['costs']
        rows.append([path.name,cfg['seed'],run['status'],number(f.get('reward'),2,100),
            number(f.get('independent_success'),2,100),number(f.get('sw1_real_subtype')),number(f.get('sw1_global'))])
        costs.append([path.name,f"{c['optimizer_updates']}/{cfg.get('batches','?')}",c['target_sample_exposures'],
            c['training_reward_queries'],c['eval_reward_queries'],number(c['training_seconds'],1),number(c['total_seconds'],1)])
    return ('Это другой ресурсный бюджет. Следующие записи **не входят** в matched 60-update средние, парные CI, query AUC или ранжирование основной серии.\n\n'+
        table(['Запись','Seed','Статус','Hard R, %','Независимый успех, %','SW1: реальный подтип','SW1: глобальный тильт'],rows)+'\n'+
        table(['Запись','Обновлений: факт/план','Target exposures','Training queries','Eval queries','Обучение, с','Весь процесс, с'],costs))


def reference_table(summary):
    rows=[]
    for split,r in summary['reference_metadata'].items():
        if r is not None:
            rows.append([split,r['reference_count'],r['successful_generated'],number(r['reference_ess'],2),
                r['real_class_count'],r['real_subtype_count'],number(r['beta'],3)])
    return table(['Split','Frozen reference samples','Положительных frozen samples','ESS тильта','Real target-class samples','Real subtype samples','β'],rows)


def render(summary,runs,mechanism):
    base=summary.get('matched_frozen_base')
    base_note=('Matched frozen-base final оценена на тех же исходных изображениях и noise seeds, что финальные контроллеры. '
               'Её разброс отражает только evaluation sampling, а не разные предобучения. '
               f"Дополнительные evaluation queries базы: {base['total_evaluation_reward_queries']}." if base else
               'Matched frozen-base final JSON отсутствует; соответствующая строка и парные разности с базой не выдумываются.')
    runner_hashes=sorted({r.get('runner_code_sha256','не записан') for records in runs.values() for r in records.values()})
    nparams=sorted({r['trainable_parameters'] for records in runs.values() for r in records.values()})
    hashes=sorted({r['base_hash_before'] for records in runs.values() for r in records.values()})
    exact=sum(p['complete_first10'] and p['exact_scalar_logs_equal'] for p in mechanism['ea_first10_prefix_checks'])
    near=sum(p['complete_first10'] and p['scalar_logs_close'] for p in mechanism['ea_first10_prefix_checks'])
    text=f'''# MNIST15: численные результаты основной серии

Автоматически сформировано из всех **24** заранее заданных run JSON: завершено **{summary['completed_attempts']}**, численных сбоев **{summary['failed_attempts']}**. Пропущенных записей нет. Эта таблица относится к одному предоставленному checkpoint и трём controller seeds на метод; она не является проверкой на трёх независимо предобученных мостах.

Запись `mean ± SD [min; max]` использует sample SD по имеющим конечные метрики seeds. Конечные выбросы не исключаются. При численном сбое отсутствующая final accuracy не заменяется числом, а попытка не включается в completed-run AUC агрегат. Записанный `partial_auc` сохраняется отдельно; его горизонт может быть короче основного или достичь последнего curve checkpoint до сбоя финальной оценки. Условные средние завершённых запусков могут быть смещены отбором устойчивых seeds. Фактические затраты всех попыток учитываются отдельно.

Число обучаемых параметров в main: `{nparams}`. Число различных base hashes: **{len(hashes)}**. Число recorded runner-code hashes: **{len(runner_hashes)}**. Все выполненные попытки используют общую замороженную базу; различия checkpoint/config не должны скрываться одним названием метода.

## 1. Финальные метрики

Hard R — бинарная оценка замороженного reward classifier и атрибута mean ink. Независимый успех требует целевого класса по отдельному evaluator и того же атрибута. Эти оценки генерированных изображений являются classifier proxy, а не человеческой разметкой качества.

{base_note}

{final_tables(summary)}

### 1.1. Hard reward с учётом path KL

Единая диагностическая шкала: `J_hard = final.reward − 0.02 × final.kl`; больше лучше. Reward здесь в долях от 0 до 1, не в процентах. Положительная разность с matched frozen base означает, что прирост hard reward превысил дополнительную стоимость path KL на этой шкале. J и его разность с базой сначала вычисляются отдельно для каждого seed, затем агрегируются как `mean ± sample SD [min; max]`; это сохраняет зависимость reward и KL и matched pairing. Для failed seed отсутствующий J не заменяется нулём.

{j_hard_table(summary)}

Это общая оценочная шкала, **не утверждение, что все методы в точности её оптимизировали**: AM обучался с гладкой наградой, GT matching — по matching MSE без KL-штрафа, а Flow-GRPO и EA используют отличающиеся surrogate objectives. Диагностика вычислена из уже сохранённых final метрик на 384 изображениях; она не добавляет награды, обучения или обращений к оценщику.

## 2. AUC и его ось

AUC нормирован на длину соответствующей оси. Для reward/success больше лучше; для SW1 меньше лучше. Основные кривые имеют только четыре контрольные точки updates 0, 20, 40, 60, по 128 примеров; трапецеидальная интерполяция не измеряет события между этими точками. Финальная оценка использует отдельные 384 примера и другой evaluation seed; она не подставляется в AUC и не обязана совпадать с последней точкой кривой.

GT matching не обращается к обучающему reward oracle и имеет нулевую длину query-оси: такой AUC **не определён**. Его нельзя заменять нулём или располагать как бесплатную RL-кривую. AM получает дифференцируемую гладкую награду; его hard scores служат общей диагностикой.

{auc_tables(summary)}

Нормированные time AUC у разных методов охватывают разные конечные времена. Их нельзя интерпретировать как сравнение при одном фиксированном wall-clock deadline. По `runtime_amendment.json`, seed 2101 использовал 2 CPU threads, а seeds 2102/2103 — 1. Внутри seed распределение потоков одинаково для методов, но pooled wall-time смешивает разные условия и меняющуюся параллельную нагрузку. Поэтому время приведено только описательно, без time CI или ранжирования скорости методов.

## 3. Все 24 controller seeds

Каждая исходная попытка присутствует ровно один раз. Для failed seed неопределённые final значения показаны тире; сохранённые partial curves остаются в его JSON.

{all_seed_tables(runs)}

## 4. Парные различия и неопределённость

Разность вычисляется как левый метод минус правый на одинаковых controller seeds и одинаковом числе CPU threads внутри пары. При наличии всех трёх пар используется Student-t interval с df=2. Это исследовательские, не скорректированные за множественные сравнения интервалы **условно на один checkpoint, фиксированные оценщики, reference pool и записанные runtime allocations**. Они не включают ошибки классификаторов, конечного reference или вариативность предобучения. Проверка 1-vs-2 threads на нескольких входах не доказывает побитовую идентичность всего обучения.

{paired_tables(summary)}

## 5. Фактические затраты

Первые две таблицы дают статистики на одну попытку, включая частично выполненные failed attempts. Третья содержит суммы по трём попыткам. AM отдельно потребляет smooth terminal evaluations и derivatives; oracle дополнительно получает target images и тратит classifier calls на подготовку subset. Одинаковое число обновлений и hard scored paths не означает одинаковые вычисления или доступ к данным.

{cost_tables(summary,runs)}

`Σ training durations` — сумма измеренных длительностей внутри отдельных процессов. Из-за параллельного исполнения это не wall-clock длительность всей серии и не измеренное CPU time. Base forward/VJP counts считаются в обработанных примерах, не в вызовах Python функции. Evaluation/reference setup не включаются в training-query AUC.

## 6. Механизм обучения и EA

Окна соответствуют расписанию EA→GRPO: полный EA на batches 1–10, taper на 11–19, обычная GRPO-ветка на 20–60. Для каждого seed сначала берётся среднее по реально записанным updates внутри окна, затем mean/SD по seeds. Failed partial logs сохранены; число записей показано явно. Полные численные данные находятся в `mechanism15.json`.

Mixed group означает, что в группе были разные бинарные терминальные награды. Zero-grad означает **точно нулевую записанную норму градиента**, а не отсутствие изменения весов: Adam может продолжать двигать параметры за счёт состояния оптимизатора.

{mechanism_tables(mechanism)}

Proposal success rates — описательные отношения суммарных счётчиков. Траектории внутри группы зависимы, поэтому здесь не строится искусственный IID binomial CI. При нуле exploratory paths доля успехов не определена. `Queries без update-log` показывает возможные scored paths неуспешного update, которые отражены в costs, но не попали в завершённую диагностическую запись.

Первые 10 batches EA и EA→GRPO: полное точное совпадение проверяемых **scalar logs** в **{exact}/3** seeds; совпадение с допуском rtol=1e-6, atol=1e-8 в **{near}/3** seeds. Это не сравнение промежуточных тензоров весов, если такие checkpoints не сохранялись.

## 7. Численные сбои и конечные выбросы

{failure_table(runs)}

Все конечные значения, включая большие KL или SW1, остаются в средних, диапазонах и индивидуальных таблицах. Отсутствие NaN/Inf не гарантирует качественную генерацию. При интерпретации нужны одновременно hard reward, независимый класс, распределительные метрики и изображения.

Partial AUC при сбое, если он имеется, относится только к сохранённому горизонту и не подменяет matched 60-update AUC. Сбой до первой оценки остаётся в числе попыток и в таблице сбоев, без вымышленной learning curve.

## 8. Reference pools и пределы точности

{reference_table(summary)}

Глобальный frozen-output tilt служит отдельным диагностическим распределением. Сохранение source distribution само по себе не означает достижение этой глобальной маргинали; image-space TSBM corrector в данном пилоте отсутствует. При β=0.02 веса почти целиком приходятся на положительные frozen outcomes, поэтому ESS может быть намного меньше полного reference pool.

Текущая модель оценивания и все решения по направлению/атрибуту используют FIT/validation, но ранний отброшенный scratch уже просматривал TEST. Этот исторический просмотр не исчезает после переобучения оценщиков; TEST не следует описывать как совершенно невиданный исследователем.

## 9. Дополнительный длинный oracle — отдельный бюджет

{optional_long_oracle()}

## 10. Источники чисел

Основные записи: `results/main/{{method}}_s{{2101,2102,2103}}.json`. Матрица агрегатов: `results/summary15.json` и CSV, если уже запущен `analyze15.py`. Здесь статистики пересчитаны непосредственно по тем же main JSON с проверкой полного набора; stale промежуточная сводка не используется. Matched base: `results/frozen_base_final.json`. Подробная механизмная сводка: `results/mechanism15.json`.
'''
    return text


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-batches',type=int,default=60)
    parser.add_argument('--paths-per-batch',type=int,default=32)
    args=parser.parse_args();args.allow_partial=False
    # This rejects incomplete main output before generating any report artifact.
    runs,missing=load_runs(args)
    assert not missing and sum(len(r) for r in runs.values())==24
    all_records=[run for method_runs in runs.values() for run in method_runs.values()]
    for shared_field in ['base_hash_before','task_config_sha256','source_fit_indices_sha256','trainable_parameters']:
        if len({run[shared_field] for run in all_records})!=1:
            raise ValueError('Main attempts do not share the required protocol field: '+shared_field)
    summary=build_summary(runs,missing,args);mechanism=mechanism_summary(runs)
    report=render(summary,runs,mechanism)
    result_dir=ROOT/'results'
    (result_dir/'mechanism15.json').write_text(json.dumps(mechanism,indent=2,allow_nan=False))
    (result_dir/'numerical15.md').write_text(report)
    print(json.dumps(dict(status='written',attempts=24,completed=summary['completed_attempts'],failed=summary['failed_attempts'],
        files=['results/numerical15.md','results/mechanism15.json'])))


if __name__=='__main__':main()
