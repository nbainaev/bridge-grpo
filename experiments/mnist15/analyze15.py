"""Summarize the completed MNIST pilot without filtering finite outliers.

One supplied pretrained checkpoint, three controller seeds per method. Intervals
are conditional on this checkpoint and frozen evaluators, never independent-base
replications. Real-data oracle query AUC is undefined, not placed at zero cost.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

ROOT=Path(__file__).resolve().parent
METHODS=['dpok','flow_grpo','ram_local','grpo','ea_grpo','ea_anneal','am','gt_matching']
SEEDS=[2101,2102,2103]
J_HARD_BETA=0.02
NAMES={'dpok':'DPOK adaptation','flow_grpo':'Flow-GRPO objective','ram_local':'RAM-local',
       'grpo':'GRPO-LOO','ea_grpo':'EA-GRPO','ea_anneal':'EA → GRPO',
       'am':'AM (smooth oracle)','gt_matching':'GT matching (target-data oracle)'}
COLORS={'dpok':'#c76d75','flow_grpo':'#268538','ram_local':'#ad48a8','grpo':'#4379ad',
        'ea_grpo':'#f77a27','ea_anneal':'#b73514','am':'#333333','gt_matching':'#7a6bb8'}
PLOT_METRICS=['reward','independent_success','sw1_real_subtype','sw1_global']
METRIC_DIRECTIONS={'reward':'higher','reward_class':'higher','independent_class':'higher',
    'independent_success':'higher','attribute':'higher','sw1_global':'lower',
    'sw1_real_subtype':'lower','sw1_real_class':'lower'}
SCALAR_METRICS=['reward','reward_class','independent_class','independent_success','attribute','ink',
    'independent_confidence','kl','kl_max','raw_endpoint_rms','centroid_shift','feature_spread',
    'sw1_global','sw1_real_subtype','sw1_real_class']
COST_KEYS=['training_reward_queries','eval_reward_queries','optimizer_updates','training_seconds',
    'evaluation_seconds','total_seconds','controller_rollout_transitions','base_drift_evaluations',
    'target_sample_exposures','source_sample_exposures','smooth_reward_evaluations',
    'learning_hard_reward_queries','diagnostic_hard_reward_queries','base_vjp_examples',
    'controller_forward_examples','evaluation_transitions','oracle_setup_classifier_evaluations',
    'matching_training_points','setup_seconds','rollout_stochastic_transitions','rollout_deterministic_transitions']

def finite_number(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(float(x))

def scalar_stats(values):
    values=[float(v) for v in values]
    assert all(math.isfinite(v) for v in values)
    n=len(values)
    if not n:
        return dict(n=0,mean=None,sd=None,median=None,min=None,max=None,ci95_low=None,ci95_high=None)
    mean=float(np.mean(values));sd=float(np.std(values,ddof=1)) if n>1 else None
    hw=float(student_t.ppf(.975,n-1)*sd/math.sqrt(n)) if n>1 else None
    return dict(n=n,mean=mean,sd=sd,median=float(np.median(values)),min=min(values),max=max(values),
        ci95_low=mean-hw if hw is not None else None,ci95_high=mean+hw if hw is not None else None,
        ci_scope='Exploratory run-seed interval conditional on one supplied pretrained base, fixed evaluators/reference and recorded runtime allocation; final-metric variation combines controller and evaluation-source/noise variability, not new-base variability.')

def descriptive_time_stats(values):
    result=scalar_stats(values)
    result['ci95_low']=None;result['ci95_high']=None
    result['ci_scope']='No time CI reported: thread allocation differs by seed and shared process load varies. Mean/SD/range are descriptive, not a hardware-speed ranking.'
    return result

def final_j_hard(metrics):
    """Derived evaluation diagnostic only; never used to change a saved run."""
    value=float(metrics['reward'])-J_HARD_BETA*float(metrics['kl'])
    assert math.isfinite(value)
    return value

def curve_auc(trace,axis,metric):
    x=np.array([row[axis] for row in trace],dtype=float)
    y=np.array([row['metrics'][metric] for row in trace],dtype=float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert len(x)>1 and np.all(np.diff(x)>=0)
    if x[-1]==x[0]:return None
    return float(np.trapezoid(y,x)/(x[-1]-x[0]))

def read_optional(relative):
    path=ROOT/relative
    return json.loads(path.read_text()) if path.exists() else None

def evaluate_matched_frozen_base():
    """Evaluation only, using the exact main final source/noise seeds and sample counts."""
    import time
    import torch
    import core15 as core
    from evaluation15 import Evaluator
    path=ROOT/'results/frozen_base_final.json'
    configs={seed:json.loads((ROOT/'configs/main'/f'grpo_s{seed}.json').read_text()) for seed in SEEDS}
    specifications={str(seed):dict(split=cfg.get('split','test'),n=cfg.get('final_samples',384),
        evaluation_seed=cfg.get('eval_seed',15200)+seed+10000) for seed,cfg in configs.items()}
    if path.exists():
        obj=json.loads(path.read_text());assert obj['specifications']==specifications
        return obj
    torch.set_num_threads(2);base=core.load_base();before=core.tensor_state_hash(base)
    evaluators={split:Evaluator(split) for split in {v['split'] for v in specifications.values()}}
    rows=[]
    for seed in SEEDS:
        spec=specifications[str(seed)];tick=time.perf_counter()
        metrics=evaluators[spec['split']].assess(base,None,n=spec['n'],seed=spec['evaluation_seed'])
        rows.append(dict(seed=seed,metrics=metrics,seconds=time.perf_counter()-tick,**spec))
    assert before==core.tensor_state_hash(base)
    obj=dict(study='mnist15',role='frozen-base evaluation with matched final source/noise samples; no optimization',
        base_hash=before,specifications=specifications,rows=rows,
        total_evaluation_reward_queries=sum(row['n'] for row in rows),training_reward_queries=0,
        summary={key:scalar_stats([r['metrics'][key] for r in rows]) for key in SCALAR_METRICS},
        caveat='Variation here is evaluation source/noise sampling on one fixed base, not variation across pretrained models.')
    for stats in obj['summary'].values():
        stats['ci_scope']='Exploratory evaluation-source/noise-seed interval on one fixed base; no trained-controller or pretraining variation.'
    path.write_text(json.dumps(obj,indent=2,allow_nan=False));return obj

def load_runs(args):
    all_runs={m:{} for m in METHODS};missing=[]
    for method in METHODS:
        for seed in SEEDS:
            path=ROOT/'results/main'/f'{method}_s{seed}.json'
            if not path.exists():missing.append(str(path.relative_to(ROOT)));continue
            run=json.loads(path.read_text())
            assert run['config']['method']==method and int(run['config']['seed'])==seed,path
            assert run['status'] in ('completed','failed'),path
            run['_file']=str(path.relative_to(ROOT))
            trace=run.get('trace',[])
            assert trace or run['status']=='failed',(path,'completed run missing initial curve point')
            if trace:
                assert trace[0]['batch']==0,(path,'missing initial curve point')
                assert trace[0]['queries']==0 and trace[0]['optimizer_updates']==0,(path,'nonzero initial budget')
            assert run['base_hash_before']==run['base_hash_after'],(path,'base weights changed')
            curve_n=int(run['config'].get('eval_samples',128))
            for row in trace:
                for key in ['batch','queries','optimizer_updates','seconds']:
                    assert finite_number(row[key]),(path,key,row)
                assert row['metrics']['n']==curve_n,(path,'curve sample count differs from config')
                assert row['optimizer_updates']==row['batch'],(path,'curve update/batch mismatch')
                assert row['queries']==(0 if method=='gt_matching' else row['batch']*args.paths_per_batch),(path,'curve query/batch mismatch')
                for key in SCALAR_METRICS:
                    assert finite_number(row['metrics'][key]),(path,key,row)
            if method=='gt_matching':
                assert run['costs']['training_reward_queries']==0,path
                assert all(row['queries']==0 for row in trace),path
                assert (run.get('auc') or {}).get('reward_queries') is None,path
            if run['status']=='completed':
                assert trace[-1]['batch']==args.expected_batches,(path,'truncated completed curve')
                every=int(run['config'].get('eval_every',20))
                expected_grid=sorted({0,*range(every,args.expected_batches+1,every),args.expected_batches})
                assert [row['batch'] for row in trace]==expected_grid,(path,'unexpected evaluation grid')
                assert run['costs']['optimizer_updates']==args.expected_batches,(path,'unmatched updates')
                assert run['costs']['training_reward_queries']==(0 if method=='gt_matching' else args.expected_batches*args.paths_per_batch),(path,'query budget')
                assert trace[-1]['queries']==run['costs']['training_reward_queries'],(path,'curve/cost query mismatch')
                assert run['final']['n']==int(run['config'].get('final_samples',384)),(path,'final sample count differs from config')
                for key in SCALAR_METRICS:
                    assert finite_number(run['final'][key]),(path,'nonfinite final metric',key)
                for auc_axis,trace_axis in [('reward_queries','queries'),('updates','optimizer_updates'),('seconds','seconds')]:
                    for key in PLOT_METRICS:
                        calculated=curve_auc(trace,trace_axis,key) if not (auc_axis=='reward_queries' and method=='gt_matching') else None
                        stored=((run.get('auc') or {}).get(auc_axis) or {}).get(key)
                        if calculated is not None:
                            assert finite_number(stored),(path,'missing completed-run AUC',auc_axis,key)
                            assert math.isclose(stored,calculated,rel_tol=1e-8,abs_tol=1e-10),(path,'AUC inconsistency',auc_axis,key)
                        if method!='gt_matching' and auc_axis=='reward_queries':
                            assert math.isclose(calculated,curve_auc(trace,'optimizer_updates',key),rel_tol=1e-8,abs_tol=1e-10),(path,'linear query/update AUC mismatch',key)
            else:
                assert run.get('failure'),(path,'failure missing reason')
            all_runs[method][seed]=run
    if missing and not args.allow_partial:
        raise RuntimeError(f'{len(missing)} main records missing; first: {missing[:5]}')
    return all_runs,missing

def diagnostics_summary(runs):
    warnings=[]
    for seed,run in runs.items():
        for row in run.get('batch_diagnostics',[]):
            for key,value in row.items():
                if key=='batch':continue
                if value is None or (isinstance(value,float) and not math.isfinite(value)):
                    warnings.append(dict(seed=seed,batch=row.get('batch'),field=key,value=value,
                        note='Diagnostic warning, not silently dropped; gradient-clipping overflow can affect updates.'))
        for warning in run.get('warnings',[]):warnings.append(dict(seed=seed,warning=warning))
    return warnings

def source_evaluation_audit(runs):
    results=[]
    for seed in SEEDS:
        by_method={m:runs[m][seed] for m in METHODS if seed in runs[m] and runs[m][seed]['status']=='completed'}
        hashes={m:r['final'].get('source_indices_sha256') for m,r in by_method.items()}
        results.append(dict(seed=seed,final_source_hashes=hashes,
            compared_methods=len(hashes),shared_source_indices=len(set(hashes.values()))==1 if len(hashes)>1 else None,
            note='Diagnostic only; fixed initial source sampling is imposed by rollout code. This check does not prove a global tilted endpoint constraint.'))
    return results

def build_summary(runs,missing,args):
    methods={};completed={m:{seed:r for seed,r in rows.items() if r['status']=='completed'} for m,rows in runs.items()}
    matched_base=read_optional('results/frozen_base_final.json')
    base_by_seed={row['seed']:row for row in matched_base['rows']} if matched_base else {}
    base_j_by_seed={seed:final_j_hard(row['metrics']) for seed,row in base_by_seed.items()}
    base_j_stats=scalar_stats(list(base_j_by_seed.values())) if matched_base else None
    if base_j_stats is not None:
        base_j_stats['ci_scope']='Exploratory evaluation-source/noise-seed interval on one fixed base; no trained-controller or pretraining variation.'
    for method in METHODS:
        rows=runs[method];good=completed[method];bad={s:r for s,r in rows.items() if r['status']=='failed'}
        metrics={key:scalar_stats([r['final'][key] for r in good.values()]) for key in SCALAR_METRICS}
        auc={}
        for title,axis in [('reward_queries','queries'),('updates','optimizer_updates'),('seconds','seconds')]:
            auc[title]=None if title=='reward_queries' and method=='gt_matching' else {
                key:(descriptive_time_stats if title=='seconds' else scalar_stats)([curve_auc(r['trace'],axis,key) for r in good.values()]) for key in PLOT_METRICS}
        initial_rows=[r['trace'][0]['metrics'] for r in rows.values() if r.get('trace')]
        initial={key:scalar_stats([r[key] for r in initial_rows]) for key in SCALAR_METRICS
                 if all(key in r for r in initial_rows)}
        base_pairs=[s for s in good if s in base_by_seed]
        if matched_base:
            for seed in base_pairs:
                assert good[seed]['final']['source_indices_sha256']==base_by_seed[seed]['metrics']['source_indices_sha256'],(method,seed,'unmatched frozen-base final inputs')
                cfg=good[seed]['config'];base_spec=base_by_seed[seed]
                assert good[seed]['base_hash_before']==matched_base['base_hash'],(method,seed,'different frozen base')
                assert base_spec['evaluation_seed']==cfg.get('eval_seed',15200)+seed+10000,(method,seed,'unmatched final evaluation noise seed')
                assert base_spec['split']==cfg.get('split','test') and base_spec['n']==good[seed]['final']['n'],(method,seed,'unmatched final split/sample count')
        j_by_seed={seed:final_j_hard(run['final']) for seed,run in good.items()}
        methods[method]=dict(name=NAMES[method],expected=3,recorded=len(rows),completed=len(good),failed=len(bad),
            missing=3-len(rows),completed_seeds=list(good),failed_seeds=list(bad),final=metrics,initial=initial,auc=auc,
            costs_all_attempts={key:(descriptive_time_stats if key.endswith('_seconds') else scalar_stats)([r['costs'][key] for r in rows.values() if key in r['costs']]) for key in COST_KEYS},
            cost_totals_all_attempts={key:sum(r['costs'].get(key,0) for r in rows.values()) for key in COST_KEYS},
            failures=[dict(seed=s,file=r['_file'],failure=r['failure'],costs=r.get('costs',{}),
                last_saved_batch=r['trace'][-1]['batch'] if r.get('trace') else None,
                partial_auc=r.get('partial_auc')) for s,r in bad.items()],
            diagnostic_warnings=diagnostics_summary(rows),
            individual_completed=[dict(seed=s,file=r['_file'],final=r['final'],
                query_auc={k:curve_auc(r['trace'],'queries',k) for k in PLOT_METRICS} if method!='gt_matching' else None,
                update_auc={k:curve_auc(r['trace'],'optimizer_updates',k) for k in PLOT_METRICS},
                costs=r['costs']) for s,r in good.items()],
            final_minus_matched_frozen_base={key:scalar_stats([good[s]['final'][key]-base_by_seed[s]['metrics'][key] for s in base_pairs]) for key in SCALAR_METRICS} if matched_base else None,
            diagnostic_j_hard=dict(final=scalar_stats(list(j_by_seed.values())),
                matched_base_delta=scalar_stats([j_by_seed[s]-base_j_by_seed[s] for s in base_pairs]) if matched_base else None,
                matched_pair_seeds=base_pairs,excluded_failed_seeds=list(bad),
                per_seed=[dict(seed=s,value=value,matched_base_value=base_j_by_seed.get(s),
                    delta_to_matched_base=value-base_j_by_seed[s] if s in base_j_by_seed else None)
                    for s,value in j_by_seed.items()]),
            interpretation='Completed-run conditional accuracy; all finite outliers retained. Numerical failures are separate reliability outcomes.')
    paired={}
    for left,right in [('ea_grpo','grpo'),('ea_anneal','grpo'),('ea_anneal','ea_grpo'),('ea_grpo','ram_local')]:
        seeds=[s for s in SEEDS if s in completed[left] and s in completed[right]]
        pair={}
        for metric in PLOT_METRICS:
            pair[metric]=dict(final=scalar_stats([completed[left][s]['final'][metric]-completed[right][s]['final'][metric] for s in seeds]),
                auc_reward_queries=scalar_stats([curve_auc(completed[left][s]['trace'],'queries',metric)-curve_auc(completed[right][s]['trace'],'queries',metric) for s in seeds]),
                preferred_direction=METRIC_DIRECTIONS.get(metric))
        paired[f'{left}_minus_{right}']=dict(left=left,right=right,complete_pair_seeds=seeds,n=len(seeds),df=len(seeds)-1 if len(seeds)>1 else None,
            metrics=pair,
            left_completed_right_failed=[s for s in SEEDS if s in completed[left] and s in runs[right] and runs[right][s]['status']=='failed'],
            right_completed_left_failed=[s for s in SEEDS if s in completed[right] and s in runs[left] and runs[left][s]['status']=='failed'],
            note='Exploratory paired controller-seed interval on a single base. With all3 pairs df=2. No multiplicity correction; no new-base population claim.')
    ref={split:read_optional(f'results/reference_{split}.json') for split in ['val','test']}
    runtime=read_optional('runtime_amendment.json')
    runtime_observed={str(seed):sorted({int(runs[m][seed]['config']['threads']) for m in METHODS if seed in runs[m]}) for seed in SEEDS}
    if runtime:
        for seed,values in runtime_observed.items():
            assert not values or values==[int(runtime['threads_by_seed'][seed])],('runtime allocation differs from recorded amendment',seed,values)
    return dict(study='mnist15',schema_version=1,methods_order=METHODS,seeds=SEEDS,
        independent_pretrained_bases=1,expected_main_attempts=24,
        recorded_attempts=sum(len(v) for v in runs.values()),completed_attempts=sum(len(v) for v in completed.values()),
        failed_attempts=sum(r['status']=='failed' for v in runs.values() for r in v.values()),missing=missing,
        expected_batches=args.expected_batches,expected_paths_per_batch=args.paths_per_batch,
        methods=methods,paired=paired,source_evaluation_audit=source_evaluation_audit(runs),
        diagnostic_j_hard=dict(expression='final.reward - 0.02 * final.kl',beta=J_HARD_BETA,
            preferred_direction='higher',frozen_base=base_j_stats,
            frozen_base_per_seed=[dict(seed=s,value=v) for s,v in base_j_by_seed.items()],
            scope='Common derived evaluation scale, not a claim that every method exactly optimized this objective. AM learned a smooth reward; GT matching optimized matching MSE without a KL penalty; Flow-GRPO and EA use different surrogates.',
            aggregation='Compute J and matched-base differences within each completed seed before mean/sampleSD/min/max. Failed final values remain absent; all finite values are retained. Uses final evaluation samples, not curve checkpoints.'),
        reference_metadata=ref,matched_frozen_base=matched_base,runtime_amendment=runtime,
        observed_threads_by_seed=runtime_observed,task=read_optional('task_config.json'),
        classifier_validation=read_optional('results/classifiers_validation.json'),
        classifier_test=read_optional('results/classifiers_test.json'),
        baseline_quality=read_optional('results/calibration_base.json'),
        group_diversity=read_optional('results/calibration_group_diversity.json'),
        policies=dict(finite_outliers='All finite results retained without trimming, clipping, winsorizing, successful-seed substitution or hidden exclusions.',
            failed_metrics='Failed runs receive no invented final metrics and are excluded from completed-run AUC aggregates. Their stored partial_auc remains available, including when a final-evaluation failure follows the last scheduled curve checkpoint. Completion is separate; conditional means may be selection-biased.',
            oracle_queries='GT matching sees target TRAIN examples, has zero training reward queries and undefined query-axis AUC. Compare update/time curves and data access separately.',
            privileged_am='AM has a smooth differentiable oracle and additional gradient access; not the same information setting as black-box methods.',
            source='Source inputs sampled from the original source distribution, not tilted by terminal success. A global target tilt remains a diagnostic, not a proven achieved SB constraint.',
            evaluator='Classifier labels are proxy judgments rather than human ground truth for generated images. Independent means separate trained architecture/seed, not independent data collection.',
            reference='Global tilted reference has finite support and effective sample size reported in reference metadata. Seed intervals do not include reference or evaluator uncertainty.',
            evaluation_samples='Learning-curve metrics use configured eval_samples (128); final metrics use configured final_samples (384) and separate final evaluation seeds. Final metrics are not substituted into the learning-curve AUC.',
            sparse_auc='Normalized trapezoidal AUC uses only the saved checkpoints0/20/40/60, not all60 updates; unobserved between-checkpoint outcomes cannot be inferred.',
            runtime='Seed2101 uses2CPUthreads, seeds2102/2103 use1 after the recorded pre-start amendment. Within each seed methods share allocation, but wall-time curves/pooled durations are confounded by allocation and concurrent load. No wall-speed ranking or time CI is claimed.',
            prior_peek='Previous scratch work inspected test and monitored discarded classifiers. Current models, leg and threshold use TRAIN fit/validation; test is not pristine to the researcher.',
            uncertainty='Three controller seeds on one supplied checkpoint; sampleSD/min/max descriptive. Paired t intervals exploratory, df2 only for three complete pairs.'))

def save_csv(summary):
    rows=[]
    for method in METHODS:
        item=summary['methods'][method]
        for category,metrics in [('final',item['final']),('initial',item['initial']),('cost',item['costs_all_attempts'])]:
            for metric,stats in metrics.items():
                rows.append(dict(method=method,name=item['name'],completed=item['completed'],failed=item['failed'],category=category,metric=metric,**{k:stats.get(k) for k in ['n','mean','sd','median','min','max','ci95_low','ci95_high']}))
        for axis,metrics in item['auc'].items():
            for metric in PLOT_METRICS:
                stats=metrics[metric] if metrics is not None else {}
                rows.append(dict(method=method,name=item['name'],completed=item['completed'],failed=item['failed'],category=f'auc_{axis}',metric=metric,**{k:stats.get(k) for k in ['n','mean','sd','median','min','max','ci95_low','ci95_high']}))
        for category,key in [('diagnostic_final','final'),('diagnostic_delta_to_matched_base','matched_base_delta')]:
            stats=item['diagnostic_j_hard'][key] or {}
            rows.append(dict(method=method,name=item['name'],completed=item['completed'],failed=item['failed'],category=category,metric='j_hard',
                **{k:stats.get(k) for k in ['n','mean','sd','median','min','max','ci95_low','ci95_high']}))
    fields=['method','name','completed','failed','category','metric','n','mean','sd','median','min','max','ci95_low','ci95_high']
    with (ROOT/'results/summary15.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def plot_learning(runs,summary):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(3,2,figsize=(14,13))
    panels=[('queries','reward','Terminal hard reward ↑'),('queries','independent_success','Independent classifier + attribute ↑'),
            ('queries','sw1_real_subtype','Feature SW1 to real held-out subtype ↓'),('queries','sw1_global','Feature SW1 to frozen-output global tilt ↓'),
            ('optimizer_updates','independent_success','Update budget: independent success ↑'),('seconds','sw1_real_subtype','Per-seed time: mixed threads/load, descriptive only')]
    for ax,(axis,metric,title) in zip(axes.flat,panels):
        for method in METHODS:
            if axis=='queries' and method=='gt_matching':continue
            good=[r for r in runs[method].values() if r['status']=='completed']
            if good and axis=='seconds':
                # Each run retains its observed times. Averaging x at a shared
                # update would not define performance at a common time deadline.
                for r in good:
                    ax.plot([row['seconds'] for row in r['trace']],
                        [row['metrics'][metric] for row in r['trace']],
                        color=COLORS[method],ls='--' if method in ('am','gt_matching') else '-',
                        lw=1.2,alpha=.65)
            elif good:
                common=set.intersection(*[set(row['batch'] for row in r['trace']) for r in good])
                batches=sorted(common)
                x=[];y=[]
                for batch in batches:
                    found=[next(row for row in r['trace'] if row['batch']==batch) for r in good]
                    x.append([row[axis] for row in found]);y.append([row['metrics'][metric] for row in found])
                x=np.mean(x,axis=1);y=np.array(y)
                style='--' if method in ('am','gt_matching') else '-'
                ax.plot(x,y.mean(1),color=COLORS[method],ls=style,lw=2)
                ax.fill_between(x,y.min(1),y.max(1),color=COLORS[method],alpha=.10,linewidth=0)
            for r in runs[method].values():
                if r['status']!='failed' or not r.get('trace'):continue
                tx=[q[axis] for q in r['trace']];ty=[q['metrics'][metric] for q in r['trace']]
                ax.plot(tx,ty,':',color=COLORS[method],alpha=.45,lw=.8)
                ax.plot(tx[-1],ty[-1],'x',color=COLORS[method],ms=7)
        ax.set_title(title);ax.grid(alpha=.2)
        ax.set_xlabel({'queries':'Training terminal evaluations','optimizer_updates':'Optimizer updates','seconds':'Training seconds (mixed runtime; no speed ranking)'}[axis])
        if metric in ('reward','independent_success'):ax.set_ylim(-.03,1.03)
        else:ax.set_ylabel('SW1, standardized classifier features')
    legend=[Line2D([0],[0],color=COLORS[m],lw=2,ls='--' if m in ('am','gt_matching') else '-',
        label=f"{NAMES[m]} [{summary['methods'][m]['completed']}/3]") for m in METHODS]
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,.963),ncol=3,fontsize=9,frameon=False)
    fig.suptitle('MNIST pretrained bridge adaptation: one supplied base, three controller seeds',fontsize=15,y=.995)
    fig.text(.5,.015,
        'Query/update panels: completed-run mean and observed seed min–max; time panel: individual runs. Finite outliers remain.\n'
        'Numerical failures: partial dotted curves and ×; completion counts in legend. Oracle has target TRAIN samples and no query-axis AUC.\n'
        'AM uses a smooth privileged oracle. Global tilt is diagnostic; classifier/reference uncertainty is not covered by seed spread.\n'
        'Curve samples: 128 at each saved checkpoint; separate final samples: 384. Shading is not a confidence interval.\n'
        'Runtime amendment: seed2101 used2threads; seeds2102/2103 used1. Observed times mix allocation and shared load.',
        ha='center',va='bottom',fontsize=9)
    fig.tight_layout(rect=(0,.10,1,.90));fig.savefig(ROOT/'learning15.png',dpi=180);plt.close(fig)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--allow-partial',action='store_true')
    parser.add_argument('--evaluate-base',action='store_true',help='Only evaluate the frozen base with matched final source/noise samples; never train.')
    parser.add_argument('--expected-batches',type=int,default=60);parser.add_argument('--paths-per-batch',type=int,default=32)
    args=parser.parse_args()
    if args.evaluate_base:
        obj=evaluate_matched_frozen_base();print(json.dumps(dict(status='frozen_base_evaluated',rows=len(obj['rows']),training_reward_queries=0,evaluation_reward_queries=obj['total_evaluation_reward_queries'])));return
    runs,missing=load_runs(args);summary=build_summary(runs,missing,args)
    (ROOT/'results/summary15.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    save_csv(summary);plot_learning(runs,summary)
    print(json.dumps(dict(status='written',recorded=summary['recorded_attempts'],completed=summary['completed_attempts'],failed=summary['failed_attempts'],missing=len(missing))))

if __name__=='__main__':main()
