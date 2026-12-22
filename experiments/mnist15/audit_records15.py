"""Audit saved MNIST15 main records without loading or running any model.

Only JSON, source text, checkpoint bytes for hashing, and archived label/index
arrays are read. The sole output is results/audit_final15.json.
"""
from __future__ import annotations

import ast
import datetime
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ('dpok', 'flow_grpo', 'ram_local', 'grpo', 'ea_grpo', 'ea_anneal', 'am', 'gt_matching')
SEEDS = (2101, 2102, 2103)


def read(name):
    return json.loads((ROOT / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(finite_tree(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def normalized_auc(trace, axis, metric):
    x = [r[axis] for r in trace]
    y = [r['metrics'][metric] for r in trace]
    return sum((b-a)*(u+v)/2 for a,b,u,v in zip(x[:-1],x[1:],y[:-1],y[1:]))/(x[-1]-x[0])


def main():
    errors = []
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            errors.append(name)

    lock, amendment = read('main_code_lock.json'), read('runtime_amendment.json')
    long_lock = read('oracle_long_design_lock.json')
    expected_names = sorted(f'{m}_s{s}.json' for m in METHODS for s in SEEDS)
    check('exact_24_main_json', sorted(p.name for p in (ROOT/'results/main').glob('*.json')) == expected_names)
    check('exact_24_main_config_files', sorted(p.name for p in (ROOT/'configs/main').glob('*.json')) == expected_names)
    for name, expected in lock.items():
        if name != 'main_configs':
            check('locked_file:' + name, sha(ROOT/name) == expected)
    check('oracle_long_script_unchanged', sha(ROOT/'oracle_long15.py') == long_lock['hashes']['oracle_long15.py'])
    changes = {r['file']:r for r in amendment['changes']}
    expected_changed = {f'configs/main/{m}_s{s}.json' for m in METHODS for s in (2102,2103)}
    expected_changed |= {f'configs/oracle_long/gt_matching_s{s}.json' for s in (2102,2103)}
    check('runtime_amendment_exact_18_files', len(amendment['changes']) == 18 and set(changes) == expected_changed)
    for name, row in changes.items():
        old, new = read(row['original']), read(name)
        original_lock = lock['main_configs'][Path(name).name] if '/main/' in name else long_lock['hashes'][name]
        diffs = sorted(k for k in set(old)|set(new) if old.get(k) != new.get(k))
        check('runtime_original_hash:'+name, sha(ROOT/row['original']) == row['old_sha256'] == original_lock)
        check('runtime_current_hash:'+name, sha(ROOT/name) == row['new_sha256'])
        check('runtime_only_threads:'+name, diffs == ['threads'] == row['changed_keys'] and old['threads'] == 2 and new['threads'] == 1)
    for method in METHODS:
        name = f'{method}_s2101.json'
        check('seed2101_config_unchanged:'+name, sha(ROOT/'configs/main'/name) == lock['main_configs'][name])
    check('seed2101_oracle_long_unchanged', sha(ROOT/'configs/oracle_long/gt_matching_s2101.json') == long_lock['hashes']['configs/oracle_long/gt_matching_s2101.json'])
    archive = read('results/input_audit.json')
    for row in archive['checks']:
        check('archived_file:'+row['file'], sha(ROOT/'vendor/mnist_sb_light'/row['file']) == row['expected'])

    defaults = {}
    for node in ast.parse((ROOT/'train15.py').read_text()).body:
        if isinstance(node, ast.ClassDef) and node.name == 'Config':
            defaults = {v.target.id:ast.literal_eval(v.value) for v in node.body if isinstance(v,ast.AnnAssign) and v.value is not None}
    task = read('task_config.json')
    task_hash = hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest()
    split = read('configs/data_split.json')
    fit_rows, val_rows = np.asarray(split['fit_rows']), np.asarray(split['validation_rows'])
    with np.load(ROOT/'vendor/mnist_sb_light/data/mnist_train.npz') as z:
        labels, original_indices = z['labels'].copy(), z['original_indices'].copy()
    check('fit_validation_disjoint', not np.intersect1d(fit_rows,val_rows).size)
    check('fit_validation_partition_complete', len(fit_rows)==18525 and len(val_rows)==4631 and np.array_equal(np.sort(np.r_[fit_rows,val_rows]),np.arange(len(labels))))
    source_indices = original_indices[fit_rows][labels[fit_rows]==task['source_label']]
    source_hash = hashlib.sha256(source_indices.tobytes()).hexdigest()
    oracle_manifest = read('configs/oracle_subset.json')
    oracle_fit_rows = np.asarray(oracle_manifest['fit_rows'], dtype=np.int64)
    oracle_original_indices = np.asarray(oracle_manifest['original_indices'], dtype=np.int64)
    oracle_hash = hashlib.sha256(oracle_original_indices.tobytes()).hexdigest()
    check('oracle_471_fit_identity_and_true_label', len(oracle_fit_rows)==471 and
          np.array_equal(original_indices[fit_rows][oracle_fit_rows],oracle_original_indices) and
          np.all(labels[fit_rows][oracle_fit_rows]==7))

    pipeline = read('results/pipeline.json')
    pipe_rows = {r['file']:r for r in pipeline['attempts']}
    check('pipeline_exact_24_attempts', len(pipeline['attempts'])==24 and sorted(pipe_rows)==expected_names)
    check('pipeline_workers_and_no_infrastructure_errors', pipeline['workers']==3 and not any('infrastructure_error' in r for r in pipeline['attempts']))
    runs, summaries = {}, []
    auc_errors = []
    for name in expected_names:
        d = read('results/main/'+name)
        cfg = {**defaults, **read('configs/main/'+name)}
        method, seed = cfg['method'], cfg['seed']
        runs[(method,seed)] = d
        c, trace, logs, f = d['costs'], d['trace'], d['batch_diagnostics'], d['final']
        prefix = name+':'
        check(prefix+'completed_finite', d['status']=='completed' and d['failure'] is None and d['partial_auc'] is None and f is not None and finite_tree(d))
        check(prefix+'actual_config_matches', d['config']==cfg)
        check(prefix+'expected_threads', cfg['threads']==(2 if seed==2101 else 1))
        check(prefix+'task_and_runner_hash', d['task']==task and d['task_config_sha256']==task_hash and d['runner_code_sha256']==lock['train15.py'])
        check(prefix+'frozen_base', d['base_hash_before']==d['base_hash_after'])
        check(prefix+'source_and_parameter_count', d['source_fit_count']==len(source_indices)==5394 and d['source_fit_indices_sha256']==source_hash and d['trainable_parameters']==1645)
        check(prefix+'pipeline_agrees', pipe_rows[name]['status']==d['status'] and pipe_rows[name]['seconds']==c['total_seconds'])
        check(prefix+'saved_checkpoints_present', (ROOT/'results/main'/name).with_suffix('.pt').is_file() and all((ROOT/'results/main/checkpoints'/Path(name).stem/f'update_{k:04d}.pt').is_file() for k in (20,40,60)))
        check(prefix+'sixty_updates_and_logs', c['optimizer_updates']==60 and [r['batch'] for r in logs]==list(range(1,61)) and [r['optimizer_updates'] for r in logs]==list(range(1,61)))
        check(prefix+'trace_schedule', [r['batch'] for r in trace]==[0,20,40,60] and [r['optimizer_updates'] for r in trace]==[0,20,40,60])
        check(prefix+'eval_count_and_axis', all(r['metrics']['n']==128 for r in trace) and f['n']==384 and c['eval_reward_queries']==896 and c['evaluation_transitions']==26880 and len({r['metrics']['source_indices_sha256'] for r in trace})==1)
        check(prefix+'time_monotonic_and_accounted', all(a['seconds']<b['seconds'] for a,b in zip(trace[:-1],trace[1:])) and math.isclose(trace[-1]['seconds'],c['training_seconds'],rel_tol=1e-12) and c['total_seconds']+1e-6>=sum(c[k] for k in ('training_seconds','evaluation_seconds','setup_seconds')))
        gt = method=='gt_matching'
        expected_costs = dict(training_reward_queries=0 if gt else 1920,
          learning_hard_reward_queries=0 if gt or method=='am' else 1920,
          diagnostic_hard_reward_queries=1920 if method=='am' else 0,
          smooth_reward_evaluations=1920 if method=='am' else 0,
          rollout_stochastic_transitions=0 if gt else 55680,
          rollout_deterministic_transitions=0 if gt else 1920,
          controller_rollout_transitions=0 if gt else 57600,
          controller_forward_examples=1920 if gt else 71040,
          base_drift_evaluations=1920 if gt else 115200 if method=='am' else 72960 if method=='ram_local' else 57600,
          base_vjp_examples=57600 if method=='am' else 15360 if method=='ram_local' else 0,
          source_sample_exposures=1920 if gt else 240,
          target_sample_exposures=1920 if gt else 0,
          matching_training_points=1920 if gt else 0,
          oracle_setup_classifier_evaluations=481 if gt else 0)
        check(prefix+'all_compute_and_information_counters', all(c[k]==v for k,v in expected_costs.items()))
        check(prefix+'query_axis', [r['queries'] for r in trace]==([0,0,0,0] if gt else [0,640,1280,1920]) and all(r['queries']==(0 if gt else r['batch']*32) for r in logs))
        if gt:
            o = d['oracle_subset']
            check(prefix+'oracle_partition_and_identity', o['partition']=='fit' and o['selected_count']==471 and o['selected_original_indices_sha256']==oracle_hash and o['threshold']==task['threshold'] and o['frozen_reward_argmax_filter'])
            check(prefix+'oracle_no_training_task_rewards', all(r['task_reward_queries']==0 and r['intermediate_task_rewards']==0 for r in logs))
            check(prefix+'oracle_no_query_auc', d['auc']['reward_queries'] is None and d['auc_reward_queries'] is None and d['auc_sw1_global_queries'] is None)
        else:
            check(prefix+'no_target_examples', d['oracle_subset'] is None and d['oracle_data_access']=='No target samples in optimizer')
            check(prefix+'batch_group_and_rewards', all(r['scored_paths']==32 and math.isclose(r['reward_mean']*32,r['reward_successes'],abs_tol=1e-5) and math.isclose(sum(r[k] for k in ('all_fail_group_fraction','all_success_group_fraction','mixed_reward_group_fraction')),1,abs_tol=1e-8) for r in logs))
            check(prefix+'time_sample_indices', all(len(r['selected_time_indices'])==8 and len(set(r['selected_time_indices']))==8 and r['selected_time_indices']==sorted(r['selected_time_indices']) and min(r['selected_time_indices'])>=0 and max(r['selected_time_indices'])<29 for r in logs))
            check(prefix+'task_reward_metadata', ('smooth reward with reward gradients' in d['task_reward_policy']) if method=='am' else ('no intermediate task rewards or reward gradients' in d['task_reward_policy']))
            for row in logs:
                active = method=='ea_grpo' or (method=='ea_anneal' and row['batch']<20)
                weight = 1.0 if method=='ea_grpo' or row['batch']<=10 else max(0,(20-row['batch'])/10)
                check(prefix+f'ea_schedule_{row["batch"]}', row['ea_branch_active']==active and row['ea_weight']==(weight if active else 0) and row['exploratory_paths']==4*row['pilot_failed_groups'] and 0<=row['exploratory_successes']<=row['exploratory_paths']<=16)
        for axis, key in [('optimizer_updates','updates'),('seconds','seconds')]+([] if gt else [('queries','reward_queries')]):
            for metric, observed in d['auc'][key].items():
                expected = normalized_auc(trace,axis,metric)
                if not math.isclose(expected,observed,rel_tol=1e-10,abs_tol=1e-10):
                    auc_errors.append(dict(file=name,axis=key,metric=metric,observed=observed,expected=expected))
        summaries.append(dict(file=name,sha256=sha(ROOT/'results/main'/name),method=method,seed=seed,threads=cfg['threads'],status=d['status'],
          updates=c['optimizer_updates'],training_reward_queries=c['training_reward_queries'],eval_reward_queries=c['eval_reward_queries'],
          trainable_parameters=d['trainable_parameters'],base_hash=d['base_hash_before'],source_hash=d['source_fit_indices_sha256'],
          training_seconds=c['training_seconds'],evaluation_seconds=c['evaluation_seconds'],total_seconds=c['total_seconds'],
          final_reward=f['reward'],final_independent_success=f['independent_success'],final_kl=f['kl'],final_sw1_real_subtype=f['sw1_real_subtype']))
    check('all_saved_aucs_recomputed', not auc_errors)
    check('one_shared_frozen_base', len({d['base_hash_before'] for d in runs.values()})==1)
    prefix_comparisons = []
    for seed in SEEDS:
        group = [runs[(m,seed)] for m in METHODS]
        check(f'seed_{seed}_same_controller_initialization', len({d['initial_controller_hash'] for d in group})==1)
        check(f'seed_{seed}_same_final_eval_source', len({d['final']['source_indices_sha256'] for d in group})==1)
        check(f'seed_{seed}_same_initial_eval_metrics', all(d['trace'][0]['metrics']==group[0]['trace'][0]['metrics'] for d in group))
        check(f'seed_{seed}_same_eval_noise_configuration', len({(d['config']['eval_seed'],d['config']['eval_samples'],d['config']['final_samples']) for d in group})==1)
        nongt = [runs[(m,seed)] for m in METHODS if m!='gt_matching']
        check(f'seed_{seed}_same_selected_time_rng', all([r['selected_time_indices'] for r in d['batch_diagnostics']]==[r['selected_time_indices'] for r in nongt[0]['batch_diagnostics']] for d in nongt))
        a = runs[('ea_grpo',seed)]['batch_diagnostics'][:10]
        b = runs[('ea_anneal',seed)]['batch_diagnostics'][:10]
        clean = lambda row:{k:v for k,v in row.items() if k not in ('method','training_seconds')}
        prefix_comparisons.append(dict(seed=seed,all_first10_scalar_and_index_fields_exact=all(clean(x)==clean(y) for x,y in zip(a,b))))
    totals = {k:sum(d['costs'][k] for d in runs.values()) for k in ('optimizer_updates','training_reward_queries','learning_hard_reward_queries','diagnostic_hard_reward_queries','eval_reward_queries','smooth_reward_evaluations','oracle_setup_classifier_evaluations','target_sample_exposures','matching_training_points','controller_rollout_transitions','base_drift_evaluations','base_vjp_examples','controller_forward_examples','evaluation_transitions','training_seconds','evaluation_seconds','setup_seconds','total_seconds')}
    report = dict(audited_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=3))).isoformat(),
      scope='Final 24 main JSON/config/lock/data-index/counter audit only. No model deserialization, inference, training, reward calls, or changed scientific code.',
      all_checks_passed=not errors,checks_total=len(checks),checks=checks,errors=errors,
      attempts=24,completed=sum(d['status']=='completed' for d in runs.values()),failed=sum(d['status']=='failed' for d in runs.values()),
      main_pipeline_wall_seconds=pipeline['wall_seconds'],threads_by_seed=amendment['threads_by_seed'],
      task_file_sha256=lock['task_config.json'],task_canonical_json_sha256=task_hash,
      source_fit_count=len(source_indices),source_fit_hash=source_hash,oracle_fit_count=len(oracle_fit_rows),oracle_fit_hash=oracle_hash,
      numerical_failures=0,auc_discrepancies=auc_errors,ea_first10_prefix_checks=prefix_comparisons,totals=totals,records=summaries,
      limitations=['A recorded state hash is audited without loading a model; this does not repeat inference or quality measurements.',
        'FIT source and oracle identities/true labels checked from archived TRAIN indices. Attribute/classifier acceptance not re-evaluated.',
        'Runtime allocation differs across seeds, remains matched across methods within seed, and is disclosed in runtime_amendment.json.',
        'The separate 400-update oracle and postprocessing results are outside this completed-main audit.',
        'Finite final outliers retained. No numerical failure does not certify image quality or absence of reward exploitation.',
        'Sum of per-run durations is neither pipeline wall time nor measured process CPU time.'])
    out=ROOT/'results/audit_final15.json'
    out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({k:report[k] for k in ('all_checks_passed','checks_total','errors','attempts','completed','failed','main_pipeline_wall_seconds','ea_first10_prefix_checks','totals')},indent=2))
    raise SystemExit(0 if not errors else 1)


if __name__=='__main__':
    main()
