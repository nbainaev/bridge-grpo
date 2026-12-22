"""Validate and summarize the complete bridge14 study, without pseudoreplication.

Run ``python summarize.py`` after all 144 tuning, 210 main, and 40 mechanism
runs finish. ``python summarize.py --check-only`` reports completion and checks
the inputs without writing deliverables. Main uncertainty over pretraining is
computed from THREE base-level means, never from thirty nominally independent
runs. Controller intervals are explicitly conditional on fixed base(s).

Outputs: results/summary.json, results/summary.csv, results/mechanism.csv,
and bridge14.png. Only aggregate scalar result files are read; raw trajectory
or reference-pool arrays are neither loaded nor included in the outputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
TUNED_METHODS = ['dpok', 'flow_grpo', 'ram_local', 'grpo', 'ea_grpo', 'am']
METHODS = ['dpok', 'flow_grpo', 'ram_local', 'grpo', 'ea_grpo', 'ea_anneal', 'am']
BASES = ['401', '402', '403']
SEEDS = list(range(201, 211))
TUNE_SEEDS = [31, 32]
MECHANISM_SEEDS = list(range(41, 49))
MECHANISMS = ['ea_full', 'ea_drift_only', 'split_only', 'grpo_matched', 'ea_warm']
NAMES = {
    'dpok': 'DPOK', 'flow_grpo': 'Flow-GRPO', 'ram_local': 'RAM-local',
    'grpo': 'GRPO-LOO', 'ea_grpo': 'EA fixed', 'ea_anneal': 'EA → GRPO',
    'am': 'AM (smooth oracle)',
}
MECHANISM_NAMES = {
    'ea_full': 'Full EA: shift + bonus + split',
    'ea_drift_only': 'Shift + split, no bonus',
    'split_only': 'Split only, no shift or bonus',
    'grpo_matched': 'GRPO, matched optimizer',
    'ea_warm': 'EA → GRPO, matched optimizer',
}
COLORS = {
    'dpok': '#CC6677', 'flow_grpo': '#228833', 'ram_local': '#AA4499',
    'grpo': '#4477AA', 'ea_grpo': '#EE7733', 'ea_anneal': '#AA3311',
    'am': '#333333',
}
MECHANISM_COLORS = {
    'ea_full': '#EE7733', 'ea_drift_only': '#CCBB44',
    'split_only': '#999999', 'grpo_matched': '#4477AA', 'ea_warm': '#AA3311',
}
WINDOWS = [('1_25', 1, 25), ('26_49', 26, 49), ('50_100', 50, 100),
           ('101_300', 101, 300)]
DIAGNOSTICS = ['exploration_trigger_fraction', 'exploration_success_fraction',
               'all_fail_group_fraction', 'ea_weight', 'ea_sampling_branch',
               'terminal_correction_std', 'advantage_sd', 'gradient_norm']
METRICS = [
    'auc_sw1_queries', 'auc_sw1_transitions', 'final_sw1', 'tail_sw1',
    'tail_auc_sw1', 'final_sw1_ideal', 'final_mode_tv', 'final_mode_tv_ideal',
    'final_kl', 'final_upper', 'final_reward', 'training_seconds',
    'evaluation_seconds', 'optimizer_updates', 'query_count',
    'controller_transitions', 'corrector_transitions', 'total_transitions',
    'mode_lower_left', 'mode_lower_right', 'mode_upper_left', 'mode_upper_right',
]
MAIN_PAIRS = [('ea_anneal', 'grpo'), ('ea_anneal', 'ram_local'),
              ('ea_grpo', 'grpo'), ('ea_grpo', 'ram_local'),
              ('ea_anneal', 'ea_grpo')]
MECHANISM_PAIRS = [('ea_full', 'ea_drift_only'), ('ea_drift_only', 'split_only'),
                   ('split_only', 'grpo_matched'), ('ea_warm', 'ea_full')]


def mean_ci(values, scope, min_mean_n=1):
    """Student-t interval, with explicit undefined values for insufficient data.

    Main conditional means can be reported for a singleton, but its SD/CI are
    undefined. Mechanism summaries require at least two completed seeds even
    for the displayed mean. Missing outcomes are never imputed.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('Expected finite scalar observations; missing outcomes must be explicitly excluded')
    n = len(x)
    descriptive = dict(median=float(np.median(x)) if n else None,
                       min=float(x.min()) if n else None, max=float(x.max()) if n else None)
    if n < max(2, min_mean_n):
        mean = float(x.mean()) if n >= min_mean_n else None
        return dict(n=n, mean=mean, sd=None, se=None, df=max(n-1, 0), **descriptive,
                    ci95_low=None, ci95_high=None, ci95_half_width=None,
                    uncertainty_scope=scope,
                    undefined_reason=('No completed observations' if n == 0 else
                        f'Only {n} completed observation(s); CI needs at least 2 and mean needs {min_mean_n}'))
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    half = float(student_t.ppf(.975, n - 1) * se)
    return dict(n=n, mean=mean, sd=sd, se=se, df=n-1, **descriptive,
                ci95_low=mean-half, ci95_high=mean+half, ci95_half_width=half,
                uncertainty_scope=scope)


def _cluster_stats(means, scope):
    """Do not silently remove a base with no successful observations."""
    present = [v for v in means if v is not None]
    if len(present) == len(BASES):
        return mean_ci(present, scope)
    stats = mean_ci([], scope)
    stats.update(n=len(present), required_n=len(BASES), mean=None,
                 undefined_reason='At least one precommitted base has no successful observations; '
                                  'equal-base grand mean and its CI are undefined.')
    return stats


def _is_complete(run):
    return run.get('status') != 'failed'


def _completion_counts(runs, seeds):
    successful = [s for s in seeds if _is_complete(runs[s])]
    failed = [s for s in seeds if not _is_complete(runs[s])]
    return dict(attempts=len(seeds), successful=len(successful), failed=len(failed),
                completion_fraction=len(successful)/len(seeds),
                failure_fraction=len(failed)/len(seeds),
                successful_seeds=successful, failed_seeds=failed)


def _failure_aware_comparison(left, right, seeds):
    """Reliability and completed-pair AUC categories; no fabricated error penalty."""
    counts = dict(both_completed=0, left_completed_right_failed=0,
                  left_failed_right_completed=0, both_failed=0,
                  both_completed_left_lower_auc=0, both_completed_right_lower_auc=0,
                  both_completed_equal_auc=0)
    for seed in seeds:
        lc, rc = _is_complete(left[seed]), _is_complete(right[seed])
        if lc and rc:
            counts['both_completed'] += 1
            difference = left[seed]['auc_sw1_queries']-right[seed]['auc_sw1_queries']
            if difference < 0: counts['both_completed_left_lower_auc'] += 1
            elif difference > 0: counts['both_completed_right_lower_auc'] += 1
            else: counts['both_completed_equal_auc'] += 1
        elif lc: counts['left_completed_right_failed'] += 1
        elif rc: counts['left_failed_right_completed'] += 1
        else: counts['both_failed'] += 1
    counts.update(total_pairs=len(seeds),
                  reliability_left_wins=counts['left_completed_right_failed'],
                  reliability_right_wins=counts['left_failed_right_completed'],
                  interpretation='Completion is a reliability outcome, separate from AUC among '
                    'both-completed pairs. Failed SW1/AUC is undefined, never replaced by a penalty.')
    return counts


def _validate_diagnostic_warnings(run, path):
    """Allow only explicitly recorded diagnostic nulls, never metric sanitization."""
    warnings = run.get('nonfinite_diagnostic_warnings', [])
    if not isinstance(warnings, list):
        raise ValueError(f'{path.name}: diagnostic warnings must be a list')
    rows = {r['batch']: r for r in run['batch_diagnostics']}
    warned = set()
    for warning in warnings:
        if not isinstance(warning, dict):
            raise ValueError(f'{path.name}: malformed diagnostic warning')
        batch, field, original = warning.get('batch'), warning.get('field'), warning.get('value')
        if batch not in rows or not isinstance(field, str) or field == 'batch' or field not in rows[batch]:
            raise ValueError(f'{path.name}: warning does not identify a stored diagnostic cell')
        if not isinstance(original, str):
            raise ValueError(f'{path.name}: warning must retain the original nonfinite value as text')
        try:
            was_nonfinite = not math.isfinite(float(original))
        except ValueError:
            was_nonfinite = False
        if not was_nonfinite or rows[batch][field] is not None or (batch, field) in warned:
            raise ValueError(f'{path.name}: invalid, duplicate, or unmatched diagnostic warning')
        warned.add((batch, field))
    for batch, row in rows.items():
        for field in DIAGNOSTICS:
            if field not in row:
                raise ValueError(f'{path.name}: missing diagnostic field {field}')
        for field, value in row.items():
            structural_null = (field == 'ppo_clip_fraction'
                               and run['config']['method'] in ['dpok', 'ram_local', 'am'])
            if value is None:
                if not structural_null and (batch, field) not in warned:
                    raise ValueError(f'{path.name}: unrecorded missing diagnostic at batch {batch}, {field}')
            elif not isinstance(value, (bool, int, float)) or not np.isfinite(float(value)):
                raise ValueError(f'{path.name}: unsanitized/non-numeric diagnostic {field} at batch {batch}')
    return warned


def _warning_counts(runs, seeds):
    warnings = [dict(seed=seed, **warning) for seed in seeds
                for warning in runs[seed].get('nonfinite_diagnostic_warnings', [])]
    fields = {}
    for warning in warnings:
        fields[warning['field']] = fields.get(warning['field'], 0)+1
    return dict(count=len(warnings), runs_with_warnings=len({w['seed'] for w in warnings}),
                by_field=fields, warnings=warnings,
                meaning='Recorded nonfinite diagnostic cells only; completed-run scientific metrics remain strict finite.')


def _read(path):
    return json.loads(path.read_text())


def _expected_paths(root):
    return {
        'tune': [root/'results/tune'/f'{m}_h{i}_s{s}.json'
                 for m in TUNED_METHODS for i in range(12) for s in TUNE_SEEDS],
        'main': [root/'results/main'/f'{m}_b{b}_s{s}.json'
                 for m in METHODS for b in BASES for s in SEEDS],
        'mechanism': [root/'results/mechanism'/f'{m}_s{s}.json'
                      for m in MECHANISMS for s in MECHANISM_SEEDS],
    }


def completion(root):
    expected = _expected_paths(root)
    status = {}
    for phase, paths in expected.items():
        names = {p.name for p in paths}
        extras = sorted(p.name for p in (root/'results'/phase).glob('*.json')
                        if p.name not in names)
        missing = [str(p.relative_to(root)) for p in paths if not p.exists()]
        status[phase] = dict(expected=len(paths), complete=len(paths)-len(missing),
                             missing_count=len(missing), missing_first=missing[:5],
                             unexpected=extras)
    return status


def _assert_close(actual, expected, what, atol=1e-9):
    if not np.allclose(actual, expected, rtol=1e-9, atol=atol):
        raise ValueError(f'{what}: {actual!r} != {expected!r}')


def _validate_failed_tuning(run, path):
    """Validate numerical failure records in every phase (legacy function name)."""
    failure = run.get('failure')
    if not isinstance(failure, dict):
        raise ValueError(f'{path.name}: failed attempt has no failure record')
    kind, message = failure.get('type'), failure.get('message')
    if not isinstance(kind, str) or not kind.strip() or not isinstance(message, str) or not message.strip():
        raise ValueError(f'{path.name}: failure type/message must be nonempty strings')
    numerical = re.compile(
        r'non[-_ ]?finite|\bnan\b|\binf(?:inity|inite)?\b|overflow|underflow|'
        r'diverg|numerical|floatingpoint|linalg|singular|ill[-_ ]condition', re.IGNORECASE)
    if not numerical.search(kind+' '+message):
        raise ValueError(f'{path.name}: failure is not identified as numerical; '
                         'environment or implementation errors must not be excluded as HPO failures')
    if 'final' in run or 'auc_sw1_queries' in run or 'auc_sw1_transitions' in run:
        raise ValueError(f'{path.name}: failed attempt must not carry a complete final score/AUC')
    cfg = run['config']
    values = {}
    for key in ['batch', 'queries', 'optimizer_updates', 'corrector_transitions']:
        value = failure.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or value < 0 or int(value) != value):
            raise ValueError(f'{path.name}: invalid numerical-failure counter {key}={value!r}')
        values[key] = int(value)
    batch = values['batch']
    if batch > cfg['batches'] or values['queries'] > batch*96:
        raise ValueError(f'{path.name}: failure counters exceed the attempted horizon')
    if values['optimizer_updates'] > batch*cfg['epochs']:
        raise ValueError(f'{path.name}: failure optimizer counter exceeds possible updates')
    corrector = values['corrector_transitions']
    if corrector % (1024*40) or corrector > (batch//25)*1024*40:
        raise ValueError(f'{path.name}: invalid corrector count at failure')
    trace = run.get('trace')
    diagnostics = run.get('batch_diagnostics')
    if not isinstance(trace, list) or not isinstance(diagnostics, list):
        raise ValueError(f'{path.name}: failed attempt must retain aggregate trace/diagnostics lists')
    batches = [row['batch'] for row in trace]
    if batches != list(range(0, 20*len(batches), 20)) or (batches and batches[-1] > batch):
        raise ValueError(f'{path.name}: invalid partial evaluation grid')
    for row in trace:
        if not np.isfinite(row['sw1']) or row['queries'] != row['batch']*96:
            raise ValueError(f'{path.name}: invalid prior evaluation in failed attempt')
    if [row['batch'] for row in diagnostics] != list(range(1, len(diagnostics)+1)):
        raise ValueError(f'{path.name}: invalid partial batch diagnostics')
    if len(diagnostics) > batch:
        raise ValueError(f'{path.name}: diagnostics continue after failure')
    _validate_diagnostic_warnings(run, path)
    return run


def _validate_run(root, path, phase, method, base_id, seed, parameters):
    run = _read(path)
    cfg = run['config']
    snapshot = root/'configs'/phase/path.name
    if not snapshot.exists() or _read(snapshot) != cfg:
        raise ValueError(f'Config snapshot missing or inconsistent: {path.name}')
    expected_split = 'test' if phase == 'main' else 'val'
    expected_final_n = 8192 if phase == 'main' else 4096
    required = dict(method=method, base_id=base_id, seed=seed, batches=300,
                    groups=12, group_size=8, beta=1., eval_every=20,
                    eval_samples=1024, final_samples=expected_final_n,
                    split=expected_split, corrector_every=25,
                    corrector_samples=1024, label=path.stem)
    for key, value in {**required, **parameters}.items():
        if cfg.get(key) != value:
            raise ValueError(f'{path.name}: config {key}={cfg.get(key)!r}; expected {value!r}')
    if method == 'ea_anneal' and (cfg['ea_start'], cfg['ea_end']) != (25, 50):
        raise ValueError(f'{path.name}: unexpected annealing schedule')
    if run.get('status') == 'failed':
        return _validate_failed_tuning(run, path)
    trace = run['trace']
    batch = np.asarray([a['batch'] for a in trace])
    if not np.array_equal(batch, np.arange(0, 301, 20)):
        raise ValueError(f'{path.name}: incomplete/duplicate evaluation grid')
    query = np.asarray([a['queries'] for a in trace], dtype=float)
    transitions = np.asarray([a['total_transitions'] for a in trace], dtype=float)
    _assert_close(query, batch*96, path.name+' query grid')
    expected_corr = (batch//25)*1024*40
    _assert_close(transitions, batch*96*40+expected_corr,
                  path.name+' transition grid')
    for row in trace + [run['final']]:
        required_n = expected_final_n if row is run['final'] else 1024
        if row['n_eval'] != required_n:
            raise ValueError(f'{path.name}: inconsistent evaluation sample count')
        mass = np.asarray(row['masses'], dtype=float)
        if mass.shape != (4,) or not np.isfinite(mass).all() or (mass < 0).any():
            raise ValueError(f'{path.name}: invalid endpoint mode masses')
        _assert_close(mass.sum(), 1., path.name+' mode total', atol=1e-7)
        for key in ['sw1', 'sw1_ideal', 'kl', 'upper', 'reward']:
            if not np.isfinite(row[key]):
                raise ValueError(f'{path.name}: nonfinite evaluation {key}')
        if not 0 <= row['upper'] <= 1:
            raise ValueError(f'{path.name}: success fraction outside [0,1]')
    sw = np.asarray([a['sw1'] for a in trace])
    _assert_close(run['auc_sw1_queries'], np.trapezoid(sw, query)/query[-1],
                  path.name+' query AUC')
    _assert_close(run['auc_sw1_transitions'],
                  np.trapezoid(sw, transitions)/transitions[-1],
                  path.name+' transition AUC')
    for key, value in dict(query_count=28800, controller_transitions=1152000,
                           corrector_transitions=491520,
                           optimizer_updates=300*cfg['epochs']).items():
        _assert_close(run[key], value, path.name+' '+key)
    for key, value in dict(batch=300, queries=28800, total_transitions=1643520,
                           optimizer_updates=300*cfg['epochs']).items():
        _assert_close(run['final'][key], value, path.name+' final '+key)
    diagnostics = run['batch_diagnostics']
    if [a['batch'] for a in diagnostics] != list(range(1, 301)):
        raise ValueError(f'{path.name}: incomplete batch diagnostics')
    warned = _validate_diagnostic_warnings(run, path)
    for row in diagnostics:
        for key in DIAGNOSTICS:
            if row[key] is None and (row['batch'], key) in warned:
                continue
            if not np.isfinite(float(row[key])):
                raise ValueError(f'{path.name}: nonfinite diagnostic {key}')
        step = row['batch']
        if method == 'ea_grpo':
            expected_weight = 1.
        elif method == 'ea_anneal':
            expected_weight = 1. if step <= 25 else max(0., (50-step)/25)
        else:
            expected_weight = 0.
        if row['ea_weight'] is not None:
            _assert_close(row['ea_weight'], expected_weight,
                          path.name+f' EA schedule at {step}')
        if row['ea_sampling_branch'] is not None and bool(row['ea_sampling_branch']) != (expected_weight > 0):
            raise ValueError(f'{path.name}: EA branch not switched at batch {step}')
        if expected_weight == 0 and row['exploration_trigger_fraction'] is not None:
            _assert_close(row['exploration_trigger_fraction'], 0.,
                          path.name+' inactive EA trigger')
    if len(run['corrector_diagnostics']) != 12:
        raise ValueError(f'{path.name}: expected twelve corrector refreshes')
    metric_values(run)  # Fail on missing/nonfinite report metrics before any write.
    return run


def metric_values(run):
    final = run['final']
    tail = [a for a in run['trace'] if a['batch'] >= 200]
    if len(tail) != 6:
        raise ValueError('Tail metric requires checkpoints 200,220,...,300')
    q = np.asarray([a['queries'] for a in tail], dtype=float)
    sw = np.asarray([a['sw1'] for a in tail], dtype=float)
    values = {k: float(run[k]) for k in [
        'auc_sw1_queries', 'auc_sw1_transitions', 'training_seconds',
        'evaluation_seconds', 'optimizer_updates', 'query_count',
        'controller_transitions', 'corrector_transitions']}
    values.update({f'final_{k}': float(final[k]) for k in [
        'sw1', 'sw1_ideal', 'mode_tv', 'mode_tv_ideal', 'kl', 'upper', 'reward']})
    values.update(tail_sw1=float(sw.mean()),
                  tail_auc_sw1=float(np.trapezoid(sw, q)/(q[-1]-q[0])),
                  total_transitions=float(final['total_transitions']))
    for name, value in zip(METRICS[-4:], final['masses']):
        values[name] = float(value)
    if set(values) != set(METRICS) or not np.isfinite(list(values.values())).all():
        raise ValueError('Invalid or incomplete scalar metrics')
    return values


def _window_values(run):
    result = {}
    for name, lower, upper in WINDOWS:
        rows = [r for r in run['batch_diagnostics'] if lower <= r['batch'] <= upper]
        if len(rows) != upper-lower+1:
            raise ValueError('Incomplete trigger diagnostic window')
        result[name] = {'observed_counts': {}, 'missing_counts': {}}
        for key in DIAGNOSTICS:
            values = [float(r[key]) for r in rows if r[key] is not None and np.isfinite(float(r[key]))]
            result[name][key] = float(np.mean(values)) if values else None
            result[name]['observed_counts'][key] = len(values)
            result[name]['missing_counts'][key] = len(rows)-len(values)
        triggers = [r['exploration_trigger_fraction'] for r in rows
                    if r['exploration_trigger_fraction'] is not None]
        result[name]['batches_with_any_trigger'] = int(sum(v > 0 for v in triggers)) if triggers else None
        result[name]['observed_counts']['batches_with_any_trigger'] = len(triggers)
        result[name]['missing_counts']['batches_with_any_trigger'] = len(rows)-len(triggers)
    return result


def _window_metric_stats(window_values, key, scope, min_mean_n=1):
    finite_run_means = [w[key] for w in window_values if w[key] is not None]
    stats = mean_ci(finite_run_means, scope, min_mean_n=min_mean_n)
    stats.update(runs_total=len(window_values),
                 runs_with_no_finite_window_value=len(window_values)-len(finite_run_means),
                 batch_values_observed=sum(w['observed_counts'][key] for w in window_values),
                 batch_values_missing=sum(w['missing_counts'][key] for w in window_values),
                 aggregation='Within each completed run average finite diagnostic values only; '
                             'then average defined run means. Missing values are counted, never filled.')
    if key == 'batches_with_any_trigger':
        stats['aggregation'] = ('Count observed triggering batches per completed run; unknown batches '
                                'are separately counted and never interpreted as zero triggers.')
    return stats


def _load_all(root):
    status = completion(root)
    bad = [phase for phase, s in status.items() if s['missing_count'] or s['unexpected']]
    if bad:
        raise RuntimeError('Study incomplete or unexpected results present; nothing was written.\n'
                           + json.dumps(status, indent=2))
    # Import the exact declared search space; importing run_study has no run side effects.
    from run_study import settings
    selected = _read(root/'results/selected.json')
    tuning = {}
    tuning_rows = []
    failed_tuning = []
    for method in TUNED_METHODS:
        candidates = []
        for index, parameters in enumerate(settings(method)):
            rs = []
            for seed in TUNE_SEEDS:
                path = root/'results/tune'/f'{method}_h{index}_s{seed}.json'
                run = _validate_run(root, path, 'tune', method, 'legacy', seed, parameters)
                tuning[path.stem] = run
                rs.append(run)
                if run.get('status') == 'failed':
                    failed_tuning.append(dict(
                        file=str(path.relative_to(root)), method=method, configuration_index=index,
                        seed=seed, config=run['config'], failure=run['failure'],
                        prior_evaluation_count=len(run['trace']),
                        prior_batch_diagnostic_count=len(run['batch_diagnostics'])))
            failed_seeds = [seed for seed, run in zip(TUNE_SEEDS, rs) if run.get('status') == 'failed']
            eligible = not failed_seeds
            row = dict(method=method, id=index, parameters=parameters,
                       eligible=eligible, failed_seeds=failed_seeds,
                       successful_seeds=[s for s in TUNE_SEEDS if s not in failed_seeds],
                       mean_validation_auc=(float(np.mean([r['auc_sw1_queries'] for r in rs]))
                                            if eligible else None),
                       seed_aucs=[None if r.get('status') == 'failed' else r['auc_sw1_queries'] for r in rs],
                       mean_final_sw1=(float(np.mean([r['final']['sw1'] for r in rs]))
                                        if eligible else None))
            candidates.append(row)
            tuning_rows.append(row)
        eligible_candidates = [row for row in candidates if row['eligible']]
        if not eligible_candidates:
            raise ValueError(f'{method}: all tuning configurations have a failed seed; no eligible winner')
        best = min(eligible_candidates, key=lambda a: a['mean_validation_auc'])
        if selected[method]['id'] != best['id'] or selected[method]['parameters'] != best['parameters']:
            raise ValueError(f'{method}: selection is not the validation-AUC winner')
        if not selected[method].get('eligible', True):
            raise ValueError(f'{method}: selected tuning configuration is marked ineligible')
        _assert_close(selected[method]['mean_validation_auc'], best['mean_validation_auc'],
                      method+' selected validation score')
    if selected['ea_anneal']['parameters'] != selected['ea_grpo']['parameters']:
        raise ValueError('EA→GRPO did not inherit fixed-EA optimizer settings')
    main = {method: {base: {} for base in BASES} for method in METHODS}
    for method in METHODS:
        parameters = selected[method]['parameters']
        for base in BASES:
            for seed in SEEDS:
                path = root/'results/main'/f'{method}_b{base}_s{seed}.json'
                main[method][base][seed] = _validate_run(
                    root, path, 'main', method, base, seed, parameters)
    # Prefix checks, including explicit unavailable-prefix handling after an
    # early numerical failure, are performed by _ea_prefix_checks below.
    mechanism = {label: {} for label in MECHANISMS}
    mapping = {'ea_full': ('ea_grpo', {}),
               'ea_drift_only': ('ea_grpo', {'ea_bonus': 0.}),
               'split_only': ('ea_grpo', {'ea_amplitude': 0., 'ea_bonus': 0.}),
               'grpo_matched': ('grpo', {}), 'ea_warm': ('ea_anneal', {})}
    for label, (method, extra) in mapping.items():
        parameters = {**selected['ea_grpo']['parameters'], **extra}
        for seed in MECHANISM_SEEDS:
            path = root/'results/mechanism'/f'{label}_s{seed}.json'
            mechanism[label][seed] = _validate_run(
                root, path, 'mechanism', method, 'legacy', seed, parameters)
    references = {}
    for base in ['legacy']+BASES:
        ref = _read(root/'bases'/base/'evaluation_refs.json')
        if ref['n_ref_per_split'] != 65536 or set(ref['splits']) != {'val', 'test'}:
            raise ValueError(f'Base {base}: incomplete independent evaluation references')
        references[base] = ref
    if len({references[b]['checkpoint_sha256'] for b in BASES}) != 3:
        raise ValueError('New bases have duplicate checkpoint fingerprints')
    for phase, info in status.items():
        if phase == 'tune':
            failures = len(failed_tuning)
            phase_runs = list(tuning.values())
        elif phase == 'main':
            phase_runs = [main[m][b][s] for m in METHODS for b in BASES for s in SEEDS]
            failures = sum(not _is_complete(r) for r in phase_runs)
        else:
            phase_runs = [mechanism[m][s] for m in MECHANISMS for s in MECHANISM_SEEDS]
            failures = sum(not _is_complete(r) for r in phase_runs)
        info.update(attempts=info['complete'], successful=info['complete']-failures, failed=failures,
                    nonfinite_diagnostic_warning_count=sum(len(r.get('nonfinite_diagnostic_warnings', []))
                                                           for r in phase_runs))
    return main, mechanism, selected, tuning_rows, references, status, failed_tuning


def _main_summary(main):
    result = {}
    for method in METHODS:
        counts = {b: _completion_counts(main[method][b], SEEDS) for b in BASES}
        good = {b: counts[b]['successful_seeds'] for b in BASES}
        values = {b: {s: metric_values(main[method][b][s]) for s in good[b]} for b in BASES}
        metrics = {}
        for metric in METRICS:
            per_base = {b: mean_ci([values[b][s][metric] for s in good[b]],
                                   f'Successful-only controller seeds conditional on fixed base {b}; '
                                   'numerical failures excluded from this metric and separately counted')
                        for b in BASES}
            means = [per_base[b]['mean'] for b in BASES]
            cluster = _cluster_stats(means,
                'Exploratory: 3 precommitted base-level means conditional on successful training; '
                'df=2 only when all three means exist. Not a 30-run IID interval.')
            pooled = np.asarray([values[b][s][metric] for b in BASES for s in good[b]], dtype=float)
            metrics[metric] = {
                'grand_mean': cluster['mean'], 'per_base': per_base, 'cluster_level': cluster,
                'completed_run_descriptive': dict(n=len(pooled),
                    median=float(np.median(pooled)) if len(pooled) else None,
                    min=float(pooled.min()) if len(pooled) else None,
                    max=float(pooled.max()) if len(pooled) else None,
                    scope='Descriptive pooled distribution of completed controller runs, no IID CI. '
                          'Base counts can differ after failures; this median does not replace the '
                          'precommitted equally weighted base-level mean.'),
                'estimand': 'Equally weighted average of completed-run conditional means per base; '
                            'undefined if any base has no completed run.',
            }
        base_curves = {}
        for b in BASES:
            curves = np.asarray([[a['sw1'] for a in main[method][b][s]['trace']] for s in good[b]])
            base_curves[b] = dict(n=len(good[b]), mean=curves.mean(0).tolist() if len(good[b]) else [None]*16,
                                  sd=curves.std(0, ddof=1).tolist() if len(good[b]) >= 2 else [None]*16)
        matrix = np.asarray([base_curves[b]['mean'] for b in BASES], dtype=float)
        all_bases_available = all(good[b] for b in BASES)
        batches = np.arange(0, 301, 20)
        curve = dict(batch=batches.tolist(), queries=(batches*96).tolist(),
                     total_transitions=(batches*96*40+(batches//25)*1024*40).tolist(),
                     per_base=base_curves,
                     grand_mean=matrix.mean(0).tolist() if all_bases_available else [None]*16,
                     base_mean_min=matrix.min(0).tolist() if all_bases_available else [None]*16,
                     base_mean_max=matrix.max(0).tolist() if all_bases_available else [None]*16,
                     displayed_band='Range of three successful-only base-level means; NOT a confidence interval. '
                                    'Undefined if any base has no completed run.')
        windows = {}
        all_windows = {b: {s: _window_values(main[method][b][s]) for s in good[b]} for b in BASES}
        for window, lower, upper in WINDOWS:
            windows[window] = dict(batch_start=lower, batch_end=upper, metrics={})
            for metric in DIAGNOSTICS+['batches_with_any_trigger']:
                per_base = {b: _window_metric_stats([all_windows[b][s][window] for s in good[b]], metric,
                                       f'Successful-only controller variability conditional on base {b}; '
                                       'recorded missing diagnostic cells excluded and counted')
                            for b in BASES}
                means = [per_base[b]['mean'] for b in BASES]
                windows[window]['metrics'][metric] = {
                    'grand_mean': _cluster_stats(means, 'Equal-base successful-only diagnostic mean')['mean'],
                    'per_base': per_base,
                    'batch_values_observed': sum(per_base[b]['batch_values_observed'] for b in BASES),
                    'batch_values_missing': sum(per_base[b]['batch_values_missing'] for b in BASES),
                }
        total_success = sum(c['successful'] for c in counts.values())
        failures = [dict(base_id=b, seed=s, failure=main[method][b][s]['failure'])
                    for b in BASES for s in counts[b]['failed_seeds']]
        warning_counts = {b: _warning_counts(main[method][b], SEEDS) for b in BASES}
        run_summaries = [dict(file=f'results/main/{method}_b{b}_s{s}.json', base_id=b, seed=s,
            auc_sw1_queries=main[method][b][s]['auc_sw1_queries'],
            final_sw1=main[method][b][s]['final']['sw1'],
            max_trace_sw1=max(row['sw1'] for row in main[method][b][s]['trace']))
            for b in BASES for s in good[b]]
        extreme = {}
        for key in ['auc_sw1_queries', 'final_sw1', 'max_trace_sw1']:
            for row in sorted(run_summaries, key=lambda a: a[key], reverse=True)[:3]:
                if row['file'] not in extreme:
                    extreme[row['file']] = dict(**row, displayed_because=[])
                extreme[row['file']]['displayed_because'].append('top3_'+key)
        result[method] = dict(name=NAMES[method], metrics=metrics, learning_curve=curve,
                              diagnostic_windows=windows,
                              completion=dict(attempts=30, successful=total_success, failed=30-total_success,
                                              completion_fraction=total_success/30,
                                              failure_fraction=(30-total_success)/30, per_base=counts),
                              failures=failures,
                              completed_run_summaries=run_summaries,
                              extreme_runs=sorted(extreme.values(), key=lambda a: a['max_trace_sw1'], reverse=True),
                              extreme_run_policy='Union of three largest AUC/final SW1/maximum trace SW1 '
                                  'for descriptive audit only. All finite runs remain in every primary mean.',
                              nonfinite_diagnostic_warnings=dict(
                                  count=sum(w['count'] for w in warning_counts.values()),
                                  runs_with_warnings=sum(w['runs_with_warnings'] for w in warning_counts.values()),
                                  per_base=warning_counts))
    return result


def _paired_main(main):
    result = {}
    for left, right in MAIN_PAIRS:
        both = {b: [s for s in SEEDS if _is_complete(main[left][b][s])
                    and _is_complete(main[right][b][s])] for b in BASES}
        all_three = [s for s in SEEDS if all(s in both[b] for b in BASES)]
        item = dict(left=left, right=right, sign='left minus right; negative favors left for errors',
                    paired_completed_seeds_by_base=both,
                    controller_seeds_paired_complete_in_all_bases=all_three,
                    failure_aware_by_base={b: _failure_aware_comparison(main[left][b], main[right][b], SEEDS)
                                          for b in BASES}, metrics={})
        for metric in METRICS:
            differences = {b: {s: metric_values(main[left][b][s])[metric]-metric_values(main[right][b][s])[metric]
                                for s in both[b]} for b in BASES}
            per_base = {b: mean_ci(list(differences[b].values()),
                f'Both-completed paired controller seeds conditional on fixed base {b}; '
                'not an unconditional effect across failures') for b in BASES}
            means = [per_base[b]['mean'] for b in BASES]
            shared_seed_means = [float(np.mean([differences[b][s] for b in BASES])) for s in all_three]
            item['metrics'][metric] = {
                'base_mean_differences': dict(zip(BASES, means)), 'per_base': per_base,
                'cluster_level': _cluster_stats(means,
                    'Exploratory: three base-level both-completed paired means. '
                    'Undefined if any base has no complete pair; failures are separate reliability outcomes.'),
                'controller_conditional': mean_ci(shared_seed_means,
                    'Conditional on the 3 fixed bases AND successful completion of both methods in '
                    'all three bases. Only such controller-seed averages enter this CI; '
                    'it does not quantify generalization to new pretraining seeds.'),
                'valid_base_count': sum(v is not None for v in means),
                'lower_error_base_count': sum(v is not None and v < 0 for v in means),
                'lower_value_paired_controller_count': sum(v < 0 for b in BASES for v in differences[b].values()),
                'paired_controller_count': sum(len(both[b]) for b in BASES),
                'paired_controller_count_note': 'Successful pairs only; descriptive signs are not independent bases.',
            }
        result[f'{left}_minus_{right}'] = item
    return result


def _mechanism_summary(mechanism):
    result = dict(base_id='legacy', split='val', controller_seeds=MECHANISM_SEEDS,
                  optimizer_matching='All five labels inherit the selected fixed-EA LR and epochs.',
                  scope='Mechanism diagnostics on one legacy validation base; not held-out main baselines.',
                  per_label={}, paired={})
    for label in MECHANISMS:
        counts = _completion_counts(mechanism[label], MECHANISM_SEEDS)
        good = counts['successful_seeds']
        values = [metric_values(mechanism[label][s]) for s in good]
        windows = [_window_values(mechanism[label][s]) for s in good]
        item = dict(name=MECHANISM_NAMES[label], metrics={
            metric: mean_ci([v[metric] for v in values],
                'Successful-only controller seeds conditional on the single legacy validation base; '
                'mean and CI undefined with fewer than 2 completed seeds', min_mean_n=2)
            for metric in METRICS}, diagnostic_windows={}, completion=counts,
            failures=[dict(seed=s, failure=mechanism[label][s]['failure']) for s in counts['failed_seeds']],
            nonfinite_diagnostic_warnings=_warning_counts(mechanism[label], MECHANISM_SEEDS))
        for window, lower, upper in WINDOWS:
            item['diagnostic_windows'][window] = dict(batch_start=lower, batch_end=upper,
                metrics={key: _window_metric_stats([w[window] for w in windows], key,
                    'Successful-only controller seeds conditional on the legacy validation base; '
                    'recorded missing diagnostic cells excluded and counted', min_mean_n=2)
                    for key in DIAGNOSTICS+['batches_with_any_trigger']})
        result['per_label'][label] = item
    for left, right in MECHANISM_PAIRS:
        both = [s for s in MECHANISM_SEEDS if _is_complete(mechanism[left][s])
                and _is_complete(mechanism[right][s])]
        result['paired'][f'{left}_minus_{right}'] = dict(left=left, right=right,
            sign='left minus right', paired_completed_seeds=both,
            failure_aware=_failure_aware_comparison(mechanism[left], mechanism[right], MECHANISM_SEEDS), metrics={
                metric: mean_ci([
                    metric_values(mechanism[left][s])[metric]-metric_values(mechanism[right][s])[metric]
                    for s in both],
                    'Both-completed paired seeds conditional on one legacy validation base; exploratory', min_mean_n=2)
                for metric in METRICS})
    return result


def _ea_prefix_checks(main, mechanism):
    """Check available first-25 aggregate diagnostics, including failed runs."""
    fields = DIAGNOSTICS + ['mean_reward', 'exploration_drift_amplitude',
                             'exploration_bonus', 'ppo_clip_fraction']
    results = []
    pairs = [('main', b, s, main['ea_grpo'][b][s], main['ea_anneal'][b][s])
             for b in BASES for s in SEEDS]
    pairs += [('mechanism', 'legacy', s, mechanism['ea_full'][s], mechanism['ea_warm'][s])
              for s in MECHANISM_SEEDS]
    for phase, base, seed, fixed, warm in pairs:
        prefix_n = min(len(fixed['batch_diagnostics']), len(warm['batch_diagnostics']), 25)
        record = dict(phase=phase, base_id=base, seed=seed, available_common_batches=prefix_n,
                      fixed_completed=_is_complete(fixed), warm_completed=_is_complete(warm))
        if prefix_n < 25:
            record.update(status='not_checkable', reason='A failure prevented retaining the full first-25 prefix')
        else:
            max_difference = 0.
            missing = []
            for index in range(25):
                left, right = fixed['batch_diagnostics'][index], warm['batch_diagnostics'][index]
                for field in fields:
                    lv, rv = left[field], right[field]
                    if lv is None or rv is None:
                        missing.append(dict(batch=index+1, field=field,
                                            fixed_missing=lv is None, warm_missing=rv is None))
                        continue
                    if not np.isclose(float(lv), float(rv), rtol=1e-8, atol=1e-9):
                        raise ValueError(f'EA aggregate prefix mismatch: {phase}/{base}/{seed}, '
                                         f'batch {index+1}, field {field}')
                    max_difference = max(max_difference, abs(float(lv)-float(rv)))
            record.update(status='matched_with_missing_diagnostics' if missing else 'matched',
                          maximum_absolute_diagnostic_difference=max_difference,
                          missing_diagnostic_comparisons=missing)
        results.append(record)
    return dict(scope='First 25 aggregate batch diagnostics; not a comparison of saved intermediate weights.',
                matched=sum(r['status']=='matched' for r in results),
                matched_with_missing_diagnostics=sum(r['status']=='matched_with_missing_diagnostics' for r in results),
                not_checkable=sum(r['status']=='not_checkable' for r in results), records=results)


def _write_csv(summary, root):
    stat_keys = ['mean', 'sd', 'se', 'ci95_low', 'ci95_high']
    columns = ['method', 'name', 'base_id', 'attempts', 'successful', 'failed',
               'completion_fraction', 'failure_fraction', 'nonfinite_diagnostic_warning_count',
               'runs_with_nonfinite_diagnostics', 'independent_units', 'uncertainty_scope']
    columns += [f'{m}_{s}' for m in METRICS for s in stat_keys]
    columns += [f'{m}_completed_run_{s}' for m in METRICS for s in ['median', 'min', 'max']]
    with (root/'results/summary.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for method in METHODS:
            item = summary['main']['per_method'][method]
            for base in BASES+['grand_equal_base_weight']:
                stats = {m: (item['metrics'][m]['per_base'][base] if base in BASES
                             else item['metrics'][m]['cluster_level']) for m in METRICS}
                example = stats[METRICS[0]]
                counts = item['completion']['per_base'][base] if base in BASES else item['completion']
                warnings = (item['nonfinite_diagnostic_warnings']['per_base'][base] if base in BASES
                            else item['nonfinite_diagnostic_warnings'])
                row = dict(method=method, name=NAMES[method], base_id=base,
                           independent_units=example['n'], uncertainty_scope=example['uncertainty_scope'],
                           nonfinite_diagnostic_warning_count=warnings['count'],
                           runs_with_nonfinite_diagnostics=warnings['runs_with_warnings'])
                row.update({key: counts[key] for key in ['attempts', 'successful', 'failed',
                                                        'completion_fraction', 'failure_fraction']})
                row.update({f'{m}_{s}': stats[m][s] for m in METRICS for s in stat_keys})
                row.update({f'{m}_completed_run_{s}':
                    (stats[m][s] if base in BASES else item['metrics'][m]['completed_run_descriptive'][s])
                    for m in METRICS for s in ['median', 'min', 'max']})
                writer.writerow(row)
    mech_columns = ['label', 'name', 'base_id', 'controller_seeds', 'attempts', 'successful',
                    'failed', 'completion_fraction', 'failure_fraction',
                    'nonfinite_diagnostic_warning_count', 'runs_with_nonfinite_diagnostics', 'uncertainty_scope']
    mech_columns += [f'{m}_{s}' for m in METRICS for s in stat_keys]
    mech_columns += [f'trigger_fraction_{w[0]}_mean' for w in WINDOWS]
    with (root/'results/mechanism.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=mech_columns)
        writer.writeheader()
        for label in MECHANISMS:
            item = summary['mechanism']['per_label'][label]
            row = dict(label=label, name=MECHANISM_NAMES[label], base_id='legacy',
                       controller_seeds=item['completion']['successful'],
                       uncertainty_scope='Successful-only controller CI conditional on one legacy validation base',
                       nonfinite_diagnostic_warning_count=item['nonfinite_diagnostic_warnings']['count'],
                       runs_with_nonfinite_diagnostics=item['nonfinite_diagnostic_warnings']['runs_with_warnings'])
            row.update({key: item['completion'][key]
                        for key in ['attempts', 'successful', 'failed', 'completion_fraction', 'failure_fraction']})
            row.update({f'{m}_{s}': item['metrics'][m][s] for m in METRICS for s in stat_keys})
            row.update({f'trigger_fraction_{w}_mean':
                item['diagnostic_windows'][w]['metrics']['exploration_trigger_fraction']['mean']
                for w, _, _ in WINDOWS})
            writer.writerow(row)


def _plot(summary, root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 13, 'axes.labelsize': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 200, 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(2, 2, figsize=(17.2, 11.6))
    fig.suptitle('Terminal black-box adaptation of independently trained Schrödinger bridges',
                 fontsize=17, weight='bold', y=.988)
    ax = axes[0, 0]
    main_failed = summary['attempt_counts']['main']['failed'] > 0
    mechanism_failed = summary['attempt_counts']['mechanism']['failed'] > 0
    for method in METHODS:
        item = summary['main']['per_method'][method]
        curve = item['learning_curve']
        x = np.asarray(curve['queries'])/1000
        color = COLORS[method]
        y = np.asarray(curve['grand_mean'], dtype=float)
        low, high = (np.asarray(curve[key], dtype=float) for key in ['base_mean_min', 'base_mean_max'])
        ax.fill_between(x, low, high, color=color, alpha=.075)
        ax.plot(x, y, color=color, label=f"{NAMES[method]} [{item['completion']['successful']}/30]",
                lw=2.6 if method in ['ea_grpo', 'ea_anneal'] else 1.9,
                ls='--' if method == 'am' else ('-.' if method == 'ea_anneal' else '-'))
    ax.axvline(50*96/1000, color='#777777', ls=':', lw=1.1)
    ax.set_yscale('symlog', linthresh=.1, linscale=.65)
    ax.set_ylim(bottom=0)
    ax.set(title='(a) Learning curves: equal base weights'+(' — completed runs only' if main_failed else ''),
           xlabel='Training terminal evaluations (thousands)',
           ylabel='SW1 to actual frozen-model tilt ↓ (symlog)')
    ax.grid(alpha=.22)
    ax.legend(loc='upper left', ncol=2, fontsize=9, framealpha=.92)

    markers = ['o', 's', '^']
    for ax, metric, title, xlabel in [
        (axes[0, 1], 'auc_sw1_queries', '(b) AUC: each point is a completed-controller base mean',
         'Normalized SW1 AUC ↓'),
        (axes[1, 0], 'final_sw1', '(c) Final accuracy on independent test outputs',
         'Final SW1 to actual frozen-model tilt ↓'),
    ]:
        for i, method in enumerate(METHODS):
            item = summary['main']['per_method'][method]['metrics'][metric]
            base_values = [item['per_base'][b]['mean'] for b in BASES if item['per_base'][b]['mean'] is not None]
            if base_values:
                ax.hlines(i, min(base_values), max(base_values), color=COLORS[method], alpha=.55, lw=2)
            for j, b in enumerate(BASES):
                mean = item['per_base'][b]['mean']
                n = item['per_base'][b]['n']
                if mean is None:
                    ax.text(.02, i+(j-1)*.16, f'Base {b}: 0/10, undefined',
                            transform=ax.get_yaxis_transform(), fontsize=7, color=COLORS[method])
                    continue
                ax.scatter(mean, i+(j-1)*.13,
                           marker=markers[j], s=58, color=COLORS[method],
                           edgecolor='white', linewidth=.55, zorder=3)
                if n < 10:
                    ax.annotate(f'{n}/10', (mean, i+(j-1)*.13), xytext=(4, 4),
                                textcoords='offset points', fontsize=7, color=COLORS[method])
            if item['grand_mean'] is not None:
                ax.scatter(item['grand_mean'], i, marker='|', s=150, color='black', linewidth=2, zorder=4)
        labels = [f"{NAMES[m]} [{summary['main']['per_method'][m]['completion']['successful']}/30]" for m in METHODS]
        ax.set_yticks(range(len(METHODS)), labels)
        ax.invert_yaxis()
        ax.set(title=title, xlabel=xlabel+(' (completed runs only)' if main_failed else ''))
        if metric == 'auc_sw1_queries':
            ax.set_xscale('log')
            ax.set_xlabel(xlabel+' (log scale; completed runs only)' if main_failed else xlabel+' (log scale)')
        else:
            ax.set_xlim(left=0)
        ax.grid(axis='x', alpha=.22)
        handles = [Line2D([0], [0], color='#555555', marker=markers[j], linestyle='None',
                          markersize=6, label=f'Base {b}') for j, b in enumerate(BASES)]
        handles.append(Line2D([0], [0], color='black', marker='|', linestyle='None',
                              markersize=10, label='Grand mean'))
        ax.legend(handles=handles, loc='best', fontsize=8.5, ncol=2, framealpha=.92)

    ax = axes[1, 1]
    for i, label in enumerate(MECHANISMS):
        stats = summary['mechanism']['per_label'][label]['metrics']['auc_sw1_queries']
        if stats['mean'] is None:
            ax.text(.03, i, 'Undefined: fewer than 2 completed seeds', transform=ax.get_yaxis_transform(),
                    fontsize=9, va='center', color=MECHANISM_COLORS[label])
            continue
        ax.errorbar(stats['mean'], i, xerr=stats['ci95_half_width'], fmt='o',
                    color=MECHANISM_COLORS[label], ecolor=MECHANISM_COLORS[label],
                    capsize=4, markersize=7, elinewidth=1.8)
    labels = [f"{MECHANISM_NAMES[m]} [{summary['mechanism']['per_label'][m]['completion']['successful']}/8]"
              for m in MECHANISMS]
    ax.set_yticks(range(len(MECHANISMS)), labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set(title='(d) Mechanism: one legacy base'+(' — completed runs only' if mechanism_failed else ''),
           xlabel='Normalized SW1 AUC; mean ± controller-only 95% CI ↓')
    ax.set_xlim(left=0)
    ax.grid(axis='x', alpha=.22)
    fig.tight_layout(rect=(0, .105, 1, .95), h_pad=3., w_pad=3.)
    caption = (
        'Main test: 3 independently trained bases × 10 attempted controller seeds per method; brackets show completed/attempted. '
        'Curve shading is the range of the 3 base means, not a confidence interval.\n'
        'Each base has its own actual reward-tilted target. AM uses a different, smooth reward oracle. '
        'EA exploration updates are biased; EA → GRPO switches to ordinary GRPO at batch 50.\n'
        'Undefined SW1 is never imputed: numerical failures are counted separately; error metrics include all completed runs regardless of task success. '
        'A base with zero completions makes the equal-base grand mean undefined.\n'
        'Mechanism variants are diagnostics with matched optimizers, not published baselines; their CIs are conditional on one legacy base. '
        'Query counts exclude evaluation/shared setup; no 30-run IID CI is used.'
    )
    fig.text(.5, .025, caption, ha='center', va='bottom', fontsize=9)
    fig.savefig(root/'bridge14.png', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def _plot_stability(summary, root):
    """Show every finite completed run; log axes expose rather than hide outliers."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))
    markers = dict(zip(BASES, ['o', 's', '^']))
    for ax, metric, title in [
        (axes[0], 'auc_sw1_queries', 'Training stability: every completed-run AUC'),
        (axes[1], 'final_sw1', 'Endpoint stability: every completed-run final SW1'),
    ]:
        rows = []
        for i, method in enumerate(METHODS):
            item = summary['main']['per_method'][method]
            for run in item['completed_run_summaries']:
                base_index = BASES.index(run['base_id'])
                seed_index = SEEDS.index(run['seed'])
                y = i+(base_index-1)*.15+(seed_index-4.5)*.011
                ax.scatter(run[metric], y, marker=markers[run['base_id']], s=30,
                           color=COLORS[method], alpha=.73, edgecolor='white', linewidth=.35)
                rows.append(dict(value=run[metric], y=y, method=method, **run))
        for annotation_index, row in enumerate(sorted(rows, key=lambda a: a['value'], reverse=True)[:3]):
            ax.annotate(f"{row['base_id']}/{row['seed']}", (row['value'], row['y']),
                        xytext=(4, 8+annotation_index*11), textcoords='offset points', fontsize=8,
                        color=COLORS[row['method']])
        if rows and min(r['value'] for r in rows) > 0:
            ax.set_xscale('log')
            ax.set_xlim(min(r['value'] for r in rows)*.65, max(r['value'] for r in rows)*2.7)
        else:
            ax.set_xscale('symlog', linthresh=.001)
        labels = [f"{NAMES[m]} [{summary['main']['per_method'][m]['completion']['successful']}/30; "
                  f"failed {summary['main']['per_method'][m]['completion']['failed']}]" for m in METHODS]
        ax.set_yticks(range(len(METHODS)), labels, fontsize=10)
        ax.invert_yaxis()
        ax.set(title=title, xlabel='AUC ↓ (log scale)' if metric == 'auc_sw1_queries'
               else 'Final SW1 ↓ (log scale)')
        ax.grid(axis='x', which='both', alpha=.18)
        handles = [Line2D([0], [0], color='#555555', marker=markers[b], linestyle='None',
                          label=f'Base {b}', markersize=6) for b in BASES]
        ax.legend(handles=handles, loc='best', fontsize=9)
    fig.suptitle('Finite outliers remain in the primary mean; numerical failures are counted separately',
                 fontsize=15, weight='bold', y=.985)
    fig.tight_layout(rect=(0, .13, 1, .94), w_pad=3)
    fig.text(.5, .035,
             'Each marker is one completed controller run. Labels on extreme points are base/controller seed. '
             'No clipping, trimming, winsorization, or undefined-SW1 imputation.\n'
             'The distribution is descriptive; 30 controller runs are nested in 3 pretrained bases. '
             'AM uses a smooth oracle. Method labels report completion and numerical-failure counts.',
             ha='center', va='bottom', fontsize=9)
    fig.savefig(root/'stability.png', bbox_inches='tight', facecolor='white', dpi=200)
    plt.close(fig)


def summarize(root=ROOT, check_only=False):
    main, mechanism, selected, tuning_rows, references, status, failed_tuning = _load_all(root)
    prefix_checks = _ea_prefix_checks(main, mechanism)
    if check_only:
        return dict(status='complete_and_valid', counts=status, ea_prefix_checks=prefix_checks)
    summary = {
        'schema_version': 1, 'study': 'bridge14', 'completed_counts':
            {phase: values['complete'] for phase, values in status.items()},
        'completed_counts_note': 'Counts retained attempt JSON records. Numerical failures in every '
            'phase are included as attempts, not as successful training runs.',
        'attempt_counts': {phase: {key: values[key] for key in ['attempts', 'successful', 'failed']}
                           for phase, values in status.items()},
        'nonfinite_diagnostic_warning_counts': {
            phase: values['nonfinite_diagnostic_warning_count'] for phase, values in status.items()},
        'diagnostic_warning_policy': 'A nonfinite diagnostic cell is stored as null only with a matching '
            'batch/field/original-value warning. Window diagnostics average finite observations and report '
            'missing counts. Such a warning alone is not a training failure. AUC, endpoint metrics, '
            'budgets, and all scientific summary metrics remain strict finite; no metric is sanitized. '
            'An infinite gradient norm from clipping can affect the update; it is a numerical-stability '
            'event, not merely a display or serialization issue.',
        'finite_outlier_policy': 'All finite completed runs, including extreme AUC or endpoint errors, '
            'remain in the primary means and paired statistics. Completed-run median/min/max are '
            'descriptive, not IID confidence intervals. Extreme-run records and logarithmic plots '
            'are added for interpretation; no clipping or trimming is performed.',
        'primary_metric': 'Normalized SW1 AUC vs training terminal evaluations, to each actual frozen-model tilt',
        'tail_definition': 'tail_sw1: arithmetic mean of six evaluation SW1 values at batches 200,220,...,300. '
                           'tail_auc_sw1 additionally stores normalized trapezoidal AUC over batches 200–300.',
        'main_design': dict(base_ids=BASES, controller_seeds=SEEDS, independent_bases=3,
                            controllers_per_base=10, batches=300, terminal_queries_per_run=28800,
                            controller_transitions_per_run=1152000,
                            corrector_transitions_per_run=491520,
                            total_training_transitions_per_run=1643520),
        'uncertainty': {
            'main_cluster_intervals': 'Exploratory Student-t intervals across THREE precommitted '
                'successful-only base means/differences, df=2. Undefined if any base has no completed observation/pair.',
            'per_base_intervals': 'Conditional on one checkpoint AND completed training; n<=10, df=n-1. '
                'Singleton means are reported but SD/CI are undefined; zero completions have undefined means.',
            'paired_controller_conditional_intervals': 'Conditional on all 3 fixed bases AND successful '
                'completion of both methods in all 3 bases for a controller seed. Only such seed averages '
                'enter the Student-t interval; n<=10, df=n-1.',
            'curve_bands': 'Min-to-max range of the three successful-only base-level curves, not confidence bands.',
            'mechanism_intervals': 'Conditional on the legacy validation checkpoint AND successful completion, '
                'n<=8 controller seeds, df=n-1. With fewer than 2 successful seeds mean/CI are undefined.',
            'limitations': 'Only 3 independently pretrained bases; no 30-independent-model claim. '
                'Intervals do not include finite-reference uncertainty; paired intervals are unadjusted '
                'exploratory comparisons, not a familywise superiority test.',
        },
        'selection': dict(validation_base='legacy', validation_seeds=TUNE_SEEDS,
                          horizon=300, candidates_per_tuned_method=12,
                          criterion='mean validation auc_sw1_queries', selected=selected,
                          failure_policy='A configuration is ineligible if either validation seed '
                              'has a numerical failure. Both attempt records are retained; '
                              'mean_validation_auc and mean_final_sw1 are null for the configuration.',
                          failed_tuning_attempts=failed_tuning, tuning_table=tuning_rows),
        'reference_targets': references,
        'failure_policy': 'No retuning on test failures. Report completion and failure rates per method/base. '
            'Undefined SW1/AUC is never imputed. Completed-run error metrics are conditional summaries; '
            'paired error comparisons use only both-completed runs. Reliability wins/losses and both-failed '
            'pairs are reported separately. A base with zero completions is never silently dropped.',
        'ea_prefix_checks': prefix_checks,
        'main': dict(methods_order=METHODS, per_method=_main_summary(main), paired=_paired_main(main)),
        'mechanism': _mechanism_summary(mechanism),
        'interpretation_limits': [
            'EA and EA→GRPO are research modifications, not published baselines.',
            'DPOK, Flow-GRPO, and RAM-local are independent 2D adapters of published cores, not author-code replications.',
            'AM alone receives a differentiable smooth oracle and optimizes a different exact reward tilt.',
            'Finite-dimensional corrector and finite-step RAM estimator are approximations.',
            'Actual-model tilt and ideal finite-tilt GMM are distinct targets.',
            'Training seconds were measured during concurrent execution and are not an isolated hardware speed benchmark.',
        ],
    }
    output = root/'results/summary.json'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False))
    temporary.replace(output)
    _write_csv(summary, root)
    _plot(summary, root)
    _plot_stability(summary, root)
    return dict(status='written', counts=summary['attempt_counts'],
                outputs=[str(root/'results'/name) for name in ['summary.json', 'summary.csv', 'mechanism.csv']]
                        + [str(root/'bridge14.png'), str(root/'stability.png')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(summarize(check_only=args.check_only), indent=2))
