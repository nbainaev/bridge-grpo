"""Summarize the 70 held-out bridge13 runs and render a four-panel figure.

Usage: python summarize.py

The script deliberately refuses partial main results.  Confidence intervals
are two-sided Student-t intervals across ten controller seeds, conditional on
one fixed pretrained checkpoint and the fixed held-out evaluation samples.
It reads only scalar metrics/configs; no rollout or reference-cache bytes are
needed and no raw samples are written.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
METHODS = ['dpok', 'flow_grpo', 'ram_local', 'grpo', 'ea_grpo', 'am', 'nocorr']
SEEDS = list(range(101, 111))
NAMES = {
    'dpok': 'DPOK',
    'flow_grpo': 'Flow-GRPO',
    'ram_local': 'RAM Local (App. C)',
    'grpo': 'GRPO (LOO)',
    'ea_grpo': 'EA-GRPO (biased)',
    'am': 'AM (smooth oracle)',
    'nocorr': 'GRPO, no corrector',
}
CATEGORIES = {
    'dpok': 'published_kernel_adapted_to_shared_bridge_corrector',
    'flow_grpo': 'published_kernel_adapted_to_shared_bridge_corrector',
    'ram_local': 'published_appendix_local_estimator_with_loo_baseline',
    'grpo': 'research_variant',
    'ea_grpo': 'research_variant_biased_off_policy_surrogate',
    'am': 'privileged_differentiable_reward_comparator',
    'nocorr': 'diagnostic_ablation',
}
COLORS = {
    'dpok': '#CC6677', 'flow_grpo': '#228833', 'ram_local': '#AA4499',
    'grpo': '#4477AA', 'ea_grpo': '#EE7733', 'am': '#222222', 'nocorr': '#888888',
}
LINESTYLES = {
    'dpok': '-', 'flow_grpo': '-', 'ram_local': '-', 'grpo': '-',
    'ea_grpo': '-', 'am': '--', 'nocorr': '-.',
}
METRICS = {
    'auc_sw1_queries': ('auc_sw1_queries', None, 'lower'),
    'auc_sw1_transitions': ('auc_sw1_transitions', None, 'lower'),
    'final_sw1': ('final', 'sw1', 'lower'),
    'final_sw1_ideal': ('final', 'sw1_ideal', 'lower'),
    'final_mode_tv': ('final', 'mode_tv', 'lower'),
    'final_mode_tv_ideal': ('final', 'mode_tv_ideal', 'lower'),
    'final_upper': ('final', 'upper', 'closer_to_actual_tilt_upper'),
    'final_kl': ('final', 'kl', 'diagnostic_not_a_standalone_quality_ranking'),
    'final_reward': ('final', 'reward', 'higher'),
    'training_seconds': ('training_seconds', None, 'lower'),
    'evaluation_seconds': ('evaluation_seconds', None, 'diagnostic'),
    'heldout_score_mse': ('final', 'heldout_score_mse', 'diagnostic'),
}


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Expected at least two finite scalar observations')
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(n)
    half = float(student_t.ppf(0.975, n - 1)) * se
    return {'n': n, 'mean': mean, 'sd': sd, 'se': se,
            'ci95_low': mean - half, 'ci95_high': mean + half,
            'ci95_half_width': half}


def _metric(run, specification):
    outer, inner, _ = specification
    return float(run[outer] if inner is None else run[outer][inner])


def _read_inputs():
    expected = [ROOT / f'results/main/{method}_s{seed}.json'
                for method in METHODS for seed in SEEDS]
    missing = [str(path.relative_to(ROOT)) for path in expected if not path.exists()]
    if missing:
        raise RuntimeError(f'Main experiment incomplete: {len(missing)}/70 files missing. '
                           f'First missing files: {missing[:8]}')
    selected = json.loads((ROOT / 'results/selected.json').read_text())
    reference = json.loads((ROOT / 'evaluation_refs.json').read_text())
    context = json.loads((ROOT / 'models/context.json').read_text())
    runs = {method: [] for method in METHODS}
    common_queries = None
    common_transitions = None
    for method in METHODS:
        selection_key = 'grpo' if method == 'nocorr' else method
        chosen = selected[selection_key]['parameters']
        for seed in SEEDS:
            path = ROOT / f'results/main/{method}_s{seed}.json'
            run = json.loads(path.read_text())
            cfg = run['config']
            if cfg['method'] != method or cfg['seed'] != seed or cfg['split'] != 'test':
                raise ValueError(f'Config identity/split mismatch in {path.name}')
            if any(cfg[key] != value for key, value in chosen.items()):
                raise ValueError(f'Run does not use selected validation parameters: {path.name}')
            queries = np.array([row['queries'] for row in run['trace']], dtype=int)
            transitions = np.array([row['total_transitions'] for row in run['trace']], dtype=int)
            if len(queries) != 16 or queries[0] != 0 or np.any(np.diff(queries) <= 0):
                raise ValueError(f'Expected the 16-point monotone evaluation grid: {path.name}')
            if common_queries is None:
                common_queries, common_transitions = queries, transitions
            elif not (np.array_equal(queries, common_queries)
                      and np.array_equal(transitions, common_transitions)):
                raise ValueError(f'Learning-curve budgets differ in {path.name}')
            if int(run['query_count']) != int(queries[-1]):
                raise ValueError(f'Final training-query count mismatch: {path.name}')
            # Recompute the saved normalized AUC from its curve as a consistency
            # check, so a stale/edited result cannot silently change the ranking.
            sw = np.array([row['sw1'] for row in run['trace']], dtype=float)
            for name, grid in [('auc_sw1_queries', queries),
                               ('auc_sw1_transitions', transitions)]:
                recomputed = float(np.trapezoid(sw, grid) / grid[-1])
                if not math.isclose(recomputed, float(run[name]), rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f'Saved AUC disagrees with learning curve: {path.name}, {name}')
            runs[method].append(run)
    return runs, selected, reference, context, common_queries, common_transitions


def summarize(runs, selected, reference, context, queries, transitions):
    by_method = {}
    for method in METHODS:
        rs = runs[method]
        chosen_key = 'grpo' if method == 'nocorr' else method
        metrics = {name: mean_ci([_metric(run, spec) for run in rs])
                   for name, spec in METRICS.items()}
        final_masses = np.array([run['final']['masses'] for run in rs], dtype=float)
        curve = []
        for idx, query in enumerate(queries):
            curve.append({
                'queries': int(query), 'total_transitions': int(transitions[idx]),
                'sw1': mean_ci([run['trace'][idx]['sw1'] for run in rs]),
                'sw1_ideal': mean_ci([run['trace'][idx]['sw1_ideal'] for run in rs]),
                'mode_tv': mean_ci([run['trace'][idx]['mode_tv'] for run in rs]),
                'upper': mean_ci([run['trace'][idx]['upper'] for run in rs]),
            })
        by_method[method] = {
            'name': NAMES[method], 'category': CATEGORIES[method],
            'n': len(rs), 'controller_seeds': SEEDS,
            'selected_parameters': selected[chosen_key]['parameters'],
            'selected_from': chosen_key,
            'validation_auc_for_selection': selected[chosen_key]['mean_validation_auc'],
            'metrics': metrics,
            'final_mode_masses': [mean_ci(final_masses[:, j]) for j in range(4)],
            'learning_curve': curve,
            'budgets': {
                key: sorted(set(int(run[key]) for run in rs))
                for key in ['query_count', 'controller_transitions', 'corrector_transitions',
                            'optimizer_updates']
            },
        }

    paired = {}
    for comparator in ['grpo', 'ram_local', 'flow_grpo']:
        details = {}
        for name, spec in METRICS.items():
            ea = np.array([_metric(run, spec) for run in runs['ea_grpo']])
            other = np.array([_metric(run, spec) for run in runs[comparator]])
            difference = ea - other
            stat = mean_ci(difference)
            if stat['se'] == 0:
                t_value = None
                p_value = 1.0 if stat['mean'] == 0 else 0.0
            else:
                t_value = stat['mean'] / stat['se']
                p_value = float(2.0 * student_t.sf(abs(t_value), len(difference) - 1))
            lower_better = spec[2] == 'lower'
            higher_better = spec[2] == 'higher'
            win_count = int((difference < 0).sum()) if lower_better else (
                int((difference > 0).sum()) if higher_better else None)
            details[name] = {
                **stat, 'definition': f'EA-GRPO minus {NAMES[comparator]}, matched controller seed',
                'preferred_direction': spec[2], 'paired_seed_differences': difference.tolist(),
                'ea_seed_wins': win_count, 't_statistic': t_value,
                'p_two_sided_unadjusted': p_value,
                'relative_reduction_of_means': (float(1.0 - ea.mean() / other.mean())
                                               if lower_better and other.mean() != 0 else None),
            }
        paired[f'ea_grpo_minus_{comparator}'] = details

    frozen = runs['grpo'][0]['trace'][0]
    calibration_paths = int(context['calibration_paths']) + int(context['initial_fit_paths'])
    return {
        'schema_version': 1,
        'completed_main_runs': sum(len(value) for value in runs.values()),
        'methods_order': METHODS,
        'controller_seeds': SEEDS,
        'primary_metric': 'Normalized SW1 AUC to frozen-model reward tilt vs training terminal evaluations',
        'primary_target': reference['primary_target'],
        'checkpoint_sha256': reference['checkpoint_sha256'],
        'confidence_intervals': {
            'method': 'two-sided Student-t interval for mean, sample SD with ddof=1',
            'confidence_level': 0.95, 'degrees_of_freedom': len(SEEDS) - 1,
            't_critical': float(student_t.ppf(0.975, len(SEEDS) - 1)),
            'curve_bands': 'pointwise intervals, not a simultaneous confidence band',
            'scope': 'Controller-seed variability conditional on one pretrained checkpoint and fixed evaluation samples.',
            'multiple_comparisons': 'Paired intervals and p values are unadjusted; no global superiority claim.',
        },
        'selection_protocol': {
            'candidates_per_method': 6, 'validation_seeds': [31, 32],
            'validation_batches': 75, 'main_batches': 150,
            'selection_metric': 'mean validation auc_sw1_queries',
            'nocorr_rule': 'Uses GRPO-selected parameters without additional tuning.',
            'selected': selected,
        },
        'common_setup_excluded_from_per_method_budget': {
            'pretraining': 'Archived frozen 20-stage checkpoint; no new pretraining in this study.',
            'context_calibration_paths': int(context['calibration_paths']),
            'initial_corrector_fit_paths': int(context['initial_fit_paths']),
            'sde_transitions': calibration_paths * 40,
            'reference_reward_evaluations': int(reference['n_ref_per_split']) * len(reference['splits']),
            'reference_note': 'Validation/test evaluation targets only; not training-oracle calls.',
        },
        'reference_targets': reference['splits']['test'],
        'ideal_finite_tilt_weights': reference['ideal_finite_tilt_weights'],
        'frozen_model_evaluation': frozen,
        'methods': by_method,
        'paired_comparisons': paired,
        'comparison_caveats': [
            'All named published methods are adapted to the shared residual SDE/controller-corrector scaffold.',
            'RAM is the Local Appendix C estimator with a leave-one-out baseline, not the main analytic-noising image RAM.',
            'EA-GRPO deliberately uses a biased off-policy surrogate and a reward-gap advantage bonus.',
            'AM has a differentiable smooth oracle and a different reward objective.',
            'Flow-GRPO group standardization changes the effective raw-reward temperature; KL scale is tuned.',
            'No-corrector is a diagnostic ablation. Its unused corrector fits are still charged.',
            'Training query and transition budgets match; optimizer update counts may differ.',
            'Wall time excludes evaluation and common setup, and is measured under concurrent worker load.',
            'The 25-feature corrector and pretrained DSBM are approximate; marginal constraints are not proved exact.',
        ],
    }


def write_csv(summary):
    fields = ['method', 'name', 'category', 'n', 'selected_parameters']
    for metric in METRICS:
        fields.extend(f'{metric}_{suffix}' for suffix in ['mean', 'sd', 'ci95_low', 'ci95_high'])
    fields.extend(['training_queries', 'controller_transitions', 'corrector_transitions', 'optimizer_updates'])
    path = ROOT / 'results/summary.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method in METHODS:
            item = summary['methods'][method]
            row = {key: item[key] for key in ['name', 'category', 'n']}
            row.update(method=method, selected_parameters=json.dumps(item['selected_parameters'], sort_keys=True))
            for metric in METRICS:
                for suffix in ['mean', 'sd', 'ci95_low', 'ci95_high']:
                    row[f'{metric}_{suffix}'] = item['metrics'][metric][suffix]
            for field, key in [('training_queries', 'query_count'),
                               ('controller_transitions', 'controller_transitions'),
                               ('corrector_transitions', 'corrector_transitions'),
                               ('optimizer_updates', 'optimizer_updates')]:
                row[field] = ';'.join(map(str, item['budgets'][key]))
            writer.writerow(row)


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12,
        'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.6),
                             gridspec_kw={'height_ratios': [1.0, 1.08]})
    fig.suptitle('Black-box terminal adaptation of a pretrained Schrödinger bridge',
                 fontsize=17, fontweight='semibold')
    stats = summary['methods']

    ax = axes[0, 0]
    for method in METHODS:
        curve = stats[method]['learning_curve']
        x = np.array([row['queries'] for row in curve]) / 1000.0
        means = np.array([row['sw1']['mean'] for row in curve])
        low = np.array([row['sw1']['ci95_low'] for row in curve])
        high = np.array([row['sw1']['ci95_high'] for row in curve])
        ax.fill_between(x, low, high, color=COLORS[method], alpha=0.11, linewidth=0)
        ax.plot(x, means, color=COLORS[method], linestyle=LINESTYLES[method],
                linewidth=2.2 if method == 'ea_grpo' else 1.65, label=NAMES[method])
    ax.axhline(summary['frozen_model_evaluation']['sw1'], color='#AAAAAA',
               linestyle=':', linewidth=1.1, label='Frozen model')
    ax.set(title='(a) Learning curves: actual frozen-model tilt',
           xlabel='Training terminal evaluations (thousands)', ylabel='SW1 error (lower is better)')
    ax.set_xlim(0, x[-1]); ax.set_ylim(bottom=0)
    ax.grid(axis='y', color='#E5E5E5', linewidth=0.6)
    ax.legend(loc='upper right', ncol=2, fontsize=8.0, framealpha=0.94,
              edgecolor='none', columnspacing=0.7, handlelength=2.4)

    positions = np.arange(len(METHODS))
    ax = axes[0, 1]
    means = [stats[m]['metrics']['auc_sw1_queries']['mean'] for m in METHODS]
    ci = [stats[m]['metrics']['auc_sw1_queries']['ci95_half_width'] for m in METHODS]
    bars = ax.barh(positions, means, xerr=ci, color=[COLORS[m] for m in METHODS],
                   height=0.61, alpha=0.86, error_kw={'capsize': 3, 'elinewidth': 1.1, 'ecolor': '#333333'})
    for method, bar in zip(METHODS, bars):
        if method == 'am':
            bar.set_hatch('//'); bar.set_linestyle('--'); bar.set_edgecolor('#111111')
        if method == 'nocorr':
            bar.set_hatch('..'); bar.set_edgecolor('#555555')
    ax.set_yticks(positions, [NAMES[m] for m in METHODS]); ax.invert_yaxis()
    ax.set(title='(b) Learning speed at the same query budget',
           xlabel='Normalized SW1 AUC (lower is better)')
    ax.set_xlim(left=0); ax.grid(axis='x', color='#E5E5E5', linewidth=0.6)
    ax.set_axisbelow(True)

    ax = axes[1, 0]
    offset = 0.19
    for metric, shift, face, label, hatch in [
        ('final_sw1', -offset, '#4477AA', 'Actual frozen-model tilt', None),
        ('final_sw1_ideal', offset, '#CCDDDD', 'Ideal finite-tilt GMM', '//'),
    ]:
        means = [stats[m]['metrics'][metric]['mean'] for m in METHODS]
        ci = [stats[m]['metrics'][metric]['ci95_half_width'] for m in METHODS]
        bars = ax.barh(positions + shift, means, xerr=ci, height=0.34,
                       color=face, edgecolor='#567178', linewidth=0.6, hatch=hatch,
                       label=label, error_kw={'capsize': 2.5, 'elinewidth': 1, 'ecolor': '#333333'})
        for method, bar in zip(METHODS, bars):
            if method == 'am': bar.set_linestyle('--'); bar.set_linewidth(1.3)
    ax.set_yticks(positions, [NAMES[m] for m in METHODS]); ax.invert_yaxis()
    ax.set(title='(c) Final endpoint accuracy: two different targets', xlabel='Final SW1 error (lower is better)')
    ax.set_xlim(left=0); ax.grid(axis='x', color='#E5E5E5', linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(loc='lower right', fontsize=8.5, framealpha=0.94, edgecolor='none')

    ax = axes[1, 1]
    rows = [('Frozen model', summary['reference_targets']['actual_base_mode_masses'])]
    rows += [(NAMES[m], [item['mean'] for item in stats[m]['final_mode_masses']]) for m in METHODS]
    rows += [('Actual target', summary['reference_targets']['actual_tilt_mode_masses']),
             ('Ideal target', summary['ideal_finite_tilt_weights'])]
    mode_colors = ['#B7B7B7', '#727272', '#66AADD', '#EEAA55']
    mode_names = ['Lower left', 'Lower right', 'Upper left', 'Upper right']
    stack = np.asarray([weights for _, weights in rows])
    stack_positions = np.arange(len(rows))
    left = np.zeros(len(rows))
    for j in range(4):
        ax.barh(stack_positions, stack[:, j], left=left, height=0.7,
                color=mode_colors[j], linewidth=0.45, edgecolor='white')
        for idx, value in enumerate(stack[:, j]):
            if value >= 0.075:
                ax.text(left[idx] + value / 2, idx, f'{100*value:.1f}%',
                        ha='center', va='center', fontsize=8,
                        color='white' if j == 1 else '#1D2933')
        left += stack[:, j]
    ax.axhline(len(rows) - 2.5, color='#444444', linewidth=0.8, linestyle=':')
    ax.set_yticks(stack_positions, [name for name, _ in rows]); ax.invert_yaxis()
    ax.set_xticks([0, .25, .5, .75, 1.], ['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlim(0, 1)
    ax.set(title='(d) Final mode balance', xlabel='Endpoint mass; nearest-mode assignment')
    ax.legend(handles=[Patch(facecolor=mode_colors[j], label=mode_names[j]) for j in range(4)],
              loc='lower center', bbox_to_anchor=(0.5, 1.005), ncol=4,
              frameon=False, fontsize=8.0)
    ax.set_title('(d) Final mode balance', pad=28)

    # A concise, explicit caption is kept in the exported artifact itself.
    caption = ('Bands / error bars: 95% Student-t intervals across 10 controller seeds; one frozen base.  '
               'AM uses a smooth reward oracle (dashed); no-corrector is diagnostic.\n'
               'EA-GRPO uses a biased surrogate. Training query counts exclude evaluation and shared setup.  '
               'Mode bars show seed means; actual and ideal targets differ.')
    fig.tight_layout(rect=(0, 0.095, 1, 0.96), h_pad=2.2, w_pad=2.6)
    fig.text(0.5, 0.018, caption, fontsize=8.0, ha='center', va='bottom')
    path = ROOT / 'bridge13.png'
    fig.savefig(path, dpi=220, bbox_inches='tight', pad_inches=0.18)
    plt.close(fig)
    return path


def main():
    inputs = _read_inputs()
    summary = summarize(*inputs)
    path = ROOT / 'results/summary.json'
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    write_csv(summary)
    image = plot(summary)
    print(json.dumps({
        'completed_main_runs': summary['completed_main_runs'],
        'summary': str(path), 'csv': str(ROOT / 'results/summary.csv'), 'figure': str(image),
        'auc_sw1_queries': {method: summary['methods'][method]['metrics']['auc_sw1_queries']
                            for method in METHODS},
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
