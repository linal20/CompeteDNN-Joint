from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib.pyplot as plt
import re
  
SIMULATION_DIR = Path("/projects/bdpa/Jared_sim/spatial_estimation_cen_0.65_0.81683499") / "simulation_results_20261206_172428_3405888"

ROOT = Path.home() / 'GPU_DL_spatial/QREI_revision_simulation/NN_cloud_correlation_estimation_default_correlation_matching_pen/simulation_results'
DATASET = 'simulation_results_20261206_172428_3405888'
MODELS = ['No Spatial', 'Physical Spatial', 'Both Spatial']
# All six scenarios are identified by their result-folder names.
CONDITIONS = {i: f'Scenario {i}' for i in range(1, 7)}
METRICS = {
    'accuracy': 'Accuracy', 'balanced_acc': 'Balanced Accuracy',
    'macro_precision': 'Macro Precision', 'macro_f1': 'Macro F1',
    'real_mse': 'Real MSE', 'penalized_mse': 'Penalized MSE',
    'balanced_penalized_mse': 'Balanced Penalized MSE',
    'recall_penalized_mse': 'Recall Penalized MSE',
    'f1_penalized_mse': 'F1 Penalized MSE',
    'dual_weighted_penalized_mse': 'Dual-weighted Penalized MSE',
    'failure_mse': 'Failure MSE', 'fail_penalized_mse': 'Failure-only Penalized MSE',
    'combined_loss': 'Combined Loss', 'loss_time_otb': 'OTB Time Loss',
    'loss_time_dbe': 'DBE Time Loss', 'loss_time_cens': 'Censoring Time Loss',
    'loss_type': 'Type Loss',
}

# The mean-only plots are separate from the interval plots.
SIX_CONDITIONS = {i: f'S{i}' for i in range(1, 7)}
LINE_METRICS = {
    'accuracy': 'Accuracy',
    'balanced_acc': 'Balanced Accuracy',
    'penalized_mse': 'Weighted MSE',
    'balanced_penalized_mse': 'Balanced Weighted MSE',
}
# Previously reported means (rounded to 3 decimals) from the LaTeX table.
# Original scenarios 3 and 4 are now scenarios 5 and 6, respectively.
# Used only for the new mean-only plots when no legacy dataset is supplied.
LEGACY_TABLE_MEANS = {
    5: {
        'accuracy': (0.786, 0.782, 0.785),
        'balanced_acc': (0.554, 0.543, 0.548),
        'penalized_mse': (0.386, 0.369, 0.387),
        'balanced_penalized_mse': (0.440, 0.416, 0.439),
    },
    6: {
        'accuracy': (0.872, 0.869, 0.868),
        'balanced_acc': (0.723, 0.718, 0.725),
        'penalized_mse': (0.205, 0.201, 0.199),
        'balanced_penalized_mse': (0.227, 0.220, 0.215),
    },
}


def model_locations(root, dataset, args):
    physical = 'physical_spatial_estimated' if args.physical == 'estimated' else 'physical_spatial'
    suffix = 'covar_hat' if args.both == 'estimated' else 'covar_true'
    return {
        MODELS[0]: (root / 'no_spatial' / dataset, 'scenario_*_rep_*/result.csv'),
        MODELS[1]: (root / physical / dataset, 'scenario_*_rep_*/result.csv'),
        MODELS[2]: (root / 'both_spatial' / dataset, f'scenario_*_rep_*/{suffix}/result.csv'),
    }


def read_model_results(root, dataset, args, allowed_scenarios, scenario_offset=0):
    """Use folder IDs as canonical; retain CSV IDs and source paths for auditing."""
    frames = []
    for model, (folder, pattern) in model_locations(root, dataset, args).items():
        paths = sorted(folder.glob(pattern))
        if not paths:
            print(f'WARNING: No results for {model}: {folder / pattern}; skipping model.')
            continue
        print(f'{model}: {len(paths)} result files; {folder / pattern}')
        for path in paths:
            # The first relative path component is the scenario/replicate folder,
            # including for both_spatial/.../covar_hat/result.csv.
            folder_name = path.relative_to(folder).parts[0]
            match = re.fullmatch(r'scenario_(\d+)_rep_(\d+)', folder_name)
            if not match:
                print(f'WARNING: Invalid scenario folder: {path}; skipping.')
                continue
            scenario, replicate = map(int, match.groups())
            if scenario not in allowed_scenarios:
                print(f'WARNING: Unexpected scenario folder: {path}; skipping.')
                continue
            try:
                df = pd.read_csv(path)
            except (FileNotFoundError, pd.errors.EmptyDataError):
                print(f'WARNING: Missing or empty result file: {path}; skipping.')
                continue
            if df.empty:
                print(f'WARNING: No result rows in {path}; skipping.')
                continue
            if len(df) != 1:
                raise ValueError(f'Expected one result row: {path}')
            for key, value in [('scenario', scenario), ('replicate', replicate)]:
                old = df[key].iloc[0] if key in df else np.nan
                df[f'csv_{key}'] = old
                old_number = pd.to_numeric(old, errors='coerce')
                if pd.isna(old_number) or old_number != value:
                    print(f'WARNING: {key} CSV={old}, folder={value}; using folder ID: {path}')
                df[key] = value
            df['folder_scenario'] = scenario
            df['scenario'] = scenario + scenario_offset
            frames.append(df.assign(model=model, source_file=str(path)))
    if not frames:
        return pd.DataFrame()
    raw = pd.concat(frames, ignore_index=True)
    keys = ['scenario', 'replicate', 'model']
    dup = raw.duplicated(keys, keep=False)
    if dup.any():
        # Do not silently double-count or choose between genuinely duplicate paths.
        conflicts = raw.loc[dup, keys + ['source_file']].sort_values(keys)
        args.output.mkdir(parents=True, exist_ok=True)
        report = args.output / ('duplicate_legacy_results.csv' if scenario_offset else 'duplicate_results.csv')
        conflicts.to_csv(report, index=False)
        print(conflicts.to_string(index=False))
        raise ValueError(f'Duplicate folder IDs found; resolve the paths listed in {report}.')
    return raw


def legacy_plot_means(args, missing_scenarios):
    """Optional fallback for scenarios entirely absent from current raw results."""
    columns = ['scenario', 'model', 'metric', 'mean', 'n', 'source']
    rows = []
    if not missing_scenarios:
        return pd.DataFrame(columns=columns)
    if args.legacy_dataset is None:
        if args.matched_only or not args.use_legacy_table:
            print(f'WARNING: No raw results for S{", S".join(map(str, sorted(missing_scenarios)))}; leaving gaps.')
            return pd.DataFrame(columns=columns)
        print('Using previously reported rounded table means for absent scenarios only (replicate counts not verified).')
        for scenario, metrics in LEGACY_TABLE_MEANS.items():
            if scenario not in missing_scenarios:
                continue
            for metric, values in metrics.items():
                for model, mean in zip(MODELS, values):
                    rows.append(dict(scenario=scenario, model=model, metric=metric,
                                     mean=mean, n=np.nan, source='legacy_latex_table'))
        return pd.DataFrame(rows, columns=columns)

    root = args.legacy_root if args.legacy_root is not None else args.root
    raw = read_model_results(root, args.legacy_dataset, args,
                             {i - 2 for i in missing_scenarios}, scenario_offset=2)
    if raw.empty:
        print(f'WARNING: No requested legacy results found for {root} / {args.legacy_dataset}; leaving gaps.')
        return pd.DataFrame(columns=columns)
    keys = ['scenario', 'replicate']
    for metric in LINE_METRICS:
        if metric not in raw:
            continue
        wide = raw.pivot(index=keys, columns='model', values=metric).reindex(columns=MODELS)
        wide = wide.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
        if args.matched_only:
            wide = wide.dropna()
        for scenario, group in wide.groupby(level='scenario'):
            for model in MODELS:
                x = group[model].dropna()
                if len(x):
                    rows.append(dict(scenario=scenario, model=model, metric=metric,
                                     mean=x.mean(), n=len(x), source=f'legacy_raw:{args.legacy_dataset}'))
    return pd.DataFrame(rows, columns=columns)


def six_scenario_line_plots(summary, args, current_scenarios):
    """Save the four paper metrics as mean-only plots, with missing values as gaps."""
    out = args.output / 'line_plots_s1_s6'
    out.mkdir(parents=True, exist_ok=True)
    columns = ['scenario', 'model', 'metric', 'mean', 'n', 'source']
    current = summary.loc[summary.metric.isin(LINE_METRICS),
                          ['scenario', 'model', 'metric', 'mean', 'n']].copy()
    current['source'] = f'current_raw:{args.dataset}'
    legacy = legacy_plot_means(args, {5, 6} - set(current_scenarios))
    means = pd.concat([current, legacy], ignore_index=True) if not legacy.empty else current
    means = means.reindex(columns=columns).sort_values(['metric', 'scenario', 'model'])
    means.to_csv(out / 'line_plot_means.csv', index=False)
    labels = ['No SPRE', 'Physical SPRE', 'Both SPRE']
    x = list(SIX_CONDITIONS)
    for metric, ylabel in LINE_METRICS.items():
        group = means[means.metric == metric]
        fig, ax = plt.subplots(figsize=(8, 5))
        for model, label, marker, linestyle in zip(MODELS, labels, ['o', 's', '^'], ['-', '--', '-.']):
            g = group[group.model == model].set_index('scenario').reindex(x)
            ax.plot(x, g['mean'], marker=marker, linestyle=linestyle,
                    linewidth=1.6, markersize=6, label=label)
        ax.set_xticks(x, list(SIX_CONDITIONS.values()))
        ax.set_xlim(.75, 6.25)
        ax.set_xlabel('Scenario')
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(axis='y', alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f'{metric}_line.png', dpi=300)
        fig.savefig(out / f'{metric}_line.pdf')
        plt.close(fig)
    print(f'Saved six-scenario mean-only line plots to {out.resolve()}')


def correlation_analysis(args):
    """Compare exported estimated kernels to the true cause-specific kernels."""
    root = args.simulation_dir
    out = args.output / 'correlation_rmse'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    missing = []
    for folder in sorted(root.glob('scenario_*_rep_*')):
        match = re.fullmatch(r'scenario_(\d+)_rep_(\d+)', folder.name)
        if not match or not folder.is_dir():
            continue
        scenario, replicate = map(int, match.groups())
        if scenario not in CONDITIONS:
            continue
        for kernel, kind in [('v', 'Physical'), ('w', 'Logical')]:
            for cause in ['otb', 'dbe']:
                true_path = folder / f'R_{kernel}_{cause}.csv'
                hat_path = folder / f'R_{kernel}_hat.csv'
                if not true_path.exists() or not hat_path.exists():
                    missing.append(dict(scenario=scenario, replicate=replicate,
                                        true_file=str(true_path), estimated_file=str(hat_path)))
                    continue
                true = np.loadtxt(true_path, delimiter=',', ndmin=2)
                hat = np.loadtxt(hat_path, delimiter=',', ndmin=2)
                if (true.shape != hat.shape or true.shape[0] != true.shape[1]
                    or len(true) < 2 or not np.isfinite(true).all() or not np.isfinite(hat).all()
                    or not np.allclose(true, true.T, atol=1e-7)
                    or not np.allclose(hat, hat.T, atol=1e-7)):
                    raise ValueError(f'Invalid or incompatible matrices: {true_path}, {hat_path}')
                idx = np.triu_indices(len(true), k=0 if args.include_diagonal else 1)
                rmse = np.sqrt(np.mean((hat[idx] - true[idx]) ** 2))
                rows.append(dict(scenario=scenario, replicate=replicate, kernel=kind,
                                 cause=cause.upper(), rmse=rmse, matrix_size=len(true)))
    pd.DataFrame(missing, columns=['scenario','replicate','true_file','estimated_file']).to_csv(out / 'missing_matrices.csv', index=False)
    if not rows:
        print(f'WARNING: No correlation matrix pairs found under {root}')
        return
    raw = pd.DataFrame(rows)
    raw.to_csv(out / 'correlation_rmse_all.csv', index=False)
    # Save complete replicate sets separately, even when summarizing all available pairs.
    keys = ['scenario', 'replicate']
    counts = raw.groupby(keys).size()
    matched = counts[counts == 4].index.to_frame(index=False)
    matched_raw = raw.merge(matched, on=keys)
    matched_raw.to_csv(out / 'correlation_rmse_matched.csv', index=False)
    print(f'Correlation RMSE: {len(counts)-len(matched)} incomplete replicate pairs; {len(missing)} missing matrix comparisons.')
    if args.matched_only:
        raw = matched_raw
        if raw.empty:
            print('WARNING: No replicates with all four matrix comparisons.')
            return
    print('Correlation RMSE: using ' + ('matched' if args.matched_only else 'all available') + ' matrix pairs.')
    summaries = []
    for (scenario, kernel, cause), group in raw.groupby(['scenario','kernel','cause']):
        x = group.rmse.to_numpy()
        n = len(x)
        mean = x.mean()
        sd = x.std(ddof=1) if n > 1 else np.nan
        lo = hi = np.nan
        if n > 1:
            if args.interval == 'empirical':
                lo, hi = np.quantile(x, [.025,.975])
            else:
                scale = np.sqrt(1+1/n) if args.interval == 'prediction' else 1/np.sqrt(n)
                half = t.ppf(.975,n-1)*sd*scale
                lo, hi = mean-half, mean+half
        summaries.append(dict(scenario=scenario, condition=CONDITIONS[scenario], kernel=kernel,
                              cause=cause, n=n, mean=mean, sd=sd, lower=lo, upper=hi))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / 'correlation_rmse_summary.csv', index=False)
    summary['formatted'] = summary.apply(lambda r: f'{r["mean"]:.4f} [{r["lower"]:.4f}, {r["upper"]:.4f}]' if r.n > 1 else f'{r["mean"]:.4f} [NA]', axis=1)
    table = summary.pivot(index=['scenario','condition'], columns=['kernel','cause'], values='formatted')
    table.to_csv(out / 'correlation_rmse_table.csv')
    print(table.to_string())
    interval_label = {'prediction':'95% prediction interval','confidence':'95% confidence interval','empirical':'Empirical 2.5–97.5% quantiles'}[args.interval]
    for cause in ['OTB','DBE','All']:
        fig, ax = plt.subplots(figsize=(8,5))
        subset = summary if cause == 'All' else summary[summary.cause == cause]
        groups = list(subset.groupby(['kernel','cause']))
        if not groups:
            plt.close(fig)
            continue
        for ((kernel, event), group), offset, marker in zip(groups, np.linspace(-.10,.10,len(groups)), ['o','s','^','D']):
            g = group.set_index('scenario').reindex(list(CONDITIONS))
            x = np.array(list(CONDITIONS), dtype=float)+offset
            line, = ax.plot(x,g['mean'],marker=marker,label=f'{kernel} – {event}')
            valid = g[['lower','upper']].notna().all(axis=1).to_numpy()
            ax.vlines(x[valid],g.lower.to_numpy()[valid],g.upper.to_numpy()[valid],color=line.get_color())
            for endpoint in ['lower','upper']:
                ax.hlines(g[endpoint].to_numpy()[valid],x[valid]-.025,x[valid]+.025,color=line.get_color())
        ax.set_xticks(list(CONDITIONS),list(CONDITIONS.values()))
        ax.set_xlabel('Simulation condition')
        ax.set_ylabel('Correlation matrix RMSE')
        ax.set_title(f'{cause}: correlation recovery — {interval_label}')
        ax.grid(axis='y',alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f'correlation_rmse_{cause.lower()}.png',dpi=300)
        fig.savefig(out / f'correlation_rmse_{cause.lower()}.pdf')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--dataset', default=DATASET)
    parser.add_argument('--physical', choices=['true', 'estimated'], default='true')
    parser.add_argument('--both', choices=['true', 'estimated'], default='estimated')
    parser.add_argument('--output', type=Path, default=Path('model_comparison'))
    parser.add_argument('--interval', choices=['prediction', 'confidence', 'empirical'], default='prediction')
    parser.add_argument('--simulation-dir', type=Path, default=SIMULATION_DIR)
    parser.add_argument('--include-diagonal', action='store_true')
    parser.add_argument('--correlation-only', action='store_true')
    parser.add_argument('--matched-only', action='store_true',
                        help='Use only replicates shared by all three models (or all four matrix comparisons). Default: use all available results.')
    parser.add_argument('--legacy-dataset', default=None,
                        help='Old ~90%% censoring dataset name; old scenarios 3/4 become S5/S6.')
    parser.add_argument('--legacy-root', type=Path, default=None,
                        help='Root containing old model folders (defaults to --root).')
    legacy_table = parser.add_mutually_exclusive_group()
    legacy_table.add_argument('--use-legacy-table', dest='use_legacy_table', action='store_true',
                              help='Opt in to rounded old table means for entirely absent S5/S6 (plots only).')
    legacy_table.add_argument('--no-legacy-table', dest='use_legacy_table', action='store_false',
                              help='Leave absent scenarios blank (default).')
    parser.set_defaults(use_legacy_table=False)
    args = parser.parse_args()
    if args.correlation_only:
        correlation_analysis(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    raw = read_model_results(args.root, args.dataset, args, set(CONDITIONS))
    if raw.empty:
        print('WARNING: No performance results available. Continuing to correlation analysis.')
        correlation_analysis(args)
        return
    current_scenarios = set(raw.scenario.unique())
    keys = ['scenario', 'replicate']
    raw.to_csv(args.output / 'all_results.csv', index=False)
    counts = raw.groupby(keys).model.nunique()
    matched = counts[counts == len(MODELS)].index.to_frame(index=False)
    print(f'Found {len(counts)-len(matched)} unmatched scenario/replicate pairs.')
    matched_raw = raw.merge(matched, on=keys)
    matched_raw.to_csv(args.output / 'matched_results.csv', index=False)
    print('Matched replicate counts:', matched.groupby('scenario').size().to_dict())
    available_counts = (raw.groupby(['scenario', 'model']).replicate.nunique()
                        .unstack(fill_value=0).reindex(index=list(CONDITIONS), columns=MODELS, fill_value=0))
    available_counts.to_csv(args.output / 'available_replicate_counts.csv')
    print('Available replicate counts by scenario and model:')
    print(available_counts.to_string())
    if args.matched_only:
        raw = matched_raw
        if raw.empty:
            print('WARNING: No matched replicates across all three models. Continuing to correlation analysis.')
            correlation_analysis(args)
            return
    print('Performance summary: using ' + ('matched' if args.matched_only else 'all available') + ' replicates.')
    summaries = []
    for metric, label in METRICS.items():
        if metric not in raw:
            print(f'Skipping unavailable metric: {metric}')
            continue
        wide = raw.pivot(index=keys, columns='model', values=metric).reindex(columns=MODELS)
        wide = wide.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
        if args.matched_only:
            wide = wide.dropna()
        for scenario in CONDITIONS:
            if scenario not in wide.index.get_level_values('scenario'):
                continue
            group = wide.loc[scenario]
            for model in MODELS:
                x = group[model].dropna().to_numpy(dtype=float)
                n = len(x)
                if n == 0:
                    continue
                mean = x.mean()
                sd = x.std(ddof=1) if n > 1 else np.nan
                lo = hi = np.nan
                if n > 1:
                    if args.interval == 'empirical':
                        lo, hi = np.quantile(x, [.025, .975])
                    else:
                        scale = np.sqrt(1 + 1/n) if args.interval == 'prediction' else 1/np.sqrt(n)
                        half = t.ppf(.975, n-1) * sd * scale
                        lo, hi = mean-half, mean+half
                summaries.append(dict(scenario=scenario, condition=CONDITIONS[scenario], model=model,
                                      metric=metric, n=n, mean=mean, sd=sd, lower=lo, upper=hi))
    summary = pd.DataFrame(summaries)
    if summary.empty:
        print('WARNING: No finite performance metrics available. Continuing to correlation analysis.')
        correlation_analysis(args)
        return
    summary.to_csv(args.output / 'summary_statistics.csv', index=False)
    summary['formatted'] = summary.apply(lambda r: f'{r["mean"]:.4f} [{r["lower"]:.4f}, {r["upper"]:.4f}]' if r.n > 1 else f'{r["mean"]:.4f} [NA]', axis=1)
    table = summary.pivot(index=['scenario', 'condition', 'metric'], columns='model', values='formatted').reindex(columns=MODELS)
    table.to_csv(args.output / 'comparison_table.csv')
    print(table.to_string())
    interval_label = {'prediction': '95% prediction interval', 'confidence': '95% confidence interval', 'empirical': 'Empirical 2.5–97.5% quantiles'}[args.interval]
    for metric, group in summary.groupby('metric', sort=False):
        fig, ax = plt.subplots(figsize=(8, 5))
        for model, marker, offset in zip(MODELS, ['o', 's', '^'], [-.08, 0, .08]):
            g = group[group.model == model].set_index('scenario').reindex(list(CONDITIONS))
            x = np.array(list(CONDITIONS), dtype=float) + offset
            line, = ax.plot(x, g['mean'], marker=marker, linewidth=1.6, label=model)
            valid = g[['lower', 'upper']].notna().all(axis=1).to_numpy()
            # Draw interval endpoints directly; empirical intervals need not contain the mean.
            ax.vlines(x[valid], g.lower.to_numpy()[valid], g.upper.to_numpy()[valid], color=line.get_color())
            for endpoint in ['lower', 'upper']:
                ax.hlines(g[endpoint].to_numpy()[valid], x[valid]-.025, x[valid]+.025, color=line.get_color())
        ax.set_xticks(list(CONDITIONS), list(CONDITIONS.values()))
        ax.set_xlabel('Simulation condition')
        ax.set_ylabel(METRICS[metric])
        ax.set_title(f'{METRICS[metric]} — {interval_label}')
        ax.grid(axis='y', alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output / f'{metric}.png', dpi=300)
        fig.savefig(args.output / f'{metric}.pdf')
        plt.close(fig)
    six_scenario_line_plots(summary, args, current_scenarios)
    correlation_analysis(args)
    print(f'Saved tables and plots to {args.output.resolve()}')

if __name__ == '__main__':
    main()
