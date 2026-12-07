#!/usr/bin/env python
'''
make_figures.py -- redraw the paper's figures from the merged results,
in the layout of the original draft figures (vertical bars, models in
alphabetical order along x, algorithm legend underneath).

  figure0_active_fraction.png   Binned fraction_active_class
  figure1_ranks.png             Figure 1, mean(tot_rank), confidence 0.80
  figure2_eff_active.png        Figure 2, mean(eff1), active class
  figure3_eff_inactive.png      Figure 3, mean(eff1), inactive class

Default slice: 18 node features, class balancing ON, no Optuna tuning.
3 feature sets x 6 dimensions x 3 classifiers = 54 models, plus the baseline.
--tuned plots the Optuna-tuned runs instead; --features / --dims narrow it.

The baseline is CP/RF on the 96 RDKit descriptors, as Methods defines it,
at the same balancing and tuning setting as the models it is compared with.
(It used to average every rdkit run -- RF, XGB and LR, balanced or not --
six configurations per dataset.)

When one setting was run more than once (a pilot and a later full run share a
tag) only the newest run counts.

Besides the figures, writes the tables the paper text quotes:
  <figure>.csv               the numbers each figure is drawn from
  summary_by_model.csv       every model x confidence level: valid count,
                             efficiencies, set shape, accuracy, AUC, runtime
  valid_by_group.csv         valid models per dataset group (the Figure 1 count)
  per_dataset_results.csv    every dataset x model x confidence level

Model names follow the paper:
    dim<D>_<clf>                 GVFA hypervectors alone
    bundling_dim<D>_<clf>        RP(96 descriptors) + GVFA
    traddesc_96_dim<D>_<clf>     96 RDKit descriptors || GVFA
    0rdkit_nonconf               96 RDKit descriptors alone, CP/RF (baseline)

Usage:
  python make_figures.py                                   # untuned, as before
  python make_figures.py --tuned --features concat --dims 100 500 1000 \\
                         --outdir figures_tuned
'''
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from src.paper_metrics import OBJECTIVE_NAME

NF, BALANCE, TUNED = 18, True, False
EFF_FLOOR = 0.70                     # "individual CP efficiency >= 0.7"
BASE = '0rdkit_nonconf'

# colours taken from the draft figures
EFF_COLOUR = {'baseline': '#45DCE4', 'lr': '#EE2222',
              'rf': '#1AA05A', 'xgb': '#2222CC'}
RANK_COLOUR = {'better': '#0E6B52', 'lr': '#EE2222',
               'rf': '#2222CC', 'xgb': '#C5C8EE'}
HIST_COLOUR = '#C6C60A'

PRETTY = {'gvfa': 'dim{d}_{c}', 'bundle': 'bundling_dim{d}_{c}',
          'concat': 'traddesc_96_dim{d}_{c}'}


def model_name(row):
    if row.features == 'rdkit':
        return BASE
    return PRETTY[row.features].format(d=int(row.dim), c=row.clf)


def _as_bool(s):
    """tuned / balance / ok arrive as bools, 'True'/'False' strings or 0/1."""
    return s.map(lambda v: str(v).strip().lower() in ('true', '1', '1.0'))


def select(path, tuned=TUNED, balance=BALANCE, features=None, dims=None,
           base_clf='rf', base_tuned=None, any_objective=False, fixed=False):
    """Every confidence level of the slice to plot, baseline included."""
    d = pd.read_csv(path, low_memory=False)
    d = d.drop_duplicates(['run_id', 'eps'])            # same run in two roots
    # Keep one hyperparameter mode. A reused-set run (mode 'tuned') also has
    # tuned=False, so without this it would pass as an untuned run and the two
    # would be averaged together. Rows written before the column existed get
    # their mode from the `tuned` flag, so the finished searches still count.
    want_mode = 'tuning' if tuned else ('tuned' if fixed else 'untuned')
    if 'mode' in d.columns:
        m = d['mode'].where(d['mode'].notna(),
                            np.where(_as_bool(d.tuned), 'tuning', 'untuned'))
        other = d[m != want_mode]
        if len(other):
            print(f'set aside {other.run_id.nunique()} run(s) from other '
                  f'hyperparameter modes')
        d = d[m == want_mode]
    elif fixed:
        raise SystemExit('this results table has no "mode" column, so reused-'
                         'parameter runs cannot be told from untuned ones; '
                         're-run collect_results.py')
    # A tuned run counts only if it was tuned by the current objective. Older
    # tuned runs (pilot, Gadi XGB studies) share run names with current ones,
    # so without this a failed new run would be silently replaced by an old one.
    is_tuned = _as_bool(d.tuned)
    if tuned and not any_objective:
        cur = (d['objective'] == OBJECTIVE_NAME if 'objective' in d.columns
               else pd.Series(False, index=d.index))
        old = is_tuned & ~cur
        if old.any():
            print(f'set aside {d[old].run_id.nunique()} tuned runs made with an '
                  f'older tuning objective (pass --any-objective to include)')
        d = d[~old]
    if 'started' in d.columns:                         # newest run per setting
        n0 = d.run_id.nunique()
        d = (d.sort_values('started')
               .drop_duplicates(['tag', 'eps'], keep='last'))
        if d.run_id.nunique() < n0:
            print(f'kept the newest of repeated settings: '
                  f'{n0 - d.run_id.nunique()} older repeat runs set aside')
    d['tuned'] = _as_bool(d.tuned)
    d['balance'] = _as_bool(d.balance)
    if 'ok' in d.columns:
        d['ok'] = _as_bool(d.ok)
    base_tuned = tuned if base_tuned is None else base_tuned

    model = ((d.features != 'rdkit') & (d.node_features == NF) &
             (d.balance == balance) & (d.tuned == tuned))
    if features:
        model &= d.features.isin(features)
    if dims:
        model &= d['dim'].isin(dims)
    base = ((d.features == 'rdkit') & (d.clf == base_clf) &
            (d.balance == balance) & (d.tuned == base_tuned))
    if not base.any():
        print(f'WARNING: no {"tuned" if base_tuned else "untuned"} '
              f'{base_clf} rdkit baseline at balance={balance}; the figures '
              f'will have no baseline. Run it, or pass --baseline-untuned.')
    d = d[model | base].copy()
    if d.empty:                     # apply() on no rows returns a frame
        d['model'] = pd.Series(dtype=str)
        d['algo'] = pd.Series(dtype=str)
        return d
    d['model'] = d.apply(model_name, axis=1)
    d['algo'] = np.where(d.features == 'rdkit', 'baseline', d.clf)
    return d


def load(path, eps, **kw):
    d = select(path, **kw)
    return d[np.isclose(d.eps, eps)].copy()


def style(ax, xlabel, ylabel):
    """Boxed frame, light grid, vertical category labels -- as in the draft."""
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(axis='both', color='#d0d0d0', linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color('#808080')
        s.set_linewidth(0.8)
    ax.tick_params(axis='y', labelsize=9)


def bars(ax, names, values, colours):
    x = np.arange(len(names))
    ax.bar(x, values, color=colours, width=0.62, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=90, fontsize=6.0)
    ax.set_xlim(-0.8, len(names) - 0.2)


def legend(fig, entries):
    handles = [Line2D([], [], marker='o', linestyle='none', markersize=7,
                      markerfacecolor=c, markeredgecolor=c, label=l)
               for l, c in entries]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles),
               frameon=False, fontsize=9, title='algorithm',
               title_fontsize=9, bbox_to_anchor=(0.5, 0.005))


# --------------------------------------------------------------------------
def dump(frame, out, what):
    """Write the numbers a figure is drawn from next to the figure itself.

    The bars are the claim; the paper text quotes the numbers behind them
    ("the average efficiencies are in the 0.72 - 0.89 region"). Without this
    those numbers exist only inside this process, so they cannot be checked
    or re-quoted after the data changes.
    """
    path = Path(out).with_suffix('.csv')
    frame.to_csv(path, encoding='utf-8')
    print(f'  table   {path}  ({what})')
    return path


def figure0(d, out):
    frac = (d.groupby('dataset')
             .apply(lambda g: (g.n_active_train.iloc[0] + g.n_active_test.iloc[0]) /
                              (g.n_train.iloc[0] + g.n_test.iloc[0]),
                    include_groups=False))
    step = 0.02
    edges = np.arange(0, np.ceil(frac.max() / step) * step + step, step)
    counts, _ = np.histogram(frac, bins=edges)

    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    ax.bar(edges[:-1] + step / 2, counts, width=step * 0.55,
           color=HIST_COLOUR, zorder=3)
    style(ax, 'Binned fraction_active_class', 'Count')
    ax.set_xticks(edges)
    ax.set_xticklabels([f'{e:g}' for e in edges], rotation=90, fontsize=7.5)
    ax.set_xlim(edges[0] - step * 0.6, edges[-1] + step * 0.6)
    ax.set_ylim(0, counts.max() + 1)
    ax.set_yticks(np.arange(0, counts.max() + 2, 2))
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'{out}  ({len(frac)} datasets, median active fraction {frac.median():.3f})')
    # Table 1 of the paper: per-dataset class counts and the active fraction
    first = d.drop_duplicates('dataset').set_index('dataset')
    tbl = pd.DataFrame({
        'group': first.group,
        'n_active_class': first.n_active_train + first.n_active_test,
        'n_inactive_class': ((first.n_train - first.n_active_train) +
                             (first.n_test - first.n_active_test)),
        'fraction_active_class': frac.round(4),
    }).sort_values(['group', 'fraction_active_class'])
    dump(tbl, out, 'Table 1: dataset composition')


def figure1(d, out):
    """mean(tot_rank): rank per dataset, valid models first then efficiency."""
    base_ds = set(d[d.features == 'rdkit'].dataset.unique())
    sub = d[d.dataset.isin(base_ds)]
    piv_ok = sub.pivot_table(index='dataset', columns='model', values='ok')
    piv_eff = sub.pivot_table(index='dataset', columns='model', values='eff')
    score = (piv_ok.astype(float) + piv_eff)      # valid (1) dominates eff (<1)
    # ranking needs a complete grid: drop incomplete DATASETS, not models
    score = score.dropna(axis=0, how='any').dropna(axis=1, how='all')
    mr = score.rank(axis=1, ascending=False).mean()

    names = sorted(mr.index)                       # alphabetical, as in the draft
    values = [mr[n] for n in names]
    algos = sub.drop_duplicates('model').set_index('model').algo
    base_v = mr[BASE]
    # 28 of 55 models beat the baseline here, so colouring those green would
    # swamp the classifier colours. Keep the algorithm encoding and mark the
    # baseline with a dashed line instead: anything below it is better.
    colours = [RANK_COLOUR['better'] if n == BASE else RANK_COLOUR[algos[n]]
               for n in names]

    fig, ax = plt.subplots(figsize=(10.6, 7.8))
    bars(ax, names, values, colours)
    style(ax, 'features', 'mean(tot_rank)')
    ax.set_ylim(0, max(values) * 1.08)
    ax.axhline(base_v, color=RANK_COLOUR['better'], linestyle='--',
               linewidth=1.3, zorder=4)
    ax.annotate(f'baseline {base_v:.1f} - bars below this line are better',
                xy=(0.995, base_v), xycoords=('axes fraction', 'data'),
                xytext=(0, 4), textcoords='offset points',
                ha='right', va='bottom', fontsize=8,
                color=RANK_COLOUR['better'], fontweight='bold')
    legend(fig, [('nonconf (baseline)', RANK_COLOUR['better']),
                 ('lr', RANK_COLOUR['lr']), ('rf', RANK_COLOUR['rf']),
                 ('xgb', RANK_COLOUR['xgb'])])
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'{out}  ({score.shape[1]} models, {score.shape[0]} datasets, '
          f'{int((mr <= base_v).sum()) - 1} better than or equal to the baseline)')
    # the ranks the figure plots, plus which models beat the baseline: the
    # sentence "these three were the only ones to improve on the baseline"
    # is read off this table
    tbl = (pd.DataFrame({'mean_tot_rank': mr.round(3),
                         'algo': [('baseline' if n == BASE else algos[n])
                                  for n in mr.index],
                         'beats_baseline': (mr <= base_v) & (mr.index != BASE),
                         'n_datasets': score.shape[0]})
           .sort_values('mean_tot_rank'))
    tbl.index.name = 'model'
    dump(tbl, out, f'Figure 1 ranks; baseline {BASE} = {base_v:.3f}')
    print(f'  CAPTION: Figure 1. Rank results for the number of valid models at '
          f'confidence level 0.8. Bars below the dashed line are better (lower) than or '
          f'equal to the baseline (0rdkit_nonconf at the very left). {score.shape[1]} models '
          f'ranked over the {score.shape[0]} datasets carrying every model and the baseline.')


def figure2_3(d, out, col, number, note_class):
    sub = d[d.eff_active >= EFF_FLOOR]
    g = sub.groupby('model').agg(value=(col, 'mean'),
                                 n=('dataset', 'nunique'))
    algos = d.drop_duplicates('model').set_index('model').algo
    names = sorted(g.index)
    values = [g.value[n] for n in names]
    colours = [EFF_COLOUR[algos[n]] for n in names]

    fig, ax = plt.subplots(figsize=(10.6, 7.8))
    bars(ax, names, values, colours)
    style(ax, 'features', 'mean(eff1)')
    ax.set_ylim(0, max(values) * 1.10)
    ax.set_yticks(np.arange(0, max(values) * 1.10, 0.1))
    legend(fig, [('0rdkit_nonconf', EFF_COLOUR['baseline']),
                 ('lr', EFF_COLOUR['lr']), ('rf', EFF_COLOUR['rf']),
                 ('xgb', EFF_COLOUR['xgb'])])
    fig.suptitle(f'Figure {number}.  Average CP efficiency for the {note_class} class at '
                 f'confidence level 0.8 for models with individual\nCP efficiency >= '
                 f'{EFF_FLOOR:.1f} for the active class. GVFA models span '
                 f'{int(g.n.drop(BASE, errors="ignore").max())} datasets; the baseline '
                 f'0rdkit_nonconf only {int(g.n.get(BASE, 0))}.',
                 fontsize=9.5, y=0.02, va='bottom')
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    top = g.value.idxmax()
    print(f'{out}  (best: {top} = {g.value.max():.3f})')
    # per-model means and dataset counts: the "0.72 - 0.89 region" sentences
    # quote this table, and n_datasets is what makes the unequal coverage
    # between the GVFA models and the baseline visible
    tbl = pd.DataFrame({'mean_eff': g.value.round(4), 'n_datasets': g.n,
                        'algo': [algos[n] for n in g.index]})
    tbl.index.name = 'model'
    dump(tbl.sort_values('mean_eff', ascending=False), out,
         f'Figure {number}: mean efficiency, {note_class} class')
    print(f'  CAPTION: Figure {number}. Average CP efficiency for the {note_class} class '
          f'at confidence level 0.8 for models with individual CP efficiency >= '
          f'{EFF_FLOOR:.1f} for the active class. GVFA models span '
          f'{int(g.n.drop(BASE, errors="ignore").max())} datasets; the baseline '
          f'0rdkit_nonconf only {int(g.n.get(BASE, 0))}.')


# --------------------------------------------------------------------------
SUMMARY_COLS = ['eff', 'eff_active', 'eff_inactive', 'err_active',
                'err_inactive', 'both_rate', 'empty_rate', 'singleton_acc',
                'acc', 'bal_acc', 'sens', 'spec', 'auc', 'mcc', 'f1_active',
                'runtime_s']


# the hyperparameters each classifier's Optuna search varies
# (Run_other_classifier_tuning.py: rf_search_params, lr_search_params,
# src/pipeline.py: xgb_space)
SEARCH_PARAMS = {
    'rf': ['n_estimators', 'max_depth', 'min_samples_split',
           'min_samples_leaf', 'max_features', 'bootstrap'],
    'lr': ['C', 'penalty', 'tol', 'fit_intercept'],
    'xgb': ['learning_rate', 'max_depth', 'min_child_weight', 'subsample',
            'colsample_bynode', 'reg_lambda', 'reg_alpha', 'gamma'],
}


def hyperparameter_table(d_all, out):
    """What the tuning chose, per model, summarised over datasets.

    Methods has to say how the baselines' hyperparameters were set. For tuned
    runs the answer differs per dataset, so the paper reports the search
    space plus this: the median and range of each numeric choice, the most
    common value (and how often) of each categorical one.
    """
    if 'clf_params' not in d_all.columns:
        return
    rows = []
    for _, r in d_all.drop_duplicates('run_id').iterrows():
        try:
            p = json.loads(r.clf_params)
        except (TypeError, ValueError):
            continue
        for k in SEARCH_PARAMS.get(r.clf, []):
            if k in p:
                rows.append({'model': r.model, 'clf': r.clf, 'dim': r['dim'],
                             'param': k, 'value': p[k]})
    if not rows:
        return
    h = pd.DataFrame(rows)
    summary = []
    for (model, clf, dim, param), g in h.groupby(['model', 'clf', 'dim', 'param']):
        v = g.value.tolist()
        numeric = all(isinstance(x, (int, float)) and not isinstance(x, bool)
                      for x in v)
        s = {'model': model, 'clf': clf, 'dim': dim, 'param': param,
             'n_runs': len(v)}
        if numeric:
            s.update(median=float(np.median(v)), min=min(v), max=max(v))
        else:
            vc = pd.Series([str(x) for x in v]).value_counts()
            s.update(most_common=vc.index[0], share=round(vc.iloc[0] / len(v), 3))
        summary.append(s)
    t = pd.DataFrame(summary)
    t.to_csv(out / 'tuned_hyperparameters.csv', index=False, encoding='utf-8')
    print(f'  table   {out / "tuned_hyperparameters.csv"}  (what tuning chose, '
          f'{t.model.nunique()} models)')


def tables(d_all, out, eps):
    """The results tables, at every confidence level the runs carry."""
    have = [c for c in SUMMARY_COLS if c in d_all.columns]
    keys = ['model', 'algo', 'features', 'dim', 'clf', 'conf']
    agg = {'n_datasets': ('dataset', 'nunique')}
    if 'ok' in d_all.columns:
        agg['n_valid'] = ('ok', 'sum')
    agg.update({f'mean_{c}': (c, 'mean') for c in have})
    s = d_all.groupby(keys, dropna=False).agg(**agg).reset_index()
    if 'n_valid' in s.columns:
        s.insert(s.columns.get_loc('n_valid') + 1, 'frac_valid',
                 (s.n_valid / s.n_datasets).round(4))
    s = s.sort_values(['conf', 'model']).round(4)
    s.to_csv(out / 'summary_by_model.csv', index=False, encoding='utf-8')
    print(f'  table   {out / "summary_by_model.csv"}  '
          f'({s.model.nunique()} models x {s.conf.nunique()} confidence levels)')

    if 'ok' in d_all.columns:
        c = d_all[np.isclose(d_all.eps, eps)]
        v = (c.pivot_table(index='model', columns='group', values='ok',
                           aggfunc='sum', fill_value=0)
              .astype(int))
        v['total'] = v.sum(axis=1)
        n = c.groupby('model').dataset.nunique().rename('n_datasets')
        v = v.join(n).sort_values('total', ascending=False)
        v.to_csv(out / 'valid_by_group.csv', encoding='utf-8')
        print(f'  table   {out / "valid_by_group.csv"}  (valid models per '
              f'group at confidence {1 - eps:.2f})')

    cols = (['dataset', 'group', 'model', 'algo', 'features', 'dim', 'clf',
             'conf', 'n_test', 'n_active_test'] + have +
            [c for c in ('n_singleton', 'n_both', 'n_empty', 'ok', 'valid',
                         'p_binom_active', 'p_binom_inactive')
             if c in d_all.columns] + ['run_id'])
    p = (d_all[[c for c in cols if c in d_all.columns]]
         .sort_values(['group', 'dataset', 'model', 'conf']))
    p.to_csv(out / 'per_dataset_results.csv', index=False, encoding='utf-8')
    print(f'  table   {out / "per_dataset_results.csv"}  ({len(p)} rows)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results/all_results_merged.csv')
    ap.add_argument('--outdir', default='figures')
    ap.add_argument('--eps', type=float, default=0.20)
    ap.add_argument('--tuned', action='store_true',
                    help='plot the Optuna-tuned runs instead of the untuned')
    ap.add_argument('--fixed', '--reused', dest='fixed', action='store_true',
                    help='plot the runs that reused one tuned set (mode tuned)')
    ap.add_argument('--no-balance', action='store_true',
                    help='plot the unbalanced runs (default: balanced)')
    ap.add_argument('--features', nargs='+', default=None,
                    choices=['gvfa', 'concat', 'bundle'],
                    help='only these feature sets (default: all)')
    ap.add_argument('--dims', nargs='+', type=int, default=None,
                    help='only these hypervector dimensions (default: all)')
    ap.add_argument('--baseline-untuned', action='store_true',
                    help='with --tuned, compare against the untuned baseline')
    ap.add_argument('--any-objective', action='store_true',
                    help='with --tuned, also accept runs tuned by an older '
                         'objective (for inspecting the pilot only)')
    a = ap.parse_args()

    if a.tuned and a.fixed:
        raise SystemExit('--tuned and --fixed are two different experiments; '
                         'pass only one')
    kw = dict(tuned=a.tuned, fixed=a.fixed, balance=not a.no_balance,
              features=a.features, dims=a.dims,
              base_tuned=False if a.baseline_untuned else None,
              any_objective=a.any_objective)
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    d_all = select(a.results, **kw)
    d = d_all[np.isclose(d_all.eps, a.eps)].copy()
    if d.empty or not (d.features != 'rdkit').any():
        raise SystemExit(
            'no models match that selection' +
            (' -- no run tuned with the current objective yet; run the tuned '
             'batch first' if a.tuned and not a.any_objective else ''))
    print(f'{d.run_id.nunique()} runs, {d.model.nunique()} models, '
          f'{d.dataset.nunique()} datasets, confidence {1-a.eps:.2f}, '
          f'{"tuning" if a.tuned else "tuned" if a.fixed else "untuned"}, '
          f'balance {"on" if kw["balance"] else "off"}\n')

    figure0(d, out / 'figure0_active_fraction.png')
    if (d.features == 'rdkit').any():
        figure1(d, out / 'figure1_ranks.png')
    else:
        print('figure 1 skipped: it ranks against the baseline, and there is '
              'none in this selection')
    figure2_3(d, out / 'figure2_eff_active.png', 'eff_active', 2, 'active')
    figure2_3(d, out / 'figure3_eff_inactive.png', 'eff_inactive', 3, 'inactive')
    tables(d_all, out, a.eps)
    if a.tuned:
        hyperparameter_table(d_all, out)


if __name__ == '__main__':
    main()
