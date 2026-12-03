#!/usr/bin/env python
'''
compare_tuned.py -- tuned vs untuned, matched run for run.

For every tuned run in results/results_tuned (Optuna, current objective) it
finds the untuned run with the same dataset, feature set, dimension,
classifier and balancing, and compares them at one confidence level. Only
pairs where both exist are compared, so every row is like for like.

Writes results/tuned_vs_untuned.csv (one row per classifier x dimension, plus
an all-dimensions row per classifier) and prints it.

Usage:
  python compare_tuned.py                 # confidence 0.80
  python compare_tuned.py --eps 0.10      # confidence 0.90
'''
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METRICS = ['eff', 'eff_active', 'eff_inactive', 'err_active', 'err_inactive',
           'bal_acc', 'auc', 'runtime_s']
NAMES = {'rf': 'Random Forest', 'xgb': 'XGBoost', 'lr': 'Logistic Regression'}


def as_bool(s):
    return s.map(lambda v: str(v).strip().lower() in ('true', '1', '1.0'))


def wilcoxon_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 6 or np.allclose(a, b):
        return np.nan
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eps', type=float, default=0.20)
    ap.add_argument('--merged', default='results/all_results_merged.csv')
    ap.add_argument('--tuned-root', default='results/results_tuning',
                    help='runs to compare against untuned; default is the '
                         'per-dataset searches (mode tuning). Pass '
                         'results/results_tuned for the reused-set runs.')
    ap.add_argument('--out', default='results/tuned_vs_untuned.csv')
    a = ap.parse_args()

    # tuned: read the per-run files directly, so this works before re-merging
    frames = [pd.read_csv(f) for f in
              glob.glob(str(ROOT / a.tuned_root / 'metrics' / '*' / '*.csv'))]
    if not frames:
        raise SystemExit(f'no tuned runs under {a.tuned_root}')
    t = pd.concat(frames, ignore_index=True)
    if 'objective' in t.columns:
        t = t[t.objective.notna()]
    t = t[np.isclose(t.eps, a.eps)]
    t['balance'] = as_bool(t.balance)
    t = t.sort_values('started').drop_duplicates('tag', keep='last')

    # untuned: the merged table, newest run per setting
    u = pd.read_csv(ROOT / a.merged, low_memory=False)
    u = u.drop_duplicates(['run_id', 'eps'])
    u = u[np.isclose(u.eps, a.eps)]
    u['tuned'] = as_bool(u.tuned)
    u['balance'] = as_bool(u.balance)
    u = u[~u.tuned].sort_values('started').drop_duplicates('tag', keep='last')
    for d in (t, u):
        d['ok'] = as_bool(d['ok']) if 'ok' in d.columns else np.nan
        d['dim'] = d['dim'].fillna(0).astype(int)
        d['node_features'] = d['node_features'].fillna(0).astype(int)

    # node_features matters: untuned concat exists at both 7 and 18
    key = ['dataset', 'features', 'node_features', 'dim', 'clf', 'balance']
    keep = key + ['group'] + [c for c in METRICS + ['ok'] if c in u.columns]
    j = t[[c for c in keep if c in t.columns]].merge(
        u[[c for c in keep if c in u.columns]], on=key, suffixes=('_t', '_u'))
    if 'group_t' in j.columns:
        j['group'] = j['group_t']
    print(f'tuned runs: {len(t)}   matched to an untuned twin: {len(j)}   '
          f'confidence {1 - a.eps:.2f}\n')
    if j.empty:
        raise SystemExit('no tuned run has an untuned twin yet')

    j['model'] = np.where(j.features == 'rdkit', 'rdkit baseline',
                          'concat dim ' + j['dim'].astype(str))
    rows = []

    def summarise(g, clf, model):
        r = {'classifier': NAMES.get(clf, clf), 'model': model,
             'pairs': len(g), 'datasets': g.dataset.nunique(),
             'groups': ', '.join(sorted(g.group.dropna().unique()))}
        for m in METRICS:
            if f'{m}_t' in g.columns and f'{m}_u' in g.columns:
                r[f'{m}_untuned'] = g[f'{m}_u'].mean()
                r[f'{m}_tuned'] = g[f'{m}_t'].mean()
                if m != 'runtime_s':
                    r[f'{m}_change'] = (g[f'{m}_t'] - g[f'{m}_u']).mean()
        r['eff_p'] = wilcoxon_p(g.eff_t, g.eff_u)
        r['eff_better_worse_same'] = '%d / %d / %d' % (
            (g.eff_t > g.eff_u + 1e-9).sum(), (g.eff_t < g.eff_u - 1e-9).sum(),
            (np.isclose(g.eff_t, g.eff_u)).sum())
        r['valid_untuned'] = int(g.ok_u.sum())
        r['valid_tuned'] = int(g.ok_t.sum())
        r['runtime_ratio'] = (g.runtime_s_t / g.runtime_s_u).median()
        rows.append(r)

    for clf in ['rf', 'xgb', 'lr']:
        c = j[j.clf == clf]
        if c.empty:
            continue
        for model, g in c.groupby('model', sort=True):
            summarise(g, clf, model)
        conc = c[c.features == 'concat']
        if conc['dim'].nunique() > 1:
            summarise(conc, clf, 'concat, all dims')

    out = pd.DataFrame(rows)
    path = ROOT / a.out
    out.round(4).to_csv(path, index=False, encoding='utf-8')
    show = ['classifier', 'model', 'pairs', 'eff_untuned', 'eff_tuned',
            'eff_change', 'eff_p', 'eff_better_worse_same',
            'eff_active_change', 'eff_inactive_change',
            'valid_untuned', 'valid_tuned', 'bal_acc_change', 'auc_change',
            'runtime_ratio']
    pd.set_option('display.width', 250)
    print(out[[c for c in show if c in out.columns]].round(4).to_string(index=False))
    print(f'\nfull table: {path}')


if __name__ == '__main__':
    main()
