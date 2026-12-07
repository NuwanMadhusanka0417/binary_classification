#!/usr/bin/env python
'''
collect_results.py -- merge every per-run metrics file into one table.

untuned_classifier.py writes one file per run to <root>/metrics/<group>/<run_id>.csv
(4 rows, one per confidence level). This script concatenates them so Figures
1-3 are a groupby over one DataFrame.

Two things beyond plain concatenation:

  * SEVERAL ROOTS. The sweep's output is spread over more than one results
    root (the Gadi download, the Windows batches), so --results-dir takes a
    list and auto-discovers <root>/*/metrics trees under a parent.

  * ENRICHMENT. Runs finished before src/paper_metrics.py existed carry only
    efficiency, the error rates and the strict validity flag. For those, the
    extra paper columns are recomputed from the run's saved p-value file, so
    the whole corpus has the same columns whether it was run before or after.
    Nothing is written back to the per-run files; only this table changes.
    Pass --no-enrich to skip it (much faster, leaves those columns empty).

Usage:
  python collect_results.py                       # -> results/all_results_merged.csv
  python collect_results.py --latest              # newest run per setting only
  python collect_results.py --no-enrich           # skip the p-value backfill
  python collect_results.py --results-dir results/results results/2026_11_18
  python collect_results.py --group ED --out results/ED.csv

--latest keeps, for each `tag` (dataset + all settings, without the time
stamp), only the most recent run. Use it after re-running a setting; leave it
off to keep every repeat (e.g. to look at run-to-run variation).
'''
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.paper_metrics import COLUMNS as PAPER_COLUMNS      # noqa: E402
from src.paper_metrics import from_pval_frame               # noqa: E402


def long_path(p):
    r"""Windows refuses paths over 260 characters unless they carry the \\?\
    prefix: open() raises and exists() quietly returns False, as if the file
    were not there.

    This project is already over the limit. The OneDrive root alone is 100
    characters, and a nested results root plus a full run id reaches 265, so
    some p-value files are invisible to a plain exists() while sitting right
    next to ones that are not. Everything that touches a result file goes
    through here.
    """
    if os.name != 'nt':
        return Path(p)
    s = os.path.abspath(str(p))
    return Path(s if s.startswith('\\\\?\\') else '\\\\?\\' + s)


def metrics_roots(given, group):
    """Every <root>/metrics[/<group>] directory to read from.

    A root may be named directly, or be a parent holding several result roots
    (results/results, results/2026_11_18, ...), which is how this project's
    output actually sits on disk.
    """
    roots = []
    for g in given:
        p = ROOT / g if not Path(g).is_absolute() else Path(g)
        if (p / 'metrics').is_dir():
            roots.append(p / 'metrics')
        else:                                   # treat it as a parent
            roots += sorted(m for m in p.glob('*/metrics') if m.is_dir())
            roots += sorted(m for m in p.glob('*/*/metrics') if m.is_dir())
    if group:
        roots = [r / group for r in roots if (r / group).is_dir()]
    # de-duplicate, keep order
    seen, out = set(), []
    for r in roots:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def pval_path_for(metrics_file):
    """The p-value file beside a metrics file: metrics/<g>/<id>.csv ->
    pvalues/<g>/<id>_p-values.csv."""
    group_dir = metrics_file.parent
    root = group_dir.parent.parent              # strip metrics/<group>
    return (root / 'pvalues' / group_dir.name /
            f'{metrics_file.stem}_p-values.csv')


def enrich(df, pval_of_run, verbose=True):
    """Fill the paper columns for runs that do not have them, from p-values."""
    for c in PAPER_COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA

    todo = [rid for rid, g in df.groupby('run_id', sort=False)
            if g[PAPER_COLUMNS].isna().all(axis=None)]
    if not todo:
        if verbose:
            print('enrich: every run already carries the paper columns')
        return df, 0, 0

    done = skipped = 0
    cache = {}
    for rid in todo:
        f = pval_of_run.get(rid)
        if f is None or not long_path(f).exists():
            skipped += 1
            continue
        try:
            if f not in cache:
                cache[f] = pd.read_csv(long_path(f), sep='\t')
            pv = cache[f]
            rows = df.index[df.run_id == rid]
            for i in rows:
                vals = from_pval_frame(pv, float(df.at[i, 'eps']))
                for k, v in vals.items():
                    df.at[i, k] = v
            done += 1
        except Exception as e:                  # a truncated or odd file
            skipped += 1
            if verbose and skipped <= 5:
                print(f'enrich: skipped {rid}: {type(e).__name__}: {e}')
        cache.clear()                           # one file at a time; stay small
    if verbose:
        print(f'enrich: filled {done} runs from p-values, '
              f'{skipped} could not be filled')
    return df, done, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', nargs='+', default=['results'],
                    help='result root(s), or a parent holding several')
    ap.add_argument('--group', default=None, help='only this group sub-folder')
    ap.add_argument('--latest', action='store_true',
                    help='keep only the newest run of each setting')
    ap.add_argument('--no-enrich', action='store_true',
                    help='skip the p-value backfill of the paper columns')
    ap.add_argument('--out', default=None,
                    help='default: results/all_results_merged.csv')
    args = ap.parse_args()

    roots = metrics_roots(args.results_dir, args.group)
    if not roots:
        raise SystemExit(f'no metrics/ directory under {args.results_dir}')
    print(f'reading {len(roots)} metrics tree(s)')

    files = []
    for r in roots:
        files += sorted(r.rglob('*.csv'))
    if not files:
        raise SystemExit(f'no metrics files under {[str(r) for r in roots]}')

    frames, pval_of_run = [], {}
    for f in files:
        try:
            x = pd.read_csv(long_path(f))
        except Exception as e:
            print(f'  unreadable, skipped: {f} ({type(e).__name__})')
            continue
        frames.append(x)
        if 'run_id' in x.columns and len(x):
            pval_of_run[x['run_id'].iloc[0]] = pval_path_for(f)
    df = pd.concat(frames, ignore_index=True, sort=False)
    n_runs = df['run_id'].nunique()

    # The same run copied into two roots (results/results and the dated Gadi
    # download results/2026_11_18 hold 711 runs in common) would otherwise be
    # counted twice, which doubles its weight in every mean over rows --
    # Figures 2 and 3 average over rows.
    before = len(df)
    df = df.drop_duplicates(['run_id', 'eps'], keep='first')
    if len(df) < before:
        print(f'dropped {before - len(df)} duplicate rows (the same run found '
              f'in more than one root)')

    if args.latest:
        newest = (df.sort_values('started')
                    .drop_duplicates('tag', keep='last')['run_id'])
        df = df[df['run_id'].isin(newest)]

    if not args.no_enrich:
        df, _, _ = enrich(df, pval_of_run)

    # `mode` says which of the three ways chose a run's hyperparameters, but
    # runs that finished before the column existed do not carry it. Left
    # empty, every one of those would read as 'untuned', and the finished
    # per-dataset searches would drop out of the tuned figures without a
    # word. Fill them from what those rows do carry: a search set tuned=True.
    if 'mode' not in df.columns:
        df['mode'] = pd.NA
    missing = df['mode'].isna()
    if missing.any():
        was_tuned = df.loc[missing, 'tuned'].astype(str).str.lower().isin(
            ('true', '1', '1.0'))
        df.loc[missing, 'mode'] = np.where(was_tuned, 'tuning', 'untuned')
        print(f'mode: filled {int(missing.sum())} row(s) that predate the '
              f'column ({df.loc[missing, "mode"].value_counts().to_dict()})')

    out = (Path(args.out) if args.out
           else ROOT / 'results' / 'all_results_merged.csv')
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'{out.name}.{os.getpid()}.tmp')   # two jobs finishing at
    df.to_csv(tmp, index=False)                            # once never leave a
    os.replace(tmp, out)                                   # half-written table

    print(f'{len(files)} files, {n_runs} runs -> {df["run_id"].nunique()} runs '
          f'kept, {len(df)} rows, {len(df.columns)} columns written to {out}')

    # quick overview: valid models at confidence 0.8 (the Figure 1 criterion)
    c8 = df[df['conf'].round(2) == 0.8]
    if len(c8):
        keys = ['features', 'node_features', 'dim', 'clf', 'tuned', 'balance']
        agg = {'runs': ('run_id', 'nunique'), 'valid': ('valid', 'sum'),
               'mean_eff': ('eff', 'mean')}
        if 'ok' in c8.columns and c8['ok'].notna().any():
            agg['binom_valid'] = ('ok', 'sum')
        summary = (c8.groupby(keys, dropna=False).agg(**agg)
                     .sort_values('valid', ascending=False))
        print('\nconfidence 0.80 -- valid models and mean singleton rate:')
        print(summary.to_string())


if __name__ == '__main__':
    main()
