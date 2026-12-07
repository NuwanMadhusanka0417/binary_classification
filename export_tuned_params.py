#!/usr/bin/env python
'''
export_tuned_params.py -- turn finished searches into one reusable
hyperparameter file, for the "tune once, apply everywhere" path.

`tuning_classifier.py` picks a different model for every dataset, so there is
no single tuned classifier to carry over. This script reduces those choices to
one value per hyperparameter:

  numeric      the median across runs
  categorical  the most frequently chosen value

so the exported set reflects what the search generally preferred rather than
whatever one arbitrary dataset happened to get. It also prints the spread of
each choice, so you can see how much the datasets disagreed before trusting a
single value.

Feed the result to `tuned_classifier.py --clf-params` (or
`run_local.py --mode tuned --fixed-params`); those runs are tagged `_tuned`.

Only runs made with the current tuning objective count, so results from the
superseded objective cannot leak in. Runs are pooled across dimensions by
default; --per-dim writes one file per dimension instead, which is the better
choice when the chosen values shift with dimension (the printed spread tells
you whether they do).

Usage:
  python export_tuned_params.py
  python export_tuned_params.py --features concat --dims 100 500 1000
  python export_tuned_params.py --per-dim --out-dir params
  python export_tuned_params.py --dataset AID_743077   # one dataset's own
'''
import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.paper_metrics import OBJECTIVE_NAME                   # noqa: E402
from src.hyperparams import FIXED_ALLOWED                      # noqa: E402


def load_runs(tuned_root, features, dims, dataset, any_objective):
    """Every finished search under `tuned_root` matching the filters."""
    runs = []
    for f in sorted(glob.glob(str(ROOT / tuned_root / 'configs' / '*' / '*.json'))):
        try:
            with open(f, encoding='utf-8') as fh:
                c = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        a, t = c.get('args', {}), c.get('tuning') or {}
        best = t.get('best_params')
        if not best:                            # not a search: untuned or reused
            continue
        if not any_objective and t.get('objective') != OBJECTIVE_NAME:
            continue
        if features and a.get('features') not in features:
            continue
        if dims and a.get('features') != 'rdkit' and a.get('dim') not in dims:
            continue
        if dataset and c.get('dataset') != dataset:
            continue
        runs.append(dict(dataset=c.get('dataset'), clf=a.get('clf'),
                         features=a.get('features'), dim=a.get('dim'),
                         best=best, value=t.get('best_value')))
    return runs


def reduce_params(runs, clf):
    """One representative value per hyperparameter, plus its spread."""
    allowed = FIXED_ALLOWED[clf]
    chosen, spread = {}, {}
    for k in sorted({k for r in runs for k in r['best']}):
        if k not in allowed:            # a protocol setting; never exported
            continue
        vals = [r['best'][k] for r in runs if k in r['best']]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool)
                      for v in vals)
        if numeric:
            med = float(np.median(vals))
            if all(float(v).is_integer() for v in vals):   # keep ints integral
                med = int(round(med))
            chosen[k] = med
            spread[k] = (f'median {med}, range {min(vals)}..{max(vals)}, '
                         f'n={len(vals)}')
        else:
            cnt = Counter(json.dumps(v) for v in vals).most_common()
            chosen[k] = json.loads(cnt[0][0])
            spread[k] = ('%s in %d/%d runs; also %s'
                         % (cnt[0][0], cnt[0][1], len(vals),
                            ', '.join(f'{a}x{n}' for a, n in cnt[1:]) or 'none'))
    return chosen, spread


def write_file(runs, path, note):
    out = {'_note': note,
           '_objective': OBJECTIVE_NAME,
           '_source_runs': len(runs),
           '_dims': sorted({r['dim'] for r in runs if r['dim'] is not None}),
           '_datasets': sorted({r['dataset'] for r in runs})}
    for clf in ('rf', 'xgb', 'lr'):
        sub = [r for r in runs if r['clf'] == clf]
        if not sub:
            continue
        chosen, spread = reduce_params(sub, clf)
        if not chosen:
            continue
        out[clf] = chosen
        print(f'\n  {clf}  ({len(sub)} runs, '
              f'{len({r["dataset"] for r in sub})} datasets)')
        for k in sorted(chosen):
            print(f'    {k:22s} {str(chosen[k]):<12} [{spread[k]}]')
    if not any(c in out for c in ('rf', 'xgb', 'lr')):
        print('  nothing usable for any classifier')
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(f'\nwrote {path}')
    return True


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    ap.add_argument('--tuned-root', default='results/results_tuning',
                    help='where the per-dataset searches wrote their configs')
    ap.add_argument('--features', nargs='*', default=['concat'],
                    help='feature sets to take searches from (default: '
                         'concat); pass none for all')
    ap.add_argument('--dims', nargs='*', type=int, default=None,
                    help='only searches at these dimensions')
    ap.add_argument('--dataset', default=None,
                    help="use one dataset's own tuned values verbatim")
    ap.add_argument('--per-dim', action='store_true',
                    help='one file per dimension instead of pooling')
    ap.add_argument('--any-objective', action='store_true',
                    help='also use searches made with the superseded objective')
    ap.add_argument('--out', default='params/tuned_params.json')
    ap.add_argument('--out-dir', default='params',
                    help='where --per-dim writes its files')
    a = ap.parse_args()

    runs = load_runs(a.tuned_root, a.features, a.dims, a.dataset,
                     a.any_objective)
    if not runs:
        raise SystemExit(
            f'no finished searches under {a.tuned_root} matching that filter'
            + ('' if a.any_objective else
               ' (only the current tuning objective counts; --any-objective '
               'to include older ones)'))
    print(f'{len(runs)} search(es), '
          f'{len({r["dataset"] for r in runs})} dataset(s), '
          f'dims {sorted({r["dim"] for r in runs})}')

    if a.per_dim:
        for d in sorted({r['dim'] for r in runs}):
            sub = [r for r in runs if r['dim'] == d]
            print(f'\n=== dim {d} ===')
            write_file(sub, ROOT / a.out_dir / f'tuned_params_dim{d}.json',
                       f'median/modal tuned hyperparameters, dim {d}, '
                       f'{len(sub)} searches')
    else:
        note = ('median/modal tuned hyperparameters pooled over dims '
                f'{sorted({r["dim"] for r in runs})}, {len(runs)} searches')
        if a.dataset:
            note = f"{a.dataset}'s own tuned hyperparameters"
        write_file(runs, ROOT / a.out, note)
    print('\nuse with:  --clf-params <that file>   (runs are tagged _tuned)')


if __name__ == '__main__':
    main()
