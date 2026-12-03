#!/usr/bin/env python
'''
run_local.py -- run the sweep on one Windows machine, without PBS.

Same work list as nci/make_commands.py (it imports that module's helpers, so
the two cannot drift), but instead of writing command files for nci-parallel
it runs the tasks here.

Three stages, in order:
  1 prepare  RDKit descriptors + the shared cross-conformal split, per dataset
  2 embed    GVFA embeddings, per dataset x node-features x dim
  3 runs     the experiments themselves; read the caches only

Stages 1 and 2 always run one at a time, because they write the shared
caches. Stage 3 only reads them, so with --workers N it runs N tasks at once.

Three modes -- the three ways a run's hyperparameters can be chosen:

  (default)            UNTUNED. untuned_classifier.py with library
                       defaults, the same for every dataset.
  --fixed-params FILE  FIXED. untuned_classifier.py with one set of
                       hyperparameters supplied for all datasets: "tune once,
                       apply everywhere". Make the file with
                       export_tuned_params.py. Costs about as much as untuned.
  --tune-trials N      TUNED. tuning_classifier.py: N Optuna trials per
                       dataset, every classifier selected by the same
                       conformal objective. Far the most expensive.

Each mode writes to its own results root and carries its own run tag
(nothing / _fixed / _tune<N>), so the three never collide and can be
compared against each other afterwards.

Finished work is skipped (a run is finished when its metrics CSV exists), so
stopping with Ctrl-C and starting again continues where it left off. In tuned
mode only the tuned results root is searched for finished runs: the earlier
pilot runs used the old tuning objective and must not count as done.

Examples (from the project root):

  # see what is missing, run nothing
  python run_local.py --groups ED HTSFP10 --node-features 18 --balance 1 \\
      --dims 100 500 1000 --dry-run

  # tuned concat, nf18, dims 100/500/1000, all three classifiers + baseline
  python run_local.py --groups ED tox21 HTSFP10 --only-known --tune-trials 50 \\
      --features concat --node-features 18 --balance 1 --dims 100 500 1000

  # the same grid with one fixed tuned parameter set, reused everywhere
  python export_tuned_params.py
  python run_local.py --groups ED tox21 HTSFP10 --only-known \\
      --fixed-params params/tuned_params.json \\
      --features concat --node-features 18 --balance 0 --dims 100 500 1000

  # the same, LR only, 12 single-threaded tasks at once (liblinear does not
  # use more than one core, so run several)
  python run_local.py ... --clfs lr --workers 12 --n-jobs 1
'''
import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'nci'))

from src.result_naming import short_dataset_name, run_tag          # noqa: E402
from make_commands import (GROUP_FOLDERS, dataset_pairs,           # noqa: E402
                           embedded, finished, prepared)
from src.result_naming import MODES                                # noqa: E402

# one entry point per way of choosing hyperparameters; --mode / --tune-trials
# / --fixed-params pick between them. Stages 1 and 2 only build caches, so
# they always go through the untuned one.
MODE_SCRIPT = {'untuned': 'untuned_classifier.py',   # defaults
               'tuned': 'tuned_classifier.py',       # reuse a set
               'tuning': 'tuning_classifier.py'}     # search per dataset


def known_datasets(results_parent):
    """Short names of the datasets already present in the merged results."""
    merged = results_parent / 'all_results_merged.csv'
    if not merged.exists():
        return None
    import pandas as pd
    return set(pd.read_csv(merged, usecols=['dataset']).dataset.unique())


def discover_done_roots(results_parent):
    """Every directory under results/ that holds a metrics/<group>/ tree.

    The sweep's output is spread over several roots (the Gadi download, the
    Windows batches), so "already finished" has to be judged against all of
    them, not just the one new runs are written to.
    """
    roots = []
    for m in sorted(results_parent.glob('*/metrics')):
        roots.append(m.parent)
    for m in sorted(results_parent.glob('*/*/metrics')):
        roots.append(m.parent)
    return roots


def build_worklist(args, done_roots, cache_dir):
    """(stage, label, extra_args, train, test, group) for everything missing."""
    keep = None
    if args.only_known:
        keep = known_datasets(ROOT / 'results')
        if keep is None:
            print('no all_results_merged.csv -- --only-known ignored')

    tuned = args.tune_trials > 0
    fixed = bool(args.fixed_params)
    base_clfs = args.baseline_clfs or (['rf'] if tuned or fixed else args.clfs)
    work, n_total, n_done = [], 0, 0
    for group in args.groups:
        for tr, te in dataset_pairs(group, GROUP_FOLDERS[group]):
            ds = short_dataset_name(tr)
            if keep is not None and ds not in keep:
                continue

            if 1 in args.stages and not prepared(cache_dir, tr.name, args.seed):
                work.append((1, f'{ds} prepare', ['--features', 'rdkit',
                                                  '--prepare-only'],
                             tr, te, group))

            if 2 in args.stages and not args.baseline_only:
                for nf, dim in itertools.product(args.node_features, args.dims):
                    if embedded(cache_dir, tr.name, nf, dim):
                        continue
                    work.append((2, f'{ds} embed nf{nf} dim{dim}',
                                 ['--features', 'gvfa', '--node-features', str(nf),
                                  '--dim', str(dim), '--prepare-only'],
                                 tr, te, group))

            if 3 not in args.stages:
                continue
            grid = [] if args.baseline_only else [
                ((f, nf, d), clf) for f in args.features
                for nf in args.node_features for d in args.dims
                for clf in args.clfs]
            if args.rdkit:
                grid += [(('rdkit', 7, 0), clf) for clf in base_clfs]
            for ((feat, nf, dim), clf), bal in itertools.product(
                    grid, args.balance):
                trials = args.tune_trials if tuned else 0
                tag = run_tag(ds, feat, nf, dim, clf, bool(bal), trials,
                              args.seed, args.folds, mode=args.mode)
                n_total += 1
                if any(finished(r, group, tag) for r in done_roots):
                    n_done += 1
                    continue
                extra = ['--features', feat, '--clf', clf]
                if feat != 'rdkit':
                    extra += ['--node-features', str(nf), '--dim', str(dim)]
                if bal:
                    extra += ['--balance']
                if tuned:
                    extra += ['--trials', str(trials)]
                if fixed:
                    extra += ['--clf-params', args.fixed_params]
                work.append((3, tag, extra, tr, te, group))

    # stage order first, then by size inside a stage. Sequentially, cheapest
    # first: a small dataset finishes early and gives a real timing figure.
    # In parallel, largest first, so the run does not end on one straggler.
    def size(item):
        stage, label, extra, tr, te, group = item
        dim = int(extra[extra.index('--dim') + 1]) if '--dim' in extra else 100
        return tr.stat().st_size * max(dim, 100)

    if args.workers > 1:
        work.sort(key=lambda w: (w[0], -size(w) if w[0] == 3 else size(w)))
    else:
        work.sort(key=lambda w: (w[0], size(w)))
    return work, n_total, n_done


def command(args, stage, extra, tr, te, group):
    # stages 1-2 build the shared caches: no classifier runs, so the untuned
    # entry point does them whichever mode this invocation is in
    script = MODE_SCRIPT['untuned' if stage < 3 else args.mode]
    return [args.python, str(ROOT / script),
            '-i', str(tr), '-p', str(te), '--group', group,
            '--seed', str(args.seed), '--folds', str(args.folds),
            '--n-jobs', str(args.n_jobs),
            '--cache-dir', args.cache_dir,
            '--results-dir', args.results_dir] + extra


def run_one(args, task, log_root):
    stage, label, extra, tr, te, group = task
    (log_root / group).mkdir(parents=True, exist_ok=True)
    log = log_root / group / f'{label.replace(" ", "_")}.log'
    env = dict(os.environ)
    # stop numpy / torch from each grabbing every core when several tasks run
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        env[v] = str(args.n_jobs)
    t0 = time.time()
    with open(log, 'w', encoding='utf-8') as fh:
        p = subprocess.run(command(args, stage, extra, tr, te, group),
                           stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT),
                           env=env)
    return task, p.returncode, time.time() - t0, log


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    ap.add_argument('--groups', nargs='+', default=['ED', 'tox21', 'HTSFP10'],
                    choices=list(GROUP_FOLDERS))
    ap.add_argument('--features', nargs='+', default=['gvfa', 'concat', 'bundle'],
                    choices=['gvfa', 'concat', 'bundle'])
    ap.add_argument('--dims', nargs='+', type=int,
                    default=[100, 500, 1000, 2000, 5000, 10000])
    ap.add_argument('--node-features', nargs='+', type=int, default=[18],
                    choices=[7, 18])
    ap.add_argument('--clfs', nargs='+', default=['xgb', 'rf', 'lr'],
                    choices=['xgb', 'rf', 'lr'])
    ap.add_argument('--balance', nargs='+', type=int, default=[1],
                    choices=[0, 1])
    ap.add_argument('--stages', nargs='+', type=int, default=[1, 2, 3],
                    choices=[1, 2, 3])
    ap.add_argument('--rdkit', type=int, default=1,
                    help='1 = also run the rdkit-only baseline')
    ap.add_argument('--baseline-clfs', nargs='+', default=None,
                    choices=['xgb', 'rf', 'lr'],
                    help='classifiers for the rdkit baseline (default: rf in '
                         'tuned mode, as Methods defines it; every --clfs '
                         'classifier otherwise)')
    ap.add_argument('--baseline-only', action='store_true',
                    help='the rdkit baseline and its prepare step, nothing else')
    ap.add_argument('--mode', choices=MODES, default=None,
                    help='which of the three ways to choose hyperparameters: '
                         'untuned (defaults), tuned (reuse a set, needs '
                         '--fixed-params), tuning (search, uses --tune-trials). '
                         'Inferred from those two flags if not given.')
    ap.add_argument('--tune-trials', type=int, default=0,
                    help='tuning mode: Optuna trials per run (default 50 when '
                         '--mode tuning is given without it)')
    ap.add_argument('--fixed-params', default=None, metavar='JSON_FILE',
                    help='tuned mode: the hyperparameter set to reuse for '
                         'every dataset, from export_tuned_params.py')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--folds', type=int, default=10)
    ap.add_argument('--n-jobs', type=int, default=0,
                    help='cores per task; 0 = all but two, divided by --workers')
    ap.add_argument('--workers', type=int, default=1,
                    help='stage-3 tasks run at once (stages 1-2 stay serial)')
    ap.add_argument('--results-dir', default=None,
                    help='where NEW runs write; default is one root per '
                         'mode: results/results, results/results_tuned, '
                         'results/results_tuning')
    ap.add_argument('--done-roots', nargs='*', default=None,
                    help='roots to search for already-finished runs; default: '
                         'every results/*/metrics tree, or only the results '
                         'dir in tuned mode')
    ap.add_argument('--only-known', action='store_true',
                    help='skip datasets that are not already in '
                         'results/all_results_merged.csv (keeps the paper at '
                         'its 37 datasets)')
    ap.add_argument('--cache-dir', default='cache')
    ap.add_argument('--log-dir', default='logs')
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--limit', type=int, default=0,
                    help='run at most N tasks this session; 0 = no limit')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--keep-going', action='store_true',
                    help='carry on after a task fails instead of stopping')
    args = ap.parse_args()

    # --mode is the switch; the two flags imply it when it is left out, so
    # older commands keep working
    if args.mode is None:
        args.mode = ('tuning' if args.tune_trials > 0 else
                     'tuned' if args.fixed_params else 'untuned')
    if args.mode == 'tuning' and args.tune_trials <= 0:
        args.tune_trials = 50
    if args.mode != 'tuning' and args.tune_trials > 0:
        raise SystemExit(f'--tune-trials only applies to --mode tuning, '
                         f'not --mode {args.mode}')
    if args.mode == 'tuned' and not args.fixed_params:
        raise SystemExit('--mode tuned reuses an existing hyperparameter set: '
                         'pass --fixed-params <file> (make it with '
                         'export_tuned_params.py)')
    if args.mode != 'tuned' and args.fixed_params:
        raise SystemExit(f'--fixed-params only applies to --mode tuned, '
                         f'not --mode {args.mode}')
    tuned = args.mode == 'tuning'
    fixed = args.mode == 'tuned'
    if fixed:
        p = ROOT / args.fixed_params
        if not (p.exists() or Path(args.fixed_params).exists()):
            raise SystemExit(f'--fixed-params file not found: '
                             f'{args.fixed_params}. Make it with '
                             f'export_tuned_params.py')
        # validate once here, so a bad file fails now and not 300 runs in
        from src.hyperparams import load_fixed_params
        for c in args.clfs:
            load_fixed_params(args.fixed_params, c, warn=lambda *_: None)
    if args.results_dir is None:
        # one root per mode, so a mode's finished work is unambiguous
        args.results_dir = {'untuned': 'results/results',
                            'tuned': 'results/results_tuned',
                            'tuning': 'results/results_tuning'}[args.mode]
    args.workers = max(1, args.workers)
    if args.n_jobs <= 0:
        args.n_jobs = max(1, ((os.cpu_count() or 2) - 2) // args.workers)
    args.stages = sorted(set(args.stages))
    if args.baseline_only:
        args.rdkit = 1

    results_dir = ROOT / args.results_dir
    cache_dir = ROOT / args.cache_dir
    for d in (cache_dir, ROOT / 'splits', ROOT / args.log_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.done_roots is not None:
        done_roots = [ROOT / r for r in args.done_roots]
    elif tuned or fixed:
        # only this mode's own root counts as finished work: an untuned run
        # elsewhere is a different experiment, not this one already done
        done_roots = []
    else:
        done_roots = discover_done_roots(ROOT / 'results')
    if results_dir not in done_roots:
        done_roots.append(results_dir)

    work, n_total, n_done = build_worklist(args, done_roots, cache_dir)
    by_stage = {s: sum(1 for w in work if w[0] == s) for s in (1, 2, 3)}
    mode_text = ('tuning: %d Optuna trials per run' % args.tune_trials if tuned
                 else 'tuned: reusing %s' % args.fixed_params if fixed
                 else 'untuned: library defaults')
    print(f'mode           : {mode_text}')
    print(f'writing to     : {args.results_dir}')
    print(f'skip-test roots: {len(done_roots)} '
          f'({", ".join(r.name for r in done_roots[:4])}'
          f'{" ..." if len(done_roots) > 4 else ""})')
    print(f'parallel       : {args.workers} stage-3 task(s) x {args.n_jobs} '
          f'core(s) each')
    print(f'experiments    : {n_total} in this grid, {n_done} already finished')
    print(f'tasks to run   : {len(work)}  '
          f'(prepare {by_stage[1]}, embed {by_stage[2]}, runs {by_stage[3]})')
    if args.limit:
        work = work[:args.limit]
        print(f'limited to     : {len(work)} this session')
    if not work:
        print('nothing to do')
        return 0

    if args.dry_run:
        print('\n-- dry run, first 40 tasks in the order they would run --')
        for stage, label, extra, tr, te, group in work[:40]:
            print(f'  [{stage}] {group:8s} {label}')
        if len(work) > 40:
            print(f'  ... and {len(work) - 40} more')
        stage, label, extra, tr, te, group = work[-1]
        print('\nexample command:\n  ' + ' '.join(
            command(args, stage, extra, tr, te, group)))
        return 0

    log_root = ROOT / args.log_dir
    t_start = time.time()
    failed, n_ok = [], 0

    def report(i, n, task, rc, took, log):
        nonlocal n_ok
        stage, label = task[0], task[1]
        done = time.time() - t_start
        eta = done / i * (n - i)
        if rc == 0:
            n_ok += 1
            print(f'[{i}/{n}] ok   {took:8.1f}s  stage {stage}  {task[5]}  '
                  f'{label}   elapsed {timedelta(seconds=int(done))}  '
                  f'eta {timedelta(seconds=int(eta))}', flush=True)
        else:
            failed.append((label, log))
            print(f'[{i}/{n}] FAIL {took:8.1f}s  stage {stage}  {task[5]}  '
                  f'{label}  exit {rc}  see {log}', flush=True)

    serial = [w for w in work if w[0] < 3 or args.workers == 1]
    parallel = [w for w in work if w[0] == 3 and args.workers > 1]
    n = len(work)
    i = 0
    stop = False
    for task in serial:
        i += 1
        print(f'[{i}/{n}] start stage {task[0]}  {task[5]}  {task[1]}',
              flush=True)
        _, rc, took, log = run_one(args, task, log_root)
        report(i, n, task, rc, took, log)
        if rc and not args.keep_going:
            stop = True
            break

    if parallel and not stop:
        # a stage-3 task whose caches are still missing would build them
        # itself, and two of those at once race on the same file
        ready = []
        for task in parallel:
            tr = task[3]
            extra = task[2]
            ok = prepared(cache_dir, tr.name, args.seed)
            if ok and '--dim' in extra:
                nf = int(extra[extra.index('--node-features') + 1])
                dim = int(extra[extra.index('--dim') + 1])
                ok = embedded(cache_dir, tr.name, nf, dim)
            if ok:
                ready.append(task)
            else:
                print(f'  not run, caches missing: {task[5]} {task[1]}')
        print(f'\nstage 3: {len(ready)} tasks, {args.workers} at a time',
              flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_one, args, t, log_root) for t in ready]
            for f in as_completed(futs):
                i += 1
                task, rc, took, log = f.result()
                report(i, n, task, rc, took, log)

    print(f'\nfinished {n_ok} of {n} tasks in '
          f'{timedelta(seconds=int(time.time() - t_start))}')
    if failed:
        print(f'{len(failed)} failed:')
        for label, log in failed[:20]:
            print(f'  {label}  ->  {log}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
