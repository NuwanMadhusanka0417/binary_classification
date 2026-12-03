#!/usr/bin/env python
'''
tuned_classifier.py -- one conformal run with hyperparameters that were
tuned earlier and are now reused unchanged.

The second of three ways to choose hyperparameters:

    untuned_classifier.py   defaults, identical for every dataset
    tuned_classifier.py     one fixed set reused for every dataset   <- this one
    tuning_classifier.py    an Optuna search per dataset

No search happens here, so a run costs about what an untuned run costs. This
is the "tune once, apply everywhere" protocol: the hyperparameters come from
a JSON file, the same values for every dataset, which is reportable as
"optimised on <...> and held fixed across all datasets".

Make the file from finished searches:

    python export_tuned_params.py            -> params/tuned_params.json

It may hold one flat dict, or one keyed by classifier
({"rf": {...}, "lr": {...}, "xgb": {...}}) so a single file drives all three.
Protocol settings (n_jobs, random_state, class_weight, scale_pos_weight) are
ignored if present: they are what makes runs comparable, not hyperparameters.
An unrecognised name is refused rather than ignored, so a typo cannot quietly
fall back to the defaults and still be recorded as a tuned run.

Results are tagged _fixed and carry mode=fixed, so they never collide with
untuned runs and are never averaged together with them.

Usage:
  python tuned_classifier.py -i <train> -p <test> --group tox21 \
      --features concat --node-features 18 --dim 500 --clf rf \
      --clf-params params/tuned_params.json
'''
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import pipeline                                        # noqa: E402
from src.hyperparams import load_fixed_params                   # noqa: E402


def choose(ctx):
    fixed = load_fixed_params(ctx.args.clf_params, ctx.args.clf)
    print(f'fixed hyperparameters for {ctx.args.clf}: {fixed}')
    return pipeline.Choice(params=ctx.defaults, fixed=fixed, tune_info=None,
                           mode='tuned')


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    pipeline.add_common_args(ap)
    ap.add_argument('--clf-params', required=True, metavar='JSON_OR_FILE',
                    help='the hyperparameters to use: a path to a JSON file '
                         '(from export_tuned_params.py) or inline JSON')
    pipeline.execute(ap.parse_args(), choose)


if __name__ == '__main__':
    main()
