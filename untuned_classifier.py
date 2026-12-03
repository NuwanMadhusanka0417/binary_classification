#!/usr/bin/env python
'''
untuned_classifier.py -- one conformal run with the classifier at its
library defaults.

The first of three ways to choose hyperparameters:

    untuned_classifier.py   defaults, identical for every dataset   <- this one
    tuned_classifier.py     one fixed set reused for every dataset
    tuning_classifier.py    an Optuna search per dataset

All three share src/pipeline.py, so runs can differ only in the
hyperparameters, never in the features, splits, conformal calibration or
output format. Results are tagged with no hyperparameter marker.

    --features gvfa    GVFA hypervectors alone
    --features concat  96 RDKit descriptors || GVFA
    --features bundle  RP(96 descriptors) + GVFA, L2-normalised
    --features rdkit   96 RDKit descriptors alone (the baseline)

Usage:
  python untuned_classifier.py -i <train> -p <test> --group tox21 \
      --features concat --node-features 18 --dim 500 --clf rf
'''
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import pipeline                                        # noqa: E402


def choose(ctx):
    """Library defaults. For XGBoost that is pipeline.xgb_default(); for RF
    and LR it is whatever build() sets, with nothing overridden."""
    return pipeline.Choice(params=ctx.defaults, fixed=None, tune_info=None,
                           mode='untuned')


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    pipeline.add_common_args(ap)
    pipeline.execute(ap.parse_args(), choose)


if __name__ == '__main__':
    main()
