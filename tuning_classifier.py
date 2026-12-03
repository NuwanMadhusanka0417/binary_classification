#!/usr/bin/env python
'''
tuning_classifier.py -- one conformal run whose hyperparameters are searched
on this dataset first.

The third of three ways to choose hyperparameters:

    untuned_classifier.py   defaults, identical for every dataset
    tuned_classifier.py     one fixed set reused for every dataset
    tuning_classifier.py    an Optuna search per dataset        <- this one

By far the most expensive of the three: every run pays for --trials model
fits before the one that is reported.

The search runs on training data only -- fold 0's fit rows, split again into
an inner fit set and a disjoint inner calibration set, so no test molecule
and no calibration molecule of the reported run is ever seen while choosing.
Each trial is scored by

    singleton efficiency at 80% confidence
      - 1 if either class's error rate is significantly above the budget

using the one-sided binomial test in src/paper_metrics.py, which is the same
test that counts valid models in Figure 1. (It replaced a strict err <= eps
flag that fails about half the time on a correctly calibrated candidate, so
the old penalty landed at random.) The winner is then refitted in all
cross-conformal folds by the shared pipeline.

Every run records the objective it was selected by, so results from the
superseded objective can be told apart and excluded.

Results are tagged _tune<N> and carry mode=tuned.

Usage:
  python tuning_classifier.py -i <train> -p <test> --group tox21 \
      --features concat --node-features 18 --dim 500 --clf rf --trials 50

Afterwards, to reuse what the searches chose without searching again:
  python export_tuned_params.py        then  tuned_classifier.py --clf-params
'''
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import pipeline                                        # noqa: E402
from src.paper_metrics import (OBJECTIVE_EPS, OBJECTIVE_NAME,   # noqa: E402
                               binomial_validity)

# LR's l1 penalty needs liblinear, so the search pins the solver rather than
# letting it vary; max_iter is raised because liblinear needs more of them.
# Both are passed through build() explicitly, so they land in the run's
# recorded classifier_params instead of being an invisible difference from
# the untuned baseline (which uses lbfgs / 2000).
LR_PINS = {'solver': 'liblinear', 'max_iter': 3000}


def rf_space(trial):
    """Random Forest search space; balancing stays a protocol setting."""
    return {
        'n_estimators': trial.suggest_int('n_estimators', 200, 800, step=100),
        'max_depth': trial.suggest_categorical(
            'max_depth', [None, 8, 16, 24, 32]),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical(
            'max_features', ['sqrt', 'log2', 0.5, 0.8]),
        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
    }


def lr_space(trial):
    """Logistic Regression search space; balancing is fixed by --balance."""
    return {
        'C': trial.suggest_float('C', 1e-4, 1e3, log=True),
        'penalty': trial.suggest_categorical('penalty', ['l1', 'l2']),
        'tol': trial.suggest_float('tol', 1e-6, 1e-2, log=True),
        'fit_intercept': trial.suggest_categorical(
            'fit_intercept', [True, False]),
    }


def choose(ctx):
    import optuna
    from sklearn.model_selection import train_test_split
    from src.load_data import fold_indices
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    a = ctx.args
    y = ctx.y_train
    if a.clf == 'lr':
        print('NOTE: tuned LR uses solver=liblinear (needed for the l1/l2 '
              'search); the untuned baseline uses lbfgs.')

    # tune on fold 0's fit rows, with a disjoint inner calibration set
    f0, eval_rows, _ = fold_indices(ctx.splits, 0)
    inner_fit, inner_cal = train_test_split(
        f0, test_size=0.25, stratify=y[f0], random_state=a.seed + 1)
    fit_rows, es_rows = inner_fit, None
    if a.clf == 'xgb':
        fit_rows, es_rows = train_test_split(
            inner_fit, test_size=0.2, stratify=y[inner_fit],
            random_state=a.seed + 1)
    Xt = ctx.X_tr if ctx.X_tr is not None else ctx.bundle_fn(fit_rows)[0]

    def trial_params(trial):
        if a.clf == 'rf':
            return rf_space(trial)
        if a.clf == 'lr':
            return dict(lr_space(trial), **LR_PINS)
        # xgb: the search varies colsample_bynode, so pin colsample_bytree to
        # the XGBoost default the trials actually ran with (the shared default
        # dict sets 0.8)
        return dict(pipeline.xgb_space(trial, ctx.pos_weight, a.eval_metric),
                    colsample_bytree=1.0)

    def objective(trial):
        fixed = trial_params(trial)
        model = pipeline.build(a.clf, ctx.defaults, a.balance, fixed)
        if a.clf == 'xgb':
            model.fit(Xt[fit_rows], y[fit_rows],
                      eval_set=[(Xt[es_rows], y[es_rows])], verbose=False)
        else:
            model.fit(Xt[fit_rows], y[fit_rows])

        p_cal = model.predict_proba(Xt[inner_cal])
        p_eval = model.predict_proba(Xt[eval_rows])
        cal = {c: 1.0 - p_cal[y[inner_cal] == c, c] for c in (0, 1)}
        n_cal = {c: int((y[inner_cal] == c).sum()) for c in (0, 1)}
        pvals = pipeline.cross_conformal_pvalues([cal], [1.0 - p_eval], n_cal)
        m = pipeline.cp_metrics(pvals, y[eval_rows], OBJECTIVE_EPS, extra=False)
        # penalise only an error rate above budget beyond chance
        ok, _, _ = binomial_validity(pvals, y[eval_rows], OBJECTIVE_EPS)
        return m['eff'] - (0.0 if ok else 1.0)

    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=a.seed))
    study.optimize(objective, n_trials=a.trials)
    best = dict(study.best_params)
    print(f'optuna best {study.best_value:.4f}: {best}')

    # what build() should apply: the winning values, plus the same pins the
    # trials ran with, so the reported model is the one that actually won
    applied = dict(best)
    if a.clf == 'lr':
        applied.update(LR_PINS)
    elif a.clf == 'xgb':
        applied.setdefault('colsample_bytree', 1.0)

    info = {'n_trials': a.trials, 'best_value': study.best_value,
            'best_params': best, 'applied_params': applied,
            'objective': OBJECTIVE_NAME,
            'objective_confidence': round(1 - OBJECTIVE_EPS, 2)}
    return pipeline.Choice(params=ctx.defaults, fixed=applied, tune_info=info,
                           mode='tuning')


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    pipeline.add_common_args(ap)
    ap.add_argument('--trials', type=int, default=50,
                    help='Optuna trials per run (default 50)')
    args = ap.parse_args()
    if args.trials < 1:
        raise SystemExit('--trials must be at least 1')
    pipeline.execute(args, choose)


if __name__ == '__main__':
    main()
