"""
hyperparams.py -- which hyperparameters --clf-params may set, and how a
parameter file is read.

Kept apart from the runners so that export_tuned_params.py, which only reads
JSON, does not have to import xgboost, torch and rdkit to find out what a
valid hyperparameter name is. Standard library only.

One run chooses its hyperparameters in exactly one of three ways:

  untuned   library defaults                      (no flag)
  fixed     values from a parameter file           --clf-params
  tuned     an Optuna search on this dataset       --tune / tuning_classifier.py
"""
import json
from pathlib import Path

# what a parameter file may set, per classifier. Anything else is refused
# rather than silently ignored, so a typo cannot pass as a tuned run.
FIXED_ALLOWED = {
    'rf': {'n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf',
           'max_features', 'bootstrap', 'criterion', 'min_impurity_decrease',
           'max_leaf_nodes', 'ccp_alpha', 'min_weight_fraction_leaf'},
    'lr': {'C', 'penalty', 'tol', 'fit_intercept', 'solver', 'max_iter',
           'intercept_scaling', 'l1_ratio', 'dual'},
    'xgb': {'learning_rate', 'max_depth', 'min_child_weight', 'subsample',
            'colsample_bytree', 'colsample_bynode', 'colsample_bylevel',
            'reg_lambda', 'reg_alpha', 'gamma', 'n_estimators', 'max_delta_step',
            'grow_policy', 'max_leaves', 'tree_method'},
}

# set by the run protocol, not by a parameter file: letting a file change
# these would make a run differ from its siblings in something other than
# hyperparameters, and class_weight in particular is what --balance decides.
FIXED_REFUSED = {'n_jobs', 'random_state', 'class_weight', 'scale_pos_weight',
                 'eval_metric', 'early_stopping_rounds', 'verbose', 'verbosity'}


def load_fixed_params(spec, clf, warn=print):
    """Hyperparameters for --clf-params: inline JSON, or a path to a JSON file.

    A file may hold one flat dict, or a dict keyed by classifier
    ({"rf": {...}, "lr": {...}}), which is what export_tuned_params.py writes
    so one file can drive all three classifiers. Keys starting with "_" are
    treated as notes and ignored.

    Raises SystemExit with an explanation rather than returning something
    half-valid: a run that silently used the wrong parameters would be
    indistinguishable afterwards from one that used the right ones.
    """
    if not spec:
        return None
    text = spec
    p = Path(spec)
    if p.exists():
        text = p.read_text(encoding='utf-8')
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f'--clf-params is neither a readable file nor valid '
                         f'JSON: {e}')
    if not isinstance(obj, dict):
        raise SystemExit('--clf-params must be a JSON object')
    if clf in obj and isinstance(obj[clf], dict):
        obj = obj[clf]
    obj = {k: v for k, v in obj.items() if not str(k).startswith('_')}

    refused = sorted(set(obj) & FIXED_REFUSED)
    if refused:
        warn(f'--clf-params: ignoring {refused} -- set by the run protocol, '
             f'not by a parameter file')
        obj = {k: v for k, v in obj.items() if k not in FIXED_REFUSED}
    unknown = sorted(set(obj) - FIXED_ALLOWED[clf])
    if unknown:
        raise SystemExit(f'--clf-params: {unknown} is not a tunable '
                         f'hyperparameter of {clf}; allowed: '
                         f'{sorted(FIXED_ALLOWED[clf])}')
    if not obj:
        raise SystemExit(f'--clf-params held nothing usable for {clf}')
    return obj
