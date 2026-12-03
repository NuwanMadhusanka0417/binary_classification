"""
paper_metrics.py -- everything the paper reports that the conformal metrics
alone do not carry.

cp_metrics() in untuned_classifier.py gives efficiency, the two per-class error
rates and the strict validity flag. Three things the paper needs are missing
from that set:

  * the shape of the prediction sets. Methods describes four outcomes --
    {active}, {inactive}, both and empty -- but efficiency only counts the
    singletons, so the split of the rest between "cannot separate" and "no
    class reached confidence" is lost.
  * conventional point-prediction scores. The Discussion argues the gain is
    in validity rather than raw accuracy, which is a position, not a reason
    to leave accuracy unmeasured.
  * a validity test that does not fire on noise. `valid` is err <= eps, and
    on an exactly calibrated predictor that is close to a coin flip, so the
    count of "valid models" in Figure 1 needs a one-sided binomial test
    instead.

Everything here is derived from the same (p-values, labels) pair the
conformal metrics come from, so it can be computed at run time for new runs
and backfilled for old ones from their saved p-value files. Nothing here
feeds back into calibration or model fitting.

Columns added (per confidence level):

  n_singleton n_both n_empty both_rate empty_rate   prediction-set shape
  singleton_acc                                    accuracy where it committed
  acc bal_acc sens spec majority_frac              forced single label
  auc mcc f1_active precision_active               ranking / minority class
  p_binom_active p_binom_inactive ok               validity, properly tested
"""
import numpy as np

# The tuning objective every Optuna trial is scored by, and its name. The name
# is written into every tuned run's metrics, so figures and tables can accept
# only runs tuned this way: earlier runs (the Windows pilot, the Gadi XGB
# studies made by untuned_classifier.py --tune) share run names with the current
# ones but were selected by the old strict-validity objective.
OBJECTIVE_EPS = 0.20
OBJECTIVE_NAME = 'eff - 1[binomial overshoot, alpha 0.05]'

COLUMNS = ['n_singleton', 'n_both', 'n_empty', 'both_rate', 'empty_rate',
           'singleton_acc', 'acc', 'bal_acc', 'sens', 'spec', 'majority_frac',
           'auc', 'mcc', 'f1_active', 'precision_active',
           'p_binom_active', 'p_binom_inactive', 'ok']


def _binom_greater(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p): is the observed error rate above
    budget by more than chance? Returns nan when there is nothing to test."""
    if n <= 0:
        return np.nan
    try:
        from scipy import stats
        return float(stats.binomtest(int(k), int(n), float(p),
                                     alternative='greater').pvalue)
    except Exception:
        # scipy missing or too old for binomtest: normal approximation
        if n * p * (1 - p) <= 0:
            return np.nan
        from math import erfc, sqrt
        z = (k - 0.5 - n * p) / sqrt(n * p * (1 - p))
        return float(0.5 * erfc(z / sqrt(2)))


def binomial_validity(pvals, y, eps, alpha=0.05):
    """(ok, p_active, p_inactive) for Mondrian prediction sets at budget eps.

    ok is False only when a class's error count is above eps * n_c by more
    than chance allows (one-sided binomial test at level alpha). This is the
    single definition of "valid" used by the Figure 1 count AND by the tuning
    objective, so the classifier is selected by the same rule it is later
    judged by.
    """
    pvals = np.asarray(pvals, dtype=float)
    y = np.asarray(y).astype(int)
    covered = (pvals > eps)[np.arange(len(y)), y]
    ps = {}
    for c in (1, 0):
        m = y == c
        n_c = int(m.sum())
        ps[c] = (_binom_greater(int((~covered[m]).sum()), n_c, eps)
                 if n_c else np.nan)
    tested = [v for v in ps.values() if not np.isnan(v)]
    ok = bool(tested) and all(v > alpha for v in tested)
    return ok, ps[1], ps[0]


def paper_metrics(pvals, y, eps, alpha=0.05):
    """The columns above, from Mondrian p-values and true labels.

    pvals : (n, 2) array, column c = p-value for class c
    y     : (n,) array of 0/1 true labels
    eps   : the error budget this row is reported at
    alpha : significance level for the validity test
    """
    pvals = np.asarray(pvals, dtype=float)
    y = np.asarray(y).astype(int)
    out = {c: np.nan for c in COLUMNS}
    if len(y) == 0:
        return out

    pred = pvals > eps
    singleton = pred.sum(axis=1) == 1
    both = pred.all(axis=1)
    empty = ~pred.any(axis=1)
    covered = pred[np.arange(len(y)), y]
    act, ina = y == 1, y == 0

    out['n_singleton'] = int(singleton.sum())
    out['n_both'] = int(both.sum())
    out['n_empty'] = int(empty.sum())
    out['both_rate'] = float(both.mean())
    out['empty_rate'] = float(empty.mean())

    # accuracy among the molecules the predictor actually committed to. With
    # no empty sets this equals 1 - err/eff; it is reported directly because
    # empty sets break that identity.
    if singleton.any():
        lab = pred[singleton].argmax(axis=1)
        out['singleton_acc'] = float((lab == y[singleton]).mean())

    # forced single label: the larger of the two p-values. This is what makes
    # the conformal model comparable to an ordinary classifier.
    forced = (pvals[:, 1] > pvals[:, 0]).astype(int)
    out['acc'] = float((forced == y).mean())
    out['majority_frac'] = float(max(act.mean(), ina.mean()))
    sens = float((forced[act] == 1).mean()) if act.any() else np.nan
    spec = float((forced[ina] == 0).mean()) if ina.any() else np.nan
    out['sens'], out['spec'] = sens, spec
    if act.any() and ina.any():
        out['bal_acc'] = float((sens + spec) / 2)

    # ranking and minority-class quality. The decision score is p_active -
    # p_inactive, the same quantity the forced label thresholds at zero.
    if act.any() and ina.any():
        score = pvals[:, 1] - pvals[:, 0]
        try:
            from sklearn.metrics import (f1_score, matthews_corrcoef,
                                         precision_score, roc_auc_score)
            out['auc'] = float(roc_auc_score(y, score))
            out['mcc'] = float(matthews_corrcoef(y, forced))
            out['f1_active'] = float(f1_score(y, forced, zero_division=0))
            out['precision_active'] = float(
                precision_score(y, forced, zero_division=0))
        except Exception:
            pass

    # validity, tested rather than asserted. err <= eps is a point comparison
    # that a correctly calibrated predictor fails about half the time; a
    # one-sided binomial test asks whether it is above budget beyond chance.
    ok, p_act, p_ina = binomial_validity(pvals, y, eps, alpha)
    out['p_binom_active'] = p_act
    out['p_binom_inactive'] = p_ina
    out['ok'] = ok
    return out


# ---------------------------------------------------------------------------
# backfill: the same columns for a run that has already finished, read from
# the p-value file it saved.

PVAL_COLUMNS = ('0', '1', 'class')


def from_pval_frame(df, eps, alpha=0.05):
    """paper_metrics() for one run, from its saved p-values table."""
    missing = [c for c in PVAL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'p-value table is missing columns {missing}; '
                         f'found {list(df.columns)}')
    pvals = np.column_stack([df['0'].to_numpy(dtype=float),
                             df['1'].to_numpy(dtype=float)])
    return paper_metrics(pvals, df['class'].to_numpy(), eps, alpha)
