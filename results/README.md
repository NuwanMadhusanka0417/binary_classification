# results/

Written by `untuned_classifier.py`. One set of three files per run; nothing is
appended, so parallel PBS jobs never write to the same file.

```
results/
  metrics/<group>/<run_id>.csv            4 rows: confidence 0.70 / 0.80 / 0.90 / 0.95
  pvalues/<group>/<run_id>_p-values.csv   per test molecule: id, p(0), p(1), class
  configs/<group>/<run_id>.json           all arguments, classifier parameters,
                                          tuning result, package versions, host, PBS job
  all_results.csv                         made by collect_results.py
```

`<group>` is the `--group` argument (`ED`, `tox21`, `HTSFP10`), or `nogroup`.

## File names

```
<dataset>_<features>[_nf<N>_dim<D>]_<clf>[_bal][_tune<T>]_seed<S>_k<K>__<YYYYmmdd-HHMMSS>[_job<PBS id>]
```

| part | meaning |
|---|---|
| `dataset` | `AID_743122`, `tox21_NR-AhR`, `HTSFP10_1814` |
| `features` | `gvfa`, `concat`, `bundle`, `rdkit` |
| `nf<N>` | node features, 7 or 18 (not for `rdkit`) |
| `dim<D>` | hypervector dimension (not for `rdkit`) |
| `clf` | `xgb`, `rf`, `lr` |
| `bal` | class balancing on (`--balance`) |
| `tune<T>` | Optuna with T trials (xgb only) |
| `seed<S>`, `k<K>` | split seed, number of cross-conformal folds |
| time stamp | when the run started; `_job…` added inside a PBS job |

Example: `AID_743122_gvfa_nf18_dim500_xgb_seed42_k10__20261109-185214_job123456.csv`

The part before `__` is also stored as the `tag` column, so repeats of the same
setting share a `tag` and differ in `run_id`.

## The three hyperparameter modes

A run chooses its classifier hyperparameters in exactly one of three ways.
Each writes to its own root and carries its own tag, so they never collide:

| mode | entry point | how | tag | results root |
|---|---|---|---|---|
| `untuned` | `untuned_classifier.py` | library defaults, same for every dataset | *(no marker)* | `results/results` |
| `tuned` | `tuned_classifier.py` | one set reused everywhere (`--clf-params`) | `_tuned` | `results/results_tuned` |
| `tuning` | `tuning_classifier.py` | Optuna search on each dataset (`--trials`) | `_tune<N>` | `results/results_tuning` |

All three share `src/pipeline.py`, so runs differ only in the
hyperparameters, never in features, splits, calibration or output format.
`run_local.py --mode untuned|tuned|tuning` runs any of them over a grid.

The `mode` column records which one produced each row. The older `tuned`
boolean still means "a search ran in this run", i.e. `mode == 'tuning'`.
`make_figures.py` plots one mode at a time (`--tuned` for searches, `--fixed`
for reused sets, neither for untuned), because a reused-set run also has
`tuned=False` and would otherwise be averaged in with the untuned runs.

Build a parameter file for `tuned` mode from finished searches:

```bash
python export_tuned_params.py                      # -> params/tuned_params.json
python export_tuned_params.py --per-dim            # one file per dimension
python export_tuned_params.py --dataset AID_743077 # one dataset's own values
```

It reduces the per-dataset choices to one value each (median for numeric,
most frequent for categorical) and prints the spread so you can see how much
the datasets disagreed.

## Metrics columns

Each row is one confidence level of one run.

**Conformal** — `eps`, `conf`, `eff` (singleton rate), `eff_active`,
`eff_inactive`, `err_active`, `err_inactive`, `valid`.

`valid` is the strict `err <= eps` comparison. It is kept for continuity but
should not be used to count valid models: on a correctly calibrated predictor
it fails about half the time by chance. Use `ok` below.

**Prediction-set shape** (`src/paper_metrics.py`) — the four outcomes Methods
describes, which `eff` alone does not separate:

| column | meaning |
|---|---|
| `n_singleton`, `n_both`, `n_empty` | counts; they sum to `n_test` |
| `both_rate`, `empty_rate` | the same as fractions; `eff + both_rate + empty_rate = 1` |

**Point prediction**, for comparison with ordinary classifiers. The forced
label is the larger of the two p-values:

| column | meaning |
|---|---|
| `singleton_acc` | accuracy among the molecules the model committed to |
| `acc`, `bal_acc`, `sens`, `spec` | forced single label |
| `majority_frac` | accuracy of always predicting the majority class — quote this beside `acc` |
| `auc`, `mcc`, `f1_active`, `precision_active` | ranking and minority-class quality |

**Validity, tested** — `p_binom_active`, `p_binom_inactive` are one-sided
binomial tail probabilities for the observed error count against `eps`; `ok`
is true when both exceed 0.05. `ok` is what Figure 1 counts.

## Analysis

```bash
python collect_results.py            # every root -> results/all_results_merged.csv
python collect_results.py --latest   # newest run of each setting only
python collect_results.py --no-enrich   # skip the p-value backfill (faster)
```

Runs that finished before `src/paper_metrics.py` existed have only the
conformal columns in their own files. `collect_results.py` recomputes the rest
for them from their saved p-values, so the merged table is uniform across old
and new runs. The per-run files are never rewritten.

`make_figures.py` now also writes the numbers behind each figure as a CSV
beside the PNG (`figure1_ranks.csv`, `figure2_eff_active.csv`, …), so the
values quoted in the paper text can be checked against a file.

Each metrics row also carries `clf_params` (JSON) and the dataset sizes, so the
merged table is enough for Figures 1-3 without opening the config files.
