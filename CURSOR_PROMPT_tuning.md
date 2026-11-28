# Task for Cursor: hyperparameter tuning for RF, LR and XGB at concat / nf18 / dim 1000

## Context you need before writing anything

This repository implements **GVFA** (a training-free VSA graph encoder) feeding a
downstream classifier wrapped in **Mondrian cross-conformal prediction**. The
paper is *Binary Classification of Bioactivity using High Dimensional Computing
and Conformal Prediction*.

**Hard constraint — do not change feature creation or the GVFA algorithm.**
These files are off limits:

- `src/load_data.py` (`smiles_to_data()`)
- `src/create_graphs.py`
- `src/VSA_conversion.py`
- `models/graphcnnVSA_Binding_FULL.py`
- `src/embeddings.py`

All work is on the prediction side only. If a change seems to require touching
the encoder, stop and say so instead of doing it.

Also ignore these files — they are not part of the current pipeline:
`GVFA_edge_llinas.py`, `GVFA_edge_table_4.py`, `compare_resonator_impact.py`,
`GVFA_class_main.py`, `GVFA_with_Traditional_feature_class.py`,
`GVFA_with_Traditional_feature_class_bundling.py`.

### Why this task exists

4,406 completed runs show:

- XGBoost **was** tuned (366 Optuna studies, 50 TPE trials, 8 hyperparameters)
  and it changed nothing: conformal efficiency −0.0011, p=0.70, at 1.9x runtime.
- **Random Forest and Logistic Regression were never tuned.** RF is the best
  classifier in the study, so the obvious reviewer question — "why didn't you
  tune your best model?" — is currently unanswerable.

The job is to tune all three classifiers at one fixed representation
(`concat`, 18 node features, dim 1000) across all 37 datasets, so the paper can
report a like-for-like tuned-vs-untuned result for every classifier.

### What already exists (read these first, do not duplicate them)

| file | what it does |
|---|---|
| `Run_experiment.py` | the main per-run driver: features, cross-conformal CP, metrics, outputs. Has `xgb_space()` for Optuna on XGB. |
| `Run_other_classifier_tuning.py` | **already written** — Optuna tuning for RF and LR, reusing `Run_experiment`'s helpers. Never been run. This is the file to fix and extend, not rewrite. |
| `nci/make_commands.py` | generates the nci-parallel task lists for stages 1 (prepare), 2 (embed), 3 (runs). |
| `nci/run_task.sh` | wrapper that one nci-parallel task execs. |
| `nci/sweep.pbs` | the PBS driver for NCI Gadi. |
| `collect_results.py` | merges `<results-dir>/metrics/**/*.csv` into one table. |
| `src/result_naming.py` | `run_tag()`, `short_dataset_name()` — the canonical naming. |

### Two environment facts that will break naive code

1. **`nci-parallel` executes its task lines WITHOUT a shell.** It splits a line
   on whitespace and execs word[0]. A task line therefore cannot contain `cd`,
   `&&`, `VAR=value` prefixes, or `> logfile` redirection. Ignoring this killed
   all 551 tasks of job 184162620 in two seconds. `nci/run_task.sh` exists
   precisely to do the `cd`, the thread limits and the redirection itself, and
   `make_commands.py` validates every word against a shell-metacharacter regex.
   Keep both mechanisms intact.

2. **`nci/run_task.sh` hardcodes the script it runs** — its last line is
   `exec "$PY" Run_experiment.py "$@"`. It cannot currently launch
   `Run_other_classifier_tuning.py`. This must be fixed (see Task 2).

## Task 1 — fix five defects in `Run_other_classifier_tuning.py`

### 1a. The `balance` column is redefined (most important)

Line 236 is:

```python
balanced = best_params.get('class_weight') is not None
```

This makes the `balance` column in the metrics mean *"the tuner happened to pick
a class weight"*, whereas in all 4,406 existing runs it means *"class balancing
was requested"*. Any matched comparison against the untuned grid is then joining
on a column that means two different things, which silently corrupts the result.

Fix: add an explicit `--balance` flag matching `Run_experiment.py`'s semantics.
When `--balance` is passed, remove `class_weight` from the search space and fix
it (`'balanced_subsample'` for RF, `'balanced'` for LR); when it is not passed,
fix it to `None`. Write that requested value into the `balance` column, and
record the effective class weight separately in the config JSON under
`tuning.class_weight`.

### 1b. The LR solver differs from the untuned runs

`build_model()` uses `solver='liblinear', max_iter=3000`. Every untuned LR run
used `solver='lbfgs', max_iter=2000`. Tuned-vs-untuned LR would therefore
confound hyperparameters with the solver.

Fix: keep `liblinear` (it is required for the `l1` penalty in the search space)
but add `solver` to the config JSON explicitly, and print a one-line warning at
startup that the solver differs from the untuned baseline. Do not silently
change the untuned path.

### 1c. `tuned_tag()` does string surgery

```python
return tag.replace(marker, f'_tune{trials}{marker}', 1)
```

This patches a tag produced by `run_tag()` by substring replacement. Fix it by
calling `run_tag(...)` with its `tune` parameter directly, the way
`nci/make_commands.py` line 167 does, and delete `tuned_tag()`. The resulting
tag must be byte-identical to what `make_commands.py` would produce for the same
settings, so `finished()` resume-detection works. Add a test for this.

### 1d. `write_text` without an encoding

Line 323: `config_path.write_text(json.dumps(...))`. On Windows this defaults to
cp1252 and corrupts any non-ASCII character. Pass `encoding='utf-8'`. Check the
rest of the repo for the same pattern and fix those too.

### 1e. Add XGB so all three classifiers are tuned by one code path

Extend `--clf` to `['rf', 'lr', 'xgb']`. For `xgb`, import and reuse
`xgb_space()` from `Run_experiment.py` — do not write a second XGB search space.
Keep the objective identical across all three classifiers (the existing one:
singleton efficiency at 80% confidence, minus a one-point penalty when the
candidate is invalid), so the three are directly comparable.

Note the existing objective differs from `Run_experiment.py`'s XGB tuning, which
maximised CV AUCPR. That is deliberate — conformal efficiency is the paper's
metric — but it means the new XGB numbers are not comparable to the 366 existing
tuned XGB runs. State this in the module docstring.

## Task 2 — let the Gadi harness run this script

### 2a. `nci/run_task.sh`

Add a script argument so the runner is not tied to `Run_experiment.py`. Keep it
backward compatible: positional args are currently
`<root> <threads> <log> <python> <args...>`. Add `<script>` as a fifth
positional, defaulting to `Run_experiment.py` if the next word starts with `-`.
Prefer an explicit approach if you can do it without breaking the existing
stage-1/2/3 lines, which must keep working unchanged.

### 2b. `nci/make_commands.py` — add stage 4

Add `--tune-others <N>` (0 = off) and emit `stage4_tuning.txt` containing one
task line per (dataset x classifier) at the fixed representation
`--features concat --node-features 18 --dim 1000`, calling
`Run_other_classifier_tuning.py`. Requirements:

- Reuse the existing `command()` builder and its metacharacter guard.
- Skip datasets whose metrics file already exists (reuse `finished()`), so a
  resubmitted job continues rather than restarting.
- Order lines largest-dataset-first, as the other stages do.
- Default `--results-dir` for this stage to `results_tuned_dim1000`.
- Do not change the stage 1/2/3 output in any way.

### 2c. `nci/sweep.pbs`

Add stage 4 to the `for s in $STAGES` case and to the header comment. It must
abort with a clear message if no metrics files appear, exactly as stage 3 does.

### 2d. Embeddings for dim 1000 do not exist yet

Only 12 of 37 datasets have cached `dim 1000` embeddings. Stage 2 must therefore
run for `--dims 1000` before stage 4, and `make_commands.py` already handles
this via `embedded()`. Confirm the generated stage-2 list covers all 37 datasets
at nf18/dim1000, and say so in your summary.

## Task 3 — one analysis addition

Extend `analyse_results.py` so it can read more than one results directory
(accept several positional roots, concatenate). Then add a section that, for
each classifier separately, reports matched tuned-vs-untuned at
concat/nf18/dim1000: n pairs, mean efficiency each side, the difference,
a Wilcoxon signed-rank p-value, validity rates with an exact McNemar test, and
median runtimes. Follow the style of the existing `paired()` helper. Do not
change any existing output.

## Output contract — do not deviate

Every run must write the same three files as `Run_experiment.py`:

```
<results-dir>/metrics/<group>/<run_id>.csv            4 rows: eps 0.05/0.10/0.20/0.30
<results-dir>/pvalues/<group>/<run_id>_p-values.csv   per test molecule, tab separated
<results-dir>/configs/<group>/<run_id>.json           args, classifier params, tuning, versions
```

The metrics CSV must keep exactly these 32 columns, so it merges with the
existing 4,406 runs:

```
eps, conf, eff, err_inactive, eff_inactive, err_active, eff_active, valid,
run_id, tag, started, group, dataset, dataset_file, features, dim,
node_features, clf, seed, folds, tuned, n_trials, balance, eval_metric,
n_train, n_active_train, n_test, n_active_test, n_cal_active, min_cal_needed,
feasible, runtime_s, clf_params
```

Naming convention (from `src/result_naming.py`):

```
<dataset>_<features>_nf<N>_dim<D>_<clf>[_bal][_tune<T>]_seed<S>_k<K>__<YYYYmmdd-HHMMSS>[_job<id>]
```

## Acceptance criteria

1. A single-dataset smoke test runs green on Windows for all three classifiers:

```powershell
python Run_other_classifier_tuning.py -i tox21.data/tox21_NR-AhR.tr_0.2_1.txt -p tox21.data/tox21_NR-AhR.te_0.2_1.txt --features concat --node-features 18 --dim 1000 --clf rf --trials 5 --group tox21 --results-dir results_smoke
```

2. `python collect_results.py --results-dir results_smoke` merges the output
   without new NaN columns against `results/all_results_merged.csv`.
3. The tag produced for given settings is byte-identical to
   `nci/make_commands.py`'s tag for the same settings (unit test).
4. This command writes a `stage4_tuning.txt` with 111 lines (37 datasets x 3
   classifiers), every line passing the metacharacter guard:

```
python nci/make_commands.py --groups ED tox21 HTSFP10 --tune-others 50 --dims 1000 --node-features 18 --features concat --clfs rf lr xgb --rdkit 0 --results-dir results_tuned_dim1000 --out-dir nci/cmds/test
```

5. Stage 1/2/3 task lists are unchanged by your edits — diff them before and
   after to prove it.
6. Nothing in the off-limits file list is modified.

## Style

Match the existing code: standard library, numpy, pandas, sklearn, torch;
4-space indent; module docstrings explaining *why*; comments only where the
reason is not obvious from the code. Python 3.8 compatible (the Gadi
environment is 3.8.5) — no 3.9+ syntax such as `dict | dict` or `list[str]`
annotations evaluated at runtime.

## Summarise when done

List the files changed, the defects fixed, the stage-4 line count, and anything
you chose to do differently and why.
