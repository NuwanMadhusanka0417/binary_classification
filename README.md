# Binary classification of bioactivity — GVFA + conformal prediction

Encodes molecular graphs into hypervectors (GVFA), optionally joins them to 96
RDKit descriptors, and wraps a classifier in Mondrian cross-conformal
prediction. Every run reports **validity** and **efficiency** (the fraction of
test molecules given a single label) at confidence 0.70 / 0.80 / 0.90 / 0.95.

## The three paths

A run differs from another run in exactly one thing: how the classifier's
hyperparameters were chosen. There is one script per way.

| Path | Script | Hyperparameters | Cost per run | Tag | Writes to |
|---|---|---|---|---|---|
| **untuned** | `untuned_classifier.py` | library defaults, identical on every dataset | 1× | *(none)* | `results/results` |
| **tuned** | `tuned_classifier.py` | one set from a JSON file, reused on every dataset | ~1× | `_tuned` | `results/results_tuned` |
| **tuning** | `tuning_classifier.py` | Optuna search on *this* dataset | 2–50× | `_tune<N>` | `results/results_tuning` |

All three share **`src/pipeline.py`** — cached features, the shared splits, the
cross-conformal fold loop, the metrics and the three output files. Only the
choice of hyperparameters differs, so the three are directly comparable.

```
untuned_classifier.py ─┐
tuned_classifier.py   ─┼─→ src/pipeline.py ─→ metrics / p-values / config
tuning_classifier.py  ─┘
          ▲
    run_local.py --mode untuned|tuned|tuning   (runs any path over a grid)
```

Each path has its own results root and its own tag, so they never overwrite
each other and are never averaged together by mistake. The `mode` column in
every metrics row records which path produced it.

## Setup

Needs Python 3.8 with the package versions the published runs used. **Do not
install TensorFlow in this environment** — `deepchem` then tries to import it,
and a protobuf mismatch breaks every run.

```powershell
conda create -n gvfa python=3.8 -y
```

```powershell
conda activate gvfa
```

```powershell
python -m pip install numpy==1.24.4 pandas==2.0.3 scipy scikit-learn==1.3.2 xgboost==2.1.4 optuna==3.6.1 rdkit==2024.3.2 networkx==2.8.8 deepchem torch-geometric==2.6.1 matplotlib torch==2.4.1 --extra-index-url https://download.pytorch.org/whl/cpu
```

Check it before launching anything long:

```powershell
python -c "import src.pipeline; print('imports OK')"
```

## Running

### Step 1 — pick a path

One command per path, and each one does everything: the RDKit descriptors,
the shared splits and the GVFA embeddings are built on first use, then the
experiments run. There is no separate cache-building step.

**untuned**

```powershell
python run_local.py --groups ED tox21 HTSFP10 --mode untuned --features concat --node-features 18 --balance 0 --dims 100 500 1000 --keep-going
```

**tuning** (searches on every dataset; the slow one — 8 single-core tasks at a
time, because Logistic Regression's `liblinear` cannot use more than one core)

```powershell
python run_local.py --groups ED tox21 HTSFP10 --mode tuning --tune-trials 50 --features concat --node-features 18 --balance 0 --dims 100 500 1000 --workers 8 --n-jobs 1 --keep-going
```

**tuned** (reuses what the searches chose, no searching — needs a parameter
file, built from finished searches by `export_tuned_params.py`)

```powershell
python run_local.py --groups ED tox21 HTSFP10 --mode tuned --fixed-params params/tuned_params.json --features concat --node-features 18 --balance 0 --dims 100 500 1000 --keep-going
```

Descriptors, splits and embeddings always build one at a time, even with
`--workers 8`, because two processes writing the same `.npy` would corrupt
it; only the experiments themselves run in parallel. Whatever is already
cached is reused, so the first command of a session pays for the caches and
the rest start straight into the runs.

Always dry-run first — it prints the mode, the target root and the task count
without running anything:

```powershell
python run_local.py --groups ED tox21 HTSFP10 --mode untuned --features concat --node-features 18 --dims 100 500 --dry-run
```

Adding `--stages 3` skips cache building and runs only the experiments. Use
it only when the caches already exist: with `--workers` above 1, tasks whose
caches are missing are skipped rather than built.

### Step 2 — collect and compare

```powershell
python collect_results.py
```

```powershell
python compare_tuned.py
```

Ctrl-C is safe at any point: a run is "finished" when its metrics file exists,
so re-running the same command continues where it stopped.

### One dataset at a time

Call a path directly. `--group` only labels the output folder.

```powershell
python untuned_classifier.py -i msc_new\AID_743077_datatable.csv_pivot_class_std_smi_no_stereochem_no_salt.data.tr_0.2_1.txt -p msc_new\AID_743077_datatable.csv_pivot_class_std_smi_no_stereochem_no_salt.data.te_0.2_1.txt --group ED --features concat --node-features 18 --dim 100 --clf rf --n-jobs 12 --results-dir results/results
```

```powershell
python tuning_classifier.py -i msc_new\AID_743077_datatable.csv_pivot_class_std_smi_no_stereochem_no_salt.data.tr_0.2_1.txt -p msc_new\AID_743077_datatable.csv_pivot_class_std_smi_no_stereochem_no_salt.data.te_0.2_1.txt --group ED --features concat --node-features 18 --dim 100 --clf rf --trials 50 --n-jobs 12 --results-dir results/results_tuning
```

```powershell
python tuned_classifier.py -i msc_new\AID_743077_datatable.csv_pivot_class_std_smi_no_stereochem_no_salt.data.tr_0.2_1.txt -p msc_new\AID_743077_datatable.csv_pivot_class_std_smi_no_stereochem_no_salt.data.te_0.2_1.txt --group ED --features concat --node-features 18 --dim 100 --clf rf --clf-params params/tuned_params.json --n-jobs 12 --results-dir results/results_tuned
```

## Parameters — the three path scripts

Shared by all three (`src/pipeline.py`, `add_common_args`):

| Parameter | Values | Default | Description |
|---|---|---|---|
| `-i`, `--infile` | path | **required** | Training file, `*.tr_0.2_1.txt` |
| `-p`, `--predfile` | path | **required** | Test file, `*.te_0.2_1.txt` |
| `--features` | `gvfa`, `concat`, `bundle`, `rdkit` | **required** | Input vector: GVFA alone; 96 descriptors ∥ GVFA; the two superposed; descriptors alone (baseline) |
| `--dim` | 100, 500, 1000, 2000, 5000, 10000 | `500` | Hypervector dimension. Ignored for `rdkit` |
| `--node-features` | `7`, `18` | `7` | Per-atom features. 18 = the paper's Table 1 |
| `--clf` | `xgb`, `rf`, `lr` | `xgb` | Classifier |
| `--balance` | flag | off | Class weighting (`balanced_subsample` / `balanced`; `scale_pos_weight` for XGB) |
| `--seed` | integer | `42` | Split seed |
| `--folds` | integer | `10` | Cross-conformal folds |
| `--eval-metric` | `aucpr`, `logloss` | `aucpr` | XGBoost early-stopping metric |
| `--group` | `ED`, `tox21`, `HTSFP10` | `""` | Output sub-folder label only |
| `--cache-dir` | path | `cache` | Descriptor and embedding cache |
| `--results-dir` | path | `results` | Root for `metrics/`, `pvalues/`, `configs/` |
| `--pval-dir` | path | *(none)* | Override the p-value folder |
| `--out` | path | *(none)* | Also append metric rows to one CSV (legacy) |
| `--n-jobs` | integer | `$OMP_NUM_THREADS`, else `10` | Threads for the classifier and torch |
| `--prepare-only` | flag | off | Build caches and splits, then stop |

Path-specific:

| Parameter | Script | Values | Default | Description |
|---|---|---|---|---|
| `--clf-params` | `tuned_classifier.py` | JSON file or inline JSON | **required** | Hyperparameters to reuse. May be flat, or keyed by classifier. Protocol settings (`n_jobs`, `random_state`, `class_weight`, `scale_pos_weight`) are ignored; an unknown name is refused |
| `--trials` | `tuning_classifier.py` | integer ≥ 1 | `50` | Optuna trials per run |

## Parameters — `run_local.py`

Runs a chosen path across many datasets, dimensions and classifiers.

| Parameter | Values | Default | Description |
|---|---|---|---|
| `--mode` | `untuned`, `tuned`, `tuning` | inferred | Which path. Inferred from `--tune-trials` / `--fixed-params` if omitted |
| `--tune-trials` | integer | `50` in tuning mode | Optuna trials per run. Only valid with `--mode tuning` |
| `--fixed-params` | JSON file | *(none)* | Parameter set to reuse. Required by, and only valid with, `--mode tuned` |
| `--groups` | `ED`, `tox21`, `HTSFP10` | all three | Dataset groups. 23 + 12 + 10 = 45 datasets on disk |
| `--features` | `gvfa`, `concat`, `bundle` | all three | Feature sets to loop over |
| `--dims` | any of 100…10000 | all six | Dimensions to loop over |
| `--node-features` | `7`, `18` | `18` | Node-feature settings to loop over |
| `--clfs` | `xgb`, `rf`, `lr` | all three | Classifiers to loop over |
| `--balance` | `0`, `1` | `1` | Balancing settings. `0 1` runs both |
| `--stages` | `1`, `2`, `3` | `1 2 3` | 1 = descriptors + split, 2 = embeddings, 3 = the experiments |
| `--rdkit` | `0`, `1` | `1` | Also run the descriptor-only baseline |
| `--baseline-clfs` | `xgb`, `rf`, `lr` | `rf` (tuned/tuning) | Classifier(s) for the baseline |
| `--baseline-only` | flag | off | Only the baseline and its prepare step |
| `--only-known` | flag | off | Restrict to the 37 datasets already in `results/all_results_merged.csv` |
| `--workers` | integer | `1` | Stage-3 tasks in parallel. Stages 1–2 stay serial |
| `--n-jobs` | integer | cores − 2, ÷ workers | Cores per task. Use `1` with `--workers 8` for LR |
| `--results-dir` | path | one per mode | Where new runs write |
| `--done-roots` | paths | all roots (untuned) | Where to look for already-finished runs |
| `--limit` | integer | `0` | Run at most N tasks this session |
| `--dry-run` | flag | off | Print the plan, run nothing |
| `--keep-going` | flag | off | Continue past a failed task |
| `--seed`, `--folds`, `--cache-dir`, `--log-dir`, `--python` | | `42`, `10`, `cache`, `logs`, this interpreter | Passed through to the path script |

## Supporting scripts

| Script | What it does |
|---|---|
| `collect_results.py` | Merges every results root into `results/all_results_merged.csv`, and backfills the paper metrics for older runs from their p-value files |
| `compare_tuned.py` | Pairs each tuned/tuning run with its untuned twin and writes `results/tuned_vs_untuned.csv` |
| `export_tuned_params.py` | Reduces finished searches to one parameter set → `params/tuned_params.json`, for `--mode tuned` |
| `make_figures.py` | Figures 1–4 and the result tables |
| `analyse_results.py` | Paired Wilcoxon / exact McNemar tests |

## Output layout

```
<results-dir>/
  metrics/<group>/<run_id>.csv            4 rows, one per confidence level
  pvalues/<group>/<run_id>_p-values.csv   per molecule: id, p(0), p(1), class
  configs/<group>/<run_id>.json           every argument, chosen parameters,
                                          package versions, host, runtime
```

`run_id` = `<dataset>_<features>[_nf<N>_dim<D>]_<clf>[_bal][_tuned|_tune<N>]_seed<S>_k<K>__<timestamp>`

See `results/README.md` for the metrics columns.

## Notes

- `run_local.py` imports `GROUP_FOLDERS`, `dataset_pairs`, `prepared`,
  `embedded` and `finished` from `nci/make_commands.py`. Keep that folder even
  though the cluster scripts are no longer used.
- `GVFA_class_main.py`, `GVFA_with_Traditional_feature_class.py` and
  `..._bundling.py` are the originals `src/pipeline.py` replaced. Nothing
  imports them and they carry a shallow-copy bug; they are kept for reference
  only.
- Do not edit the encoder (`src/create_graphs.py`, `src/create_graph_new.py`,
  `src/VSA_conversion.py`, `src/embeddings.py`,
  `models/graphcnnVSA_Binding_FULL.py`) when changing the prediction side.
