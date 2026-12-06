# sptBench — Swarm Prediction Tensors

English · [Français](README.fr.md) · [中文](README.zh-CN.md)

**A declarative, modular research framework for temporal forecasting and comparative supervised learning.**

sptBench is designed to separate the definition of a learning experiment from its implementation. Researchers specify the data representation, candidate models and evaluation protocol through JSON task configurations, while the framework provides a common pipeline for dataset construction, training, model selection and evaluation. Different learning methods and representations can thus be investigated without rewriting the experimental infrastructure for each application.

The current implementation supports numerical regression on time series and static tabular data. It combines PyTorch neural networks and scikit-learn estimators within a common, target-wise model selection process. The framework is intended for research in which the choice of representation, learning method and evaluation protocol is itself part of the scientific question.

## Main features

- **Declarative experiments:** named feature schemas, historical windows, groups of related series, registered model configurations and random trials define the candidate space.
- **Modular architecture:** domain-specific functions (xfunc) are separated from the dataset, learning and evaluation infrastructure. Independent research projects can supply their own functions and task files.
- **Two learning protocols:** incremental temporal forecasting and supervised learning with frozen predictions on static data, including optional refitting.
- **Flexible evaluation:** chronological, rolling, random, group, K-fold and group K-fold data splitting, with a separate selection phase and independent evaluation phase.
- **Heterogeneous model selection:** neural networks, linear models, kernel methods, Gaussian processes and tree ensembles compete using a common selection criterion.
- **Efficient execution:** deterministic candidates are fitted once per configuration and split; static CPU candidates can be evaluated in parallel with ordered model selection.
- **Reproducible experiments:** configurable seeds, integer record keys, split and normalization metadata, model checkpoints and optional complete candidate scores and predictions.

## Architecture and candidate space

```mermaid
flowchart TD
    A[Data and domain functions] --> C[Dataset construction and splitting]
    B[JSON task configuration] --> C
    C --> D[Candidate space]
    D --> E[Temporal protocol]
    D --> F[Static protocol]
    E --> G[PyTorch]
    F --> H[PyTorch and scikit-learn]
    G --> I[Selection by target]
    H --> I
    I --> J[Independent evaluation]
    I --> K[Optional candidate records]
    J --> L[Predictions and model checkpoints]
```

For each forecast offset and data split, the experimental space is defined by the combination of related-series groups, window lengths, feature schemas, model configurations and random trials. The framework trains the candidates and selects a model separately for each numerical target, using the configured Selection score. Different targets may therefore use different representations, model families and random initializations.

The common dataset interface uses input tensors of shape `(N, W, F)` and target tensors of shape `(N, D)`, where `N` is the number of samples, `W` the window length, `F` the number of input features and `D` the number of targets. The scikit-learn backend flattens each input window and fits an independent estimator for each target; neural networks retain their native multi-output structure.

For static learning, `WINDOWS = [1]`, `STEPS = [0]` and `CLUSTERS = [0]`, reducing the candidate space to feature schemas, models and random trials. Deterministic models need only one trial.

## Learning protocols

The three data partitions are named **Train**, **Selection** and **Validation**. Validation is the independent evaluation partition; model selection uses only Selection scores. The learning protocol determines how the models use each partition.

| Phase | Temporal (`temporal`) | Static (`static`) |
|---|---|---|
| Train | Initial supervised training of each candidate | Fit each candidate |
| Selection | Predict, observe and update each candidate; select by target | Predict with frozen parameters; select by target |
| Optional refit | — | Refit selected configurations and normalization on Train + Selection |
| Validation | Predict, observe and update selected models only | Evaluate selected models with frozen parameters |
| Final stage | Optional pseudo-label training, then final forecast | Save selected or refitted models |

Temporal evaluation is prequential: each prediction precedes the corresponding observation and update. The selected model identity is fixed, while its parameters may evolve. The static protocol instead evaluates fixed fitted models. When static refitting is enabled, the winning configurations are fitted again from initialization, with the selected seeds and a normalizer fitted on Train + Selection.

Temporal learning uses ordered integer time keys, such as `YYYYMMDD` for daily financial observations or a record index for battery measurements. `WINDOWS` specifies the historical input length and `STEPS` the forecast offset in record positions. A one-record-ahead forecast does not necessarily correspond to a fixed physical-time interval. Prediction origins are checked against the availability of observed labels and normalization information. Rolling temporal experiments use `STEPS = [1]`.

## Data splitting and independent evaluation

| `__xtrain_split_type` | Temporal | Static | Definition |
|---|:---:|:---:|---|
| `chronological` | ✓ | ✓ | Three consecutive partitions at the end of the eligible record axis |
| `rolling` | ✓ | ✓ | Successive chronological partitions, with fixed or expanding Train intervals |
| `random` | — | ✓ | Random record-level holdout, optionally repeated |
| `group` | — | ✓ | Holdout by complete groups of records, optionally repeated |
| `kfold` | — | ✓ | Outer Validation folds; Train and Selection are drawn from the remaining records |
| `group_kfold` | — | ✓ | Outer Validation folds and inner Selection defined by complete groups |

For group-based splitting, all records belonging to a group stay in the same partition within a fold. The group identifier can represent an experimental object, subject or other unit of dependence. K-fold protocols assign each record or group to the outer Validation partition once per split round, before filtering missing data.

Train, Selection and Validation counts refer to record positions, or to group counts for grouped holdout. For example, 200 Train positions, 20 Selection positions and 40 Validation positions are specified as follows:

```json
{
  "__xtrain_split_type": "chronological",
  "__xtrain_split_train": 200,
  "__xtrain_split_selection": 20,
  "__xtrain_split_validation": 40
}
```

In temporal learning, the history required by the windows and forecast offsets precedes the planned label positions. Missing labels are excluded within their assigned partitions rather than filled or moved to other partitions. For static data, candidates use a common set of complete records over the selected feature universe and targets. Planned and actual sample counts are recorded separately.

Normalization parameters are fitted independently for each split using Train records in static learning and observations available at the first planned Selection prediction origin in temporal learning. Validation data are excluded from model selection and static refitting. A Validation count of zero disables independent evaluation in holdout protocols.

## Model library

The registry contains 22 configurations across 11 model families. PyTorch models support both learning protocols; scikit-learn models currently support Static. The default candidate list remains `GRU:32:1` and `TCN:64-64:2:1-2`. Other candidates are selected explicitly in `MODELS`.

| Family | Registered configurations |
|---|---|
| GRU | `GRU:32:1` |
| Temporal convolutional network | `TCN:64-64:2:1-2` |
| Multilayer perceptron | `MLP:32-16`, `MLP:64-32` |
| Linear regression | `Linear` |
| Ridge | `Ridge:0.1`, `Ridge:1`, `Ridge:10` |
| Lasso | `Lasso:0.01`, `Lasso:0.1` |
| Kernel ridge regression | `KRR:rbf:0.01`, `KRR:rbf:0.1`, `KRR:rbf:1` |
| Support vector regression | `SVR:rbf:1`, `SVR:rbf:10`, `SVR:rbf:100` |
| Gaussian process regression | `GPR:RBF`, `GPR:Matern32` |
| Random forest | `RF:200:4`, `RF:200:none` |
| Extra Trees | `ET:200:4`, `ET:200:none` |

The [model registry](../spt/__spt__/model/pool.py) defines the actual hyperparameters and supported protocols. Model-specific training objectives are distinct from the shared Selection metric: for example, PyTorch models use a configured regression loss, while kernel and tree methods use their native fitting procedures. The current selection rule minimizes the finite candidate score for each target, with ties resolved in declaration order. The default measure is `mse`; `rmse` and `r2_loss` are also available. Scores are computed on the normalized target values.

## Task configuration and external extensions

Configuration is inherited in the following order, with later levels replacing earlier values for each key:

```text
Domain / field / level defaults → Mode defaults → Task JSON
```

Lists and dictionaries are replaced as a whole. Domain defaults are stored under `spt.tasks/__domain__/`. The task may be an existing JSON file specified by absolute or relative path; otherwise sptBench looks for its name (with or without `.json`) under `spt.tasks/`.

| Setting | Meaning |
|---|---|
| `:protocol` | `temporal` (default) or `static` |
| `:mode` | `basic` |
| `:pool`, `:root` | Input data and output root paths |
| `_INDEX` | Integer record-key column |
| `FEATURES_ALL` | Available numerical columns, including targets |
| `FEATURES` | Named input feature subsets |
| `TARGETS` | Numerical prediction targets; excluded from static input schemas |
| `CLUSTERS`, `WINDOWS`, `STEPS` | Related-series groups, history lengths and forecast offsets |
| `MODELS` | Ordered list of registered model configurations |
| `__xtrain_split_train`, `__xtrain_split_selection`, `__xtrain_split_validation` | Planned record counts for holdout splits; optional matching record counts for Train and Validation in K-fold splits |
| `__xtrain_split_train_groups`, `__xtrain_split_selection_groups`, `__xtrain_split_validation_groups` | Group counts for `group`; only Selection group count for `group_kfold` |
| `__xtrain_split_folds` | Number of outer folds (default 5) |
| `__xtrain_split_rounds`, `__xtrain_split_seed` | Split repetitions and base split seed (defaults 1 and 24) |
| `__xtrain_split_advance`, `__xtrain_split_expanding` | Rolling advance in records and expanding Train option |
| `__xtrain_random_round`, `__xtrain_random_seed` | Model trials and base model seed (default seed 24; `null` allows unseeded trials) |
| `__xtrain_refit` | Optional static refit (default `false`, requires a fixed model seed) |
| `__xtrain_pseudo_label` | Optional temporal pseudo-label training before the final forecast |
| `__xtrain_normalizer` | `standard` (or `default`), `minmax`, `log1p`, `disable` |
| `__xtrain_loss_function` | PyTorch regression loss: `mse` or `huber` |
| `__xfunc_global_measure` | Shared Selection criterion, with smaller scores preferred |
| `__xtrain_save_candidates` | Save all executed candidate scores and Selection predictions (default `false`) |
| `:threads` | Execution parallelism; see below |

For `kfold`, specify the Selection record count; for `group_kfold`, specify the Selection group count. Train and Validation sizes are inferred from the outer fold unless matching record counts are explicitly supplied. Ordered splits use one split round. The split seed and model seed are independent; their respective round or trial indices are added to the base seed.

Domain functions handle loading, temporal alignment and domain-specific processing. The xfunc loader first looks in the current working directory's `__xfunc__/` package, then in `spt/__xfunc__/`. The lookup is function-level: a project may override one function and continue to use other built-in functions. Global measures are exposed at the package root; domain functions are exposed under `__xfunc__/regression/<domain>/`. Local functions can use package-relative imports. The selected domain still requires an existing domain default configuration. Relative `:pool` and `:root` paths are resolved from the sptBench repository, so absolute paths are convenient for external projects.

## Installation and execution

From the repository root, create a Python environment and install the dependencies listed in [requirements.txt](../requirements.txt). The reference environment is Linux x86-64 with CPython 3.13.

```bash
python3.13 -m venv ../sptbench-venv
. ../sptbench-venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
python spt-train.py TASK INDEX SYMBOL  # temporal, or static with a cutoff
python spt-train.py TASK SYMBOL        # static, all eligible records
```

`SYMBOL` identifies the series or data object. `INDEX` is the cutoff key. For static CSV data, a supplied cutoff retains records with keys up to that value. A pure scikit-learn task runs on CPU without CUDA. For CPU-only execution of tasks containing PyTorch models, use `CUDA_VISIBLE_DEVICES="" SPT_GPU=false` before the command. PyTorch otherwise expects a CUDA-capable GPU by default.

### Parallel candidate execution

In Static tasks containing scikit-learn candidates, explicitly setting `:threads` above 1 enables process-based parallelism across feature schemas, model configurations and trials. Traditional models are fitted in CPU workers with one native computational thread per worker. In mixed tasks, one execution slot is reserved for the main process running PyTorch models. The process pool is reused across folds; pending results are bounded and consumed in declaration order. Temporal and PyTorch-only tasks retain their existing execution mechanism. `:threads = 1` is the serial option. Fixed seeds preserve the candidate ordering and random-trial assignment; for numerical comparisons, also keep the native computational thread settings, software and hardware consistent.

## Application examples

### Static tabular regression

Place a numeric CSV file `sample.csv` under `work/data/static/pool/`, containing a unique integer `Key`, numeric columns `x1`, `x2`, `y`, and optionally a `Group` identifier. Store the following task as `static-example.json` in the current working directory. With 100 complete records, each outer fold uses 60 Train, 20 Selection and 20 Validation records.

```json
{
  ":domain": "static",
  ":field": "csv",
  ":level": "sample",
  ":mode": "basic",
  ":protocol": "static",
  ":pool": "work/data/static/pool",
  ":root": "work/targets/static-example",
  ":threads": 8,
  "_INDEX": "Key",
  "FEATURES_ALL": ["x1", "x2", "y"],
  "FEATURES": {"X1": ["x1"], "X12": ["x1", "x2"]},
  "TARGETS": ["y"],
  "MODELS": ["Linear", "Ridge:1", "KRR:rbf:0.1", "RF:200:4"],
  "__xtrain_normalizer": "standard",
  "__xfunc_global_measure": "mse",
  "__xtrain_split_type": "kfold",
  "__xtrain_split_folds": 5,
  "__xtrain_split_selection": 20,
  "__xtrain_random_seed": 24,
  "__xtrain_random_round": 3,
  "__xtrain_refit": true,
  "__xtrain_save_candidates": true
}
```

```bash
python spt-train.py static-example.json sample
```

The static domain defaults supply `WINDOWS = [1]`, `STEPS = [0]` and `CLUSTERS = [0]`. This task compares two input representations and four model configurations using five outer folds. To evaluate transfer to new groups, use `group_kfold` with a `Group` column, replacing `__xtrain_split_selection` with a suitable `__xtrain_split_selection_groups` count. The selected model and normalizer are saved for each target and fold.

### Battery voltage forecasting (UofM)

The [UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488) (Mohtat, Siegel, Stefanopoulou and Lee, 2021; CC BY 4.0; [DOI](https://doi.org/10.7302/7tw1-kc35)) is an example of temporal learning on physical measurements. Download `data.zip`; if using the full archive `5d86p0488.zip`, extract the nested `data.zip` first. From the repository root:

```bash
mkdir -p work/data/battery/UofM
unzip /path/to/data.zip data/01/cycling_wExpansion.csv -d work/data/battery/UofM
python spt-train.py uofm-voltage 1000 01
```

The [task](../spt.tasks/uofm-voltage.json) predicts the next voltage from historical current and voltage observations, with 350 Train, 100 Selection and 40 Validation positions and a window of ten records. Records are indexed from zero in their original order. At a cutoff of 1000, the final forecast concerns record 1001 when the required observations are available. Results are stored under `work/targets/uofm-voltage/01/1000/`.

### Financial OHLC forecasting

The [OHLC task](../spt.tasks/ohlc.json) compares historical price and volume representations using a local CSV and trading calendar:

```text
work/data/stock/ohlc/pool/
├── __date__.txt
└── _day_csv/
    └── sample.csv
```

The calendar contains one `YYYYMMDD` key per line; the CSV columns are `Date,Open,Close,High,Low,Volume`. Provide the corresponding observations before running:

```bash
python spt-train.py ohlc 20250530 sample
```

To enable independent evaluation, copy the task to `ohlc-eval.json`, override its three split counts and output root, then run `python spt-train.py ohlc-eval.json 20250530 sample`. The domain-specific OHLC adjustment uses Selection scores, not Validation errors, to resolve price-order constraints.

## Results and reproducibility

By default, each experiment is organized under its output root by symbol and cutoff (`all` for an unrestricted static task). Repeated runs use separate `run-*` directories; `current-run.txt` identifies the last successfully completed run. Multiple splits have separate `round-XXXX/fold-XXXX` directories and a `summary.csv` at the run level.

| Output | Content |
|---|---|
| `datasets*/` | Input and target tensors, split membership, actual sample keys, feature order, normalization state and temporal prediction origins |
| `models*/selection*.csv`, `models*/validation*.csv` | Static predictions and per-target error summaries |
| `models*/*_m_*.csv`, `models*/*_eval_*.csv` | Temporal Selection and independent evaluation predictions, with associated domain error summaries |
| `models*/*.pt`, `models*/*.joblib`, `models*/*.json` | Selected PyTorch weights or fitted scikit-learn estimators and associated metadata |
| `results*/*_p_*.csv` | Final temporal forecast and its origin |
| `models*/candidate_scores.csv` | Optional scores for every executed candidate and target, with model identity, trial, seed and fitting time |
| `models*/candidate_predictions.csv` | Optional per-sample Selection actuals and predictions, with keys and temporal origins where applicable |

Candidate records preserve the actual normalized values and scores used in Selection, before domain-specific post-processing. The two candidate tables are joined by `candidate_id` and `target`; group membership is available in the split metadata. Only executed trials are recorded, and only selected models are persisted. Candidate recording is optional because the prediction table grows with the candidate space and Selection size.

Final prediction tables are expressed in the original target units. Static output summaries use trimmed mean absolute error (TMAE), which is distinct from the configurable Selection criterion. For temporal models, the final checkpoint reflects the state after the applicable incremental and optional pseudo-label training stages. The common checkpoint loader `load_model_checkpoint(path_prefix)` restores the model and metadata; the backend prediction interface accepts the normalized input tensor. Load fitted estimators from trusted sources using a compatible software environment.

For reproducible research, retain the task and inherited configuration, data, domain functions, split and model seeds, software versions, hardware and execution settings. Complete candidate records also enable analysis of the selection process without repeating the original candidate fits.

## Research scope

sptBench provides an experimental foundation for studying data representations, model selection and supervised learning mechanisms across domains. Adaptive temporal representations, the stability of model selection, multi-view learning and collaboration between learning objectives are research topics; the current public implementation provides numerical regression and the comparative learning infrastructure described above.

## Citation and license

When using sptBench in research, cite the [repository](https://github.com/dominiquehli/sptBench) and identify the release or commit used. Cite the original datasets separately. The source code is distributed under the [BSD 2-Clause License](../LICENSE).
