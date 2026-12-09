# sptBench — Swarm Prediction Tensors

English · [Français](README.fr.md) · [中文](README.zh-CN.md)

**A declarative, modular research framework for temporal forecasting and comparative supervised learning.**

sptBench is designed to separate the definition of a learning experiment from its implementation. Researchers specify the data representation, candidate models and evaluation protocol through JSON task configurations, while the framework provides a common pipeline for dataset construction, training, model selection and evaluation. Different learning methods and representations can thus be investigated without rewriting the experimental infrastructure for each application.

The current implementation supports numerical regression (including multiple targets) and single-target binary or multiclass classification on time series and static tabular data. It combines PyTorch neural networks, scikit-learn estimators and optional XGBoost within a common model selection process. The framework is intended for research in which the choice of representation, learning method and evaluation protocol is itself part of the scientific question.

## Main features

- **Declarative experiments:** named feature schemas, historical windows, groups of related series, registered model configurations and random trials define the candidate space.
- **Modular architecture:** parameterized domain-specific functions (xfunc) are separated from the dataset, learning and evaluation infrastructure. Independent research projects can supply their own functions and task files.
- **Two learning objectives and two protocols:** regression and classification, each with incremental temporal forecasting or static learning with frozen predictions and optional refitting.
- **Flexible evaluation:** chronological, rolling, random, group, K-fold and group K-fold data splitting, with a separate selection phase and independent evaluation phase.
- **Heterogeneous model selection:** 44 objective-specific model configurations, including neural networks, linear models, kernel methods, Gaussian processes, nearest neighbours, probabilistic classifiers and tree-based methods.
- **Efficient execution:** deterministic candidates are fitted once per configuration and split; static CPU candidates can be evaluated in parallel with ordered model selection.
- **Reproducible experiments:** configurable seeds, integer record keys, split and normalization metadata, model checkpoints and optional complete candidate scores and predictions.

## Architecture and candidate space

```mermaid
flowchart TD
    A[Data and domain functions] --> C[Dataset construction and splitting]
    B[JSON task: objective and protocol] --> C
    C --> D[Candidate space]
    D --> E[Temporal protocol]
    D --> F[Static protocol]
    E --> G[PyTorch]
    F --> H[PyTorch, scikit-learn, optional XGBoost]
    G --> I[Selection by target]
    H --> I
    I --> J[Independent evaluation]
    I --> K[Optional candidate records]
    J --> L[Predictions and model checkpoints]
```

For each forecast offset and data split, the experimental space is defined by the combination of related-series groups, window lengths, feature schemas, model configurations and random trials. The framework trains the candidates and selects a model for each target using the configured Selection score. In regression, different targets may use different representations, model families and random initializations.

The common dataset interface uses numerical input tensors of shape `(N, W, F)`, where `N` is the sample count, `W` the window length and `F` the number of input features. Regression uses numerical target tensors and predictions of shape `(N, D)`, where `D` is the number of targets. The scikit-learn regression backend flattens each input window and fits an independent estimator for each target; neural networks retain their native multi-output structure. Classification uses one integer target per sample, encoded as an `int64` tensor of shape `(N, 1)`, and returns a probability matrix of shape `(N, K)` for `K` declared classes. PyTorch classifiers use K logits and cross-entropy training, with softmax at prediction time; traditional classifiers use their native probability interface.

For static learning, `WINDOWS = [1]`, `STEPS = [0]` and `CLUSTERS = [0]`, reducing the candidate space to feature schemas, models and random trials. Deterministic models need only one trial.

### Learning objectives

`:objective` is independent of `:protocol` and `:mode`. The default objective is `regression`; `classification` supports a single target with binary or multiclass integer labels. Declare the class space and order explicitly using `CLASSES`, for example `[-1, 0, 1]`. Labels are encoded into consecutive integer indices, without target normalization, imputation or floating-point conversion of the original labels. Probability column `probability_i` corresponds to `CLASSES[i]`; prediction is the class with maximum probability, with ties resolved in declared class order. Every effective initial Train partition must contain all declared classes; Selection and Validation may contain subsets. Classification targets are excluded from input schemas, including in temporal learning. Domain functions may construct separate, causally available historical features. Mixed regression/classification targets and multiple classification targets are future extensions.

## Learning protocols

The three data partitions are named **Train**, **Selection** and **Validation**. Validation is the independent evaluation partition; model selection uses only Selection scores. The learning protocol determines how the models use each partition.

| Phase | Temporal (`temporal`) | Static (`static`) |
|---|---|---|
| Train | Initial supervised training of each candidate | Fit each candidate |
| Selection | Predict, observe and update each candidate; select by target | Predict with frozen parameters; select by target |
| Optional refit | — | Refit selected configurations and normalization on Train + Selection |
| Validation | Predict, observe and update selected models only | Evaluate selected models with frozen parameters |
| Final stage | Final forecast; optional prior pseudo-label training for regression only | Save selected or refitted models |

Temporal evaluation is prequential: each prediction precedes the corresponding observation and update. The selected model identity is fixed, while its parameters may evolve. The static protocol instead evaluates fixed fitted models. When static refitting is enabled, the winning configurations are fitted again from initialization, with the selected seeds and a normalizer fitted on Train + Selection.

Temporal learning uses ordered integer time keys, such as `YYYYMMDD` for daily financial observations or a record index for battery measurements. `WINDOWS` specifies the historical input length and `STEPS` the forecast offset in record positions. A one-record-ahead forecast does not necessarily correspond to a fixed physical-time interval. Prediction origins are checked against the availability of observed labels and normalization information. Rolling temporal experiments use `STEPS = [1]`.

For temporal classification, pseudo-label training is disabled; explicitly enabling it is an error. Class labels become available at their own record keys, and missing labels exclude only the corresponding supervised samples. In chronological forecasting without Validation, the existing protocol ends at the last observed target label; use the recorded forecast origin when labels are missing at the end of the data.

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

Normalization parameters are fitted independently for each split using Train records in static learning and observations available at the first planned Selection prediction origin in temporal learning. Classification normalizes numerical inputs only. Validation data are excluded from model selection and static refitting. A Validation count of zero disables independent evaluation in holdout protocols.

## Model library

The registry contains 22 regression configurations and 22 classification configurations, for 44 objective × model pairs. The four PyTorch configurations support both protocols for both objectives; traditional estimators are currently reserved for Static. The default regression candidate list remains `GRU:32:1` and `TCN:64-64:2:1-2`; classification requires an explicit `MODELS` list. Model names are resolved within the selected objective.

### Regression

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

### Classification

| Family | Registered configurations |
|---|---|
| GRU | `GRU:32:1` |
| Temporal convolutional network | `TCN:64-64:2:1-2` |
| Multilayer perceptron | `MLP:32-16`, `MLP:64-32` |
| Logistic regression | `Logistic:0.1`, `Logistic:1`, `Logistic:10` |
| Random forest | `RF:200:4`, `RF:200:none` |
| Extra Trees | `ET:200:4`, `ET:200:none` |
| Support vector classification | `SVC:rbf:1`, `SVC:rbf:10`, `SVC:rbf:100` |
| Gaussian process classification | `GPC:RBF`, `GPC:Matern32` |
| Nearest neighbours | `KNN:3`, `KNN:5` |
| Gaussian naive Bayes | `GNB` |
| Decision tree | `DT:4`, `DT:none` |
| XGBoost (optional) | `XGB:500:6` |

Of the 22 regression configurations, 14 are deterministic and 8 stochastic; of the 22 classification configurations, 8 are deterministic and 14 stochastic. The four neural network configurations are stochastic for both objectives.

Each family in `nn/`, `regressor/` or `classifier/` owns its factories, parameters, supported protocols and any special seed, metadata or dependency handling. The [model pool](../spt/__spt__/model/pool.py) composes those configurations. The generic Backend fits, predicts, copies and restores the models selected by the task’s ordered `MODELS` list. Deterministic models run once per configuration and split; stochastic models use the specified trials. Training losses are distinct from Selection measures. PyTorch uses `mse` or `huber` for regression and `cross_entropy` for classification; traditional estimators use their native fitting procedures. Selection minimizes the finite candidate score, with ties resolved in declaration order. Regression measures (default `mse`, also `rmse`, `r2_loss`, etc.) operate on normalized targets. Classification measures (default `log_loss`, also `accuracy_loss`, `balanced_accuracy_loss`, `f1_macro_loss`) receive encoded class indices of shape `(N,)` and full probability matrices of shape `(N, K)`. Local measures may use the same objective-specific interface.

## Task configuration and external extensions

Configuration is inherited in the following order, with later levels replacing earlier values for each key:

```text
Domain / field / level defaults → Mode defaults → Task JSON
```

Lists and dictionaries are replaced as a whole. Domain defaults are stored under `spt.tasks/__domain__/`. The task may be an existing JSON file specified by absolute or relative path; otherwise sptBench looks for its name (with or without `.json`) under `spt.tasks/`.

| Setting | Meaning |
|---|---|
| `:objective` | `regression` (default) or `classification` |
| `:protocol` | `temporal` (default) or `static` |
| `:mode` | `basic` |
| `:pool`, `:root` | Input data and output root paths |
| `_INDEX` | Integer record-key column |
| `FEATURES_ALL` | Available numerical features and target columns |
| `FEATURES` | Named input feature subsets |
| `TARGETS` | Numerical regression targets or one integer classification target; excluded from static and classification input schemas |
| `CLASSES` | Ordered list of at least two distinct integer class labels for classification |
| `CLUSTERS`, `WINDOWS`, `STEPS` | Related-series groups, history lengths and forecast offsets |
| `MODELS` | Ordered list of model names registered for the objective and protocol; explicit for classification |
| `__xtrain_split_train`, `__xtrain_split_selection`, `__xtrain_split_validation` | Planned record counts for holdout splits; optional matching record counts for Train and Validation in K-fold splits |
| `__xtrain_split_train_groups`, `__xtrain_split_selection_groups`, `__xtrain_split_validation_groups` | Group counts for `group`; only Selection group count for `group_kfold` |
| `__xtrain_split_folds` | Number of outer folds (default 5) |
| `__xtrain_split_rounds`, `__xtrain_split_seed` | Split repetitions and base split seed (defaults 1 and 24) |
| `__xtrain_split_advance`, `__xtrain_split_expanding` | Rolling advance in records and expanding Train option |
| `__xtrain_random_round`, `__xtrain_random_seed` | Model trials and base model seed (default seed 24; `null` allows unseeded trials) |
| `__xtrain_refit` | Optional static refit (default `false`, requires a fixed model seed) |
| `__xtrain_pseudo_label` | Optional pseudo-label training before the final temporal regression forecast; disabled for classification |
| `__xtrain_normalizer` | `standard` (or `default`), `minmax`, `log1p`, `disable` |
| `__xtrain_loss_function` | PyTorch loss: `mse` or `huber` for regression, `cross_entropy` for classification |
| `__xfunc_global_measure` | Shared Selection criterion to minimize; objective-specific interface |
| `__xtrain_save_candidates` | Save all executed candidate scores and Selection predictions (default `false`) |
| `:threads` | Execution parallelism; see below |

For `kfold`, specify the Selection record count; for `group_kfold`, specify the Selection group count. Train and Validation sizes are inferred from the outer fold unless matching record counts are explicitly supplied. Ordered splits use one split round. The split seed and model seed are independent; their respective round or trial indices are added to the base seed.

When reusing domain defaults for a different objective, inspect the inherited loss, measure and pseudo-label settings. For example, a battery classification task overrides inherited regression settings with `cross_entropy`, `log_loss` and `false`, respectively.

Domain functions handle loading, temporal alignment and domain-specific processing. The xfunc loader first looks in the current working directory's `__xfunc__/` package, then in `spt/__xfunc__/`. The lookup is function-level: a project may override one function and continue to use other built-in functions. Global measures are exposed at the package root; domain functions are exposed under `__xfunc__/train/<domain>/`. Local functions can use package-relative imports. The selected domain still requires an existing domain default configuration. Relative `:pool` and `:root` paths are resolved from the sptBench repository, so absolute paths are convenient for external projects.

The shared training entry point is `spt.train.train()`. Built-in and local domain xfunc are independent implementations. They may use public configuration, I/O and the domain-independent [Dataset module](../spt/__xfunc__/train/dataset.py) for normalization, alignment and windows. Use the resolver for configurable functions such as Adjustment and Plot. Keep domain-specific parsing in the domain implementation. Temporal classification passes encoded `class_labels` separately and uses generic classification output.

### Parameterized xfunc

Both built-in and local xfunc declarations accept optional named parameters:

```text
function_name:key=value:key=value
```

For example, the following task override configures a robust Selection measure that discards the two largest absolute residuals before computing MSE:

```json
{
  "__xfunc_global_measure": "mse_robust:k=2"
}
```

Another possible Selection criterion is `tmae:trim=0.1`. Parameter values may be strings, integers, floating-point numbers, booleans (`true`, `false`) or `null`. Use a double-quoted string for values containing `:` or `=` (escaping the quotes within the enclosing JSON string). Parameters are bound by keyword to the resolved function; function names without parameters retain their original semantics. The local-first lookup order is unchanged, and invalid parameters are reported rather than causing a fallback to the built-in function. The complete measure declaration, including its parameters, is retained in checkpoint metadata and candidate scores.

For stock plotting, the companion recovery function is resolved by appending `_recovery` to the base plot function name; parameters bound to the plot function are not automatically passed to its recovery function.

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

`SYMBOL` identifies the series or data object. The CLI passes `INDEX` verbatim as `spt.task.cfg.SPT_INDEX` to the domain loader. Stock interprets compact or dashed dates, battery interprets a record position or key, and local loaders can interpret identifiers such as `event-001928`. Dataset record keys are integers used after loading for ordering and alignment. The path layer encodes unsuitable directory names. An omitted Static index uses `all`. For static CSV data, a supplied cutoff retains records with keys up to that value. A pure scikit-learn task runs on CPU without CUDA. For CPU-only execution of tasks containing PyTorch models, use `CUDA_VISIBLE_DEVICES="" SPT_GPU=false` before the command. PyTorch otherwise expects a CUDA-capable GPU by default.

XGBoost is an optional dependency used only by the static classifier `XGB:500:6`. Install it with `python -m pip install xgboost` if that configuration is required. The other models and all bundled examples use the base dependencies.

### Parallel candidate execution

In Static tasks containing scikit-learn candidates, explicitly setting `:threads` above 1 enables process-based parallelism across feature schemas, model configurations and trials. Traditional models are fitted in CPU workers with one native computational thread per worker. In mixed tasks, one execution slot is reserved for the main process running PyTorch models. The process pool is reused across folds; pending results are bounded and consumed in declaration order. Temporal and PyTorch-only tasks retain their existing execution mechanism. `:threads = 1` is the serial option. Fixed seeds preserve the candidate ordering and random-trial assignment; for numerical comparisons, also keep the native computational thread settings, software and hardware consistent.

## Application examples

The repository includes application datasets under [`examples/`](../examples/) and their task configurations under [`spt.tasks/`](../spt.tasks/). After installing the dependencies and activating the Python environment, run either of the following commands from the repository root:

```bash
./examples/run-cpu.sh
```

```bash
./examples/run-gpu.sh
```

The [CPU script](../examples/run-cpu.sh) forces all six example experiments to run on CPU, even on a machine equipped with a GPU. The [GPU script](../examples/run-gpu.sh) uses CUDA for the four temporal forecasting experiments; the static supercapacitor and Iris experiments use scikit-learn on CPU with two workers in both scripts. GPU execution requires a CUDA-capable GPU and a compatible PyTorch environment.

| Experiment | Objective | Protocol | Learning task |
|---|---|---|---|
| OHLC forecasting | Regression | Temporal | Forecast open, high, low and close prices |
| OHLC with independent evaluation | Regression | Temporal | Evaluate selected models on subsequent observations |
| UofM battery voltage forecasting | Regression | Temporal | Predict the next voltage from historical current and voltage |
| Supercapacitor regression | Regression | Static | Compare representations and regressors for specific capacitance |
| Iris species classification | Classification | Static | Predict one of three species from flower measurements |
| OHLC direction classification | Classification | Temporal | Predict next-record closing-price direction |

The following commands reproduce the individual tasks in the two scripts. Run them from the repository root with the Python environment activated. For a CPU-only PyTorch run, prefix the corresponding `python` command with `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`. The two bundled scripts already configure the execution environment.

| Task configuration | Command (after `python spt-train.py`) | Train / Selection / Validation | Initial candidate fits per split |
|---|---|---|---:|
| [`ohlc.json`](../spt.tasks/ohlc.json) | `ohlc 20250530 sample` | 29 / 6 / 0 records | 4 |
| [`ohlc-eval.json`](../spt.tasks/ohlc-eval.json) | `ohlc-eval 20250530 sample` | 29 / 6 / 20 records | 4 |
| [`uofm-voltage.json`](../spt.tasks/uofm-voltage.json) | `uofm-voltage 1000 01` | 350 / 100 / 40 records | 6 |
| [`supercapacitor.json`](../spt.tasks/supercapacitor.json) | `supercapacitor sample` | 41–42 / 14 / 13–14 electrodes, 5 folds | 8 |
| [`iris.json`](../spt.tasks/iris.json) | `iris sample` | 100 / 20 / 30 records, 5 folds | 8 |
| [`ohlc-direction.json`](../spt.tasks/ohlc-direction.json) | See the local-workspace command below | 60 / 10 / 20 records | 4 |

These are planned partition sizes and initial candidate fits, excluding temporal incremental updates and static refits. All task outputs are written under `work/targets/<task>/`.

### Static supercapacitor regression

The supercapacitor example uses 435 experimental records from 69 electrodes, with material descriptors and current density as input variables and specific capacitance as the regression target. An electrode identifier in `Group` represents the experimental object. Group-based evaluation keeps measurements from the same electrode in the same partition within a fold and assesses generalization to other electrodes.

This example illustrates the static protocol, feature-schema comparison, heterogeneous scikit-learn model selection and independent evaluation. Inspect its task JSON for the actual feature subsets, model configurations and group partitioning parameters before extending the experiment. The static domain supplies `WINDOWS = [1]`, `STEPS = [0]` and `CLUSTERS = [0]`.

For a new static regression application, use the same domain configuration and declare the available numerical columns in `FEATURES_ALL`, the input schemas in `FEATURES`, and the numerical targets in `TARGETS`. Keep the integer record identifier and optional `Group` column separate from the numerical inputs and targets.

### Battery voltage forecasting (UofM)

The [UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488) (Mohtat, Siegel, Stefanopoulou and Lee, 2021; CC BY 4.0; [DOI](https://doi.org/10.7302/7tw1-kc35)) illustrates temporal learning on physical measurements. The repository includes the first 5,000 records of cell 01; the [source and license information](../examples/uofm/README.md) accompanies the extract.

The [voltage task](../spt.tasks/uofm-voltage.json) predicts the next voltage observation from the history of current and voltage. Records are indexed from zero in their original order. The example uses chronological prediction and incremental updates, with a separate independent evaluation interval. The bundled extract is sufficient to run the example; no separate dataset download is required.

### Financial OHLC forecasting

The [OHLC task](../spt.tasks/ohlc.json) compares historical price and volume representations using a bundled, anonymized daily price series (745 records from 2024-01-02 through 2026-11-30) and its trading calendar. Dates in the calendar may be written as `YYYYMMDD` or `YYYY-MM-DD`; the CSV columns are `Date,Open,Close,High,Low,Volume`.

The two OHLC experiments illustrate ordinary temporal forecasting and forecasting with an independent evaluation interval. Both reuse the same data and domain functions. The domain-specific OHLC adjustment uses Selection scores, not Validation errors, to resolve price-order constraints.

When `TARGETS` includes `Open`, `High`, `Low` and `Close`, the built-in stock output function also generates candlestick comparisons for Selection and, when available, Validation. Each figure displays actual OHLC above predicted OHLC on shared date and price axes, using the same jointly finite observations and the adjusted predictions saved in the corresponding CSV. Candle direction is determined by Close relative to Open, with a neutral color when they are equal.

By default, rising candles are red and falling candles are green. To use green for rising candles and red for falling candles, add the following task override:

```json
{
  "__xfunc_domain_output": "output_day_predictions:color=green"
}
```

### Static Iris species classification

The [Iris task](../spt.tasks/iris.json) uses the 150 records supplied by scikit-learn, with four measurements and three species. The [source and citation information](../examples/iris/README.md) accompanies the dataset. The task compares petal-only and full-flower representations with logistic regression, KNN, Gaussian naive Bayes and a decision tree. Five outer folds each contain 100 Train, 20 Selection and 30 Validation records, with static refitting and complete candidate records enabled. The experiment illustrates multiclass probabilities and model selection across feature schemas.

### Temporal OHLC direction classification

The [direction task](../spt.tasks/ohlc-direction.json) reuses the bundled OHLC data and calendar. Its [local xfunc](../examples/ohlc-direction/__xfunc__/train/stock/__init__.py) defines `Direction[t]` as 1 if `Close[t] > Close[t-1]`, and 0 otherwise, with missing labels when either price is missing. The label is available at record t, so `STEPS = [1]` predicts the direction of the next record using only historical features. Two feature schemas (prices alone or prices and volume), GRU and MLP candidates, and chronological partitions of 60/10/20 records illustrate temporal binary classification. To execute this task separately, use its local working directory:

```bash
(cd examples/ohlc-direction && python ../../spt-train.py ohlc-direction 20250530 sample)
```

For CPU-only execution, set `CUDA_VISIBLE_DEVICES="" SPT_GPU=false` as for other PyTorch tasks. The experiment writes predicted classes, both class probabilities and prediction origins.

## Results and reproducibility

By default, each experiment is organized under its output root by symbol and cutoff (`all` for an unrestricted static task). Repeated runs use separate `run-*` directories; `current-run.txt` identifies the last successfully completed run. Multiple splits have separate `round-XXXX/fold-XXXX` directories and a `summary.csv` at the run level.

| Output | Content |
|---|---|
| `datasets*/` | Input and target tensors, split membership, actual sample keys, feature order, normalization state, class encoding and temporal prediction origins as applicable |
| `models*/selection*.csv`, `models*/validation*.csv` | Static and temporal classification predictions and metric summaries; static regression predictions and error summaries |
| `models*/*_m_*.csv`, `models*/*_eval_*.csv` | Temporal regression Selection and independent evaluation predictions, with domain error summaries |
| `models*/*_ohlc_selection_*.png`, `models*/*_ohlc_validation_*.png` | Stock OHLC comparisons, with actual and predicted candlesticks on shared axes |
| `models*/*.pt`, `models*/*.joblib`, `models*/*.json` | Selected PyTorch weights or fitted traditional estimators and associated metadata |
| `results*/*_p_*.csv`, `results*/forecast_s*.csv` | Final temporal regression or classification forecast and its origin |
| `models*/candidate_scores.csv` | Optional scores for every executed candidate and target, with model identity, trial, seed and fitting time |
| `models*/candidate_predictions.csv` | Optional per-sample Selection actuals and predictions, complete class probabilities for classification, keys and temporal origins where applicable |

Candidate records preserve the values and scores used in Selection, before domain-specific post-processing. Regression records contain normalized target values; classification records contain original class labels, decoded predictions and complete probabilities in declared class order. Join the two candidate tables by `candidate_id` and `target` within each run or fold; group membership and class encoding are available in the metadata. Only executed trials are recorded, and only selected models are persisted. Candidate recording is optional because the prediction table grows with the candidate space and Selection size.

Final regression prediction tables are expressed in the original target units. Static regression summaries use trimmed mean absolute error (TMAE). Classification uses Accuracy, Balanced Accuracy (mean recall of observed classes), Macro F1 (all declared classes, zero for undefined class scores) and Log Loss (all declared classes), distinct from the configurable Selection criterion. Static classification saves `selection.csv` and, when available, `validation.csv`; temporal classification uses `selection_s{step}.csv`, `validation_s{step}.csv` and `forecast_s{step}.csv`. Corresponding phase metric summaries use `_error.csv`. The final temporal checkpoint reflects the applicable incremental and optional regression pseudo-label stages. The common checkpoint loader `load_model_checkpoint(path_prefix)` restores the model and metadata; the backend prediction interface accepts normalized input tensors and returns regression values or full class probabilities. Class order and encoding are saved in metadata. Load fitted estimators from trusted sources using a compatible software environment.

For example, the first OHLC direction run writes `work/targets/ohlc-direction/sample/20250530/models_basic/validation_s1.csv` and `work/targets/ohlc-direction/sample/20250530/results_basic/forecast_s1.csv`. The classification phase CSV begins with the record key, optional `origin`, `actual`, `prediction`, and the ordered `probability_i` columns. The forecast CSV contains `origin`, `step`, `prediction` and the probability columns. The historical temporal regression filenames remain domain-specific for compatibility.

For reproducible research, retain the task and inherited configuration, data, domain functions, split and model seeds, software versions, hardware and execution settings. Complete candidate records also enable analysis of the selection process without repeating the original candidate fits.

## Agentic experimentation

The declarative interface is also intended for coding agents such as Codex. An agent can translate a research question into task JSON, execute the CLI and analyze the structured results, without reimplementing the common learning pipeline. The same interface is used for human-directed and agent-assisted experiments; no dedicated agent API or graphical interface is required.

The [research agent guide](AGENTS.md) describes the recommended workflow, the configuration and extension boundaries, and the experimental protocol. Ask the agent to read this guide and the present README at the beginning of a research session.

A typical workflow is:

1. Give the agent access to the repository and the research data. Ask it to read the guide, the relevant task configurations, domain defaults, model registry and xfunc interfaces.
2. Define the research question, learning objective, data partitioning protocol and computational budget. The agent prepares task JSON files specifying feature schemas, candidate models, random trials and execution parallelism, with local xfunc extensions only where needed.
3. Run the bundled examples using `./examples/run-cpu.sh` or `./examples/run-gpu.sh` to become familiar with the workflow. For new experiments, run `spt-train.py` from the research workspace. Enable `__xtrain_save_candidates` when the analysis requires all candidate scores or predictions rather than only the selected models.
4. Analyze the results, split metadata and candidate records. Iterate on the research design using development data, reserving independent Validation for evaluating the finalized design.

For example, the following instruction can be given to a coding agent:

> Read `docs/AGENTS.md`, `docs/README.md` and the relevant source files. Starting from the bundled supercapacitor example, inspect the dataset and its task configuration. Design a comparative experiment with several feature schemas and registered regression models, using group-aware splits to keep measurements from each electrode together. Use fixed split and model seeds, enable candidate records and set `:threads` according to the available CPU and memory. Execute the experiment, report the actual candidate counts and selected models, and analyze the Selection scores by feature schema and model family. Evaluate the finalized design on independent Validation data. Save the task, run paths and analysis in a separate research workspace. Use the existing learning engine and do not modify its source code.

This workflow separates experimental design from execution. Increasing the candidate space generally requires changes to the specification rather than additional training code, while the common engine handles candidate scheduling, model selection and result persistence. The agent may generate analysis scripts, tables and figures directly from the saved results. The researcher remains responsible for the scientific question, evaluation protocol and interpretation of the results.

## Research scope

sptBench provides an experimental foundation for studying data representations, model selection and supervised learning mechanisms across domains. The current public implementation covers regression and single-target classification under the temporal and static protocols described above. Adaptive temporal representations, model selection stability, multi-view learning and collaboration between learning objectives are research topics.

## Citation and license

When using sptBench in research, cite the [repository](https://github.com/dominiquehli/sptBench) and identify the release or commit used. Cite the original datasets separately. The source code is distributed under the [BSD 2-Clause License](https://github.com/dominiquehli/sptBench/blob/3aa4ad24d21d8a79feab5e16e90496e7bf06780a/LICENSE).
