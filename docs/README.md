# sptBench — Swarm Prediction Tensors

English · [Français](README.fr.md) · [中文](README.zh-CN.md)

**A declarative, modular research framework for temporal forecasting and comparative supervised learning.**

sptBench is designed to separate the definition of a learning experiment from its implementation. Researchers specify the data representation, candidate models and evaluation protocol through JSON task configurations, while the framework provides a common pipeline for dataset construction, training, model selection and evaluation. Different learning methods and representations can thus be investigated without rewriting the experimental infrastructure for each application.

The current implementation supports numerical regression on time series and static tabular data. It combines PyTorch neural networks and scikit-learn estimators within a common, target-wise model selection process. The framework is intended for research in which the choice of representation, learning method and evaluation protocol is itself part of the scientific question.

## Main features

- **Declarative experiments:** named feature schemas, historical windows, groups of related series, registered model configurations and random trials define the candidate space.
- **Modular architecture:** parameterized domain-specific functions (xfunc) are separated from the dataset, learning and evaluation infrastructure. Independent research projects can supply their own functions and task files.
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

`SYMBOL` identifies the series or data object. `INDEX` is the cutoff key. For static CSV data, a supplied cutoff retains records with keys up to that value. A pure scikit-learn task runs on CPU without CUDA. For CPU-only execution of tasks containing PyTorch models, use `CUDA_VISIBLE_DEVICES="" SPT_GPU=false` before the command. PyTorch otherwise expects a CUDA-capable GPU by default.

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

The [CPU script](../examples/run-cpu.sh) forces all four example experiments to run on CPU, even on a machine equipped with a GPU. The [GPU script](../examples/run-gpu.sh) uses CUDA for the three temporal forecasting experiments; the static supercapacitor experiment uses scikit-learn on CPU with two workers in both scripts. GPU execution requires a CUDA-capable GPU and a compatible PyTorch environment.

| Experiment | Protocol | Learning task |
|---|---|---|
| OHLC forecasting | Temporal | Forecast open, high, low and close prices |
| OHLC with independent evaluation | Temporal | Evaluate the selected models on subsequent observations |
| UofM battery voltage forecasting | Temporal | Predict the next voltage from historical current and voltage |
| Supercapacitor regression | Static | Compare feature representations and regression models for predicting specific capacitance |

The scripts provide the individual CLI invocations, including the task names, symbols and temporal cutoff keys. They can be used as starting points for running the examples separately. The task configurations define the candidate space and evaluation protocol, and the results are written under `work/`.

### Static supercapacitor regression

The supercapacitor example uses experimental tabular data, with material descriptors and current density as input variables and specific capacitance as the regression target. An electrode identifier in `Group` represents the experimental object. Group-based evaluation keeps measurements from the same electrode in the same partition within a fold and assesses generalization to other electrodes.

This example illustrates the static protocol, feature-schema comparison, heterogeneous scikit-learn model selection and independent evaluation. Inspect its task JSON for the actual feature subsets, model configurations and group partitioning parameters before extending the experiment. The static domain supplies `WINDOWS = [1]`, `STEPS = [0]` and `CLUSTERS = [0]`.

For a new static application, use the same domain configuration and declare the available numerical columns in `FEATURES_ALL`, the input schemas in `FEATURES`, and the numerical targets in `TARGETS`. Keep the integer record identifier and optional `Group` column separate from the numerical inputs and targets.

### Battery voltage forecasting (UofM)

The [UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488) (Mohtat, Siegel, Stefanopoulou and Lee, 2021; CC BY 4.0; [DOI](https://doi.org/10.7302/7tw1-kc35)) illustrates temporal learning on physical measurements. The repository includes an extract of the dataset; the source and license information are provided with the UofM example data.

The [voltage task](../spt.tasks/uofm-voltage.json) predicts the next voltage observation from the history of current and voltage. Records are indexed from zero in their original order. The example uses chronological prediction and incremental updates, with a separate independent evaluation interval. The bundled extract is sufficient to run the example; no separate dataset download is required.

### Financial OHLC forecasting

The [OHLC task](../spt.tasks/ohlc.json) compares historical price and volume representations using a bundled, anonymized daily price series and its trading calendar. The calendar contains one `YYYYMMDD` key per line; the CSV columns are `Date,Open,Close,High,Low,Volume`.

The two OHLC experiments illustrate ordinary temporal forecasting and forecasting with an independent evaluation interval. Both reuse the same data and domain functions. The domain-specific OHLC adjustment uses Selection scores, not Validation errors, to resolve price-order constraints.

When `TARGETS` includes `Open`, `High`, `Low` and `Close`, the built-in stock output function also generates candlestick comparisons for Selection and, when available, Validation. Each figure displays actual OHLC above predicted OHLC on shared date and price axes, using the same jointly finite observations and the adjusted predictions saved in the corresponding CSV. Candle direction is determined by Close relative to Open, with a neutral color when they are equal.

By default, rising candles are red and falling candles are green. To use green for rising candles and red for falling candles, add the following task override:

```json
{
  "__xfunc_domain_output": "output_day_predictions:color=green"
}
```

## Results and reproducibility

By default, each experiment is organized under its output root by symbol and cutoff (`all` for an unrestricted static task). Repeated runs use separate `run-*` directories; `current-run.txt` identifies the last successfully completed run. Multiple splits have separate `round-XXXX/fold-XXXX` directories and a `summary.csv` at the run level.

| Output | Content |
|---|---|
| `datasets*/` | Input and target tensors, split membership, actual sample keys, feature order, normalization state and temporal prediction origins |
| `models*/selection*.csv`, `models*/validation*.csv` | Static predictions and per-target error summaries |
| `models*/*_m_*.csv`, `models*/*_eval_*.csv` | Temporal Selection and independent evaluation predictions, with associated domain error summaries |
| `models*/*_ohlc_selection_*.png`, `models*/*_ohlc_validation_*.png` | Stock OHLC comparisons, with actual and predicted candlesticks on shared axes |
| `models*/*.pt`, `models*/*.joblib`, `models*/*.json` | Selected PyTorch weights or fitted scikit-learn estimators and associated metadata |
| `results*/*_p_*.csv` | Final temporal forecast and its origin |
| `models*/candidate_scores.csv` | Optional scores for every executed candidate and target, with model identity, trial, seed and fitting time |
| `models*/candidate_predictions.csv` | Optional per-sample Selection actuals and predictions, with keys and temporal origins where applicable |

Candidate records preserve the actual normalized values and scores used in Selection, before domain-specific post-processing. The two candidate tables are joined by `candidate_id` and `target`; group membership is available in the split metadata. Only executed trials are recorded, and only selected models are persisted. Candidate recording is optional because the prediction table grows with the candidate space and Selection size.

Final prediction tables are expressed in the original target units. Static output summaries use trimmed mean absolute error (TMAE), which is distinct from the configurable Selection criterion. For temporal models, the final checkpoint reflects the state after the applicable incremental and optional pseudo-label training stages. The common checkpoint loader `load_model_checkpoint(path_prefix)` restores the model and metadata; the backend prediction interface accepts the normalized input tensor. Load fitted estimators from trusted sources using a compatible software environment.

For reproducible research, retain the task and inherited configuration, data, domain functions, split and model seeds, software versions, hardware and execution settings. Complete candidate records also enable analysis of the selection process without repeating the original candidate fits.

## Agentic experimentation

The declarative interface is also intended for coding agents such as Codex. An agent can translate a research question into task JSON, execute the CLI and analyze the structured results, without reimplementing the common learning pipeline. The same interface is used for human-directed and agent-assisted experiments; no dedicated agent API or graphical interface is required.

The [research agent guide](AGENTS.md) describes the recommended workflow, the configuration and extension boundaries, and the experimental protocol. Ask the agent to read this guide and the present README at the beginning of a research session.

A typical workflow is:

1. Give the agent access to the repository and the research data. Ask it to read the guide, the relevant task configurations, domain defaults, model registry and xfunc interfaces.
2. Define the research objective, data partitioning protocol and computational budget. The agent prepares task JSON files specifying feature schemas, candidate models, random trials and execution parallelism, with local xfunc extensions only where needed.
3. Run the bundled examples using `./examples/run-cpu.sh` or `./examples/run-gpu.sh` to become familiar with the workflow. For new experiments, run `spt-train.py` from the research workspace. Enable `__xtrain_save_candidates` when the analysis requires all candidate scores or predictions rather than only the selected models.
4. Analyze the results, split metadata and candidate records. Iterate on the research design using development data, reserving independent Validation for evaluating the finalized design.

For example, the following instruction can be given to a coding agent:

> Read `docs/AGENTS.md`, `docs/README.md` and the relevant source files. Starting from the bundled supercapacitor example, inspect the dataset and its task configuration. Design a comparative experiment with several feature schemas and registered regression models, using group-aware splits to keep measurements from each electrode together. Use fixed split and model seeds, enable candidate records and set `:threads` according to the available CPU and memory. Execute the experiment, report the actual candidate counts and selected models, and analyze the Selection scores by feature schema and model family. Evaluate the finalized design on independent Validation data. Save the task, run paths and analysis in a separate research workspace. Use the existing learning engine and do not modify its source code.

This workflow separates experimental design from execution. Increasing the candidate space generally requires changes to the specification rather than additional training code, while the common engine handles candidate scheduling, model selection and result persistence. The agent may generate analysis scripts, tables and figures directly from the saved results. The researcher remains responsible for the scientific question, evaluation protocol and interpretation of the results.

## Research scope

sptBench provides an experimental foundation for studying data representations, model selection and supervised learning mechanisms across domains. Adaptive temporal representations, the stability of model selection, multi-view learning and collaboration between learning objectives are research topics; the current public implementation provides numerical regression and the comparative learning infrastructure described above.

## Citation and license

When using sptBench in research, cite the [repository](https://github.com/dominiquehli/sptBench) and identify the release or commit used. Cite the original datasets separately. The source code is distributed under the [BSD 2-Clause License](../LICENSE).
