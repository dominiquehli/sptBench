# sptBench — Swarm Prediction Tensors

English · [Français](README.fr.md) · [中文](README.zh-CN.md)

**A declarative, modular research framework for time series forecasting and comparative learning experiments.**

sptBench was developed to facilitate systematic experiments with time series learning methods without repeatedly
rewriting the data preparation, training and evaluation pipeline. Experiments are specified through JSON task
configurations, allowing different input features, historical windows, groups of related time series, model
architectures and random initializations to be investigated within a common framework.

The current implementation focuses on numerical regression, incremental learning and target-wise model selection.
Financial and battery time series illustrate how the same learning infrastructure can be applied to different domains.
sptBench also provides a foundation for research on temporal representations and collaborative learning.

## Main features

- **Declarative experiments:** domain defaults, named feature subsets and task-specific parameters define the
  experimental space.
- **Modular architecture:** domain-specific data preparation and output processing are separated from reusable model
  implementations and training routines.
- **Flexible inputs and outputs:** multivariate inputs, single- or multi-output regression, multiple historical window
  lengths and candidate groups of related series.
- **Systematic model comparison:** GRU and TCN candidates, configurable random trials and selection of the
  best-performing candidate for each target.
- **Incremental learning:** initial training followed by chronological prediction, observation and model updates.
- **Independent prequential evaluation:** a separate evaluation interval after model selection, with continued
  incremental learning.
- **Reproducible experiments:** configurable random seeds, integer time indices, sample metadata, model checkpoints and
  numerical results saved without display rounding.

## Architecture and learning workflow

```mermaid
flowchart TD
    A[Domain data] --> C[Dataset construction]
    B[JSON task configuration] --> C
    C --> D[Candidate model space]
    D --> E[Cold training]
    E --> F[Warm training for all candidates]
    F --> G[Target-wise model selection]
    G --> H{Independent evaluation enabled?}
    H -- Yes --> I[Incremental evaluation of selected models]
    H -- No --> J[Optional pseudo-label training]
    I --> J
    J --> K[Final prediction]
    G --> L[Selection results]
    I --> M[Evaluation results]
    K --> N[Predictions and checkpoints]
```

For each forecast horizon, the candidate space combines groups of related series, window lengths, feature schemas,
registered model configurations and random trials. Each candidate is trained independently, possibly with several
regression outputs. Selection is then performed separately for each prediction target using its configured error
measure. Consequently, different targets can use different selected models.

The common pipeline uses fixed-length input tensors of shape `(batch, window, features)` and produces regression outputs
of shape `(batch, targets)`. The model registry currently includes GRU and TCN; additional architectures can be
integrated through the model factory.

### Time indices

The common pipeline uses ordered integer time indices. Their meaning is defined by the data domain: `YYYYMMDD` for daily
financial observations, or a record index for the battery example. This separates sample alignment and ordering from
calendar or physical-time interpretation.

`WINDOWS` describes the historical input length and `STEPS` the forecast offset on the corresponding time axis. A
one-record-ahead forecast is not necessarily a forecast at a fixed physical-time interval.

## Task configuration

Task files are located in `spt.tasks/`. Configuration is inherited in the following order, with later levels overriding
earlier ones:

```text
Domain / field / level defaults → Mode defaults → Task JSON
```

Each key is overridden as a whole; lists and dictionaries are not recursively merged. `FEATURES_ALL` explicitly defines
the available feature space, whereas `FEATURES` defines the experimental input subsets. Prediction targets are
independent of the selected input subset; in the current regression pipeline, the target variables must be defined in
`FEATURES_ALL`.

| Setting                 | Meaning                                                                                  |
|-------------------------|------------------------------------------------------------------------------------------|
| `FEATURES_ALL`          | Complete feature space of the effective task                                             |
| `FEATURES`              | Named input feature subsets (schemas)                                                    |
| `TARGETS`               | Numerical variables to predict                                                           |
| `CLUSTERS`              | Candidate groups of related time series; `0` uses the target series alone                |
| `WINDOWS`               | Candidate historical window lengths                                                      |
| `STEPS`                 | Forecast offsets                                                                         |
| `__xtrain_random_round` | Number of random initialization trials per candidate configuration                       |
| `__xtrain_random_seed`  | Base random seed (`24` by default for stock tasks); trial seed = base seed + trial index |
| `__xtrain_samples`      | Maximum number of historical time positions used for dataset construction                |
| `__xtrain_tail`         | Number of labeled samples reserved for Warm training and selection                       |
| `__xtrain_evaluation`   | Number of labeled samples reserved for independent evaluation (`0` disables it)          |
| `__xtrain_pseudo_label` | Enables or disables the optional final pseudo-label training stage                       |

Normalization (`__xtrain_normalizer`) and training loss (`__xtrain_loss_function`) are also configurable. The
normalization choices are standardization (`standard` or `default`), `minmax`, `log1p` and `disable`; the regression
loss choices are `mse` and `huber`.

## Experimental evaluation

sptBench distinguishes model selection from the evaluation of selected models. An experiment with independent evaluation
enabled has three consecutive labeled intervals:

| Stage      | Models involved      | Purpose                                                                    |
|------------|----------------------|----------------------------------------------------------------------------|
| Cold       | All candidates       | Initial supervised training                                                |
| Warm       | All candidates       | Predict, observe and update; estimate errors for target-wise selection     |
| Evaluation | Selected models only | Predict, observe and update; assess performance on subsequent observations |

The selected model identity remains fixed during Evaluation, but its parameters continue to evolve. The same incremental
training mechanism is used in Warm and Evaluation. This is **prequential evaluation**, not evaluation with frozen
parameters.

For independent evaluation, selection of related series (where applicable) and normalization fitting use information
available at the first Warm prediction origin. Only observed target values serve as supervised labels; input filling is
separate from target availability. Independent evaluation currently requires `STEPS = [1]`.

For example, with 40 complete usable time positions, a window of five observations and a forecast offset of one, the
following settings produce 21 Cold, 6 Warm and 8 Evaluation samples:

```json
{
  "__xtrain_samples": 40,
  "__xtrain_tail": 6,
  "__xtrain_evaluation": 8,
  "WINDOWS": [
    5
  ],
  "STEPS": [
    1
  ]
}
```

These fields can override the corresponding settings in an existing task. When `__xtrain_evaluation` is zero or absent,
the prediction workflow runs without the independent evaluation interval. Optional pseudo-label training and final
prediction follow the last supervised stage.

## Installation and usage

Run the following commands from the repository root. The reference environment is Linux x86-64 with CPython 3.13.18.
Dependency versions are specified in `requirements.txt`.

```bash
python3.13 -m venv ../sptbench-venv
. ../sptbench-venv/bin/activate
python -m pip install -r requirements.txt
```

A CUDA-capable GPU is expected by default. For GPU execution, install a compatible NVIDIA driver and ensure that PyTorch
can access CUDA.

The common command-line interface is:

```text
python spt-train.py TASK INDEX SYMBOL
```

`TASK` identifies a JSON file in `spt.tasks/` without its extension; `INDEX` specifies the temporal cutoff; `SYMBOL`
identifies the series or data object.

To run on CPU, prefix the command with `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`. The first setting hides GPUs and the
second disables the startup CUDA requirement.

## Application examples

### Battery voltage forecasting (UofM)

This example uses the *UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset* (Mohtat, Siegel, Stefanopoulou and
Lee, 2021; CC BY 4.0). Download `data.zip` from
the [University of Michigan Deep Blue Data repository](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488)
([dataset DOI](https://doi.org/10.7302/7tw1-kc35)). If you download the full `5d86p0488.zip` archive, first extract the
nested `data.zip`.

From the repository root, extract the original CSV for cell `01`, replacing the archive path with your local path:

```bash
mkdir -p work/data/battery/UofM
unzip /path/to/data.zip data/01/cycling_wExpansion.csv -d work/data/battery/UofM
python spt-train.py uofm-voltage 1000 01
```

The task `spt.tasks/uofm-voltage.json` predicts the next `Voltage [V]` from the history of `Current [mA]` and
`Voltage [V]`. Records are indexed from zero in their original order. At cutoff 1000, the input window spans records
991–1000 and the forecast concerns record 1001. The source `Time [s]` column expresses elapsed seconds; successive
records may be separated by unequal time intervals.

The example reserves 40 labeled records for independent evaluation. Results are written under
`work/targets/uofm-voltage/01/1000/`.

### Financial OHLC forecasting

The task `spt.tasks/ohlc.json` predicts financial time series from a local CSV. For this example, the expected data
layout is:

```text
work/data/stock/ohlc/pool/
├── __date__.txt
└── _day_csv/
    └── sample.csv
```

The calendar contains one `YYYYMMDD` date per line. The CSV contains `Date,Open,Close,High,Low,Volume`, with dates in
the same integer format. Place the corresponding example data at these paths before running:

```bash
python spt-train.py ohlc 20250530 sample
```

For independent evaluation, copy `spt.tasks/ohlc.json` to `spt.tasks/ohlc-eval.json`, apply the three-stage settings
shown above and set `":root": "work/targets/ohlc-eval"` in the copy. Then run:

```bash
python spt-train.py ohlc-eval 20250530 sample
```

For OHLC outputs, optional domain-specific post-processing enforces the price-order constraints. When independent
evaluation is enabled, this adjustment uses the scores obtained during Warm selection rather than errors from the
Evaluation interval.

## Results and reproducibility

| Output under the run directory               | Content                                                                                                                  |
|----------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
| `datasets/`                                  | Input/target tensors and metadata, including feature order, time keys, prediction origins and normalization fit boundary |
| `models*/*_m_*.csv`, `models*/*_error_*.csv` | Warm-period predictions and per-target error summary                                                                     |
| `models*/*_eval_*.csv`                       | Independent evaluation predictions, observed values and per-target error summary                                         |
| `models*/*.pt`, `models*/*.json`             | Selected models' final weights and metadata, including trial and seed                                                    |
| `results*/*_p_*.csv`                         | Final prediction and its temporal origin; repeated runs may append rows                                                  |

The OHLC example reports trimmed mean absolute error (TMAE) in the output summaries. This reporting metric is distinct
from the configurable score used for model selection. Evaluation results concern the sequential predictions recorded
before each corresponding model update; the final checkpoint contains the weights after the applicable training stages.

Keep the effective task configuration, input data, relevant calendar, software versions, hardware and random seeds with
each experiment. Compare seeded runs under the same software and hardware conditions. Use separate output roots for
distinct experiments to keep their artifacts identifiable.

## Research directions

The current public implementation is a numerical forecasting and comparative experimentation framework. Its next
research directions are:

- **Adaptive temporal representations:** investigate how different temporal organizations retain information and affect
  learning.
- **Multi-view collaborative learning:** study how models using different representations can exchange complementary
  knowledge during training.
- **Cross-target collaboration:** investigate interactions between numerical regression, directional classification and
  event prediction.

These are research directions, distinct from the currently implemented regression pipeline and target-wise model
selection. The goal is to investigate learning mechanisms through controlled experiments, using financial, battery and
other time series as experimental domains rather than developing separate learning systems for each application.

## Citation

When referring to sptBench in research, identify the repository and the release or commit used for the experiments. Cite
the original datasets separately.
