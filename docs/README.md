# sptBench — Swarm Prediction Tensors

[中文](README.zh-CN.md) · [Français](README.fr.md) · English

sptBench compares time-series forecasts across peer groups, input windows, feature sets, model architectures and random trials. The public `basic` mode trains GRU and TCN candidates and selects a winner for each target. The stock tasks use an ordered trading calendar.

## Set up a CPU run

Run the following commands from the repository root in a Linux shell. The reference environment is Linux x86-64 with CPython 3.13.18. The six training dependencies are pinned in [requirements.txt](../requirements.txt). The reference run used PyTorch 2.8.0+cu129 with CUDA devices hidden.

```bash
python3.13 -m venv ../sptbench-venv
. ../sptbench-venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
export CUDA_VISIBLE_DEVICES="" SPT_GPU=false MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Run a stock task with local data

The CLI takes a task name, an integer prediction index and a symbol. For the [CAC40 lite task](../spt.tasks/cac40-lite.json), place the trading calendar in `work/data/stock/cac40/pool/__date__.txt` (one trading date per line) and the symbol data in `_day_csv/AIR.PA.csv` under that directory. The CSV header is `Date,Open,Close,High,Low,Volume`. Daily dates use `YYYYMMDD`. The loader also accepts legacy `YYYY-MM-DD` input. The stock day defaults set the input column `INDEX` to `Date`. A task can override this column name. The CLI index is the integer cutoff value. The lite task uses the target symbol alone. Peer-group tasks also read `__index__.txt` (one symbol per line) and peer CSVs.

```bash
python spt-train.py cac40-lite 20261125 AIR.PA
```

The example uses the CPU environment above. For a GPU run, start a fresh shell, activate an environment with CUDA-enabled PyTorch, and make the GPU visible. Record the device, library versions, task JSON, inherited defaults, input data and calendar alongside the results. The stock base seed is 24 and each trial uses the base seed plus its zero-based trial index. Compare seeded runs on the same software and hardware.

## Battery point forecasts

The migrated tasks cover CALB (5 task files) and UofM cycling (6). Each run forecasts one cell at integer sampling positions. Place the cell CSV at `<:pool>/<symbol>.csv` using the pool in the chosen task. The [CALB](../spt.tasks/__domain__/battery/calb/point.json) and [UofM](../spt.tasks/__domain__/battery/uofm/point.json) defaults set `INDEX` to `dataPoint`. Keep the input units supplied by each dataset, for example `currentA` and `currentmA`.

```bash
python spt-train.py CALB-dischargeCapacityAh-auto 47000 B247
```

The CLI example uses your local CALB pool. Tasks with `_c` or `_c_a10` in their pool path expect the corresponding preprocessed files. The imported feature lists are fixed. `A_->_B` uses B at the current point divided by A one point earlier, minus one. Each extra `>` adds one lag. The forecast origin is the last observed point at or before the cutoff. Battery result filenames use `p1` for a one-point horizon. Use features chosen independently of the evaluation period for a new research comparison.

## Configure independent evaluation

Settings are loaded in order from the domain/level defaults, the mode defaults and the task JSON. Later values replace earlier values in full, including lists and dictionaries. Method names are case-insensitive. An unknown name, an empty string or a value of the wrong type raises a configuration error before training.

| Setting | Accepted values | Effective default when absent from all levels or set to JSON `null` |
| --- | --- | --- |
| `__xtrain_normalizer` | `default` or `standard` (standardization), `minmax`, `log1p`, `disable` | Standardization |
| `__xtrain_loss_function` | `mse`, `huber` | Mean squared error |

Independent evaluation is disabled by default (`__xtrain_evaluation = 0`). To enable it, copy `spt.tasks/cac40-lite.json` to `spt.tasks/cac40-eval.json` and set these top-level fields in the copy, keeping the other fields.

```json
{
  ":root": "work/targets/cac40-eval",
  "__xtrain_samples": 240,
  "__xtrain_tail": 20,
  "__xtrain_evaluation": 40,
  "WINDOWS": [5],
  "STEPS": [1]
}
```

```bash
python spt-train.py cac40-eval 20261125 AIR.PA
```

With 240 complete aligned time positions, this gives **175 Cold, 20 Warm and 40 Evaluation samples**. Only observed target values count as labels. With evaluation enabled, peer selection and scaler fitting use information available at the first Warm prediction origin. Warm predictions determine the winners. For each successive evaluation sample, the winner predicts, observes the label and updates its weights. Winner selection stays fixed. Optional pseudo-label training and final prediction follow. When OHLC adjustment is configured, it uses Warm scores to adjust evaluation predictions before TMAE is computed. Independent evaluation currently requires `STEPS = [1]`.

## Read the results

For the evaluation example, inspect `work/targets/cac40-eval/AIR.PA/20261125/`. Use a separate output root for each experiment to keep runs distinguishable.

| Path under the run directory | Contents |
| --- | --- |
| `datasets/` | Tensors and JSON metadata, including feature order, time keys, prediction origins and scaler fit boundary |
| `models_basic/*_d1_m_basic.csv`, `*_d1_error_basic.csv` | Warm selection-period predictions and per-target trimmed mean absolute error (TMAE) |
| `models_basic/*_d1_eval_basic.csv`, `*_d1_eval_error_basic.csv` | Independent evaluation predictions with observed values and integer time keys, and per-target TMAE |
| `models_basic/*.pt`, `*.json` | Per-target final weights and checkpoint metadata, including the winning trial and seed |
| `results_basic/*_d1_p_basic.csv` | Final forecast. Rerunning the same task appends a row |
