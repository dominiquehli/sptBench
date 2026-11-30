# sptBench — Swarm Prediction Tensors

[English](README.md) · [Français](README.fr.md) · 中文

sptBench 用于比较不同同伴分组、历史窗口、特征组合、模型架构和随机试验下的时间序列预测结果。公开版的 `basic` 模式训练 GRU 和 TCN 候选模型，按预测目标分别优选。股票任务按交易日历对齐数据。

## 准备 CPU 运行环境

在仓库根目录打开 Linux shell。参考环境为 Linux x86-64 和 CPython 3.13.18。[requirements.txt](../requirements.txt) 固定了训练所需的六项依赖。参考运行使用 PyTorch 2.8.0+cu129，并隐藏 CUDA 设备以使用 CPU。

```bash
python3.13 -m venv ../sptbench-venv
. ../sptbench-venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
export CUDA_VISIBLE_DEVICES="" SPT_GPU=false MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 使用本地行情运行股票任务

命令行依次接收任务名、整数预测索引和证券代码。以 [CAC40 lite 任务](../spt.tasks/cac40-lite.json) 为例，交易日历放在 `work/data/stock/cac40/pool/__date__.txt`，每行一个交易日。行情放在该目录下的 `_day_csv/AIR.PA.csv`，表头为 `Date,Open,Close,High,Low,Volume`。日线日期使用 `YYYYMMDD`，输入端也接受旧格式 `YYYY-MM-DD`。股票日线默认在 `day.json` 中设置输入索引列 `"INDEX": "Date"`，任务可以覆盖列名。命令行的整数索引是截止值。lite 任务只使用目标证券。使用同伴分组的任务还需要 `__index__.txt`（每行一个证券代码）以及同伴证券的 CSV。

```bash
python spt-train.py cac40-lite 20261125 AIR.PA
```

此命令沿用上面的 CPU 环境。要使用 GPU，可在新的 shell 中激活支持 CUDA 的 PyTorch 环境，并使 GPU 可见。复现实验时，请保留设备信息、依赖版本、任务 JSON、继承的默认配置、输入数据和交易日历。股票任务的基础种子为 24，第一个试验的编号为 0，各试验的种子等于基础种子加试验编号。固定种子的结果应在相同软硬件环境下比较。

## 电池采样点预测

已迁移 5 个 CALB 和 6 个 UofM cycling 任务。一次运行预测一条电芯序列，时间轴为整数采样点。按任务的 `:pool` 路径放置 `<symbol>.csv`。[CALB](../spt.tasks/__domain__/battery/calb/point.json) 和 [UofM](../spt.tasks/__domain__/battery/uofm/point.json) 均默认使用 `"INDEX": "dataPoint"`。沿用各数据集自身的列名及单位，例如 `currentA` 和 `currentmA`。

```bash
python spt-train.py CALB-dischargeCapacityAh-auto 47000 B247
```

CLI 示例使用本地 CALB 数据池。池路径含 `_c` 或 `_c_a10` 的任务需要对应的预处理文件。迁入的特征清单已固定，`A_->_B` 表示当前 B 除以上一采样点的 A 再减一，每增加一个 `>` 再向前一个点。预测原点取截止值以内最后一个实际采样点，输出文件名中的 `p1` 表示预测下一点。开展新的科研对照时，请在独立评价期之外确定特征清单。

## 配置独立评价

配置依次读取领域与级别默认值、模式默认值、任务 JSON。后者按键覆盖前者，列表和字典均整体替换。方法名不区分大小写。未知名称、空字符串和类型错误的值都会在训练开始前触发配置错误。

| 参数 | 可用名称 | 各层均未设置或显式设为 JSON `null` 时的行为 |
| --- | --- | --- |
| `__xtrain_normalizer` | `default` 或 `standard`（标准化）、`minmax`、`log1p`、`disable` | 标准化 |
| `__xtrain_loss_function` | `mse`、`huber` | 均方误差 |

独立评价默认关闭（`__xtrain_evaluation = 0`）。要启用它，将 `spt.tasks/cac40-lite.json` 复制为 `spt.tasks/cac40-eval.json`，在副本中设置以下顶层字段，并保留其余字段。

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

若 240 个对齐的时间位置均有完整数据，可得到 **175 个 Cold 冷训练样本、20 个 Warm 优选样本和 40 个 Evaluation 独立评价样本**。只有真实观测到的目标值才计入监督样本。启用独立评价时，同伴选择和归一化拟合以第一条 Warm 样本的预测时刻为截止点。Warm 预测决定各目标的获胜模型。进入 Evaluation 后，每个获胜模型按时间顺序先预测，再观察标签、更新权重，模型选择保持固定。随后执行可选的伪标签训练和最终预测。启用 OHLC 调整时，使用 Warm 阶段的误差信息调整独立评价预测，再计算 TMAE。独立评价目前要求 `STEPS = [1]`。

## 读取实验结果

上述独立评价示例的输出位于 `work/targets/cac40-eval/AIR.PA/20261125/`。每个实验使用不同的输出根目录，便于区分各次运行的结果。

| 运行目录下的路径 | 内容 |
| --- | --- |
| `datasets/` | 张量和 JSON 元数据，包括特征顺序、时间键、预测时刻和归一化拟合截止点 |
| `models_basic/*_d1_m_basic.csv`、`*_d1_error_basic.csv` | Warm 优选期的预测，以及逐目标的截尾平均绝对误差（TMAE） |
| `models_basic/*_d1_eval_basic.csv`、`*_d1_eval_error_basic.csv` | 独立评价期的预测、真实观测和整数时间键，以及逐目标的 TMAE |
| `models_basic/*.pt`、`*.json` | 各目标获胜模型的最终权重及元数据，包括试验编号和种子 |
| `results_basic/*_d1_p_basic.csv` | 最终预测，重复运行同一任务会追加一行 |
