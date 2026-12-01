# sptBench — Swarm Prediction Tensors

[English](README.md) · [Français](README.fr.md) · 中文

**面向时间序列预测与学习方法比较的声明式、模块化科研实验框架。**

sptBench 的设计初衷是减少时间序列预测研究中的重复实验代码。研究者通过 JSON 配置定义输入特征、历史窗口、关联序列组合、模型架构及随机初始化等实验因素，由统一的框架完成数据构造、模型训练、性能比较和评价，无需为每一种实验重新编写整套处理流程。

当前版本以数值回归、增量学习和逐目标模型优选为基础。金融时间序列与电池时间序列是现有的应用示例，展示了同一套学习机制在不同数据领域中的复用方式。sptBench 同时为时间表示学习及协同学习的方法研究提供实验基础。

## 主要特性

- **声明式实验配置：** 通过领域默认配置、命名特征子集和任务参数定义实验空间。
- **模块化架构：** 将领域相关的数据准备与结果处理同可复用的模型及训练机制分离。
- **灵活的输入输出：** 支持多变量输入、单变量或多变量回归输出，以及不同历史窗口和关联序列组合。
- **系统化模型比较：** 支持 GRU、TCN 候选模型及多次随机初始化，针对每个预测目标独立选择表现最优的候选模型。
- **增量学习：** 初始训练之后，按时间顺序执行预测、观察真实值和模型更新。
- **独立序贯评价：** 在模型优选区间之后设置独立评价区间，评价过程中继续进行增量学习。
- **实验可复现性：** 可配置的随机种子、整数时间索引、样本元数据、模型权重保存，以及保留数值精度的实验结果。

## 架构与学习流程

```mermaid
flowchart TD
    A[领域数据] --> C[数据集构造]
    B[JSON 任务配置] --> C
    C --> D[候选模型空间]
    D --> E[Cold 初始训练]
    E --> F[Warm 全部候选模型增量训练]
    F --> G[逐目标模型优选]
    G --> H{是否启用独立评价}
    H -- 是 --> I[选定模型增量评价]
    H -- 否 --> J[可选的伪标签训练]
    I --> J
    J --> K[最终预测]
    G --> L[优选阶段结果]
    I --> M[独立评价结果]
    K --> N[预测结果与模型权重]
```

对于每个预测跨度，候选模型空间由关联序列组合、历史窗口长度、特征子集、已注册的模型配置和随机初始化轮次共同决定。每个候选模型独立训练，可以同时学习多个数值预测目标。训练完成后，根据配置指定的评价指标为每个目标分别选择最优候选模型，因此不同目标可以使用不同的模型。

通用学习机制采用形状为 `(batch, window, features)` 的定长输入张量，回归输出形状为 `(batch, targets)`。目前注册的模型架构为 GRU 和 TCN，其他架构可以通过模型工厂接入。

### 时间索引

框架内部统一采用有序整数时间索引。其具体语义由数据领域决定：金融日线使用 `YYYYMMDD`，电池示例使用记录编号。这使样本的排序、对齐与具体的日历或物理时间含义相分离。

`WINDOWS` 定义输入历史长度，`STEPS` 定义对应时间轴上的预测跨度。预测下一条记录与预测固定物理时间之后的观测值是不同的任务。

## 任务配置

任务配置文件位于 `spt.tasks/`。配置按照以下顺序继承，后一级的显式定义覆盖前一级的默认值：

```text
领域 / 数据类别 / 层级默认配置 → 模式默认配置 → 任务 JSON
```

列表和字典均按键整体替换，而非递归合并。`FEATURES_ALL` 显式定义完整的可用特征空间，`FEATURES` 从中定义不同实验使用的输入特征子集；预测目标的选择独立于输入子集；当前回归实现要求目标变量同样定义在 `FEATURES_ALL` 中。

| 参数 | 含义 |
| --- | --- |
| `FEATURES_ALL` | 当前任务的完整可用特征空间 |
| `FEATURES` | 命名的输入特征子集（Feature Schema） |
| `TARGETS` | 需要预测的数值变量 |
| `CLUSTERS` | 候选关联序列组合；`0` 表示仅使用目标序列 |
| `WINDOWS` | 候选历史窗口长度 |
| `STEPS` | 预测跨度 |
| `__xtrain_random_round` | 每组候选配置的随机初始化轮次 |
| `__xtrain_random_seed` | 基础随机种子（股票任务默认为 `24`）；每轮种子为基础种子加轮次编号（从 0 开始） |
| `__xtrain_samples` | 构造数据集时使用的历史时间位置数量上限 |
| `__xtrain_tail` | Warm 增量训练及优选阶段的有标签样本数 |
| `__xtrain_evaluation` | 独立评价阶段的有标签样本数（`0` 表示关闭） |
| `__xtrain_pseudo_label` | 是否启用最终预测前的可选伪标签训练 |

归一化方法（`__xtrain_normalizer`）和训练损失函数（`__xtrain_loss_function`）同样可以通过配置指定。当前支持的归一化方式包括 `standard` 或 `default`（标准化）、`minmax`、`log1p` 和 `disable`，回归损失函数包括 `mse` 和 `huber`。

## 科研实验评价

sptBench 将模型优选与选定模型的性能评价分开。启用独立评价后，有标签样本按时间顺序划分为三个连续区间：

| 阶段 | 参与模型 | 目的 |
| --- | --- | --- |
| Cold | 全部候选模型 | 初始监督训练 |
| Warm | 全部候选模型 | 先预测，再观察、更新；计算误差并逐目标优选模型 |
| Evaluation | 已选定的模型 | 先预测，再观察、更新；评价模型在后续观测上的表现 |

Evaluation 阶段不再改变已选定的模型，但其参数仍随真实观测的到来而更新。Warm 和 Evaluation 复用同一套增量训练机制。这属于**序贯评价（Prequential Evaluation）**，而不是冻结模型参数的静态测试集评价。

启用独立评价时，关联序列的筛选（如适用）和归一化参数的估计均以 Warm 阶段第一条预测的时刻为信息截止点。只有实际观测到的目标值才作为监督标签，输入特征的缺失值填充与标签处理相互独立。独立评价目前要求 `STEPS = [1]`。

例如，在 40 个完整、有效的时间位置上，使用长度为 5 的历史窗口及跨度为 1 的预测任务，以下参数将产生 21 个 Cold 样本、6 个 Warm 样本和 8 个 Evaluation 样本：

```json
{
  "__xtrain_samples": 40,
  "__xtrain_tail": 6,
  "__xtrain_evaluation": 8,
  "WINDOWS": [5],
  "STEPS": [1]
}
```

可以在已有任务中覆盖这些参数。当 `__xtrain_evaluation` 未定义或为零时，运行不包含独立评价区间的预测流程。最后一个监督训练阶段结束后，执行可选的伪标签训练及最终预测。

## 安装与运行

在仓库根目录执行以下命令。参考运行环境为 Linux x86-64 和 CPython 3.13.18，依赖版本见 `requirements.txt`。

```bash
python3.13 -m venv ../sptbench-venv
. ../sptbench-venv/bin/activate
python -m pip install -r requirements.txt
```

框架默认要求支持 CUDA 的 GPU。使用 GPU 运行时，请安装兼容的 NVIDIA 驱动，并确保 PyTorch 能够访问 CUDA。

统一的命令行接口为：

```text
python spt-train.py TASK INDEX SYMBOL
```

`TASK` 为 `spt.tasks/` 下不含扩展名的 JSON 任务名称，`INDEX` 为实验的数据截止索引，`SYMBOL` 为时间序列或数据对象的标识符。

如需在 CPU 上运行，在命令前加上 `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`。前者隐藏 GPU，后者关闭程序启动时的 CUDA 检查。

## 应用示例

### 电池电压预测（UofM）

本例使用 Mohtat、Siegel、Stefanopoulou 和 Lee 于 2021 年发布的 *UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset*（CC BY 4.0）。从[密歇根大学 Deep Blue Data 数据仓库](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488)下载 `data.zip`（[数据集 DOI](https://doi.org/10.7302/7tw1-kc35)）。如下载的是完整压缩包 `5d86p0488.zip`，先从中提取 `data.zip`。

在仓库根目录解压电芯 `01` 对应的原始 CSV，将以下命令中的压缩包路径替换为本机路径：

```bash
mkdir -p work/data/battery/UofM
unzip /path/to/data.zip data/01/cycling_wExpansion.csv -d work/data/battery/UofM
python spt-train.py uofm-voltage 1000 01
```

任务 `spt.tasks/uofm-voltage.json` 根据历史电流 `Current [mA]` 和电压 `Voltage [V]` 预测下一条记录的电压。记录按原始行顺序从 0 开始编号。截止索引为 1000 时，输入窗口包含编号 991–1000 的十条记录，预测编号 1001 的记录。源数据中的 `Time [s]` 表示经过的物理时间（秒），相邻记录之间的时间间隔可以不同。

该示例使用 40 个有标签样本进行独立评价，实验结果位于 `work/targets/uofm-voltage/01/1000/`。

### 金融时间序列 OHLC 预测

任务 `spt.tasks/ohlc.json` 使用本地 CSV 格式的金融数据。示例数据目录结构如下：

```text
work/data/stock/ohlc/pool/
├── __date__.txt
└── _day_csv/
    └── sample.csv
```

交易日历每行记录一个 `YYYYMMDD` 格式的日期，CSV 文件包含 `Date,Open,Close,High,Low,Volume` 字段，日期采用相同的整数格式。将对应示例数据放置在上述路径后执行：

```bash
python spt-train.py ohlc 20250530 sample
```

如需独立评价，将 `spt.tasks/ohlc.json` 复制为 `spt.tasks/ohlc-eval.json`，在副本中覆盖前面给出的三段式评价参数，并设置 `":root": "work/targets/ohlc-eval"`，然后执行：

```bash
python spt-train.py ohlc-eval 20250530 sample
```

对于 OHLC 输出，可以通过领域特定的后处理使预测结果满足价格之间的大小关系约束。启用独立评价时，使用 Warm 优选阶段得到的评分进行该调整，而不使用独立评价区间上的误差。

## 实验结果与可复现性

| 实验输出目录中的路径 | 内容 |
| --- | --- |
| `datasets/` | 输入及目标张量、元数据，包括特征顺序、时间键、预测时刻、归一化参数拟合截止点 |
| `models*/*_m_*.csv`、`models*/*_error_*.csv` | Warm 优选期的预测与逐目标误差汇总 |
| `models*/*_eval_*.csv` | 独立评价期的预测、真实观测与逐目标误差汇总 |
| `models*/*.pt`、`models*/*.json` | 选定模型的最终权重及元数据，包括随机初始化轮次和种子 |
| `results*/*_p_*.csv` | 最终预测及其预测时刻；重复运行可能追加记录 |

OHLC 示例使用截尾平均绝对误差（Trimmed Mean Absolute Error，TMAE）汇总结果。结果报告中的评价指标与模型优选时使用的可配置评分指标是两个不同的概念。独立评价结果来自各次模型更新之前的逐步预测，而最终保存的模型权重对应全部适用训练阶段结束后的模型状态。

为便于实验复现，应保留实际生效的任务配置、输入数据、相关日历、软件版本、硬件信息和随机种子。固定种子的实验在相同软硬件环境下进行比较。不同实验使用独立的输出根目录，以便区分结果。

自动化回归测试脚本遵循 `sptBench-round*-test.py` 命名约定。例如，在仓库根目录执行：

```bash
python sptBench-round9-test.py .
```

## 科研方向

当前公开版本以数值预测与比较实验为基础。后续主要研究三个相互关联的方向：

- **Adaptive Temporal Representations — 自适应时间表示：** 研究不同时间组织方式所保留的信息及其对学习效果的影响。
- **Multi-View Collaborative Learning — 多视角协同学习：** 研究使用不同表示的模型之间如何传递和利用互补知识。
- **Cross-Target Collaboration — 跨目标协同学习：** 研究数值回归、变化方向分类和事件预测等学习目标之间的相互增强机制。

上述内容属于后续科研方向，与当前已经实现的回归预测和逐目标模型优选相区分。sptBench 的目标是通过可控的对比实验研究时间序列学习机制，将金融、电池以及其他时间序列作为不同的实验数据领域，而不是针对每一种应用分别开发一套学习系统。

## 科研引用

在科研成果中引用 sptBench 时，请注明代码仓库及实验所使用的版本或 commit。原始数据集应分别引用其来源。
