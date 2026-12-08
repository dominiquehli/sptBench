# sptBench — Swarm Prediction Tensors

[English](README.md) · [Français](README.fr.md) · 中文

**面向时序预测与监督学习方法比较的声明式、模块化科研实验框架。**

sptBench 的设计初衷是将学习实验的定义与具体实现分离。研究者通过 JSON 任务配置描述数据表示、候选模型及评价协议，由统一的框架完成数据构造、模型训练、模型优选和评价，从而在不同应用领域中研究数据表示与学习方法，无需为每种实验重新编写整套处理流程。

当前版本支持时间序列与静态表格数据的数值回归，将 PyTorch 神经网络和 scikit-learn 模型纳入同一套逐目标模型优选机制。sptBench 尤其适用于将数据表示、学习方法和评价协议的选择本身作为科学问题的研究。

## 主要特性

- **声明式实验配置：** 通过命名特征子集、历史窗口、关联序列组合、模型配置及随机试验定义候选空间。
- **模块化架构：** 可参数化的领域函数（xfunc）与数据构造、学习及评价机制分离，各科研项目可独立提供自己的函数和任务文件。
- **两种学习协议：** 时序增量预测，以及采用固定模型参数进行预测的静态监督学习，支持可选的重新拟合。
- **灵活的数据划分与评价：** 支持顺序划分、滚动划分、随机划分、分组划分、K-Fold 和 Group K-Fold，模型优选与独立评价相互分离。
- **异构模型优选：** 神经网络、线性模型、核方法、高斯过程和树集成模型使用共同的优选标准进行比较。
- **高效执行：** 每次数据划分中，每个确定性模型配置只需训练一次；静态 CPU 候选支持并行计算与有序优选。
- **实验可复现性：** 可配置的随机种子、整数记录键、划分与归一化元数据、模型保存，以及可选的完整候选评分和预测记录。

## 架构与候选空间

```mermaid
flowchart TD
    A[数据与领域函数] --> C[数据构造与划分]
    B[JSON 任务配置] --> C
    C --> D[候选模型空间]
    D --> E[时序学习协议]
    D --> F[静态学习协议]
    E --> G[PyTorch]
    F --> H[PyTorch 与 scikit-learn]
    G --> I[逐目标模型优选]
    H --> I
    I --> J[独立评价]
    I --> K[可选的完整候选记录]
    J --> L[预测结果与模型保存]
```

对于每个预测步长及数据划分，实验空间由关联序列组合、历史窗口长度、特征组合、模型配置和随机试验共同定义。框架分别训练各个候选模型，并依据配置的 Selection 评分对每个数值目标独立进行模型优选。因此，不同目标可以选择不同的数据表示、模型家族和随机初始化。

统一的数据接口采用 `(N, W, F)` 输入张量及 `(N, D)` 目标张量，其中 `N` 为样本数量，`W` 为窗口长度，`F` 为输入特征数量，`D` 为目标数量。scikit-learn 后端将每个输入窗口展开，并为每个目标分别拟合独立估计器；神经网络保留原生多输出结构。

静态学习固定 `WINDOWS = [1]`、`STEPS = [0]`、`CLUSTERS = [0]`，候选空间由特征组合、模型及随机试验构成。确定性模型只执行一次试验。

## 学习协议

三个数据划分阶段统一命名为 **Train（训练）**、**Selection（优选）** 和 **Validation（独立评价）**。模型优选仅依据 Selection 评分。学习协议决定各阶段如何使用数据。

| 阶段 | 时序学习（`temporal`） | 静态学习（`static`） |
|---|---|---|
| Train | 对每个候选模型进行初始监督训练 | 拟合各个候选模型 |
| Selection | 各候选依次预测、观察和更新；逐目标优选 | 固定参数进行预测；逐目标优选 |
| 可选 Refit | — | 在 Train + Selection 上重新拟合获胜配置及归一化器 |
| Validation | 仅获胜模型依次预测、观察和更新 | 固定模型参数进行独立评价 |
| 最终阶段 | 可选伪标签训练，然后生成最终预测 | 保存获胜模型或重新拟合后的模型 |

时序学习采用序贯评价（prequential evaluation）：每次预测先于对应真实值的观察和模型更新。评价期间获胜模型的身份保持固定，但其参数可以继续演化。静态学习则采用参数固定的模型进行评价。启用静态 Refit 后，获胜配置使用选定的随机种子重新初始化，并基于 Train + Selection 重新拟合归一化器和模型。

时序学习使用有序整数时间键，例如金融日线的 `YYYYMMDD` 日期或电池测量的记录索引。`WINDOWS` 表示历史输入长度，`STEPS` 表示记录位置上的预测偏移量。因此，预测下一条记录并不意味着固定物理时间长度的预测。框架根据预测起点检查真实标签和归一化信息的可用时间。时序滚动划分使用 `STEPS = [1]`。

## 数据划分与独立评价

| `__xtrain_split_type` | 时序 | 静态 | 定义 |
|---|:---:|:---:|---|
| `chronological` | ✓ | ✓ | 在可用记录轴末端划分三个连续区间 |
| `rolling` | ✓ | ✓ | 按顺序移动划分区间，Train 长度固定或逐步扩大 |
| `random` | — | ✓ | 记录级随机留出，可重复划分 |
| `group` | — | ✓ | 以完整对象组为单位进行留出，可重复划分 |
| `kfold` | — | ✓ | 外层 Validation 折，其余记录用于 Train 和 Selection |
| `group_kfold` | — | ✓ | 外层 Validation 折及内部 Selection 均以完整对象组为单位 |

分组划分时，同一 Group 的所有记录在一个 Fold 内属于同一数据分区。Group 可用于表示实验对象、受试者或其他具有内部相关性的单位。K-Fold 协议中，每个记录或对象组在每轮划分中被分配至外层 Validation 一次，之后再排除缺失数据。

Train、Selection 和 Validation 的数量以记录位置计数；分组留出使用组数。例如，下面的配置分别指定 200 个 Train、20 个 Selection 和 40 个 Validation 记录位置：

```json
{
  "__xtrain_split_type": "chronological",
  "__xtrain_split_train": 200,
  "__xtrain_split_selection": 20,
  "__xtrain_split_validation": 40
}
```

时序学习会在计划标签位置之前保留窗口和预测步长所需的历史记录。缺失标签在所属分区内排除，不进行标签填充或移动划分边界。静态学习的候选模型使用在所选输入特征并集及目标上均完整的共同记录集合。元数据分别记录计划样本数及实际有效样本数。

每次划分独立拟合归一化器：静态学习使用 Train 记录，时序学习使用第一个计划 Selection 预测起点时已经可用的观测。Validation 不参与模型优选及静态 Refit。留出协议中，Validation 数量设为零时关闭独立评价。

## 模型库

模型注册表包含 11 个模型家族、22 个候选配置。PyTorch 模型支持两种学习协议；scikit-learn 模型目前用于静态学习。默认模型集合仍为 `GRU:32:1` 和 `TCN:64-64:2:1-2`，其他模型通过 `MODELS` 显式选择。

| 模型家族 | 已注册配置 |
|---|---|
| GRU | `GRU:32:1` |
| 时序卷积网络 | `TCN:64-64:2:1-2` |
| 多层感知机 | `MLP:32-16`、`MLP:64-32` |
| 线性回归 | `Linear` |
| Ridge（岭回归） | `Ridge:0.1`、`Ridge:1`、`Ridge:10` |
| Lasso | `Lasso:0.01`、`Lasso:0.1` |
| 核岭回归 | `KRR:rbf:0.01`、`KRR:rbf:0.1`、`KRR:rbf:1` |
| 支持向量回归 | `SVR:rbf:1`、`SVR:rbf:10`、`SVR:rbf:100` |
| 高斯过程回归 | `GPR:RBF`、`GPR:Matern32` |
| 随机森林 | `RF:200:4`、`RF:200:none` |
| Extra Trees | `ET:200:4`、`ET:200:none` |

[模型注册表](../spt/__spt__/model/pool.py) 定义实际超参数及兼容的学习协议。各模型的训练目标与共同的 Selection 指标相互独立：例如，PyTorch 模型使用可配置的回归损失函数，而核方法和树集成模型采用各自的原生拟合机制。当前优选规则为针对每个目标选择有限评分中的最小值，评分相同时按照声明顺序选择。默认指标为 `mse`，也支持 `rmse`、`r2_loss` 等指标。评分在归一化后的目标数值空间中计算。

## 任务配置与外部扩展

任务配置按以下顺序继承，后一级配置覆盖前一级的同名键：

```text
领域 / 字段 / 层级默认配置 → 模式默认配置 → 任务 JSON
```

列表和字典均按整个键覆盖。领域默认配置存放在 `spt.tasks/__domain__/` 下。任务可以通过绝对路径或相对路径指定现有 JSON 文件；否则，框架在 `spt.tasks/` 下查找对应名称（可以包含或省略 `.json`）。

| 参数 | 含义 |
|---|---|
| `:protocol` | `temporal`（默认）或 `static` |
| `:mode` | `basic` |
| `:pool`、`:root` | 数据路径及输出根目录 |
| `_INDEX` | 整数记录键对应的列 |
| `FEATURES_ALL` | 可用数值列的全集，包括目标 |
| `FEATURES` | 命名输入特征子集 |
| `TARGETS` | 数值预测目标；静态输入特征组合不得包含目标列 |
| `CLUSTERS`、`WINDOWS`、`STEPS` | 关联序列组合、历史窗口长度及预测偏移量 |
| `MODELS` | 按顺序声明的模型注册名称列表 |
| `__xtrain_split_train`、`__xtrain_split_selection`、`__xtrain_split_validation` | 留出协议的计划记录数量；K-Fold 中可选地指定与实际折大小匹配的 Train、Validation 记录数 |
| `__xtrain_split_train_groups`、`__xtrain_split_selection_groups`、`__xtrain_split_validation_groups` | `group` 的组数配额；`group_kfold` 只需要 Selection 组数 |
| `__xtrain_split_folds` | 外层折数（默认 5） |
| `__xtrain_split_rounds`、`__xtrain_split_seed` | 划分重复次数及基础划分种子（默认 1 和 24） |
| `__xtrain_split_advance`、`__xtrain_split_expanding` | 滚动前进记录数及 Train 扩展选项 |
| `__xtrain_random_round`、`__xtrain_random_seed` | 模型随机试验次数及基础种子（默认种子 24；`null` 表示不固定种子） |
| `__xtrain_refit` | 可选静态重新拟合（默认 `false`，要求固定模型种子） |
| `__xtrain_pseudo_label` | 最终时序预测前可选的伪标签训练 |
| `__xtrain_normalizer` | `standard`（或 `default`）、`minmax`、`log1p`、`disable` |
| `__xtrain_loss_function` | PyTorch 回归损失函数：`mse` 或 `huber` |
| `__xfunc_global_measure` | 共同的 Selection 指标，数值越小越优 |
| `__xtrain_save_candidates` | 保存全部实际执行候选的评分及 Selection 预测（默认 `false`） |
| `:threads` | 执行并行度，见下文 |

`kfold` 需要指定 Selection 记录数；`group_kfold` 需要指定 Selection 组数。Train 和 Validation 的规模根据外层划分自动确定，也可显式指定与各折实际大小相符的记录数。有序划分只执行一轮。划分种子与模型种子相互独立，实际使用的种子分别为基础种子加上划分轮次或模型 Trial 序号。

领域函数负责数据加载、时序对齐及领域相关的结果处理。xfunc 加载器优先查找当前工作目录中的 `__xfunc__/` 包，再查找内置的 `spt/__xfunc__/`。函数以函数级而非整个模块级进行覆盖，科研项目可以只实现需要扩展的函数，其余函数继续使用内置实现。全局评价函数从包根目录导出，领域函数从 `__xfunc__/regression/<domain>/` 导出，支持包内相对导入。所选领域仍需具有对应的领域默认配置。`:pool` 和 `:root` 的相对路径以 sptBench 仓库为基准，外部项目可以使用绝对路径。

### 参数化 xfunc

内置及本地 xfunc 声明均支持可选的命名参数：

```text
function_name:key=value:key=value
```

例如，以下任务配置使用鲁棒 Selection 指标，去除绝对值最大的两个残差后计算 MSE：

```json
{
  "__xfunc_global_measure": "mse_robust:k=2"
}
```

也可以使用 `tmae:trim=0.1` 作为 Selection 指标。参数值支持字符串、整数、浮点数、布尔值（`true`、`false`）及 `null`。包含 `:` 或 `=` 的字符串值使用双引号包裹（在外层 JSON 字符串中转义引号）。参数以命名参数形式绑定至解析得到的函数，无参数的函数声明保持原有语义。本地函数优先的查找机制保持不变，参数错误直接报告，不回退至内置函数。包含参数的完整评价函数声明保存在模型 Checkpoint 元数据和候选评分表中。

对于股票绘图，根据绘图函数的基础名称追加 `_recovery` 来查找对应的误差绘图函数；绘图函数的绑定参数不会自动传递给该误差绘图函数。

## 安装与运行

在仓库根目录创建 Python 环境，并安装 [requirements.txt](../requirements.txt) 中指定的依赖。参考环境为 Linux x86-64 和 CPython 3.13。

```bash
python3.13 -m venv ../sptbench-venv
. ../sptbench-venv/bin/activate
python -m pip install -r requirements.txt
```

```bash
python spt-train.py TASK INDEX SYMBOL  # 时序任务，或指定截止键的静态任务
python spt-train.py TASK SYMBOL        # 静态任务，全部可用记录
```

`SYMBOL` 表示序列或数据对象标识，`INDEX` 表示截止键。静态 CSV 任务指定截止键时，保留记录键小于等于该值的记录。纯 scikit-learn 任务直接使用 CPU，无需 CUDA。包含 PyTorch 模型的任务默认要求支持 CUDA 的 GPU；如需仅使用 CPU，可在命令前添加 `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`。

### 候选并行执行

对于包含 scikit-learn 候选模型的静态任务，将 `:threads` 显式设置为大于 1 的值，即可按特征组合、模型配置和 Trial 进行多进程并行。传统模型在 CPU Worker 内拟合，各 Worker 的原生计算线程数限制为 1。混合任务为执行 PyTorch 的主进程保留一个候选执行位置。进程池跨 Fold 复用，待消费结果数量有界，模型优选仍然按照声明顺序执行。时序任务和纯 PyTorch 任务保持原有执行机制。`:threads = 1` 使用串行执行方式。固定种子下，候选顺序和随机试验的种子分配保持一致；比较数值结果时，还应保持原生计算线程设置、软件及硬件环境一致。

## 应用示例

仓库在 [`examples/`](../examples/) 中提供应用数据，并在 [`spt.tasks/`](../spt.tasks/) 中提供相应的任务配置。安装依赖并激活 Python 环境后，在仓库根目录任选以下一条命令运行：

```bash
./examples/run-cpu.sh
```

```bash
./examples/run-gpu.sh
```

[CPU 脚本](../examples/run-cpu.sh) 强制四项示例均使用 CPU，即使机器装有 GPU。[GPU 脚本](../examples/run-gpu.sh) 使用 CUDA 执行三个时序预测实验；两个脚本中的静态超级电容器实验均使用 scikit-learn，并在 CPU 上通过两个 Worker 运行。GPU 执行需要支持 CUDA 的 GPU 及兼容的 PyTorch 环境。

| 实验 | 学习协议 | 学习任务 |
|---|---|---|
| OHLC 预测 | Temporal | 预测开盘价、最高价、最低价及收盘价 |
| OHLC 独立评价 | Temporal | 使用后续观测评价获胜模型 |
| UofM 电池电压预测 | Temporal | 根据历史电流和电压预测下一条电压记录 |
| 超级电容器回归 | Static | 比较用于预测比电容的特征表示与回归模型 |

脚本包含各个示例的具体 CLI 命令，包括任务名称、数据对象标识及时间截止键，可据此单独执行相应示例。各任务 JSON 定义候选空间和评价协议，实验结果写入 `work/`。

### 超级电容器静态回归

超级电容器示例使用实际实验表格数据，以材料描述符和电流密度作为输入变量，以比电容作为回归目标。`Group` 中的电极标识对应独立实验对象。按组评价将同一电极的测量记录保留在同一折的同一数据分区中，用于研究对其他电极的泛化性能。

该示例展示静态学习协议、特征组合比较、异构 scikit-learn 模型优选及独立评价。在扩展实验前，可阅读其任务 JSON，了解实际特征组合、模型配置及分组划分参数。静态领域默认配置提供 `WINDOWS = [1]`、`STEPS = [0]` 和 `CLUSTERS = [0]`。

对于新的静态应用，可以复用相同的领域配置，在 `FEATURES_ALL` 中声明可用的数值列，在 `FEATURES` 中定义输入特征组合，在 `TARGETS` 中指定数值预测目标。整数记录键和可选的 `Group` 列应与数值输入及目标分开定义。

### 电池电压预测（UofM）

[UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488)（Mohtat、Siegel、Stefanopoulou 和 Lee，2021；CC BY 4.0；[DOI](https://doi.org/10.7302/7tw1-kc35)）用于展示物理测量数据的时序学习。仓库提供该数据集的一个子集，数据来源及许可信息随 UofM 示例数据一同提供。

[电压预测任务](../spt.tasks/uofm-voltage.json) 根据历史电流和电压预测下一条电压记录。记录按照原始顺序从零开始索引。示例使用按时间顺序进行的预测与增量更新，并设置独立评价区间。仓库自带的数据子集足以运行示例，无需另外下载数据集。

### 金融 OHLC 预测

[OHLC 任务](../spt.tasks/ohlc.json) 基于仓库提供的脱敏日线序列与交易日历比较历史价格和成交量的不同表示方式。日历文件每行包含一个 `YYYYMMDD` 整数键，CSV 包含 `Date,Open,Close,High,Low,Volume` 列。

两个 OHLC 实验分别展示普通时序预测及具有独立评价区间的时序预测，复用相同的数据及领域函数。OHLC 领域的价格顺序约束调整使用 Selection 评分，而非 Validation 误差。

当 `TARGETS` 同时包含 `Open`、`High`、`Low` 和 `Close` 时，内置股票输出函数还会生成 Selection 及适用的 Validation K 线对比图。每张图上方为真实 OHLC，下方为预测 OHLC，共享日期轴和价格轴，仅使用真实值与预测值均为有限数值的对应记录。预测 K 线采用与对应 CSV 一致的调整后数值。K 线方向由 Close 相对于 Open 的大小决定，两者相等时使用中性色。

默认采用红涨绿跌，如果采用绿涨红跌，则在任务配置中加入：

```json
{
  "__xfunc_domain_output": "output_day_predictions:color=green"
}
```

## 实验结果与可复现性

默认情况下，实验输出在配置的根目录下按照数据对象和截止键组织（不限制截止键的静态任务使用 `all`）。重复执行使用独立的 `run-*` 目录，`current-run.txt` 指向最近一次成功完成的实验。多次划分分别存放于 `round-XXXX/fold-XXXX` 目录，实验目录下生成 `summary.csv`。

| 输出 | 内容 |
|---|---|
| `datasets*/` | 输入及目标张量、划分归属、实际样本键、特征顺序、归一化状态及时间预测起点 |
| `models*/selection*.csv`、`models*/validation*.csv` | 静态预测结果及逐目标误差汇总 |
| `models*/*_m_*.csv`、`models*/*_eval_*.csv` | 时序 Selection 预测、独立评价预测及相应领域误差汇总 |
| `models*/*_ohlc_selection_*.png`、`models*/*_ohlc_validation_*.png` | 股票 OHLC 对比图，真实和预测 K 线共享坐标轴 |
| `models*/*.pt`、`models*/*.joblib`、`models*/*.json` | 获胜 PyTorch 权重或已拟合的 scikit-learn 估计器，以及对应元数据 |
| `results*/*_p_*.csv` | 最终时序预测及其预测起点 |
| `models*/candidate_scores.csv` | 可选记录，每个实际执行的候选及目标的评分、模型身份、Trial、Seed 和拟合耗时 |
| `models*/candidate_predictions.csv` | 可选记录，Selection 逐样本真实值及预测值、记录键和适用的时序预测起点 |

完整候选记录保存 Selection 实际使用的归一化数值及评分，不经过领域后处理。两个候选表通过 `candidate_id` 和 `target` 关联，Group 归属可从划分元数据获得。仅记录实际执行的 Trial，且只保存获胜模型。由于逐样本预测表的大小随候选空间和 Selection 样本数量增长，候选记录采用可选开关。

最终预测结果表使用目标变量的原始数值单位。静态输出汇总采用截尾平均绝对误差（TMAE），与可配置的 Selection 指标相互独立。时序模型的最终 Checkpoint 对应执行适用的增量学习及可选伪标签训练之后的模型状态。公共函数 `load_model_checkpoint(path_prefix)` 恢复模型和元数据，后端预测接口接收归一化后的输入张量。已拟合模型应来自可信来源，并在兼容的软件环境中加载。

为复现实验，应保留任务及继承配置、输入数据、领域函数、划分和模型种子、软件版本、硬件及执行参数。完整候选记录还使研究者能够在不重复初始模型拟合的情况下分析模型优选过程。

## Agentic 科研实验

sptBench 的声明式接口同样适合 Codex 等编程 Agent。Agent 可以将科研问题转换为任务 JSON，通过 CLI 执行实验并分析结构化结果，而无需重新实现公共学习流程。人工操作与 Agent 辅助实验使用同一套接口，无需专门的 Agent API 或图形界面。

[科研 Agent 指南](AGENTS.md) 说明推荐的实验工作流程、配置与扩展边界以及科研评价协议。启动科研 Agent 会话时，应要求其首先阅读该指南和本 README。

典型工作流程如下：

1. 为 Agent 提供项目仓库和科研数据，要求其阅读指南、相关任务配置、领域默认配置、模型注册表及 xfunc 接口。
2. 确定科学目标、数据划分协议及计算预算。由 Agent 生成任务 JSON，声明特征组合、候选模型、随机试验次数及并行度，仅在需要时编写本地 xfunc 扩展函数。
3. 通过 `./examples/run-cpu.sh` 或 `./examples/run-gpu.sh` 执行自带示例，熟悉实验工作流程。对于新的实验，在独立科研工作目录中执行 `spt-train.py`。如果分析需要全部候选评分或预测，而非仅获胜模型，则启用 `__xtrain_save_candidates`。
4. 分析实验结果、划分元数据及完整候选记录。在开发数据上迭代实验设计，将独立 Validation 留给最终确定的实验方案。

例如，可以直接向编程 Agent 发出以下指令：

> 阅读 `docs/AGENTS.md`、`docs/README.md` 及相关源码。以仓库自带的超级电容器示例为基础，检查数据集和任务配置，设计包含多种特征组合及已注册回归模型的比较实验，采用按组划分，使同一电极的测量记录处于同一数据分区。固定划分种子和模型种子，启用完整候选记录，并依据可用 CPU 和内存设置 `:threads`。执行实验，报告实际候选训练数量及获胜模型，并按特征组合和模型家族分析 Selection 评分。使用独立 Validation 数据评价最终确定的实验方案。将任务配置、实验结果路径及分析报告保存在独立科研工作目录中。复用现有学习引擎，不修改其核心源码。

这一工作方式将实验设计与实验执行分离。扩大候选空间通常只需要修改实验声明，而非增加训练代码；候选调度、模型优选和结果持久化由公共引擎负责。Agent 可以直接依据保存的结果生成分析脚本、统计表及图表。科研人员仍负责科学问题、评价协议及实验结果的解释。

## 研究方向

sptBench 为跨领域研究数据表示、模型优选及监督学习机制提供实验基础。自适应时间表示、模型优选稳定性、多视图学习及学习目标之间的协作是相关研究方向；当前公开版本提供的是本文所述数值回归及比较学习实验基础设施。

## 引用与许可证

在科研工作中使用 sptBench 时，请引用 [项目仓库](https://github.com/dominiquehli/sptBench)，并注明实验所使用的版本或 Commit。原始数据集应单独引用。项目源码采用 [BSD 2-Clause License](../LICENSE)。
