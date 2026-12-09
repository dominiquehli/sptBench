# sptBench — Swarm Prediction Tensors

[English](README.md) · [Français](README.fr.md) · 中文

**面向时序预测与监督学习方法比较的声明式、模块化科研实验框架。**

sptBench 的设计初衷是将学习实验的定义与具体实现分离。研究者通过 JSON 任务配置描述数据表示、候选模型及评价协议，由统一的框架完成数据构造、模型训练、模型优选和评价，从而在不同应用领域中研究数据表示与学习方法，无需为每种实验重新编写整套处理流程。

当前版本支持时序与静态表格数据的数值回归（包括多目标回归）及单目标二分类和多分类，将 PyTorch 神经网络、scikit-learn 模型及可选的 XGBoost 纳入同一套模型优选机制。sptBench 尤其适用于将数据表示、学习方法和评价协议的选择本身作为科学问题的研究。

## 主要特性

- **声明式实验配置：** 通过命名特征子集、历史窗口、关联序列组合、模型配置及随机试验定义候选空间。
- **模块化架构：** 可参数化的领域函数（xfunc）与数据构造、学习及评价机制分离，各科研项目可独立提供自己的函数和任务文件。
- **两种学习目标与两种学习协议：** 回归和分类均支持时序增量预测及固定模型参数的静态学习，后者支持可选 Refit。
- **灵活的数据划分与评价：** 支持顺序划分、滚动划分、随机划分、分组划分、K-Fold 和 Group K-Fold，模型优选与独立评价相互分离。
- **异构模型优选：** 44 个按学习目标注册的模型配置，包括神经网络、线性模型、核方法、高斯过程、近邻方法、概率分类器及树模型。
- **高效执行：** 每次数据划分中，每个确定性模型配置只需训练一次；静态 CPU 候选支持并行计算与有序优选。
- **实验可复现性：** 可配置的随机种子、整数记录键、划分与归一化元数据、模型保存，以及可选的完整候选评分和预测记录。

## 架构与候选空间

```mermaid
flowchart TD
    A[数据与领域函数] --> C[数据构造与划分]
    B[JSON：学习目标与协议] --> C
    C --> D[候选模型空间]
    D --> E[时序学习协议]
    D --> F[静态学习协议]
    E --> G[PyTorch]
    F --> H[PyTorch、scikit-learn、可选 XGBoost]
    G --> I[逐目标模型优选]
    H --> I
    I --> J[独立评价]
    I --> K[可选的完整候选记录]
    J --> L[预测结果与模型保存]
```

对于每个预测步长及数据划分，实验空间由关联序列组合、历史窗口长度、特征组合、模型配置和随机试验共同定义。框架分别训练各个候选模型，并依据配置的 Selection 评分对每个目标进行模型优选。回归任务中的不同目标可以选择不同的数据表示、模型家族和随机初始化。

统一的数据接口采用 `(N, W, F)` 数值输入张量，其中 `N` 为样本数量，`W` 为窗口长度，`F` 为输入特征数量。回归目标张量及预测结果为 `(N, D)`，其中 `D` 为目标数量。scikit-learn 回归后端将输入窗口展开，并为每个目标拟合独立估计器；神经网络保留原生多输出结构。分类任务使用 `(N, 1)` 的 `int64` 编码目标张量，预测输出为 `(N, K)` 概率矩阵，其中 `K` 为声明类别数。PyTorch 分类模型输出 K 个 logits，采用交叉熵训练，在预测时执行 softmax；传统分类模型采用原生概率接口。

静态学习固定 `WINDOWS = [1]`、`STEPS = [0]`、`CLUSTERS = [0]`，候选空间由特征组合、模型及随机试验构成。确定性模型只执行一次试验。

### 学习目标

`:objective` 与 `:protocol`、`:mode` 相互独立。默认目标为 `regression`；`classification` 支持单目标整数标签的二分类及多分类。在 `CLASSES` 中显式声明类别全集及顺序，例如 `[-1, 0, 1]`。类别标签编码为连续整数索引，原始标签不经过浮点转换，类别目标不参与归一化或填充。`probability_i` 对应 `CLASSES[i]`；预测类别取概率最大者，概率相同时采用声明顺序中的第一个类别。每个实际初始 Train 分区必须包含所有声明类别；Selection 和 Validation 可以仅包含部分。分类目标不得直接出现在输入特征组合中，包括时序分类任务。需要历史类别信息时，由领域函数构造独立、符合时间因果性的历史特征。混合回归与分类目标及多个分类目标属于后续扩展。

## 学习协议

三个数据划分阶段统一命名为 **Train（训练）**、**Selection（优选）** 和 **Validation（独立评价）**。模型优选仅依据 Selection 评分。学习协议决定各阶段如何使用数据。

| 阶段 | 时序学习（`temporal`） | 静态学习（`static`） |
|---|---|---|
| Train | 对每个候选模型进行初始监督训练 | 拟合各个候选模型 |
| Selection | 各候选依次预测、观察和更新；逐目标优选 | 固定参数进行预测；逐目标优选 |
| 可选 Refit | — | 在 Train + Selection 上重新拟合获胜配置及归一化器 |
| Validation | 仅获胜模型依次预测、观察和更新 | 固定模型参数进行独立评价 |
| 最终阶段 | 生成最终预测；仅回归支持之前的可选伪标签训练 | 保存获胜模型或重新拟合后的模型 |

时序学习采用序贯评价（prequential evaluation）：每次预测先于对应真实值的观察和模型更新。评价期间获胜模型的身份保持固定，但其参数可以继续演化。静态学习则采用参数固定的模型进行评价。启用静态 Refit 后，获胜配置使用选定的随机种子重新初始化，并基于 Train + Selection 重新拟合归一化器和模型。

时序学习使用有序整数时间键，例如金融日线的 `YYYYMMDD` 日期或电池测量的记录索引。`WINDOWS` 表示历史输入长度，`STEPS` 表示记录位置上的预测偏移量。因此，预测下一条记录并不意味着固定物理时间长度的预测。框架根据预测起点检查真实标签和归一化信息的可用时间。时序滚动划分使用 `STEPS = [1]`。

时序分类不启用伪标签训练，显式启用会产生配置错误。类别标签在其所属记录键对应的时刻可用；缺失标签只影响对应监督样本的资格。无 Validation 的顺序预测任务沿用现有协议，以最后一个已观测目标为实验终点；若尾部类别标签缺失，最终预测起点以实际输出记录为准。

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

每次划分独立拟合归一化器：静态学习使用 Train 记录，时序学习使用第一个计划 Selection 预测起点时已经可用的观测。分类只对数值输入进行归一化。Validation 不参与模型优选及静态 Refit。留出协议中，Validation 数量设为零时关闭独立评价。

## 模型库

模型注册表包含 22 个回归配置和 22 个分类配置，共 44 个 Objective × Model 组合。四种 PyTorch 配置对两个学习目标均支持两种协议；传统估计器目前用于静态学习。默认回归模型集合仍为 `GRU:32:1` 和 `TCN:64-64:2:1-2`；分类任务必须显式声明 `MODELS`。模型名称在对应学习目标的注册表中解析。

### 回归模型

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

### 分类模型

| 模型家族 | 已注册配置 |
|---|---|
| GRU | `GRU:32:1` |
| 时序卷积网络 | `TCN:64-64:2:1-2` |
| 多层感知机 | `MLP:32-16`, `MLP:64-32` |
| 逻辑回归 | `Logistic:0.1`, `Logistic:1`, `Logistic:10` |
| 随机森林 | `RF:200:4`, `RF:200:none` |
| Extra Trees | `ET:200:4`, `ET:200:none` |
| 支持向量分类 | `SVC:rbf:1`, `SVC:rbf:10`, `SVC:rbf:100` |
| 高斯过程分类 | `GPC:RBF`, `GPC:Matern32` |
| K 近邻 | `KNN:3`, `KNN:5` |
| 高斯朴素贝叶斯 | `GNB` |
| 决策树 | `DT:4`, `DT:none` |
| XGBoost（可选） | `XGB:500:6` |

22 个回归配置中包含 14 个确定性配置和 8 个随机配置；22 个分类配置中包含 8 个确定性配置和 14 个随机配置。四个神经网络配置在两种学习目标中均为随机配置。

各模型家族分别在 `nn/`、`regressor/` 或 `classifier/` 中定义 Factory、参数、支持协议以及专属 Seed、Metadata 和依赖处理。[模型池](../spt/__spt__/model/pool.py) 显式组合这些配置。通用 Backend 按任务的 `MODELS` 声明顺序执行拟合、预测、复制与恢复。确定性模型在每个配置及划分中执行一次，随机模型按声明的 Trial 数执行。模型训练损失与 Selection 指标相互独立。PyTorch 回归使用 `mse` 或 `huber`，分类使用 `cross_entropy`；传统估计器采用各自的原生拟合机制。优选采用有限评分最小值，评分相同时按声明顺序选择。回归指标（默认 `mse`，另有 `rmse`、`r2_loss` 等）基于归一化目标。分类指标（默认 `log_loss`，另有 `accuracy_loss`、`balanced_accuracy_loss`、`f1_macro_loss`）接收 `(N,)` 编码类别索引及 `(N, K)` 完整概率矩阵。本地评价函数可使用对应学习目标的相同接口。

## 任务配置与外部扩展

任务配置按以下顺序继承，后一级配置覆盖前一级的同名键：

```text
领域 / 字段 / 层级默认配置 → 模式默认配置 → 任务 JSON
```

列表和字典均按整个键覆盖。领域默认配置存放在 `spt.tasks/__domain__/` 下。任务可以通过绝对路径或相对路径指定现有 JSON 文件；否则，框架在 `spt.tasks/` 下查找对应名称（可以包含或省略 `.json`）。

| 参数 | 含义 |
|---|---|
| `:objective` | `regression`（默认）或 `classification` |
| `:protocol` | `temporal`（默认）或 `static` |
| `:mode` | `basic` |
| `:pool`、`:root` | 数据路径及输出根目录 |
| `_INDEX` | 整数记录键对应的列 |
| `FEATURES_ALL` | 可用数值特征及目标列 |
| `FEATURES` | 命名输入特征子集 |
| `TARGETS` | 数值回归目标或一个整数分类目标；静态及分类输入特征组合不得包含目标列 |
| `CLASSES` | 分类任务中至少两个互不相同的整数类别的有序列表 |
| `CLUSTERS`、`WINDOWS`、`STEPS` | 关联序列组合、历史窗口长度及预测偏移量 |
| `MODELS` | 按顺序声明的、与学习目标和协议兼容的模型注册名称列表；分类必须显式声明 |
| `__xtrain_split_train`、`__xtrain_split_selection`、`__xtrain_split_validation` | 留出协议的计划记录数量；K-Fold 中可选地指定与实际折大小匹配的 Train、Validation 记录数 |
| `__xtrain_split_train_groups`、`__xtrain_split_selection_groups`、`__xtrain_split_validation_groups` | `group` 的组数配额；`group_kfold` 只需要 Selection 组数 |
| `__xtrain_split_folds` | 外层折数（默认 5） |
| `__xtrain_split_rounds`、`__xtrain_split_seed` | 划分重复次数及基础划分种子（默认 1 和 24） |
| `__xtrain_split_advance`、`__xtrain_split_expanding` | 滚动前进记录数及 Train 扩展选项 |
| `__xtrain_random_round`、`__xtrain_random_seed` | 模型随机试验次数及基础种子（默认种子 24；`null` 表示不固定种子） |
| `__xtrain_refit` | 可选静态重新拟合（默认 `false`，要求固定模型种子） |
| `__xtrain_pseudo_label` | 最终时序回归预测前可选的伪标签训练；分类关闭 |
| `__xtrain_normalizer` | `standard`（或 `default`）、`minmax`、`log1p`、`disable` |
| `__xtrain_loss_function` | PyTorch 损失：回归 `mse` 或 `huber`，分类 `cross_entropy` |
| `__xfunc_global_measure` | 共同的 Selection 指标，数值越小越优，按学习目标使用对应接口 |
| `__xtrain_save_candidates` | 保存全部实际执行候选的评分及 Selection 预测（默认 `false`） |
| `:threads` | 执行并行度，见下文 |

`kfold` 需要指定 Selection 记录数；`group_kfold` 需要指定 Selection 组数。Train 和 Validation 的规模根据外层划分自动确定，也可显式指定与各折实际大小相符的记录数。有序划分只执行一轮。划分种子与模型种子相互独立，实际使用的种子分别为基础种子加上划分轮次或模型 Trial 序号。

将现有领域默认配置用于另一学习目标时，应检查继承的训练损失、优选指标及伪标签选项。例如电池分类任务应分别将继承的回归设置覆盖为 `cross_entropy`、`log_loss` 和 `false`。

领域函数负责数据加载、时序对齐及领域相关的结果处理。xfunc 加载器优先查找当前工作目录中的 `__xfunc__/` 包，再查找内置的 `spt/__xfunc__/`。函数以函数级而非整个模块级进行覆盖，科研项目可以只实现需要扩展的函数，其余函数继续使用内置实现。全局评价函数从包根目录导出，领域函数从 `__xfunc__/train/<domain>/` 导出，支持包内相对导入。所选领域仍需具有对应的领域默认配置。`:pool` 和 `:root` 的相对路径以 sptBench 仓库为基准，外部项目可以使用绝对路径。

公共训练入口为 `spt.train.train()`。内置及本地领域 xfunc 各自独立实现，可以调用公共配置、I/O 以及[领域无关的 Dataset 模块](../spt/__xfunc__/train/dataset.py)提供的归一化、对齐和窗口函数。可配置的 Adjustment、Plot 等函数通过 Resolver 加载。领域数据解析留在领域实现内。时序分类单独传入编码后的 `class_labels`，并使用通用分类输出。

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

`SYMBOL` 表示序列或数据对象标识，CLI 将 `INDEX` 原样传入 `spt.task.cfg.SPT_INDEX`。股票加载器解释紧凑或带连字符的日期，电池加载器解释记录位置或记录键，本地加载器也可解释 `event-001928` 等标识。加载后的 Dataset 使用整数记录键排序和对齐。路径层对不适合用作目录名的标识编码。Static 省略 INDEX 时使用 `all`。静态 CSV 任务指定截止键时，保留记录键小于等于该值的记录。纯 scikit-learn 任务直接使用 CPU，无需 CUDA。包含 PyTorch 模型的任务默认要求支持 CUDA 的 GPU；如需仅使用 CPU，可在命令前添加 `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`。

XGBoost 为可选依赖，仅静态分类配置 `XGB:500:6` 使用。如需该模型，通过 `python -m pip install xgboost` 安装。其余模型和所有自带应用示例均使用基础依赖。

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

[CPU 脚本](../examples/run-cpu.sh) 强制六项示例均使用 CPU，即使机器装有 GPU。[GPU 脚本](../examples/run-gpu.sh) 使用 CUDA 执行四项时序预测实验；两个脚本中的静态超级电容器和 Iris 实验均使用 scikit-learn，并在 CPU 上通过两个 Worker 运行。GPU 执行需要支持 CUDA 的 GPU 及兼容的 PyTorch 环境。

| 实验 | 学习目标 | 学习协议 | 学习任务 |
|---|---|---|---|
| OHLC 预测 | Regression | Temporal | 预测开盘价、最高价、最低价及收盘价 |
| OHLC 独立评价 | Regression | Temporal | 使用后续观测评价获胜模型 |
| UofM 电池电压预测 | Regression | Temporal | 根据历史电流和电压预测下一条电压记录 |
| 超级电容器回归 | Regression | Static | 比较用于预测比电容的特征表示与回归模型 |
| Iris 物种分类 | Classification | Static | 根据花朵测量值预测三个物种之一 |
| OHLC 方向分类 | Classification | Temporal | 预测下一条记录的收盘价变化方向 |

以下为两个脚本中各项任务的独立执行命令。在仓库根目录激活 Python 环境后运行。仅使用 CPU 执行 PyTorch 任务时，在对应 `python` 命令前添加 `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`。两个一键运行脚本已配置执行环境。

| 任务配置 | 命令（`python spt-train.py` 之后的参数） | Train / Selection / Validation | 每次划分的初始候选拟合数 |
|---|---|---|---:|
| [`ohlc.json`](../spt.tasks/ohlc.json) | `ohlc 20250530 sample` | 29 / 6 / 0 条记录 | 4 |
| [`ohlc-eval.json`](../spt.tasks/ohlc-eval.json) | `ohlc-eval 20250530 sample` | 29 / 6 / 20 条记录 | 4 |
| [`uofm-voltage.json`](../spt.tasks/uofm-voltage.json) | `uofm-voltage 1000 01` | 350 / 100 / 40 条记录 | 6 |
| [`supercapacitor.json`](../spt.tasks/supercapacitor.json) | `supercapacitor sample` | 41–42 / 14 / 13–14 个电极，5 折 | 8 |
| [`iris.json`](../spt.tasks/iris.json) | `iris sample` | 100 / 20 / 30 条记录，5 折 | 8 |
| [`ohlc-direction.json`](../spt.tasks/ohlc-direction.json) | 见下文独立工作目录中的命令 | 60 / 10 / 20 条记录 | 4 |

上述为计划分区大小与初始候选拟合数，不包括时序增量更新和静态 Refit。所有任务的结果均写入 `work/targets/<task>/`。

### 超级电容器静态回归

超级电容器示例使用来自 69 个电极的 435 条实际实验记录，以材料描述符和电流密度作为输入变量，以比电容作为回归目标。`Group` 中的电极标识对应独立实验对象。按组评价将同一电极的测量记录保留在同一折的同一数据分区中，用于研究对其他电极的泛化性能。

该示例展示静态学习协议、特征组合比较、异构 scikit-learn 模型优选及独立评价。在扩展实验前，可阅读其任务 JSON，了解实际特征组合、模型配置及分组划分参数。静态领域默认配置提供 `WINDOWS = [1]`、`STEPS = [0]` 和 `CLUSTERS = [0]`。

对于新的静态回归应用，可以复用相同的领域配置，在 `FEATURES_ALL` 中声明可用的数值列，在 `FEATURES` 中定义输入特征组合，在 `TARGETS` 中指定数值预测目标。整数记录键和可选的 `Group` 列应与数值输入及目标分开定义。

### 电池电压预测（UofM）

[UofM Pouch Cell Voltage and Expansion Cyclic Aging Dataset](https://deepblue.lib.umich.edu/data/concern/data_sets/5d86p0488)（Mohtat、Siegel、Stefanopoulou 和 Lee，2021；CC BY 4.0；[DOI](https://doi.org/10.7302/7tw1-kc35)）用于展示物理测量数据的时序学习。仓库提供电芯 01 的前 5,000 条记录，[数据来源及许可信息](../examples/uofm/README.md) 随该数据子集提供。

[电压预测任务](../spt.tasks/uofm-voltage.json) 根据历史电流和电压预测下一条电压记录。记录按照原始顺序从零开始索引。示例使用按时间顺序进行的预测与增量更新，并设置独立评价区间。仓库自带的数据子集足以运行示例，无需另外下载数据集。

### 金融 OHLC 预测

[OHLC 任务](../spt.tasks/ohlc.json) 基于仓库提供的脱敏日线序列（2024-01-02 至 2026-11-30，共 745 条记录）与交易日历比较历史价格和成交量的不同表示方式。日历文件中的日期支持 `YYYYMMDD` 或 `YYYY-MM-DD` 格式，CSV 包含 `Date,Open,Close,High,Low,Volume` 列。

两个 OHLC 实验分别展示普通时序预测及具有独立评价区间的时序预测，复用相同的数据及领域函数。OHLC 领域的价格顺序约束调整使用 Selection 评分，而非 Validation 误差。

当 `TARGETS` 同时包含 `Open`、`High`、`Low` 和 `Close` 时，内置股票输出函数还会生成 Selection 及适用的 Validation K 线对比图。每张图上方为真实 OHLC，下方为预测 OHLC，共享日期轴和价格轴，仅使用真实值与预测值均为有限数值的对应记录。预测 K 线采用与对应 CSV 一致的调整后数值。K 线方向由 Close 相对于 Open 的大小决定，两者相等时使用中性色。

默认采用红涨绿跌，如果采用绿涨红跌，则在任务配置中加入：

```json
{
  "__xfunc_domain_output": "output_day_predictions:color=green"
}
```

### Iris 静态物种分类

[Iris 任务](../spt.tasks/iris.json) 使用 scikit-learn 提供的 150 条原始记录，包含四项测量值和三个物种。[数据来源及引用信息](../examples/iris/README.md) 随数据提供。任务比较仅使用花瓣与使用全部花朵测量值的特征组合，并采用逻辑回归、KNN、高斯朴素贝叶斯和决策树。五个外层 Fold 各包含 100 条 Train、20 条 Selection、30 条 Validation，启用静态 Refit 及完整候选记录，展示多分类概率及跨特征组合的模型优选。

### OHLC 时序方向分类

[方向预测任务](../spt.tasks/ohlc-direction.json) 复用已有 OHLC 数据及交易日历。[本地 xfunc](../examples/ohlc-direction/__xfunc__/train/stock/__init__.py) 定义 `Direction[t]`：若 `Close[t] > Close[t-1]` 则为 1，否则为 0；任一收盘价缺失时，标签缺失。标签在记录 t 时可用，因此 `STEPS = [1]` 使用历史特征预测下一条记录的变化方向。任务使用价格及价格加成交量两种特征组合、GRU 和 MLP，以及 60/10/20 的顺序 Train / Selection / Validation 分区，展示时序二分类。单独执行该任务时，应使用本地 xfunc 所在的工作目录：

```bash
(cd examples/ohlc-direction && python ../../spt-train.py ohlc-direction 20250530 sample)
```

仅使用 CPU 时，与其他 PyTorch 任务一样设置 `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`。实验输出预测类别、两个完整类别概率及预测起点。

## 实验结果与可复现性

默认情况下，实验输出在配置的根目录下按照数据对象和截止键组织（不限制截止键的静态任务使用 `all`）。重复执行使用独立的 `run-*` 目录，`current-run.txt` 指向最近一次成功完成的实验。多次划分分别存放于 `round-XXXX/fold-XXXX` 目录，实验目录下生成 `summary.csv`。

| 输出 | 内容 |
|---|---|
| `datasets*/` | 输入及目标张量、划分归属、实际样本键、特征顺序、归一化状态、适用的类别编码及时间预测起点 |
| `models*/selection*.csv`、`models*/validation*.csv` | 静态及时序分类预测与指标汇总；静态回归预测与误差汇总 |
| `models*/*_m_*.csv`、`models*/*_eval_*.csv` | 时序回归 Selection 预测、独立评价预测及相应领域误差汇总 |
| `models*/*_ohlc_selection_*.png`、`models*/*_ohlc_validation_*.png` | 股票 OHLC 对比图，真实和预测 K 线共享坐标轴 |
| `models*/*.pt`、`models*/*.joblib`、`models*/*.json` | 获胜 PyTorch 权重或已拟合的传统估计器，以及对应元数据 |
| `results*/*_p_*.csv`、`results*/forecast_s*.csv` | 最终时序回归或分类预测及预测起点 |
| `models*/candidate_scores.csv` | 可选记录，每个实际执行的候选及目标的评分、模型身份、Trial、Seed 和拟合耗时 |
| `models*/candidate_predictions.csv` | 可选记录，Selection 逐样本真实值及预测值、分类完整概率、记录键和适用的时序预测起点 |

完整候选记录保存 Selection 实际使用的数值及评分，不经过领域后处理。回归记录归一化目标数值，分类记录原始真实类别、解码后的预测类别及按声明顺序排列的完整概率。在每次运行或 Fold 内，两个候选表通过 `candidate_id` 和 `target` 关联，Group 归属及类别编码可从元数据获得。仅记录实际执行的 Trial，且只保存获胜模型。由于逐样本预测表的大小随候选空间和 Selection 样本数量增长，候选记录采用可选开关。

最终回归预测结果使用目标变量的原始数值单位。静态回归输出汇总采用截尾平均绝对误差（TMAE）。分类输出包括 Accuracy、Balanced Accuracy（实际观测类别的平均召回率）、Macro F1（所有声明类别，未定义的类别评分取零）及 Log Loss（所有声明类别），与可配置的 Selection 指标相互独立。静态分类保存 `selection.csv` 及适用的 `validation.csv`；时序分类使用 `selection_s{step}.csv`、`validation_s{step}.csv` 和 `forecast_s{step}.csv`。对应阶段的指标汇总使用 `_error.csv` 后缀。时序模型的最终 Checkpoint 对应适用的增量学习及可选回归伪标签阶段之后的模型状态。公共函数 `load_model_checkpoint(path_prefix)` 恢复模型和元数据，后端预测接口接收归一化输入张量，返回回归数值或完整类别概率。元数据保存类别顺序及编码。已拟合模型应来自可信来源，并在兼容的软件环境中加载。

例如，首次运行 OHLC Direction 任务会生成 `work/targets/ohlc-direction/sample/20250530/models_basic/validation_s1.csv` 和 `work/targets/ohlc-direction/sample/20250530/results_basic/forecast_s1.csv`。分类阶段 CSV 包含记录键、适用的 `origin`、`actual`、`prediction` 及按声明顺序排列的 `probability_i` 列；未来预测 CSV 包含 `origin`、`step`、`prediction` 及全部概率列。为保持兼容性，已有时序回归输出仍沿用领域专用文件名。

为复现实验，应保留任务及继承配置、输入数据、领域函数、划分和模型种子、软件版本、硬件及执行参数。完整候选记录还使研究者能够在不重复初始模型拟合的情况下分析模型优选过程。

## Agentic 科研实验

sptBench 的声明式接口同样适合 Codex 等编程 Agent。Agent 可以将科研问题转换为任务 JSON，通过 CLI 执行实验并分析结构化结果，而无需重新实现公共学习流程。人工操作与 Agent 辅助实验使用同一套接口，无需专门的 Agent API 或图形界面。

[科研 Agent 指南](AGENTS.md) 说明推荐的实验工作流程、配置与扩展边界以及科研评价协议。启动科研 Agent 会话时，应要求其首先阅读该指南和本 README。

典型工作流程如下：

1. 为 Agent 提供项目仓库和科研数据，要求其阅读指南、相关任务配置、领域默认配置、模型注册表及 xfunc 接口。
2. 确定科学问题、学习目标、数据划分协议及计算预算。由 Agent 生成任务 JSON，声明特征组合、候选模型、随机试验次数及并行度，仅在需要时编写本地 xfunc 扩展函数。
3. 通过 `./examples/run-cpu.sh` 或 `./examples/run-gpu.sh` 执行自带示例，熟悉实验工作流程。对于新的实验，在独立科研工作目录中执行 `spt-train.py`。如果分析需要全部候选评分或预测，而非仅获胜模型，则启用 `__xtrain_save_candidates`。
4. 分析实验结果、划分元数据及完整候选记录。在开发数据上迭代实验设计，将独立 Validation 留给最终确定的实验方案。

例如，可以直接向编程 Agent 发出以下指令：

> 阅读 `docs/AGENTS.md`、`docs/README.md` 及相关源码。以仓库自带的超级电容器示例为基础，检查数据集和任务配置，设计包含多种特征组合及已注册回归模型的比较实验，采用按组划分，使同一电极的测量记录处于同一数据分区。固定划分种子和模型种子，启用完整候选记录，并依据可用 CPU 和内存设置 `:threads`。执行实验，报告实际候选训练数量及获胜模型，并按特征组合和模型家族分析 Selection 评分。使用独立 Validation 数据评价最终确定的实验方案。将任务配置、实验结果路径及分析报告保存在独立科研工作目录中。复用现有学习引擎，不修改其核心源码。

这一工作方式将实验设计与实验执行分离。扩大候选空间通常只需要修改实验声明，而非增加训练代码；候选调度、模型优选和结果持久化由公共引擎负责。Agent 可以直接依据保存的结果生成分析脚本、统计表及图表。科研人员仍负责科学问题、评价协议及实验结果的解释。

## 研究方向

sptBench 为跨领域研究数据表示、模型优选及监督学习机制提供实验基础。当前公开版本支持本文所述时序与静态协议下的回归及单目标分类。自适应时间表示、模型优选稳定性、多视图学习及学习目标之间的协作是相关研究方向。

## 引用与许可证

在科研工作中使用 sptBench 时，请引用 [项目仓库](https://github.com/dominiquehli/sptBench)，并注明实验所使用的版本或 Commit。原始数据集应单独引用。项目源码采用 [BSD 2-Clause License](https://github.com/dominiquehli/sptBench/blob/3aa4ad24d21d8a79feab5e16e90496e7bf06780a/LICENSE)。
