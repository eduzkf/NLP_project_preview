# 基于语言指纹的中文智能生成文本检测研究

> 本科毕业设计 · **双层可解释**的中文智能生成文本检测框架
> 黑盒（BERT 微调）+ 白盒（语言指纹特征）双分支融合，输出概率、不确定性区间、判定路径与逐特征归因

---

## 目录

- [一、这个项目是做什么的](#一这个项目是做什么的)
- [二、研究方向与立论](#二研究方向与立论)
- [三、技术架构](#三技术架构)
- [四、文件结构](#四文件结构)
- [五、环境配置与启动](#五环境配置与启动)
- [六、跑通全流程：六步](#六跑通全流程六步)
- [七、用训练好的模型做实际应用](#七用训练好的模型做实际应用)
- [八、Web Demo 界面导览（截图讲解）](#八web-demo-界面导览截图讲解)
- [九、实测结果](#九实测结果)

---

## 一、这个项目是做什么的

一句话：**给一段中文文本，判断它是人写的还是 AI 生成的，并且要说清楚「为什么」这么判断。**

### 要解决的问题

现有 AI 文本检测器大多是**单一黑盒分类器** —— 给你一个 0.97 的概率，但说不清这个数字从哪来。这带来两个现实问题：

1. **不可审计**：被判定为 AI 生成的作者无法申辩，检测方也拿不出依据；
2. **误报无解释**：学术写作、百科条目这类"正式但非学术"的语体容易被误判，而黑盒模型不会告诉你它踩中了哪个特征。

本项目把检测拆成**两条互补的证据链**，并在输出层把它们摊开：

| 证据链 | 载体 | 回答的问题 |
|---|---|---|
| **黑盒分支** | `bert-base-chinese` 微调 | 语义层面的整体判断（"读起来像不像 AI 写的"） |
| **白盒分支** | 语言指纹特征 → MLP | 可量化的文体统计差异（标点、句长、词汇多样性、AI 偏好词…） |
| **反向证据** | 学术信号特征 → 门控 | 出现引用、术语、定义链时**下调** AI 判定（模拟"人类专业写作者"信号） |

### 输出什么

`AIDetector.predict()` 一次调用返回的不只是概率：

```
P_AI                        融合后概率
uncertainty_interval        不确定性区间（由温度校准 + bootstrap 给出）
reliability                 可靠性档位 high / moderate / low
path                        判定路径 academic / non_academic / uncertain
academic_score              领域门控得分
top_features                贡献最大的 K 个特征（含真实梯度贡献值）
highlights                  按句/词切分的 AI 信号高亮
variance_analysis           长文本分段方差（段间不一致 → uncertain）
logits{black,white,pure,full}  四组 logit，可直接对账
evidence / gate / alpha / beta 融合层内部量，便于审计
calibrated / warnings       降级状态显式告知，不静默给数
```

### 不做什么

- **不作为判定证据**。《需求书》§9.2 的负责任部署原则落在代码里：Demo 顶部固定提示条、不存储输入文本、概率明确标注为"参考信号"。
- **不声称学术不端检测**。模型在 HC3 中文语料上训练，其中"学术语料"由专业子域（医学/法律/金融/心理）**代理**，未在真实学术论文上验证 —— 这一点在代码注释、配置文件和 Web Demo 里都写明了。

---

## 二、研究方向与立论

研究问题：**双层可解释架构能否在保持检测性能的同时，给出可审计的判定依据？**

围绕这个问题有三条设计假设，其中**两条被本文自己实测推翻**，如实记录在这里 —— 这构成了本课题最实的部分：

| # | 原始假设 | 实测结果 | 现在的立论 |
|---|---|---|---|
| 1 | 融合层应优于纯黑盒 | 融合 F1 0.9887 vs 黑盒 0.9878，但 **McNemar p=0.1796 不显著**，AUC 反而 0.9997→0.9995 | 融合的价值改从**可解释性 / 学术域低误报 / 白盒兜底**论证，不再声称性能提升 |
| 2 | 学术文本更易被误判 | 方向**相反**：学术域人类 FPR 0.0055 vs 其他域 0.0265。误报最高的是 **baike 百科**（0.0586），即"正式但非学术"的语体 | 改用「**正式语体 → 误报**」立论，把 baike 作为独立对照域 |
| 3 | 反向证据门控能压制学术域误报 | 机制**已触发但幅度不足**：Δlogit 非零样本 25.92%，但 max 仅 0.132，**预测翻转 0 例** | 失败模式从"gate 恒零、机制没跑"迁移到"机制在跑、推不动决策"，论文必须区分描述 |

论文的三条科研纪律也是硬编码在代码里的（不是写在文档里的口号）：

1. **防泄漏**：词表 / B2 术语表 / Z-score 的 μσ / 温度，一律**只在 train 或 val 上 fit**；数据按 `question_id` 分组划分，分组级重叠校验必须为 0。
2. **不美化数字**：单类别输入下 AUC 无定义就返回 `auc_defined=False`，不假装算出一个值；分层指标与总体指标并列输出，不隐藏学术域误报率。
3. **门槛不得为了结果好看而下调**：特征筛选固定 `|d| > 0.2 且 p_adj < 0.05`，达不到就如实剔除。

---

## 三、技术架构

### 数据流

```
文本
 ├─ TextPreprocessor ──────────────► clean_text / n_tokens / length_tag
 │                                        │
 │   ┌────────────────────────────────────┴────────────────────────────┐
 │   │                                                                 │
 │   ▼ (黑盒)                                                          ▼ (白盒)
 BERTDetector                                                    FeatureExtractor
 bert-base-chinese 微调                                          43 个语言指纹候选
 → logit_black                                                   (A1–A8 文体 36 + B1–B4 学术 7)
                                                                 → 筛选后 25 维
                                                                      │
                                                                      ▼
                                                                 MLPDetector
                                                                 → logit_white
                                                                      │
                                            DomainClassifier ─────────┤
                                            (已标定门控)              │
                                            academic_score, gate      │
                                                                      ▼
                                                              FusionModel
                          logit_fused    = α·logit_black + (1−α)·logit_white
                          logit_adjusted = logit_fused − β·evidence·gate
                                                                      │
                                                                      ▼
                                                                Calibrator
                                                          温度缩放 → P(AI) + 区间
                                                                      │
                                                                      ▼
                                                                Explainer
                                                           top-K 特征贡献 / 文本高亮
```

### 三阶段训练

| 阶段 | 训练对象 | 冻结 | 产物 | 规模 |
|---|---|---|---|---|
| 1 | `BERTDetector` | 无 | `bert_best.pt` | 可训练参数 **102.47M**，5 epoch，约 51 分钟（RTX 5060 Laptop） |
| 2 | `MLPDetector` | 不用 BERT，输入是 25 维指纹特征 | `mlp_best.pt` + `feature_extractor.pkl` | hidden `[64, 32]`，8.4 秒 |
| 3 | `FusionModel` | BERT 与 MLP 全冻结 | `fusion_best.pt` + `calibrator.json` | α 网格搜索 + β softplus，1.1 秒 |

> **阶段 2 与阶段 1 之间没有参数连接。** 设计文档写的是"冻结 BERT 训 MLP"，但 MLP 的输入是语言指纹特征，与 BERT 的 `[CLS]` 向量之间没有任何参数连接 —— BERT 冻不冻结对阶段 2 的参数更新毫无影响。代码里没有写一行假装在冻结 BERT 的逻辑。

### 语言指纹特征（43 候选 → 25 入选）

| 组 | 维度 | 内容 | 全量入选 |
|---|---|---|---|
| A1 | 14 | 标点分布（句号/逗号/顿号/问号/感叹号/分号/冒号/引号/括号/破折号/省略号/书名号/总密度/重复标点） | 8 |
| A2 | 5 | 句长统计（均值/标准差/变异系数/最大/最小） | 5 |
| A3 | 3 | 句法复杂度（每句从句数、从句长度、逗号密度） | 2 |
| A4 | 3 | 词汇多样性（TTR、Yule's K、hapax ratio） | 2 |
| A5 | 6 | 连接词（因果/转折/递进/总结/条件/总量） | 4 |
| A6 | 1 | 确定性表达密度 | 1 |
| A7 | 1 | 模糊性表达密度 | 1 |
| A8 | 3 | 差异词表（AI 偏好词 / 人类偏好词密度，用 log-odds ratio with informative Dirichlet prior 挖掘） | 2 |
| **B1–B4** | **7** | **学术反向证据**：引用密度、术语密度、定义链、推论链 | **3** |

效应量最强的三个：`ai_lexicon_per100`（|d|=2.027）、`human_lexicon_per100`（1.331）、`hapax_ratio`（0.989）。

---

## 四、文件结构

```
D:\NLP\
├── README.md                      本文件
├── requirements.txt               依赖清单（含 torch 安装说明）
├── pytest.ini                     pytest 配置（注册 slow marker）
├── configs/
│   └── default.yaml               唯一配置源：超参、阈值、路径、特征开关
│
├── src/                           核心库（全部可 import，无 notebook 依赖）
│   ├── config.py                  配置加载 / 覆盖 / 路径解析；load_config(strict=True) 校验覆盖键存在
│   ├── utils.py                   随机种子、日志、JSON / DataFrame IO、计时
│   ├── data_loader.py             HC3 加载 → 清洗 → 去重 → 按 question_id 分组划分
│   ├── preprocessing.py           文本清洗、token 统计、长度分桶（short/medium/long）
│   ├── dictionaries.py            种子词典与正则：连接词、确定性/模糊性、引用模式、术语
│   ├── feature_engineering.py     FeatureExtractor：43 个语言指纹特征的提取、归一化、筛选、冻结
│   ├── domain_features.py         领域标签映射与"代理学术集"构建
│   ├── stats.py                   Welch t-test + Cohen's d、BH 多重比较校正、高相关去重
│   ├── train.py                   三阶段训练 + EarlyStopping + 显存不足自动降 batch + 温度校准落盘
│   ├── evaluate.py                指标 / 分层指标 / McNemar / Bootstrap CI / markdown 表格
│   ├── explain.py                 Explainer：top-K 特征贡献、文本高亮、attention 概览
│   ├── calibrate.py               Calibrator：温度缩放 + bootstrap 区间 + reliability 分档
│   ├── variance_analyzer.py       长文本滑窗切分 + 段间方差判定
│   ├── predict.py                 ★ 推理门面 AIDetector（对外唯一入口）
│   └── models/
│       ├── baselines.py           对比基线：TF-IDF+SVM / TextCNN / BiLSTM
│       ├── bert_detector.py       黑盒分支
│       ├── mlp_detector.py        白盒分支
│       ├── fusion_model.py        融合层（α 加权 + β·evidence·gate）
│       └── domain_classifier.py   领域门控（三路分流，需加载已标定 pkl）
│
├── app/
│   └── streamlit_app.py           ★ Web Demo（可解释性可视化 + 合规提示）
│
├── docs/
│   └── images/                    README「界面导览」用的运行截图（11 张，见第八节）
│
├── scripts/                       独立可执行脚本（有 --help）
│   ├── download_data.py           下载 HC3-Chinese 与 bert-base-chinese（走 hf-mirror，带断点续传）
│   ├── build_dataset.py           构建 train/val/test 划分并落盘 parquet
│   ├── run_feature_preexperiment.py  特征有效性预实验（--full-train 为权威口径）
│   └── kaggle/                    Kaggle 备份路径
│
├── notebooks/
│   ├── AI文本检测_全流程.ipynb    ★ 一体化 Notebook（六段：配置→预实验→训练→验证→解释→体检）
│   ├── _cells_prep.py             notebook 单元格源码（第 1–2 段）
│   ├── _cells_train_eval.py       notebook 单元格源码（第 3–6 段）
│   ├── build_notebook.py          从 .py 源码组装 .ipynb 并自检
│   └── _validate_run.py           ★ 把 notebook 代码格真正执行一遍做运行时验证
│
├── tests/                         390 条单元 / 集成 / 端到端测试
│   ├── conftest.py                session 级 trained_ckpts fixture（缺产物则 skip，不伪造）
│   ├── test_pipeline_smoke.py     ★ 端到端与一致性护栏（含手工重算逐位比对）
│   ├── test_streamlit_app.py      用官方 AppTest 跑 Demo
│   └── test_*.py                  各模块单测 + test_feature_leakage.py 防泄漏专用
│
├── data/                          ← 不进 git（体积大）
│   ├── raw/hc3/all.jsonl          HC3 中文原始语料
│   ├── raw/models/bert-base-chinese/
│   ├── processed/{train,val,test}.parquet
│   ├── features/                  特征提取器与筛选结果
│   └── academic/                  （预留占位）配置里有 paths.academic_dir，当前无代码写入
│
├── checkpoints/                   ← 不进 git（391 MB）★ 模型权重都在这里
└── outputs/                       ← 不进 git，实验产物与图表
```

**项目约定**：`notebooks/*.ipynb` **不要直接手改** —— `.ipynb` 是 JSON，Windows 路径 `D:\NLP` 在 Python 普通字符串里 `\N` 会直接语法错误。改内容请改 `_cells_prep.py` / `_cells_train_eval.py`，然后跑 `python notebooks/build_notebook.py` 重新生成。

---

## 五、环境配置与启动

### 前提

| 项 | 要求 | 实测环境 |
|---|---|---|
| Python | 3.13（`requirements.txt` 与 `.venv` 均按此版本） | 3.13.5 |
| PyTorch | GPU 需 CUDA 12.8+ | `torch 2.9.1+cu128` |
| GPU | 6 GB 显存以上 | NVIDIA RTX 5060 Laptop（8151 MiB，Blackwell **sm_120**） |
| 系统 | Windows / Linux 均可 | Windows |

> ⚠️ **RTX 50 系（Blackwell，sm_120）必须用 cu128 构建。** PyPI 上的 `torch` 是 CPU 版；用 CPU 版不会报错，但 BERT 单 epoch 会从约 10 分钟变成数小时。

### 安装

```bat
:: 1) 在项目根目录建独立虚拟环境（不污染 Anaconda）
cd /d D:\NLP
python -m venv .venv

:: 2) 先装 torch —— 注意这一步要单独做
::    GPU（推荐）：cu128
.venv\Scripts\python.exe -m pip install torch==2.9.1+cu128 ^
    --index-url https://download.pytorch.org/whl/cu128

::    国内加速：把 --index-url 换成 -f https://mirror.sjtu.edu.cn/pytorch-wheels/cu128
::    纯 CPU 环境：.venv\Scripts\python.exe -m pip install torch

:: 3) 再装其余依赖
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 验证安装

```bat
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
:: 期望输出类似：2.9.1+cu128 12.8 True
```

`cuda_available` 为 `False` 时不要继续跑 BERT 训练 —— 先排查驱动或 torch 构建版本。

### 用 Jupyter 跑 Notebook（可选）

> **本机的 `D:\NLP\.venv` 已经装好 `ipykernel 7.3.0` 并注册过内核**（名为 `Python (NLP/.venv)`）。
> 如果你就是在原机器上跑，可以跳过本节 —— 直接打开 Notebook，右上角内核选 `Python (NLP/.venv)` 即可。
> 换机器或重建虚拟环境时才需要执行下面两步：

```bat
:: 只装内核支持，不用装整个 Jupyter
.venv\Scripts\python.exe -m pip install ipykernel
.venv\Scripts\python.exe -m ipykernel install --user --name nlp-ai-detection --display-name "Python (NLP/.venv)"
```

然后打开 `notebooks/AI文本检测_全流程.ipynb`，**右上角内核必须选 `Python (NLP/.venv)`**。第 0 段会自动校验内核、CUDA 可用性与依赖完整性 —— 选错内核会明确报错并告诉你怎么换，而不是让你在几小时的 CPU 训练跑完之后才发现。

> ⚠️ **不要用 Anaconda 自带环境的内核跑这个 Notebook。** 那边虽然有 torch，但通常是 **CPU 构建**且**缺 jieba**：`import torch` 会成功（环境自检看不出问题），但第 1.4 段报缺包；就算补上 jieba，BERT 训练也会从约 10 分钟/epoch 变成数小时。撤销本项目的内核注册：`.venv` 里 `pip uninstall ipykernel` 再删掉 `%APPDATA%\jupyter\kernels\nlp-ai-detection\`。

---

## 六、跑通全流程：六步

以下命令均在项目根目录 `D:\NLP` 下执行，`python` 均指 `.venv\Scripts\python.exe`。

### Step 0 · 确认配置

所有超参、阈值、路径都集中在 `configs/default.yaml`，改参数只改这一个文件。两个最常用的开关：

```yaml
data:
  max_per_class: null   # null = 不采样；调试时可设 2000
  sources: null         # null = HC3 中文全量；也可指定 ["medicine", "law", ...]
```

### Step 1 · 下载数据与预训练权重

```bat
python scripts\download_data.py --what hc3,bert
:: 只列文件不下载（排查网络时用）
python scripts\download_data.py --what hc3 --list-only
```

产出 `data/raw/hc3/all.jsonl`（21.73 MB）与 `data/raw/models/bert-base-chinese/`。

> `huggingface.co` 在国内不可达，脚本默认走 `hf-mirror.com`，可用 `--endpoint` 覆盖。脚本不猜测文件清单（先列 API 再决定下载什么），带断点续传，并按**仓库清单里的真实大小**校验（不是 `Content-Length` —— 镜像会 gzip，压缩前后字节数不可比）。

### Step 2 · 构建数据集

```bat
python scripts\build_dataset.py --config configs/default.yaml
```

产出 `data/processed/{train,val,test}.parquet` + `split_manifest.json`，并打印过滤明细与划分统计。实测：

| 子集 | 行数 | 问题数（分组） | 人类 | AI | short/medium/long |
|---|---|---|---|---|---|
| train | 26,243 | 8,982 | 14,435 | 11,808 | 19,296 / 6,862 / 85 |
| val | 3,729 | 1,283 | 2,049 | 1,680 | 2,797 / 924 / 8 |
| test | 7,377 | 2,566 | 3,996 | 3,381 | 5,372 / 1,984 / 21 |

原始 12,853 问答对 → 展平 39,781 行 → 清洗后 37,349 行（非中文 824 / 过短 1,070 / 重复 538）。划分是**按 `question_id` 分组**做的，分组级重叠为 0（防泄漏校验在第 1.5 段与 `tests/test_feature_leakage.py` 双重看守）。

> 注意 `long` 桶只有 85/8/21 条且 **AI 侧为 0** —— 这是语料结构属性（HC3 里 AI 答案最长 312 token，够不到 512 的 long 阈值），不是抽样偶然。长文本方案因此只能做机制演示，见第八节 8.9 的定位说明。

### Step 3 · 特征预实验（特征筛选）

```bat
:: 权威口径：在完整 train split 上学习词表/μσ 并做筛选
python scripts\run_feature_preexperiment.py --full-train

:: 只做学术代理子域的口径对比
python scripts\run_feature_preexperiment.py --academic

:: 快速试跑（每类抽样；数字不可写进论文）
python scripts\run_feature_preexperiment.py --n-per-class 1000
```

产出 `outputs/feature_significance_report.{csv,md}` 与 `data/features/feature_extractor.pkl`、`selected_features.json`。

> **这一步必须在训练前跑。** `train_mlp` 会**加载**这里冻结的 `feature_extractor.pkl`（而不是自己重新 fit），从而保证"报告里写的特征"和"模型实际用的特征"是同一套。缺少该文件时 `train_mlp` 会打 warning 并提示先跑本步。
>
> ⚠️ 历史教训：早期版本 `train_mlp` 内部重新 fit，导致报告（抽样口径）与模型（全量口径）各得 25 维但**内容不同**，且因为维度相同**加载错文件不报错**。现在已统一为全量口径。

### Step 4 · 三阶段训练

`train.py` 是**库函数**（没有 CLI），直接调用：

```bat
:: 全量三阶段（BERT 约 51 分钟，总计约 1 小时）
python -c "from src.config import load_config; from src.train import train_all; train_all(load_config('configs/default.yaml'), stages=(1,2,3), verbose=True)"

:: 只重跑白盒 + 融合（复用已冻结的 BERT，省下约 51 分钟）
python -c "from src.config import load_config; from src.train import train_all; train_all(load_config('configs/default.yaml'), stages=(2,3), verbose=True)"

:: 只重跑融合层（改了门控标定或校准设置时用）
python -c "from src.config import load_config; from src.train import train_all; train_all(load_config('configs/default.yaml'), stages=(3,), verbose=True)"
```

> `load_config` 在 **`src.config`**，不在 `src.utils`。
> 长任务请用受管后台方式启动并把日志落盘（`> outputs/logs/train.log 2>&1`），不要用 shell 的 `&` / `nohup` —— 进程会被回收。
> 只跑部分阶段时，`train_all` 会与既有 `train_summary.json` **合并**，不会把未重跑阶段的指标抹掉。

也可以用 Notebook 跑：打开 `notebooks/AI文本检测_全流程.ipynb`，在参数区控制：

| 目的 | 参数 |
|---|---|
| 先确认链路能跑通 | `QUICK_MODE = True`（每类 2000、BERT 1 epoch，约 5 分钟） |
| 正式跑实验 | `QUICK_MODE = False`（BERT 5 epoch，约 45 分钟） |
| 只做推理与评估 | `RUN_BERT = RUN_MLP = RUN_FUSION = False`，直接执行第 4 段 |
| 重新构建数据集 | `REBUILD_DATASET = True` |
| 换子领域 | `DATA_SOURCES = ["medicine", "law", "finance", "psychology"]` |

### Step 5 · 测试验证

**（a）回归测试** —— 390 条，约 30 秒：

```bat
python -m pytest
:: 跳过需要真实训练产物的 slow 用例
python -m pytest -m "not slow"
```

**（b）模型评测** —— 用 Notebook 第 4 段（四配置对比 / Bootstrap 置信区间 / 分层指标 / 长度匹配对照 / McNemar / 学术域 FPR / 路由诊断），产出汇总文件。

**（c）Notebook 全段运行时验证** —— 无需打开 Jupyter：

```bat
:: 把第 1–39 格真跑一遍（跳过会启动训练的第 18/19/20 格），约 5 分钟
python notebooks\_validate_run.py --cells 1:40 --skip 18,19,20

:: 只看单元格编号与首行
python notebooks\_validate_run.py --list
```

> ⚠️ **必须整区间重跑，不能从中间某格起跑。** 验证器的命名空间每轮从零重建，从中间起跑会立刻 `NameError`，且与真实故障无关。

### Step 6 · 用模型做推理 / 启动 Demo

见下方 [第七节](#七用训练好的模型做实际应用)。

---

## 七、用训练好的模型做实际应用

### 7.1 最小示例

```python
from src.config import load_config
from src.predict import AIDetector

# 一次装配，多次打分。加载 BERT 约 30 秒，之后单条推理是毫秒级。
det = AIDetector(load_config("configs/default.yaml"), "checkpoints")

r = det.predict("这是一段待检测的中文文本。")

print(r["P_AI"])                  # 0.98...
print(r["path"])                  # 'non_academic' / 'academic' / 'uncertain'
print(r["reliability"])           # 'high' / 'moderate' / 'low'
print(r["uncertainty_interval"])  # (0.97, 0.99)
```

> **关于运行位置**：`src` 是项目内的包，不在 `site-packages` 里，所以脚本要能 `import src`。
> 把上面的代码存成 `D:\NLP\demo.py`（**项目根目录**）后在根目录执行 `python demo.py` 即可；
> 如果放在子目录（如 `D:\NLP\demo\run.py`），需要在文件开头补一句：
>
> ```python
> import sys; sys.path.insert(0, r"D:\NLP")
> ```

实际运行输出（**真实跑出来的，非示意**）。

先用真实测试集样本确认概率方向没有搞反 —— 这一步很值得做：`P_AI` 若取错类别索引，AUC 会从 0.999 掉到 0.001，但**代码不会报任何错**。

| 检查项 | 结果 |
|---|---|
| 抽样 | test 集分层抽 240 条（AI 120 / 人类 120） |
| 真实 AI 样本的平均 `P_AI` | **0.9977** |
| 真实人类样本的平均 `P_AI` | **0.0283** |
| 以 0.5 为阈值的准确率 | 0.9875 |
| AUC（正类 = AI） | **0.9994** ✓ |
| 若把 `P_AI` 反过来（假定方向搞反） | AUC = 0.0006 ✗ |

方向确认无误。再看两条真实样本的完整输出。

**① 真实 AI 生成的答案**（来源 `nlpcc_dbqa`，172 字符）

> Visual Basic（简称 VB）是微软推出的一种用于构建 Windows 应用程序的程序设计语言。它是一种面向对象的编程语言，具有丰富的内置函数库和强大的…（下略）

| 字段 | 值 |
|---|---|
| `P_AI` | **0.9967** ← 真值是 AI，判对 |
| `uncertainty_interval` | `[0.9945, 0.9983]` |
| `reliability` | `high` |
| `path` | `non_academic` |
| `logits.black` | `[-5.2294, 6.0198]` |
| `logits.white` | `[-0.7169, 0.9944]` |
| `logits.pure` | `[-2.9732, 3.5071]`（α 加权，α=0.5） |
| `logits.full` | `[-2.9732, 3.5071]` ← 与 `pure` **逐位相同** |
| `gate` / `evidence` | `0.0` / `0.126663` |
| `alpha` / `beta` | `0.5` / `1.0423` |
| `n_chars` / `n_tokens` | 172 / 129 |
| 贡献前 5 特征 | `punct_period_per100` −0.8699 (human)、`human_lexicon_per100` +0.8325 (ai)、`sent_len_std` −0.3350 (human)、`conn_total_per100` −0.3175 (human)、`sent_len_min` +0.2377 (ai) |

> `logits.full` 与 `logits.pure` 完全相同，是因为 `gate=0` —— 门控为 0 时反向证据项 `β·evidence·gate` 恒为 0。这正是第九节负面结果 ② 在单条样本上的具体表现。

**② 真实人类写的答案**（来源 `baike`，174 字符）

> 对象关系映射（英语：Object Relational Mapping，简称 ORM，或 O/RM，或 O/R mapping），是一种程序设计技术，用于实现面向对象…（下略）

| 字段 | 值 |
|---|---|
| `P_AI` | **0.0068** ← 真值是人类，判对 |
| `uncertainty_interval` | `[0.0037, 0.0106]` |
| `reliability` | `high` |
| `path` | `non_academic` |
| `logits.black` | `[3.5318, -4.9398]` |
| `logits.white` | `[1.3998, -1.4506]` |
| `logits.pure` / `logits.full` | `[2.4658, -3.1952]` / `[2.4658, -3.1952]` |
| `gate` / `evidence` | `0.0` / `0.126663` |
| `n_chars` / `n_tokens` | 174 / 139 |

> **关于 `top_features` 的解释边界**：`contribution = value × ∂logit_white[AI]/∂value`，是一阶归因，**不能**读作"该特征造成了这个概率"。同一个特征在不同样本上贡献符号相反是正常的（MLP 是非线性的，梯度随样本变化，且特征之间存在相关性）。这一限制在 `src/explain.py` 的模块 docstring 里已明确写出。

**③ 一个必须知道的行为特征**：极短输入（60 字符量级）会让模型给出很强的"人类"倾向，即使内容是典型的 AI 腔。这**不是**方向搞反（上面 240 条已排除），而是**极短文本超出训练分布**：HC3 里 AI 答案的 token 中位数在 100 以上，很短的输入会让黑盒分支给出很强的"人类"倾向（白盒分支同样判人类）。**结论：不要拿很短的一句话做判定。** 实际使用时输入长度应与训练语料同量级（本语料主体在 50–300 token）。Demo 里的「典型 AI 生成」示例因此取自 test 集的完整真实样本（339 字符，P_AI ≈ 0.9999），而不用人工编写的短句。

### 7.2 返回字段说明

| 字段 | 类型 | 说明 |
|---|---|---|
| `P_AI` | float | 融合 + 校准后的 AI 生成概率 |
| `uncertainty_interval` | tuple | 不确定性区间；`calibrated=False` 时为 `(0.0, 1.0)` |
| `reliability` | str | `high` / `moderate` / `low`，由区间宽度与校准状态决定 |
| `path` | str | `academic` / `non_academic` / `uncertain`（域门控三路分流） |
| `academic_score` | float | 领域门控得分 0–1 |
| `top_features` | list[dict] | 贡献最大的 K 个特征（`explain.top_k` 控制，默认 10）。每项含 `name` / `value` / `gradient` / `contribution` / `direction`（`ai`\|`human`\|`neutral`）/ `family`（`A`\|`B`）/ `is_academic_evidence`。`gradient` 是**真实梯度** `∂logit_white[AI]/∂特征`，不是事后近似的权重 |
| `highlights` | list | 文本高亮片段（AI 信号 / 人类信号），按 `clean_text` 对齐 |
| `variance_analysis` | dict\|None | 长文本分段方差；短文本为 `None` |
| `logits` | dict | `{black, white, pure, full}` 四组 logit，可直接对账 |
| `evidence` / `gate` | float | 融合层内部量（反向证据强度 / 门控值） |
| `alpha` / `beta` | float | 融合权重 / 反向证据权重 |
| `calibrated` | bool | 是否拿到了 `calibrator.json` |
| `temperature` | float\|None | 温度值 |
| `raw_probability` | float | 校准前概率 |
| `n_chars` / `n_tokens` | int | 字符数 / token 数（用于判断是否触发截断或滑窗） |
| `truncated` | bool | 是否被 `bert.max_len` 截断 |
| `warnings` | list | 降级与异常提示，**务必读这个字段** |

### 7.3 批量推理

```python
results = det.predict_batch(["文本一……", "文本二……", "文本三……"])
probs = [r["P_AI"] for r in results]
```

`predict_batch` 刻意逐条调用 —— 保证结果与单条 `predict()` **逐位一致**，不出现"批处理路径和单条路径算法不同"这类难查的偏差。

### 7.4 启动 Web Demo

```bat
.venv\Scripts\streamlit run app\streamlit_app.py --server.port 8501
```

浏览器打开 `http://localhost:8501`。**界面的逐页签功能讲解（含 11 张运行截图）见[第八节](#八web-demo-界面导览截图讲解)**。功能要点：

- 顶部**固定合规提示条**（结果仅供参考、不作判定证据、不存储输入文本）
- 结果区：P(AI)（4 位小数）+ 区间横条 + 可靠性 / 判定路径档位
- 五个解释页签：**特征证据**（top-K 特征贡献表 + 条形图 + B 类学术证据表）/ **文本高亮**（AI / 人类偏好词着色）/ **长文本分段**（滑窗段得分 + 段间方差判定）/ **诊断**（四组 logit、α、β、evidence、gate、温度、完整原始返回）/ **计算过程**（四步公式链 + 本次输入的真实数值代入）
- 内置 5 个示例文本（AI 侧示例取自 HC3 test 集真实样本；含一个超长文本触发分段分析）

模型用 `@st.cache_resource` 缓存，只加载一次。

### 7.5 接入自己的系统时的三条注意事项

1. **checkpoint 目录必须完整**。缺 `bert_best.pt` / `mlp_best.pt` / `fusion_best.pt` / `feature_extractor.pkl` / `domain_classifier.pkl` 中任何一项，`AIDetector.__init__` 会**直接报错**，不会悄悄换个默认值。特别是 `domain_classifier.pkl` —— 未标定的门控在 HC3 上 `gate` 中位数恒为 0、`route()` 退化成常量，反向证据分支会**静默失效**，所以要在这里就拦住。

2. **`calibrator.json` 缺失时行为是"降级"而非"报错"**。区间退化到 `[0, 1]`、`reliability` 固定 `low`、`calibrated=False`。这是有意的设计：置信度误用正是本课题要防的风险之一，宁可说"不知道"，也不给一个看起来精确却毫无依据的区间。**但你的下游逻辑必须处理这个情况**，不能把 `[0,1]` 当成真实区间。

3. **空输入会带 warning，不静默返回 0.5**。静默给 0.5 会让调用方无法区分"模型认为中立"和"根本没读到内容"。同理，超长文本触发滑窗时**封顶 32 段**（均匀采样），避免十万字符的输入把单次推理拖成分钟级 —— 此时 `n_tokens` 与 `truncated` 会告诉你实际发生了什么。

---

## 八、Web Demo 界面导览（截图讲解）

> 以下 11 张为当前版本的**真实运行截图**，按「输入 → 结果 → 五个解释页签 → 超长文本完整示例」的实际使用顺序排列。启动方式见 §7.4；截图中的数值均为实跑结果，非示意值。

### 8.1 总体布局与合规提示

![Demo 首页：左栏输入区 + 右栏结果展示](docs/images/demo_01_home.png)

页面分两栏：左侧是**输入区**，右侧是标题、合规提示与结果展示。顶部红框是**固定合规提示条**，逐字写明了：结果只是参考信号、不作为判定证据、不存储输入文本；模型在 HC3 中文语料上训练，其中「学术语料」由专业子域（医学/法律/金融/心理学）**代理**、未在真实学术论文上验证；检测对「正式但非学术」的语体更敏感。这不是装饰文案 —— 《需求书》§9.2 的负责任部署原则就落在这条提示上。

### 8.2 输入区：示例选择与显示控制

![输入区：示例下拉框展开](docs/images/demo_02_input_controls.png)

侧栏三个控件：

- **示例文本下拉**：5 个预置示例各演示框架的一条路径 ——「典型 AI 生成」是 HC3 test 集的**真实 AI 样本**（每条示例入库前都实跑验证过判定结果）；「典型人类写作」演示人类侧判定；「学术式表述」触发学术分支与领域门控；「引用格式（人类信号）」演示引用标记对反向证据的贡献；「超长文本（触发分段）」演示滑窗机制（见 8.9）。
- **展示的特征贡献数**（滑条，3–25）：只控制「特征证据」页签显示 top 几条，**不影响判定结果**。
- **显示诊断信息**（复选框）：勾选后才展示「诊断」页签内容，平时保持界面简洁，答辩被追问内部数值时勾上现场核对。

### 8.3 检测结果主区

![检测结果主区：P(AI)、可靠性、判定路径与区间条](docs/images/demo_03_result_main.png)

三个主指标：

- **P(AI)**：4 位小数显示（避免 0.9999 被舍入成 1.000 的绝对化观感）；
- **可靠性**：由区间宽度与校准状态分档（high / moderate / low）；
- **判定路径**：学术 / 非学术 / 不确定，域门控三路分流的结果。

下方的区间横条给出**不确定性区间**（本例 [0.9998, 1.0000]，宽 0.0002），两端标注「0.0 更像人类 / 1.0 更像 AI」。

黄色告警是**显式告知截断事实**：本条 339 token 超过黑盒 max_len=256，黑盒 logit 只基于前 256 token，整篇判定要结合「长文本分段」页签 —— 模型不掩盖自己没读完的部分。

### 8.4 特征证据页签（白盒分支归因）

![特征证据：贡献表](docs/images/demo_04_feature_evidence_table.png)

表格按**贡献 = 特征值 × 对数几率梯度（∂logit_white[AI]/∂特征）**降序展示 top-K 特征（K 由侧栏滑条控制，默认 10）。要点：

- `gradient` 是**真实梯度**，不是事后近似的权重；
- 方向列 `→AI` / `→人类` 标明该特征把判定往哪边推（正贡献推 AI，负贡献推人类）；
- 本例中 `ttr`（词汇多样性）与 `ai_lexicon_per100`（AI 偏好词密度）是最强的推 AI 证据，`hapax_ratio`（低频词比例）与 `hedging_per100`（模糊语密度）反向。

![特征证据：贡献条形图 + 学术反向证据表](docs/images/demo_05_feature_evidence_chart.png)

下半部分是同一数据的**横向条形图**（正负贡献与幅度一眼可读），以及**学术反向证据（B 类）独立表格**：B 类特征单独列出，即便入选也不直接参与整篇判定 —— 要通过领域门控才生效（截图中的说明文字写明了这一点）。未入选时该表会明示「该分支不参与本次判定」。

### 8.5 文本高亮页签

![文本高亮：AI / 人类偏好词着色与命中统计](docs/images/demo_06_text_highlight.png)

对输入文本按**全局最长匹配规则**命中 A8 差异词表，AI 偏好词与人类偏好词分别着色。顶部给出命中统计（本例 AI 侧 26 处、人类侧 5 处），底部列出全部命中词，便于核对每个高亮是不是词表成员。注意页面自己写明的边界：**高亮只是词表/规则的命中，不是判定依据 —— 判定来自融合结果**。

### 8.6 长文本分段页签（段数不足时的诚实行为）

![长文本分段：单段时如实报不确定](docs/images/demo_07_variance_single_segment.png)

机制来自设计文档 §6.1 方案 A：**整篇滑窗 → 逐段完整打分 → 按段间方差形态下结论**。判定规则：段数 ≥ 3 才能可靠估计方差；段得分均值 ≥ 0.6 且段间方差 ≤ 0.01 → AI 生成；方差大（段落质量起伏，更像人写）→ 人类写作；其余 → 不确定。

本条 339 token 的文本在分段所用的**词级分词**口径下不足一个窗口（窗口 256 词），因此只切出 **1 段**（不足 3 段），页面**如实报 `uncertain`** 而不是硬给结论 —— 单段均值 1.0000 与整篇 P(AI) 0.9999 完全一致，但结论明确标注「段数 1 < 3，方差估计不可靠」。宁可说不知道，也不编造结论。

### 8.7 诊断页签

![诊断：logits、融合内部量与温度](docs/images/demo_08_diagnostics.png)

勾选侧栏「显示诊断信息」后可见模型内部状态：

- **四组 logits**（black / white / pure / full），可与「计算过程」页签逐项对账；
- **融合层内部量**：α=0.5000（黑盒权重）、β=1.0423（反向证据强度）、evidence=0.1267（证据值）、gate=0.5000（门控值）；
- **校准温度 T=1.1360**（验证集上拟合，T > 1 表示模型原本过度自信）；
- **完整原始返回 JSON**（答辩现场可直接核对）。

页面同时写明：反向证据的修正量为 β·evidence·gate，**若 gate 长期接近 0，说明该分支实际未参与判定 —— 这属于必须如实报告的负面结果**（对应[第九节](#九实测结果)负面结果 ②）。

### 8.8 计算过程页签

![计算过程：四步公式链与真实数值代入](docs/images/demo_09_calculation_process.png)

把 P(AI) 的完整计算链摊开成**四步公式**，每一步右侧代入**本次输入的真实前向数值**（非示意值，可与「诊断」页签逐项核对）：

| 步骤 | 公式 | 本例代入 |
|---|---|---|
| ① 两分支前向 | z_black = BERT(x)，z_white = MLP(φ(x)) | [-5.5970, 6.6227] / [-4.3867, 4.5681]，并注明类 1 = AI |
| ② α 加权融合 | z_fused = α·z_black + (1−α)·z_white | α=0.5000 → [-4.9889, 5.5954]，与 logits.pure 一致 |
| ③ 学术反向证据单侧修正 | z_adj[AI] = z_fused[AI] − β·evidence·gate | 修正量 0.0660 → [-4.9889, 5.5294]，与 logits.full 一致；只压 AI 位、不反向抬高 |
| ④ 温度校准 softmax | P_AI = softmax(z_adj/T)[1] | T=1.1360 → 手算复现 0.9999047… |

末尾给出 **16 位完整精度 P_AI = 0.999904760737185**，并注明主区显示的 0.9999 是 4 位舍入，**不是把数值截断为 1**。页首同时保留截断提示（黑盒 logit 仅基于前部 token 计算）。

### 8.9 超长文本完整示例：滑窗分段判定

![超长文本示例：920 token 触发分段](docs/images/demo_10_long_text_input.png)

选择「超长文本（触发分段）」示例（一句重复 40 次，920 token）：整篇 P(AI) = 0.8200，走非学术路径。920 token 远超 max_len=256，整篇判定必须依赖分段结论 —— 这正是 8.3 截断告警所指的场景。

![超长文本分段：三段一致偏 AI](docs/images/demo_11_variance_three_segments.png)

滑窗切出 **3 段**，逐段完整打分后：段得分均值 0.7099 ≥ 0.6、段间方差 0.0016 ≤ 0.01，三段高度一致偏 AI → **分段判定 `ai`**（判定理由的代入数值直接写在结论旁）。柱状图展示三段各自得分，段间一致性一目了然。

> ⚠️ **定位说明**：HC3 里 AI 文本最长 312 token，长文本方案在本语料上**结构性无法用真实 AI 长文本验证**（long 桶结构性地没有 AI 样本），所以「超长文本」示例是**机制演示**，不是性能证据。论文中同样如此定位。

---

## 九、实测结果

### 测试集总体指标（HC3 中文全量，test 7,377 条）

> 所有指标均在 **test** 上计算。`val` 仅用于早停与模型选择（含 α 网格搜索），**不是干净的测试集，其数字不得写进论文表格**。

| 模型 | N | Accuracy | Precision | Recall | F1 | AUC | FPR-学术 | FPR-其他 |
|---|---|---|---|---|---|---|---|---|
| 黑盒 BERT | 7377 | 0.9887 | 0.9782 | 0.9976 | 0.9878 | 0.9997 | 0.0055 | 0.0265 |
| 白盒 语言指纹 MLP | 7377 | 0.9299 | 0.9158 | 0.9329 | 0.9242 | 0.9822 | 0.0349 | 0.0944 |
| 纯融合 α 加权 | 7377 | 0.9896 | 0.9802 | 0.9973 | 0.9887 | 0.9995 | 0.0027 | 0.0253 |
| **完整融合 + 反向证据** | 7377 | 0.9896 | 0.9802 | 0.9973 | 0.9887 | 0.9995 | 0.0027 | 0.0253 |

### 四个必须如实写的负面结果

1. **融合相对黑盒的提升没有统计依据。** McNemar（`on="correctness"`）n01=10 / n10=4，**p=0.1796 不显著**；AUC 反而从 0.9997 降到 0.9995。所以"融合提升性能"在 HC3 上站不住，融合的价值要改从**可解释性 / 学术域低误报 / 白盒兜底**去论证。

2. **反向证据分支在测试集上零影响。** 纯融合 vs 完整融合 n01=n10=0，预测**逐位相同**。机制诊断显示：Δlogit 恒为 0 的样本 5,465/7,377 = 74.08%，其余 25.92% 确有非零修正，但 |Δlogit| 最大仅 **0.1320**，**预测翻转 0 例**。根因是 HC3 上模型极度自信（黑盒 AUC 0.9997），0.13 的 logit 量级推不动任何决策 —— 失败模式已从"门控恒零、机制根本没触发"迁移到"机制已触发、幅度不足"，论文中必须区分描述。

3. **温度校准没有改善置信度。** T=1.1360，**ECE 0.007440 → 0.008347（反升）**。原因是模型本身已校准良好（ECE 在 1e-3 量级）。这是 negative result，**论文不得声称"校准提升了可靠性"**。

4. **"学术文本更易被误判"这个假设方向是反的。** 学术域人类 FPR 0.0055 vs 其他域 0.0265（**学术域更低**）；白盒 0.0349 vs 0.0944 同样更低。真正的高误报域是 **baike 百科**（黑盒 0.0586，全子域最高）。

### 长度捷径对照实验（回应"你只是学到了长度"）

HC3 里存在结构性捷径：AI 文本 `n_tokens` 上限 **312**，"超过 312 token 必为人类"100% 成立。用长度匹配子集（`n_tokens ∈ [50, 250]`，按 10 箱对齐，N=4,044，human/AI 各 2,022）复测：

| 模型 | 全量 F1 | 长度匹配 F1 | ΔF1 | ΔAUC |
|---|---|---|---|---|
| 黑盒 BERT | 0.9878 | 0.9895 | +0.0016 | +0.0001 |
| 白盒 MLP | 0.9242 | 0.9283 | +0.0041 | −0.0003 |
| 完整融合 | 0.9887 | 0.9907 | +0.0020 | +0.0002 |

ΔAUC ≤ 0.0003，F1 全部略升 → **高分不是长度捷径撑起来的**，可以直接回应这项质疑。

---

## 参考资料

- `configs/default.yaml` —— 所有超参与阈值的唯一来源，每项都带设计依据注释
- `src/train.py` / `src/evaluate.py` 的模块 docstring —— 记录了实现与设计文档的**刻意偏离**及理由
- `outputs/notebook_eval_summary.md` —— 最近一次全量评测的完整指标
- `outputs/feature_significance_report.md` —— 43 个候选特征的效应量、方向、激活率与筛选结论
- 《需求书 v2.2》/《详细设计文档》/《研究方案》/《实施计划》—— 本项目设计阶段的四份文档
