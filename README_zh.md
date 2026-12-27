# ECASP

[English](README.md) · [模型代码](workflow/redesign/) · [早期权重使用指南](https://github.com/SystemsDevBio-Lab/ECASP/blob/51b70c62d14acc787bd4c06f98e1a6f8e2c846be/README_zh.md)

**ECASP（Expression-Conditioned AI for Splicing Prediction）** 研究两个相互关联的问题。DNA 序列中的哪些位置可能成为剪接受体或供体？在基因表达谱不同的 15 个发育系统中，同一位点的使用率如何变化？

[![图 5a · ECASP 模型架构](Logo.png)](docs/architecture.svg)

## 使用已发布的模型预测

[预训练模型](checkpoints/seed27021/)包含**序列层（seed 1，学习率 4 × 10⁻⁴）**和**条件层（r368kdspan，seed 27021，fold −1）**。条件层使用全部训练染色体拟合，权重文件内含投影矩阵、标准化参数及 15 个发育系统的表达谱。模型目录还提供合并使用率的基线 logit 和固定校准曲线。直接预测无需原始训练数据。

### 在 CPU 上运行 MAP2 示例

使用 Python 3.10 或更高版本，在仓库根目录运行以下命令。[示例文件](examples/predict/map2_grch38.fa)已包含 `chr2:209696351 G>T` 所在的 GRCh38 参考序列窗口。

```bash
python -m pip install "torch>=2.2.1" numpy pandas h5py biopython pysam
python workflow/redesign/predict.py --example > map2.json
```

打开 `map2.json`，查找 **chr2:209696350** 的供体丢失事件（`DL`）。预期结果如下，末位可能因计算设备略有差异。

| 指标 | REF | ALT | REF − ALT |
| --- | ---: | ---: | ---: |
| 序列层供体概率 | 0.889008 | 0.014425 | 0.874582 |
| 神经元中预测的供体使用率 | 0.073482 | 0.000021 | 0.073461 |

第一行的差值衡量序列对供体位点的支持程度下降了多少。第二行表示模型预测神经元中该供体的使用率下降约 **7.35 个百分点**。结果还包含相邻位点的供体增益事件。这个示例来自训练染色体，用于演示预测流程。

### 对自己的变异或参考位点打分

准备带有索引的 GRCh38 FASTA，染色体名使用 `chr` 前缀。指定转录本链方向和 **1-based 基因组坐标**。正负链均按基因组正向填写大写 REF 和 ALT。预测单个位点时，坐标取紧邻内含子的外显子碱基，类型填 `donor` 或 `acceptor`。如需 GPU，加上 `--device cuda:0`。

```bash
FASTA=/path/to/GRCh38.fa
python workflow/redesign/predict.py --fasta "$FASTA" --strand + \
  --variant chr2:209696351:G:T > variant.json
python workflow/redesign/predict.py --fasta "$FASTA" --strand + \
  --site chr2:209696350:donor > site.json
```

- **变异预测**　`sequence_delta` 给出 ±50 nt 内受体增益、受体丢失、供体增益和供体丢失（`AG`、`AL`、`DG`、`DL`）各自最大的概率变化。`sequence_score` 取其中最大值。达到 `--threshold`（默认 0.1）的事件会输出 15 个系统的 `usage_ref`、`usage_alt` 和 `signed_change`。`events` 为空表示没有事件达到阈值。被删除位点的 `pos_alt` 为 −1。
- **参考位点预测**　`sequence_probability` 是指定类型的位点概率。`usage` 给出各系统的使用比例，`centered_logit_shift` 给出相对基线的 logit 偏移。
- **早期版本**　旧版 `ecasp predict`、`ecasp variant` 和 `gradient-rbp-attribution` 的用法见[早期指南](https://github.com/SystemsDevBio-Lab/ECASP/blob/51b70c62d14acc787bd4c06f98e1a6f8e2c846be/README_zh.md)。[当前预测脚本](workflow/redesign/predict.py)自动加载两层新版权重。

## ECASP 如何学习位点使用率

### 1. 序列层

[合并注释脚本](workflow/redesign/build_merged_annotation.py)整合 GENCODE v32 与胚胎长读长转录本。每个基因的阳性标签取所有保留转录本的剪接位点并集。仅由长读长支持、且距同链同类型 GENCODE 位点不超过 30 nt 的新位点从阳性标签中排除。位点坐标取紧邻内含子的外显子碱基。

[序列网络](ecasp/train_base/model.py)在目标区间两侧各使用 5,000 nt 的上下文。训练完成后冻结序列层，[提取位点特征](workflow/redesign/round2_embed.py)。在残差网络的四个阶段分别取位点处的 32 个通道值和 ±50、±300 nt 范围内的通道均值，每个位点共 **384 维特征**。

### 2. 表达条件层

对每个位点和发育系统，[剪接读段计数脚本](workflow/redesign/round2_usage_reads.py)统计使用该位点的读段数 `R` 和能判断该位点使用情况的读段数 `N`。分母包括使用该位点或支持竞争性剪接的读段。未剪接或在到达剪接位置前就终止的读段不参与计数。仅当 `N > 0` 时，观测使用率为 `R/N`。

[表达向量](workflow/redesign/rbp458_condition.py)包含 **368 个 RNA 结合蛋白（RBP）基因和 346 个额外的标志基因**。短读长计数按系统汇总，转换为 `log(1 + CPM)`，再用训练系统的均值和标准差进行标准化。固定投影保留训练系统的表达向量，以及有可用敲低数据的 RBP 所对应的基因方向。

[FiLM 模型](workflow/redesign/sys_train.py)把序列特征映射为 32 维位点向量 `h_s`。系统表达谱决定各通道的缩放参数和偏置。系统 `c` 中位点 `s` 的使用率由下式给出。

```text
D(s,c) = wᵀ [γ(c) ⊙ h_s + β(c)]
logit u(s,c) = logit u_pool(s) + D(s,c) − mean_train D(s,·)
```

共同基线为所有训练系统中使用该位点的读段总数除以有效读段总数。训练纳入合并使用率在 0.02 至 0.98 之间、且至少两个训练系统有有效读段的位点。二项损失对每个位点和系统组合最多计入 100 条有效读段，超过上限时分子、分母同比例缩放。训练时用截限后的深度加权计算中心化均值。敲低实验的辅助损失鼓励模型预测的跨位点变化与实验观测一致。

## 运行研究流程

如需训练，先运行 `python -m pip install -e .` 安装完整软件包。研究脚本保留了原始环境中的路径。运行前请按实际数据位置调整相关脚本中的输入路径和 `BASE` 常量，示例中的 shell 变量 `BASE` 指向同一项目目录。准备表达数据还需要 `anndata` 和 `scanpy`。

### 准备数据并训练序列层

1. 准备 GRCh38 FASTA 和 [build_merged_annotation.py](workflow/redesign/build_merged_annotation.py) 所需的注释文件。人类染色体划分方案以 chr6、chr11 为验证集，以 chr1、chr3、chr5、chr7、chr9 为测试集。
2. 设置 `BASE` 和 `FASTA`，使用合并注释训练序列模型。

```bash
python workflow/redesign/build_merged_annotation.py --out-dir "$BASE/annotation"
python -m ecasp create-data \
  --annotation-gff "$BASE/annotation/treatment.gff3" --genome-fasta "$FASTA" \
  --parse-type union --exclude-sites "$BASE/annotation/excluded_sites.tsv" \
  --split-method human --flanking-size 10000 --output-dir "$BASE/datasets/treatment/"
python -m ecasp train \
  --train-dataset "$BASE/datasets/treatment/dataset_train.h5" \
  --test-dataset "$BASE/datasets/treatment/dataset_test.h5" \
  --output-dir "$BASE/models/" --project-name round1_treatment_lr4e4 --exp-num seed1 \
  --model SpliceAI --flanking-size 10000 --random-seed 1 --epochs 7 --lr 4e-4 \
  --loss focal_loss --focal-alpha 0.2 1.0 1.0 --focal-gamma 2.0 \
  --scheduler CosineAnnealingWarmRestarts --cosine-t0 7
```

3. 在 `BASE/round2/` 下准备以下文件。位点特征、读段计数和敲低数据中的位点索引必须一致。计数和表达矩阵的前 145 行为细胞类型，后 15 行按 [`SYS` 中的顺序](workflow/redesign/sys_train.py)排列发育系统。训练脚本用 Python 切片 `145:160` 读取系统数据。

| 文件 | 准备方法 |
| --- | --- |
| `usage/sites.tsv` | 使用长读长转录本矩阵和细胞信息生成[细胞类型表](workflow/redesign/round2_celltypes.py)和[位点索引](workflow/redesign/round2_usage.py)。 |
| `usage_reads/counts.npz` | 用 [round2_usage_reads.py](workflow/redesign/round2_usage_reads.py) 从长读长比对结果统计剪接证据。`usage/` 下按转录本统计的计数使用不同的分母。 |
| `features/emb_lr4e4.npy` | 运行 [round2_embed.py](workflow/redesign/round2_embed.py)，用 `--model` 指定训练好的序列层权重，用 `--out` 指定新目录。把输出的 `site_features.npy` 重排为 `(-1, 384)` 后保存到此处。 |
| `condition/rbp368rec.npz` | 准备短读长表达矩阵和研究所用 RBP 列表，依次运行 [marker_recompute.py](workflow/redesign/marker_recompute.py)（`--source record`）、[sysscale_condition.py](workflow/redesign/sysscale_condition.py) 和 [rbp458_condition.py](workflow/redesign/rbp458_condition.py)（`--list user368rec`）。 |
| `kd_anchors_r368/{anchors.npz,experiments.tsv}` | [将敲低数据映射到位点](workflow/redesign/kd_anchors.py)，再运行 [kd_anchors_subset.py](workflow/redesign/kd_anchors_subset.py)，指定 `--condition rbp368rec --out kd_anchors_r368`。 |

### 训练条件层

下面的命令使用全部训练染色体拟合模型，在测试染色体上评估。示例由训练脚本直接构建投影，研究中的模型在训练后[计算同一投影](workflow/redesign/sys_span_posthoc.py)。

```bash
python workflow/redesign/sys_train.py \
  --fold -1 --seed 27021 --gpu 0 --unit system --design film \
  --inputs emb_lr4e4 --condition rbp368rec --cond mlp_lnonly \
  --rank 32 --hidden 512 --dropout 0.5 --cap 100 \
  --anchors 0.02 --anchor-dir kd_anchors_r368 --cond-pcs 0 --cond-span anchored \
  --select ll --tag _example
```

训练脚本根据验证集上相对共同基线的对数似然增益选择权重，在 `round2/sysruns/` 下保存权重和标准化参数（`.pt`）、评估指标（`.json`）、位点索引（`_idx.npy`）和**未经中心化的偏移值**（`_pred.npy`）。在训练染色体内部做交叉验证时，分别设置 `--fold 0` 至 `--fold 4`。还可用 `--holdout-group` 额外留出一组发育系统。

## 变异效应与表达归因

- [变异坐标对齐](workflow/redesign/variant_align.py)将替换、插入和删除后的坐标映射回参考序列。[predict.py](workflow/redesign/predict.py) 已显式指定配套序列层权重。
- [`sys_score.score_events`](workflow/redesign/sys_score.py) 输出参考和替代等位基因的使用率。增益分数为 `ALT − REF`，丢失分数为 `REF − ALT`。变异打分时对训练系统等权中心化。训练系统合计至少有 30 条有效读段的位点使用观测参考基线，其余位点通过序列概率校准得到基线。ALT 在 REF 基线上加上校准后的 logit 差值。被删除位点的 ALT 使用率为零。
- [导出的参数](workflow/redesign/export_weights.py)沿用原研究的校准曲线，其来源 `round2/embed/site_prob.npy` 早于最终序列层权重。校准折由染色体决定，验证和测试染色体沿用归档事件表的第 0 折。条件层权重始终使用 fold −1。
- [中心化积分梯度](workflow/redesign/sys_attrib.py)将中心化后的 logit 偏移分解到表达输入，可用 `completeness_error` 核对各基因贡献之和。归因反映模型对输入的敏感性。表达相关的基因可能获得相似归因，具体调控机制仍需独立证据验证。

### 复现检查

在归档的 1,603 个事件上，固定相同的位点特征和基线 logit 后，发布版条件层在 15 个系统中复算的 REF、ALT 使用率与原结果的最大绝对误差小于 3 × 10⁻⁸。另从 FASTA 出发，在 CPU 上检查了 25 个变异（33 个事件），包括负链插入和删除。发布版与原打分代码的结果相差小于 10⁻⁷。与归档事件表相比，一个插入事件的使用率差异最大约 0.00056。该事件在原序列层结果表和归档事件表中的序列分数已有差异。预测脚本直接从 DNA 序列计算概率。
