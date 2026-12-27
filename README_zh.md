<p align="center">
  <img src="Logo.png" alt="ECASP logo" width="720">
</p>

# ECASP

[English](README.md) · [模型代码](workflow/redesign/) · [早期权重使用指南](https://github.com/SystemsDevBio-Lab/ECASP/blob/51b70c62d14acc787bd4c06f98e1a6f8e2c846be/README_zh.md)

**ECASP（Expression-Conditioned AI for Splicing Prediction）** 研究两个相互关联的问题。DNA 序列中的哪些位置可能成为剪接受体或供体？在基因表达谱不同的 15 个发育系统中，同一位点的使用率如何变化？

| 科学问题 | 输入 | 输出 |
| --- | --- | --- |
| 剪接位点在哪里？ | 按转录方向排列的基因组 DNA 序列 | 每个碱基属于背景、受体或供体的概率 |
| 位点使用率如何随系统变化？ | 冻结的序列特征和系统表达谱 | 各系统相对共同基线的位点使用率 logit 偏移 |
| 变异如何影响剪接？ | 参考和替代等位基因序列、表达谱及使用率基线 | 各系统中两种等位基因的预测使用率及增益或丢失分数 |

**仓库提供的内容**　当前双层模型的源码位于 [`workflow/redesign/`](workflow/redesign/)。配套的序列层和条件层权重、研究数据及中间矩阵需另行准备。[仓库内的权重](checkpoints/)和[血液系统表达向量](data/blood_features.json)属于早期版本。使用这些文件运行 `ecasp variant`、`transfer` 和 `gradient-rbp-attribution` 时，请参阅[早期版本指南](https://github.com/SystemsDevBio-Lab/ECASP/blob/51b70c62d14acc787bd4c06f98e1a6f8e2c846be/README_zh.md)。

## 快速开始

在仓库根目录下运行以下命令。Python 依赖见 [setup.py](setup.py)。训练和特征提取脚本使用 CUDA，下面的示例可在 CPU 上运行。

```bash
python -m pip install -e .
python -m ecasp --help
python workflow/redesign/sys_train.py --help
```

```python
import torch
from workflow.redesign.sys_train import Model

model = Model("film", 384, 714, 32, 512, 0.5, "mlp_lnonly").eval()
with torch.no_grad():
    D = model(torch.randn(2, 384), torch.randn(15, 714))
print(D.shape)  # torch.Size([2, 15])
```

示例使用随机权重和模拟输入，只检查模型接口。每行对应一个位点，每列对应一个发育系统。输出是未经中心化的模型值，尚未加入使用率基线。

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

脚本保留了研究环境中的路径。运行前请按实际数据位置调整相关脚本中的输入路径和 `BASE` 常量，示例中的 shell 变量 `BASE` 指向同一项目目录。准备表达数据还需要 `anndata` 和 `scanpy`。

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

- [变异坐标对齐](workflow/redesign/variant_align.py)将替换、插入和删除后的坐标映射回参考序列。在导入 [round2_trunk.py](workflow/redesign/round2_trunk.py) 前，将 `ECASP_TRUNK` 设为配套的序列层权重路径。
- [`sys_score.score_events`](workflow/redesign/sys_score.py) 输出参考和替代等位基因的使用率。增益分数为 `ALT − REF`，丢失分数为 `REF − ALT`。变异打分时对训练系统等权中心化。训练系统合计至少有 30 条有效读段的位点使用观测参考基线，其余位点通过序列概率校准得到基线。请确认校准所用的 `round2/embed/site_prob.npy` 与当前序列层权重匹配。
- [中心化积分梯度](workflow/redesign/sys_attrib.py)将中心化后的 logit 偏移分解到表达输入，可用 `completeness_error` 核对各基因贡献之和。归因反映模型对输入的敏感性。表达相关的基因可能获得相似归因，具体调控机制仍需独立证据验证。
