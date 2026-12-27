<p align="center">
  <a href="docs/architecture.svg"><img src="Logo.png" alt="ECASP 模型架构（图 5a）" width="720"></a>
</p>

[English](README.md)

**ECASP（Expression-Conditioned AI for Splicing Prediction）** 结合 DNA 序列和基因表达，预测 15 个发育系统中的剪接位点使用率及遗传变异对剪接的影响。

## 快速开始

仓库已包含[预训练模型](checkpoints/model/)和 [MAP2 示例](examples/predict/map2_grch38.fa)。请使用 Python 3.10 或更高版本，在仓库根目录运行以下命令。

**1. 安装依赖并运行示例**

```bash
python -m pip install "torch>=2.2.1" numpy pandas h5py biopython pysam
python workflow/redesign/predict.py --example > map2.json
```

在 `map2.json` 中，可以看到 MAP2 变异在 `chr2:209696350` 处引起的供体丢失预测（`DL`），序列分数约为 0.875。

**2. 预测变异对剪接的影响**

准备带索引的 GRCh38 FASTA，染色体名使用 `chr` 前缀。指定转录本链方向和从 1 开始的基因组坐标。正负链的 REF 和 ALT 均按基因组正向填写。

```bash
python workflow/redesign/predict.py --fasta /path/to/GRCh38.fa \
  --strand + --variant chr2:209696351:G:T > variant.json
```

默认情况下，对于位点概率变化幅度达到 0.1 的事件，`usage_ref` 和 `usage_alt` 分别给出参考和替代等位基因在 15 个系统中的预测使用率。

**3. 预测剪接位点使用率**

坐标取紧邻内含子的外显子碱基，位点类型填 `donor`（供体）或 `acceptor`（受体）。

```bash
python workflow/redesign/predict.py --fasta /path/to/GRCh38.fa \
  --strand + --site chr2:209696350:donor > site.json
```

输出字段、数据准备、模型训练和归因分析详见[模型与训练指南](docs/model_zh.md)。
