<p align="center">
  <a href="docs/architecture.svg"><img src="Logo.png" alt="ECASP architecture (Fig. 5a)" width="720"></a>
</p>

[中文说明](README_zh.md)

**ECASP (Expression-Conditioned AI for Splicing Prediction)** uses DNA sequence and gene expression to predict splice-site usage and the effects of genetic variants across 15 developmental systems.

## Quick Start

The [pretrained model](checkpoints/model/) and [MAP2 example](examples/predict/map2_grch38.fa) are included. Run the following commands from the repository root with Python 3.10 or later.

**1. Install the dependencies and run the example**

```bash
python -m pip install "torch>=2.2.1" numpy pandas h5py biopython pysam
python workflow/redesign/predict.py --example > map2.json
```

For the MAP2 variant, `map2.json` should report a donor loss (`DL`) at `chr2:209696350` with a sequence score of about 0.875.

**2. Predict the effect of a variant**

Use an indexed GRCh38 FASTA with `chr` prefixes. Specify the transcript strand and 1-based genomic position. Write REF and ALT in the forward genomic orientation on both strands.

```bash
python workflow/redesign/predict.py --fasta /path/to/GRCh38.fa \
  --strand + --variant chr2:209696351:G:T > variant.json
```

By default, for events with a sequence probability change of at least 0.1, `usage_ref` and `usage_alt` give the predicted usage of each allele in all 15 systems.

**3. Predict usage at a splice site**

Use the exonic base next to the intron and specify `donor` or `acceptor`.

```bash
python workflow/redesign/predict.py --fasta /path/to/GRCh38.fa \
  --strand + --site chr2:209696350:donor > site.json
```

See the [model and training guide](docs/model.md) for output definitions, data preparation, training and attribution.
