<p align="center">
  <img src="Logo.png" alt="ECASP logo" width="720">
</p>

# ECASP

[中文说明](README_zh.md) · [Model code](workflow/redesign/) · [Earlier checkpoint guide](https://github.com/SystemsDevBio-Lab/ECASP/blob/51b70c62d14acc787bd4c06f98e1a6f8e2c846be/README.md)

**Expression-Conditioned AI for Splicing Prediction** connects two questions. Where does a DNA sequence support a splice acceptor or donor? How does use of that site vary across 15 developmental systems with different gene expression profiles?

| Question | Input | Output |
| --- | --- | --- |
| Where is the site? | Genomic DNA in transcript orientation | Per-base probabilities of background, acceptor and donor |
| How does usage vary? | Frozen sequence features and system expression | A system-specific shift in the log odds of site usage |
| What changes with a variant? | Reference and alternate sequences, expression and a usage baseline | Predicted usage for each allele and system, with gain or loss scores |

**Availability.** The current two-layer model is implemented in [`workflow/redesign/`](workflow/redesign/). This checkout includes the source code. The matching sequence and conditional weights, study data and derived arrays are separate research assets. The [bundled checkpoints](checkpoints/) and [blood expression vector](data/blood_features.json) belong to the earlier release. Use the [earlier guide](https://github.com/SystemsDevBio-Lab/ECASP/blob/51b70c62d14acc787bd4c06f98e1a6f8e2c846be/README.md) for its `ecasp variant`, `transfer` and `gradient-rbp-attribution` commands.

## Quick start

Run from the repository root in a Python environment with PyTorch. See [setup.py](setup.py) for package requirements. The training and embedding scripts use CUDA. The example below runs on CPU with random weights and synthetic inputs.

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

Each row represents a site and each column a system. These are raw model outputs before centering or adding a baseline. The example checks the interface only.

## How ECASP learns site usage

### 1. Sequence layer

[Merge annotations](workflow/redesign/build_merged_annotation.py) from GENCODE v32 and embryonic long-read transcripts. Each gene receives the union of splice sites across retained transcripts. Long-read-only sites within 30 nt of a same-strand, same-type GENCODE site are excluded from the positive labels. Site coordinates refer to the exonic base adjacent to the intron.

The [sequence network](ecasp/train_base/model.py) uses 5,000 nt of context on each side. After training, [feature extraction](workflow/redesign/round2_embed.py) keeps its weights fixed. Four stages of the residual network each contribute 32 channels at the site and their means over ±50 and ±300 nt, giving **384 features per site**.

### 2. Expression-conditioned usage layer

For each site and system, [junction counting](workflow/redesign/round2_usage_reads.py) records reads that use the site (`R`) and all informative reads (`N`). The denominator includes reads supporting a competing junction. An unspliced read or a read ending before the decision adds nothing to either count. Observed usage is `R/N` where `N > 0`.

The [condition vector](workflow/redesign/rbp458_condition.py) contains **368 RNA-binding proteins (RBPs) and 346 additional marker genes**. Short-read counts are pooled by system, transformed to `log(1 + CPM)` and standardized using the training systems. The fixed projection preserves the training expression profiles and the directions of RBPs with usable knockdown data.

The [FiLM model](workflow/redesign/sys_train.py) maps sequence features to a 32-channel site vector `h_s`. Expression determines a scale and a shift for each channel. The model computes

```text
D(s,c) = wᵀ [γ(c) ⊙ h_s + β(c)]
logit u(s,c) = logit u_pool(s) + D(s,c) − mean_train D(s,·)
```

The pooled baseline is the fraction of informative reads using the site across training systems. Training uses sites with pooled usage from 0.02 to 0.98 and coverage in at least two training systems. The binomial loss caps each site–system pair at 100 effective reads, scaling both counts together. These capped depths weight the training mean. A knockdown term encourages agreement between predicted and observed changes across sites within each experiment.

## Running the research workflow

The scripts retain study-specific paths. Set the input paths and `BASE` constants in the relevant scripts to your data locations before running them. The examples use `BASE` in the shell for the same project directory. Preparing expression data also requires `anndata` and `scanpy`.

### Prepare the two layers

1. Supply a GRCh38 FASTA and the annotation inputs in [build_merged_annotation.py](workflow/redesign/build_merged_annotation.py). The human split reserves chr6 and chr11 for validation and chr1, chr3, chr5, chr7 and chr9 for testing.
2. Train the sequence model on the merged annotation. Set `BASE` and `FASTA` first.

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

3. Prepare these files under `BASE/round2/`. Keep the same site order across features, counts and knockdown indices. The count and expression arrays store 145 cell types followed by the 15 systems in [`SYS` order](workflow/redesign/sys_train.py). The trainer reads rows `145:160` in Python.

| File | Preparation |
| --- | --- |
| `usage/sites.tsv` | Build the [cell-type table](workflow/redesign/round2_celltypes.py) and [site index](workflow/redesign/round2_usage.py) using the long-read transcript matrix and cell metadata. |
| `usage_reads/counts.npz` | Count junction evidence from aligned long reads with [round2_usage_reads.py](workflow/redesign/round2_usage_reads.py). The transcript-based counts in `usage/` use a different denominator. |
| `features/emb_lr4e4.npy` | Run [round2_embed.py](workflow/redesign/round2_embed.py) with `--model` pointing to the trained sequence checkpoint and `--out` to a new directory. Reshape the resulting `site_features.npy` to `(-1, 384)` and save it here. |
| `condition/rbp368rec.npz` | Use the short-read expression matrix, the study RBP list, [marker_recompute.py](workflow/redesign/marker_recompute.py) with `--source record`, [sysscale_condition.py](workflow/redesign/sysscale_condition.py) and [rbp458_condition.py](workflow/redesign/rbp458_condition.py) with `--list user368rec`. |
| `kd_anchors_r368/{anchors.npz,experiments.tsv}` | [Map knockdown data to sites](workflow/redesign/kd_anchors.py), then run [kd_anchors_subset.py](workflow/redesign/kd_anchors_subset.py) with `--condition rbp368rec --out kd_anchors_r368`. |

### Fit the conditional model

This example fits all training chromosomes and evaluates on the test chromosomes. It builds the projection in the trainer. The study run used the same [projection computed after training](workflow/redesign/sys_span_posthoc.py).

```bash
python workflow/redesign/sys_train.py \
  --fold -1 --seed 27021 --gpu 0 --unit system --design film \
  --inputs emb_lr4e4 --condition rbp368rec --cond mlp_lnonly \
  --rank 32 --hidden 512 --dropout 0.5 --cap 100 \
  --anchors 0.02 --anchor-dir kd_anchors_r368 --cond-pcs 0 --cond-span anchored \
  --select ll --tag _example
```

The trainer selects the checkpoint by validation log-likelihood gain over pooled usage. It writes weights and standardization parameters (`.pt`), metrics (`.json`), site indices (`_idx.npy`) and **uncentered deviations** (`_pred.npy`) to `round2/sysruns/`. Use folds `0` through `4` for chromosome cross-validation within the training split. `--holdout-group` additionally excludes a group of systems.

## Variant effects and attribution

- [Variant alignment](workflow/redesign/variant_align.py) maps alternate positions back to reference coordinates for substitutions and indels. Set `ECASP_TRUNK` to the matching sequence checkpoint before importing [round2_trunk.py](workflow/redesign/round2_trunk.py).
- [`sys_score.score_events`](workflow/redesign/sys_score.py) reports reference and alternate usage. Gain scores are `ALT − REF` and loss scores are `REF − ALT`. Scoring centers deviations equally across training systems. Sites with at least 30 informative training-system reads use the observed reference baseline. Other sites use a calibration from sequence probability to pooled usage. Check that `round2/embed/site_prob.npy` used for calibration matches your sequence checkpoint.
- [Centered integrated gradients](workflow/redesign/sys_attrib.py) attribute the centered logit deviation to expression inputs. Check the sum of contributions with `completeness_error`. These scores describe model sensitivity. Correlated expression can give several genes similar attribution, so individual regulatory mechanisms require independent evidence.
