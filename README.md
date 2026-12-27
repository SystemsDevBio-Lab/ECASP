# ECASP

[中文说明](README_zh.md) · [Model code](workflow/redesign/) · [Earlier checkpoint guide](https://github.com/SystemsDevBio-Lab/ECASP/blob/51b70c62d14acc787bd4c06f98e1a6f8e2c846be/README.md)

**Expression-Conditioned AI for Splicing Prediction** connects two questions. Where does a DNA sequence support a splice acceptor or donor? How does use of that site vary across 15 developmental systems with different gene expression profiles?

![ECASP sequence and expression layers with a MAP2 donor-loss example](docs/architecture.svg)

## Predict with the released model

The [pretrained model](checkpoints/seed27021/) pairs the **sequence network (seed 1, learning rate 4 × 10⁻⁴)** with the **r368kdspan FiLM head (seed 27021, fold −1)** trained on all training chromosomes. The head includes the projection, normalization parameters and 15 expression profiles. The bundle also contains pooled baseline logits and frozen calibration curves. Inference needs no training data.

### Run the MAP2 example on CPU

Run these commands in the repository root using Python 3.10 or later. The [example](examples/predict/map2_grch38.fa) contains the GRCh38 reference window for `chr2:209696351 G>T`.

```bash
python -m pip install "torch>=2.2.1" numpy pandas h5py biopython pysam
python workflow/redesign/predict.py --example > map2.json
```

Open `map2.json` and look for the donor-loss event (`DL`) at **chr2:209696350**. Approximate values are shown below.

| Quantity | REF | ALT | REF − ALT |
| --- | ---: | ---: | ---: |
| Sequence-layer donor probability | 0.889008 | 0.014425 | 0.874582 |
| Predicted donor usage in neurons | 0.073482 | 0.000021 | 0.073461 |

The first difference measures loss of sequence support. The second predicts a **7.35 percentage point** reduction in neuronal usage. The example also reports a donor gain at the adjacent site. This is a worked example on a training chromosome.

### Score your own variant or reference site

Supply an indexed GRCh38 FASTA with `chr` prefixes and the transcript strand. Use **1-based genomic positions** and uppercase genomic alleles on either strand. For a site, specify the exonic base beside the intron and choose `donor` or `acceptor`. Add `--device cuda:0` to use a GPU.

```bash
FASTA=/path/to/GRCh38.fa
python workflow/redesign/predict.py --fasta "$FASTA" --strand + \
  --variant chr2:209696351:G:T > variant.json
python workflow/redesign/predict.py --fasta "$FASTA" --strand + \
  --site chr2:209696350:donor > site.json
```

- **Variant** · `sequence_delta` gives the largest probability change within ±50 nt for acceptor gain/loss (`AG`, `AL`) and donor gain/loss (`DG`, `DL`). `sequence_score` is the largest of the four. Each event meeting `--threshold` (default 0.1) includes `usage_ref`, `usage_alt` and `signed_change` for all 15 systems. An empty `events` list means no event met the threshold. `pos_alt` is −1 for a deleted site.
- **Reference site** · `sequence_probability` is the probability for the requested class. `usage` gives a fraction per system and `centered_logit_shift` gives its deviation from the baseline on the logit scale.
- **Earlier release** · Use the [previous instructions](https://github.com/SystemsDevBio-Lab/ECASP/blob/51b70c62d14acc787bd4c06f98e1a6f8e2c846be/README.md) for the earlier `ecasp predict`, `ecasp variant` and `gradient-rbp-attribution` interfaces. The [current prediction script](workflow/redesign/predict.py) selects both new checkpoints directly.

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

For training, install the full package with `python -m pip install -e .`. The research scripts retain study-specific paths. Set the input paths and `BASE` constants in the relevant scripts to your data locations before running them. The examples use `BASE` in the shell for the same project directory. Preparing expression data also requires `anndata` and `scanpy`.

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

- [Variant alignment](workflow/redesign/variant_align.py) maps alternate positions back to reference coordinates for substitutions and indels. [predict.py](workflow/redesign/predict.py) sets the sequence checkpoint explicitly.
- [`sys_score.score_events`](workflow/redesign/sys_score.py) reports reference and alternate usage. Gain scores are `ALT − REF` and loss scores are `REF − ALT`. Scoring centers deviations equally across training systems. Sites with at least 30 informative training-system reads use the observed reference baseline. Other sites use a calibration from sequence probability to pooled usage. ALT adds the calibrated logit difference to the REF baseline. Deleted sites have zero ALT usage.
- [Exported parameters](workflow/redesign/export_weights.py) preserve the study calibration derived from `round2/embed/site_prob.npy`, which predates the final sequence checkpoint. The chromosome determines the calibration fold, with fold 0 used for validation and test chromosomes as in the archived event table. The conditional weights always use fold −1.
- [Centered integrated gradients](workflow/redesign/sys_attrib.py) attribute the centered logit deviation to expression inputs. Check the sum of contributions with `completeness_error`. These scores describe model sensitivity. Correlated expression can give several genes similar attribution, so individual regulatory mechanisms require independent evidence.

### Reproducibility

On the 1,603 archived events, using the same site features and baseline logits, the released head reproduced REF and ALT usage across 15 systems within 3 × 10⁻⁸ absolute error. A separate CPU check starting from FASTA covered 25 variants (33 events), including insertions and deletions on the reverse strand. The released and original scoring code agreed within 10⁻⁷. One insertion differed from the archived event table by up to 0.00056 in usage. The archived sequence-layer and event tables already differ for that insertion. The CLI computes probabilities directly from DNA.
