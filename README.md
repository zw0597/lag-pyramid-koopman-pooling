# Lag-pyramid Koopman Pooling (LKP)

Code, configurations and per-run results for the manuscript
**"Lag-pyramid Koopman pooling: order-aware and tempo-invariant temporal aggregation for skeleton-based action recognition"**
(submitted to *Pattern Recognition*).

LKP replaces global average pooling (GAP) at the end of a skeleton encoder. It projects the frame features onto
several learned latent subspaces, estimates affine Koopman operators in closed form (ridge regression) on a geometric
pyramid of lags, and pools them with a network shared along the logarithmic lag axis. A change of tempo becomes a
shift along that axis, so the descriptor is order-aware, independent of the sequence length and tempo-invariant on the
pyramid grid (for affine latent dynamics).

## Layout

| Path | Content |
|---|---|
| `kinect/lkp.py` | LKP head (`KoopmanPyramid`), encoders (PGCN / PSGCN), baseline heads and backbones, training loop |
| `kinect/core.py`, `data.py`, `build_data.py` | skeleton normalisation, augmentation, MSR Action3D / Florence3D / UTKinect-Action3D loaders |
| `kinect/exp.py`, `synth.py`, `robust.py`, `analysis.py` | Kinect experiments, controlled study, robustness tests, operator analysis |
| `kinect/summarize.py`, `tables.py`, `fig*.py` | result tables and figures of the paper |
| `ntu/models.py` | CTR-GCN re-implementation with the LKP head (`--head mkp`), GAP-MLP control, order-aware controls (`--head tpp`, `--head tf`), spatial-only variant (`--tk 1`) |
| `ntu/sgn.py`, `ntu/train_sgn.py` | SGN (Zhang et al., CVPR 2020) ported from the official implementation, with LKP (`--head mkp`), a parameter-matched MLP (`--head mlp`) and an option without the frame-index embedding (`--notem`); official training recipe |
| `ntu/train.py`, `ntu_data.py` | NTU RGB+D 60/120 and NW-UCLA training (original CTR-GCN recipe, last-epoch accuracy) |
| `ntu/early_eval.py`, `early_stats.py`, `early_tex.py` | early recognition (first 10-90% of each test sequence, no retraining; Supplementary Table S4) |
| `ntu/tf_tune_summary.py` | optimiser tuning of the transformer aggregator on held-out training subjects (`train.py --opt adamw --val_holdout 4 --select val`; Supplementary Table S6) |
| `ntu/build_frozen2d.py`, `frozen2d.py`, `train_frozen.py`, `frozen_stats.py`, `frozen_reverse.py` | frozen per-frame features: 2D keypoints of a COCO-pre-trained HRNet (released with PoseConv3D) used without fine-tuning, aggregators trained on top (Supplementary Table S7) |
| `ntu/reverse_eval.py`, `reverse_stats.py`, `ordered_stats.py` | time-reversal probe (test sequences played backwards; Supplementary Table S5) and statistics of the order-aware controls |
| `ntu/final_stats.py`, `sgn_stats.py`, `ntu_analysis.py`, `robust_eval.py` | McNemar tests, class-level / reversal-pair analysis, robustness |
| `scripts/run_kinect.sh`, `scripts/run_ntu.sh` | every command used for the reported runs |
| `kinect/results/`, `ntu/runs/*/*/{final.json,log.txt}`, `analysis/` | per-run predictions and summaries behind every table and figure |

Trained models (`ntu_models.tar.gz`, `kinect_models.tar.gz`) and NTU test logits (`ntu_logits.tar.gz`; SGN and
second-seed X-View logits in `sgn_logits.tar.gz`; models, logits and reversed-sequence logits of the order-aware
controls and the time-reversal probe in `order_probe.tar.gz`) are attached to the GitHub release. Extract the NTU archives inside `ntu/runs/` and the Kinect archive inside `kinect/results/`.

## Data

All datasets are public and are not redistributed here.

* **NTU RGB+D 60 / 120**: PYSKL 3D annotations `ntu60_3danno.pkl` and `ntu120_3danno.pkl`
  (https://download.openmmlab.com/mmaction/pyskl/data/nturgbd/) → `data/ntu/`. The first run caches a normalised array
  and an index file next to them. The frozen per-frame experiment additionally uses the 2D pose annotations
  `ntu60_hrnet.pkl` from the same place (keypoints of a COCO-pre-trained HRNet-w32, released with PoseConv3D);
  `ntu/build_frozen2d.py` turns them into the per-frame feature cache.
* **NW-UCLA**: the `all_sqe` release distributed with CTR-GCN → `data/ucla/all_sqe/`.
* **MSR Action3D, Florence3D, UTKinect-Action3D**: the release of Vemulapalli et al. (CVPR 2014,
  `CV_Action_Recognition_2015/data/*/skeletal_data.mat` and `tr_te_splits.mat`) →
  `data/raw/CV_Action_Recognition_2015-master/data/`. `kinect/build_data.py` converts it (the release is z-up).

## Environment

Python 3.11, PyTorch 2.x. Experiments were run on an Apple M5 Max (MPS backend for CTR-GCN, CPU with two threads per
run for the Kinect benchmarks). `pip install -r requirements.txt`.

## Reproducing the results

```bash
cd kinect && bash ../scripts/run_kinect.sh     # Tables 2, 4, 5, Figs. 2-4, 7 (Kinect + controlled study)
cd ntu    && bash ../scripts/run_ntu.sh        # Tables 3-4, Fig. 5, McNemar tests
```

Main CTR-GCN results (joint stream unless stated, accuracy of the last epoch, %; run folders under `ntu/runs/`;
p: exact McNemar test against the GAP counterpart):

| Model | NTU-60 X-Sub | NTU-60 X-View | NTU-120 X-Sub | NW-UCLA |
|---|---|---|---|---|
| CTR-GCN (GAP) | 89.21 | – | 83.83 | 92.17 ± 0.44 |
| CTR-GCN + LKP | 89.45 (p = 0.26) | – | 83.34 (p < 0.001) | 92.53 ± 0.20 |
| CTR-GCN-S (GAP) | 83.39 ± 0.03 | 91.61 | 75.35 | – |
| CTR-GCN-S + GAP-MLP | 83.36 | – | 76.33 | – |
| CTR-GCN-S + TPP | 83.60 (p = 0.36) | – | – | – |
| CTR-GCN-S + Transformer | 81.47 (p < 1e-12) | – | – | – |
| CTR-GCN-S + LKP | 85.00 ± 0.09 | 92.57 (p < 1e-6) | 77.50 (p < 1e-37) | – |

| SGN (max pooling) | 88.28 ± 0.22 | – | – | – |
| SGN + MLP | 88.45 ± 0.11 | – | – | – |
| SGN + LKP | 87.77 ± 0.26 | – | – | – |

CTR-GCN-S has no temporal convolutions; this is the setting LKP is designed for. Two order-aware aggregators of the
same size, input and fusion (`--head tpp`: temporal pyramid pooling; `--head tf`: one-layer transformer with learned
positional embeddings; seed 1, `ntu/ordered_stats.py`) do not close the gap: LKP beats TPP (p = 2e-7) and the
transformer (p = 2e-39). The time-reversal probe (`ntu/reverse_eval.py`, `reverse_stats.py`; Supplementary Table S5)
shows that TPP is direction-sensitive but loses accuracy on the non-reversal classes, and that the transformer is as
insensitive to time reversal as GAP. On encoders that already encode
temporal order, the full CTR-GCN and SGN (three seeds, `ntu/runs/sgn`), LKP brings no consistent gain (-0.51 to
+0.36 points). Without its frame-index embedding SGN is unchanged (88.40 ± 0.15) and LKP still does not help
(87.87 ± 0.43, `ntu/runs/sgn_notem`): the width-3 temporal convolution and frame differences already supply the order
information. SGN runs report the last epoch; the official script reports the best test epoch (89.0 in the paper).

Five-stream ensemble (`ntu/ensemble5.py`, `analysis/ntu60_ensemble5.json`; needs the test logits of the release archives and
of `ntu/runs/frozen`). The four 3D streams of the ensemble table plus the frame-wise model on frozen 2D keypoints (weight 0.6,
as for the joint stream), GAP with GAP and LKP with LKP, NTU-60 X-Sub: GAP 94.03, LKP 94.17 (p = 0.34); weights 0.4 / 1.0
give 93.72 / 94.41 (GAP) and 93.80 / 94.74 (LKP).

Optimiser tuning of the transformer aggregator (`ntu/runs/spatial/*_adamw_*`, `*_sgdhold`, `analysis/tf_tune.json`,
`ntu/tf_tune_summary.py`). Four of the 20 training subjects (seed 0) are held out, the epoch is chosen on them and the test
set is used once; the original SGD recipe is run with the same hold-out as a control (Supplementary Table S6):

| Aggregator | Optimiser (lr) | Validation | Test |
|---|---|---|---|
| Transformer | SGD, original recipe (0.1) | 74.46 | 78.23 |
| Transformer | AdamW, aggregator only (1e-3) | 66.18 | 69.40 |
| Transformer | AdamW, aggregator only (3e-4) | 67.61 | 70.76 |
| Transformer | AdamW, aggregator only (1e-4) | 63.63 | 66.66 |
| Transformer | AdamW, whole network (1e-3) | 72.96 | 76.95 |
| GAP | SGD, original recipe (0.1) | 77.61 | 81.06 |
| GAP | AdamW, whole network (1e-3) | 74.83 | 79.17 |

No AdamW setting beats the original recipe, and with either optimiser the transformer stays below GAP under the same selection.

Frozen per-frame features (`ntu/runs/frozen`, `analysis/frozen_final.json`). To check that the gain does not depend on
the Kinect skeletons, the per-frame features are replaced by the 2D keypoints of an external per-frame pose estimator
(HRNet-w32 pre-trained on COCO, released with PoseConv3D) applied frame by frame to the NTU RGB+D 60 videos and kept
frozen; the encoder (CTR-GCN-S, all temporal kernels of width 1) leaves the aggregator as the only operation across
frames. Accuracy of the last epoch, NTU-60 X-Sub, one run, p: exact McNemar test against LKP:

| Aggregator | Accuracy | Params (M) | p vs. LKP |
|---|---|---|---|
| GAP | 86.21 | 1.31 | 3e-31 |
| GAP-MLP | 85.77 | 1.81 | 5e-39 |
| TPP | 87.80 | 1.81 | 2e-8 |
| Transformer | 77.39 | 1.82 | < 1e-300 |
| LKP | 89.11 | 1.81 | – |

With the SGD recipe used everywhere else the transformer aggregator diverges on these features (loss NaN at epoch 12,
kept as `frozen/ntu60_xsub_hr2d_tf_s1_sgd_diverged`); the value above trains its parameters with AdamW instead.

A second seed of CTR-GCN-S on NTU-60 X-View reached 92.49 with LKP (`spatial/ntu60_xview_j_mkp_tk1_s2`); its GAP
counterpart diverged (loss NaN at epoch 48, `spatial/ntu60_xview_j_gap_tk1_s2`) and was not repeated, so the table
reports the first, paired seed.

Four-stream fusion on NTU-60 X-Sub (full CTR-GCN, weights 0.6/0.6/0.4/0.4, `ntu/ensemble4.py`):

| Stream | GAP | + LKP | p |
|---|---|---|---|
| joint | 89.21 | 89.45 | 0.26 |
| bone | 89.64 | 89.96 | 0.12 |
| joint motion | 87.77 | 87.31 | 0.034 |
| bone motion | 87.38 | 86.62 | 0.001 |
| **4-stream fusion** | **92.00** | **92.16** | 0.27 |

`ntu/runs/main`, `mainv5`, `spatial`, `sgn` and `sgn_notem` hold the NTU runs; `ucla5` (GAP) and `ucla5v5` (LKP, residual fusion) the
NW-UCLA runs of the table. NW-UCLA was the development benchmark for the CTR-GCN configuration; the exploratory
single-seed variants are kept for completeness (`ucla5/ucla_v3_j_mkp_s1`: concatenation with β = 0.1;
`ucla5v1`: residual with β = 0.1; `ucla5v3`: two attachment stages; `ucla5v6`: concatenation).

## Using the head

```python
from lkp import KoopmanPyramid         # kinect/lkp.py: light encoders (PGCN / PSGCN)
from models import KoopmanPool         # ntu/models.py: CTR-GCN version
```

See `ntu/models.py` for attaching it to CTR-GCN (concatenation for light encoders, zero-initialised residual branch
for full backbones).

## License

MIT.
