#!/bin/bash
# CTR-GCN experiments of Table 3 (joint stream, last-epoch accuracy). Run from ntu/.
# Each line is one training run (65 epochs, Apple M5 Max MPS: about 5 min/epoch on NTU RGB+D 60);
# runs resume from runs/<tag>/<name>/ckpt.pt when interrupted. Outputs: runs/<tag>/<name>/{final.json,log.txt,logits.npy,labels.npy,model.pt}
set -e
# full CTR-GCN (GAP) and CTR-GCN + LKP (zero-initialised residual branch); four streams on NTU RGB+D 60 X-Sub
for st in j b jm bm; do
  python train.py --data ntu60 --split xsub --stream $st --head gap --workers 0 --tag main
  python train.py --data ntu60 --split xsub --stream $st --head mkp --kw '{"stages":[9],"fuse":"res","kdrop":0.5}' --workers 0 --tag mainv5
done
python train.py --data ntu120 --split xsub --stream j --head gap --workers 0 --tag main
python train.py --data ntu120 --split xsub --stream j --head mkp --kw '{"stages":[9],"fuse":"res","kdrop":0.5}' --workers 0 --tag mainv5
# CTR-GCN-S: all temporal convolutions removed (--tk 1)
for s in 1 2; do
  python train.py --data ntu60 --split xsub --stream j --tk 1 --workers 0 --tag spatial --head gap --seed $s
  python train.py --data ntu60 --split xsub --stream j --tk 1 --workers 0 --tag spatial --head mkp --kw '{"stages":[9]}' --seed $s
done
python train.py --data ntu60  --split xsub  --stream j --tk 1 --workers 0 --tag spatial --head gapmlp
python train.py --data ntu60  --split xview --stream j --tk 1 --workers 0 --tag spatial --head gap
python train.py --data ntu60  --split xview --stream j --tk 1 --workers 0 --tag spatial --head mkp --kw '{"stages":[9]}'
python train.py --data ntu120 --split xsub  --stream j --tk 1 --workers 0 --tag spatial --head gap
python train.py --data ntu120 --split xsub  --stream j --tk 1 --workers 0 --tag spatial --head mkp --kw '{"stages":[9]}'
python train.py --data ntu120 --split xsub  --stream j --tk 1 --workers 0 --tag spatial --head gapmlp
# NW-UCLA (three seeds each)
for s in 1 2 3; do
  python train.py --data ucla --split v3 --bs 16 --wd 1e-4 --steps 50 --T 52 --workers 0 --repeat 5 --head gap --seed $s --tag ucla5
  python train.py --data ucla --split v3 --bs 16 --wd 1e-4 --steps 50 --T 52 --workers 0 --repeat 5 --head mkp --kw '{"stages":[9],"fuse":"res","kdrop":0.5}' --seed $s --tag ucla5v5
done
# SGN (official recipe; three seeds) and SGN without the frame-index embedding (two seeds)
for s in 1 2 3; do for h in max mkp mlp; do
  python train_sgn.py --data ntu60 --split xsub --head $h --seed $s --tag sgn
done; done
for s in 1 2; do for h in max mkp; do
  python train_sgn.py --data ntu60 --split xsub --head $h --seed $s --notem --tag sgn_notem
done; done
# statistics and class-level analysis
python final_stats.py      # Table 3 McNemar tests (spatial-only backbone)
python ensemble4.py        # Table 4 four-stream fusion
python sgn_stats.py        # SGN rows of Table 3, McNemar tests
# early recognition (Supplementary Table S4): needs model.pt / logits.npy from the release archives
python early_eval.py runs/spatial/ntu60_xsub_j_{gap,mkp}_tk1_s{1,2} runs/spatial/ntu60_xsub_j_gapmlp_tk1_s1 \
  runs/main/ntu60_xsub_j_gap_s1 runs/mainv5/ntu60_xsub_j_mkp_s1 runs/spatial/ntu120_xsub_j_{gap,mkp,gapmlp}_tk1_s1
python early_stats.py && python early_tex.py
python ntu_analysis.py     # Fig. 5 class-level analysis
# order-aware controls on CTR-GCN-S (Table 3) and time-reversal probe (Supplementary Table S5)
for h in tpp tf; do python train.py --stream j --tk 1 --workers 0 --tag spatial --data ntu60 --split xsub --head $h --kw '{"stages":[9]}' --seed 1; done
python ordered_stats.py
python reverse_eval.py runs/spatial/ntu60_xsub_j_{gap,mkp}_tk1_s{1,2} runs/spatial/ntu60_xsub_j_{gapmlp,tpp,tf}_tk1_s1 \
  runs/main/ntu60_xsub_j_gap_s1 runs/mainv5/ntu60_xsub_j_mkp_s1
python reverse_stats.py

# frozen per-frame features (Supplementary Table S6): build the cache from the PoseConv3D 2D annotations, then train
# the aggregators on top of CTR-GCN-S; the transformer needs AdamW because it diverges with the SGD recipe
python build_frozen2d.py
for h in gap gapmlp; do
  python train_frozen.py --data ntu60 --tag frozen --head $h --seed 1
done
for h in tpp mkp; do
  python train_frozen.py --data ntu60 --tag frozen --head $h --kw '{"stages":[9]}' --seed 1
done
python train_frozen.py --data ntu60 --tag frozen --head tf --kw '{"stages":[9]}' --seed 1 --opt adamw --opt_scope head --lr 1e-3 --wd 0.05 --name hlr1e-3
python frozen_reverse.py runs/frozen/ntu60_xsub_hr2d_{gap,gapmlp,tpp,mkp}_s1 runs/frozen/ntu60_xsub_hr2d_tf_s1_adamw_hlr1e-3
python frozen_stats.py

# optimiser tuning of the transformer aggregator (Supplementary Table S6): 4 held-out training subjects, epoch chosen on them
H="--stream j --tk 1 --workers 0 --tag spatial --data ntu60 --split xsub --seed 1 --val_holdout 4 --select val --eval_every 2"
python train.py $H --head tf  --kw '{"stages":[9]}' --name sgdhold
python train.py $H --head gap --name sgdhold
for lr in 1e-3 3e-4 1e-4; do python train.py $H --head tf --kw '{"stages":[9]}' --opt adamw --opt_scope head --lr $lr --wd 0.05 --name hlr$lr; done
python train.py $H --head tf  --kw '{"stages":[9]}' --opt adamw --opt_scope all --lr 1e-3 --wd 0.05 --name all1e-3
python train.py $H --head gap --opt adamw --opt_scope all --lr 1e-3 --wd 0.05 --name all1e-3
python tf_tune_summary.py
