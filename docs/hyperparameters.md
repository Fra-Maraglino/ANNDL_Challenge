# Fine-tuning hyperparameters (scripts/finetune.py)

Every field of `FTConfig` (scripts/finetune.py, on top of `Config` in scripts/classifier_model.py) and `AugConfig` (scripts/augmentation.py) is a flag, `--<name>` (`_` or `-`). Cleaned 2026-12-07 (long version: docs/backup_2026-12-07.tar.gz).
- **Defaults = the new baseline** (user 2026-12-07): the teammate's pipeline (b8ab0cc) + `class_weighting` none + `class7_scale` 0.5 (experiments.txt §3). Most "tried" results come from the EUPE pipeline before the merge: lr 3e-4, layer decay 0.9, batch 64, plateau on val F1 (patience 8), last epoch kept; its base = cnx_eupe (LB 0.8453).
- **Noise**: LB seed noise ~0.001. Val: one image ~0.002; a paired difference has a 95% interval of ~±0.02 (595 images). Val ranks settings poorly: every setting needs its LB probe.
- Lecture 3: "differences much smaller than the spread are noise; the shape of a search is more reliable than its single best cell".

## 1. Model

| param (default) | what it does | tried -> result | ↑ / ↓ |
|---|---|---|---|
| `backbone` (`convnext_base.dinov3_lvd1689m`) | pretrained timm network, new random 10-class head | DINOv3 ConvNeXt-B at lr 1e-5: **best** (pl-d full 0.8496, team 0.8510); at lr 3e-4 it broke at the start (val 0.825). EUPE ConvNeXt-B 0.8453 (70%). DINOv3 ViT-B 0.8351 (70%) / 0.8412 (full). ConvNeXt-L 0.8507 (team), ViT-L 0.8422: no gain. Patch-14 models (DINOv2, EVA-02) need a resize: out | ↑ bigger: slower, no LB gain so far. ↓ T / S: faster, probably weaker |
| `drop_path` (0.1) | stochastic depth: residual blocks skipped at random, rising to this value at the last block | 0.2 (ours), 0.1 (team, cos100); never isolated | ↑ the main anti-overfit knob of a fine-tune. ↓ fits faster, memorizes sooner |
| `dropout` (0.2) | dropout before the head | 0.2 only | small effect when the whole backbone trains |
| `pair_aux_weight` (0.30), `class0_aux_weight` (0.25), `class0_hard_neg_weight` (0) | auxiliary heads on the shared features, training only (inference = the 10-class head): 6 vs 7, class 0 vs rest, class 0 vs 2/4/5/7 | aux run (0.3 / 0.3 / 0.1, + sqrt, ungain, fold 4): 0.8530 vs pl-d 0.8496; in pl-d's ensemble slot +0.005. Not isolated | - |

Labs: L7 EfficientNet-B0 (ImageNet); L8 compound scaling (depth, width, resolution together).

## 2. Optimizer (AdamW)

| param (default) | what it does | tried -> result | ↑ / ↓ |
|---|---|---|---|
| `lr` (1e-5) | lr of the head; every other layer gets lr × its layer-decay scale. Warmup, plateau cuts and the full-retrain replay follow it | 1e-5: the DINOv3 recipe (team). EUPE: 3e-4; 1e-4 lost 0.013 (does not fit train: train F1 0.87). ViT-B: 1e-4 vs 3e-4 LB tie | ↑ faster fit; big early steps can wreck the pretrained weights. ↓ keeps the pretraining, may not fit train |
| `layer_decay` (1.0 = off) | head ×1, each layer below × decay once more (groups: ViT-B 14, ConvNeXt-B 38) | EUPE: 0.9; 0.85 lost 0.011. ViT-B: 0.75 (+0.013 with lr 3e-4 + dp 0.2 over none) | ↑ low layers adapt more. ↓ towards a linear probe: the EUPE LB punished it |
| `weight_decay` (0.05) | decoupled decay on ≥2-d weights (not biases / norms), × each group's lr | 0.05 only; negligible at these lrs (head ~2% over a run at 3e-4) | ↑ pulls towards 0, not towards the pretrained weights |
| `batch_size` (16) | images per step | 16 (team), 64 (ours). AdamW moves each weight ~lr per step: batch 16 = 4× the steps per epoch | ↑ smoother, fewer steps, wants a higher lr. ↓ noisier steps |

Labs: L3 one knob at a time, then lr × batch together; L7 fine-tune at 1e-5 (100× below the head's 1e-3); L8 1e-4.

## 3. Schedule, stopping, kept model

The plateau watches val LOSS; the 70% model is the best-val-F1 epoch; the full retrain replays the run's lr plan to the end and keeps the last (EMA) weights, or stops at `--retrain-epochs N`.
- Best vs last (pre-merge runs kept the last): best/ won only where the run memorized (cos100: val F1 -0.026 after its peak, train clean 0.9995, best/ +0.007 LB); c2_crop tie; base / wu3 / pl5 tie whatever their low-lr tail -> memorizing costs LB, length does not. In ensembles the last-epoch members were better on val (0.8743 vs 0.8657).
- Val loss turns before val F1 and is smooth (cos100: min at epoch 22, then up while F1 held) -> the plateau on val loss.

| param (default) | what it does | tried -> result | ↑ / ↓ |
|---|---|---|---|
| `warmup_epochs` (3) | linear ramp by epoch (1 = none) | 1 vs 3: LB tie (wu3 +0.001); EUPE epoch 1 at chance either way | ↑ protects the pretraining while the head is random |
| `scheduler` (plateau) | plateau: cuts driven by val; cosine: lr to ~0 at `epochs` | cosine 100 (cos100): memorized, last 0.8360 vs best/ 0.8433 | - |
| `plateau_patience` (5), `plateau_factor` (0.3), `plateau_threshold` (0.001) | lr × factor when val loss has not dropped by the threshold for more than patience epochs | on val F1: patience 5 + threshold 0.002 = 8 + 0.001 on the LB (pl5), in 1.2 h vs 2.1 h | ↑ patience: longer at each lr. ↓ earlier cuts |
| `min_lr_factor` (5e-4), `epochs` (100), `early_stopping_patience` (15), `early_stopping_min_delta` (0.001) | stop below lr × factor, at the cap, or after 15 epochs without a val-F1 gain | new-baseline: 45 epochs, peak at 27 | - |
| `selection_metric` (f1) | metric of the kept epoch and of the early stop: f1 / loss / accuracy | f1 only | - |

Labs: L5 ReduceLROnPlateau (factor 0.1, patience = early-stop patience / 2); L8 cosine; L2-L8 early stop + restore best weights.

## 4. Loss and weight averaging

| param (default) | what it does | tried -> result | ↑ / ↓ |
|---|---|---|---|
| `label_smoothing` (0.1) | target 0.91 on the true class, 0.01 on each other | 0.1 only (user: keep) | ↑ tolerates noisy labels. ↓ fits label noise |
| `class_weighting` (none) | per-class loss weight: none / sqrt / inverse | none: CNN LB +0.021 over sqrt, ViT val +0.008. The aux run used sqrt | weighted F1 weights classes by size -> none |
| `ema` (0.998) | the kept weights are an EMA; decay warmed up as min(ema, (1+t)/(10+t)), cap reached after ~4500 steps | batch 64: never reached (window ~3 epochs at epoch 30). Batch 16 (130-260 steps / epoch): reached after ~17-35 epochs | ↓ below ~0.99: noisier, follows the last steps |

## 5. Augmentation (GPU, train only)

Defaults = the teammate's pipeline (rotation + crop, gain balance on). Literature on Galaxy10 DECaLS (= our data) / Zoobot: free rotation + flips + crop/zoom everywhere, photometric changes rare.

| param (default) | what it does | tried -> result | ↑ / ↓ |
|---|---|---|---|
| `flip_p` (1.0) | one of the 8 exact rot90/flips (also the TTA views) | always | ↓ only removes free data |
| `rot_p`, `rot_deg` (0.5, 45) | extra free angle, corners filled with the image's sky | ViT: p 1.0 val -0.01 vs 0.5 (hint). The 12-06 defaults without it (+ amp, no crop, no gain balance): new_base -0.007 LB vs wu3 | ↑ angle invariance, more interpolation blur |
| `crop_p`, `crop_scale` (0.5, 0.8-1.0) | square crop back to 256 = zoom in (never stretch) | crop alone on new_base: no LB effect (c2_crop) | ↑ scale invariance; but size is a class cue (median radius per class 26-48 px) |
| `sky_p`, `sky_range` (0.5, 20-45) | additive sky shift into test's range (test 21-43, train 32-35) | stress test (val sky 21 / 43): -0.003 / -0.002 | robustness to the test sky |
| `blur_p`, `blur_sigma` (0.1, 0.5-1.0) | Gaussian blur ≈ the soft 8% of test | 0.1 only | - |
| `jitter_p`, `brightness`, `contrast` (0.5, 0.1, 0.1) | brightness / contrast ×0.9-1.1 | ViT: off = on (val +0.001). 99% of train images have a saturated core: ×0.9 makes a flat plateau no real image has | - |
| `gain_balance`, `gain_range` (on, 1.7-2.4) + `ungain` (on) | divide the sabotage gain out of train; gain + ungain round trip on the other classes | CNN: gain balance off = no LB effect. ~3 sabotaged images left after the dedup: inert | - |
| `mixup_p`, `mixup_alpha` (0, 0.2) | blend two images and their labels | ViT: p 0.5 val neutral; S5 (pseudo + mixup): val tie, no-TTA -0.019 | blends can fake a merger (class 0/1) |

Never: translation (galaxies centred), aspect stretch (axis ratio = class for 2/3/4), colour jitter / greyscale (colour = class cue), noise (test is cleaner), RandAugment / CutMix / Cutout (Astroformer: hurt). Sources and measurements: dataset_findings.txt §10.

## 6. Inference

| param (default) | what it does | tried -> result | labs |
|---|---|---|---|
| `tta` (True) | average of the 8 rot90/flips | val -0.006..+0.018 per run; changes 4% of test (the unsure ones) | L7: TTA copies chosen on val |
| decision | argmax | val-tuned class offsets: LB worse 8 times of 9 | - |
| `class7_scale` (0.5; `Config`: 1 = off) | test csvs only: prob_7 × scale, then argmax; submission_probs.csv raw | wu3 +0.003, ens-3fam +0.0014; ×0.6 probe pending | - |
| final model | 70% model vs retrain on all | +0.006 (vit_lld3e-4) | L3: final model = ensemble of the CV models |
| ensemble | equal prob average of full retrains, one per family, then class7_scale | best LB 0.8583; val-tuned weights overfit | - |

## 7. Fixed

- `seed` 72; `split_seed` 0, `val_frac` 0.2, `holdout_frac` 0.1; `fold` -1 (k >= 0: CV fold k of `n_folds` 5 on the 90%, the teammate's).
- `pseudo` ("" = none): csv (id, label) of pseudo-labelled test images, joined to train only; the run keeps its copy (`<run>/pseudo_labels.csv`), used by its retrain. P1 = dataset_processed/pseudo_labels.csv (2,091).
- `mean`/`std`: the pretraining's (ImageNet; `check_norm` warns otherwise).
- `grad_checkpointing` (off): same results, less memory, ~30% slower; on for the 8 GB laptop.
- `amp` (off): bfloat16 in training only; on in the 12-06 defaults (c1 no-amp = c2 on val).
- `num_workers`, `device`, `num_classes`.
- Time (laptop, batch 16): new-baseline 45 epochs; its full retrain (5077 images with pseudo-labels) 62 min.
