# ANNDL Challenge: galaxy morphology classification

AN2DL 2026-27 challenge (Politecnico di Milano). Classify 256x256 RGB galaxy images into 10 morphology classes.
The labelled set has 4,328 images with planted "dirt"; the test set has 14,736 unlabelled images. The Kaggle metric
is the **weighted F1**. A private test set follows later, so every choice must hold on unseen images: honest
validation, no leakage.

## 1. The data and its traps

All cleaning lives in `clean_dataset.ipynb`. It reads `dataset_original/` (read-only) and writes
`dataset_processed/labels.csv`; `scripts/copy_clean.py` then copies the kept images to `dataset_processed/train/`.

| finding | what we did |
|---|---|
| **332 aliens**: planted face images (none in test) | found by hand plus a small CNN (`scripts/find_aliens.py`), dropped |
| **~1,000 sabotaged copies**: brightness gain plus noise, `noisy = round(255 * clip(g*x + l(g) + n, 0, 1)) / 255`, almost only in classes 2/3/5/6 | model fitted on 418 aligned noisy/clean pairs (`scripts/sabotage.py`); `ungain()` divides the gain out of train images |
| the sabotaged copies carry the **swapped label** (2<->3, 5<->6), 288 of 288 | swap undone. Copies kept with fixed labels lost 0.025 on the leaderboard, so they are dropped |
| **duplicates**: the same galaxy 2-6 times as transformed copies; before the fix, 151 of 703 val images had a twin in train | "star map" matcher (positions of the neighbour stars), one copy kept per group (999 dropped) |
| **8 test images have copies in train** | dropped with their groups (13 images) |
| test is cleaner than train (less noise, natural sky levels) | blur and sky-shift augmentation; the train set is ungained, test is never touched |

Result: **2,986 clean images**, class counts 0:181 1:312 2:445 3:342 4:56 5:345 6:307 7:442 8:240 9:316.
The images match the public Galaxy10 DECaLS dataset. Its public labels, and models trained on Galaxy Zoo votes
(e.g. Zoobot), contain the test labels, so we never use them.

## 2. What we tried, in leaderboard order

| step | public LB |
|---|---|
| CNN from scratch (`GalaxyCNN`, 9.4M parameters) | 0.7801 |
| fine-tuned DINOv3 ViT-B | 0.8351 |
| fine-tuned EUPE ConvNeXt-B | 0.8460 |
| DINOv3 ConvNeXt-B, lr 1e-5, auxiliary heads 6-vs-7 and class-0 (the team recipe) | 0.8530 |
| ensemble of the three backbone families + class-7 correction | 0.8602 |
| the three families **distilled** into students, students averaged | 0.8617 |
| the same + **all-class prior match** | 0.8648 |
| the test colour channels restored (35% shuffled), the same students | 0.8759 |
| students re-distilled on the restored test: one alone | 0.8773 |
| the same students averaged (equal weights) + prior match: **final** | **0.8742** |

What mattered (the evidence: `docs/experiments.txt`):
- **Pretrained backbones** beat the CNN from scratch by about 0.06. Larger backbones (ConvNeXt-L, ViT-L) did not
  gain at this data size.
- **Ensembles need different families.** ConvNeXt + ViT gains; two ConvNeXts, seeds or folds of the same recipe do
  not.
- **Validation ranks settings poorly.** With 595 val images a paired difference has a 95% interval of about
  +-0.02, so the leaderboard decides, one question per submission.
- **Prior correction.** The models over-predict class 7 on test only (16-17% vs 14.8% in train). Rescaling the
  probabilities so that the predicted class shares match the train shares gained +0.0014..+0.003 (class 7 only),
  then another +0.0031 (every class).
- **Shuffled test colours.** 35% of the test images have their RGB channels in another order (none in train).
  Detecting the order and restoring it: +0.011 with the same models (`clean_dataset.ipynb` section 13).
- **The label ceiling.** Class 0 ("disturbed") stays at F1 0.50-0.55 in every model: the hard images look partly
  mislabelled, and the test labels carry the same noise.

## 3. The current pipeline

1. **Train** a recipe on the fixed stratified 70/20/10 split (split seed 0): `scripts/finetune.py`. The 10%
   holdout is stored but never looked at until the end.
2. **Retrain on all 2,986 images** with the run's learning-rate plan replayed epoch by epoch:
   `finetune.py --predict runs/<run>` -> `runs/<run>/full/submission_probs.csv`.
3. **Teacher**: the family-averaged test probabilities of the best ensemble, class-7 corrected:
   `scripts/make_ens.py ... --rule c7 --teacher` -> `runs/teachers/T1.csv`.
4. **Students** (soft distillation): each family's recipe retrained from the pretrained weights on the labelled
   images plus the 14,736 test images, with the teacher's probabilities as soft targets (`"distill"` in the run's
   config; each epoch = all labelled images + as many test images, freshly drawn).
5. **Submission**: the students' family average + the all-class prior match (`scripts/make_ens.py`).
6. **Colour restore**: the test images with their channel order restored (`scripts/unpermute_test.py`); the
   teacher members predict them (`scripts/predict_saved.py`) -> teacher T1u; students re-distilled on them
   (`GALAXY_TEST_DIR`); final file = their average + the all-class prior match.

Why the students win: on the images it distils, one student matches the whole 3-family teacher (val 0.872 vs
0.868; leaderboard 0.8604 for a single distilled ConvNeXt vs 0.8602 for the ensemble). On images it has never
seen, a student is only as good as a single model (val 0.855). So the gain is transductive: it holds on the test
set the students were distilled on. For a new test set, distil again on it, or fall back to the teacher ensemble.

## 4. Reproduce the submissions

`Neural_Net_Worth_Challenge.ipynb` does it all: `MODE = 'load'` rebuilds every submission file from the tracked
run folders (CPU, exact, MD5-checked); `MODE = 'retrain'` retrains the 11 models first (GPU with bfloat16).
Every run folder holds its recipe (`config.json`, `run.json`, `history.csv`; S3 also its `pseudo_labels.csv`).
`--predict` replays the retrain. GPU training is not bit-identical, so expect scores within the seed noise
(about 0.001); the `make_ens.py` steps are exact. The commands:

```bash
# 1. teacher members (full retrains)
for r in 20261206-232711_class0_fold0 20261207-003220_class0_fold1 20261207-034926_class0_fold4 \
         20261206-212615_pl-s3-r2-t6 20261204-040758_dinov3_b_lld3e-4; do
  python scripts/finetune.py --predict runs/$r; done
# 2. teacher
python scripts/make_ens.py runs/teachers/T1.csv \
  runs/20261206-232711_class0_fold0+runs/20261207-003220_class0_fold1+runs/20261207-034926_class0_fold4 \
  runs/20261206-212615_pl-s3-r2-t6 runs/20261204-040758_dinov3_b_lld3e-4 --rule c7 --teacher
# 3. students (their configs point to runs/teachers/T1.csv)
for s in cnx vit eupe; do python scripts/finetune.py --predict runs/20261208-student-$s-T1; done
# 4. the 0.8648 file
python scripts/make_ens.py submission.csv \
  runs/20261208-student-cnx-T1 runs/20261208-student-vit-T1 runs/20261208-student-eupe-T1
# 5. test colours restored (from test_perm.csv); the members' full models on them; teacher T1u
python scripts/unpermute_test.py --restore-only
M="20261207-034926_class0_fold4 20261206-212615_pl-s3-r2-t6 20261204-040758_dinov3_b_lld3e-4"
python scripts/predict_saved.py $(for r in $M; do echo runs/$r; done)
python scripts/make_ens.py runs/teachers/T1u.csv $(for r in $M; do echo runs/unperm/$r; done) --rule c7 --teacher
# 6. students re-distilled on the restored images; the final file (their average + prior match)
for s in cnx vit eupe; do GALAXY_TEST_DIR=$PWD/dataset_processed/test_unperm \
  python scripts/finetune.py --predict runs/20261208-student-$s-T1u; done
S=runs/20261208-student
python scripts/make_ens.py submission.csv $S-cnx-T1u $S-vit-T1u $S-eupe-T1u
```

To turn any finished run into a student: copy its `config.json`, `run.json` and `history.csv` to a new folder,
set `"distill": "runs/teachers/T1.csv"` and `"pseudo": ""` in both json files (and `"amp": true`,
`"grad_checkpointing": true` on an 8 GB GPU), then run `finetune.py --predict <folder>`. It takes about twice a
normal retrain.

## 5. Repository

| path | content |
|---|---|
| `clean_dataset.ipynb` | the data cleaning (sections above) -> `dataset_processed/labels.csv`; the test colour order -> `test_perm.csv` |
| `pseudo_review.ipynb` | review of the pseudo-labels on test |
| `Neural_Net_Worth_Challenge.ipynb` | the models: every submission rebuilt from the tracked run folders, or retrained |
| `inference.ipynb` | the final model from its weights (release `final-models`: `final_models.zip`, weights + logs) on the test set |
| `scripts/classifier_model.py` | config, CNN, training loop, data loading (pseudo-labels, distillation), prediction |
| `scripts/augmentation.py` | GPU augmentation (rot90/flips, rotation, crop, sky shift, blur, jitter, MixUp) + normalization |
| `scripts/finetune.py` | fine-tuning of any timm backbone: auxiliary heads, layer decay, resumable training, distillation loss |
| `scripts/train_classifier.py` | one training run on the split -> `runs/<time>_<tag>/` (weights, history, val predictions, plots) |
| `scripts/predict_test.py` | retrain on all + test predictions -> `<run>/full/submission*.csv` |
| `scripts/make_ens.py` | ensembles of full retrains + prior correction -> submission csv, or a teacher csv |
| `scripts/ensemble_runs.py`, `scripts/class0_fusion.py` | plain probability averaging; class-0 head fusion calibrated out of fold |
| `scripts/sabotage.py`, `scripts/galaxy_denoise.py` | the sabotage model and its inverse; its analysis on the duplicate pairs |
| `scripts/find_aliens.py`, `scripts/copy_clean.py` | alien finder; copy of the kept images |
| `scripts/unpermute_test.py`, `scripts/predict_saved.py` | test colour order detected and restored; saved full models on the restored test |
| `scripts/plot_run.py`, `scripts/experiments.py` | run plots; staged hyperparameter searches from a json plan |
| `dataset_processed/*.csv` | labels and the cleaning decisions (reviews, pseudo-labels) |

Not in git (local): `dataset_original/` (the Kaggle data), `dataset_processed/train/` and `test_unperm/` (images,
re-created by the scripts), model weights, and the rest of `runs/`: tracked are each run's recipe and scores and the
probabilities the notebook rebuilds the submissions from (`.gitignore`).

Setup: Python 3.12; install torch/torchvision from the CUDA index first, then `pip install -r requirements.txt`
(exact commands at the top of `requirements.txt`). Pretrained weights download from the Hugging Face hub on first
use.
