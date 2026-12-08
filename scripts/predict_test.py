# this file writes the test-set submission of a run. By default the run's settings are first RETRAINED ON ALL
# the cleaned train set (train + val + holdout, no split): that model makes the submission, Kaggle scores it
# (the only script that PREDICTS on dataset_original/test; galaxy_denoise.py dist only reads its pixel statistics;
#  training of the runs themselves: scripts/train_classifier.py)
# usage:  python scripts/predict_test.py runs/<run> [runs/<run2> ...]   (several runs: one submission each)
#         python scripts/predict_test.py runs/<run> --split-model   no retrain: the run's own 70% model (comparisons)
#         python scripts/predict_test.py runs/<run> --adabn   AdaBN probe of the train/test shift: the same model with
#                       its BatchNorm statistics recomputed on the test images -> submission_adabn.csv (+ _probs);
#                       compare its LB score with submission.csv's
#         python scripts/predict_test.py runs/<run> --holdout   THE END CHECK, once: holdout F1 of the run's 70% model
#                       (argmax vs decision bias) and which submission file to use; no inference. No other script
#                       prints the holdout
# each run folder needs model.pt + run.json + history.csv; model + normalization are rebuilt from run.json
# the retrain on all, in <run>/full/ (reused if full/model.pt exists; delete the folder to retrain):
#   same Config/AugConfig and seed as the run, same number of epochs with the SAME lr in every epoch (the run's
#   history.csv "lr" replayed: without val nothing can drive the plateau), final weights kept like the run.
#   Class weights and gain-balance p come from all the images. 3522 = 55 x 64 + 2: the last, 2-image batch is
#   dropped each epoch (shuffled: different images each time), it would put 2-image statistics into BatchNorm.
#   The run's pseudo-labels (its pseudo_labels.csv) and distillation teacher (cfg.distill) join as in the run.
#   Ensembles of several runs' submission_probs.csv + the all-class prior match: scripts/make_ens.py
# output (in <run>/full/, or in <run>/ with --split-model):
#   model.pt, history.csv (train loss/F1 + lr per epoch), info.json   retrain only
#   submission.csv        id,label in the order of sample_submission.csv (argmax after prob_7 x class7_scale)
#   submission_bias.csv   the same with the run's decision_bias (per-class offsets tuned on the 70% model's val;
#                         submit it only if the holdout improves with it: --holdout, at the end)
#   submission_probs.csv  id, prob_0..9 (plus class0_aux_prob when the binary head exists)
#   submission_class0_fusion.csv + _probs.csv   optional OOF-calibrated class-0 fusion when
#                         <run>/class0_fusion.json is present; baseline outputs remain unchanged

# import
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from augmentation import AugConfig, GalaxyAugment, gain_balance_p
from classifier_model import (LEGACY, ROOT, Config, GalaxyCNN, add_distill, add_pseudo, apply_bias,
                              apply_class0_fusion, fit, from_saved, load_processed, make_test_loader,
                              predict_columns, prob_table, seed_everything, to_loader)
from train_classifier import env_info, git_info

SAMPLE_SUB = os.path.join(ROOT, "dataset_original", "sample_submission.csv")


# helpers
def load_run(run_dir, device):
    """(Config, AugConfig, results of run.json) of a saved run."""
    with open(os.path.join(run_dir, "run.json")) as f:
        info = json.load(f)
    known = lambda cls, d: {k: v for k, v in d.items() if k in cls.__dataclass_fields__}   # older runs: removed fields
    for cls, key in [(Config, "config"), (AugConfig, "aug_config")]:   # fields newer than the run: its LEGACY value
        missing = sorted(set(cls.__dataclass_fields__) - set(info[key]))   # (how it was trained), else today's default
        if missing: print(f"{run_dir}: {key} lacks {missing} -> " + ", ".join(
            f"{k}={LEGACY[k]!r} (legacy)" if k in LEGACY else f"{k}: today's default" for k in missing))
    cfg, acfg = from_saved(Config, known(Config, info["config"])), from_saved(AugConfig, known(AugConfig, info["aug_config"]))
    here = Config()                     # paths/device of this machine, not of the one that trained
    cfg.device, cfg.data_dir, cfg.test_dir = device, here.data_dir, here.test_dir
    return cfg, acfg, info.get("results", {})


def load_model(cfg, folder, device):
    model = GalaxyCNN(cfg)
    model.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location=device))
    return model


def write_submission(ids, labels, path):
    """id,label csv in the order of sample_submission.csv; fails if the ids differ."""
    sub = pd.read_csv(SAMPLE_SUB)[["id"]]
    sub["label"] = sub["id"].map(dict(zip(ids, labels)))
    assert sub["label"].notna().all() and len(sub) == len(ids), "test images and sample_submission ids differ"
    sub["label"] = sub["label"].astype(int)
    sub.to_csv(path, index=False)
    return sub


def decide(probs, cfg):
    """Test labels: argmax after the class-7 prior correction (prob_7 x cfg.class7_scale; 1 = plain argmax)."""
    scale = np.ones(probs.shape[1]); scale[7] = cfg.class7_scale
    return (probs * scale).argmax(1)


def show_holdout(run_dir):
    """The end check (once, todo §1): a run's holdout weighted F1, argmax vs decision bias -> the file to submit."""
    with open(os.path.join(run_dir, "run.json")) as f: r = json.load(f)["results"]
    if "holdout" not in r: return print(f"{run_dir}: no holdout results in run.json")
    h, db = r["holdout"]["weighted_f1"], r.get("decision_bias", {})
    line = f"{run_dir}: holdout weighted F1 {h:.4f} (argmax)"
    if "holdout" in db:
        line += f", {db['holdout']:.4f} with the decision bias -> submit " + \
                ("submission_bias.csv" if db["holdout"] > h else "submission.csv")
    print(line)


@torch.no_grad()
def adapt_bn(model, loader, gpu_aug, device):
    """AdaBN: the BatchNorm running mean/var learned on train are replaced by those of the loader's images (test):
    averages over all batches (momentum None), no augmentation (rot90/flips leave per-channel statistics
    unchanged, so the 8 TTA views share them). Weights untouched; only the BatchNorm layers run in train mode.
    Shuffled batches (seeded): the variance is averaged per batch, so batches must be random mixtures (a loader in
    label or id order would leave out the between-batch differences)."""
    g = torch.Generator().manual_seed(0)
    loader = DataLoader(loader.dataset, batch_size=loader.batch_size, shuffle=True, generator=g,
                        num_workers=loader.num_workers, pin_memory=True)
    model.eval().to(device)
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert bns, "AdaBN needs BatchNorm layers"
    for m in bns: m.reset_running_stats(); m.momentum = None; m.train()
    for x, _ in tqdm(loader, desc="AdaBN", leave=False):
        model(gpu_aug(x.to(device), False))
    model.eval()


# retrain on all
def train_full(run_dir, cfg: Config, acfg: AugConfig):
    """The run retrained on all the cleaned train set (see the top) -> <run_dir>/full/ (returned)."""
    out = os.path.join(run_dir, "full")
    if os.path.exists(os.path.join(out, "model.pt")):  # fit writes model.pt only when the training has ended
        print(f"{out}/model.pt exists: reused (delete {out} to retrain)")
        return out
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    lr_plan = pd.read_csv(os.path.join(run_dir, "history.csv"))["lr"].tolist()
    seed_everything(cfg.seed)
    df, images = load_processed(cfg)
    if cfg.pseudo:
        cfg.pseudo = os.path.join(run_dir, "pseudo_labels.csv")
    n_labelled = len(df)
    df, images = add_pseudo(df, images, cfg, df)
    n_pseudo = len(df) - n_labelled
    df, images, soft = add_distill(df, images, cfg)
    loader = to_loader(images, df["label"].to_numpy(), cfg, True, ids=df["id"].tolist(),
                       gained=df["gained"].to_numpy(), drop_last=True, soft=soft)
    d = loader.dataset
    gain_p = gain_balance_p(d.labels, d.gained, cfg.num_classes) if acfg.gain_balance else None
    aug = GalaxyAugment(acfg, gain_p, undo=cfg.ungain).to(cfg.device)
    print(f"retrain on all: {len(df)} images, {len(lr_plan)} epochs, lr per epoch from {run_dir}/history.csv -> {out}")
    hist_csv = os.path.join(out, "history.csv")
    _, hist = fit(GalaxyCNN(cfg), loader, None, cfg, aug, ckpt=os.path.join(out, "model.pt"),
                  on_epoch=lambda h: h.to_csv(hist_csv, index=False), lr_plan=lr_plan)
    info = {"source_run": run_dir, "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
            "duration_s": round(time.time() - t0, 1), "git": git_info(), "env": env_info(cfg.device),
            "data": {"n_images": len(df), "n_pseudo": n_pseudo, "n_distill": len(df) - n_labelled - n_pseudo,
                     "distill": cfg.distill,
                     "class_counts": np.bincount(d.labels, minlength=cfg.num_classes).tolist(),
                     "gained_share": float(d.gained.mean()), "gain_balance_p": gain_p,
                     "batches_per_epoch": len(loader), "dropped_per_epoch": len(loader.sampler) % cfg.batch_size},
            "epochs": len(lr_plan), "final_train_loss": float(hist["train_loss"].iloc[-1])}
    with open(os.path.join(out, "info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    return out


# inference
def predict_run(run_dir, device, loader=None, split_model=False, adabn=False):
    """Retrain on all (unless split_model), then write submission.csv + submission_bias.csv + submission_probs.csv
    next to the model that predicted (adabn: submission_adabn.csv + submission_adabn_probs.csv, no bias file).
    Returns the test loader to reuse."""
    cfg, acfg, results = load_run(run_dir, device)
    fusion_file = os.path.join(run_dir, "class0_fusion.json")
    calibration = None
    if os.path.exists(fusion_file):
        if getattr(cfg, "class0_aux_weight", 0) <= 0:
            raise ValueError(f"{fusion_file} requires a run trained with class0_aux_weight > 0")
        with open(fusion_file) as f:
            calibration = json.load(f)
        if not isinstance(calibration, dict) or not isinstance(calibration.get("weight"), (int, float)):
            raise ValueError(f"{fusion_file} must contain a numeric weight")
        if not np.isfinite(calibration["weight"]) or not isinstance(calibration.get("bias", 0.0), (int, float)) \
                or not np.isfinite(calibration.get("bias", 0.0)):
            raise ValueError(f"{fusion_file} must contain finite numeric weight and bias")
    folder = run_dir if split_model else train_full(run_dir, cfg, acfg)
    model = load_model(cfg, folder, device)
    if os.path.exists(fusion_file):
        if getattr(model, "class0_head", None) is None:
            raise ValueError(f"{fusion_file} requires a model with a trained class-0 auxiliary head")
    if loader is None: _, loader = make_test_loader(cfg)         # test images are read once per call
    ids, aug, name = loader.dataset.ids, GalaxyAugment(acfg).to(device), "submission_adabn" if adabn else "submission"
    if adabn: adapt_bn(model, loader, aug, device)
    probs, extra_prob_cols = predict_columns(model, loader, aug, device, cfg.amp, cfg.tta)
    class0_aux_prob = extra_prob_cols.get("class0_aux_prob")
    sub = write_submission(ids, decide(probs, cfg), os.path.join(folder, f"{name}.csv"))
    prob_table(ids, probs, **extra_prob_cols).to_csv(
        os.path.join(folder, f"{name}_probs.csv" if adabn else "submission_probs.csv"), index=False)
    share = lambda labels: np.round(np.bincount(labels, minlength=probs.shape[1]) / len(labels), 3).tolist()
    print(f"{folder}/{name}.csv: {len(sub)} rows;  predicted class shares: {share(sub['label'])}")
    if "decision_bias" in results and not adabn:
        sub_b = write_submission(ids, apply_bias(probs, np.array(results["decision_bias"]["bias"])),
                                 os.path.join(folder, "submission_bias.csv"))
        print(f"  submission_bias.csv: class shares {share(sub_b['label'])};  "
              f"{(sub_b['label'] != sub['label']).mean():.1%} of the labels changed by the bias")
    if calibration is not None:
        if class0_aux_prob is None:
            raise ValueError(f"{fusion_file} requires class-0 auxiliary predictions")
        fused_probs = apply_class0_fusion(
            probs, class0_aux_prob, calibration["weight"], calibration.get("bias", 0.0))
        fused_name = "submission_class0_fusion_adabn.csv" if adabn else "submission_class0_fusion.csv"
        fused_path = os.path.join(folder, fused_name)
        fused_sub = write_submission(ids, decide(fused_probs, cfg), fused_path)
        extra_cols = {"class0_aux_prob": class0_aux_prob}
        prob_name = fused_name.removesuffix(".csv") + "_probs.csv"
        prob_table(ids, fused_probs, **extra_cols).to_csv(os.path.join(folder, prob_name), index=False)
        print(f"{fused_path}: calibrated class-0 fusion; weight={calibration['weight']:.3f}, "
              f"bias={calibration.get('bias', 0.0):.3f}; "
              f"predicted class shares {share(fused_sub['label'])}")
    del model; torch.cuda.empty_cache()
    return loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="retrain a run on all the cleaned train set, then test-set "
                                                 "inference -> <run>/full/submission.csv")
    parser.add_argument("runs", nargs="+", help="run folders (model.pt + run.json + history.csv); each gets its own "
                        "submission")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--split-model", action="store_true", help="no retrain: predict with the run's own 70%% "
                        "model -> <run>/submission.csv (comparisons, not the final submission)")
    parser.add_argument("--adabn", action="store_true", help="BatchNorm statistics recomputed on the test images "
                        "first -> submission_adabn.csv (probe of the train/test shift)")
    parser.add_argument("--holdout", action="store_true", help="the END check, once: holdout F1 argmax vs decision "
                        "bias and which file to submit (reads run.json, no inference)")
    args = parser.parse_args()
    if args.holdout:
        for run_dir in args.runs: show_holdout(run_dir)
    else:
        loader = None
        for run_dir in args.runs:
            loader = predict_run(run_dir, args.device, loader, args.split_model, args.adabn)
