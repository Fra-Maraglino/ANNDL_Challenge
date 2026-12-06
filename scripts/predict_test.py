# this file retrains a finished run on ALL the cleaned train set (train + val + holdout, no split) and writes the test
# submission of that model: the OFFICIAL submission. (The run's own 70% model wrote its LB probe already: finetune.py
# -> <run>/submission.csv.) The only scripts that predict on dataset_original/test: this one and finetune.py.
# usage:  python scripts/predict_test.py runs/<run> [runs/<run2> ...]       one retrain + submission per run
#         python scripts/predict_test.py runs/<run> --retrain-epochs 40     replay only the first 40 epochs of the plan
# the retrain, in <run>/full/: same settings and seed as the run (its config.json), same number of epochs with the
#   SAME lr in every epoch (the run's history.csv "lr" replayed: without val nothing can drive the plateau), final
#   weights kept like the run. Class weights come from all the images. The last incomplete batch
#   is dropped each epoch (shuffled: different images each time). A --pseudo run: + its pseudo_labels.csv copy.
#   Resumable: the same command continues a stopped retrain (full/model.pt.state); a finished one (full/model.pt) is
#   reused: delete full/ to retrain.
# output in <run>/full/: model.pt, history.csv (train loss/F1 + lr per epoch), info.json,
#   submission.csv (id,label in the order of sample_submission.csv, argmax), submission_probs.csv (ensembles)

# import
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from augmentation import GalaxyAugment
from classifier_model import (add_pseudo, build_backbone, env_info, fit, git_info, load_config, load_processed,
                              seed_everything, to_loader, write_submission)


# retrain on all
def train_full(run_dir, cfg, acfg, epochs=None):
    """The run retrained on all the cleaned train set (see the top) -> <run_dir>/full/ (returned).
    epochs: replay only the first `epochs` epochs of the run's lr plan (default: all)."""
    out = os.path.join(run_dir, "full")
    if os.path.exists(os.path.join(out, "model.pt")):  # fit writes model.pt only when the training has ended
        print(f"{out}/model.pt exists: reused (delete {out} to retrain)")
        return out
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    lr_plan = pd.read_csv(os.path.join(run_dir, "history.csv"))["lr"].tolist()
    n_plan = len(lr_plan)
    if epochs is not None and epochs < n_plan:
        print(f"lr plan cut to its first {epochs} of {n_plan} epochs (--retrain-epochs)")
        lr_plan = lr_plan[:epochs]
    seed_everything(cfg.seed)
    df, images = load_processed(cfg)
    if cfg.pseudo: cfg.pseudo = os.path.join(run_dir, "pseudo_labels.csv")   # the run's own copy (finetune.py)
    n_labelled = len(df)
    df, images = add_pseudo(df, images, cfg, df)                             # + pseudo-labelled test images
    loader = to_loader(images, df["label"].to_numpy(), cfg, True, ids=df["id"].tolist(), drop_last=True)
    d = loader.dataset
    aug = GalaxyAugment(acfg).to(cfg.device)
    print(f"retrain on all: {len(df)} images, {len(lr_plan)} epochs, lr per epoch from {run_dir}/history.csv -> {out}")
    hist_csv = os.path.join(out, "history.csv")
    _, hist = fit(build_backbone(cfg), loader, None, cfg, aug, ckpt=os.path.join(out, "model.pt"),
                  on_epoch=lambda h: h.to_csv(hist_csv, index=False), lr_plan=lr_plan)
    info = {"source_run": run_dir, "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
            "duration_s": round(time.time() - t0, 1), "git": git_info(), "env": env_info(cfg.device),
            "data": {"n_images": len(df), "n_pseudo": len(df) - n_labelled, "class_counts": np.bincount(d.labels, minlength=cfg.num_classes).tolist(),
                     "batches_per_epoch": len(loader), "dropped_per_epoch": len(df) % cfg.batch_size},
            "epochs": len(hist), "lr_plan_epochs": n_plan, "final_train_loss": float(hist["train_loss"].iloc[-1])}
    with open(os.path.join(out, "info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    return out


def predict_run(run_dir, loader=None, epochs=None):
    """Retrain on all, then full/submission.csv + full/submission_probs.csv. Returns the test loader to reuse."""
    cfg, acfg = load_config(run_dir)
    folder = train_full(run_dir, cfg, acfg, epochs)
    model = build_backbone(cfg, pretrained=False)   # architecture only: the weights come from model.pt
    model.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location=cfg.device))
    loader = write_submission(model.to(cfg.device), cfg, acfg, folder, loader)
    del model; torch.cuda.empty_cache()
    return loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="retrain a run on all the cleaned train set, then its test "
                                     "submission -> <run>/full/submission.csv", allow_abbrev=False)
    parser.add_argument("runs", nargs="+", help="run folders (config.json + history.csv); one submission each")
    parser.add_argument("--retrain-epochs", "--retrain_epochs", dest="retrain_epochs", type=int, metavar="N",
                        help="replay only the first N epochs of the run's lr plan (default: all)")
    args = parser.parse_args()
    loader = None
    for run_dir in args.runs:
        loader = predict_run(run_dir, loader, args.retrain_epochs)
