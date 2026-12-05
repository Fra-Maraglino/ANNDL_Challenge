# this file fine-tunes a PRETRAINED backbone (any timm model) in the SAME pipeline as the custom CNN: same cleaned
# data + ungain, same 70/20/10 split (val comparable with run0), same augmentation, fit() (warmup, scheduler, EMA,
# final weights), TTA, run folder + run.json + plots, full retrain on all + submission. Only the model and the
# defaults below change. Written for the PBS cluster (L4 GPUs, 23 GB); runs anywhere.
# The current scripts are NOT modified: train_classifier.train_once and predict_test.predict_run are reused as they
# are, with their model class and Config swapped for the ones below (see "wiring").
# usage:  python scripts/finetune.py [--tag name] [--<any FTConfig / FTAugConfig field> value ...] [--full]
#   e.g.  python scripts/finetune.py --tag dinov3_b --full          train on 70%, then retrain on all + submission
#         python scripts/finetune.py --tag dinov3_s --backbone vit_small_patch16_dinov3.lvd1689m
#         python scripts/finetune.py --predict runs/<run>            full retrain + submission of a finished run
#         python scripts/finetune.py --predict runs/<run> --split-model   csv from the run's 70% model (LB probe)
#         python scripts/finetune.py --resume runs/<run> [--full]    continue a training stopped mid-way (walltime)
#         python scripts/finetune.py --predict runs/<run> --retrain-epochs 70   retrain on all replays only the first
#                                    70 epochs of the run's lr plan (default: all; also with --full / --resume)
#         python scripts/predict_test.py runs/<run> --holdout        the end check works as is (reads run.json only)
# output: the same files as train_classifier.py (runs/<time>_<tag>/) and predict_test.py (<run>/full/)
# backbones: any timm name, "<architecture>.<pretrained tag>" (timm.list_pretrained("convnext*")). The weights are
#   downloaded once into $HF_HOME (default ~/.cache/huggingface: on the cluster point it to /work). Convnets take
#   256x256 as is; fixed-size models (ViTs) are built with img_size=256 (timm interpolates the position embeddings).
#   No resizing in any case.
# resume: training (and the retrain on all) save their state after every epoch (<run>/model.pt.state,
#   <run>/full/model.pt.state; deleted at the end), so a job stopped by the walltime continues from its last finished
#   epoch (fit_resumable; scripts/finetune.pbs resubmits itself). The CNN scripts are unchanged (restart from epoch 1).

# import
import argparse
import json
import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from timm.optim import param_groups_layer_decay
from torch.optim.swa_utils import AveragedModel
from tqdm import tqdm

import predict_test
import train_classifier
from augmentation import NATIVE, AugConfig
from classifier_model import (Config, class_weights, ema_avg, from_saved, make_optimizer, make_scheduler,
                              run_epoch)
from train_classifier import add_flags, build


# helpers
@dataclass
class FTConfig(Config):
    """Config + the backbone; the fields redefined here are fine-tuning defaults (Config's are for the CNN from
    scratch). Schedule = Config's, like the CNN: warmup, then plateau (lr x plateau_factor when val F1 stalls, stop
    after the last drop), cap Config.epochs. channels / pool are CNN-only: ignored by the backbone."""
    backbone: str = "vit_base_patch16_dinov3.lvd1689m"  # timm name: DINOv3 ViT-B/16 (self-supervised, relies on
                                         # shape more than ImageNet CNNs), pretrained at 256 = our size: 16x16
                                         # patches, nothing resized or cropped. Weights: DINOv3 license, not gated
    pretrained: bool = True              # False: same architecture from random weights (sanity check only)
    # defaults = dinov3_b_lld3e-4 (best LB, docs/experiments.txt section 1); MixUp stays off (FTAugConfig.mixup_p 0)
    epochs: int = 150                    # upper bound; plateau stops earlier (lld3e-4: 49 epochs)
    warmup_epochs: int = 1
    min_lr_factor: float = 0.03          # stop after the 3rd plateau cut (0.3^3 < 0.03)
    class_weighting: str = "none"        # beat "sqrt" (CNN LB +0.021, ViT val +0.008)
    drop_path: float = 0.2               # stochastic depth (timm drop_path_rate); Config.dropout = dropout before the head
    lr: float = 3e-4                     # lr of the head (= of every layer with layer_decay 1); history.csv "lr", the
                                         # warmup, the plateau cuts and the full-retrain replay all use this one, each
                                         # layer gets it x its lr_scale. The warmup matters here: the new head starts
                                         # random, small steps first keep its early gradients from wrecking the
                                         # pretrained weights
    layer_decay: float = 0.75            # layer-wise lr decay (standard ViT fine-tuning, BEiT/MAE): head x1, the block
                                         # below x layer_decay, the one below x layer_decay^2, ... patch embedding last
                                         # (ViT-B, 0.75: top block x0.75, bottom x0.03, patch embedding x0.024): the
                                         # generic low layers move least. 1 = one lr for all (dinov3_b, dinov3_b_dedup)
    weight_decay: float = 0.05           # ConvNeXt fine-tuning recipe (Config: 1e-2 for the CNN)
    grad_checkpointing: bool = True      # recompute each block's activations in the backward pass instead of storing
                                         # them: far less GPU memory, ~30% more time, SAME results (checked: equal
                                         # outputs and gradients, drop_path included). On: batch 64 fits 8 GB (~4.1 GB);
                                         # a big GPU can pass --no-grad_checkpointing
    num_workers: int = 0                 # images are in memory: workers only index + collate


@dataclass
class FTAugConfig(AugConfig):
    """AugConfig with the normalization the pretrained weights were trained with (checked in check_norm)."""
    mean: tuple = (0.485, 0.456, 0.406)  # ImageNet
    std: tuple = (0.229, 0.224, 0.225)


def build_backbone(cfg: FTConfig):
    """timm backbone with a new cfg.num_classes head (random), pretrained weights everywhere else."""
    kw = dict(pretrained=cfg.pretrained, num_classes=cfg.num_classes, drop_rate=cfg.dropout,
              drop_path_rate=cfg.drop_path)
    try:
        model = timm.create_model(cfg.backbone, img_size=NATIVE, **kw)  # fixed-size models (ViTs): 256, not 224
    except TypeError:                                                   # convnets have no img_size: any size works
        model = timm.create_model(cfg.backbone, **kw)
    model.set_grad_checkpointing(cfg.grad_checkpointing)
    return model


def check_norm(cfg: FTConfig, acfg: AugConfig):
    """Warn if the normalization differs from the backbone's pretraining (e.g. CLIP-style models use 0.5 / 0.5)."""
    pc = timm.models.get_pretrained_cfg(cfg.backbone)
    assert pc is not None, f"unknown timm model {cfg.backbone!r} (see timm.list_pretrained())"
    if (tuple(pc.mean), tuple(pc.std)) != (tuple(acfg.mean), tuple(acfg.std)):
        print(f"WARNING: {cfg.backbone} was pretrained with mean {pc.mean} std {pc.std}, the run uses "
              f"{acfg.mean} / {acfg.std} (pass --mean ... --std ... to match)")


def safe_git_info(_orig=train_classifier.git_info):
    """git_info without git installed (a cluster node): None instead of a crash when run.json is written."""
    try:
        return _orig()
    except FileNotFoundError:
        return {"commit": None, "dirty": None}


def rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(r):
    torch.set_rng_state(r["torch"]); np.random.set_state(r["numpy"]); random.setstate(r["python"])
    if r["cuda"] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(r["cuda"])


RETRAIN_EPOCHS = None    # --retrain-epochs N: the retrain on all replays only the first N epochs of the lr plan


def make_ft_optimizer(model, cfg: FTConfig):
    """classifier_model.make_optimizer (AdamW, no decay on 1-d params), + layer-wise lr decay if cfg.layer_decay < 1:
    timm's groups by depth, each with its "lr_scale" (head 1); every group starts at cfg.lr x lr_scale."""
    if cfg.layer_decay >= 1:
        return make_optimizer(model, cfg)
    groups = param_groups_layer_decay(model, weight_decay=cfg.weight_decay, layer_decay=cfg.layer_decay)
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    for g in opt.param_groups: g["lr"] = cfg.lr * g["lr_scale"]
    return opt


def lr_scale(group):
    """lr multiplier of a parameter group (layer-wise lr decay; 1 without it)."""
    return group.get("lr_scale", 1.0)


def fit_resumable(model, train_loader, val_loader, cfg, gpu_aug=None, ckpt="model.pt", on_epoch=None, lr_plan=None):
    """classifier_model.fit (same steps: keep the two in sync by hand) + resume. After every epoch the training state
    (weights, EMA, optimizer, scheduler, history, best, random generators) goes to <ckpt>.state; if that file exists
    at the start, training continues after its last epoch, as if never stopped (same shuffles and augmentations).
    The state file is deleted once the final weights (ckpt) are written.
    lr_plan + RETRAIN_EPOCHS: only the first RETRAIN_EPOCHS epochs are replayed (the same lrs, so a retrain started
    with the whole plan continues identically); a resume already past them ends at once with the epochs it has."""
    if lr_plan is not None and RETRAIN_EPOCHS is not None and RETRAIN_EPOCHS < len(lr_plan):
        tqdm.write(f"lr plan cut to its first {RETRAIN_EPOCHS} of {len(lr_plan)} epochs (--retrain-epochs)")
        lr_plan = lr_plan[:RETRAIN_EPOCHS]
    model.to(cfg.device)
    w = class_weights(train_loader.dataset.labels, cfg.num_classes, cfg.class_weighting).to(cfg.device)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing)
    opt = make_ft_optimizer(model, cfg)
    base_lr = lambda: opt.param_groups[0]["lr"] / lr_scale(opt.param_groups[0])   # = cfg.lr's role (head lr)
    sched, plateau = make_scheduler(opt, cfg), cfg.scheduler == "plateau"
    ema = AveragedModel(model, multi_avg_fn=ema_avg(cfg.ema), use_buffers=True) if cfg.ema > 0 else None
    scored = model if ema is None else ema.module   # the weights that will be kept
    assert val_loader is not None or lr_plan is not None or not plateau, "plateau needs val (or an lr_plan to replay)"
    best, hist, start = -1.0, [], 0
    n_epochs = cfg.epochs if lr_plan is None else len(lr_plan)
    state_file = ckpt + ".state"
    if os.path.exists(state_file):                  # resume
        st = torch.load(state_file, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        if ema is not None: ema.load_state_dict(st["ema"])
        best, hist, start = st["best"], st["hist"], len(st["hist"])
        set_rng_state(st["rng"])
        tqdm.write(f"resumed from {state_file}: {start} epochs done"
                   + (f" (>= the {n_epochs} planned: final weights now)" if start >= n_epochs else ""))
    for ep in range(start, n_epochs):
        if lr_plan is None and plateau and base_lr() < cfg.lr * cfg.min_lr_factor:
            break                               # the last plateau is over (fit checks it at the end of the epoch)
        if lr_plan is not None:                     # replay: the scheduler is not used
            for g in opt.param_groups: g["lr"] = float(lr_plan[ep]) * lr_scale(g)
        elif plateau and ep < cfg.warmup_epochs:    # warmup by hand: ReduceLROnPlateau only lowers the lr
            for g in opt.param_groups: g["lr"] = cfg.lr * (ep + 1) / cfg.warmup_epochs * lr_scale(g)
        tag = f"ep {ep + 1}/{n_epochs}"
        tr_loss, tr_m, _ = run_epoch(model, train_loader, loss_fn, cfg.device, opt, gpu_aug, cfg.amp, f"{tag} train", ema)
        lr = base_lr()                          # lr used in this epoch (the head's: the plan the replay scales back)
        row, msg = dict(epoch=ep + 1, train_loss=tr_loss, train_f1=tr_m), f"ep {ep + 1:3d}  train loss/F1 {tr_loss:.3f}/{tr_m:.3f}"
        if val_loader is not None:
            va_loss, va_m, va_c = run_epoch(scored, val_loader, loss_fn, cfg.device, None, gpu_aug, cfg.amp, f"{tag} val")
            row |= dict(val_loss=va_loss, val_f1=va_m)
            msg += f"  val {va_loss:.3f}/{va_m:.3f}"
        if lr_plan is None:
            if not plateau: sched.step()
            elif ep >= cfg.warmup_epochs: sched.step(va_m)
        hist.append(row | dict(lr=lr) | ({f"val_f1_c{c}": float(f) for c, f in enumerate(va_c)}
                                         if val_loader is not None else {}))
        tqdm.write(msg + f"  lr {lr:.1e}" + ("  *best" if val_loader is not None and va_m > best else ""))
        if val_loader is not None: best = max(best, va_m)
        st = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "ema": ema.state_dict() if ema is not None else None, "best": best, "hist": hist, "rng": rng_state()}
        torch.save(st, state_file + ".tmp"); os.replace(state_file + ".tmp", state_file)   # never half-written
        if on_epoch is not None: on_epoch(pd.DataFrame(hist))
    if ema is not None: model.load_state_dict(ema.module.state_dict())
    torch.save(model.state_dict(), ckpt + ".tmp")
    os.replace(ckpt + ".tmp", ckpt)
    if os.path.exists(state_file): os.remove(state_file)
    return model, pd.DataFrame(hist)


def train_full_cut(run_dir, cfg, acfg, _orig=predict_test.train_full):
    """predict_test.train_full + the true epoch count in full/info.json (train_full writes the length of the run's
    lr plan there, which --retrain-epochs may have cut)."""
    out = _orig(run_dir, cfg, acfg)
    info_file = os.path.join(out, "info.json")
    if os.path.exists(info_file):
        with open(info_file) as f: info = json.load(f)
        info["epochs"] = len(pd.read_csv(os.path.join(out, "history.csv")))
        info["lr_plan_epochs"] = len(pd.read_csv(os.path.join(run_dir, "history.csv")))
        with open(info_file, "w") as f: json.dump(info, f, indent=2, default=str)
    return out


def load_ft_config(run_dir):
    """(FTConfig, FTAugConfig) of a fine-tune run folder's config.json (machine fields: this machine's defaults)."""
    with open(os.path.join(run_dir, "config.json")) as f: c = json.load(f)
    return from_saved(FTConfig, c["config"]), from_saved(FTAugConfig, c["aug_config"])


# wiring: Python looks a module-level name up when the function runs, so setting these attributes makes
# train_once / train_full / load_model build the backbone, train with fit_resumable, and load_run rebuild FTConfig
# (it would drop the backbone field otherwise). Only inside this process: train_classifier.py / predict_test.py run alone are unchanged.
train_classifier.GalaxyCNN = build_backbone      # train_once: model = GalaxyCNN(cfg)
predict_test.GalaxyCNN = build_backbone          # train_full (retrain on all), load_model (submission)
predict_test.Config = FTConfig                   # load_run: the run's settings from run.json
train_classifier.git_info = predict_test.git_info = safe_git_info
train_classifier.fit = predict_test.fit = fit_resumable   # train_once / train_full: resumable training
predict_test.train_full = train_full_cut         # predict_run: + the true epoch count in full/info.json


def main(argv=None):
    parser = argparse.ArgumentParser(description="fine-tune a pretrained timm backbone on the 70/20/10 split "
                                                 "(every FTConfig / FTAugConfig field is a flag)")
    parser.add_argument("--tag", default="", help="short name appended to the run folder")
    parser.add_argument("--full", action="store_true", help="after training: retrain on all the cleaned train set "
                        "+ test submission (<run>/full/submission.csv)")
    parser.add_argument("--predict", metavar="RUN_DIR", help="no training: full retrain + submission of a finished "
                        "fine-tune run")
    parser.add_argument("--split-model", action="store_true", help="with --predict: no retrain, the run's own 70%% "
                        "model -> <run>/submission.csv (LB probe)")
    parser.add_argument("--resume", metavar="RUN_DIR", help="continue the unfinished training in RUN_DIR from its "
                        "last finished epoch; settings from its config.json (other flags ignored)")
    parser.add_argument("--retrain-epochs", type=int, metavar="N", help="retrain on all (--full / --predict): replay "
                        "only the first N epochs of the run's lr plan (default: all); a retrain already past N ends")
    add_flags(parser, FTConfig()); add_flags(parser, FTAugConfig())
    args = parser.parse_args(argv)
    global RETRAIN_EPOCHS
    RETRAIN_EPOCHS = args.retrain_epochs
    cfg, acfg = build(FTConfig, args), build(FTAugConfig, args)
    if args.predict:                     # the run's own settings come from its run.json
        return predict_test.predict_run(args.predict, cfg.device, split_model=args.split_model)
    if args.resume:                      # same folder, same settings (train_once checks config.json)
        cfg, acfg = load_ft_config(args.resume)
    check_norm(cfg, acfg)
    print(f"backbone {cfg.backbone} (pretrained: {cfg.pretrained}), lr {cfg.lr}, {cfg.scheduler} {cfg.epochs} epochs, "
          f"batch {cfg.batch_size}, grad checkpointing {cfg.grad_checkpointing}, device {cfg.device}")
    run_dir, _ = train_classifier.train_once(cfg, acfg, args.tag, run_dir=args.resume)
    if args.full:
        predict_test.predict_run(run_dir, cfg.device)
    return run_dir


if __name__ == "__main__":
    main()
