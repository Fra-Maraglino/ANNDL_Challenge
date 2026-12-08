# this file fine-tunes a PRETRAINED backbone (any timm model) in the SAME pipeline as the custom CNN: same cleaned
# data + ungain, same 70/20/10 split (val comparable with run0), augmentation, warmup, EMA, TTA, run folder,
# checkpoint selection by validation metric, full retrain on all + submission. Only the model and fine-tune defaults change.
# Written for the PBS cluster (L4 GPUs, 23 GB); runs anywhere.
# Pipeline functions are reused by injecting this model, config, and resumable fit into train_classifier/predict_test.
# usage:  python scripts/finetune.py [--tag name] [--<any FTConfig / FTAugConfig field> value ...] [--full]
#   e.g.  python scripts/finetune.py --tag dinov3_b --full          train on 70%, then retrain on all + submission
#         python scripts/finetune.py --tag dinov3_s --backbone vit_small_patch16_dinov3.lvd1689m
#         python scripts/finetune.py --tag dino_pair --backbone convnext_tiny.dinov3_lvd1689m --pair_aux_weight 0.1
#         python scripts/finetune.py --tag dino_class0 --class0_aux_weight 0.05
#         python scripts/finetune.py --tag dino_c0_hard --class0_aux_weight 0.15 --class0_hard_neg_weight 0.1
#         python scripts/class0_fusion.py runs/<fold0> ... runs/<fold4> --output runs/<target>/class0_fusion.json
#         python scripts/finetune.py --tag dino_faststop --early_stopping_patience 12
#         python scripts/finetune.py --predict runs/<run>            full retrain + submission of a finished run
#         python scripts/finetune.py --predict runs/<student>  a finished run's config + "distill": runs/teachers/T1.csv
#                                    (+ soft targets on the test images: README, distillation)
#         python scripts/finetune.py --predict runs/<run> --split-model   csv from the run's 70% model (LB probe)
#         python scripts/finetune.py --resume runs/<run> [--full]    continue a training stopped mid-way (walltime)
#         python scripts/finetune.py --predict runs/<run> --retrain-epochs 70   retrain on all replays only the first
#                                    70 epochs of the run's lr plan (default: all; also with --full / --resume)
#         python scripts/predict_test.py runs/<run> --holdout        the end check works as is (reads run.json only)
# output: the same files as train_classifier.py (runs/<time>_<tag>/) and predict_test.py (<run>/full/)
# backbones: any timm name, "<architecture>.<pretrained tag>" (timm.list_pretrained("convnext*")). The weights are
#   downloaded once into $HF_HOME (default ~/.cache/huggingface: on the cluster point it to /work). Convnets take
#   256x256 as is; fixed-size models (ViTs) are built with img_size=256 (timm interpolates learned position
#   embeddings; DINOv3 ViTs use RoPE, nothing to interpolate).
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
from classifier_model import (CLASS0_HARD_NEGATIVE_CLASSES, Config, class_weights, ema_avg, from_saved,
                              make_optimizer, make_scheduler, masked_class_subset_loss, masked_pair_loss,
                              one_vs_rest_loss, run_epoch)
from train_classifier import add_flags, build


# helpers
@dataclass
class FTConfig(Config):
    """Config + the backbone; the fields redefined here are fine-tuning defaults (Config's are for the CNN from
    scratch). Warm up, reduce lr when validation loss plateaus, and select weights by the configured validation
    metric (accuracy, loss, or weighted F1). Optional 6-vs-7 and class-0-vs-rest objectives train auxiliary heads
    only; the standard inference remains 10-class, with an optional OOF-calibrated class-0 fusion. The optional
    hard-negative head distinguishes class 0 from 2/4/5/7. Early stopping uses the selection metric after warmup.
    channels / pool are CNN-only: ignored by the backbone."""
    backbone: str = "convnext_base.dinov3_lvd1689m"  # timm name: DINOv3 ConvNeXt-B (self-supervised; beat EUPE
                                         # and ViT-B here). Takes 256x256 as is. Weights: DINOv3 license, not gated
    pretrained: bool = True              # False: same architecture from random weights (sanity check only)
    drop_path: float = 0.1               # stochastic depth (timm drop_path_rate); Config.dropout = dropout before the head
    lr: float = 1e-5                     # lr of the head (= of every layer with layer_decay 1); history.csv "lr", the
                                         # warmup, the plateau cuts and the full-retrain replay all use this one, each
                                         # layer gets it x its lr_scale. The warmup matters here: the new head starts
                                         # random, small steps first keep its early gradients from wrecking the
                                         # pretrained weights
    layer_decay: float = 1.0             # layer-wise lr decay (standard ViT fine-tuning, BEiT/MAE): head x1, the block
                                         # below x layer_decay, the one below x layer_decay^2, ... patch embedding last
                                         # (ViT-B, 0.75: top block x0.75, bottom x0.03, patch embedding x0.024): the
                                         # generic low layers move least. 1 = one lr for all (dinov3_b, dinov3_b_dedup)
    weight_decay: float = 0.05           # ConvNeXt fine-tuning recipe (Config: 1e-2 for the CNN)
    grad_checkpointing: bool = False     # recompute each block's activations in the backward pass instead of storing
                                         # them: far less GPU memory, ~30% more time, SAME results (checked: equal
                                         # outputs and gradients, drop_path included). For a shared / small GPU
    num_workers: int = 6                 # images are in memory: workers only index + collate
    plateau_patience: int = 5
    plateau_factor: float = 0.3          # default
    plateau_threshold: float = 0.001     # default
    min_lr_factor: float = 5e-4          # default
    epochs: int = 100
    batch_size: int = 16                 # use power of 2 for full GPU warp usage [2, 4, 8, 16, 32, 64, 128, ...]
    selection_metric: str = "f1"    # validation metric: accuracy, loss, or f1 (weighted)
    pair_aux_weight: float = 0.30      # training-only 6-vs-7 objective; 0 preserves standard 10-class training
    class0_aux_weight: float = 0.25    # training-only class-0-vs-rest objective; 0 preserves standard training
    class0_hard_neg_weight: float = 0.0  # training-only class 0 vs 2/4/5/7 objective
    main_pair_weight: float = 0.0      # extra CE on the MAIN head's own logits of each pair below, on the images of that
                                       # pair only: a penalty for confusing a with b (no extra head; training only)
    main_pairs: str = "6-7,0-7"        # pairs a-b, comma-separated
    early_stopping_patience: int = 15
    early_stopping_min_delta: float = 0.001
    class_weighting: str = "none"        # weighted F1 favours the big classes: none beat sqrt on the LB (+0.021, CNN)
    class7_scale: float = 0.5            # the run's submission.csv: prob_7 x 0.5 (class 7 is over-predicted on test only:
                                         # 16-17% vs 14.8% in train). submission_probs.csv stays raw; the files we
                                         # submit come from make_ens.py (all-class prior match)


@dataclass
class FTAugConfig(AugConfig):
    """AugConfig with the normalization the pretrained weights were trained with (checked in check_norm)."""
    mean: tuple = (0.485, 0.456, 0.406)  # ImageNet
    std: tuple = (0.229, 0.224, 0.225)


class PairAuxiliaryModel(nn.Module):
    """Shared timm backbone with optional auxiliary heads; default inference returns the 10-class logits."""

    def __init__(self, backbone, pair_enabled=True, class0_enabled=False, class0_hard_neg_enabled=False):
        super().__init__()
        self.backbone = backbone
        self.pair_head = nn.Linear(backbone.num_features, 2) if pair_enabled else None
        self.class0_head = nn.Linear(backbone.num_features, 2) if class0_enabled else None
        self.class0_hard_neg_head = (
            nn.Linear(backbone.num_features, len(CLASS0_HARD_NEGATIVE_CLASSES))
            if class0_hard_neg_enabled else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_with_aux(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        features = self.backbone.forward_features(x)
        logits = self.backbone.forward_head(features)
        embedding = self.backbone.forward_head(features, pre_logits=True)
        pair_logits = self.pair_head(embedding) if self.pair_head is not None else None
        class0_logits = self.class0_head(embedding) if self.class0_head is not None else None
        class0_hard_neg_logits = (
            self.class0_hard_neg_head(embedding) if self.class0_hard_neg_head is not None else None
        )
        return logits, pair_logits, class0_logits, class0_hard_neg_logits


def build_backbone(cfg: FTConfig):
    """timm backbone with a new cfg.num_classes head (random), pretrained weights everywhere else."""
    check_ft_config(cfg)
    kw = dict(pretrained=cfg.pretrained, num_classes=cfg.num_classes, drop_rate=cfg.dropout,
              drop_path_rate=cfg.drop_path)
    try:
        model = timm.create_model(cfg.backbone, img_size=NATIVE, **kw)  # fixed-size models (ViTs): 256, not 224
    except TypeError:                                                   # convnets have no img_size: any size works
        model = timm.create_model(cfg.backbone, **kw)
    model.set_grad_checkpointing(cfg.grad_checkpointing)
    if cfg.pair_aux_weight > 0 or cfg.class0_aux_weight > 0 or cfg.class0_hard_neg_weight > 0:
        return PairAuxiliaryModel(
            model, pair_enabled=cfg.pair_aux_weight > 0, class0_enabled=cfg.class0_aux_weight > 0,
            class0_hard_neg_enabled=cfg.class0_hard_neg_weight > 0)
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
    backbone = model.backbone if isinstance(model, PairAuxiliaryModel) else model
    groups = param_groups_layer_decay(backbone, weight_decay=cfg.weight_decay, layer_decay=cfg.layer_decay)
    if isinstance(model, PairAuxiliaryModel):
        head_params = [
            param
            for head in (model.pair_head, model.class0_head, model.class0_hard_neg_head)
            if head is not None
            for param in head.parameters()
        ]
        groups.extend([
            {"params": [p for p in head_params if p.ndim > 1],
             "weight_decay": cfg.weight_decay, "lr_scale": 1.0},
            {"params": [p for p in head_params if p.ndim <= 1],
             "weight_decay": 0.0, "lr_scale": 1.0},
        ])
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    for g in opt.param_groups: g["lr"] = cfg.lr * g["lr_scale"]
    return opt


def lr_scale(group):
    """lr multiplier of a parameter group (layer-wise lr decay; 1 without it)."""
    return group.get("lr_scale", 1.0)


def selection_key(loss, f1, accuracy, metric):
    """Comparable key for checkpoint selection; secondary metric only breaks exact ties."""
    if metric == "accuracy":
        return accuracy, -loss
    if metric == "loss":
        return -loss, f1
    if metric == "f1":
        return f1, -loss
    raise ValueError(f"unsupported selection_metric {metric!r}; choose accuracy, loss, or f1")


def early_stopping_value(loss, f1, accuracy, metric):
    return {"loss": loss, "f1": f1, "accuracy": accuracy}[metric]


def early_stopping_improved(value, best, metric, min_delta):
    if best is None:
        return True
    if metric == "loss":
        return value < best - min_delta
    return value > best + min_delta


AUX_WEIGHTS = ("pair_aux_weight", "class0_aux_weight", "class0_hard_neg_weight")   # one per auxiliary head


def check_ft_config(cfg):
    """Fail early (before any data is loaded) on settings that cannot work."""
    for name in AUX_WEIGHTS:
        if not np.isfinite(getattr(cfg, name)) or getattr(cfg, name) < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if cfg.pair_aux_weight > 0 and cfg.num_classes <= 7:
        raise ValueError("the 6-vs-7 auxiliary objective requires at least 8 classes")
    if cfg.class0_hard_neg_weight > 0 and cfg.num_classes <= max(CLASS0_HARD_NEGATIVE_CLASSES):
        raise ValueError(f"the class-0 hard-negative objective requires classes {CLASS0_HARD_NEGATIVE_CLASSES}")
    if cfg.early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be at least 1")
    if not np.isfinite(cfg.early_stopping_min_delta) or cfg.early_stopping_min_delta < 0:
        raise ValueError("early_stopping_min_delta must be finite and non-negative")
    selection_key(0.0, 0.0, 0.0, cfg.selection_metric)             # raises on an unknown metric


def make_losses(cfg, model, train_labels):
    """-> (loss_fn, train_loss_fn, aux_terms), all with the class weights of the labelled train images.
    loss_fn: cross-entropy + label smoothing: the val loss (the plateau schedule reads it).
    train_loss_fn: loss_fn + the main-head pair penalty (main_pair_weight > 0), split for distillation (distill):
      labelled rows -> the loss above, teacher rows -> soft cross-entropy on the teacher's probs (no class weights,
      no smoothing), each part x its share of the batch (= a per-image mean), the teacher part x distill_weight.
    aux_terms: (weight, index in model.forward_with_aux's output, term) per auxiliary head (run_epoch)."""
    for name, classes in zip(AUX_WEIGHTS, [(6, 7), (0,), CLASS0_HARD_NEGATIVE_CLASSES]):
        if getattr(cfg, name) > 0 and not np.isin(classes, train_labels).all():
            raise ValueError(f"{name} > 0 needs training images of the classes {classes}")
    w = class_weights(train_labels, cfg.num_classes, cfg.class_weighting).to(cfg.device)
    ce = lambda weight: nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    loss_fn = train_loss_fn = ce(w)

    if cfg.main_pair_weight > 0:                  # extra CE on the main head's logits of a and b, on their images
        pairs = [tuple(int(c) for c in p.split("-")) for p in cfg.main_pairs.split(",")]

        def train_loss_fn(logits, y):
            loss = loss_fn(logits, y)
            for a, b in pairs:
                m = (y == a) | (y == b)
                if m.any():
                    loss = loss + cfg.main_pair_weight * nn.functional.cross_entropy(
                        logits[m][:, [a, b]], (y[m] == b).long(), weight=w[[a, b]],
                        label_smoothing=cfg.label_smoothing)
            return loss

    if cfg.distill:
        hard_loss_fn = train_loss_fn

        def train_loss_fn(logits, y, soft=None):
            if soft is None:
                return hard_loss_fn(logits, y)
            lab = soft[:, 0].isnan()                  # labelled rows: no teacher probs (NaN)
            loss = logits.new_zeros(())
            if lab.any():
                loss = loss + hard_loss_fn(logits[lab], y[lab]) * lab.float().mean()
            if not lab.all():
                soft_ce = -(soft[~lab] * logits[~lab].log_softmax(1)).sum(1).mean()
                loss = loss + cfg.distill_weight * (~lab).float().mean() * soft_ce
            return loss

    aux_terms = []
    if cfg.pair_aux_weight > 0:                   # 6 vs 7, on the images of those two classes
        pair_fn = ce(w[[6, 7]])
        aux_terms.append((cfg.pair_aux_weight, 1, lambda lg, y: masked_pair_loss(lg, y, pair_fn)))
    if cfg.class0_aux_weight > 0:                 # class 0 vs the rest, every image
        class0_fn = ce(class_weights((train_labels == 0).astype(np.int64), 2, cfg.class_weighting).to(cfg.device))
        aux_terms.append((cfg.class0_aux_weight, 2, lambda lg, y: one_vs_rest_loss(lg, y, 0, class0_fn)))
    if cfg.class0_hard_neg_weight > 0:            # class 0 vs 2 / 4 / 5 / 7, on the images of those classes
        classes = np.asarray(CLASS0_HARD_NEGATIVE_CLASSES)
        local = np.searchsorted(classes, train_labels[np.isin(train_labels, classes)])
        hard_fn = ce(class_weights(local, len(classes), cfg.class_weighting).to(cfg.device))
        aux_terms.append((cfg.class0_hard_neg_weight, 3,
                          lambda lg, y: masked_class_subset_loss(lg, y, CLASS0_HARD_NEGATIVE_CLASSES, hard_fn)))
    heads = {1: "pair_head", 2: "class0_head", 3: "class0_hard_neg_head"}
    missing = [heads[i] for _, i, _ in aux_terms if getattr(model, heads[i], None) is None]
    if missing:
        raise TypeError(f"the model lacks {missing}: build it with build_backbone(cfg)")
    return loss_fn, train_loss_fn, aux_terms


def fit_resumable(model, train_loader, val_loader, cfg, gpu_aug=None, ckpt="model.pt", on_epoch=None, lr_plan=None):
    """Resumable fine-tuning: plateau scheduling follows validation loss and split-model weights use the configured
    selection metric. Early stopping is independent of the LR scheduler, starts after warmup, and is only enabled
    with validation (not for full retraining, which replays the split-model LR plan). After every epoch the training
    state (weights, EMA, optimizer, scheduler, history, best checkpoint, early-stopping counter, random generators)
    goes to <ckpt>.state; if it exists at the start, training continues after its last epoch, as if never stopped
    (same shuffles and augmentations).
    The state file is deleted once the final weights (ckpt) are written.
    lr_plan + RETRAIN_EPOCHS: only the first RETRAIN_EPOCHS epochs are replayed (the same lrs, so a retrain started
    with the whole plan continues identically); a resume already past them ends at once with the epochs it has."""
    if lr_plan is not None and RETRAIN_EPOCHS is not None and RETRAIN_EPOCHS < len(lr_plan):
        tqdm.write(f"lr plan cut to its first {RETRAIN_EPOCHS} of {len(lr_plan)} epochs (--retrain-epochs)")
        lr_plan = lr_plan[:RETRAIN_EPOCHS]
    check_ft_config(cfg)
    train_labels = np.asarray(train_loader.dataset.labels)
    soft = train_loader.dataset.soft                # distillation: class weights / checks on the labelled rows only
    if soft is not None:
        train_labels = train_labels[torch.isnan(soft[:, 0]).numpy()]
    model.to(cfg.device)
    loss_fn, train_loss_fn, aux_terms = make_losses(cfg, model, train_labels)
    opt = make_ft_optimizer(model, cfg)
    base_lr = lambda: opt.param_groups[0]["lr"] / lr_scale(opt.param_groups[0])   # = cfg.lr's role (head lr)
    plateau = cfg.scheduler == "plateau"
    if plateau:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, "min", factor=cfg.plateau_factor, threshold=cfg.plateau_threshold,
            patience=cfg.plateau_patience, threshold_mode="abs")
    else:
        sched = make_scheduler(opt, cfg)
    ema = AveragedModel(model, multi_avg_fn=ema_avg(cfg.ema), use_buffers=True) if cfg.ema > 0 else None
    scored = model if ema is None else ema.module   # the weights that will be kept
    assert val_loader is not None or lr_plan is not None or not plateau, "plateau needs val (or an lr_plan to replay)"
    best_key, best_epoch, best_file = (float("-inf"), float("-inf")), 0, None
    early_best, early_bad_epochs = None, 0
    hist, start = [], 0
    n_epochs = cfg.epochs if lr_plan is None else len(lr_plan)
    state_file = ckpt + ".state"
    if os.path.exists(state_file):                  # resume
        st = torch.load(state_file, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        if ema is not None: ema.load_state_dict(st["ema"])
        old_metric = st.get("selection_metric", "accuracy")
        if old_metric != cfg.selection_metric:
            raise ValueError(f"cannot resume a run selected by {old_metric!r} with {cfg.selection_metric!r}; "
                             "use the original metric or start a new run")
        best_key = tuple(st.get("best_key", (st.get("best_accuracy", -1.0), -st.get("best_val_loss", float("inf")))))
        best_epoch, best_file, hist = st["best_epoch"], st["best_file"], st["hist"]
        early_best = st.get("early_best")
        early_bad_epochs = st.get("early_bad_epochs", 0)
        start = len(hist)
        if val_loader is not None and lr_plan is None and (best_file is None or not os.path.exists(best_file)):
            raise FileNotFoundError(f"best validation-{cfg.selection_metric} checkpoint is missing: {best_file}")
        set_rng_state(st["rng"])
        tqdm.write(f"resumed from {state_file}: {start} epochs done"
                   + (f" (>= the {n_epochs} planned: final weights now)" if start >= n_epochs else ""))
    for ep in range(start, n_epochs):
        if val_loader is not None and lr_plan is None and early_bad_epochs >= cfg.early_stopping_patience:
            tqdm.write(f"early stopping before epoch {ep + 1}: no {cfg.selection_metric} improvement "
                       f"for {early_bad_epochs} epochs")
            break
        if lr_plan is None and plateau and base_lr() < cfg.lr * cfg.min_lr_factor:
            tqdm.write(f"stopping before epoch {ep + 1}: learning rate reached the configured minimum")
            break                               # the last plateau is over (fit checks it at the end of the epoch)
        if lr_plan is not None:                     # replay: the scheduler is not used
            for g in opt.param_groups: g["lr"] = float(lr_plan[ep]) * lr_scale(g)
        elif plateau and ep < cfg.warmup_epochs:    # warmup by hand: ReduceLROnPlateau only lowers the lr
            for g in opt.param_groups: g["lr"] = cfg.lr * (ep + 1) / cfg.warmup_epochs * lr_scale(g)
        tag = f"ep {ep + 1}/{n_epochs}"
        tr_loss, tr_m, _, _ = run_epoch(model, train_loader, train_loss_fn, cfg.device, opt, gpu_aug, cfg.amp,
                                        f"{tag} train", ema, aux_terms)
        lr = base_lr()                          # lr used in this epoch (the head's: the plan the replay scales back)
        row, msg = dict(epoch=ep + 1, train_loss=tr_loss, train_f1=tr_m), f"ep {ep + 1:3d}  train loss/F1 {tr_loss:.3f}/{tr_m:.3f}"
        is_best = False
        previous_best_file = best_file
        if val_loader is not None:
            va_loss, va_m, va_c, va_acc = run_epoch(scored, val_loader, loss_fn, cfg.device, None, gpu_aug,
                                                     cfg.amp, f"{tag} val")
            row |= dict(val_loss=va_loss, val_f1=va_m, val_accuracy=va_acc)
            msg += f"  val loss/F1/acc {va_loss:.3f}/{va_m:.3f}/{va_acc:.3f}"
            current_key = selection_key(va_loss, va_m, va_acc, cfg.selection_metric)
            if lr_plan is None and current_key > best_key:
                best_key, best_epoch = current_key, ep + 1
                best_file = f"{ckpt}.best-{best_epoch}.pt"
                torch.save(scored.state_dict(), best_file + ".tmp")
                os.replace(best_file + ".tmp", best_file)
                is_best = True
            if lr_plan is None and ep >= cfg.warmup_epochs:
                monitor = early_stopping_value(va_loss, va_m, va_acc, cfg.selection_metric)
                if early_stopping_improved(
                    monitor, early_best, cfg.selection_metric, cfg.early_stopping_min_delta
                ):
                    early_best, early_bad_epochs = monitor, 0
                else:
                    early_bad_epochs += 1
                row["early_stopping_bad_epochs"] = early_bad_epochs
        if lr_plan is None:
            if not plateau: sched.step()
            elif ep >= cfg.warmup_epochs: sched.step(va_loss)
        hist.append(row | dict(lr=lr) | ({f"val_f1_c{c}": float(f) for c, f in enumerate(va_c)}
                                         if val_loader is not None else {}))
        tqdm.write(msg + f"  lr {lr:.1e}" + (f"  *best val {cfg.selection_metric}" if is_best else ""))
        st = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "ema": ema.state_dict() if ema is not None else None,
              "selection_metric": cfg.selection_metric, "best_key": best_key, "best_epoch": best_epoch,
              "best_file": best_file, "hist": hist, "rng": rng_state(),
              "early_best": early_best, "early_bad_epochs": early_bad_epochs}
        torch.save(st, state_file + ".tmp"); os.replace(state_file + ".tmp", state_file)   # never half-written
        if previous_best_file is not None and previous_best_file != best_file and os.path.exists(previous_best_file):
            os.remove(previous_best_file)
        if on_epoch is not None: on_epoch(pd.DataFrame(hist))
        if val_loader is not None and lr_plan is None and early_bad_epochs >= cfg.early_stopping_patience:
            tqdm.write(f"early stopping after epoch {ep + 1}: no {cfg.selection_metric} improvement "
                       f"for {early_bad_epochs} epochs")
            break
    if val_loader is not None and lr_plan is None:
        if best_file is None or not os.path.exists(best_file):
            raise FileNotFoundError(f"training ended without a best validation-{cfg.selection_metric} checkpoint")
        model.load_state_dict(torch.load(best_file, map_location=cfg.device))
    elif ema is not None:
        model.load_state_dict(ema.module.state_dict())
    torch.save(model.state_dict(), ckpt + ".tmp")
    os.replace(ckpt + ".tmp", ckpt)
    if os.path.exists(state_file): os.remove(state_file)
    if best_file is not None and os.path.exists(best_file): os.remove(best_file)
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
    check_ft_config(cfg)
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
