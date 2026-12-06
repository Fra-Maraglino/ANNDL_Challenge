# this file contains the config, the model (a pretrained timm backbone), the training loop, data loading, prediction
# and the test submission; shared by finetune.py (training) and predict_test.py (retrain on all + submission)
# data: dataset_processed/ (written by clean_dataset.ipynb + copy_clean.py); augmentation: augmentation.py
# quick check:  python scripts/classifier_model.py   (split sizes, disjointness, one batch, model size)

# import
import json
import math
import os
import platform
import random
import subprocess
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from timm.optim import param_groups_layer_decay
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision.io import read_image
from tqdm import tqdm

from augmentation import NATIVE, AugConfig, GalaxyAugment
from sabotage import noise_level

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (scripts/ is one level down)
TEST_NOISE_P50 = 0.0174   # median sabotage.noise_level of the test set (findings §2c): test is cleaner than train
SAMPLE_SUB = os.path.join(ROOT, "dataset_original", "sample_submission.csv")
MACHINE = {"device", "data_dir", "test_dir", "num_workers"}   # settings that do not change the results


# helpers
@dataclass
class Config:
    """Defaults = the best recipe so far (convnext_b_eupe, LB 0.853; docs/experiments.txt, docs/hyperparameters.md),
    except warmup_epochs 3 (convnext_b_eupe: 1; user 2026-12-06).
    Schedule: warmup, then plateau (lr x plateau_factor when val F1 / val loss stalls, stop after the last cut), cap epochs."""
    data_dir: str = os.path.join(ROOT, "dataset_processed")    # cleaned train set: labels.csv + train/
    test_dir: str = os.path.join(ROOT, "dataset_original", "test")  # read-only
    num_classes: int = 10
    # model
    backbone: str = "convnext_base.eupe_lvd1689m"  # timm name "<architecture>.<pretrained tag>": Meta EUPE ConvNeXt-B
                                         # (87.6M). Convnets take 256x256 as is; ViTs are built with img_size=256.
                                         # Weights downloaded once into $HF_HOME (default ~/.cache/huggingface)
    dropout: float = 0.2                 # dropout before the new linear head (timm drop_rate)
    drop_path: float = 0.2               # stochastic depth (timm drop_path_rate)
    # optimization
    batch_size: int = 64                 # ConvNeXt-B peaks at ~5.5 GB (8 GB laptop); 128 does not fit
    lr: float = 3e-4                     # lr of the head; every layer gets lr x its layer-decay scale. history.csv "lr",
                                         # the warmup, the plateau cuts and the retrain replay all use this one
    layer_decay: float = 0.9             # layer-wise lr decay: head x1, each layer below x layer_decay once more
                                         # (timm groups: ConvNeXt-B 38 -> bottom x0.02, ViT-B 14). 1 = one lr for all
    weight_decay: float = 0.05           # AdamW, >=2-d weights only (not biases / norms)
    epochs: int = 150                    # upper bound; the plateau stops earlier (runs: 49-78 epochs)
    warmup_epochs: int = 3               # per epoch: epoch e at lr x e / warmup_epochs, so 1 = full lr from the start
    scheduler: str = "plateau"           # "plateau": lr x plateau_factor when val F1 has not beaten its best by more
                                         #   than plateau_threshold for more than plateau_patience epochs; stop once
                                         #   lr < lr * min_lr_factor.   "cosine": to ~0 at epoch `epochs`
    plateau_patience: int = 8
    plateau_factor: float = 0.3
    plateau_threshold: float = 1e-3      # absolute val F1 gain (or val loss drop) that counts as progress (one val
                                         # image ~ 0.002 F1)
    plateau_metric: str = "val_f1"       # what the plateau watches: "val_f1" (noisy, +-0.004 per epoch) or "val_loss"
                                         # (smooth; turns first: cos100's val loss rose from epoch 22, val F1 stayed flat)
    min_lr_factor: float = 0.03          # stop after the 3rd plateau cut (0.3^3 < 0.03)
    ema: float = 0.998                   # EMA of the weights, warmed up as min(ema, (1+t)/(10+t)) at step t (ema_avg):
                                         # at our run lengths the window is ~3-7 epochs; 0 = off
    label_smoothing: float = 0.1         # labels are noisy (2v3, 5v6 conflicts in the duplicate buckets)
    class_weighting: str = "none"        # "none" | "sqrt" | "inverse"; none won (CNN LB +0.021, ViT val +0.008)
    grad_checkpointing: bool = True      # recompute activations in the backward pass: far less GPU memory, ~30% more
                                         # time, SAME results. ConvNeXt-B at 256 keeps 38 MB/image with it, 456 without
                                         # (230 with amp): batch 64 needs ~30 GB (~16 GB) without -> on for 8-12 GB GPUs
    tta: bool = True                     # predict(): average softmax over the 8 rot90/flips (training/val curves: off)
    amp: bool = True                     # bfloat16 autocast in the TRAINING steps only (user 2026-12-06: faster, half the
                                         # activations); val, holdout, test and TTA predictions stay fp32. Older runs: off
    pseudo: str = ""                     # csv (id,label) of pseudo-labelled TEST images (pseudo_review.ipynb section 6):
                                         # added to the training images only, never to val / holdout; "" = none. A run
                                         # keeps its own copy (<run>/pseudo_labels.csv), which its retrain on all uses
    # split
    val_frac: float = 0.2                # 70/20/10 split of the processed set: train / val / holdout
    holdout_frac: float = 0.1            # local test: scored once per run, never printed, never used for a choice
    split_seed: int = 0                  # fixed apart from seed, so every run sees the same split
    seed: int = 72
    # machine (not saved in config.json: they do not change the results)
    num_workers: int = field(default_factory=lambda: 0 if os.name == "nt" else 4)   # images are in memory: workers
                                         # only index + collate; Windows: 0 (spawned workers re-import everything)
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


# fields added after runs were saved -> the value those older runs were trained with (NOT today's default)
LEGACY = {"layer_decay": 1.0}            # dinov3_b (2026-12-03) predates layer decay: one lr for all


def from_dict(cls, d):
    """Config/AugConfig from a dict (flags or config.json): lists back to tuples, unknown keys rejected."""
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def from_saved(cls, d):
    """Config/AugConfig of a SAVED run: fields it predates get their LEGACY value; fields removed since (CNN-only
    channels / pool, CV fold / n_folds, pretrained, mixup; 2026-12-06 ungain + gain_balance: ~3 sabotaged images
    left after the dedup, so older runs' retrains differ only there) are dropped."""
    known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
    return from_dict(cls, {**{k: v for k, v in LEGACY.items() if k in cls.__dataclass_fields__}, **known})


def load_config(run_dir):
    """(Config, AugConfig) of a run folder's config.json (machine fields: this machine's defaults)."""
    with open(os.path.join(run_dir, "config.json")) as f: c = json.load(f)
    return from_saved(Config, c["config"]), from_saved(AugConfig, c["aug_config"])


def git_info():
    """Commit + dirty flag; None without git (a cluster node)."""
    try:
        run = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except FileNotFoundError:
        return {"commit": None, "dirty": None}


def env_info(device):
    return {"python": platform.python_version(), "torch": torch.__version__, "device": device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "host": platform.node()}


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_images(ids, folder):
    """Stack PNGs into one in-memory (N,3,H,W) uint8 tensor."""
    return torch.stack([read_image(os.path.join(folder, f"{i}.png"))[:3] for i in ids])


def split(df, val_frac, holdout_frac, seed):
    """Stratified (per-class) split -> (train_df, val_df, holdout_df). The holdout (holdout_frac of the whole set)
    depends only on seed, so it is the same for every run. Not grouped: no near-duplicates left in dataset_processed."""
    hold = df.groupby("label").sample(frac=holdout_frac, random_state=seed)
    rest = df.drop(hold.index)
    val = rest.groupby("label").sample(frac=val_frac / (1 - holdout_frac), random_state=seed)
    return tuple(d.reset_index(drop=True) for d in (rest.drop(val.index), val, hold))


# model
def build_backbone(cfg: Config, pretrained=True):
    """timm backbone with a new cfg.num_classes head (random), pretrained weights everywhere else.
    pretrained=False: architecture only, no download (the weights then come from a model.pt)."""
    kw = dict(pretrained=pretrained, num_classes=cfg.num_classes, drop_rate=cfg.dropout,
              drop_path_rate=cfg.drop_path)
    try:
        model = timm.create_model(cfg.backbone, img_size=NATIVE, **kw)  # fixed-size models (ViTs): 256, not 224
    except TypeError:                                                   # convnets have no img_size: any size works
        model = timm.create_model(cfg.backbone, **kw)
    model.set_grad_checkpointing(cfg.grad_checkpointing)
    return model


def check_norm(cfg: Config, acfg: AugConfig):
    """Warn if the normalization differs from the backbone's pretraining (e.g. CLIP-style models use 0.5 / 0.5)."""
    pc = timm.models.get_pretrained_cfg(cfg.backbone)
    assert pc is not None, f"unknown timm model {cfg.backbone!r} (see timm.list_pretrained())"
    if (tuple(pc.mean), tuple(pc.std)) != (tuple(acfg.mean), tuple(acfg.std)):
        print(f"WARNING: {cfg.backbone} was pretrained with mean {pc.mean} std {pc.std}, the run uses "
              f"{acfg.mean} / {acfg.std} (pass --mean ... --std ... to match)")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# metrics
def class_weights(labels, num_classes, mode):
    """Per-class loss weights from train label counts, scaled so the mean weight per sample is 1."""
    counts = torch.bincount(torch.tensor(np.asarray(labels)), minlength=num_classes).float()
    w = {"inverse": 1 / counts, "sqrt": counts.rsqrt(), "none": torch.ones(num_classes)}[mode]
    return w * counts.sum() / (w * counts).sum()


def f1_scores(y, pred, num_classes):
    """(weighted F1, per-class F1, confusion matrix rows=true cols=pred).
    Weighted F1 = the Kaggle metric: per-class F1 averaged with weights n_c / N (n_c = true count of class c)."""
    cm = np.bincount(y * num_classes + pred, minlength=num_classes ** 2).reshape(num_classes, num_classes)
    f1 = 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return float((f1 * cm.sum(1)).sum() / cm.sum()), f1, cm


def evaluate(y, probs, num_classes):
    """Scores of predicted probabilities, as saved in run.json."""
    weighted, f1, cm = f1_scores(y, probs.argmax(1), num_classes)
    return {"weighted_f1": weighted, "per_class_f1": f1.round(4).tolist(), "confusion_matrix": cm.tolist()}


def test_like(dataset, device):
    """Mask of the labelled images closest to the test set: less noisy than half of test (train noise lies inside
    test's range, but test has far more clean images). ~19% of val."""
    nz = torch.cat([noise_level(x.to(device).float() / 255).cpu() for x in dataset.images.split(256)]).numpy()
    return nz <= TEST_NOISE_P50


def prob_table(ids, probs, **cols):
    """DataFrame: id, extra columns, prob_0..prob_{C-1}."""
    df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in range(probs.shape[1])])
    return pd.concat([pd.DataFrame({"id": ids, **cols}), df], axis=1)


# training
def autocast(device, amp):
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp)


def run_epoch(model, loader, loss_fn, device, optimizer=None, gpu_aug=None, amp=False, desc="", ema=None):
    """One pass. Trains if optimizer is given (and updates the ema model after every step), else evaluates.
    Returns (mean loss, weighted F1, per-class F1); in training they are measured on augmented images in train mode
    (with MixUp: against the first image's label, so train F1 drops; run.json's train_clean is unaffected)."""
    train = optimizer is not None
    model.train(train)
    total, preds, targets = 0.0, [], []
    bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    with torch.set_grad_enabled(train):
        for x, y in bar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if gpu_aug is not None: x = gpu_aug(x, train)
            y_a, y_b, lam = y, y, 1.0
            if train and gpu_aug is not None: x, y_a, y_b, lam = gpu_aug.mix(x, y)
            with autocast(device, amp):
                logits = model(x)
                loss = loss_fn(logits.float(), y_a) if lam == 1.0 else \
                    lam * loss_fn(logits.float(), y_a) + (1 - lam) * loss_fn(logits.float(), y_b)
            if train:
                optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
                if ema is not None: ema.update_parameters(model)
            total += loss.item() * len(y)
            bar.set_postfix(loss=f"{loss.item():.3f}")
            preds.append(logits.argmax(1).cpu()); targets.append(y.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    weighted, per_class, _ = f1_scores(targets, preds, logits.shape[1])
    return total / len(targets), weighted, per_class


def lr_scale(group):
    """lr multiplier of a parameter group (layer-wise lr decay; 1 without it)."""
    return group.get("lr_scale", 1.0)


def make_optimizer(model, cfg: Config):
    """AdamW, no weight decay on 1-d params (biases, norms). layer_decay < 1: timm's groups by depth, each with its
    "lr_scale" (head 1); every group starts at cfg.lr x lr_scale."""
    if cfg.layer_decay >= 1:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW([{"params": [p for p in params if p.ndim > 1], "weight_decay": cfg.weight_decay},
                                  {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0}], lr=cfg.lr)
    groups = param_groups_layer_decay(model, weight_decay=cfg.weight_decay, layer_decay=cfg.layer_decay)
    opt = torch.optim.AdamW(groups, lr=cfg.lr)
    for g in opt.param_groups: g["lr"] = cfg.lr * g["lr_scale"]
    return opt


def lr_factor(cfg: Config):
    """Cosine schedule, lr multiplier per epoch: linear warmup over warmup_epochs, then cosine to ~0 at the end."""
    w, n = cfg.warmup_epochs, cfg.epochs
    return lambda e: (e + 1) / w if e < w else 0.5 * (1 + math.cos(math.pi * (e - w) / max(n - w, 1)))


def make_scheduler(opt, cfg: Config):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(cfg))
    assert cfg.scheduler == "plateau", f"unknown scheduler {cfg.scheduler!r}"
    assert cfg.plateau_metric in ("val_f1", "val_loss"), f"unknown plateau_metric {cfg.plateau_metric!r}"
    mode = "min" if cfg.plateau_metric == "val_loss" else "max"
    return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode, factor=cfg.plateau_factor,
                                                      threshold=cfg.plateau_threshold,
                                                      patience=cfg.plateau_patience, threshold_mode="abs")


def ema_avg(decay):
    """multi_avg_fn for AveragedModel: EMA whose decay warms up as min(decay, (1 + t) / (10 + t)) at update t
    (TensorFlow's num_updates rule). A fixed 0.998 from step 1 keeps 46% of the near-random step-1 weights after
    10 epochs: the averaged model is broken early, val ~0.015, and the plateau drops the lr for nothing (run
    20261203-001143). Warmed up, the window is ~1 epoch at epoch 10, ~6 at epoch 50, the full decay from ~epoch 136."""
    def update(avg, cur, n):
        d = min(decay, (1 + float(n)) / (10 + float(n)))
        for a, c in zip(avg, cur):
            if a.is_floating_point(): a.lerp_(c, 1 - d)
            else: a.copy_(c)                    # integer buffers (BatchNorm num_batches_tracked): just follow
    return update


def rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(r):
    torch.set_rng_state(r["torch"]); np.random.set_state(r["numpy"]); random.setstate(r["python"])
    if r["cuda"] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(r["cuda"])


def fit(model, train_loader, val_loader, cfg: Config, gpu_aug=None, ckpt="model.pt", on_epoch=None, lr_plan=None):
    """Train and keep the FINAL weights (the EMA weights if cfg.ema); no best-epoch pick. With val, the weights of the
    best-val epoch also go to model_best.pt next to ckpt (finetune.py writes their own LB probe: best vs last epoch).
    plateau: val F1 (or val loss, cfg.plateau_metric) drives the lr cuts and the stop (after the last cut); cosine:
    runs all cfg.epochs. model_best.pt is always the best val F1 epoch.
    lr_plan: the head lr of every epoch (a finished run's history.csv "lr"), replayed as is for len(lr_plan) epochs
    instead of the scheduler (predict_test.py: the same run retrained on all the data); val_loader may be None.
    on_epoch(history DataFrame) is called after every epoch (e.g. save csv / plots while training).
    Resumable: after every epoch the training state (weights, EMA, optimizer, scheduler, history, random generators)
    goes to <ckpt>.state; if that file exists at the start, training continues after its last epoch, as if never
    stopped (same shuffles and augmentations). The state file is deleted once the final weights (ckpt) are written."""
    model.to(cfg.device)
    w = class_weights(train_loader.dataset.labels, cfg.num_classes, cfg.class_weighting).to(cfg.device)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing)
    opt = make_optimizer(model, cfg)
    base_lr = lambda: opt.param_groups[0]["lr"] / lr_scale(opt.param_groups[0])   # = cfg.lr's role (head lr)
    sched, plateau = make_scheduler(opt, cfg), cfg.scheduler == "plateau"
    ema = AveragedModel(model, multi_avg_fn=ema_avg(cfg.ema), use_buffers=True) if cfg.ema > 0 else None
    scored = model if ema is None else ema.module   # the weights that will be kept
    assert val_loader is not None or lr_plan is not None or not plateau, "plateau needs val (or an lr_plan to replay)"
    best, hist, start = -1.0, [], 0
    n_epochs = cfg.epochs if lr_plan is None else len(lr_plan)
    state_file, best_file = ckpt + ".state", os.path.join(os.path.dirname(ckpt), "model_best.pt")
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
            break                               # the last plateau is over (checked at the end of the previous epoch)
        if lr_plan is not None:                     # replay: the scheduler is not used
            for g in opt.param_groups: g["lr"] = float(lr_plan[ep]) * lr_scale(g)
        elif plateau and ep < cfg.warmup_epochs:    # warmup by hand: ReduceLROnPlateau only lowers the lr
            for g in opt.param_groups: g["lr"] = cfg.lr * (ep + 1) / cfg.warmup_epochs * lr_scale(g)
        tag = f"ep {ep + 1}/{n_epochs}"
        tr_loss, tr_m, _ = run_epoch(model, train_loader, loss_fn, cfg.device, opt, gpu_aug, cfg.amp, f"{tag} train", ema)
        lr = base_lr()                          # lr used in this epoch (the head's: the plan the replay scales back)
        row, msg = dict(epoch=ep + 1, train_loss=tr_loss, train_f1=tr_m), f"ep {ep + 1:3d}  train loss/F1 {tr_loss:.3f}/{tr_m:.3f}"
        if val_loader is not None:
            va_loss, va_m, va_c = run_epoch(scored, val_loader, loss_fn, cfg.device, None, gpu_aug, False, f"{tag} val")
            row |= dict(val_loss=va_loss, val_f1=va_m)
            msg += f"  val {va_loss:.3f}/{va_m:.3f}"
        if lr_plan is None:
            if not plateau: sched.step()
            elif ep >= cfg.warmup_epochs: sched.step(va_loss if cfg.plateau_metric == "val_loss" else va_m)
        hist.append(row | dict(lr=lr) | ({f"val_f1_c{c}": float(f) for c, f in enumerate(va_c)}   # per class: plot_run
                                         if val_loader is not None else {}))
        tqdm.write(msg + f"  lr {lr:.1e}" + ("  *best" if val_loader is not None and va_m > best else ""))
        if val_loader is not None and va_m > best:  # same weights as val scored (EMA), written whole like ckpt
            torch.save(scored.state_dict(), best_file + ".tmp"); os.replace(best_file + ".tmp", best_file)
        if val_loader is not None: best = max(best, va_m)
        st = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "ema": ema.state_dict() if ema is not None else None, "best": best, "hist": hist, "rng": rng_state()}
        torch.save(st, state_file + ".tmp"); os.replace(state_file + ".tmp", state_file)   # never half-written
        if on_epoch is not None: on_epoch(pd.DataFrame(hist))
    if ema is not None: model.load_state_dict(ema.module.state_dict())
    torch.save(model.state_dict(), ckpt + ".tmp")   # then renamed: model.pt only ever exists complete, so a folder
    os.replace(ckpt + ".tmp", ckpt)                  # with model.pt = a run whose training ended (finetune resumes)
    if os.path.exists(state_file): os.remove(state_file)
    return model, pd.DataFrame(hist)


# DataLoader
class GalaxyDataset(Dataset):
    """Holds uint8 images in memory; returns (uint8 image, label). Normalization/augs run on GPU in batches.
    ids are metadata, not returned."""

    def __init__(self, images, labels=None, ids=None):
        self.images, self.labels, self.ids = images, labels, ids

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.images[i], (-1 if self.labels is None else int(self.labels[i]))


def load_processed(cfg: Config):
    """The cleaned train set -> (labels.csv DataFrame, (N,3,H,W) uint8 images), rows aligned."""
    csv, folder = os.path.join(cfg.data_dir, "labels.csv"), os.path.join(cfg.data_dir, "train")
    assert os.path.exists(csv), f"{csv} missing: run clean_dataset.ipynb, then scripts/copy_clean.py"
    df = pd.read_csv(csv)
    return df, load_images(df["id"], folder)


def to_loader(images, labels, cfg: Config, shuffle, ids=None, drop_last=False):
    return DataLoader(GalaxyDataset(images, labels, ids), batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=cfg.num_workers, pin_memory=True, drop_last=drop_last)


def add_pseudo(df, images, cfg: Config, labelled):
    """Training (df: id, label; images) with cfg.pseudo's pseudo-labelled test images appended; unchanged if
    cfg.pseudo is "". labelled: the whole labelled set (a pseudo id must not be one of its ids)."""
    if not cfg.pseudo: return df, images
    ps = pd.read_csv(cfg.pseudo)[["id", "label"]]
    assert ps["id"].is_unique and not set(ps["id"]) & set(labelled["id"]), f"{cfg.pseudo}: repeated or labelled ids"
    print(f"pseudo-labels: {len(ps)} test images ({cfg.pseudo}) join the {len(df)} training images")
    return pd.concat([df[["id", "label"]], ps], ignore_index=True), torch.cat([images, load_images(ps["id"], cfg.test_dir)])


def make_loaders(cfg: Config):
    """Processed train set -> split -> (train, val, holdout) loaders; cfg.pseudo's test images join train only.
    Images are read from disk once."""
    df, images = load_processed(cfg)
    tr, va, ho = split(df, cfg.val_frac, cfg.holdout_frac, cfg.split_seed)
    pos = pd.Series(range(len(df)), index=df["id"])
    pick = lambda d: images[torch.tensor(pos[d["id"]].values)]
    take = lambda d, imgs, shuffle: to_loader(imgs, d["label"].to_numpy(), cfg, shuffle, ids=d["id"].tolist())
    tr, tr_images = add_pseudo(tr, pick(tr), cfg, df)
    return take(tr, tr_images, True), take(va, pick(va), False), take(ho, pick(ho), False)


def make_test_loader(cfg: Config):
    """Unlabelled test set -> loader, in sorted id order (ids: loader.dataset.ids)."""
    ids = sorted(f[:-4] for f in os.listdir(cfg.test_dir) if f.endswith(".png"))
    return to_loader(load_images(ids, cfg.test_dir), None, cfg, False, ids=ids)


# prediction
def dihedral(x):
    """The 8 rot90/flip versions of a (B,C,H,W) batch (galaxies have no orientation)."""
    for k in range(4):
        r = torch.rot90(x, k, (2, 3))
        yield r; yield r.flip(3)


@torch.no_grad()
def predict(model, loader, gpu_aug, device, amp=False, tta=False):
    """Softmax probabilities (N, C) for a loader, in loader order (eval mode, no random augmentation).
    tta: average the softmax over the 8 rot90/flips (8x slower, exact symmetries: no interpolation)."""
    assert not isinstance(loader.sampler, RandomSampler), "predict needs an unshuffled loader (rows = labels order)"
    model.eval().to(device)
    out = []
    with autocast(device, amp):
        for x, _ in tqdm(loader, desc="predict" + (" (TTA x8)" if tta else ""), leave=False):
            x = gpu_aug(x.to(device), False)
            views = dihedral(x) if tta else [x]
            out.append(torch.stack([model(v).float().softmax(1) for v in views]).mean(0).cpu())
    return torch.cat(out).numpy()


def write_submission(model, cfg: Config, acfg: AugConfig, folder, loader=None):
    """Test-set prediction of a trained model (TTA if cfg.tta) -> <folder>/submission.csv (id,label in the order of
    sample_submission.csv, argmax) + submission_probs.csv (id, prob_0..9: ensembles). Returns the test loader to
    reuse (the test images are read once per process)."""
    if loader is None: loader = make_test_loader(cfg)
    ids = loader.dataset.ids
    probs = predict(model, loader, GalaxyAugment(acfg).to(cfg.device), cfg.device, tta=cfg.tta)   # fp32
    sub = pd.read_csv(SAMPLE_SUB)[["id"]]
    sub["label"] = sub["id"].map(dict(zip(ids, probs.argmax(1))))
    assert sub["label"].notna().all() and len(sub) == len(ids), "test images and sample_submission ids differ"
    sub["label"] = sub["label"].astype(int)
    sub.to_csv(os.path.join(folder, "submission.csv"), index=False)
    prob_table(ids, probs).to_csv(os.path.join(folder, "submission_probs.csv"), index=False)
    share = np.round(np.bincount(sub["label"], minlength=probs.shape[1]) / len(sub), 3).tolist()
    print(f"{folder}/submission.csv: {len(sub)} rows;  predicted class shares: {share}")
    return loader


if __name__ == "__main__":
    cfg = Config(num_workers=0)
    tr, va, ho = make_loaders(cfg)
    ids = [set(l.dataset.ids) for l in (tr, va, ho)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "splits overlap"
    x, _ = next(iter(tr))
    print(f"train {len(ids[0])}  val {len(ids[1])}  holdout {len(ids[2])}  batch {tuple(x.shape)} {x.dtype}")
    print(f"{cfg.backbone}: {count_params(build_backbone(cfg, pretrained=False)):,} params")
