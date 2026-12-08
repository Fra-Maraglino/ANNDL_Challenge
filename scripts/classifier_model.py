# this file contains the config, model, training loop, data loading and prediction of the classifier
# data: dataset_processed/ (written by clean_dataset.ipynb + copy_clean.py); augmentation: augmentation.py
# quick check:  python scripts/classifier_model.py   (split sizes, disjointness, one batch, model size)

# import
import math
import os
import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision.io import read_image
from tqdm import tqdm

from sabotage import estimate_gain, noise_level, ungain

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (scripts/ is one level down)
# torch.backends.cudnn.benchmark stays OFF (default): measured 2026-12-02 on the baseline, on vs off: same val F1
# (0 of 703 argmax changed), no speed gain (16.7 vs 16.4 s per train epoch, +10 s autotuning) and +1.2 GB peak memory
TEST_NOISE_P50 = 0.0174   # median sabotage.noise_level of the test set (findings §2c): test is cleaner than train
CLASS0_HARD_NEGATIVE_CLASSES = (0, 2, 4, 5, 7)


# helpers
@dataclass
class Config:
    data_dir: str = os.path.join(ROOT, "dataset_processed")    # cleaned train set: labels.csv + train/
    test_dir: str = os.environ.get("GALAXY_TEST_DIR", os.path.join(ROOT, "dataset_original", "test"))  # read-only;
                                         # GALAXY_TEST_DIR: e.g. dataset_processed/test_unperm (channel order restored)
    pseudo: str = ""                     # optional CSV of pseudo-labelled test images; appended to train only
    distill: str = ""                    # optional CSV id,prob_0..prob_9 (a teacher's probs on test images): those images
                                         # join train with SOFT targets (soft cross-entropy; aux heads skip them)
    distill_ratio: float = 1.0           # test images drawn afresh each epoch, x the labelled count (epoch = labelled + these)
    distill_weight: float = 1.0          # weight of a test image's soft loss vs a labelled image's loss
    ungain: bool = True                  # divide the sabotage gain out of the train images at load (findings §2b);
                                         # test is never touched: its bright skies are natural (noise not amplified)
    num_classes: int = 10
    channels: tuple = (32, 64, 128, 256, 512, 512)  # one conv block per entry
    pool: str = "avgmax"                 # global pooling: "avg" | "avgmax" (avg and max concatenated: 2x features)
    dropout: float = 0.2
    batch_size: int = 64                 # locked (2026-12-02): 64 peaks at 5.4 GB, 128 is out of memory on 8 GB
    tta: bool = True                     # predict(): average softmax over the 8 rot90/flips (training/val curves: off)
    class7_scale: float = 1.0            # a run's own submission.csv: prob_7 x this before the argmax; 1 = off
    amp: bool = False                    # bfloat16 autocast: ~half the memory, faster (c1 vs c2: same val F1)
    epochs: int = 200                    # upper bound; "plateau" stops earlier, after its last lr drop
                                         # (run0, best LB 0.7801: 150, reached the cap)
    warmup_epochs: int = 3               # linear lr warmup
    lr: float = 2e-3                     # run0 (best LB); 4e-3 and 4e-2 scored lower (docs/experiments.txt section 1)
    scheduler: str = "plateau"           # "plateau": lr x plateau_factor when val F1 has not beaten its best by more
                                         #   than plateau_threshold for more than plateau_patience epochs; stop once
                                         #   lr < lr * min_lr_factor.   "cosine": to ~0 at epoch `epochs`
    plateau_patience: int = 8
    plateau_factor: float = 0.3
    plateau_threshold: float = 1e-3      # absolute val F1 gain that counts as progress; one val image ~ 0.0014, so
                                         # 1e-3 = any new best (runs up to 20261203-002218_run0 used 1e-3)
    min_lr_factor: float = 5e-4          # stop once lr < lr * 5e-4 (1e-6 at lr 2e-3): 0.3^7 < 5e-4, seven drops; the
                                         # last lr used is 2e-3 * 0.3^6 = 1.5e-6 (epochs is the cap if the drops come late)
    weight_decay: float = 1e-2           # AdamW, conv/linear weights only (not BatchNorm weights, not biases)
    ema: float = 0.998                   # EMA of the weights, final decay per step (~500 steps = ~13 epochs), warmed
                                         # up as min(ema, (1+t)/(10+t)) at step t (ema_avg); 0 = off
    label_smoothing: float = 0.1         # labels are noisy (2v3, 5v6 conflicts in the duplicate buckets)
    class_weighting: str = "sqrt"        # "sqrt" | "inverse" | "none" (CNN LB: none +0.021 over sqrt)
    val_frac: float = 0.2                # 70/20/10 split of the processed set: train / val / holdout
    holdout_frac: float = 0.1            # local test: scored once per run, never used for any choice
    split_seed: int = 0                  # fixed apart from seed, so every run sees the same split
    fold: int = -1                       # -1: fixed 70/20/10; k >= 0: CV fold k of n_folds on the 90% (holdout unchanged)
    n_folds: int = 5
    seed: int = 72
    num_workers: int = 10
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def from_dict(cls, d):
    """Config/AugConfig from a dict (flags or run.json): lists back to tuples, unknown keys rejected."""
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


# fields added after runs were saved -> the value those older runs were trained with (NOT today's default):
# a saved run must be rebuilt as it was trained (pool: "avg" until 2026-12-03, then the default became "avgmax")
LEGACY = {"pool": "avg",
          "pseudo": "", "class7_scale": 1.0,   # runs before pseudo-labels (2026-12-06) / the class-7 correction (12-07)
          "pair_aux_weight": 0.0, "class0_aux_weight": 0.0, "class0_hard_neg_weight": 0.0,   # before the aux heads
          "ungain": False, "gain_balance": False}   # runs before 12-02, or from the 12-06 code that removed them


def from_saved(cls, d):
    """Config/AugConfig of a SAVED run (run.json / config.json): fields the run predates get their LEGACY value."""
    return from_dict(cls, {**{k: v for k, v in LEGACY.items() if k in cls.__dataclass_fields__}, **d})


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_images(ids, folder):
    """Stack PNGs into one in-memory (N,3,H,W) uint8 tensor."""
    return torch.stack([read_image(os.path.join(folder, f"{i}.png"))[:3] for i in ids])


def split(df, val_frac, holdout_frac, seed, fold=-1, n_folds=5):
    """Stratified (per-class) split -> (train_df, val_df, holdout_df).
    The holdout (holdout_frac of the whole set) depends only on seed, so it is the same for every run and fold.
    fold = -1: val is val_frac of the whole set; fold = k: val is fold k of a stratified n_folds split of the rest.
    Not grouped: no near-duplicates left in dataset_processed (max cos 0.984, all different galaxies)."""
    hold = df.groupby("label").sample(frac=holdout_frac, random_state=seed)
    rest = df.drop(hold.index)
    if fold < 0:
        val = rest.groupby("label").sample(frac=val_frac / (1 - holdout_frac), random_state=seed)
    else:
        assert fold < n_folds, f"fold {fold} >= n_folds {n_folds}"
        folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(rest, rest["label"])
        val = rest.iloc[list(folds)[fold][1]]
    return tuple(d.reset_index(drop=True) for d in (rest.drop(val.index), val, hold))


# model class
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class GalaxyCNN(nn.Module):
    """Plain conv stack -> global average pool -> linear head. Depth/width set by cfg.channels.
    (Pretrained backbones: finetune.py builds them in its place.)"""

    def __init__(self, cfg: Config):
        super().__init__()
        chans = (3, *cfg.channels)
        self.features = nn.Sequential(*[conv_block(a, b) for a, b in zip(chans, chans[1:])])
        assert cfg.pool in ("avg", "avgmax"), f"unknown pool {cfg.pool!r}"
        self.pool = cfg.pool
        n_feat = chans[-1] * (2 if cfg.pool == "avgmax" else 1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(cfg.dropout), nn.Linear(n_feat, cfg.num_classes))

    def forward(self, x):                       # x: (B,3,H,W) float, normalized
        x = self.features(x)
        p = F.adaptive_avg_pool2d(x, 1)          # avg: how much of each feature overall
        if self.pool == "avgmax":                # + max: its strongest single spot (small bars, cores, companions)
            p = torch.cat([p, F.adaptive_max_pool2d(x, 1)], 1)
        return self.head(p)


# class helpers and functions
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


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
    pred = probs.argmax(1)
    weighted, f1, cm = f1_scores(y, pred, num_classes)
    return {"accuracy": float((np.asarray(y) == pred).mean()), "weighted_f1": weighted,
            "per_class_f1": f1.round(4).tolist(), "confusion_matrix": cm.tolist()}


def tune_bias(probs, y, num_classes, grid=np.linspace(-1.5, 1.5, 31), sweeps=3):
    """Per-class offsets b on the log-probabilities so that argmax(log p + b) maximizes weighted F1 on (probs, y).
    Coordinate ascent from b = 0. Fit on predictions of images the model did not train on (val / out-of-fold) and
    check on others (holdout): 10 offsets on a few hundred images can overfit."""
    b, best = np.zeros(num_classes), f1_scores(y, apply_bias(probs, np.zeros(num_classes)), num_classes)[0]
    for _ in range(sweeps):
        for c in range(num_classes):
            for v in grid:
                t = b.copy(); t[c] = v
                s = f1_scores(y, apply_bias(probs, t), num_classes)[0]
                if s > best + 1e-9: best, b = s, t
    return b


def apply_bias(probs, b):
    """Predicted labels: argmax of log-probabilities + per-class offsets (tune_bias)."""
    return (np.log(np.clip(probs, 1e-9, 1)) + b).argmax(1)


def test_like(dataset, device):
    """Mask of the labelled images closest to the test set: not sabotaged and less noisy than half of test
    (after ungain, train noise lies inside test's range but test has far more clean images). ~19% of val."""
    nz = torch.cat([noise_level(x.to(device).float() / 255).cpu() for x in dataset.images.split(256)]).numpy()
    return ~dataset.gained & (nz <= TEST_NOISE_P50)


def prob_table(ids, probs, **cols):
    """DataFrame: id, extra columns, prob_0..prob_{C-1}."""
    df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in range(probs.shape[1])])
    return pd.concat([pd.DataFrame({"id": ids, **cols}), df], axis=1)


def autocast(device, amp):
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp)


def masked_pair_loss(logits, targets, loss_fn):
    """Auxiliary 6-vs-7 loss on matching labels only; returns zero if a batch has neither class."""
    mask = (targets == 6) | (targets == 7)
    if not mask.any():
        return logits.new_zeros(())
    return loss_fn(logits[mask].float(), (targets[mask] == 7).long())


def one_vs_rest_loss(logits, targets, positive_class, loss_fn):
    """Binary auxiliary loss over every sample; target is 1 for positive_class and 0 otherwise.
    Negative targets (distillation images) are left out."""
    mask = targets >= 0
    if not mask.all():
        if not mask.any():
            return logits.new_zeros(())
        logits, targets = logits[mask], targets[mask]
    return loss_fn(logits.float(), (targets == positive_class).long())


def masked_class_subset_loss(logits, targets, class_ids, loss_fn):
    """Auxiliary multiclass loss on the selected labels, mapped to contiguous head indices."""
    selected = torch.as_tensor(class_ids, device=targets.device)
    matches = targets[:, None] == selected[None, :]
    mask = matches.any(dim=1)
    if not mask.any():
        return logits.new_zeros(())
    local_targets = matches[mask].to(torch.long).argmax(dim=1)
    return loss_fn(logits[mask].float(), local_targets)


def run_epoch(model, loader, loss_fn, device, optimizer=None, gpu_aug=None, amp=False, desc="", ema=None,
              aux_terms=()):
    """One pass. Trains if optimizer is given (and updates the ema model after every step), else evaluates.
    loss_fn(logits, y), or loss_fn(logits, y, soft) on distillation batches (finetune.make_losses).
    aux_terms (training only): (weight, i, term) per auxiliary head: loss += weight x term(model.forward_with_aux(x)[i],
    y); y = -1 marks an image the auxiliary heads skip.
    Returns (mean loss, weighted F1, per-class F1, accuracy); in training these are measured on augmented images
    in train mode (main loss only)."""
    train = optimizer is not None
    use_aux = train and len(aux_terms) > 0
    model.train(train)
    total, preds, targets = 0.0, [], []
    bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    with torch.set_grad_enabled(train):
        for x, y in bar:
            soft = None
            if isinstance(y, (list, tuple)):        # distillation batch: (label, teacher probs); NaN rows = labelled
                y, soft = y
                soft = soft.to(device, non_blocking=True)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if gpu_aug is not None: x = gpu_aug(x, train, y)
            y_a, y_b, lam = y, y, 1.0
            if train and gpu_aug is not None: x, y_a, y_b, lam = gpu_aug.mix(x, y)
            if soft is not None:                    # aux heads: labelled images only (-1 = left out)
                assert lam == 1.0, "distillation does not support mixup"
                y_a = y_b = y.masked_fill(~soft[:, 0].isnan(), -1)

            def mixed(term):                        # mixup: the loss of both labels, weighted by lam
                return lam * term(y_a) + (1 - lam) * term(y_b)

            with autocast(device, amp):
                outputs = model.forward_with_aux(x) if use_aux else (model(x),)
                logits = outputs[0]
                if soft is not None:
                    main_loss = loss_fn(logits.float(), y, soft)
                else:
                    main_loss = mixed(lambda t: loss_fn(logits.float(), t))
                loss, aux_loss = main_loss, 0.0
                for weight, i, term in (aux_terms if use_aux else ()):
                    head_loss = mixed(lambda t: term(outputs[i], t))
                    loss = loss + weight * head_loss
                    aux_loss += head_loss.item()
            if train:
                optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
                if ema is not None: ema.update_parameters(model)
            total += main_loss.item() * len(y)
            bar.set_postfix({"loss": f"{main_loss.item():.3f}"} | ({"aux_loss": f"{aux_loss:.3f}"} if use_aux else {}))
            preds.append(logits.argmax(1).cpu()); targets.append(y.cpu())
    if not preds:
        raise ValueError("run_epoch requires a non-empty loader")
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    weighted, per_class, _ = f1_scores(targets, preds, logits.shape[1])
    accuracy = float((preds == targets).mean())
    return total / len(targets), weighted, per_class, accuracy


def lr_factor(cfg: Config):
    """Cosine schedule, lr multiplier per epoch: linear warmup over warmup_epochs, then cosine to ~0 at the end."""
    w, n = cfg.warmup_epochs, cfg.epochs
    return lambda e: (e + 1) / w if e < w else 0.5 * (1 + math.cos(math.pi * (e - w) / max(n - w, 1)))


def make_scheduler(opt, cfg: Config):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(cfg))
    assert cfg.scheduler == "plateau", f"unknown scheduler {cfg.scheduler!r}"
    return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=cfg.plateau_factor,
                                                      threshold=cfg.plateau_threshold,
                                                      patience=cfg.plateau_patience, threshold_mode="abs")


def make_optimizer(model, cfg: Config):
    """AdamW; weight decay only on conv/linear weights (decaying BatchNorm scales and biases only shrinks them)."""
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW([{"params": [p for p in params if p.ndim > 1], "weight_decay": cfg.weight_decay},
                              {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0}], lr=cfg.lr)


def ema_avg(decay):
    """multi_avg_fn for AveragedModel: EMA whose decay warms up as min(decay, (1 + t) / (10 + t)) at update t
    (TensorFlow's num_updates rule). A fixed 0.998 from step 1 keeps 46% of the near-random step-1 weights after
    10 epochs: the averaged model is broken early, val ~0.015, and the plateau drops the lr for nothing (run
    20261203-001143). Warmed up, the window is ~1 epoch at epoch 10, ~6 at epoch 50, the full decay from ~epoch 115."""
    def update(avg, cur, n):
        d = min(decay, (1 + float(n)) / (10 + float(n)))
        for a, c in zip(avg, cur):
            if a.is_floating_point(): a.lerp_(c, 1 - d)
            else: a.copy_(c)                    # integer buffers (BatchNorm num_batches_tracked): just follow
    return update


def fit(model, train_loader, val_loader, cfg: Config, gpu_aug=None, ckpt="model.pt", on_epoch=None, lr_plan=None):
    """Train and keep the FINAL weights (the EMA weights if cfg.ema); no best-epoch pick.
    plateau: val F1 drives the lr drops and the stop (after the last drop); cosine: runs all cfg.epochs.
    lr_plan: the lr of every epoch (a finished run's history.csv "lr"), replayed as is for len(lr_plan) epochs
    instead of the scheduler (predict_test.py: the same run retrained on all the data); val_loader may be None.
    on_epoch(history DataFrame) is called after every epoch (e.g. save csv / plots while training)."""
    assert not cfg.distill, "distillation needs finetune.py (its loss handles the soft targets)"
    model.to(cfg.device)
    w = class_weights(train_loader.dataset.labels, cfg.num_classes, cfg.class_weighting).to(cfg.device)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing)
    opt = make_optimizer(model, cfg)
    sched, plateau = make_scheduler(opt, cfg), cfg.scheduler == "plateau"
    ema = AveragedModel(model, multi_avg_fn=ema_avg(cfg.ema), use_buffers=True) if cfg.ema > 0 else None
    scored = model if ema is None else ema.module   # the weights that will be kept
    assert val_loader is not None or lr_plan is not None or not plateau, "plateau needs val (or an lr_plan to replay)"
    best, hist = -1.0, []
    n_epochs = cfg.epochs if lr_plan is None else len(lr_plan)
    for ep in range(n_epochs):
        if lr_plan is not None:                     # replay: the scheduler is not used
            for g in opt.param_groups: g["lr"] = float(lr_plan[ep])
        elif plateau and ep < cfg.warmup_epochs:    # warmup by hand: ReduceLROnPlateau only lowers the lr
            for g in opt.param_groups: g["lr"] = cfg.lr * (ep + 1) / cfg.warmup_epochs
        tag = f"ep {ep + 1}/{n_epochs}"
        tr_loss, tr_m, _, _ = run_epoch(model, train_loader, loss_fn, cfg.device, opt, gpu_aug, cfg.amp,
                                        f"{tag} train", ema)
        lr = opt.param_groups[0]["lr"]          # lr used in this epoch
        row, msg = dict(epoch=ep + 1, train_loss=tr_loss, train_f1=tr_m), f"ep {ep + 1:3d}  train loss/F1 {tr_loss:.3f}/{tr_m:.3f}"
        if val_loader is not None:
            va_loss, va_m, va_c, va_acc = run_epoch(scored, val_loader, loss_fn, cfg.device, None, gpu_aug,
                                                     cfg.amp, f"{tag} val")
            row |= dict(val_loss=va_loss, val_f1=va_m, val_accuracy=va_acc)
            msg += f"  val loss/F1/acc {va_loss:.3f}/{va_m:.3f}/{va_acc:.3f}"
        if lr_plan is None:
            if not plateau: sched.step()
            elif ep >= cfg.warmup_epochs: sched.step(va_m)
        hist.append(row | dict(lr=lr) | ({f"val_f1_c{c}": float(f) for c, f in enumerate(va_c)}   # per class: plot_run
                                         if val_loader is not None else {}))
        tqdm.write(msg + f"  lr {lr:.1e}" + ("  *best" if val_loader is not None and va_m > best else ""))
        if val_loader is not None: best = max(best, va_m)
        if on_epoch is not None: on_epoch(pd.DataFrame(hist))
        if lr_plan is None and plateau and opt.param_groups[0]["lr"] < cfg.lr * cfg.min_lr_factor:
            break                               # the last plateau is over: more epochs would not help
    if ema is not None: model.load_state_dict(ema.module.state_dict())
    torch.save(model.state_dict(), ckpt + ".tmp")   # then renamed: model.pt only ever exists complete, so a folder
    os.replace(ckpt + ".tmp", ckpt)                  # with model.pt = a run whose training ended (train_once resumes)
    return model, pd.DataFrame(hist)


# DataLoader
class GalaxyDataset(Dataset):
    """Holds uint8 images in memory; returns (uint8 image, label). Normalization/augs run on GPU in batches.
    ids / gained (sabotage flags, train only) are metadata, not returned."""

    def __init__(self, images, labels=None, ids=None, gained=None, soft=None):
        self.images, self.labels, self.ids, self.gained, self.soft = images, labels, ids, gained, soft

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        label = -1 if self.labels is None else int(self.labels[i])
        return self.images[i], (label if self.soft is None else (label, self.soft[i]))


class DistillSampler(torch.utils.data.Sampler):
    """Each epoch: every labelled image (soft row NaN) + a fresh random draw of ratio x as many distillation images,
    shuffled together (torch's global generator: resumable like the default shuffle)."""

    def __init__(self, soft, ratio):
        lab = torch.isnan(soft[:, 0])
        self.lab, self.unl = lab.nonzero().flatten(), (~lab).nonzero().flatten()
        self.k = min(len(self.unl), int(round(ratio * len(self.lab))))

    def __len__(self):
        return len(self.lab) + self.k

    def __iter__(self):
        idx = torch.cat([self.lab, self.unl[torch.randperm(len(self.unl))[:self.k]]])
        return iter(idx[torch.randperm(len(idx))].tolist())


# DataLoader helpers
def gain_pass(images, device, undo, batch=256):
    """uint8 (N,3,H,W) -> (images, gained flags (N,) bool): gained = sky above the gate (sabotage.estimate_gain);
    undo: divide the gain out (sabotage.ungain), back to uint8."""
    out, flags = [], []
    for x in images.split(batch):
        x = x.to(device).float() / 255
        g = estimate_gain(x)
        flags.append((g > 1).cpu())
        if undo: out.append((ungain(x, g) * 255).round().byte().cpu())
    return (torch.cat(out) if undo else images), torch.cat(flags).numpy()


def load_processed(cfg: Config):
    """The cleaned train set -> (labels.csv DataFrame + 'gained' column, (N,3,H,W) uint8 images), rows aligned."""
    csv, folder = os.path.join(cfg.data_dir, "labels.csv"), os.path.join(cfg.data_dir, "train")
    assert os.path.exists(csv), f"{csv} missing: run clean_dataset.ipynb, then scripts/copy_clean.py"
    df = pd.read_csv(csv)
    images, df["gained"] = gain_pass(load_images(df["id"], folder), cfg.device, cfg.ungain)
    return df, images


def add_pseudo(df, images, cfg: Config, labelled):
    """Append pseudo-labelled test images to a training split, leaving validation and holdout unchanged."""
    if not cfg.pseudo:
        return df, images
    pseudo = pd.read_csv(cfg.pseudo)
    if not {"id", "label"}.issubset(pseudo.columns):
        raise ValueError(f"{cfg.pseudo} must contain id and label columns")
    pseudo = pseudo[["id", "label"]].copy()
    if pseudo["id"].isna().any() or pseudo["id"].duplicated().any():
        raise ValueError(f"{cfg.pseudo} contains missing or duplicate image ids")
    if pseudo.empty:
        raise ValueError(f"{cfg.pseudo} contains no pseudo labels")
    pseudo["id"] = pseudo["id"].astype(str)
    if set(pseudo["id"]) & set(labelled["id"]):
        raise ValueError(f"{cfg.pseudo} contains ids already present in the labelled training set")
    labels = pd.to_numeric(pseudo["label"], errors="raise")
    if labels.isna().any() or (labels % 1 != 0).any() or not labels.between(0, cfg.num_classes - 1).all():
        raise ValueError(f"{cfg.pseudo} contains labels outside 0..{cfg.num_classes - 1}")
    pseudo["label"] = labels.astype(int)
    if "gained" in df:
        pseudo["gained"] = False
    pseudo_images = load_images(pseudo["id"], cfg.test_dir)
    print(f"pseudo-labels: {len(pseudo)} test images ({cfg.pseudo}) join the {len(df)} training images")
    return pd.concat([df, pseudo], ignore_index=True), torch.cat([images, pseudo_images])


def add_distill(df, images, cfg: Config, pool=None):
    """Append the teacher's images (cfg.distill: id, prob_0..) to a training split -> (df, images, soft):
    soft (N, num_classes) float, NaN on the rows already there (labelled), the teacher's probs (renormalized) on the
    new ones; their df label = the teacher's argmax (gain balance and the train F1 display only). None if off.
    Ids are test images, or, with pool = (labelled df, its images), labelled images outside this split (the val
    images of a transductive check: they join with the teacher's probs only, never their label)."""
    if not cfg.distill:
        return df, images, None
    t = pd.read_csv(os.path.join(ROOT, cfg.distill))  # a relative path (runs/teachers/T1.csv) = from the repo root
    cols = [f"prob_{c}" for c in range(cfg.num_classes)]
    if not {"id", *cols}.issubset(t.columns):
        raise ValueError(f"{cfg.distill} must contain id and {cols[0]}..{cols[-1]} columns")
    t["id"] = t["id"].astype(str)
    if t["id"].duplicated().any() or set(t["id"]) & set(df["id"].astype(str)):
        raise ValueError(f"{cfg.distill}: duplicate ids, or ids already in the training split")
    p = torch.tensor(t[cols].to_numpy(), dtype=torch.float32).clamp_min(0)
    p = p / p.sum(1, keepdim=True)
    new = pd.DataFrame({"id": t["id"], "label": p.argmax(1).numpy()})
    if "gained" in df:
        new["gained"] = False
    new_images = torch.empty((len(new), *images.shape[1:]), dtype=images.dtype)
    in_pool = np.zeros(len(new), bool)
    if pool is not None:
        pos = pd.Series(range(len(pool[0])), index=pool[0]["id"].astype(str))
        in_pool = new["id"].isin(pos.index).to_numpy().copy()
        if in_pool.any():
            rows = torch.tensor(pos[new["id"][in_pool]].to_numpy())
            new_images[torch.from_numpy(in_pool)] = pool[1][rows]
            if "gained" in pool[0]:
                new.loc[in_pool, "gained"] = pool[0]["gained"].to_numpy()[rows.numpy()]
    if (~in_pool).any():
        new_images[torch.from_numpy(~in_pool)] = load_images(new["id"][~in_pool], cfg.test_dir)
    soft = torch.cat([torch.full((len(df), cfg.num_classes), float("nan")), p])
    print(f"distillation: {len(new)} images ({(~in_pool).sum()} test, {in_pool.sum()} labelled ones as unlabelled; "
          f"{cfg.distill}) join the {len(df)} training images, {cfg.distill_ratio} x {len(df)} drawn per epoch, "
          f"weight {cfg.distill_weight}")
    return pd.concat([df, new], ignore_index=True), torch.cat([images, new_images]), soft


def to_loader(images, labels, cfg: Config, shuffle, ids=None, gained=None, drop_last=False, soft=None):
    sampler = None if soft is None else DistillSampler(soft, cfg.distill_ratio)   # replaces the shuffle
    return DataLoader(GalaxyDataset(images, labels, ids, gained, soft), batch_size=cfg.batch_size,
                      shuffle=shuffle and sampler is None, sampler=sampler,
                      num_workers=cfg.num_workers, pin_memory=True, drop_last=drop_last)


def make_loaders(cfg: Config):
    """Processed train set -> split -> (train, val, holdout) loaders. Pseudo-labels join train only."""
    df, images = load_processed(cfg)
    tr, va, ho = split(df, cfg.val_frac, cfg.holdout_frac, cfg.split_seed, cfg.fold, cfg.n_folds)
    pos = pd.Series(range(len(df)), index=df["id"])
    pick = lambda d: images[torch.tensor(pos[d["id"]].values)]
    tr, tr_images = add_pseudo(tr, pick(tr), cfg, df)
    tr, tr_images, soft = add_distill(tr, tr_images, cfg, pool=(df, images))

    def take(data, data_images, shuffle, soft=None):
        return to_loader(data_images, data["label"].to_numpy(), cfg, shuffle,
                         ids=data["id"].tolist(), gained=data["gained"].to_numpy(), soft=soft)

    return take(tr, tr_images, True, soft), take(va, pick(va), False), take(ho, pick(ho), False)


def make_test_loader(cfg: Config):
    """Unlabelled test set -> (ids, loader), in sorted id order."""
    ids = sorted(f[:-4] for f in os.listdir(cfg.test_dir) if f.endswith(".png"))
    return ids, to_loader(load_images(ids, cfg.test_dir), None, cfg, False, ids=ids)


def dihedral(x):
    """The 8 rot90/flip versions of a (B,C,H,W) batch (galaxies have no orientation)."""
    for k in range(4):
        r = torch.rot90(x, k, (2, 3))
        yield r; yield r.flip(3)


@torch.no_grad()
def predict(model, loader, gpu_aug, device, amp=False, tta=False, *, return_class0_aux=False):
    """Softmax probabilities (N, C) for a loader, in loader order (eval mode, no random augmentation).
    tta: average the softmax over the 8 rot90/flips (8x slower, exact symmetries: no interpolation).
    return_class0_aux: -> (probs, (N,) class-0 probability of the binary auxiliary head)."""
    assert not isinstance(loader.sampler, RandomSampler), "predict needs an unshuffled loader (rows = labels order)"
    if return_class0_aux and getattr(model, "class0_head", None) is None:
        raise ValueError("class-0 auxiliary predictions requested, but this model has no class-0 auxiliary head")
    model.eval().to(device)
    out, class0_out = [], []
    with autocast(device, amp):
        for x, _ in tqdm(loader, desc="predict" + (" (TTA x8)" if tta else ""), leave=False):
            x = gpu_aug(x.to(device), False)
            main, class0 = [], []
            for view in (dihedral(x) if tta else [x]):
                if return_class0_aux:
                    logits, _, class0_logits, _ = model.forward_with_aux(view)
                    class0.append(class0_logits.float().softmax(1)[:, 1])
                else:
                    logits = model(view)
                main.append(logits.float().softmax(1))
            out.append(torch.stack(main).mean(0).cpu())
            if return_class0_aux: class0_out.append(torch.stack(class0).mean(0).cpu())
    probs = torch.cat(out).numpy()
    return (probs, torch.cat(class0_out).numpy()) if return_class0_aux else probs


def predict_columns(model, loader, gpu_aug, device, amp=False, tta=False):
    """predict(), + the class-0 head's probability for a model that has one -> (probs, extra prob_table columns)."""
    if getattr(model, "class0_head", None) is None:
        return predict(model, loader, gpu_aug, device, amp, tta), {}
    probs, class0_prob = predict(model, loader, gpu_aug, device, amp, tta, return_class0_aux=True)
    return probs, {"class0_aux_prob": class0_prob}


def apply_class0_fusion(probabilities, class0_aux_prob, weight, bias=0.0):
    """Adjust class-0 logit using calibrated binary-head evidence and renormalize probabilities."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    class0_aux_prob = np.asarray(class0_aux_prob, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("probabilities must have shape (N, C) with at least two classes")
    if class0_aux_prob.shape != (len(probabilities),):
        raise ValueError("class0_aux_prob must contain one score per probability row")
    if not np.isfinite(weight) or not np.isfinite(bias):
        raise ValueError("class-0 fusion weight and bias must be finite")
    if not np.isfinite(probabilities).all() or not np.isfinite(class0_aux_prob).all():
        raise ValueError("class-0 fusion inputs must be finite")
    if (probabilities < 0).any() or (probabilities > 1).any() \
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("main predictions must be normalized probabilities in [0, 1]")
    if (class0_aux_prob < 0).any() or (class0_aux_prob > 1).any():
        raise ValueError("class0_aux_prob values must be in [0, 1]")
    eps = 1e-7
    probs = np.clip(probabilities, eps, 1.0)
    aux = np.clip(class0_aux_prob, eps, 1.0 - eps)
    logits = np.log(probs)
    logits[:, 0] += float(weight) * (np.log(aux) - np.log1p(-aux)) + float(bias)
    logits -= logits.max(axis=1, keepdims=True)
    fused = np.exp(logits)
    return fused / fused.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    cfg = Config(num_workers=0)
    tr, va, ho = make_loaders(cfg)
    ids = [set(l.dataset.ids) for l in (tr, va, ho)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "splits overlap"
    x, _ = next(iter(tr))
    print(f"train {len(ids[0])}  val {len(ids[1])}  holdout {len(ids[2])}  batch {tuple(x.shape)} {x.dtype}")
    print(f"gained (sabotage) share per split: {[round(float(l.dataset.gained.mean()), 3) for l in (tr, va, ho)]}"
          f"  (ungain at load: {cfg.ungain})")
    print(f"GalaxyCNN{cfg.channels}: {count_params(GalaxyCNN(cfg)):,} params")
