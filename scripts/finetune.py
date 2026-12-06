# this file fine-tunes a pretrained backbone (any timm model: classifier_model.build_backbone) on the 70/20/10 split and
# saves everything about the run in its own folder, the LB probe included (the test submission of this 70% model)
# usage:  python scripts/finetune.py                       the defaults = the best recipe (classifier_model.Config)
#         python scripts/finetune.py --lr 1e-4             one change -> runs/<time>_lr1e-4/ (the folder is named
#                                                          after the settings given; --tag <name> to choose it)
#         python scripts/finetune.py --resume runs/<run>   continue a training stopped mid-way (settings from the folder;
#                                                          stopped before its LB probe: evaluated again + the probe)
#         python scripts/finetune.py --full [...]          + retrain on all + its submission (= predict_test.py <run>)
#         python scripts/finetune.py --pseudo dataset_processed/pseudo_labels.csv --tag pl-student
#                                                          + pseudo-labelled test images in train (pseudo_review.ipynb)
#   every Config / AugConfig field is a flag, spelled with "_" or "-" (--layer_decay 0.85 = --layer-decay 0.85),
#   booleans as --tta / --no-tta, tuples with several values (--crop_scale 0.6 1.0)
#   several runs in a row, bash and PowerShell:  python scripts/finetune.py --lr 1e-4; python scripts/finetune.py --drop_path 0.3
# output: runs/<YYYYmmdd-HHMMSS>_<tag>/
#   config.json         the settings, written first (a resume in this folder must have the same ones)
#   model.pt            FINAL weights (EMA), written once when training ends; model.pt.state meanwhile (resume)
#   model_best.pt       weights of the best-val epoch (val F1 no TTA), + their own LB probe best/submission.csv
#                       and best/val_preds.csv (pseudo-label teachers at their best state: pseudo_review.ipynb):
#                       the experiment "best vs last epoch" (the official retrain replays all epochs, or
#                       predict_test.py --retrain-epochs <best epoch> for the best one)
#   history.csv         per-epoch loss / F1 / lr / val F1 per class  } rewritten every epoch,
#   curves.png          train vs val loss, F1, lr                    } so they can be watched while training
#   class_curves.png, val_results.png, diagnostics.png, errors.png: see plot_run.py (drawn at the end)
#   val_preds.csv       id, label, pred, prob_0..9 (ensembles); holdout_preds.csv the same
#   run.json            config, data sizes + class counts, git, environment, history, val and holdout results
#                       (holdout: stored, never printed; read once on the last day, docs/experiments.txt), plus
#                       train_clean (fit on un-augmented train images: underfitting check),
#                       weighted_f1_test_like (images less noisy than half of test: the most test-like ~19%),
#                       stress (val F1 + predicted class shares after test-like changes: augmentation.STRESS)
#   submission.csv      the LB PROBE: test predictions of this 70% model (TTA, argmax), + submission_probs.csv
#   pseudo_labels.csv   with --pseudo: the run's own copy of the pseudo-labels (in train_clean too)

# import
import argparse
import json
import os
import re
import shutil
import sys
import time
from dataclasses import asdict, fields, replace

import numpy as np
import pandas as pd
import torch

import predict_test
from augmentation import STRESS, AugConfig, GalaxyAugment
from classifier_model import (MACHINE, ROOT, Config, build_backbone, check_norm, count_params, env_info, evaluate,
                              f1_scores, fit, from_dict, from_saved, git_info, load_config, make_loaders, predict,
                              prob_table, seed_everything, test_like, to_loader, write_submission)
from plot_run import plot_curves, plot_run

RUNS_DIR = os.path.join(ROOT, "runs")
OWN = {"tag", "resume", "full"}         # the flags of this script; every other flag is a setting


# helpers
def add_flags(parser, cfg):
    """One flag per dataclass field, typed from its default, spelled with "_" or "-"; tuples take several values."""
    for f in fields(cfg):
        v, names = getattr(cfg, f.name), sorted({f"--{f.name}", f"--{f.name.replace('_', '-')}"})
        if isinstance(v, bool): parser.add_argument(*names, dest=f.name, action=argparse.BooleanOptionalAction)
        elif isinstance(v, tuple): parser.add_argument(*names, dest=f.name, type=type(v[0]), nargs="+")
        else: parser.add_argument(*names, dest=f.name, type=type(v))


def build(cls, args):
    """Dataclass with the defaults, overridden by the flags that were given."""
    return from_dict(cls, {f.name: getattr(args, f.name) for f in fields(cls) if getattr(args, f.name) is not None})


def auto_tag(argv):
    """Folder name from the settings given, as typed: --lr 1e-4 --no-tta -> lr1e-4_no_tta; --backbone keeps the
    architecture (convnext_small.eupe_lvd1689m -> convnext_small); no setting -> base."""
    parts = []
    for t in argv:
        if t.startswith("--"):
            name, _, val = t[2:].partition("=")
            name = name.replace("-", "_")
            parts.append(None if name in OWN else [name] + ([val] if val else []))
        elif parts and parts[-1] is not None:
            parts[-1].append(t)
    fmt = lambda p: p[1].split(".")[0] if p[0] == "backbone" and len(p) > 1 else p[0] + "-".join(p[1:])
    tag = "_".join(fmt(p) for p in parts if p)
    return re.sub(r"[^A-Za-z0-9._+-]", "", tag) or "base"


def make_run_dir(tag):
    name = time.strftime("%Y%m%d-%H%M%S") + (f"_{tag}" if tag else "")
    path = os.path.join(RUNS_DIR, name)
    os.makedirs(path)                       # fails instead of overwriting an existing run
    return path


def check_config(run_dir, cfg, acfg):
    """config.json = the run's settings, written at the start. If the folder already has one (a resume), the
    settings must be the same: weights trained with other settings would be evaluated as if they were these."""
    path = os.path.join(run_dir, "config.json")
    now = json.loads(json.dumps({"config": {k: v for k, v in asdict(cfg).items() if k not in MACHINE},
                                 "aug_config": asdict(acfg)}))
    if not os.path.exists(path):
        with open(path, "w") as f: json.dump(now, f, indent=2)
        return
    saved = json.load(open(path))                          # fields removed since: dropped; added since: their default
    old = json.loads(json.dumps({"config": {k: v for k, v in asdict(from_saved(Config, saved["config"])).items()
                                            if k not in MACHINE},
                                 "aug_config": asdict(from_saved(AugConfig, saved["aug_config"]))}))
    diff = sorted(k for sec in now for k in set(now[sec]) | set(old.get(sec, {})) if now[sec].get(k) != old.get(sec, {}).get(k))
    if diff: raise ValueError(f"{run_dir} holds a run with other settings ({diff}): resume it with those, or use a new folder")


# training run
def stress_test(model, loader, aug, cfg: Config):
    """Weighted F1 (no TTA) + predicted class shares of a labelled loader, unchanged ("none") and after each
    test-like change of augmentation.STRESS: shows which train/test difference hurts the model."""
    y, out = np.asarray(loader.dataset.labels), {}
    for name, change in {"none": lambda x: x, **STRESS}.items():
        imgs = torch.cat([(change(x.to(cfg.device).float() / 255) * 255).round().byte().cpu()
                          for x in loader.dataset.images.split(256)])
        pred = predict(model, to_loader(imgs, y, cfg, False), aug, cfg.device).argmax(1)
        out[name] = {"weighted_f1": f1_scores(y, pred, cfg.num_classes)[0],
                     "pred_share": np.round(np.bincount(pred, minlength=cfg.num_classes) / len(pred), 3).tolist()}
    return out


def train_once(cfg: Config, acfg: AugConfig, tag="", run_dir=None):
    """Train one model, save weights + run.json + val/holdout predictions + the LB probe in a run folder.
    Returns (run_dir, info). run_dir: an existing folder (--resume): training continues from its state file, or, if
    the training had ended (model.pt), only the evaluation runs. Default: a new runs/<time>_<tag>."""
    t0 = time.time()
    if run_dir is None: run_dir = make_run_dir(tag)
    print(f"run: {run_dir}")
    check_config(run_dir, cfg, acfg)
    if cfg.pseudo:                          # the run's own copy: a later csv cannot change a resume or the retrain
        own = os.path.join(run_dir, "pseudo_labels.csv")
        if not os.path.exists(own): shutil.copyfile(cfg.pseudo, own)
        cfg = replace(cfg, pseudo=own)
    seed_everything(cfg.seed)
    tr, va, ho = make_loaders(cfg)
    aug = GalaxyAugment(acfg).to(cfg.device)
    model = build_backbone(cfg)

    def on_epoch(h):                        # live: history.csv + curves.png are rewritten every epoch
        h.to_csv(hist_csv, index=False)
        plot_curves(h, os.path.join(run_dir, "curves.png"), ema=cfg.ema > 0)

    ckpt, hist_csv = os.path.join(run_dir, "model.pt"), os.path.join(run_dir, "history.csv")
    resumed = os.path.exists(ckpt) and os.path.exists(hist_csv)   # fit writes model.pt only when training ends
    if resumed:
        print("resume: training already finished in this folder (model.pt) -> evaluation only")
        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        hist = pd.read_csv(hist_csv)
    else:
        model, hist = fit(model, tr, va, cfg, aug, ckpt=ckpt, on_epoch=on_epoch)

    results, C = {}, cfg.num_classes                         # all on the FINAL weights
    for name, loader in [("val", va), ("holdout", ho)]:      # holdout: scored once, never used for choices
        y, p = np.asarray(loader.dataset.labels), predict(model, loader, aug, cfg.device, tta=cfg.tta)
        results[name] = evaluate(y, p, C)
        t = test_like(loader.dataset, cfg.device)
        results[name]["weighted_f1_test_like"] = f1_scores(y[t], p[t].argmax(1), C)[0]
        results[name]["n_test_like"] = int(t.sum())
        if cfg.tta:                                          # same model without TTA: shows what TTA adds
            results[name]["weighted_f1_no_tta"] = evaluate(y, predict(model, loader, aug, cfg.device), C)["weighted_f1"]
        prob_table(loader.dataset.ids, p, label=y, pred=p.argmax(1)).to_csv(
            os.path.join(run_dir, f"{name}_preds.csv"), index=False)
    d = tr.dataset                                           # un-augmented, eval mode, no TTA: how well it fits
    results["train_clean"] = evaluate(np.asarray(d.labels), predict(model, to_loader(d.images, d.labels, cfg, False),
                                                                     aug, cfg.device), C)
    results["stress"] = stress_test(model, va, aug, cfg)
    best = hist.loc[hist["val_f1"].idxmax()]                 # info only: the kept weights are the final ones

    info = {
        "tag": tag, "run_dir": run_dir,
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
        "git": git_info(), "env": env_info(cfg.device),
        "config": asdict(cfg), "aug_config": asdict(acfg),
        "model": {"class": type(model).__name__, "params": count_params(model)},
        "data": {f"{k}_class_counts": np.bincount(l.dataset.labels, minlength=C).tolist()
                 for k, l in [("train", tr), ("val", va), ("holdout", ho)]}
                | {f"n_{k}": len(l.dataset) for k, l in [("train", tr), ("val", va), ("holdout", ho)]}
                | {"n_pseudo": len(pd.read_csv(cfg.pseudo)) if cfg.pseudo else 0},     # included in n_train
        "results": {"best_epoch": int(best["epoch"]), "best_epoch_val_f1": float(best["val_f1"]),
                    "epochs_run": len(hist), **results},
        "resumed_from_weights": resumed,    # True: trained in an earlier call, only evaluated now (duration_s = eval)
        "history": hist.to_dict("records"),
    }
    info["duration_s"] = round(time.time() - t0, 1)
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    try:
        plot_run(run_dir)                   # every plot, from the files just written
    except Exception as e:                  # a plot must not turn a finished run into a failed one
        print(f"plots failed ({type(e).__name__}: {e}); the run is saved, redraw with: python scripts/plot_run.py {run_dir}")
    tta = lambda r: f" (no TTA {r['weighted_f1_no_tta']:.4f})" if "weighted_f1_no_tta" in r else ""
    print(f"weighted F1, final weights:  val {results['val']['weighted_f1']:.4f}{tta(results['val'])}"
          f"  test-like {results['val']['weighted_f1_test_like']:.4f} (n={results['val']['n_test_like']})"
          f"  train clean {results['train_clean']['weighted_f1']:.4f}"
          f"  (val peaked at epoch {int(best['epoch'])}: {best['val_f1']:.4f})")
    print("stress (val, no TTA):  " + "  ".join(f"{k} {v['weighted_f1']:.4f}" for k, v in results["stress"].items()))
    torch.cuda.empty_cache()
    loader, best_pt = None, os.path.join(run_dir, "model_best.pt")
    if os.path.exists(best_pt):                              # first the best-val epoch's probe, then the last's: a
        print(f"best-val epoch {int(best['epoch'])}: its own LB probe")   # folder with submission.csv has both
        model.load_state_dict(torch.load(best_pt, map_location=cfg.device))
        best_dir = os.path.join(run_dir, "best")
        os.makedirs(best_dir, exist_ok=True)
        y, p = np.asarray(va.dataset.labels), predict(model, va, aug, cfg.device, tta=cfg.tta)   # val only: teachers
        prob_table(va.dataset.ids, p, label=y, pred=p.argmax(1)).to_csv(os.path.join(best_dir, "val_preds.csv"), index=False)
        loader = write_submission(model, cfg, acfg, best_dir)
        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))   # back to the final weights
    write_submission(model, cfg, acfg, run_dir, loader)      # the LB probe (~15 min on the laptop)
    print(f"  -> {run_dir}")
    return run_dir, info


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="fine-tune a pretrained timm backbone on the 70/20/10 split, then "
                                     "write its LB probe (every Config / AugConfig field is a flag)", allow_abbrev=False)
    parser.add_argument("--tag", help="name of the run folder (default: the settings given, e.g. lr1e-4)")
    parser.add_argument("--resume", metavar="RUN_DIR", help="continue the unfinished run in RUN_DIR from its last "
                        "finished epoch; settings from its config.json")
    parser.add_argument("--full", action="store_true", help="then retrain on all + submission (= predict_test.py)")
    add_flags(parser, Config()); add_flags(parser, AugConfig())
    args = parser.parse_args(argv)
    if args.resume:                     # same folder, same settings (train_once checks config.json)
        if all(os.path.exists(os.path.join(args.resume, f)) for f in ("run.json", "submission.csv")):
            print(f"{args.resume} is complete already (run.json + submission.csv): nothing to resume")
            return predict_test.predict_run(args.resume) if args.full else None
        cfg, acfg = load_config(args.resume)
        for k in MACHINE:               # this machine's flags still apply
            if getattr(args, k) is not None: setattr(cfg, k, getattr(args, k))
        tag = args.tag or os.path.basename(os.path.normpath(args.resume)).partition("_")[2]
    else:
        cfg, acfg, tag = build(Config, args), build(AugConfig, args), args.tag or auto_tag(argv)
    check_norm(cfg, acfg)
    print(f"backbone {cfg.backbone}, lr {cfg.lr}, layer decay {cfg.layer_decay}, "
          f"{cfg.scheduler} <= {cfg.epochs} epochs, batch {cfg.batch_size}, device {cfg.device}")
    run_dir, _ = train_once(cfg, acfg, tag, run_dir=args.resume)
    if args.full:
        predict_test.predict_run(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
