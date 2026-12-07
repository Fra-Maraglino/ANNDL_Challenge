# this file trains the classifier ONCE on the 70/20/10 split (or on CV fold k: --fold k --n_folds n, as
# experiments.py does) and saves everything about the run in its own folder
# (test-set inference + submission csv: scripts/predict_test.py, run on the saved folder)
# usage:  python scripts/train_classifier.py [--tag name] [--<any Config/AugConfig field> value ...]
#   e.g.  python scripts/train_classifier.py --tag no_weights --class_weighting none --epochs 30
#         python scripts/train_classifier.py --channels 32 64 128 --rot_p 0 --no-amp
#         python scripts/train_classifier.py --resume runs/<run>   (see "resume" below)
# output: runs/<YYYYmmdd-HHMMSS>_<tag>/
#   config.json         the settings, written first (a resume in this folder must have the same ones)
#   model.pt            FINAL weights (state_dict; EMA weights if --ema), written once when training ends
#   history.csv         per-epoch loss / F1 / val accuracy / lr      } rewritten every epoch,
#   curves.png          train vs val loss, F1, accuracy, lr          } so they can be watched while training
#   class_curves.png, val_results.png, diagnostics.png, errors.png: see plot_run.py (drawn at the end)
#   val_preds.csv       id, label, pred, prob_0..9 (bias tuning / ensembles later); holdout_preds.csv the same
#   run.json            config, aug config, data sizes + class counts, git, environment, history,
#                       val and holdout results (holdout: stored, never printed; looked at ONCE at the end:
#                       python scripts/predict_test.py runs/<run> --holdout), plus diagnostics:
#                       train_clean (fit on un-augmented train images: underfitting check),
#                       weighted_f1_not_gained (val/holdout without sabotaged images: closer to test),
#                       weighted_f1_test_like (also less noisy than half of test: the most test-like ~19%),
#                       decision_bias (per-class offsets tuned on val, checked on the holdout),
#                       stress (val F1 + predicted class shares after test-like changes: augmentation.STRESS)
# resume: a folder with model.pt + history.csv but no run.json (stopped after training, during the evaluation)
#   is only evaluated, not retrained. A run stopped DURING training restarts from epoch 1 in its folder.
#   experiments.py does this by itself; by hand: --resume <run folder> (settings from its config.json).

# import
import argparse
import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, fields, replace

import numpy as np
import pandas as pd
import torch

from augmentation import STRESS, AugConfig, GalaxyAugment, gain_balance_p
from classifier_model import (ROOT, Config, GalaxyCNN, apply_bias, count_params, evaluate, f1_scores, fit, from_dict,
                              from_saved, make_loaders, predict, prob_table, seed_everything, test_like, to_loader,
                              tune_bias)
from plot_run import plot_curves, plot_run

RUNS_DIR = os.path.join(ROOT, "runs")
MACHINE = {"device", "data_dir", "test_dir", "num_workers"}   # settings that do not change the results


# helpers
def add_flags(parser, cfg):
    """One --flag per dataclass field, typed from its default; tuples take several values."""
    for f in fields(cfg):
        v = getattr(cfg, f.name)
        if isinstance(v, bool): parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction)
        elif isinstance(v, tuple): parser.add_argument(f"--{f.name}", type=type(v[0]), nargs="+")
        else: parser.add_argument(f"--{f.name}", type=type(v))


def build(cls, args):
    """Dataclass with the defaults, overridden by the flags that were given."""
    return from_dict(cls, {f.name: getattr(args, f.name) for f in fields(cls) if getattr(args, f.name) is not None})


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
    old = json.load(open(path))
    old.setdefault("config", {}).setdefault("pseudo", "")
    diff = sorted(k for sec in now for k in set(now[sec]) | set(old.get(sec, {})) if now[sec].get(k) != old.get(sec, {}).get(k))
    if diff: raise ValueError(f"{run_dir} holds a run with other settings ({diff}): resume it with those, or use a new folder")


def load_config(run_dir):
    """(Config, AugConfig) of a run folder's config.json (machine fields: this machine's defaults)."""
    with open(os.path.join(run_dir, "config.json")) as f: c = json.load(f)
    return from_saved(Config, c["config"]), from_saved(AugConfig, c["aug_config"])


def git_info():
    run = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def env_info(device):
    return {"python": platform.python_version(), "torch": torch.__version__, "device": device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "host": platform.node()}


# training run
def stress_test(model, loader, aug, cfg: Config):
    """Weighted F1 (no TTA) + predicted class shares of a labelled loader, unchanged ("none") and after each
    test-like change of augmentation.STRESS: shows which train/test difference hurts the model."""
    y, out = np.asarray(loader.dataset.labels), {}
    for name, change in {"none": lambda x: x, **STRESS}.items():
        imgs = torch.cat([(change(x.to(cfg.device).float() / 255) * 255).round().byte().cpu()
                          for x in loader.dataset.images.split(256)])
        pred = predict(model, to_loader(imgs, y, cfg, False), aug, cfg.device, cfg.amp).argmax(1)
        out[name] = {"weighted_f1": f1_scores(y, pred, cfg.num_classes)[0],
                     "pred_share": np.round(np.bincount(pred, minlength=cfg.num_classes) / len(pred), 3).tolist()}
    return out


def train_once(cfg: Config, acfg: AugConfig, tag="", run_dir=None):
    """Train one model, save weights + run.json + val/holdout predictions in a new run folder. Returns (run_dir, info).
    run_dir: explicit folder (experiments.py, --resume); default runs/<time>_<tag>. If run_dir already holds the
    weights of a finished training (model.pt + history.csv), only the evaluation runs (resume)."""
    t0 = time.time()
    if run_dir is None: run_dir = make_run_dir(tag)
    else: os.makedirs(run_dir, exist_ok=True)
    print(f"run: {run_dir}")
    if cfg.pseudo:
        pseudo_copy = os.path.join(run_dir, "pseudo_labels.csv")
        if os.path.abspath(cfg.pseudo) != os.path.abspath(pseudo_copy):
            if not os.path.exists(pseudo_copy):
                shutil.copyfile(cfg.pseudo, pseudo_copy)
            cfg = replace(cfg, pseudo=pseudo_copy)
    check_config(run_dir, cfg, acfg)
    seed_everything(cfg.seed)
    tr, va, ho = make_loaders(cfg)
    gain_p = gain_balance_p(tr.dataset.labels, tr.dataset.gained, cfg.num_classes) if acfg.gain_balance else None
    aug = GalaxyAugment(acfg, gain_p, undo=cfg.ungain).to(cfg.device)
    model = GalaxyCNN(cfg)

    def on_epoch(h):                        # live: history.csv + curves.png are rewritten every epoch
        h.to_csv(hist_csv, index=False)
        plot_curves(h, os.path.join(run_dir, "curves.png"), ema=cfg.ema > 0,
                    selection_metric=getattr(cfg, "selection_metric", None))

    ckpt, hist_csv = os.path.join(run_dir, "model.pt"), os.path.join(run_dir, "history.csv")
    resumed = os.path.exists(ckpt) and os.path.exists(hist_csv)   # fit writes model.pt only when training ends
    if resumed:
        print("resume: training already finished in this folder (model.pt) -> evaluation only")
        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        hist = pd.read_csv(hist_csv)
    else:
        model, hist = fit(model, tr, va, cfg, aug, ckpt=ckpt, on_epoch=on_epoch)

    results, probs, C = {}, {}, cfg.num_classes              # all on the FINAL weights
    for name, loader in [("val", va), ("holdout", ho)]:      # holdout: scored once, never used for choices
        y = np.asarray(loader.dataset.labels)
        has_class0_aux = getattr(model, "class0_head", None) is not None
        if has_class0_aux:
            prediction = predict(model, loader, aug, cfg.device, cfg.amp, cfg.tta,
                                 return_class0_aux=True)
            if not isinstance(prediction, tuple):
                raise TypeError("predict did not return class-0 auxiliary scores for a model with that head")
            p, class0_aux_prob = prediction
            extra_prediction_cols = {"class0_aux_prob": class0_aux_prob}
        else:
            prediction = predict(model, loader, aug, cfg.device, cfg.amp, cfg.tta)
            if isinstance(prediction, tuple):
                raise TypeError("predict returned unexpected class-0 auxiliary scores")
            p, extra_prediction_cols = prediction, {}
        results[name], probs[name] = evaluate(y, p, C), (p, y)
        g, t = loader.dataset.gained, test_like(loader.dataset, cfg.device)   # test has no sabotaged images
        results[name]["weighted_f1_not_gained"] = f1_scores(y[~g], p[~g].argmax(1), C)[0]
        results[name]["weighted_f1_test_like"] = f1_scores(y[t], p[t].argmax(1), C)[0]
        results[name]["n_test_like"] = int(t.sum())
        if cfg.tta:                                          # same model without TTA: shows what TTA adds
            results[name]["weighted_f1_no_tta"] = evaluate(y, predict(model, loader, aug, cfg.device, cfg.amp),
                                                           cfg.num_classes)["weighted_f1"]
        prob_table(loader.dataset.ids, p, label=y, pred=p.argmax(1), **extra_prediction_cols).to_csv(
            os.path.join(run_dir, f"{name}_preds.csv"), index=False)
    d = tr.dataset                                           # un-augmented, eval mode, no TTA: how well it fits
    results["train_clean"] = evaluate(np.asarray(d.labels), predict(model, to_loader(d.images, d.labels, cfg, False),
                                                                     aug, cfg.device, cfg.amp), cfg.num_classes)
    results["stress"] = stress_test(model, va, aug, cfg)
    b = tune_bias(*probs["val"], C)                          # fitted on val, honest check on the holdout
    results["decision_bias"] = {"bias": b.round(3).tolist(),
                                "val_tuned": f1_scores(probs["val"][1], apply_bias(probs["val"][0], b), C)[0],
                                "holdout": f1_scores(probs["holdout"][1], apply_bias(probs["holdout"][0], b), C)[0]}
    selection_metric = getattr(cfg, "selection_metric", None)
    if selection_metric == "accuracy":
        selected = hist.sort_values(["val_accuracy", "val_loss"], ascending=[False, True]).iloc[0]
    elif selection_metric == "loss":
        selected = hist.sort_values(["val_loss", "val_f1"], ascending=[True, False]).iloc[0]
    elif selection_metric == "f1":
        selected = hist.sort_values(["val_f1", "val_loss"], ascending=[False, True]).iloc[0]
    elif selection_metric is None:
        selected = hist.loc[hist["val_f1"].idxmax()]
    else:
        raise ValueError(f"unsupported selection_metric: {selection_metric!r}; choose accuracy, loss, or f1")
    best_accuracy = hist.loc[hist["val_accuracy"].idxmax()] if "val_accuracy" in hist else None
    best_f1 = hist.loc[hist["val_f1"].idxmax()]
    epoch_results = {
        "best_epoch": int(selected["epoch"]),
        "best_epoch_metric": selection_metric or "weighted_f1",
        "best_epoch_val_accuracy": float(best_accuracy["val_accuracy"]) if best_accuracy is not None else None,
        "best_epoch_val_f1": float(best_f1["val_f1"]),
    }
    if selection_metric is not None:
        epoch_results["selection_metric"] = selection_metric
        epoch_results["selected_epoch_val_accuracy"] = float(selected["val_accuracy"])
        epoch_results["selected_epoch_val_loss"] = float(selected["val_loss"])
        epoch_results["selected_epoch_val_f1"] = float(selected["val_f1"])

    info = {
        "tag": tag, "run_dir": run_dir,
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
        "git": git_info(), "env": env_info(cfg.device),
        "config": asdict(cfg), "aug_config": asdict(acfg),
        "model": {"class": type(model).__name__, "params": count_params(model)},
        "data": {f"{k}_class_counts": np.bincount(l.dataset.labels, minlength=cfg.num_classes).tolist()
                 for k, l in [("train", tr), ("val", va), ("holdout", ho)]}
                | {f"n_{k}": len(l.dataset) for k, l in [("train", tr), ("val", va), ("holdout", ho)]}
                | {"train_gained_share": float(tr.dataset.gained.mean()), "gain_balance_p": gain_p,
                   "n_pseudo": len(pd.read_csv(cfg.pseudo)) if cfg.pseudo else 0},
        "results": epoch_results | {"epochs_run": len(hist), **results},
        "resumed_from_weights": resumed,    # True: trained in an earlier call, only evaluated now (duration_s = eval)
        "history": hist.to_dict("records"),
    }

    info["duration_s"] = round(time.time() - t0, 1)
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    try:
        plot_run(run_dir)                   # every plot, from the files just written
    except Exception as e:                  # a plot must not turn a finished run into a failed trial
        print(f"plots failed ({type(e).__name__}: {e}); the run is saved, redraw with: python scripts/plot_run.py {run_dir}")
    tta = lambda r: f" (no TTA {r['weighted_f1_no_tta']:.4f})" if "weighted_f1_no_tta" in r else ""
    weight_label = "selected weights" if selection_metric is not None else "final weights"
    print(f"weighted F1, {weight_label}:  val {results['val']['weighted_f1']:.4f}{tta(results['val'])}"
          f"  not gained {results['val']['weighted_f1_not_gained']:.4f}"
          f"  test-like {results['val']['weighted_f1_test_like']:.4f} (n={results['val']['n_test_like']})"
          f"  train clean {results['train_clean']['weighted_f1']:.4f}")
    if selection_metric is not None:
        print(f"selected by validation {selection_metric}: epoch {int(selected['epoch'])}, "
              f"loss {selected['val_loss']:.4f}, F1 {selected['val_f1']:.4f}, "
              f"accuracy {selected['val_accuracy']:.4f}")
    else:
        print(f"validation accuracy, final weights: {results['val']['accuracy']:.4f}"
              f"  (val peaked at epoch {int(best_f1['epoch'])}: F1 {best_f1['val_f1']:.4f})")
    print("stress (val, no TTA):  " + "  ".join(f"{k} {v['weighted_f1']:.4f}" for k, v in results["stress"].items()))
    db = results["decision_bias"]
    print(f"decision bias (tuned on val): val {db['val_tuned']:.4f} (fitted there, optimistic; the holdout decides,"
          f" once at the end: predict_test.py --holdout)")
    print(f"  -> {run_dir}")
    return run_dir, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train once on the 70/20/10 split (or a CV fold); every Config/AugConfig "
                                                 "field is a flag")
    parser.add_argument("--tag", default="", help="short name appended to the run folder")
    parser.add_argument("--resume", metavar="RUN_DIR", help="finish a run stopped after its training (model.pt, no "
                        "run.json): evaluation only; settings from its config.json (else from the flags, which must match)")
    add_flags(parser, Config()); add_flags(parser, AugConfig())
    args = parser.parse_args()
    if not args.resume:
        train_once(build(Config, args), build(AugConfig, args), args.tag)
    elif os.path.exists(os.path.join(args.resume, "run.json")):
        print(f"{args.resume} is complete already (run.json): nothing to resume")
    else:
        has_cfg = os.path.exists(os.path.join(args.resume, "config.json"))
        given = [f.name for c in (Config, AugConfig) for f in fields(c) if getattr(args, f.name) is not None]
        if not has_cfg: print("no config.json in the folder: using the flags, they must match the original run")
        elif given: print(f"flags {given} ignored: the settings come from the folder's config.json")
        cfg, acfg = load_config(args.resume) if has_cfg else (build(Config, args), build(AugConfig, args))
        train_once(cfg, acfg, args.tag, run_dir=args.resume)
