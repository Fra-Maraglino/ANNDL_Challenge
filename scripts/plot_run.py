# this file draws the diagnostic plots of a training run (also called by train_classifier.py)
# usage:  python scripts/plot_run.py runs/<run> [runs/<run2> ...]   (re-draws from run.json / history.csv)
# output in the run folder (the holdout is never plotted: it is not looked at while tuning):
#   curves.png        loss, weighted F1, validation accuracy (when logged) and learning rate; checkpoint epoch marked
#   class_curves.png  val F1 per class per epoch, one small panel per class (runs logging it: from 2026-12-02)
#   val_results.png   row-normalized confusion matrix + per-class F1 with val support
#   diagnostics.png   F1 by subset | stress test | class shares (true, predicted, under stress) |
#                     F1 points lost per class | decision-bias offsets | confidence of hits vs errors
#   errors.png        the most confident wrong val predictions, as the model saw them (ungained if the run did)

# import
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")                      # files only, no window (works over ssh / in background)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# helpers
TRAIN, VAL = "#257de0", "#f47230"          # categorical slots 1-2 (blue, orange): CVD-safe pair
POS, NEG = "#257de0", "#ec4647"            # diverging poles (blue / red) for signed bars
INK, MUTED, GRID = "#333333", "#9c9c9c", "#e5e5e5"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "font.size": 9})


def _line(ax, x, y, color, label):
    ax.plot(x, y, color=color, lw=2, marker="o", ms=3, label=label)


def _hbars(ax, rows, title, xlim=(0, 1), fmt="{:.3f}"):
    """Horizontal bars, first row on top, value written at the end of each bar."""
    names, vals = [r[0] for r in rows], [r[1] for r in rows]
    ax.barh(range(len(rows)), vals, color=TRAIN, height=0.6)
    for i, v in enumerate(vals):
        ax.text(v + 0.01 * (xlim[1] - xlim[0]), i, fmt.format(v), va="center", color=INK)
    ax.set(yticks=range(len(rows)), yticklabels=names, xlim=xlim, title=title)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)


def _off(ax, text):
    ax.set_axis_off(); ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, transform=ax.transAxes)


def _val(info):
    """(all results, val results) of run.json; older runs: val results at the top level."""
    r = info["results"]
    return r, r.get("val", r)


# plots
def plot_curves(hist: pd.DataFrame, path, final=None, ema=False, selection_metric=None, selected_epoch=None):
    """Plot loss, F1, optional accuracy and lr. Mark the selected checkpoint epoch when configured."""
    metric_selected = selection_metric in {"accuracy", "loss", "f1"}
    if metric_selected:
        if selected_epoch is not None and (hist["epoch"] == selected_epoch).any():
            selected = hist.loc[hist["epoch"] == selected_epoch].iloc[0]
        elif selection_metric == "accuracy":
            selected = hist.sort_values(["val_accuracy", "val_loss"], ascending=[False, True]).iloc[0]
        elif selection_metric == "loss":
            selected = hist.sort_values(["val_loss", "val_f1"], ascending=[True, False]).iloc[0]
        else:
            selected = hist.sort_values(["val_f1", "val_loss"], ascending=[False, True]).iloc[0]
    else:
        selected = hist.loc[hist["val_f1"].idxmax()]
    last = hist.iloc[-1]
    peak_f1 = hist.loc[hist["val_f1"].idxmax()]
    val_label = "val (EMA weights)" if ema else "val"
    curves = [(key, title) for key, title in [("loss", "Cross-entropy loss"), ("f1", "Weighted F1")]
              if f"train_{key}" in hist and f"val_{key}" in hist]
    has_accuracy = "val_accuracy" in hist
    n_axes = len(curves) + int(has_accuracy) + 1
    fig, axes = plt.subplots(1, n_axes, figsize=(4.5 * n_axes, 3.6), squeeze=False)
    axes = axes[0]
    for ax, (key, title) in zip(axes, curves):
        _line(ax, hist["epoch"], hist[f"train_{key}"], TRAIN, "train (augmented, dropout on)")
        _line(ax, hist["epoch"], hist[f"val_{key}"], VAL, val_label)
        ax.axvline(selected["epoch"], color=INK, ls="--", lw=1)
        kept = selected if metric_selected else last
        ax.plot(kept["epoch"], kept[f"val_{key}"], "o", ms=10, mfc="none", mec=INK, mew=1.5)
        ax.set(title=title, xlabel="epoch")
    if has_accuracy:
        ax = axes[len(curves)]
        _line(ax, hist["epoch"], hist["val_accuracy"], VAL, val_label)
        ax.axvline(selected["epoch"], color=INK, ls="--", lw=1)
        ax.plot(selected["epoch"], selected["val_accuracy"], "o", ms=10, mfc="none", mec=INK, mew=1.5)
        ax.set(title="Validation accuracy", xlabel="epoch", ylim=(0, 1))
    if "f1" in [key for key, _ in curves]:
        f1_ax = axes[[key for key, _ in curves].index("f1")]
        if metric_selected:
            annotation = (f"selected by {selection_metric} @ ep {int(selected['epoch'])}\n"
                          f"loss {selected['val_loss']:.3f}, F1 {selected['val_f1']:.3f}"
                          + (f", acc {selected['val_accuracy']:.3f}" if "val_accuracy" in hist else "")
                          + (f", TTA {final:.3f}" if final is not None else ""))
        else:
            annotation = (f"best {peak_f1['val_f1']:.3f} @ ep {int(peak_f1['epoch'])} (info)\n"
                          f"final {last['val_f1']:.3f}"
                          + (f", TTA {final:.3f}" if final is not None else "") + " (kept)")
        f1_ax.text(0.98, 0.04, annotation, transform=f1_ax.transAxes, ha="right", va="bottom", color=INK,
                   bbox=dict(facecolor="white", edgecolor=GRID, boxstyle="round,pad=0.3"))
    handles, _ = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color=INK, ls="--", lw=1,
                       label=f"selected by val {selection_metric}" if metric_selected else "best val F1 (info)"),
                Line2D([], [], color=INK, marker="o", ms=8, mfc="none", ls="",
                       label="selected checkpoint" if metric_selected else "final epoch (kept weights)")]
    axes[0].legend(handles=handles, frameon=False)
    for ax in axes: ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if "lr" in hist:
        _line(axes[-1], hist["epoch"], hist["lr"], TRAIN, "lr")
        axes[-1].set(title="Learning rate (used in the epoch)", xlabel="epoch", yscale="log")
    else:
        axes[-1].set_axis_off()
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_class_curves(hist: pd.DataFrame, path, counts=None):
    """Val F1 of each class per epoch, small multiples (gray: weighted F1 of all classes). False if not logged."""
    cols = sorted((c for c in hist if c.startswith("val_f1_c")), key=lambda c: int(c[8:]))
    if not cols: return False
    ncol = (len(cols) + 1) // 2
    fig, axes = plt.subplots(2, ncol, figsize=(2.9 * ncol, 5.4), sharex=True, sharey=True, squeeze=False)
    for c, ax in enumerate(axes.flat):
        if c >= len(cols): ax.set_axis_off(); continue
        ax.plot(hist["epoch"], hist["val_f1"], color=MUTED, lw=1)
        ax.plot(hist["epoch"], hist[cols[c]], color=VAL, lw=1.8)
        ax.set(title=f"class {c}" + (f"  (n={counts[c]})" if counts is not None else ""), ylim=(0, 1))
        ax.text(0.97, 0.95, f"final {hist[cols[c]].iloc[-1]:.2f}", ha="right", va="top", transform=ax.transAxes,
                color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    fig.suptitle("Val F1 per class per epoch (no TTA; gray = weighted F1 of all classes)", color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return True


def plot_val(cm, per_class_f1, path):
    """Confusion matrix normalized by true class (recall on the diagonal, counts written) + per-class F1."""
    cm = np.asarray(cm); n = cm.sum(1)
    norm = cm / np.maximum(n[:, None], 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
    im = a.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(cm.shape):
        if cm[i, j]: a.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                            color="white" if norm[i, j] > 0.55 else INK)
    a.set(title="Val confusion matrix (color = share of the true class)", xlabel="predicted", ylabel="true",
          xticks=range(len(cm)), yticks=range(len(cm))); a.grid(False)
    fig.colorbar(im, ax=a, fraction=0.046)
    b.bar(range(len(cm)), per_class_f1, color=VAL, width=0.7)
    for c, (f, k) in enumerate(zip(per_class_f1, n)):
        b.text(c, f + 0.01, f"{f:.2f}\nn={k}", ha="center", va="bottom", fontsize=8, color=INK)
    b.set(title="Val F1 per class (n = val images)", xlabel="class", ylim=(0, 1.15), xticks=range(len(cm)))
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_diagnostics(info, val_preds, path):
    """Six panels from run.json (+ val_preds.csv for the confidences); panels without data say so."""
    r, v = _val(info)
    cm = np.asarray(v["confusion_matrix"]); C, N = len(cm), cm.sum()
    f1c = np.asarray(v["per_class_f1"]); share = cm.sum(1) / N
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5))

    # 1. F1 by subset: underfitting (train clean vs val), TTA, bias, the subsets closest to test
    db = r.get("decision_bias", {})
    rows = [("train, clean (no aug, no TTA)", r.get("train_clean", {}).get("weighted_f1")),
            ("val, no TTA", v.get("weighted_f1_no_tta")),
            ("val (TTA) = the score", v.get("weighted_f1")),
            ("val + decision bias (fitted on val)", db.get("val_tuned")),
            ("val, not gained", v.get("weighted_f1_not_gained")),
            (f"val, test-like (n={v.get('n_test_like')}, noisy)", v.get("weighted_f1_test_like"))]
    _hbars(ax[0, 0], [x for x in rows if x[1] is not None], "Weighted F1 by subset\n(final weights)")

    # 2. stress test: val F1 after each test-like change
    st = r.get("stress")
    if st:
        none = st["none"]["weighted_f1"]
        _hbars(ax[0, 1], [(k, s["weighted_f1"]) for k, s in st.items()], "Stress test: val F1 after test-like\n"
               "changes (no TTA; right: change vs none)", fmt="{:.3f}")
        for i, s in enumerate(st.values()):
            if i: ax[0, 1].text(0.99, i, f"{s['weighted_f1'] - none:+.3f}", ha="right", va="center", color=INK,
                                transform=ax[0, 1].get_yaxis_transform())
    else: _off(ax[0, 1], "no stress test in run.json")

    # 3. class shares: true vs predicted on val, and predicted under each stress change
    rows = [("true (val labels)", share), ("predicted (TTA)", cm.sum(0) / N)]
    rows += [(f"stress {k} (no TTA)", np.asarray(s["pred_share"])) for k, s in (st or {}).items()]
    m = np.array([x[1] for x in rows])
    a = ax[0, 2]
    a.imshow(m, cmap="Blues", vmin=0, vmax=m.max(), aspect="auto")
    for i, j in np.ndindex(m.shape):
        a.text(j, i, f"{100 * m[i, j]:.0f}", ha="center", va="center", fontsize=8,
               color="white" if m[i, j] > 0.6 * m.max() else INK)
    a.set(yticks=range(len(rows)), yticklabels=[x[0] for x in rows], xticks=range(C), xlabel="class",
          title="Class shares in %\n(true, predicted, predicted under stress)"); a.grid(False)

    # 4. F1 points lost per class: weighted F1 = sum_c share_c F1_c, so 1 - F1 = sum_c share_c (1 - F1_c)
    lost = 100 * share * (1 - f1c); order = np.argsort(-lost)
    a = ax[1, 0]
    a.bar(range(C), lost[order], color=TRAIN, width=0.7)
    for i, c in enumerate(order): a.text(i, lost[c] + 0.1, f"{lost[c]:.1f}", ha="center", va="bottom", color=INK)
    a.set(xticks=range(C), xticklabels=order, xlabel="class (largest loss first)", ylabel="F1 points",
          title=f"F1 points lost per class = share x (1 - F1)\nsum {lost.sum():.1f} = 100 x (1 - weighted F1)")
    a.grid(axis="x", visible=False)

    # 5. decision bias: per-class offsets on the log-probabilities (tuned on val)
    a = ax[1, 1]
    if db.get("bias") is not None:
        b = np.asarray(db["bias"])
        a.bar(range(C), b, color=[POS if x >= 0 else NEG for x in b], width=0.7)
        a.axhline(0, color=MUTED, lw=1)
        a.set(xticks=range(C), xlabel="class", ylabel="offset (log-prob)",
              title=f"Decision bias (tuned on val): F1 {v['weighted_f1']:.3f} -> {db['val_tuned']:.3f}\n"
                    f"blue favoured, red penalized; optimistic on val")
        a.grid(axis="x", visible=False)
    else: _off(a, "no decision bias in run.json")

    # 6. confidence of hits vs errors (val, TTA)
    a = ax[1, 2]
    if val_preds is not None:
        p = val_preds[[c for c in val_preds if c.startswith("prob_")]].to_numpy()
        conf, hit = p.max(1), (val_preds["pred"] == val_preds["label"]).to_numpy()
        bins = np.linspace(0, 1, 21)
        for mask, color, name in [(hit, TRAIN, "correct"), (~hit, VAL, "wrong")]:
            a.hist(conf[mask], bins=bins, histtype="step", lw=2, color=color,
                   label=f"{name}: n={mask.sum()}, mean {conf[mask].mean():.2f}")
        a.legend(frameon=False, loc="upper left")
        a.set(xlabel="confidence (max probability)", ylabel="val images", xlim=(0, 1),
              title=f"Val confidence (TTA), hits vs errors\n{(~hit & (conf > 0.8)).sum()} errors above 0.8")
    else: _off(a, "no val_preds.csv")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def plot_errors(info, val_preds, path, k=24):
    """Grid of the k most confident wrong val predictions, as the model saw them (ungained if the run did)."""
    import torch                                     # heavy imports only for this plot
    from torchvision.io import ImageReadMode, read_image
    from classifier_model import Config
    from sabotage import ungain
    p = val_preds[[c for c in val_preds if c.startswith("prob_")]].to_numpy()
    df = val_preds.assign(conf=p.max(1), p_true=p[np.arange(len(p)), val_preds["label"]])
    wrong = df[df["pred"] != df["label"]].nlargest(k, "conf")
    if wrong.empty: return False
    folder = os.path.join(Config().data_dir, "train")           # this machine's data, as predict_test.py does
    x = torch.stack([read_image(f"{folder}/{i}.png", ImageReadMode.RGB) for i in wrong["id"]]).float() / 255
    undo = info["config"].get("ungain", False)
    if undo: x = ungain(x)
    ncol = 6; nrow = int(np.ceil(len(wrong) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.9 * nrow), squeeze=False)
    for ax in axes.flat: ax.set_axis_off()
    for ax, img, (_, w) in zip(axes.flat, x, wrong.iterrows()):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(f"{w['id'][-5:]}  true {w['label']} -> {w['pred']}\nconf {w['conf']:.2f}, p(true) {w['p_true']:.2f}",
                     fontsize=8, color=INK)
    fig.suptitle(f"Most confident wrong val predictions ({'ungained, ' if undo else ''}as the model saw them)",
                 color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)
    return True


def plot_run(run_dir):
    """Re-draw the plots of a run folder; works mid-training too (history.csv only: curves + class curves)."""
    info_path, hist_path = os.path.join(run_dir, "run.json"), os.path.join(run_dir, "history.csv")
    if not os.path.exists(info_path) and not os.path.exists(hist_path):
        print(f"skipped {run_dir}: no run.json / history.csv (aborted before the first epoch?)")
        return False
    info = json.load(open(info_path)) if os.path.exists(info_path) else None
    hist = pd.DataFrame(info["history"]) if info else pd.read_csv(hist_path)
    out = lambda name: os.path.join(run_dir, name)
    _, v = _val(info) if info else ({}, {})
    final = v.get("weighted_f1", v.get("val_weighted_f1"))
    run_results = info["results"] if info else {}
    metric = run_results.get("selection_metric")
    selected_epoch = run_results.get("best_epoch") if metric == "accuracy" else None
    plot_curves(hist, out("curves.png"), final, ema=bool(info and info["config"].get("ema", 0)),
                selection_metric=metric, selected_epoch=selected_epoch)
    counts = np.asarray(v["confusion_matrix"]).sum(1) if info else None
    plot_class_curves(hist, out("class_curves.png"), counts)
    if info:
        plot_val(v["confusion_matrix"], v["per_class_f1"], out("val_results.png"))
        vp = pd.read_csv(out("val_preds.csv")) if os.path.exists(out("val_preds.csv")) else None
        plot_diagnostics(info, vp, out("diagnostics.png"))
        if vp is not None: plot_errors(info, vp, out("errors.png"))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="draw the plots of run folders")
    parser.add_argument("runs", nargs="+")
    for r in parser.parse_args().runs:
        if plot_run(r): print(f"plotted {r}")
