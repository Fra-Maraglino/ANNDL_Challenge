"""Ensemble of full retrains -> a submission csv, or a teacher csv for --distill.

Each run's test probs (<run>/full/submission_probs.csv, else <run>/submission_probs.csv) are averaged inside a family,
then equally across families. Before the argmax, a rule matches test prediction shares to the train shares
(dataset_processed/labels.csv):
  prior (default)  one multiplier per class, every class's share = its train share (LB 12-08: 0.8617 -> 0.8648)
  c7               prob_7 x s, s set so class 7 = its train share (14.8%); --scale s: a fixed s instead
  none             plain argmax
--teacher writes the corrected probs, renormalized (id, prob_0..9), instead of the labels: a --distill csv.

Examples (a family = runs joined by '+'):
    python scripts/make_ens.py runs/teachers/T1.csv runs/<fold0>+runs/<fold1>+runs/<fold4> runs/<S3> runs/<vit> --rule c7 --teacher
    python scripts/make_ens.py <out>.csv runs/<student-cnx> runs/<student-vit> runs/<student-eupe> [--ref <best>.csv]
"""
import argparse
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = [f"prob_{i}" for i in range(10)]


def probs_path(run):
    for p in (os.path.join(run, "full", "submission_probs.csv"), os.path.join(run, "submission_probs.csv")):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no submission_probs.csv in {run}/full or {run}")


def family_average(fams):
    """fams: lists of run folders -> (ids, (N,10) probs): mean inside each family, then equal across families."""
    read = lambda run: pd.read_csv(probs_path(run)).set_index("id")[C]
    ids = read(fams[0][0]).index
    return ids, sum(sum(read(r).loc[ids].to_numpy() for r in f) / len(f) for f in fams) / len(fams)


def c7_scale(P, target7):
    """prob_7 multiplier so that class 7 = target7 of the argmax (bisection on [0.2, 1])."""
    lo, hi = 0.2, 1.0
    for _ in range(40):
        s = (lo + hi) / 2
        q = P.copy(); q[:, 7] *= s
        lo, hi = (s, hi) if np.mean(q.argmax(1) == 7) < target7 else (lo, s)
    return (lo + hi) / 2


def prior_multipliers(P, target):
    """One multiplier per class (max 1) so that every class's argmax share = target (fixed point, steps ^0.3)."""
    w = np.ones(10)
    for _ in range(2000):
        s = np.bincount((P * w).argmax(1), minlength=10) / len(P)
        if np.abs(s - target).max() < 0.0005:
            break
        w *= (target / np.maximum(s, 1e-4)) ** 0.3
        w /= w.max()
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("families", nargs="+", help="run folders; '+' joins the runs of one family")
    ap.add_argument("--rule", choices=["prior", "c7", "none"], default="prior")
    ap.add_argument("--scale", type=float, help="with --rule c7: fixed prob_7 scale instead of matching")
    ap.add_argument("--teacher", action="store_true", help="write renormalized corrected probs (a --distill csv)")
    ap.add_argument("--ref", help="a submission csv to count changed labels against")
    a = ap.parse_args()
    if a.scale is not None and a.rule != "c7":
        ap.error("--scale goes with --rule c7")

    ids, P = family_average([f.split("+") for f in a.families])
    train = pd.read_csv(os.path.join(ROOT, "dataset_processed", "labels.csv")).label
    target = train.value_counts(normalize=True).reindex(range(10), fill_value=0).to_numpy()
    w = np.ones(10)
    if a.rule == "prior":
        w = prior_multipliers(P, target)
    elif a.rule == "c7":
        w[7] = a.scale if a.scale is not None else c7_scale(P, target[7])
        if not a.teacher:                                  # the submitted c7 files used s to 3 decimals
            w[7] = round(w[7], 3)
    Q = P * w
    lab = Q.argmax(1)

    if a.teacher:
        Q = Q / Q.sum(1, keepdims=True)
        pd.DataFrame(Q, index=ids, columns=C).reset_index().to_csv(a.out, index=False, float_format="%.6f")
    else:
        pd.DataFrame({"id": ids, "label": lab}).to_csv(a.out, index=False)
    shares = np.bincount(lab, minlength=10) / len(lab)
    print(f"{a.out}: {len(ids)} images, {len(a.families)} families, rule {a.rule}")
    print("multipliers  " + " ".join(f"{c}:{x:.3f}" for c, x in enumerate(w)))
    print("test shares  " + " ".join(f"{c}:{x:.3f}" for c, x in enumerate(shares)))
    print("train shares " + " ".join(f"{c}:{x:.3f}" for c, x in enumerate(target)))
    if a.ref:
        ref = pd.read_csv(a.ref).set_index("id").loc[ids, "label"].to_numpy()
        print(f"differs from {a.ref} on {(lab != ref).sum()} labels ({np.mean(lab != ref):.1%})")


if __name__ == "__main__":
    main()
