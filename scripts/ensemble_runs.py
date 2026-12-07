"""Average class probabilities from completed runs.

Examples:
    python scripts/ensemble_runs.py runs/<dino-run> runs/<convnextv2-run> --split val --weights 0.75 0.25
    python scripts/ensemble_runs.py runs/<dino-run> runs/<convnextv2-run> --split holdout --weights 0.75 0.25
    python scripts/ensemble_runs.py runs/<dino-run> runs/<convnextv2-run> --split submission --weights 0.75 0.25
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from classifier_model import ROOT, f1_scores


def prediction_path(run_dir, split):
    if split in ("val", "holdout"):
        path = os.path.join(run_dir, f"{split}_preds.csv")
        if os.path.exists(path):
            return path
    else:
        for path in (os.path.join(run_dir, "full", "submission_probs.csv"),
                     os.path.join(run_dir, "submission_probs.csv")):
            if os.path.exists(path):
                return path
    raise FileNotFoundError(f"no {split} probability CSV found in {run_dir}")


def ensemble_runs(run_dirs, split, weights=None, output=None):
    if len(run_dirs) < 2:
        raise ValueError("provide at least two run directories")
    if weights is None:
        weights = np.ones(len(run_dirs), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    if len(weights) != len(run_dirs) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("weights must be finite, non-negative, and match the number of runs")
    if weights.sum() <= 0:
        raise ValueError("at least one ensemble weight must be positive")
    weights /= weights.sum()

    tables = [pd.read_csv(prediction_path(run_dir, split)) for run_dir in run_dirs]
    reference = tables[0]
    if reference["id"].duplicated().any():
        raise ValueError("duplicate ids in the first predictions file")
    ids = reference["id"].tolist()
    labels = reference["label"].to_numpy() if "label" in reference else None
    class_columns = sorted((c for c in reference if c.startswith("prob_")), key=lambda c: int(c[5:]))
    if not class_columns:
        raise ValueError("prediction files must contain prob_0, prob_1, ... columns")

    probabilities = []
    for path, table in zip(run_dirs, tables):
        if table["id"].duplicated().any() or set(table["id"]) != set(ids):
            raise ValueError(f"prediction ids differ in {prediction_path(path, split)}")
        table = table.set_index("id").loc[ids]
        if not all(column in table for column in class_columns):
            raise ValueError(f"class-probability columns differ in {prediction_path(path, split)}")
        if labels is not None and ("label" not in table or not np.array_equal(labels, table["label"].to_numpy())):
            raise ValueError(f"labels differ in {prediction_path(path, split)}")
        probs = table[class_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(probs).all() or (probs < 0).any():
            raise ValueError(f"invalid probabilities in {prediction_path(path, split)}")
        row_sum = probs.sum(axis=1, keepdims=True)
        if (row_sum <= 0).any():
            raise ValueError(f"zero probability row in {prediction_path(path, split)}")
        probabilities.append(probs / row_sum)

    combined = np.average(np.stack(probabilities), axis=0, weights=weights)
    pred = combined.argmax(axis=1)
    output_table = pd.DataFrame({"id": ids, "pred": pred})
    if labels is not None:
        output_table.insert(1, "label", labels)
    output_table = pd.concat(
        [output_table, pd.DataFrame(combined, columns=class_columns)], axis=1)

    if output is None:
        output = os.path.join(run_dirs[0], f"ensemble_{split}_probs.csv")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    output_table.to_csv(output, index=False)
    report = {
        "runs": [os.path.abspath(path) for path in run_dirs],
        "split": split,
        "weights": weights.tolist(),
        "n": len(ids),
        "probabilities_csv": os.path.abspath(output),
    }
    if labels is not None:
        weighted_f1, per_class, _ = f1_scores(labels.astype(int), pred, len(class_columns))
        report |= {
            "accuracy": float(accuracy_score(labels, pred)),
            "weighted_f1": weighted_f1,
            "per_class_f1": per_class.tolist(),
        }
        print(f"{split}: accuracy {report['accuracy']:.4f}, weighted F1 {weighted_f1:.4f}")
    else:
        sample_path = os.path.join(ROOT, "dataset_original", "sample_submission.csv")
        if os.path.exists(sample_path):
            sample = pd.read_csv(sample_path)[["id"]]
            submission = sample.copy()
            submission["label"] = submission["id"].map(dict(zip(ids, pred)))
            if submission["label"].isna().any():
                raise ValueError("ensemble ids do not match sample_submission.csv")
            submission["label"] = submission["label"].astype(int)
            submission_path = os.path.splitext(output)[0].replace("_probs", "") + ".csv"
            submission.to_csv(submission_path, index=False)
            report["submission_csv"] = os.path.abspath(submission_path)
            print(f"submission saved to {submission_path}")
    report_path = os.path.splitext(output)[0] + ".json"
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(f"probabilities saved to {output}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Soft-vote class probabilities from completed runs.")
    parser.add_argument("runs", nargs="+", help="run directories containing predictions for the selected split")
    parser.add_argument("--split", choices=("val", "holdout", "submission"), default="val")
    parser.add_argument("--weights", nargs="+", type=float, help="one non-negative weight per run (normalized)")
    parser.add_argument("--output", help="probability CSV output path")
    args = parser.parse_args()
    ensemble_runs(args.runs, args.split, args.weights, args.output)
