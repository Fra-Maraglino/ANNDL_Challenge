"""Calibrate class-0 auxiliary-logit fusion from out-of-fold predictions."""

import argparse
import json
import os

import numpy as np
import pandas as pd

from classifier_model import apply_class0_fusion, f1_scores


def load_run_predictions(run_dir, split):
    with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as f:
        info = json.load(f)
    config = info["config"]
    prediction_path = os.path.join(run_dir, f"{split}_preds.csv")
    if not os.path.exists(prediction_path):
        raise FileNotFoundError(f"missing {split} predictions: {prediction_path}")
    table = pd.read_csv(prediction_path)
    if "class0_aux_prob" not in table:
        raise ValueError(f"{prediction_path} has no class0_aux_prob; retrain with class0_aux_weight > 0")
    num_classes = int(config["num_classes"])
    probability_columns = [f"prob_{i}" for i in range(num_classes)]
    required = {"id", "label", "class0_aux_prob", *probability_columns}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"{prediction_path} is missing columns: {missing}")
    if table["id"].duplicated().any():
        raise ValueError(f"{prediction_path} contains duplicate IDs")
    if table[["label", "class0_aux_prob", *probability_columns]].isna().any().any():
        raise ValueError(f"{prediction_path} contains missing prediction values")
    return info, table, table[probability_columns].to_numpy(dtype=np.float64), \
        table["class0_aux_prob"].to_numpy(dtype=np.float64), table["label"].to_numpy(dtype=np.int64)


def compatible_signature(info):
    config = {key: value for key, value in info["config"].items() if key != "fold"}
    return json.dumps({"config": config, "aug_config": info["aug_config"]}, sort_keys=True, default=str)


def metrics(y, probs):
    weighted_f1, per_class_f1, _ = f1_scores(y, probs.argmax(axis=1), probs.shape[1])
    return float(weighted_f1), float(per_class_f1[0])


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Tune class-0 auxiliary fusion on complete out-of-fold validation predictions")
    parser.add_argument("fold_runs", nargs="+", help="run directories for every CV validation fold")
    parser.add_argument("--output", required=True, help="write class0_fusion.json here (normally a target run dir)")
    parser.add_argument("--holdout-run", help="optional run dir used only to report final holdout metrics")
    parser.add_argument("--max-global-f1-drop", type=float, default=0.005,
                        help="maximum allowed weighted-F1 loss versus raw OOF predictions (default: 0.005)")
    args = parser.parse_args(argv)
    if not np.isfinite(args.max_global_f1_drop) or args.max_global_f1_drop < 0:
        parser.error("--max-global-f1-drop must be finite and non-negative")

    oof_probs, oof_aux, oof_labels = [], [], []
    signatures, folds, n_folds = set(), [], set()
    expected_ids, expected_holdout_ids = set(), None
    num_classes = None
    for run_dir in args.fold_runs:
        info, table, probs, aux, labels = load_run_predictions(run_dir, "val")
        config = info["config"]
        fold, fold_count = int(config["fold"]), int(config["n_folds"])
        if fold < 0:
            raise ValueError(f"{run_dir} is not a CV run (config.fold={fold})")
        if config.get("class0_aux_weight", 0) <= 0 or config.get("class0_hard_neg_weight", 0) <= 0:
            raise ValueError(
                f"{run_dir} must train both class0_aux_weight and class0_hard_neg_weight above zero")
        signatures.add(compatible_signature(info))
        folds.append(fold)
        n_folds.add(fold_count)
        num_classes = int(config["num_classes"]) if num_classes is None else num_classes
        if probs.shape[1] != num_classes:
            raise ValueError("the fold runs have different numbers of classes")
        ids = set(table["id"].astype(str))
        overlap = expected_ids & ids
        if overlap:
            raise ValueError(f"validation IDs overlap across fold runs; example: {next(iter(overlap))}")
        expected_ids.update(ids)
        holdout_path = os.path.join(run_dir, "holdout_preds.csv")
        if not os.path.exists(holdout_path):
            raise FileNotFoundError(f"missing holdout predictions: {holdout_path}")
        holdout_table = pd.read_csv(holdout_path, usecols=["id"])
        if holdout_table["id"].duplicated().any():
            raise ValueError(f"{holdout_path} contains duplicate IDs")
        holdout_ids = set(holdout_table["id"].astype(str))
        if expected_holdout_ids is None:
            expected_holdout_ids = holdout_ids
        elif holdout_ids != expected_holdout_ids:
            raise ValueError("fold runs do not share the same fixed holdout set")
        if ids & holdout_ids:
            raise ValueError(f"{run_dir} validation IDs overlap its holdout IDs")
        oof_probs.append(probs)
        oof_aux.append(aux)
        oof_labels.append(labels)

    if len(signatures) != 1:
        raise ValueError("fold runs must use identical training and augmentation configurations")
    if len(n_folds) != 1:
        raise ValueError("fold runs disagree on n_folds")
    required_folds = set(range(next(iter(n_folds))))
    if set(folds) != required_folds or len(folds) != len(required_folds):
        raise ValueError(f"provide exactly one run for every fold {sorted(required_folds)}; received {sorted(folds)}")

    probs = np.concatenate(oof_probs)
    aux = np.concatenate(oof_aux)
    labels = np.concatenate(oof_labels)
    if not np.isfinite(probs).all() or not np.isfinite(aux).all():
        raise ValueError("OOF predictions contain non-finite values")
    if (probs < 0).any() or (probs > 1).any() or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("main OOF predictions must be normalized probabilities")
    if (aux < 0).any() or (aux > 1).any():
        raise ValueError("class0_aux_prob values must be in [0, 1]")

    baseline_weighted, baseline_class0 = metrics(labels, probs)
    best = (0.0, 0.0, baseline_weighted, baseline_class0)
    gammas = np.linspace(0.0, 2.0, 11)
    biases = np.linspace(-1.0, 1.0, 11)
    for weight in gammas:
        for bias in biases:
            candidate_probs = apply_class0_fusion(probs, aux, weight, bias)
            weighted, class0 = metrics(labels, candidate_probs)
            if weighted < baseline_weighted - args.max_global_f1_drop - 1e-12:
                continue
            candidate = (float(weight), float(bias), weighted, class0)
            if (candidate[3], candidate[2], -abs(candidate[0]), -abs(candidate[1])) > (
                best[3], best[2], -abs(best[0]), -abs(best[1])
            ):
                best = candidate

    weight, bias, fused_weighted, fused_class0 = best
    calibration = {
        "weight": weight,
        "bias": bias,
        "positive_class": 0,
        "objective": "maximize class-0 F1 within the configured weighted-F1 tolerance",
        "max_global_f1_drop": args.max_global_f1_drop,
        "oof_rows": int(len(labels)),
        "oof_class0_rows": int((labels == 0).sum()),
        "oof_weighted_f1_before": baseline_weighted,
        "oof_weighted_f1_after": fused_weighted,
        "oof_class0_f1_before": baseline_class0,
        "oof_class0_f1_after": fused_class0,
        "folds": sorted(folds),
        "source_runs": [os.path.abspath(path) for path in args.fold_runs],
    }

    if args.holdout_run:
        holdout_info, holdout_table, holdout_probs, holdout_aux, holdout_labels = load_run_predictions(
            args.holdout_run, "holdout")
        if compatible_signature(holdout_info) != next(iter(signatures)):
            raise ValueError("--holdout-run must match the fold runs' training and augmentation configuration")
        if set(holdout_table["id"].astype(str)) != expected_holdout_ids:
            raise ValueError("--holdout-run must use the same fixed holdout IDs as the fold runs")
        holdout_before = metrics(holdout_labels, holdout_probs)
        holdout_after = metrics(
            holdout_labels, apply_class0_fusion(holdout_probs, holdout_aux, weight, bias))
        print(f"holdout weighted/class-0 F1: {holdout_before[0]:.4f}/{holdout_before[1]:.4f} -> "
              f"{holdout_after[0]:.4f}/{holdout_after[1]:.4f} (reported only; not used for tuning)")

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=2)
    print(f"OOF rows: {len(labels)}; class 0 rows: {(labels == 0).sum()}")
    print(f"weighted F1: {baseline_weighted:.4f} -> {fused_weighted:.4f}; "
          f"class-0 F1: {baseline_class0:.4f} -> {fused_class0:.4f}")
    print(f"class0 fusion weight={weight:.3f}, bias={bias:.3f}; saved {output}")


if __name__ == "__main__":
    main()
