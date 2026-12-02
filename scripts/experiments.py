# this file runs a staged hyperparameter search / ablation from a json plan (one engine for both)
# usage:  python scripts/experiments.py experiments/<plan>.json [--dry-run]
#   re-running the same command resumes: finished trials (run.json present) are reused, never retrained
# output: experiments/<plan name>/
#   plan_<time>.json  frozen copy of every plan run here (plans with the same name share the folder and its trials)
#   runs/<key>_<split>/  one ordinary run folder per trial (plot_run.py / predict_test.py work on it);
#                     <split> = fixed (the 70/20/10 split) or f<k>of<n> (CV fold k of n: another n = another split)
#   results.csv       one row per trial, appended as soon as it ends (watch it during the night); val F1 + its
#                     test-like / not-gained subsets + clean-train F1 + epochs run. Never the holdout
#   summary.json      of the last plan run: per stage candidates (mean/std F1 over folds), decision + reason,
#                     baseline before/after; at the end the final baseline + its mean epochs run
#
# plan (json):
#   name           output folder name
#   base           overrides applied to every trial (any Config/AugConfig field), e.g. {"epochs": 80}
#   folds          CV folds per candidate (1 = the fixed 70/20/10 split, no CV)
#   max_hours      no new trial starts after this; summary is still written
#   keep_weights   false -> delete model.pt after each trial (saves ~40 MB per trial)
#   promote_rule   {"min_gain": number | "fold_std", "min_folds_won": int}: when a challenger replaces the baseline
#                  (folds 1 = one run per candidate: a promote stage then needs a number > 0, e.g. the seed noise)
#   stages         list, run in order; each stage:
#     name, promote      true = search (winner becomes the baseline), false = ablation (baseline never moves)
#     grid               {param: [values]}  -> every combination, each applied on top of the current baseline
#     variants           {name: {param: value, ...}} -> coupled changes, each applied on top of the baseline
#     screen_folds       run every candidate on the first n folds only (default: folds)
#     confirm_top        then finish all folds for the best n challengers (+ the baseline) (default: all)
# rules: the holdout is never used for any decision; the test set is never touched.

# import
import argparse
import csv
import hashlib
import itertools
import json
import os
import time
import traceback
from dataclasses import asdict, fields

import numpy as np
import torch

from augmentation import AugConfig
from classifier_model import ROOT, Config, class_weights, from_dict
from train_classifier import train_once

CFG_KEYS = {f.name for f in fields(Config)}
AUG_KEYS = {f.name for f in fields(AugConfig)}
RESERVED = {"fold", "n_folds", "device", "data_dir", "test_dir"}   # set by the engine / machine, not by plans
CSV_COLS = ["time", "stage", "candidate", "key", "fold", "status", "val_f1", "val_f1_test_like", "val_f1_not_gained",
            "train_clean_f1", "epochs_run", "best_epoch", "duration_s", "overrides"]


# helpers
def norm(v):
    """json-stable value: tuples -> lists (so keys hash the same before and after a json round trip)."""
    return [norm(x) for x in v] if isinstance(v, (list, tuple)) else v


def build_configs(overrides, fold, n_folds):
    """(Config, AugConfig) from the defaults + overrides; unknown keys fail here, before the night starts."""
    bad = set(overrides) - CFG_KEYS - AUG_KEYS
    assert not bad, f"unknown parameter(s): {sorted(bad)}"
    assert not set(overrides) & RESERVED, f"set by the engine, not by plans: {sorted(set(overrides) & RESERVED)}"
    cfg = from_dict(Config, {k: v for k, v in overrides.items() if k in CFG_KEYS})
    acfg = from_dict(AugConfig, {k: v for k, v in overrides.items() if k in AUG_KEYS})
    cfg.fold, cfg.n_folds = (fold, n_folds) if n_folds > 1 else (-1, n_folds)
    return cfg, acfg


def trial_key(overrides):
    """Hash of the FULL resolved config (defaults included, fold/machine fields excluded):
    the same setting reached from different stages is trained once; changed code defaults give new keys."""
    cfg, acfg = build_configs(overrides, 0, 2)
    full = {k: v for k, v in {**asdict(cfg), **asdict(acfg)}.items() if k not in RESERVED}
    return hashlib.sha1(json.dumps(norm(full), sort_keys=True).encode()).hexdigest()[:10]


def candidates(stage, baseline):
    """[(name, overrides)]: the baseline first, then grid combinations and variants on top of it (deduplicated)."""
    out = [("baseline", dict(baseline))]
    grid = stage.get("grid", {})
    for combo in itertools.product(*grid.values()):
        change = dict(zip(grid, combo))
        out.append((",".join(f"{k}={norm(v)}" for k, v in change.items()), {**baseline, **change}))
    for name, change in stage.get("variants", {}).items():
        out.append((name, {**baseline, **change}))
    seen, unique = set(), []
    for name, ov in out:
        if (k := trial_key(ov)) not in seen: seen.add(k); unique.append((name, ov))
    return unique


def trial_result(info):
    """Numbers of a finished run for results.csv / the decisions (never the holdout: not used for choices)."""
    r, v = info["results"], info["results"]["val"]
    return {"status": "ok", "val_f1": v["weighted_f1"], "val_f1_test_like": v.get("weighted_f1_test_like"),
            "val_f1_not_gained": v.get("weighted_f1_not_gained"),
            "train_clean_f1": r.get("train_clean", {}).get("weighted_f1"),
            "epochs_run": r.get("epochs_run"), "best_epoch": r["best_epoch"]}


class Engine:
    def __init__(self, plan):
        self.plan = plan
        self.out = os.path.join(ROOT, "experiments", plan["name"])
        self.folds = plan.get("folds", 5)
        self.deadline = time.time() + 3600 * plan.get("max_hours", 1e9)
        self.rule = {"min_gain": 0.0, "min_folds_won": 1, **plan.get("promote_rule", {})}
        self.results = {}                         # (key, fold) -> {"status", "val_f1", "best_epoch"}
        self.stopped = False

    # --- trials
    def run_dir(self, key, fold):
        """fixed split -> <key>_fixed, CV -> <key>_f<k>of<n>: the key leaves the split out, the folder must not
        (fold 0 of the fixed split, of 3 folds and of 5 folds are three different splits)."""
        return os.path.join(self.out, "runs", f"{key}_" + ("fixed" if fold < 0 else f"f{fold}of{self.folds}"))

    def log(self, row):
        path = os.path.join(self.out, "results.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, CSV_COLS)
            if new: w.writeheader()
            w.writerow(row)

    def trial(self, stage, name, overrides, fold):
        """Result of one (candidate, fold): reused if finished before, else trained now (failures are logged, not raised)."""
        key = trial_key(overrides)
        if (key, fold) in self.results: return self.results[key, fold]
        d = self.run_dir(key, fold)
        done = os.path.join(d, "run.json")
        if os.path.exists(done):                                  # resume
            res = trial_result(json.load(open(done)))
        elif time.time() > self.deadline:
            self.stopped = True
            return {"status": "pending"}
        else:
            t0 = time.time()
            print(f"\n=== stage {stage} | {name} | fold {fold} | key {key}")
            try:
                cfg, acfg = build_configs(overrides, fold, self.folds)
                _, info = train_once(cfg, acfg, tag=name, run_dir=d)
                res = trial_result(info)
                if not self.plan.get("keep_weights", True): os.remove(os.path.join(d, "model.pt"))
            except Exception as e:                                # OOM, NaN, ...: log and go on with the night
                traceback.print_exc()
                os.makedirs(d, exist_ok=True)                     # the failure may come before train_once made it
                with open(os.path.join(d, "error.txt"), "w") as f: f.write(traceback.format_exc())
                res = {"status": f"failed: {type(e).__name__}"}
            finally:
                torch.cuda.empty_cache()
            self.log({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "candidate": name, "key": key,
                      "fold": fold, **res, "duration_s": round(time.time() - t0), "overrides": json.dumps(norm(overrides))})
        self.results[key, fold] = res
        return res

    def mean_or_low(self, overrides, folds):
        s = self.scores(overrides, folds)
        return s.mean() if len(s) else -1.0

    def scores(self, overrides, folds):
        r = [self.results.get((trial_key(overrides), f), {}) for f in folds]
        return np.array([x["val_f1"] for x in r if x.get("status") == "ok"])

    # --- stages
    def run_stage(self, stage, baseline):
        name, fold_ids = stage["name"], list(range(self.folds)) if self.folds > 1 else [-1]
        cands = candidates(stage, baseline)
        n_screen = min(stage.get("screen_folds", len(fold_ids)), len(fold_ids))
        for c, ov in cands:                                       # screening
            for f in fold_ids[:n_screen]: self.trial(name, c, ov, f)
        ranked = sorted(cands[1:], key=lambda c: -self.mean_or_low(c[1], fold_ids[:n_screen]))
        confirm = [cands[0]] + ranked[:stage.get("confirm_top", len(ranked))]
        for c, ov in confirm:                                     # confirmation on all folds
            for f in fold_ids[n_screen:]: self.trial(name, c, ov, f)

        table = []
        for c, ov in cands:
            s = self.scores(ov, fold_ids)
            table.append({"candidate": c, "key": trial_key(ov), "n_folds_ok": len(s),
                          "mean_f1": round(float(s.mean()), 4) if len(s) else None,
                          "std_f1": round(float(s.std()), 4) if len(s) > 1 else None,
                          "overrides": norm({k: v for k, v in ov.items() if baseline.get(k) != v})})
        decision = self.decide(stage, cands, fold_ids)
        new_baseline = decision.pop("overrides", None) if stage.get("promote", False) and decision.get("promote") else None
        self.print_stage(name, table, decision)
        return table, decision, (new_baseline if new_baseline is not None else baseline)

    def decide(self, stage, cands, fold_ids):
        """Best fully evaluated challenger vs baseline, paired by fold; promote only if it clears the rule."""
        base = self.scores(cands[0][1], fold_ids)
        full = [(c, ov, self.scores(ov, fold_ids)) for c, ov in cands[1:]]
        full = [x for x in full if len(x[2]) == len(fold_ids)]
        if len(base) < len(fold_ids) or not full:
            return {"promote": False, "reason": "not enough finished folds (time budget / failures)"}
        c, ov, s = max(full, key=lambda x: x[2].mean())
        diff = s - base
        gain, won = float(diff.mean()), int((diff > 0).sum())
        need = diff.std() if self.rule["min_gain"] == "fold_std" else float(self.rule["min_gain"])
        need_won = min(self.rule["min_folds_won"], len(fold_ids))
        ok = gain > need and won >= need_won
        reason = (f"best challenger {c}: gain {gain:+.4f} (needs > {need:.4f}), "
                  f"won {won}/{len(fold_ids)} folds (needs {need_won})")
        if not stage.get("promote", False): reason = "ablation (baseline fixed); " + reason
        return {"promote": ok, "winner": c, "gain": round(gain, 4), "folds_won": won, "reason": reason, "overrides": ov}

    @staticmethod
    def print_stage(name, table, decision):
        print(f"\n##### stage {name}")
        for r in sorted(table, key=lambda r: -(r["mean_f1"] or -1)):
            print(f"  {r['candidate'][:50]:50s}  F1 {r['mean_f1']}  ± {r['std_f1']}  ({r['n_folds_ok']} folds)")
        print(f"  -> {'PROMOTE ' + decision['winner'] if decision.get('promote') else 'keep baseline'}: {decision['reason']}")

    # --- whole plan
    def run(self):
        os.makedirs(os.path.join(self.out, "runs"), exist_ok=True)
        with open(os.path.join(self.out, f"plan_{time.strftime('%Y%m%d-%H%M%S')}.json"), "w") as f:
            json.dump(self.plan, f, indent=2)
        baseline, summary = dict(self.plan.get("base", {})), {"plan": self.plan["name"], "stages": []}
        for stage in self.plan["stages"]:
            before = dict(baseline)
            table, decision, baseline = self.run_stage(stage, baseline)
            summary["stages"].append({"name": stage["name"], "promote_stage": stage.get("promote", False),
                                      "baseline_before": norm(before), "baseline_after": norm(baseline),
                                      "candidates": table, "decision": decision})
        fold_ids = list(range(self.folds)) if self.folds > 1 else [-1]
        epochs = [self.results.get((trial_key(baseline), f), {}).get("epochs_run") for f in fold_ids]
        epochs = [e for e in epochs if e is not None]
        summary["final_baseline"] = norm(baseline)
        summary["final_mean_epochs_run"] = round(float(np.mean(epochs)), 1) if epochs else None   # time budget
        summary["stopped_by_time_budget"] = self.stopped
        with open(os.path.join(self.out, "summary.json"), "w") as f: json.dump(summary, f, indent=2)
        print(f"\nfinal baseline: {norm(baseline)}  (its runs lasted {summary['final_mean_epochs_run']} epochs on average)"
              + ("  [stopped by max_hours]" if self.stopped else ""))
        return summary


def validate(plan):
    """Fail now, not at 3 am: required keys, known parameters, every candidate builds."""
    assert "name" in plan and plan.get("stages"), "plan needs 'name' and 'stages'"
    min_gain = plan.get("promote_rule", {}).get("min_gain", 0.0)
    for st in plan["stages"]:
        if st.get("promote") and plan.get("folds", 5) == 1:   # one run per candidate: the best is often just luck
            assert isinstance(min_gain, (int, float)) and min_gain > 0, \
                f"stage {st['name']}: promote with folds 1 needs promote_rule.min_gain > 0 (e.g. the seed noise)"
        assert "name" in st and (st.get("grid") or st.get("variants")), f"stage needs 'name' and 'grid' or 'variants': {st}"
        for _, ov in candidates(st, plan.get("base", {})):
            cfg, _ = build_configs(ov, 0, plan.get("folds", 5))
            class_weights([0, 1], 2, cfg.class_weighting)          # unknown weighting mode -> KeyError now
            assert cfg.scheduler in ("plateau", "cosine"), f"unknown scheduler {cfg.scheduler!r}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="staged CV search / ablation from a json plan (resumable)")
    parser.add_argument("plan")
    parser.add_argument("--dry-run", action="store_true", help="validate the plan and list the trials, train nothing")
    args = parser.parse_args()
    plan = json.load(open(args.plan))
    validate(plan)
    if args.dry_run:
        # worst case: stages are evaluated against the plan's base (later baselines are unknown before running)
        n = 0
        for st in plan["stages"]:
            c = candidates(st, plan.get("base", {})); f = plan.get("folds", 5)
            s = min(st.get("screen_folds", f), f); k = min(st.get("confirm_top", len(c) - 1), len(c) - 1)
            m = len(c) * s + (1 + k) * (f - s); n += m
            print(f"stage {st['name']}: {len(c)} candidates (incl. baseline), up to {m} trials")
        print(f"total: up to {n} trials (fewer if a candidate equals an earlier one: those are reused)")
    else:
        Engine(plan).run()
