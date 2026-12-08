"""Test probabilities of saved full retrains on another test folder, no training (TTA and amp as in each run).
Reads <run>/full/model.pt -> <out>/<run name>/full/submission_probs.csv (make_ens.py reads that folder like a run).
usage: python scripts/predict_saved.py <run> [<run> ...] [--test-dir dataset_processed/test_unperm] [--out runs/unperm]
       [--limit N: smoke test on the first N images, nothing written]"""
import argparse, os, time
import torch
import finetune  # noqa: F401  (wiring: timm backbones, FTConfig in load_run)
import predict_test
from augmentation import GalaxyAugment
from classifier_model import ROOT, load_images, predict_columns, prob_table, to_loader


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--test-dir", default=os.path.join(ROOT, "dataset_processed", "test_unperm"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "unperm"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ids = sorted(f[:-4] for f in os.listdir(a.test_dir) if f.endswith(".png"))[:a.limit]
    images = load_images(ids, a.test_dir)
    print(f"{len(ids)} test images from {a.test_dir}, device {dev}", flush=True)
    for run in a.runs:
        t, run = time.time(), run.rstrip("/")
        cfg, acfg, _ = predict_test.load_run(run, dev)
        model = predict_test.load_model(cfg, os.path.join(run, "full"), dev)
        loader = to_loader(images, None, cfg, False, ids=ids)
        probs, extra = predict_columns(model, loader, GalaxyAugment(acfg).to(dev), dev, cfg.amp, cfg.tta)
        if a.limit:
            print(f"{run}: smoke test ok {probs.shape}", flush=True)
        else:
            out = os.path.join(a.out, os.path.basename(run), "full"); os.makedirs(out, exist_ok=True)
            prob_table(ids, probs, **extra).to_csv(os.path.join(out, "submission_probs.csv"), index=False)
            print(f"{run}: -> {out}/submission_probs.csv ({time.time() - t:.0f} s)", flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
