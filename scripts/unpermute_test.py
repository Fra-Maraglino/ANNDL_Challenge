"""Test images with shuffled colour channels -> detect each test image's channel order and restore it (CPU, ~2 min).
~35% of the test images have their RGB channels in one of the 5 wrong orders (~7% each); the train images have the
natural order. dataset_original/ is only read.

Detector: each channel holds one band (g, r, z) with its own fingerprint. Per image and channel: sky level, sky noise,
bright-pixel level, core level, share of bright pixels where the channel is the max / the min, bright-pixel high-pass
energy, 99th percentile. Permuting an image = permuting these columns, so a gradient-boosting classifier learns the
6 orders from the cleaned train images with every order applied (5-fold CV by image).

-> dataset_processed/test_perm.csv (id, perm = the order the test image has, conf, p_<order>)
   dataset_processed/test_unperm/<id>.png (all test images, natural channel order)
usage: python scripts/unpermute_test.py [--restore-only: no detection, restore with the orders in test_perm.csv]"""
import argparse, itertools, os
from multiprocessing import Pool
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST, OUT = f"{ROOT}/dataset_original/test", f"{ROOT}/dataset_processed/test_unperm"
ORDERS = list(itertools.permutations(range(3)))      # observed[..., j] = natural[..., order[j]]
NAME = lambda o: "".join("RGB"[i] for i in o)


class Pngs(Dataset):
    def __init__(self, paths): self.paths = paths
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        return torch.from_numpy(np.asarray(Image.open(self.paths[i]).convert("RGB")).copy()).permute(2, 0, 1).float()


def fingerprints(paths):
    """(N, 8 stats, 3 channels) per image, 0-255 units."""
    out = []
    for x in DataLoader(Pngs(paths), batch_size=128, num_workers=4):
        hp = x - F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
        lum = x.mean(1)
        sky = lum.flatten(1).median(1).values[:, None, None]
        skym, bright = lum < sky + 6, lum > sky + 30

        def masked_median(v, m):
            v = v.flatten(2).clone(); v[~m.flatten(1)[:, None].expand_as(v)] = float("nan")
            return v.nanmedian(2).values.nan_to_num(0)

        def masked_mean(v, m):
            m = m.flatten(1)[:, None].float(); return (v.flatten(2) * m).sum(2) / m.sum(2).clamp_min(1)

        is_max = (x == x.max(1, keepdim=True).values).float(); is_min = (x == x.min(1, keepdim=True).values).float()
        core = slice(112, 144)
        out.append(torch.stack([masked_median(x, skym), masked_median(hp.abs(), skym), masked_mean(x, bright),
                                x[:, :, core, core].flatten(2).mean(2), masked_mean(is_max, bright),
                                masked_mean(is_min, bright), masked_mean(hp.abs(), bright),
                                x.flatten(2).quantile(0.99, dim=2)], 1))
    return torch.cat(out).numpy()


def features(S):
    """channel stats + their pairwise differences, in the channel order of S."""
    d = np.concatenate([S[:, :, [0]] - S[:, :, [1]], S[:, :, [1]] - S[:, :, [2]], S[:, :, [0]] - S[:, :, [2]]], 2)
    return np.concatenate([S.reshape(len(S), -1), d.reshape(len(S), -1)], 1)


def restore(args):
    i, perm = args
    x = np.asarray(Image.open(f"{TEST}/{i}.png").convert("RGB"))
    if perm != "RGB": x = x[..., np.argsort(["RGB".index(c) for c in perm])]
    Image.fromarray(np.ascontiguousarray(x)).save(f"{OUT}/{i}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--restore-only", action="store_true", help="no detection: restore with dataset_processed/"
                    "test_perm.csv as it is (the tracked orders every model used)")
    if ap.parse_args().restore_only:
        res = pd.read_csv(f"{ROOT}/dataset_processed/test_perm.csv")
    else:
        res = detect()
    os.makedirs(OUT, exist_ok=True)
    with Pool(8) as pool: pool.map(restore, list(zip(res.id, res.perm)), chunksize=64)
    print(f"{len(res)} images -> {OUT} ({(res.perm != 'RGB').sum()} re-ordered)")


def detect():
    """Channel order of every test image -> dataset_processed/test_perm.csv (the table)."""
    torch.set_num_threads(8)
    train_ids = pd.read_csv(f"{ROOT}/dataset_processed/labels.csv")["id"]
    test_ids = sorted(f[:-4] for f in os.listdir(TEST) if f.endswith(".png"))
    S_tr = fingerprints([f"{ROOT}/dataset_original/train/{i}.png" for i in train_ids])
    S_te = fingerprints([f"{TEST}/{i}.png" for i in test_ids])
    n = len(S_tr)
    X = np.concatenate([features(S_tr[:, :, list(o)]) for o in ORDERS])
    y, groups = np.repeat(np.arange(6), n), np.tile(np.arange(n), 6)
    clf = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=0)
    oof = np.zeros((len(X), 6))
    for a, b in GroupKFold(5).split(X, y, groups):
        oof[b] = clf().fit(X[a], y[a]).predict_proba(X[b])
    print(f"detector CV accuracy (train images x 6 orders): {(oof.argmax(1) == y).mean():.4f}")
    p = clf().fit(X, y).predict_proba(features(S_te))
    res = pd.DataFrame({"id": test_ids, "perm": [NAME(ORDERS[k]) for k in p.argmax(1)], "conf": p.max(1).round(4)})
    for k, o in enumerate(ORDERS): res[f"p_{NAME(o)}"] = p[:, k].round(4)
    res.to_csv(f"{ROOT}/dataset_processed/test_perm.csv", index=False)
    print("test channel orders (%):", (res.perm.value_counts(normalize=True) * 100).round(1).to_dict(),
          f"| confidence < 0.7: {(res.conf < 0.7).sum()} images")
    return res


if __name__ == "__main__":
    main()
