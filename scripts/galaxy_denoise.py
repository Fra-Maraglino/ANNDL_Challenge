"""Sabotage analysis + the Lee denoiser (EXPERIMENT: kept only if it wins the raw-vs-cleaned ablation).

The sabotage model and ungain() live in sabotage.py; this file fits/checks them on the duplicate pairs and
compares the cleaners. Every copy (also the "clean" twin) carries its own ~3/255 Gaussian noise.
  ungain() (sabotage.py): divides the estimated gain out -> sky, contrast and noise back to normal, no smoothing
  galaxy_denoise():       Lee filter + sky-only colour + black sky (smooths; tuned by eye)

Run (from the repo root, GPU used when available):
  python scripts/galaxy_denoise.py show  [--per-class 2] [--seed 0] [--rows 5] [--out fig.png]   visual check of galaxy_denoise
  python scripts/galaxy_denoise.py pairs [--out fig.png]       fit the sabotage on the pairs, test the generator and ungain
  python scripts/galaxy_denoise.py dist  [--n-test 3000] [--out fig.png]   noise / sky distribution: train vs test, raw vs cleaned
"""
import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, read_image

from sabotage import BORDER, GAIN_GATE, estimate_gain, mad, noise_level, sabotage, sky_level, ungain

# ---------------------------------------------------------------- parameters

# galaxy_denoise (Lee)
OBJ_K = 4.0          # object = blurred Y > sky level + OBJ_K * sigma_y
OBJ_BLUR = 1.0       # Gaussian sigma (px) on Y before thresholding: a single noisy pixel is not an object
OBJ_GROW = 2         # px of dilation around each object (its halo)
LEE_K = 7            # Lee window (px)
SKY_PASSES = 2       # Lee passes on the sky: strong
OBJ_PASSES = 1       # Lee passes on objects: 1 keeps the bulge / arm contrast (2 softens it)
COLOR_SIGMA = 10.0   # Gaussian sigma (px) of the sky colour smoothing

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root (scripts/ is one level down)
ORIG_DIR = os.path.join(ROOT, "dataset_original")
OUT_DIR = os.path.join(ROOT, "dataset_processed")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 64

# JPEG / PIL YCbCr, full range, Cb/Cr centred at 0.5
RGB2YCC = torch.tensor([[0.299, 0.587, 0.114],
                        [-0.168736, -0.331264, 0.5],
                        [0.5, -0.418688, -0.081312]])
YCC2RGB = torch.linalg.inv(RGB2YCC)
YCC_OFFSET = torch.tensor([0.0, 0.5, 0.5]).view(3, 1, 1)


# ---------------------------------------------------------------- helpers (one image, (C,H,W))

def rgb_to_ycc(x):
    """(3,H,W) RGB in [0, 1] -> (3,H,W) YCbCr."""
    return torch.einsum("ij,jhw->ihw", RGB2YCC, x) + YCC_OFFSET


def ycc_to_rgb(x):
    """(3,H,W) YCbCr -> (3,H,W) RGB (not clipped)."""
    return torch.einsum("ij,jhw->ihw", YCC2RGB, x - YCC_OFFSET)


def blur(x, sigma):
    """Gaussian blur of a (C,H,W) or (H,W) tensor: separable (rows then columns), kernel +-4 sigma (as scipy's
    gaussian_filter); torch "reflect" padding = scipy mode "mirror" (scipy's default "reflect" repeats the edge px)."""
    if x.dim() == 2:
        return blur(x[None], sigma)[0]
    r = math.ceil(4 * sigma)
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=x.dtype) / sigma) ** 2)
    g = (g / g.sum()).view(1, 1, 1, -1).repeat(x.shape[0], 1, 1, 1)          # (C,1,1,K), per channel
    y = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="reflect"), g, groups=x.shape[0])
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), g.transpose(2, 3), groups=x.shape[0])[0]


def border_stats(img):
    """(H,W) -> (median, robust std) of the outer BORDER px frame."""
    b = torch.cat([img[:BORDER].flatten(), img[-BORDER:].flatten(),
                   img[:, :BORDER].flatten(), img[:, -BORDER:].flatten()])
    return b.median(), 1.4826 * mad(b) + 1e-4


def high_pass(x):
    """(C,H,W) -> each pixel minus its 3x3 mean."""
    return x - F.avg_pool2d(x[None], 3, stride=1, padding=1, count_include_pad=False)[0]


def noise_std(img, mask):
    """(H,W) -> noise std from the high-pass on mask pixels (white noise: std(hp) ~ 0.943 std)."""
    return 1.4826 * mad(high_pass(img[None])[0][mask]) / 0.943


def object_mask(Y, sigma_y):
    """(H,W) Y -> soft mask (H,W) in [0, 1] of every source clearly above the sky."""
    Yb = blur(Y, OBJ_BLUR)
    level, _ = border_stats(Yb)
    hard = (Yb > level + OBJ_K * sigma_y).float()
    # dilation by OBJ_GROW px with a diamond (|dy| + |dx| <= OBJ_GROW, 4-connected growth)
    d = torch.arange(-OBJ_GROW, OBJ_GROW + 1).abs()
    diamond = ((d[:, None] + d[None, :]) <= OBJ_GROW).float()[None, None]
    hard = (F.conv2d(hard[None, None], diamond, padding=OBJ_GROW)[0, 0] > 0).float()
    return blur(hard, 1.0).clamp(0, 1)


def lee(x, noise_var, k=LEE_K):
    """Lee filter, (C,H,W) -> (C,H,W). noise_var: scalar noise variance."""
    xp = F.pad(x[None], (k // 2,) * 4, mode="reflect")
    mean = F.avg_pool2d(xp, k, stride=1)[0]
    var = (F.avg_pool2d(xp ** 2, k, stride=1)[0] - mean ** 2).clamp_min(0)
    w = ((var - noise_var) / var.clamp_min(1e-10)).clamp(0, 1)   # 0 = only noise, 1 = real structure
    return mean + w * (x - mean)


def smooth_where(c, weight, sigma=COLOR_SIGMA):
    """Normalized convolution: Gaussian average of c (H,W) using only pixels where weight (H,W) is 1."""
    num, den = blur(c * weight, sigma), blur(weight, sigma)
    fallback = c[weight > 0.5].median() if (weight > 0.5).any() else torch.tensor(0.5)
    return torch.where(den > 1e-3, num / den.clamp_min(1e-3), fallback)


# ---------------------------------------------------------------- galaxy_denoise (one image)

def galaxy_denoise(x, return_sky=False):
    """(3,H,W) float RGB in [0, 1] -> denoised (3,H,W) float RGB in [0, 1]. CPU.

    1. RGB -> YCbCr. The noise is mostly in Y (brightness), less in Cb/Cr (colour).
    2. Noise level sigma_y: robust std of the high-pass of Y on background pixels.
    3. Object mask: every source clearly above the sky, Y lightly blurred, > sky + OBJ_K * sigma_y,
       dilated and softened.
    4. Brightness: Lee filter on Y,  out = mean + W * (x - mean),  W = (var - noise_var) / var:
       flat noise -> W ~ 0 -> local mean; real structure -> W ~ 1 -> kept.
       Sky: SKY_PASSES passes (strong). Objects: OBJ_PASSES pass (keeps bulge / arm contrast).
    5. Colour: on the sky, Cb/Cr replaced by a smooth colour computed only from sky pixels.
    6. Black sky: per channel, x' = (x - b) / (1 - b), b = median of the sky.
    return_sky: also return the soft sky mask (H,W), 1 = pure background.
    """
    ycc = rgb_to_ycc(x)
    Y = ycc[0]
    level, s = border_stats(Y)
    sigma_y = noise_std(Y, Y < level + 3 * s)
    objects = object_mask(Y, sigma_y)
    sky = 1 - objects

    Ysky, Yobj = Y[None], Y[None]
    for _ in range(SKY_PASSES):
        Ysky = lee(Ysky, sigma_y ** 2)
    for _ in range(OBJ_PASSES):
        Yobj = lee(Yobj, sigma_y ** 2)
    Yd = objects * Yobj + sky * Ysky

    sky_px = sky > 0.5
    Cs = torch.stack([smooth_where(ycc[c], sky_px.float()) for c in (1, 2)])
    C = ycc[1:] + sky * (Cs - ycc[1:])
    out = ycc_to_rgb(torch.cat([Yd, C]))

    ref = out[:, sky_px] if sky_px.any() else out.flatten(1)
    b = ref.median(dim=1).values.view(3, 1, 1)
    out = ((out - b) / (1 - b).clamp_min(1e-3)).clamp(0, 1)
    return (out, sky) if return_sky else out


def galaxy_denoise_batch(x):
    """(B,3,H,W) on any device -> galaxy_denoise per image (CPU), back on x's device."""
    return torch.stack([galaxy_denoise(img) for img in x.cpu()]).to(x.device)


# ---------------------------------------------------------------- data

def load(paths):
    """list of png paths -> (N,3,H,W) uint8, CPU."""
    return torch.stack([read_image(p, ImageReadMode.RGB) for p in paths])


def batches(paths, size=BATCH):
    """Yield (B,3,H,W) float [0, 1] on DEVICE, read from disk in chunks."""
    for s in range(0, len(paths), size):
        yield load(paths[s:s + size]).to(DEVICE).float() / 255


def find_pairs(min_r2=0.95):
    """Clean/noisy duplicate pairs: every noisier copy (cleaning.csv bucket > 0) matched to its most
    similar kept image (32x32 thumbnail cosine), then a per-channel fit noisy ~ g * clean + l on
    unclipped pixels. Keeps pixel-aligned pairs (fit R^2 > min_r2; drops zoomed / colour-swapped copies).
    Returns a DataFrame: noisy, clean, sim, g, l, r2, sd (residual std per channel)."""
    flags = pd.read_csv(f"{OUT_DIR}/cleaning.csv")
    noisy = flags.loc[flags["bucket"] > 0, "id"].tolist()
    pool = flags.loc[(flags["bucket"] == 0) & (flags["aliens"] == 0) & (flags["anomaly"] == 0), "id"].tolist()
    path = lambda i: f"{ORIG_DIR}/train/{i}.png"

    def thumbs(ids):
        t = torch.cat([F.interpolate(x.mean(1, keepdim=True), size=32, mode="area").flatten(1)
                       for x in batches([path(i) for i in ids], 256)])
        t = t - t.mean(1, keepdim=True)
        return t / t.norm(dim=1, keepdim=True).clamp_min(1e-6)

    sim, j = (thumbs(noisy) @ thumbs(pool).T).max(1)
    rows = []
    for n_id, c_id, s in zip(noisy, [pool[k] for k in j.cpu()], sim.cpu().tolist()):
        n, c = (load([path(n_id), path(c_id)]).to(DEVICE).float() / 255)
        m = ((n < 0.98) & (c < 0.98)).all(0)                           # unclipped in every channel
        fits, res = [], []
        for ch in range(3):
            A = torch.stack([c[ch][m], torch.ones_like(c[ch][m])], 1)
            sol = torch.linalg.lstsq(A, n[ch][m][:, None]).solution[:, 0]
            fits.append(sol)
            res.append(n[ch][m] - A @ sol)
        res = torch.stack(res)
        r2 = 1 - float((res ** 2).mean() / torch.stack([n[ch][m].var() for ch in range(3)]).mean())
        rows.append(dict(noisy=n_id, clean=c_id, sim=s, g=float(torch.stack(fits)[:, 0].mean()),
                         l=float(torch.stack(fits)[:, 1].mean()), r2=r2, sd=float(res.std(1).mean())))
    pairs = pd.DataFrame(rows)
    return pairs[pairs["r2"] > min_r2].reset_index(drop=True)


# ---------------------------------------------------------------- commands

def cmd_pairs(args):
    """Fit the sabotage on the pairs, check the generator, score ungain against the clean twin
    (the Lee denoise is not scored here: todo §3, optional)."""
    pairs = find_pairs()
    g, sd = pairs["g"].to_numpy(), pairs["sd"].to_numpy()
    print(f"{len(pairs)} aligned pairs")
    print("gain histogram (0.1 bins from 0.9):", np.histogram(g, bins=np.arange(0.9, 2.5, 0.1))[0].tolist())

    # residual std vs gain: var = a^2 + (b g)^2  (a: noise added to the noisy copy, b: the clean copy's own noise)
    a2, b2 = np.linalg.lstsq(np.c_[np.ones_like(g), g ** 2], sd ** 2, rcond=None)[0]
    print(f"residual std = sqrt(a^2 + (b g)^2): a = {255 * np.sqrt(a2):.2f}/255 (-> SAB_SIGMA), "
          f"b = {255 * np.sqrt(b2):.2f}/255 (clean copy's own noise)")
    la, lb = np.polyfit(g, pairs["l"], 1)
    print(f"lift l = {la:.4f} g + {lb:.4f}  (-> LIFT_A, LIFT_B)")

    # generator check + cleaners, scored against the clean twin
    gen = torch.Generator(device=DEVICE).manual_seed(0)
    rows, examples = [], []
    path = lambda i: f"{ORIG_DIR}/train/{i}.png"
    for s in range(0, len(pairs), BATCH):
        p = pairs.iloc[s:s + BATCH]
        n = load([path(i) for i in p["noisy"]]).to(DEVICE).float() / 255
        c = load([path(i) for i in p["clean"]]).to(DEVICE).float() / 255
        g_fit = torch.tensor(p["g"].to_numpy(), dtype=torch.float32, device=DEVICE)
        synth = sabotage(c, g_fit, generator=gen)
        un = ungain(n)
        rmse = lambda a, b: ((a - b) ** 2).flatten(1).mean(1).sqrt() * 255
        rows.append(torch.stack([g_fit, estimate_gain(n), noise_level(n), noise_level(synth), noise_level(c),
                                 noise_level(un), sky_level(n), sky_level(synth), rmse(n, c), rmse(un, c)], 1).cpu())
        if s == 0:
            examples = [(c[k], n[k], synth[k], un[k]) for k in range(min(4, len(p)))]
    cols = ["g_fit", "g_est", "noise_noisy", "noise_synth", "noise_clean", "noise_ungained",
            "sky_noisy", "sky_synth", "rmse_noisy", "rmse_ungained"]
    r = pd.DataFrame(torch.cat(rows).numpy(), columns=cols)
    gained = r["g_fit"] > 1.5
    print(f"gain estimate from the sky (gained pairs): median |g_est - g_fit| = "
          f"{(r['g_est'] - r['g_fit'])[gained].abs().median():.3f}")
    print("generator check (median): noise real {:.4f} vs synth {:.4f} | sky real {:.1f} vs synth {:.1f} (0-255)".format(
        r["noise_noisy"].median(), r["noise_synth"].median(), 255 * r["sky_noisy"].median(), 255 * r["sky_synth"].median()))
    print("  (synth starts from the clean twin, which has its own noise: slightly noisier than the real copy is expected)")
    print("cleaners vs the clean twin, gained pairs (median):")
    print(f"  noise: noisy {r['noise_noisy'][gained].median():.4f} -> ungained {r['noise_ungained'][gained].median():.4f}"
          f" (clean twin {r['noise_clean'][gained].median():.4f})")
    print(f"  RMSE to clean twin (0-255): noisy {r['rmse_noisy'][gained].median():.1f} -> ungained {r['rmse_ungained'][gained].median():.1f}")

    fig, axes = plt.subplots(len(examples), 4, figsize=(13, 3.4 * len(examples)), squeeze=False)
    for row, imgs in zip(axes, examples):
        for ax, img, name in zip(row, imgs, ["clean twin", "noisy copy", "synthetic (clean + sabotage)", "ungained noisy"]):
            ax.imshow(img.permute(1, 2, 0).cpu().numpy())
            ax.set_title(name, fontsize=9)
            ax.axis("off")
    finish(plt, args.out)


def cmd_dist(args):
    """noise / sky distribution of train (kept) and test, raw and after each cleaner."""
    train = [f"{OUT_DIR}/train/{i}.png" for i in pd.read_csv(f"{OUT_DIR}/train.csv")["id"]]
    test = sorted(f"{ORIG_DIR}/test/{f}" for f in os.listdir(f"{ORIG_DIR}/test") if f.endswith(".png"))
    test = list(np.random.default_rng(0).choice(test, min(args.n_test, len(test)), replace=False))
    cleaners = {"raw": lambda x: x, "ungain": ungain}
    if not args.no_lee:
        cleaners["lee"] = galaxy_denoise_batch
        cleaners["ungain+lee"] = lambda x: galaxy_denoise_batch(ungain(x))

    res = {}
    for set_name, paths in [("train", train), ("test", test)]:
        out = {k: [] for k in cleaners}
        for x in batches(paths):
            for k, f in cleaners.items():
                y = f(x)
                out[k].append(torch.stack([noise_level(y), sky_level(y)], 1).cpu())
        for k in cleaners:
            res[(set_name, k)] = torch.cat(out[k]).numpy()
        print(f"{set_name}: {len(paths)} images done")

    q = lambda v: np.quantile(v, [0.1, 0.5, 0.9])
    table = pd.DataFrame({f"{s} {k}": {"noise p10": q(v[:, 0])[0], "noise p50": q(v[:, 0])[1], "noise p90": q(v[:, 0])[2],
                                       "sky p50 (0-255)": 255 * np.median(v[:, 1]),
                                       "sky > GAIN_GATE": (v[:, 1] > GAIN_GATE).mean()}
                          for (s, k), v in res.items()}).T
    print(table.round(4).to_string())
    if not args.no_lee:
        print("note: lee ends with the black sky (sky clipped to 0), so its noise reads ~0 by construction")

    fig, axes = plt.subplots(1, len(cleaners), figsize=(5 * len(cleaners), 4), squeeze=False)
    bins = np.geomspace(1e-3, 0.1, 80)
    for ax, k in zip(axes[0], cleaners):
        for s in ("train", "test"):
            ax.hist(np.clip(res[(s, k)][:, 0], 1e-3, None), bins=bins, density=True, histtype="step", label=s)
        ax.set_xscale("log")
        ax.set_title(f"noise: {k}")
        ax.legend()
    finish(plt, args.out)


def cmd_show(args):
    """Visual check of galaxy_denoise on halo classes (+ a compact class for comparison)."""
    # classes with the largest faint halo (median faint outer area: 1: 8610, 5: 7457, 6: 7401 px^2) are
    # the most sensitive to the denoise; class 4 (compact, 2801 px^2) for comparison
    halo_classes, compare_class = [1, 5, 6], 4

    df = pd.read_csv(f"{OUT_DIR}/train.csv")
    picks = [(i, c) for c in halo_classes + [compare_class]
             for i in df[df["label"] == c]["id"].sample(args.per_class, random_state=args.seed)][:args.rows]

    Z = 64                                   # centre zoom size (px)
    fig, axes = plt.subplots(len(picks), 4, figsize=(16, 4.2 * len(picks)), squeeze=False)
    stats = {"original": [], "denoised": []}
    for r, (i, c) in enumerate(picks):
        x = read_image(f"{OUT_DIR}/train/{i}.png", ImageReadMode.RGB).float() / 255
        d, sky = galaxy_denoise(x, return_sky=True)
        pure_sky = sky > 0.99
        if pure_sky.any():                   # a galaxy filling the frame has no pure sky: no stats for it
            stats["original"].append(sky_stats(x, pure_sky))
            stats["denoised"].append(sky_stats(d, pure_sky))

        H, W = x.shape[1:]
        cen = lambda t: t[:, (H - Z) // 2:(H + Z) // 2, (W - Z) // 2:(W + Z) // 2]
        tag = f"{i[-5:]} class {c}" + (" (compare)" if c == compare_class else "")
        for ax, (img, name) in zip(axes[r], [(x, tag), (d, "denoised"),
                                             (cen(x), "centre: original"), (cen(d), "centre: denoised")]):
            ax.imshow(img.permute(1, 2, 0).numpy(), interpolation="nearest")
            ax.set_title(name, fontsize=9)
            ax.axis("off")

    print("sky pixels, 0-255 units, mean over the examples:")
    print(f"  {'':10s} {'grain':>6s} {'colour trace':>13s} {'sky level':>10s}")
    for name, rows in stats.items():
        g, col, lvl = np.mean(rows, axis=0)
        print(f"  {name:10s} {g:6.2f} {col:13.2f} {lvl:10.1f}")
    finish(plt, args.out)


def sky_stats(x, sky):
    """(3,H,W) RGB in [0, 1], sky (H,W) bool -> (grain, colour trace, sky level), 0-255 units.
    grain:  pixel-to-pixel noise (MAD of the high-pass, mean of R, G, B)
    colour: 95th pct of each channel's deviation from gray, blurred 2 px (what the eye sees as a
            coloured speck), mean of R, G, B
    level:  mean sky brightness"""
    grain = torch.stack([mad(h[sky]) for h in high_pass(x)]).mean()
    tint = blur(x - x.mean(0, keepdim=True), 2.0)
    colour = torch.stack([(t[sky] - t[sky].median()).abs().quantile(0.95) for t in tint]).mean()
    return [255 * float(v) for v in (grain, colour, x[:, sky].mean())]


def finish(plt, out):
    plt.tight_layout()
    if out:
        plt.savefig(out, dpi=70)
        print("saved", out)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("show", help="visual check of galaxy_denoise")
    p.add_argument("--per-class", type=int, default=2, help="images per class")
    p.add_argument("--seed", type=int, default=0, help="change it to see other images")
    p.add_argument("--rows", type=int, default=5, help="show only the first ROWS images")
    p = sub.add_parser("pairs", help="fit the sabotage on the duplicate pairs, check generator and cleaners")
    p = sub.add_parser("dist", help="noise / sky distribution, train vs test, raw vs cleaned")
    p.add_argument("--n-test", type=int, default=3000, help="random test images (all: 14736)")
    p.add_argument("--no-lee", action="store_true", help="skip galaxy_denoise (slow, CPU)")
    for p in sub.choices.values():
        p.add_argument("--out", default=None, help="save the figure here instead of showing it")
    args = ap.parse_args()
    {"show": cmd_show, "pairs": cmd_pairs, "dist": cmd_dist}[args.cmd](args)


if __name__ == "__main__":
    main()
