"""Galaxy denoise (EXPERIMENT: kept only if it wins the raw-vs-denoised ablation, see docs/an2dl_todo.txt).

Removes the exposure-like noise of the sabotaged images while keeping the galaxy's internal contrast.
Deterministic and label-free: the same function goes on train, val, test and submission images
(strategy A: denoise everything, no noise augmentation). Pure torch / torchvision, CPU, ~50 ms/img.

Pipeline (float in [0, 1], no rounding in between):
1. RGB -> YCbCr. The noise is mostly in Y (brightness), less in Cb/Cr (colour).
2. Noise level sigma_y: robust std of the high-pass of Y on background pixels.
3. Object mask: every source clearly above the sky (galaxy and stars), Y lightly blurred,
   > sky level + OBJ_K * sigma_y, dilated and softened.
4. Brightness: Lee filter on Y,  out = mean + W * (x - mean),  W = (var - noise_var) / var
   in a k x k window: flat noise -> W ~ 0 -> local mean; real structure -> W ~ 1 -> kept.
   Sky: SKY_PASSES passes (strong). Objects: OBJ_PASSES pass (keeps bulge / arm contrast).
5. Colour: on the sky, Cb/Cr are replaced by a smooth colour computed only from sky pixels
   (normalized convolution), so no colour specks remain and no source colour bleeds into the sky.
   Objects keep their own colour.
6. Black sky (background subtraction + black point): per channel, x' = (x - b) / (1 - b) with
   b = median of the sky. Sky -> black, white stays white, sky colour cast removed.

Run the visual check:  python galaxy_denoise.py [--per-class 2] [--seed 0] [--rows 5] [--out fig.png]
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- parameters

BORDER = 16          # px of the image frame used to estimate the sky level
OBJ_K = 4.0          # object = blurred Y > sky level + OBJ_K * sigma_y
OBJ_BLUR = 1.0       # Gaussian sigma (px) on Y before thresholding: a single noisy pixel is not an object
OBJ_GROW = 2         # px of dilation around each object (its halo)
LEE_K = 7            # Lee window (px)
SKY_PASSES = 2       # Lee passes on the sky: strong
OBJ_PASSES = 1       # Lee passes on objects: 1 keeps the bulge / arm contrast (2 softens it)
COLOR_SIGMA = 10.0   # Gaussian sigma (px) of the sky colour smoothing

# JPEG / PIL YCbCr, full range, Cb/Cr centred at 0.5
RGB2YCC = torch.tensor([[0.299, 0.587, 0.114],
                        [-0.168736, -0.331264, 0.5],
                        [0.5, -0.418688, -0.081312]])
YCC2RGB = torch.linalg.inv(RGB2YCC)
YCC_OFFSET = torch.tensor([0.0, 0.5, 0.5]).view(3, 1, 1)


# ---------------------------------------------------------------- helpers

def rgb_to_ycc(x):
    """(3,H,W) RGB in [0, 1] -> (3,H,W) YCbCr."""
    return torch.einsum("ij,jhw->ihw", RGB2YCC, x) + YCC_OFFSET


def ycc_to_rgb(x):
    """(3,H,W) YCbCr -> (3,H,W) RGB (not clipped)."""
    return torch.einsum("ij,jhw->ihw", YCC2RGB, x - YCC_OFFSET)


def blur(x, sigma):
    """Gaussian blur of a (C,H,W) or (H,W) tensor: separable (rows then columns), reflect padding,
    kernel +-4 sigma (same as scipy's gaussian_filter)."""
    if x.dim() == 2:
        return blur(x[None], sigma)[0]
    r = math.ceil(4 * sigma)
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=x.dtype) / sigma) ** 2)
    g = (g / g.sum()).view(1, 1, 1, -1).repeat(x.shape[0], 1, 1, 1)          # (C,1,1,K), per channel
    y = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="reflect"), g, groups=x.shape[0])
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), g.transpose(2, 3), groups=x.shape[0])[0]


def mad(v):
    """Median absolute deviation: a spread that ignores outliers."""
    return (v - v.median()).abs().median()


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


# ---------------------------------------------------------------- denoise

def galaxy_denoise(x, return_sky=False):
    """(3,H,W) float RGB in [0, 1] -> denoised (3,H,W) float RGB in [0, 1].

    return_sky: also return the soft sky mask (H,W), 1 = pure background.
    """
    ycc = rgb_to_ycc(x)
    Y = ycc[0]
    level, s = border_stats(Y)
    sigma_y = noise_std(Y, Y < level + 3 * s)
    objects = object_mask(Y, sigma_y)
    sky = 1 - objects

    # brightness: strong Lee on the sky, gentle on the objects, blended with the soft mask
    Ysky, Yobj = Y[None], Y[None]
    for _ in range(SKY_PASSES):
        Ysky = lee(Ysky, sigma_y ** 2)
    for _ in range(OBJ_PASSES):
        Yobj = lee(Yobj, sigma_y ** 2)
    Yd = objects * Yobj + sky * Ysky

    # colour: smooth sky-only colour on the sky, objects keep theirs
    sky_px = sky > 0.5
    Cs = torch.stack([smooth_where(ycc[c], sky_px.float()) for c in (1, 2)])
    C = ycc[1:] + sky * (Cs - ycc[1:])
    out = ycc_to_rgb(torch.cat([Yd, C]))

    # black sky: per-channel sky level -> 0, white stays white
    ref = out[:, sky_px] if sky_px.any() else out.flatten(1)
    b = ref.median(dim=1).values.view(3, 1, 1)
    out = ((out - b) / (1 - b).clamp_min(1e-3)).clamp(0, 1)
    return (out, sky) if return_sky else out


def denoise_uint8(rgb):
    """uint8 (H,W,3) numpy -> denoised uint8 (H,W,3) numpy. For saving images offline."""
    x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
    return (galaxy_denoise(x) * 255).round().byte().permute(1, 2, 0).numpy()


# ---------------------------------------------------------------- visual check

# classes with the largest faint halo (measured once, median faint outer area: 1: 8610, 5: 7457,
# 6: 7401 px^2) are the most sensitive to the denoise; class 4 (compact, 2801 px^2) for comparison
HALO_CLASSES = [1, 5, 6]
COMPARE_CLASS = 4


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


def main():
    import matplotlib.pyplot as plt
    import pandas as pd
    from torchvision.io import read_image, ImageReadMode

    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=2, help="images per class")
    ap.add_argument("--seed", type=int, default=0, help="change it to see other images")
    ap.add_argument("--rows", type=int, default=5, help="show only the first ROWS images")
    ap.add_argument("--out", default=None, help="save the figure here instead of showing it")
    args = ap.parse_args()

    df = pd.read_csv("dataset_processed/train.csv")
    picks = [(i, c) for c in HALO_CLASSES + [COMPARE_CLASS]
             for i in df[df["label"] == c]["id"].sample(args.per_class, random_state=args.seed)][:args.rows]

    Z = 64                                   # centre zoom size (px)
    fig, axes = plt.subplots(len(picks), 4, figsize=(16, 4.2 * len(picks)), squeeze=False)
    stats = {"original": [], "denoised": []}
    for r, (i, c) in enumerate(picks):
        x = read_image(f"dataset_processed/train/{i}.png", ImageReadMode.RGB).float() / 255
        d, sky = galaxy_denoise(x, return_sky=True)
        pure_sky = sky > 0.99
        stats["original"].append(sky_stats(x, pure_sky))
        stats["denoised"].append(sky_stats(d, pure_sky))

        H, W = x.shape[1:]
        cen = lambda t: t[:, (H - Z) // 2:(H + Z) // 2, (W - Z) // 2:(W + Z) // 2]
        tag = f"{i[-5:]} class {c}" + (" (compare)" if c == COMPARE_CLASS else "")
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
    plt.tight_layout()
    if args.out:
        plt.savefig(args.out, dpi=60)
        print("saved", args.out)
    else:
        plt.show()


if __name__ == "__main__":
    main()
