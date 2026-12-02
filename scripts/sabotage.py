"""The sabotage model of the train set and its inverse (fitted on the duplicate pairs: galaxy_denoise.py pairs).

    noisy = round(255 * clip(g * x + lift(g) + n, 0, 1)) / 255,   n ~ N(0, SAB_SIGMA) per pixel and channel
  - g: brightness gain, ~1.0-1.3 or ~1.7-2.4; it shows in the sky level (r = 0.999), so it can be estimated
    on a single image. Gained images (sky > GAIN_GATE): 23% of the original train, 15% of the kept train
    (classes 2/3/5/6, + 1 image of class 9). Test has NO gained images: its 4.1% of skies above GAIN_GATE are
    natural (normal noise), so never ungain the test set (estimate_gain would flag them).
All functions work on batches (B,3,H,W) float in [0, 1], on any device.
"""
import torch
import torch.nn.functional as F

BORDER = 16                        # px of the image frame used as sky
SKY_REF = 33 / 255                 # sky level of an un-gained image (train spike; test median 32.5)
GAIN_GATE = 45 / 255               # sky above this = gained image, on TRAIN (un-gained 15-40, gained 60-90)
SAB_SIGMA = 2.9 / 255              # std of the noise added after the gain
LIFT_A, LIFT_B = 0.0063, -0.0043   # lift(g) = LIFT_A * g + LIFT_B
Y_WEIGHTS = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)


# measures
def mad(v):
    """Median absolute deviation along the last dim (spread that ignores outliers); NaN = ignored."""
    return (v - v.nanmedian(-1, keepdim=True).values).abs().nanmedian(-1).values


def luma(x):
    """(B,3,H,W) -> (B,H,W) brightness Y."""
    return (x * Y_WEIGHTS.to(x.device)).sum(1)


def frame(Y):
    """(B,H,W) -> (B,P) pixels of the outer BORDER px frame."""
    return torch.cat([Y[:, :BORDER].flatten(1), Y[:, -BORDER:].flatten(1),
                      Y[:, :, :BORDER].flatten(1), Y[:, :, -BORDER:].flatten(1)], 1)


def sky_level(x):
    """(B,) median brightness of the frame."""
    return frame(luma(x)).median(1).values


def noise_level(x):
    """(B,) MAD of Y minus its 3x3 mean, on background pixels (same measure as clean_dataset.ipynb §7)."""
    Y = luma(x)
    b = frame(Y)
    bg = Y < (b.median(1).values + 3 * (1.4826 * mad(b) + 1e-3))[:, None, None]   # no stars, no galaxy
    high = Y - F.avg_pool2d(Y[:, None], 3, stride=1, padding=1, count_include_pad=False)[:, 0]
    return mad(torch.where(bg, high, torch.nan).flatten(1))


# model
def lift(g):
    return LIFT_A * g + LIFT_B


def sabotage(x, g, sigma=SAB_SIGMA, generator=None):
    """Apply the sabotage with gain g (B,): gain + lift + Gaussian noise + 8-bit rounding."""
    g = g.view(-1, 1, 1, 1)
    n = torch.randn(x.shape, generator=generator, device=x.device) * sigma
    return (255 * (g * x + lift(g) + n).clamp(0, 1)).round() / 255


def estimate_gain(x):
    """(B,) gain from the sky: sky = g * SKY_REF + lift(g); 1 for un-gained images (sky <= GAIN_GATE)."""
    sky = sky_level(x)
    g = (sky - LIFT_B) / (SKY_REF + LIFT_A)
    return torch.where(sky > GAIN_GATE, g, torch.ones_like(g))


def ungain(x, g=None):
    """Divide the gain out, no smoothing (the amplified noise shrinks by g too).
    Pixels clipped to white by the sabotage are lost: they become flat gray disks."""
    g = estimate_gain(x) if g is None else g
    l = torch.where(g > 1, lift(g), torch.zeros_like(g)).view(-1, 1, 1, 1)
    return ((x - l) / g.view(-1, 1, 1, 1)).clamp(0, 1)
