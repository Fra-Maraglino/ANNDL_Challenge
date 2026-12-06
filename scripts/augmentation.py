# this file contains the augmentation pipeline (train) and the shared normalization (train + eval)
# quick check:  python scripts/augmentation.py   (aug_preview.png in the cwd)

# import
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torchvision.transforms import v2

from sabotage import frame, sky_level

NATIVE = 256  # images stay at full resolution, no resizing


# helpers
@dataclass
class AugConfig:
    mean: tuple = (0.485, 0.456, 0.406)    # the normalization the backbone was pretrained with (ImageNet for the
    std: tuple = (0.229, 0.224, 0.225)     # EUPE / DINOv3 weights; classifier_model.check_norm warns on a mismatch)
    # geometry: galaxies have no up/down or orientation; never stretch (roundness separates classes 2/3/4)
    flip_p: float = 1.0                    # one of the 8 exact rot90/flips (lossless; the TTA views)
    rot_p: float = 0.0                     # extra free angle, corners filled with the image's sky. Off since 2026-12-06
                                           # (user): the 8 exact views suffice. Kept for the retrains of older runs (0.5)
    rot_deg: float = 45.0                  # +-45 is enough on top of the rot90s
    crop_p: float = 0.0                    # square crop of 80-100% of the area, back to 256 = zoom only. Off since
                                           # 2026-12-06 (user): apparent size is a class cue. Older runs: 0.5
    crop_scale: tuple = (0.8, 1.0)
    # photometric (findings §2c: test skies spread 21-43/255, train sits at 33; 8% of test is soft, noise ~0.006)
    sky_p: float = 0.5                     # additive shift: the sky lands uniformly in sky_range
    sky_range: tuple = (20.0, 45.0)        # target sky level, 0-255 units (test 5-95%: 21-43)
    blur_p: float = 0.1                    # ~ share of the soft test group
    blur_sigma: tuple = (0.5, 1.0)         # sigma 0.75 turns train noise (0.021) into the soft group's (0.006)
    jitter_p: float = 0.5                  # small brightness/contrast jitter
    brightness: float = 0.1
    contrast: float = 0.1
    # mixed labels (MixUp): x = l*x1 + (1-l)*x2, loss = l*CE(y1) + (1-l)*CE(y2), one l ~ Beta(a, a) per batch
    mixup_p: float = 0.0                   # share of training batches that are mixed; off (back 2026-12-06 for one test,
                                           # user: blends can look like mergers, classes 0/1)
    mixup_alpha: float = 0.2               # small a -> l mostly near 0 or 1 (mild blends)


class RandomDihedral(nn.Module):
    """One of the 8 exact rot90/flips of a (3,H,W) image, uniformly."""

    def forward(self, x):
        x = torch.rot90(x, int(torch.randint(4, ())), (1, 2))
        return x.flip(2) if torch.rand(()) < 0.5 else x


class SkyRotation(nn.Module):
    """Rotation by a uniform angle in [-deg, deg], bilinear; the corners get the image's sky level, not black."""

    def __init__(self, deg):
        super().__init__()
        self.deg = deg

    def forward(self, x):
        sky = frame(x).median(1).values.view(3, 1, 1)           # per-channel sky of the border
        angle = float(torch.empty(()).uniform_(-self.deg, self.deg))
        return v2.functional.rotate(x - sky, angle, v2.InterpolationMode.BILINEAR, fill=0.0) + sky


def set_sky(x, level):
    """(B,3,H,W) in [0, 1]: add a constant per image so its sky level (sabotage.sky_level) becomes level (0-255)."""
    return (x + level / 255 - sky_level(x).view(-1, 1, 1, 1)).clamp(0, 1)


def blur(x, sigma):
    """Gaussian blur of (..., H, W) with a kernel wide enough for sigma."""
    k = 2 * math.ceil(3 * sigma) + 1
    return v2.functional.gaussian_blur(x, [k, k], [sigma, sigma])


# test-like changes for the robustness check of a trained model (finetune.py, findings §2c):
# test sky 5% / 95% levels and the soft test group (~8% of test, its fine dots already gone)
STRESS = {"sky_21": lambda x: set_sky(x, 21), "sky_43": lambda x: set_sky(x, 43), "blur_0.75": lambda x: blur(x, 0.75)}


class SkyShift(nn.Module):
    """Moves the sky level of a (3,H,W) image to a uniform level in sky_range (0-255 units)."""

    def __init__(self, sky_range):
        super().__init__()
        self.lo, self.hi = sky_range

    def forward(self, x):
        return set_sky(x[None], float(torch.empty(()).uniform_(self.lo, self.hi)))[0]


def build_aug(cfg: AugConfig):
    """Train-only transforms on a float (3,H,W) image in [0, 1]. Steps with p = 0 are left out; None if all are."""
    k = 2 * math.ceil(3 * cfg.blur_sigma[1]) + 1             # kernel wide enough for the largest sigma
    steps = [
        (cfg.sky_p, SkyShift(cfg.sky_range)),
        (cfg.flip_p, RandomDihedral()),
        (cfg.rot_p, SkyRotation(cfg.rot_deg)),
        (cfg.crop_p, v2.RandomResizedCrop(NATIVE, scale=cfg.crop_scale, ratio=(1.0, 1.0), antialias=True)),
        (cfg.blur_p, v2.GaussianBlur(k, cfg.blur_sigma)),
        (cfg.jitter_p, v2.ColorJitter(cfg.brightness, cfg.contrast)),
    ]
    steps = [v2.RandomApply([t], p=p) for p, t in steps if p > 0]
    return v2.Compose(steps) if steps else None


# Augmentation class: train-vs-eval behaviour, normalization and MixUp in one place, on GPU batches
class GalaxyAugment(nn.Module):
    """Batch-wise: uint8 (B,3,H,W) -> float, augment only if train, then normalize."""

    def __init__(self, cfg: AugConfig):
        super().__init__()
        self.aug = build_aug(cfg)
        self.norm = v2.Normalize(cfg.mean, cfg.std)
        self.mixup_p, self.mixup_alpha = cfg.mixup_p, cfg.mixup_alpha

    @torch.no_grad()
    def forward(self, x, train: bool):
        x = x.float() / 255
        if train and self.aug is not None:
            x = torch.stack([self.aug(img) for img in x]).clamp(0, 1)   # per-image randomness
        return self.norm(x)

    @torch.no_grad()
    def mix(self, x, y):
        """MixUp on a normalized training batch -> (x, y_a, y_b, lam); lam = 1 means not mixed (no RNG used if off)."""
        if self.mixup_p <= 0 or torch.rand(1).item() >= self.mixup_p:
            return x, y, y, 1.0
        lam = float(torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample())
        perm = torch.randperm(len(x), device=x.device)
        return lam * x + (1 - lam) * x[perm], y, y[perm], lam


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from classifier_model import Config, make_loaders

    tr, _, _ = make_loaders(Config(num_workers=0))
    x = tr.dataset.images[:6]
    aug = GalaxyAugment(AugConfig(crop_p=0.5, jitter_p=0.3, blur_p=0.3, mean=(0, 0, 0), std=(1, 1, 1)))
    rows = [aug(x, train=False)] + [aug(x, train=True) for _ in range(3)]     # original + 3 augmented
    fig, ax = plt.subplots(len(rows), len(x), figsize=(2 * len(x), 2 * len(rows)))
    for r, batch in enumerate(rows):
        for c, img in enumerate(batch):
            ax[r, c].imshow(img.permute(1, 2, 0).clamp(0, 1)); ax[r, c].axis("off")
    plt.tight_layout(); plt.savefig("aug_preview.png", dpi=80)
