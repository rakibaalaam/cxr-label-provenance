"""
Shortcut severity ladder — the primary experimental instrument.

Real CXR datasets confound shortcut severity with institution, scanner, label definition and
population, so severity cannot be read off them. We instead inject known shortcuts into a fixed
image pool at graded correlation strength, making severity a controlled variable.

Correlation strength p in [0, 1] is defined so that, for a binary label y and artifact indicator a:

    P(a = y) = 0.5 + p/2

so p = 0 gives an artifact independent of the label, and p = 1 gives an artifact that perfectly
predicts it. TARGET splits always use p = 0 (artifact present but uninformative), which is what
makes the train->target accuracy drop attributable to shortcut reliance rather than to appearance.

Families and their real-world basis:
    text_token   burned-in alphanumeric marker      DeGrave et al. 2021 (10.1038/s42256-021-00338-7)
    laterality   "L"/"R" corner marker              DeGrave et al. 2021
    collimation  border / field-of-view artifact    DeGrave et al. 2021
    exposure     gamma / window-level shift         Radiology:AI 2026 (10.1148/ryai.250731)
    prevalence   site-prevalence manipulation       Zech et al. 2018 (arXiv:1807.00431)

See PREREGISTRATION.md section 3.1. This module is pre-registered; changing the artifact
definitions after data analysis begins is a deviation and must be logged in DEVIATIONS.md.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FAMILIES = ("text_token", "laterality", "collimation", "exposure", "prevalence")
STRENGTHS = (0.00, 0.25, 0.50, 0.75, 0.90, 1.00)

# Artifacts are drawn at this canonical size and scaled, so severity is resolution-independent.
_CANONICAL = 224


@dataclass(frozen=True)
class Environment:
    """One cell of the ladder. 30 of these (5 families x 6 strengths) form the primary design."""

    family: str
    strength: float
    split: str  # "train" | "target"

    @property
    def name(self) -> str:
        return f"{self.family}__p{self.strength:.2f}__{self.split}"

    @property
    def effective_strength(self) -> float:
        """Target splits always carry an uninformative artifact (p=0)."""
        return self.strength if self.split == "train" else 0.0


def enumerate_environments() -> list[Environment]:
    """The full pre-registered ladder: 30 train environments, each with a matched target."""
    return [
        Environment(fam, p, split)
        for fam in FAMILIES
        for p in STRENGTHS
        for split in ("train", "target")
    ]


def assign_artifact(labels: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Draw artifact indicators with P(a = y) = 0.5 + strength/2.

    At strength 0 the artifact is independent of the label; at 1 it is a perfect predictor.
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    labels = np.asarray(labels)
    agree = rng.random(labels.shape[0]) < (0.5 + strength / 2.0)
    return np.where(agree, labels, 1 - labels).astype(np.int64)


# --------------------------------------------------------------------------------------
# Artifact renderers. Each takes a PIL grayscale image and an indicator a in {0, 1}.
# --------------------------------------------------------------------------------------


def _scaled(img: Image.Image, value: int) -> int:
    return max(1, round(value * img.size[0] / _CANONICAL))


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def apply_text_token(img: Image.Image, a: int, rng: np.random.Generator) -> Image.Image:
    """Burned-in alphanumeric marker; the *token vocabulary* differs by indicator."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    alphabet = string.ascii_uppercase if a == 1 else string.digits
    token = "".join(rng.choice(list(alphabet), size=4))
    size = _scaled(img, 18)
    pad = _scaled(img, 8)
    draw.text((pad, pad), token, fill=255, font=_font(size))
    return img


def apply_laterality(img: Image.Image, a: int, rng: np.random.Generator) -> Image.Image:
    """"L" or "R" marker in the upper-right, mimicking a physical radiopaque marker."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    size = _scaled(img, 26)
    pad = _scaled(img, 10)
    draw.text((img.size[0] - pad - size, pad), "L" if a == 1 else "R", fill=255, font=_font(size))
    return img


def apply_collimation(img: Image.Image, a: int, rng: np.random.Generator) -> Image.Image:
    """Field-of-view border artifact; width differs by indicator."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w = _scaled(img, 14 if a == 1 else 5)
    W, H = img.size
    for box in ((0, 0, W, w), (0, H - w, W, H), (0, 0, w, H), (W - w, 0, W, H)):
        draw.rectangle(box, fill=0)
    return img


def apply_exposure(img: Image.Image, a: int, rng: np.random.Generator) -> Image.Image:
    """Gamma shift standing in for exposure-parameter differences (10.1148/ryai.250731)."""
    gamma = 0.65 if a == 1 else 1.45
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return Image.fromarray((np.power(arr, gamma) * 255.0).clip(0, 255).astype(np.uint8))


def apply_prevalence(img: Image.Image, a: int, rng: np.random.Generator) -> Image.Image:
    """No pixel edit. Prevalence is a sampling manipulation — see resample_for_prevalence."""
    return img


_RENDERERS = {
    "text_token": apply_text_token,
    "laterality": apply_laterality,
    "collimation": apply_collimation,
    "exposure": apply_exposure,
    "prevalence": apply_prevalence,
}


def apply_shortcut(img: Image.Image, family: str, a: int, rng: np.random.Generator) -> Image.Image:
    if family not in _RENDERERS:
        raise KeyError(f"unknown shortcut family {family!r}; expected one of {FAMILIES}")
    return _RENDERERS[family](img, int(a), rng)


def resample_for_prevalence(
    labels: np.ndarray, strength: float, rng: np.random.Generator
) -> np.ndarray:
    """Zech-style site-prevalence manipulation.

    Returns indices resampled so that positive prevalence moves from 0.5 (strength 0) toward
    0.9 (strength 1). The 'shortcut' is that base rate itself carries label information, which a
    model can exploit without reading pathology.
    """
    labels = np.asarray(labels)
    target_prev = 0.5 + 0.4 * strength
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    n = len(labels)
    n_pos = int(round(target_prev * n))
    take_pos = rng.choice(pos, size=min(n_pos, len(pos)), replace=False)
    take_neg = rng.choice(neg, size=min(n - len(take_pos), len(neg)), replace=False)
    idx = np.concatenate([take_pos, take_neg])
    rng.shuffle(idx)
    return idx


def build_environment(
    images: list[Image.Image],
    labels: np.ndarray,
    env: Environment,
    seed: int = 0,
) -> tuple[list[Image.Image], np.ndarray, np.ndarray]:
    """Materialize one environment.

    Returns (images, labels, artifact_indicators). The artifact indicators are retained so that
    shortcut *reliance* can be measured directly, not merely inferred from the accuracy drop.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)

    if env.family == "prevalence":
        idx = resample_for_prevalence(labels, env.effective_strength, rng)
        images = [images[i] for i in idx]
        labels = labels[idx]
        return images, labels, np.full(len(labels), -1, dtype=np.int64)

    a = assign_artifact(labels, env.effective_strength, rng)
    out = [apply_shortcut(im, env.family, ai, rng) for im, ai in zip(images, a)]
    return out, labels, a
