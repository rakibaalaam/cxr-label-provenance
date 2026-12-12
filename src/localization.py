"""
Anatomical localization signal — EBPG computed against lung masks.

NAMING AND PRIOR ART. This is the Energy-Based Pointing Game of Score-CAM
(Wang et al., arXiv:1910.01279, section 4.3):

    Proportion = sum(L in bbox) / (sum(L in bbox) + sum(L not in bbox))

with the lung mask substituted for the bounding box. It descends from the pointing game of
Zhang et al. (arXiv:1608.00507 / doi:10.1007/s11263-017-1059-x). It is NOT a new metric and must
not be presented as one. An earlier draft of this project named it "Anatomical Compliance Score"
and claimed novelty; that claim was false and has been withdrawn (see NOVELTY_V2_POST_REVIEW.md).

THE FLOOR PROBLEM (mandatory, pre-registered). Raw EBPG has a floor equal to the lung-area
fraction phi: a uniform random attribution map scores exactly phi. phi varies across environments
for purely geometric reasons — pediatric films are tightly collimated, adult films include
shoulders and abdomen. A raw cross-environment correlation would therefore partly measure framing,
not model behaviour. The pre-registered analysis variable is

    normalized EBPG = (EBPG - phi) / (1 - phi)

which is 0 for random attribution and 1 for perfect lung containment. `raw` is returned for
reporting only and must never be the analysis variable.

Attribution is unreliable on chest radiographs specifically — Adebayo et al. (arXiv:1810.03292),
Arun et al. (doi:10.1148/ryai.2021200267), Saporta et al. (doi:10.1038/s42256-022-00536-x).
We therefore pre-commit to Integrated Gradients (64 steps, black baseline, 224px) and report a
sensitivity grid rather than treating any single attributor as ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage

_EPS = 1e-12


@dataclass(frozen=True)
class LocalizationResult:
    raw: float  # report only
    phi: float  # random-attribution floor = lung-area fraction
    normalized: float  # THE pre-registered analysis variable

    def as_dict(self) -> dict[str, float]:
        return {"ebpg_raw": self.raw, "phi": self.phi, "ebpg_normalized": self.normalized}


def lung_area_fraction(mask: np.ndarray) -> float:
    """phi — the score a uniform random attribution map would achieve."""
    mask = np.asarray(mask)
    if mask.size == 0:
        raise ValueError("empty mask")
    return float(np.count_nonzero(mask > 0) / mask.size)


def ebpg(attribution: np.ndarray, mask: np.ndarray) -> LocalizationResult:
    """Energy-based pointing game against a lung mask, with the geometric floor removed.

    `attribution` is reduced by absolute value: EBPG is defined on attribution *energy*, so signed
    maps must be rectified or positive and negative evidence cancel and the ratio is meaningless.
    """
    attribution, mask = np.asarray(attribution, dtype=np.float64), np.asarray(mask)
    if attribution.shape != mask.shape:
        raise ValueError(f"shape mismatch: attribution {attribution.shape} vs mask {mask.shape}")

    energy = np.abs(attribution)
    total = energy.sum()
    if total < _EPS:
        # A degenerate all-zero attribution carries no localization information. Returning phi
        # (the random-map value) would silently fabricate a "random" reading, so flag with NaN.
        return LocalizationResult(float("nan"), lung_area_fraction(mask), float("nan"))

    raw = float(energy[mask > 0].sum() / total)
    phi = lung_area_fraction(mask)
    if phi >= 1.0 - _EPS:
        return LocalizationResult(raw, phi, float("nan"))
    return LocalizationResult(raw, phi, float((raw - phi) / (1.0 - phi)))


def integrated_gradients(
    model: torch.nn.Module,
    x: torch.Tensor,
    target: int,
    steps: int = 64,
    baseline: torch.Tensor | None = None,
) -> np.ndarray:
    """Integrated Gradients — the pre-committed attributor. x is (1, C, H, W)."""
    model.eval()
    if baseline is None:
        baseline = torch.zeros_like(x)  # black baseline, pre-registered
    alphas = torch.linspace(0.0, 1.0, steps, device=x.device).view(-1, 1, 1, 1)
    path = baseline + alphas * (x - baseline)
    path.requires_grad_(True)

    grads = []
    for i in range(steps):
        out = model(path[i : i + 1])
        model.zero_grad(set_to_none=True)
        out[0, target].backward(retain_graph=False)
        grads.append(path.grad[i : i + 1].detach().clone())
        path.grad = None

    avg_grad = torch.cat(grads).mean(0, keepdim=True)
    attr = ((x - baseline) * avg_grad).squeeze(0).sum(0)  # sum over channels -> (H, W)
    return attr.detach().cpu().numpy()


def mask_perturbation_sensitivity(
    attribution: np.ndarray, mask: np.ndarray, radii: tuple[int, ...] = (-5, -2, 0, 2, 5)
) -> dict[int, float]:
    """Normalized EBPG under mask dilation/erosion.

    Segmentation quality is itself domain-shifted — adult-trained lung segmenters degrade on
    pediatric films (arXiv:2211.02475) — and that degradation runs along the same axis as the
    outcome. If normalized EBPG moves substantially across these radii, the metric is tracking
    mask error rather than model behaviour, and the paper must say so.
    """
    out = {}
    binary = np.asarray(mask) > 0
    for r in radii:
        if r == 0:
            m = binary
        elif r > 0:
            m = ndimage.binary_dilation(binary, iterations=r)
        else:
            m = ndimage.binary_erosion(binary, iterations=-r)
        out[r] = ebpg(attribution, m).normalized if m.any() else float("nan")
    return out


def random_attribution_check(mask: np.ndarray, seed: int = 0, trials: int = 32) -> float:
    """Sanity check: normalized EBPG of uniform random attribution must be ~0.

    A material deviation from 0 means the normalization is wrong. Run this before trusting any
    localization result.
    """
    rng = np.random.default_rng(seed)
    vals = [ebpg(rng.random(np.asarray(mask).shape), mask).normalized for _ in range(trials)]
    return float(np.nanmean(vals))
