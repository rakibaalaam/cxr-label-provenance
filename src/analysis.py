"""
Pre-registered statistical analysis (PREREGISTRATION.md section 5).

Nothing here may be changed after data analysis begins without an entry in DEVIATIONS.md.

The replication unit is the ENVIRONMENT (n=30), not the model x environment pair. Treating pairs
as independent is pseudo-replication and inflates n roughly 6-fold; an earlier draft of this
project made exactly that error. Fine-tuned and linear-probed models are separate strata and are
never pooled into one correlation, because they differ in training protocol and their attributions
are not comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
N_BOOT = 10_000


@dataclass
class CorrelationResult:
    name: str
    rho: float
    p_raw: float
    p_adjusted: float | None
    ci_low: float
    ci_high: float
    n: int
    significant: bool = field(default=False)

    def __str__(self) -> str:
        star = "*" if self.significant else " "
        p = self.p_adjusted if self.p_adjusted is not None else self.p_raw
        return (
            f"{star} {self.name:<22} rho={self.rho:+.3f} "
            f"[{self.ci_low:+.3f}, {self.ci_high:+.3f}]  p={p:.4f}  n={self.n}"
        )


def _bca_ci(x: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """BCa bootstrap CI for Spearman rho, resampling ENVIRONMENTS."""
    rng = np.random.default_rng(seed)
    n = len(x)
    theta_hat = stats.spearmanr(x, y).statistic

    boots = np.array(
        [
            stats.spearmanr(x[i], y[i]).statistic
            for i in (rng.integers(0, n, size=n) for _ in range(n_boot))
        ]
    )
    boots = boots[np.isfinite(boots)]
    if len(boots) < 100:
        return float("nan"), float("nan")

    # bias correction
    prop = np.mean(boots < theta_hat)
    z0 = stats.norm.ppf(np.clip(prop, 1e-6, 1 - 1e-6))

    # acceleration via jackknife
    jack = np.array(
        [stats.spearmanr(np.delete(x, i), np.delete(y, i)).statistic for i in range(n)]
    )
    jack_mean = jack.mean()
    denom = 6.0 * (np.sum((jack_mean - jack) ** 2) ** 1.5)
    a = np.sum((jack_mean - jack) ** 3) / denom if denom > 0 else 0.0

    def _adj(q: float) -> float:
        z = stats.norm.ppf(q)
        return float(stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))))

    lo, hi = np.percentile(boots, [100 * _adj(ALPHA / 2), 100 * _adj(1 - ALPHA / 2)])
    return float(lo), float(hi)


def holm_bonferroni(p_values: dict[str, float], alpha: float = ALPHA) -> dict[str, float]:
    """Holm-Bonferroni step-down adjustment across the estimator family."""
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted, running = {}, 0.0
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = running
    return adjusted


def test_h1(df: pd.DataFrame, seed: int = 0) -> list[CorrelationResult]:
    """H1: |estimation error| increases with shortcut severity s.

    Expects columns: environment, estimator, severity, abs_error.
    Aggregates to one value per (estimator, environment) before correlating — the environment is
    the replication unit.
    """
    for col in ("environment", "estimator", "severity", "abs_error"):
        if col not in df.columns:
            raise KeyError(f"missing required column {col!r}")

    per_env = (
        df.groupby(["estimator", "environment"], as_index=False)
        .agg(severity=("severity", "first"), abs_error=("abs_error", "mean"))
    )

    raw_p, results = {}, {}
    for est, g in per_env.groupby("estimator"):
        x, y = g["severity"].to_numpy(float), g["abs_error"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if len(x) < 4:
            continue
        r = stats.spearmanr(x, y)
        lo, hi = _bca_ci(x, y, N_BOOT, seed)
        raw_p[est] = float(r.pvalue)
        results[est] = CorrelationResult(est, float(r.statistic), float(r.pvalue), None, lo, hi, len(x))

    adjusted = holm_bonferroni(raw_p)
    for est, res in results.items():
        res.p_adjusted = adjusted[est]
        # Directional prediction is rho > 0; a significant NEGATIVE rho does not support H1.
        res.significant = bool(adjusted[est] < ALPHA and res.rho > 0)
    return sorted(results.values(), key=lambda r: r.p_adjusted)


def test_h2(df: pd.DataFrame) -> dict:
    """H2: normalized EBPG adds information about estimator failure beyond confidence.

    Nested comparison via mixed-effects with a random intercept for shortcut family.
    Expects: abs_error, mean_confidence, conf_std, ebpg_normalized, family.
    """
    import statsmodels.formula.api as smf

    need = ("abs_error", "mean_confidence", "conf_std", "ebpg_normalized", "family")
    for col in need:
        if col not in df.columns:
            raise KeyError(f"missing required column {col!r}")

    d = df.dropna(subset=list(need)).copy()
    if len(d) < 20:
        raise ValueError(f"too few complete rows for H2: {len(d)}")

    # A constant predictor is collinear with the intercept and makes the design singular. This is
    # plausible with real data (e.g. a confidence summary that does not vary), so fail loudly here
    # rather than surfacing an opaque LinAlgError from deep inside the optimizer.
    degenerate = [
        c for c in ("mean_confidence", "conf_std", "ebpg_normalized") if d[c].std(ddof=0) < 1e-10
    ]
    if degenerate:
        raise ValueError(
            f"zero-variance predictor(s) {degenerate} make the H2 design singular. "
            "Check upstream feature computation before interpreting any H2 result."
        )
    if d["family"].nunique() < 2:
        raise ValueError(
            f"H2 needs >=2 shortcut families for a random intercept, got {d['family'].nunique()}"
        )

    try:
        base = smf.mixedlm(
            "abs_error ~ mean_confidence + conf_std", d, groups=d["family"]
        ).fit(reml=False)
        full = smf.mixedlm(
            "abs_error ~ mean_confidence + conf_std + ebpg_normalized", d, groups=d["family"]
        ).fit(reml=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "H2 mixed model is singular — predictors are collinear. Inspect the correlation "
            "matrix of (mean_confidence, conf_std, ebpg_normalized) before proceeding."
        ) from exc

    lr_stat = 2.0 * (full.llf - base.llf)
    p = float(stats.chi2.sf(max(lr_stat, 0.0), df=1))
    return {
        "lr_stat": float(lr_stat),
        "p_value": p,
        "significant": bool(p < ALPHA),
        "ebpg_coef": float(full.params.get("ebpg_normalized", np.nan)),
        "base_llf": float(base.llf),
        "full_llf": float(full.llf),
        "n": int(len(d)),
    }


def within_environment_discrimination(df: pd.DataFrame, seed: int = 0, n_perm: int = 2000) -> dict:
    """DECISIVE pre-registered gate for H2. See DEVIATIONS.md #1 for the amendment history.

    If normalized EBPG does not discriminate among MODELS within a FIXED environment, then any
    cross-environment correlation reduces to "environment identity predicts error" — a tautology,
    not an estimator.

    AMENDED (pre-analysis). The original rule was "median within-environment |rho| >= 0.2". That
    rule is invalid: with ~6 models per environment, Spearman's null standard deviation is about
    1/sqrt(n-1) ~ 0.45, so PURE NOISE yields median |rho| ~ 0.45 and the gate passes on nothing.
    A smoke test with zero within-environment signal by construction passed it at 0.486.

    The gate is now a SIGNED aggregation across environments, which is both directional and
    correctly calibrated:
      - per-environment signed Spearman rho(ebpg_normalized, abs_error);
      - Wilcoxon signed-rank test that the distribution of rho is centred below 0
        (directional prediction: better lung localization -> LOWER estimation error -> rho < 0);
      - a permutation null on median |rho| reported alongside, so the noise floor is visible.
    Noise averages out across environments in the signed statistic; it does not in median |rho|.
    """
    rng = np.random.default_rng(seed)
    rhos, null_medians = [], []

    for _, g in df.groupby("environment"):
        g = g.dropna(subset=["ebpg_normalized", "abs_error"])
        if g["model"].nunique() < 4:
            continue
        x = g["ebpg_normalized"].to_numpy(float)
        y = g["abs_error"].to_numpy(float)
        r = stats.spearmanr(x, y).statistic
        if np.isfinite(r):
            rhos.append(float(r))

    n_env = len(rhos)
    if n_env < 5:
        return {
            "n_environments": n_env,
            "median_abs_rho": float("nan"),
            "mean_rho": float("nan"),
            "p_value": float("nan"),
            "h2_supported": False,
            "note": "Fewer than 5 usable environments; gate cannot be evaluated.",
        }

    rhos_arr = np.array(rhos)
    # Directional: rho < 0 means better localization goes with lower estimation error.
    wilcoxon_p = float(stats.wilcoxon(rhos_arr, alternative="less").pvalue)

    # Permutation null for median |rho|, to expose the noise floor in the report.
    sizes = [g["model"].nunique() for _, g in df.groupby("environment") if g["model"].nunique() >= 4]
    for _ in range(n_perm):
        null_medians.append(
            np.median([abs(stats.spearmanr(rng.random(s), rng.random(s)).statistic) for s in sizes])
        )
    null_median = float(np.median(null_medians))

    observed_median_abs = float(np.median(np.abs(rhos_arr)))
    return {
        "n_environments": n_env,
        "median_abs_rho": observed_median_abs,
        "null_median_abs_rho": null_median,
        "mean_rho": float(np.mean(rhos_arr)),
        "p_value": wilcoxon_p,
        "h2_supported": bool(wilcoxon_p < ALPHA and np.mean(rhos_arr) < 0),
        "note": (
            "Amended gate: signed Wilcoxon across environments, directional (rho < 0). "
            f"Noise floor for median |rho| at these group sizes is ~{null_median:.3f} — "
            "compare the observed median against THAT, not against zero."
        ),
    }


def report(h1: list[CorrelationResult], h2: dict, gate: dict) -> str:
    lines = ["=" * 72, "PRE-REGISTERED RESULTS", "=" * 72, "", "H1 (severity -> estimation error):"]
    lines += [f"  {r}" for r in h1]
    lines += [
        "",
        f"H2 gate (within-environment discrimination), n={gate['n_environments']} environments:",
        f"    mean signed rho = {gate['mean_rho']:+.3f}   Wilcoxon p = {gate['p_value']:.4f}",
        f"    median |rho| = {gate['median_abs_rho']:.3f} "
        f"vs noise floor {gate.get('null_median_abs_rho', float('nan')):.3f}",
        f"    -> {'PASS' if gate.get('h2_supported') else 'FAIL (H2 unsupported)'}",
        "",
        f"H2 (nested LRT): chi2={h2['lr_stat']:.3f}, p={h2['p_value']:.4f}, "
        f"coef={h2['ebpg_coef']:+.4f}, n={h2['n']} -> "
        f"{'SUPPORTED' if (h2['significant'] and gate.get('h2_supported')) else 'NOT SUPPORTED'}",
        "",
        "Null results are reported as findings, not reframed as exploratory.",
        "=" * 72,
    ]
    return "\n".join(lines)
