"""Smoke tests validating the mathematical properties the pre-registration depends on.

These check behaviour, not just importability. If any fail, the corresponding pre-registered
analysis is invalid.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import analysis, estimators, localization, shortcuts  # noqa: E402

PASS, FAIL = "  PASS", "  FAIL"
failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{PASS if cond else FAIL}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        failures.append(name)


print("\n--- shortcuts: correlation strength ---")
rng = np.random.default_rng(0)
y = rng.integers(0, 2, size=20_000)

a1 = shortcuts.assign_artifact(y, 1.0, np.random.default_rng(1))
check("p=1.0 gives a perfect predictor", bool((a1 == y).all()), f"agree={np.mean(a1 == y):.3f}")

a0 = shortcuts.assign_artifact(y, 0.0, np.random.default_rng(2))
agree0 = float(np.mean(a0 == y))
check("p=0.0 gives an independent artifact", abs(agree0 - 0.5) < 0.02, f"agree={agree0:.3f}")

a5 = shortcuts.assign_artifact(y, 0.5, np.random.default_rng(3))
agree5 = float(np.mean(a5 == y))
check("p=0.5 gives P(a=y)=0.75", abs(agree5 - 0.75) < 0.02, f"agree={agree5:.3f}")

check("ladder has 30 train environments",
      len([e for e in shortcuts.enumerate_environments() if e.split == "train"]) == 30)
check("target splits force severity to 0",
      all(e.effective_strength == 0.0
          for e in shortcuts.enumerate_environments() if e.split == "target"))

print("\n--- shortcuts: renderers change pixels ---")
base = Image.fromarray((rng.random((224, 224)) * 200).astype(np.uint8))
for fam in shortcuts.FAMILIES:
    out = shortcuts.apply_shortcut(base, fam, 1, np.random.default_rng(4))
    changed = not np.array_equal(np.asarray(base), np.asarray(out))
    # prevalence is a sampling manipulation, so it is expected NOT to edit pixels
    check(f"{fam} renderer behaves as specified",
          changed if fam != "prevalence" else not changed)

print("\n--- localization: floor normalization ---")
mask = np.zeros((224, 224), dtype=bool)
mask[40:190, 30:100] = True
mask[40:190, 124:194] = True
phi = localization.lung_area_fraction(mask)

rand_norm = localization.random_attribution_check(mask, seed=5, trials=24)
check("random attribution normalizes to ~0", abs(rand_norm) < 0.02,
      f"norm={rand_norm:+.4f}, phi={phi:.3f}")

perfect = np.where(mask, 1.0, 0.0)
res = localization.ebpg(perfect, mask)
check("attribution fully inside mask normalizes to 1.0", abs(res.normalized - 1.0) < 1e-9,
      f"raw={res.raw:.3f}, norm={res.normalized:.3f}")

outside = np.where(mask, 0.0, 1.0)
res_out = localization.ebpg(outside, mask)
check("attribution fully outside mask normalizes to <0",
      res_out.normalized < -0.5, f"norm={res_out.normalized:+.3f}")

check("raw EBPG of random attribution equals phi (the floor)",
      abs(localization.ebpg(np.random.default_rng(6).random((224, 224)), mask).raw - phi) < 0.01)

# Rectification check: negative attribution confined to the mask must read as FULL containment.
# Without abs(), the signed sum would be negative and the ratio meaningless.
signed = np.where(mask, -1.0, 0.0)
check("negative attribution inside mask is rectified, not cancelled",
      abs(localization.ebpg(signed, mask).normalized - 1.0) < 1e-9,
      f"norm={localization.ebpg(signed, mask).normalized:.3f}")

# Uniform-magnitude attribution everywhere carries no localization signal -> normalized 0.
check("uniform-magnitude signed attribution normalizes to 0",
      abs(localization.ebpg(np.where(mask, 1.0, -1.0), mask).normalized) < 1e-9)

zero = localization.ebpg(np.zeros((224, 224)), mask)
check("degenerate all-zero attribution returns NaN, not a fabricated floor",
      np.isnan(zero.normalized))

sens = localization.mask_perturbation_sensitivity(perfect, mask)
check("mask perturbation sensitivity returns all radii", len(sens) == 5)

print("\n--- estimators: label-free contract ---")
n = 4000
true_acc = 0.82
labels = rng.integers(0, 2, size=n)
correct = rng.random(n) < true_acc
preds = np.where(correct, labels, 1 - labels)
# Confidence in the PREDICTED class: high when right, lower when wrong, always > 0.5 so that
# argmax == preds and the realised accuracy is exactly true_acc.
conf = np.where(correct, rng.beta(9, 2, n), rng.beta(3, 3, n)) * 0.49 + 0.51
probs = np.zeros((n, 2))
probs[np.arange(n), preds] = conf
probs[np.arange(n), 1 - preds] = 1 - conf
realised = float(np.mean(probs.argmax(1) == labels))
check("synthetic fixture has the intended accuracy", abs(realised - true_acc) < 0.02,
      f"realised={realised:.3f}")

atc = estimators.ATC(score="MC").fit(probs, labels)
est = atc.predict_accuracy(probs)
check("ATC-MC recovers source accuracy on source data", abs(est - realised) < 0.02,
      f"est={est:.3f} realised={realised:.3f}")

atc_ne = estimators.ATC(score="NE").fit(probs, labels)
check("ATC-NE runs and returns a probability", 0.0 <= atc_ne.predict_accuracy(probs) <= 1.0)

leaked = False
try:
    atc.predict_accuracy(probs, target_labels=labels)
except AssertionError:
    leaked = True
check("estimators refuse target labels (leakage guard)", leaked)

doc = estimators.DoC().fit(probs, labels)
check("DoC returns a probability", 0.0 <= doc.predict_accuracy(probs) <= 1.0)

preds = [(probs[:, 1] > t).astype(int) for t in (0.4, 0.5, 0.6)]
aotl = estimators.agreement_on_the_line(preds, preds, labels)
check("agreement-on-the-line returns one estimate per model", len(aotl) == 3)

raised = False
try:
    estimators.agreement_on_the_line(preds[:2], preds[:2], labels)
except ValueError:
    raised = True
check("agreement-on-the-line rejects <3 models", raised)

fa, fb = rng.normal(0, 1, (500, 16)), rng.normal(1.5, 1, (500, 16))
fd_same, fd_diff = estimators.frechet_distance(fa, fa), estimators.frechet_distance(fa, fb)
check("Frechet distance is ~0 for identical sets and larger for shifted",
      fd_same < 1e-6 and fd_diff > fd_same, f"same={fd_same:.2e} diff={fd_diff:.2f}")

print("\n--- analysis: pre-registered statistics ---")
rows = []
for fam in shortcuts.FAMILIES:
    for p in shortcuts.STRENGTHS:
        env = f"{fam}__p{p:.2f}"
        for mi in range(6):
            rows.append({
                "environment": env, "family": fam, "severity": p, "model": f"m{mi}",
                "estimator": "ATC-MC",
                "abs_error": 0.03 + 0.35 * p + rng.normal(0, 0.02),
                "mean_confidence": 0.9 - 0.1 * p + rng.normal(0, 0.01),
                "conf_std": 0.05 + rng.normal(0, 0.005),
                "ebpg_normalized": 0.6 - 0.5 * p + rng.normal(0, 0.05),
            })
        for mi in range(6):
            rows.append({
                "environment": env, "family": fam, "severity": p, "model": f"m{mi}",
                "estimator": "FlatControl", "abs_error": 0.2 + rng.normal(0, 0.02),
                "mean_confidence": 0.9 + rng.normal(0, 0.01),
                "conf_std": 0.05 + rng.normal(0, 0.005),
                "ebpg_normalized": rng.normal(0, 0.05),
            })
df = pd.DataFrame(rows)

h1 = analysis.test_h1(df, seed=7)
by_name = {r.name: r for r in h1}
check("H1 detects the planted monotone relationship",
      by_name["ATC-MC"].rho > 0.8 and by_name["ATC-MC"].significant,
      f"rho={by_name['ATC-MC'].rho:+.3f} p={by_name['ATC-MC'].p_adjusted:.2e}")
check("H1 does not fire on the flat control",
      not by_name["FlatControl"].significant, f"rho={by_name['FlatControl'].rho:+.3f}")
check("H1 uses environment as replication unit (n=30)", by_name["ATC-MC"].n == 30,
      f"n={by_name['ATC-MC'].n}")
check("BCa CI is finite and excludes 0 for the planted effect",
      np.isfinite(by_name["ATC-MC"].ci_low) and by_name["ATC-MC"].ci_low > 0,
      f"[{by_name['ATC-MC'].ci_low:+.3f}, {by_name['ATC-MC'].ci_high:+.3f}]")

adj = analysis.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.5})
check("Holm-Bonferroni is monotone and inflates p", adj["a"] <= adj["b"] <= adj["c"] and adj["a"] >= 0.01)

h2 = analysis.test_h2(df[df.estimator == "ATC-MC"])
check("H2 nested LRT runs and returns a p-value", np.isfinite(h2["p_value"]), f"p={h2['p_value']:.3e}")

gate = analysis.within_environment_discrimination(df[df.estimator == "ATC-MC"], n_perm=300)
check("within-environment gate evaluates all 30 environments", gate["n_environments"] == 30)
check("gate correctly FAILS when EBPG carries no within-environment signal",
      not gate["h2_supported"],
      f"mean rho={gate['mean_rho']:+.3f}, p={gate['p_value']:.3f}, "
      f"median|rho|={gate['median_abs_rho']:.3f} vs noise floor {gate['null_median_abs_rho']:.3f}")
check("gate reports a noise floor near the observed median under pure noise",
      abs(gate["median_abs_rho"] - gate["null_median_abs_rho"]) < 0.15,
      "confirms median|rho| alone cannot distinguish signal from noise at this group size")

# Positive control: plant a genuine within-environment signal and confirm the gate fires.
signal_rows = []
for fam in shortcuts.FAMILIES:
    for p in shortcuts.STRENGTHS:
        for mi in range(6):
            q = rng.normal()
            signal_rows.append({
                "environment": f"{fam}__p{p:.2f}", "family": fam, "severity": p,
                "model": f"m{mi}", "estimator": "ATC-MC",
                "ebpg_normalized": q,
                "abs_error": 0.2 + 0.35 * p - 0.15 * q + rng.normal(0, 0.01),
                "mean_confidence": 0.9, "conf_std": 0.05,
            })
gate_pos = analysis.within_environment_discrimination(pd.DataFrame(signal_rows), n_perm=300)
check("gate FIRES when a real within-environment signal is present",
      gate_pos["h2_supported"],
      f"mean rho={gate_pos['mean_rho']:+.3f}, p={gate_pos['p_value']:.2e}")

print(analysis.report(h1, h2, gate))

print("\n--- integrated gradients on a real module ---")
torch.manual_seed(0)
net = torch.nn.Sequential(
    torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(),
    torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 2),
)
attr = localization.integrated_gradients(net, torch.randn(1, 3, 32, 32), target=1, steps=8)
check("IG returns a spatial map of the right shape", attr.shape == (32, 32), f"shape={attr.shape}")
check("IG output is finite and non-degenerate",
      bool(np.isfinite(attr).all() and np.abs(attr).sum() > 0))

print("\n" + "=" * 72)
if failures:
    print(f"FAILED ({len(failures)}): " + ", ".join(failures))
    sys.exit(1)
print("ALL SMOKE TESTS PASSED")
