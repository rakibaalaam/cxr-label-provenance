# Pre-Registration — Reliability of Label-Free Performance Estimators Under Shortcut-Driven Shift in Chest Radiography

**Version:** 1.0 · **Date:** 2026-08-05 · **Status:** LOCKED before data analysis
**Registry target:** OSF (to be posted before Phase 2 begins)

> Any deviation from this document must be recorded in `DEVIATIONS.md` with a date and reason,
> and reported in the paper's Methods.

---

## 1. Background and motivation

Deep models for pneumonia detection routinely report 95–99% accuracy in-distribution but collapse externally.
Xin, Li & Yi (*Emergency Radiology* 2022, doi:10.1007/s10140-021-01954-x) report internal AUC 0.95 → external
AUC 0.54, with attributions on skull, mediastinum and abdomen. Shortcut learning is the established mechanism
(DeGrave et al., *Nat. Mach. Intell.* 2021, doi:10.1038/s42256-021-00338-7; Zech et al., *PLOS Med.* 2018,
arXiv:1807.00431).

A hospital deciding whether to deploy a model on its own unlabeled data would reach for a **label-free
performance estimator**: ATC (Garg et al., ICLR 2022, arXiv:2201.04234), agreement-on-the-line
(Baek et al., NeurIPS 2022, arXiv:2206.13089), AutoEval (Deng & Zheng, CVPR 2021, arXiv:2007.02915), or
difference-of-confidences. **All are output-space methods**: they read confidence or inter-model agreement.
Their known failure mode is the *confidently wrong* model — which is exactly the shortcut regime.

Viviano, Simpson, Dutil, Bengio & Cohen (ICLR 2021, arXiv:1910.00199) showed that *correcting* attribution
toward expert-labelled regions does **not** reliably improve generalization. We therefore do **not** claim
attribution correction improves generalization. We ask the untested adjacent question: does attribution
**measurement** improve generalization **prediction**?

## 2. Hypotheses

**H1 (primary, confirmatory).** The absolute estimation error of output-space label-free performance
estimators increases monotonically with shortcut severity *s*.
*Directional prediction:* Spearman ρ(s, |estimation error|) > 0.

**H2 (primary, confirmatory).** Normalized anatomical localization carries information about estimator failure
that confidence does not.
*Directional prediction:* adding normalized EBPG-lung to a model predicting |estimation error| from
confidence-based features yields a significant improvement in nested model comparison.

**H4 (POST-HOC — added 2026-10-11, see DEVIATIONS.md #3).** A substantial share of the
external-validation drop onto NIH ChestX-ray14 is attributable to its NLP-mined label noise rather
than to population shift.
*Directional prediction:* the label PPV required to reproduce the observed drop by label corruption
alone falls inside the precision range Wang et al. (CVPR 2017) report for the Pneumonia class
(0.444-0.889), and is consistent across architectures.
*Pre-specified before the confirmatory data exists:* the PPV grid, replicate count, reference
precision values and model set are fixed in code before the full ChestX-ray14 arm is downloaded.
*Falsified if:* the required PPV lies outside the published range, or varies widely across models
(which would indicate model-specific domain sensitivity rather than a measurement artefact).

**Experiment D (pre-registered 2026-11-02, before any reference label was read; full text in
DEVIATIONS.md #4).** Measures NIH label quality against radiologist reference standards (RSNA/STR
adjudication mapped to NIH files; optionally Google's adjudicated airspace-opacity labels) and
tests, on identical images, whether the AUC gap between NLP and radiologist labels matches the
class-conditional closed form `AUC_noisy - 0.5 = (AUC_ref - 0.5)(PPV + NPV - 1)`. Predictions
D-P1 to D-P5 and their refutation criteria are fixed there and enforced by a regression test.
The label-level D-P1 value was computed during code validation after #4 was written and missed
the predicted interval (DEVIATIONS.md #7).

**H3 (secondary).** H1 and H2 hold at edge-deployable model scale (MobileNetV3-Small, EfficientNet-B0)
as well as at large-backbone scale.

**H0 for each:** no monotone relationship / no improvement in nested comparison. **A null result is a
reportable outcome and will be published as such.**

## 3. Design

### 3.1 The shortcut severity ladder (the primary instrument)

Real datasets confound shortcut severity with institution, scanner, label definition, and population. We
therefore make shortcut severity a **controlled, known variable** by injecting shortcuts into a fixed image
pool at graded strength.

Five shortcut families, motivated by documented real-world shortcuts:

| Family | Manipulation | Real-world basis |
|---|---|---|
| `text_token` | Burned-in alphanumeric marker | DeGrave et al. 2021 |
| `laterality` | "L"/"R" corner marker | DeGrave et al. 2021 |
| `collimation` | Border/field-of-view crop artifact | DeGrave et al. 2021 |
| `exposure` | Gamma / window-level shift | doi:10.1148/ryai.250731 |
| `prevalence` | Site-prevalence manipulation | Zech et al. 2018 |

Each family is injected at **correlation strength** *p* ∈ {0.00, 0.25, 0.50, 0.75, 0.90, 1.00} between the
artifact and the label in the **training** split, and set to *independent of label* in the **target** split.

- **Environments:** 5 families × 6 strengths = **30 training environments**, each with a matched target split.
- Severity is defined as *s = p*, known by construction — no confounding with institution or label definition.
- **This solves the statistical power problem.** Prior design had 4 nominal domains (2 truly independent),
  where Spearman cannot reach two-sided p<0.05 even at ρ=1.0 (n=4 → 24 permutations → two-sided p=0.083).

### 3.2 Real-domain external check (secondary)

The controlled ladder is the primary evidence. A secondary, honestly-labelled external check uses genuinely
distinct institutions only:

- **Kermany** (Guangzhou Women & Children's Medical Center, pediatric 1–5)
- **NIH ChestX-ray14** (NIH Clinical Center, adult)
- **PadChest** (San Juan Hospital, Alicante — stratified subset), further split by manufacturer

**RSNA is excluded as a separate domain**: it is 30,000 images drawn from NIH CXR8
(Shih et al., *Radiology: AI* 2019, doi:10.1148/ryai.2019180041). **COVIDx is excluded entirely**: its
normal/pneumonia strata are built from RSNA and it is source-confounded by construction, which is
self-refuting in a shortcut-learning study.

We will state plainly that this gives **3 independent institutions**, and will not compute a headline
correlation on n=3.

### 3.3 Models

- **Fine-tuned:** ResNet18, ResNet50, DenseNet121, MobileNetV2, MobileNetV3-Small, EfficientNet-B0,
  EfficientNetV2-S.
- **Frozen encoder + linear probe:** ViT-B/16, Swin-T, DeiT-S, ConvNeXt-T, DINOv2-B, Rad-DINO, BiomedCLIP.
- Fine-tuned and probed models are analyzed as **separate strata**, never pooled into one correlation
  (they differ in training protocol, not only architecture).

### 3.4 Estimators evaluated

`ATC-NE`, `ATC-MC`, `AgreementOnTheLine`, `AutoEval-FD`, `DoC`, `AvgConfidence`, `PredictionEntropy`.
Plus the proposed anatomical feature: **EBPG-lung**, normalized.

## 4. Measures

**Primary outcome.** |estimation error| = |estimated target accuracy − true target accuracy| (labels used
*only* to compute ground truth, never by the estimators).

**EBPG-lung (named as prior art, not as a new metric).** The Energy-Based Pointing Game of Score-CAM
(Wang et al., arXiv:1910.01279 §4.3), `Σ L∈mask / (Σ L∈mask + Σ L∉mask)`, with the lung mask replacing the
bounding box. Lineage: pointing game, Zhang et al., arXiv:1608.00507 / doi:10.1007/s11263-017-1059-x.

**Mandatory normalization.** Raw EBPG-lung has a floor equal to the lung-area fraction φ (a uniform random
attribution map scores φ). φ varies across environments for purely geometric reasons — pediatric films are
tightly collimated, adult films include shoulders and abdomen. We therefore report:
- φ per environment (the random-attribution floor),
- **normalized EBPG-lung = (EBPG − φ) / (1 − φ)**, which is the pre-registered analysis variable.
Raw EBPG-lung will never be used as the analysis variable.

**Attributor.** Pre-committed: **Integrated Gradients**, 64 steps, black baseline, at 224×224.
Sensitivity analyses (reported, not used for the primary test): Grad-CAM, Grad-CAM++, SmoothGrad;
IG steps ∈ {32, 128}; white and blurred baselines. Justification for treating attribution as unreliable
by default: Adebayo et al. (arXiv:1810.03292); Arun et al. (doi:10.1148/ryai.2021200267); Saporta et al.
(doi:10.1038/s42256-022-00536-x) — all three report saliency unreliability, the latter two on chest
radiographs specifically.

## 5. Analysis plan

**H1.** Spearman ρ between *s* and |estimation error|, computed **per estimator**, with the **environment**
as the replication unit (n=30). 95% CI by BCa bootstrap over environments (10,000 resamples).
Holm–Bonferroni correction across the 7 estimators. α = 0.05, two-sided.

**H2.** Nested comparison. Base model: |estimation error| ~ confidence features. Full model: + normalized
EBPG-lung. Linear mixed-effects with random intercept for shortcut family; likelihood-ratio test.
Report adjusted R² for both, and the effect size, not only the p-value.

**H3.** H1/H2 repeated within the edge-scale stratum; report interaction with model scale.

**Within-environment discrimination check (decisive, pre-registered).** If normalized EBPG-lung does not
discriminate *among models within a fixed environment*, then any cross-environment correlation reduces to
"environment identity predicts error," which is a tautology.

> **AMENDED 2026-08-05, before any data analysis — see `DEVIATIONS.md` #1.** The original rule
> (median within-environment |ρ| ≥ 0.2) was invalid: at ~6 models per environment the Spearman null SD is
> ≈ 1/√(n−1) ≈ 0.45, so pure noise yields median |ρ| ≈ 0.35–0.45 and the gate would have passed on data with
> no signal at all. Taking |ρ| before aggregating discards sign, so noise accumulates instead of cancelling.

The gate is a **signed** aggregation across environments:
1. per-environment signed Spearman ρ(normalized EBPG, |estimation error|);
2. one-sided Wilcoxon signed-rank test that the ρ distribution is centred **below 0** — the directional
   prediction is that better lung localization goes with *lower* estimation error;
3. **the gate passes only if p < 0.05 and mean ρ < 0**;
4. a permutation null for median |ρ| is computed and reported alongside, so the noise floor is explicit
   rather than implicit.

**H2 is supported only if both the nested LRT and this gate pass.** Validated against a null fixture
(correctly fails: mean ρ = +0.086, p = 0.84) and a positive-control fixture (correctly fires: mean ρ = −0.977,
p = 2.5e-07); both assertions live in `tests/test_smoke.py`.

## 6. Controls, floors, and known threats

| Threat | Control |
|---|---|
| Geometric floor artifact | Report φ per environment; analyze normalized EBPG only |
| Segmentation domain shift (adult-trained U-Net degrades on pediatric films, arXiv:2211.02475) | Per-environment Dice on a manually reviewed stratified sample (n=50/domain); sensitivity of EBPG to mask perturbation (dilation/erosion ±5 px) |
| Attribution instability | Pre-committed attributor + full sensitivity grid |
| Pseudo-replication | Environment is the replication unit; fine-tuned and probed models never pooled |
| Duplicate leakage | MD5 **and** perceptual hash (pHash, Hamming ≤ 5) **and** embedding near-duplicate detection, applied **across** splits and domains, not only within |
| Patient leakage | Patient-level splits wherever patient IDs exist; where they do not (Kermany), this is stated as a limitation |
| Label estimand mismatch | Cross-domain claims restricted; cite Oakden-Rayner (arXiv:1907.12720) on NIH label PPV and Cohen et al. (arXiv:2002.02497) on cross-domain limits |

## 7. Sample size and power

Primary test n = 30 environments. For Spearman at α=0.05 two-sided, power ≥ 0.80 requires |ρ| ≥ 0.50 at n=30.
We regard ρ ≥ 0.50 as the minimum effect of practical interest: a weaker relationship would not support
clinical reliance on these estimators either way.

## 8. What would falsify our claims

- **H1 falsified** if estimation error is flat or decreasing in *s* (ρ ≤ 0 or CI spanning 0 for the majority
  of estimators). Interpretation: output-space estimators are robust to shortcut shift — a useful, publishable
  reassurance.
- **H2 falsified** if the nested comparison is non-significant, or if median within-environment |ρ| < 0.2.
  Interpretation: consistent with and extending Viviano et al. — anatomical signal adds nothing, and the paper
  reports that.

Both null outcomes will be reported in full. No hypothesis will be reframed post hoc as exploratory.

## 9. Exploratory (explicitly not confirmatory)

Shortcut-family interactions; combined multi-shortcut environments; conformal/selective prediction under the
ladder (reported as *empirical coverage only*, with **no** distribution-free guarantee claimed — weighted
conformal (arXiv:1904.06019) requires a covariate-density ratio that is a function of x alone, which our
setting does not provide); energy/latency profiling.

## 10. Compute and data

Colab/Kaggle free tier, single T4/P100 16 GB. Frozen-encoder embeddings extracted once and cached.
Public data only. PadChest used as a stratified subset for storage reasons.

## 11. Deviations

None at time of locking.
