# Deviations from Pre-Registration

Every departure from `PREREGISTRATION.md` is logged here with date, reason, and whether it
occurred before or after data analysis began. This file is reported in the paper's Methods.

---

## #1 — H2 within-environment gate replaced

**Date:** 2026-08-05
**Stage:** **BEFORE any data analysis.** No real data had been loaded, no model trained, no result
observed. This is a pre-analysis amendment, not a post-hoc revision.

**Original rule (PREREGISTRATION.md section 5):**
> "If the median within-environment |rho| < 0.2, H2 is declared unsupported."

**Why it was invalid:** with ~6 models per environment, Spearman's null standard deviation is
approximately 1/sqrt(n-1) ~ 0.45. Pure noise therefore produces a median |rho| of roughly 0.35–0.45,
comfortably above the 0.2 threshold. **The gate would have passed on data containing no signal at
all.** This was caught by a smoke test (`tests/test_smoke.py`) built with zero within-environment
signal by construction: the original gate passed it at median |rho| = 0.486 against a measured
permutation noise floor of 0.343.

Taking the absolute value before aggregating discards sign, so noise accumulates instead of
cancelling. That is the root error.

**Replacement rule:**
1. Compute the **signed** Spearman rho(ebpg_normalized, abs_error) per environment.
2. Wilcoxon signed-rank test, one-sided, that the distribution is centred **below zero** — the
   directional prediction is that better lung localization goes with *lower* estimation error.
3. H2 gate passes only if p < 0.05 **and** mean rho < 0.
4. A permutation null for median |rho| is computed and reported alongside, so the noise floor is
   visible in the output rather than implicit.

Signed aggregation is correctly calibrated (noise cancels across environments) and directional,
which the original rule was not.

**Validation:** the amended gate correctly FAILS the null fixture (mean rho = +0.086, p = 0.839) and
correctly FIRES on a positive-control fixture with a planted within-environment signal
(mean rho = -0.977, p = 2.5e-07). Both assertions are in the test suite.

**Effect on the hypothesis:** none. H2 is unchanged; only its gate is corrected. The gate remains
strictly harder to pass than before, so this amendment cannot inflate the chance of supporting H2.

---

## #2 — `test_h2` now raises on degenerate predictors

**Date:** 2026-08-05
**Stage:** before data analysis.

Zero-variance predictors are collinear with the intercept and made the mixed model singular,
surfacing as an opaque `LinAlgError` from inside the optimizer. `analysis.test_h2` now checks
predictor variance and family count up front and raises an interpretable error. No change to the
statistical procedure — a diagnostics improvement only.

---

## #3 — Added H4 (label provenance) after the main results were seen

**Date:** 2026-10-11
**Stage:** **AFTER** the two main full runs were complete and inspected. This is a post-hoc
hypothesis, and it is recorded as one.

**What happened.** The pre-registered hypotheses (H1–H3) concerned the proposed architecture. They
were tested and largely not supported: three of four components reverse sign between training
directions, and the proposed model is not significantly better than any strong baseline in either.
While reading those results, an unanticipated pattern appeared — training on adult RSNA, the
*pediatric* external set degraded 0.052 AUC while the *same-population adult* NIH set degraded
0.200. That prompted H4.

**H4 (post-hoc, confirmatory only on new data).** A substantial share of the external-validation
drop onto NIH ChestX-ray14 is attributable to NLP-mined label noise rather than to domain shift.

**Honest status of each piece of evidence:**

| Evidence | Status |
|---|---|
| Observational asymmetry (0.052 vs 0.200) | **Post-hoc**, discovered in the completed runs |
| Dose-response simulation code | Written after seeing the asymmetry |
| Dose-response result on the 5% NIH sample | **Already observed during development** (median PPV 0.575; 84.3% of drop explained at PPV 0.66). NOT blind. |
| Dose-response on the FULL ChestX-ray14 arm | **Pre-specified before that data exists.** Grid, model set, n_rep, and the PPV reference values from Wang et al. are fixed in the notebook before the full NIH arm is downloaded. |
| Label-swap control (Experiment B) | **Pre-specified.** Never run; the arm does not yet exist. |

**Why the simulation cannot be tuned to the answer.** The reference PPVs (0.889 / 0.660 / 0.444)
are Wang et al.'s own published Pneumonia precision figures, fixed before the run. The sweep grid
and replicate count are fixed in code. The only free quantity is the observed external drop, which
comes from held-out data the analysis never touches.

**How to report this.** H4 must be presented as an exploratory finding that generated a
pre-specified confirmatory test on new data (full NIH + the radiologist-annotated subset), not as a
pre-registered primary hypothesis. Presenting it otherwise would be HARKing.

---

## #4 — Experiment D: measured label quality (PRE-REGISTERED before any reference label is read)

**Date:** 2026-11-02
**Stage:** after both full runs (H4 is post-hoc, see #3), but **BEFORE any reference-standard
label file has been downloaded, opened or joined to NIH labels**. At the time of writing, no
agreement statistic between the NIH ChestX-ray14 labels and any radiologist reference has been
computed by us. The files below were located (URLs only) and not read.

**What was already known when this was written (disclosed so the reader can discount it):**

1. Experiment C is a Monte Carlo of a closed-form identity. Under class-conditional label noise
   that is independent of the model score (Menon et al., ICML 2015; Scott, AISTATS 2015),
   `AUC_obs - 0.5 = (AUC_ref - 0.5) * M`, where `M = PPV + NPV - 1` (markedness) of the noisy label
   against the reference. With clean negatives this is `PPV*AUC + (1-PPV)*0.5`, the curve
   Experiment C simulates. Experiment C is therefore reported as the closed form, not as
   independent evidence.
2. The markedness *implied* by the observed drops (in-domain AUC -> NIH-full AUC, closed form),
   computed 2026-11-02 from the delivered run outputs:
   RSNA-trained models: median 0.570 (range 0.501-0.607, 18 models);
   Kermany-trained models: median 0.399 (range 0.236-0.474, 17 models).
3. Wang et al. (CVPR 2017) report Pneumonia label precision between 0.444 and 0.889 depending on
   the evaluation set; Oakden-Rayner (Acad Radiol 2020) reports visual PPVs 10-30% below the
   documented values for ChestX-ray14.

**Reference standards (fixed now):**

- **R1 — RSNA/STR adjudicated labels** (Shih et al., Radiol Artif Intell 2019), mapped to NIH
  image IDs with RSNA's official mapping file
  (`pneumonia-challenge-dataset-mappings_2018.json`) and the adjudicated annotation file
  (`pneumonia-challenge-annotations-adjudicated-kaggle_2018.json`), both from RSNA's public
  challenge page. Reference positive = "Lung Opacity" (at least one adjudicated box).
  Fallback if the mapping cannot be used: the Kaggle stage-2 labels joined by pHash (Hamming <= 5).
- **R2 — Google adjudicated four-findings labels** (Majkowska et al., Radiology 2020), Google Cloud
  public bucket `gcs-public-data--healthcare-nih-chest-xray-labels/four_findings_expert_labels/`.
  Reference positive = adjudicated airspace opacity present.

**Population:** the NIH-full evaluation arm exactly as already built (all NIH "Pneumonia"
positives + 3:1 "No Finding" negatives, after pHash leakage removal), restricted to images that
carry the reference label and were not in the model's training/validation pool.

**Pre-registered predictions and refutation criteria:**

| ID | Prediction | Refuted if |
|---|---|---|
| D-P1 | Markedness of the NIH label against R1 on the covered images, `M1`, lies in [0.45, 0.70] (point 0.57). PPV in [0.50, 0.75]. | `M1 >= 0.80` or `M1 <= 0.35` |
| D-P2 (primary) | Same images, same model, only the label changes: `AUC(score, R1) > AUC(score, NIH)` for >= 90% of model-seeds in each direction. The closed form `dHat = (AUC_R1 - 0.5)(1 - M1)` predicts the observed gap: median ratio observed/predicted in [0.75, 1.33]. | gap <= 0 for > 20% of model-seeds in either direction, or median ratio < 0.5 or > 2 |
| D-P3 | The RSNA-direction NIH-full AUC is predicted from in-domain AUC and measured `M1` alone (`0.5 + (AUC_in - 0.5) * M1`) within 0.05 AUC for the median model. | median absolute error > 0.05 |
| D-P4 | Decomposition on covered images: label share of the drop `(AUC_R1 - AUC_NIH)/(AUC_in - AUC_NIH)` is larger in the RSNA direction than in the Kermany direction, and >= 0.60 in the RSNA direction (median model). | either condition fails |
| D-P5 | PPV of NIH "Pneumonia" against R2 airspace opacity <= 0.80 (point 0.60). | Wilson 95% CI lower bound > 0.80 |

**Fixed analysis choices:** AUC by `roc_auc_score`; per model, the mean over available seeds;
CIs by 2,000 image-level bootstrap resamples (seed 1337); covered-image minimum 30 positives and
30 negatives per direction, otherwise the test is reported as under-powered and not evaluated.
Results are reported whatever they are, including refutation.

**Not pre-registered (labelled exploratory in the paper):** patient-level leakage sensitivity
using NIH patient IDs from the mapping; pixel-identity check of mapped RSNA/NIH pairs;
temperature scaling; the architecture-invariance spread analysis (already seen, #3).

---

## #5 — Kermany-direction splits built from an older image index

**Date:** 2026-11-02 (found while auditing the full-run outputs).
**Stage:** after data analysis.

The Kermany-direction `splits.csv` predates a later re-index: its NIH 5% sample arm has 2,837
images (56 positives) while the current index has 2,736 (50 positives), and 35 RSNA files absent
from the current index were regenerated from the DICOMs. The splits were not rebuilt, so every
Kermany-direction model was trained and tested on the same, frozen split. The only effect is that
the small NIH-sample external arm differs between the two directions; the primary NIH-full arm
is built independently in Section 20 and is identical in construction for both. Reported in
Methods as a limitation.

---

## #6 — Missing checkpoints repaired by retraining (if the repair cell runs)

**Date:** 2026-11-02
**Stage:** after data analysis.

Six Kermany-direction model-seeds (DINOv2-B x3, Rad-DINO x3) and four RSNA-direction model-seeds
(DeiT-S s0 and s1, Swin-T s1 and s2) have predictions but no readable best checkpoint (0-byte
files, consistent with Google Drive running out of quota). Section 20 needs the weights. The
repair cell moves ALL predictions of each affected model-seed to `predictions/_stale/`, deletes
the broken checkpoint and retrains that model-seed with the unchanged config and seed, so every
reported number for it comes from one consistent run. Old and new in-domain AUCs are both
logged in `checkpoint_repair_log.csv`. No other model is touched.

---

## #7 — D-P1 label-level value computed during parser validation (after #4)

**Date:** 2026-11-02, after #4 above was written and saved.
**Stage:** label files only; no model output involved.

To make sure the notebook parses the real RSNA files correctly, the label-level agreement was
computed on the FULL mapped NIH population (every v2020 "Pneumonia" image and every exact
"No Finding" image that RSNA re-read; before the arm's 3:1 sampling and leakage removal):

| | RSNA Lung Opacity | RSNA No Opacity / Not Normal | RSNA Normal | n |
|---|---|---|---|---|
| NIH Pneumonia | 414 | 335 | 143 | 892 of 1,431 |
| NIH No Finding | 668 | 2,139 | 4,635 | 7,442 |

PPV 0.464 (Wilson 95% CI 0.432-0.497), NPV 0.910 (0.904-0.917), markedness 0.374.

**This misses the D-P1 prediction interval** (predicted markedness 0.45-0.70, PPV 0.50-0.75).
It does not cross the refutation threshold (<= 0.35). The pre-registered criteria are NOT
changed. The notebook recomputes D-P1 on the arm population, and that value is the one reported
against D-P1; this full-population value is reported as context. Consequence anticipated now,
before any model output is joined: with markedness ~0.37 the class-conditional closed form
predicts a larger RSNA->NIH drop (~0.30) than observed (~0.20), so D-P3 is likely to fail, which
would indicate instance-dependent label noise (NIH-positive/RSNA-negative images are mostly
"Not Normal", i.e. abnormal, not random negatives).

---

## #8 — RSNA "patient-level" split is image-level with respect to real patients

**Date:** 2026-11-02 (found while reading the RSNA mapping file's schema; no effect computed yet).
**Stage:** after data analysis.

The Kaggle RSNA `patientId` is a per-image UUID (30,000 unique IDs for 30,000 NIH images), not a
person identifier. NIH patients often have several radiographs, and Shih et al. sampled images,
not patients, so one real patient can have images in both the RSNA training and test splits. The
RSNA-direction split (GroupShuffleSplit on `patientId`) is therefore image-level with respect to
real patients, and the manuscript must not call it patient-level.

Correction (exploratory, reported whatever it shows): the RSNA mapping gives each RSNA image's
NIH filename, whose first 8 digits are the NIH patient ID. The notebook (Section 21) counts RSNA
test images whose NIH patient also has an image in RSNA train/val, and reports in-domain AUC on
the patient-disjoint test subset next to the full test set for every model. The same patient IDs
give a patient-level (not only image-level) leakage exclusion for the NIH-full arm, reported as a
sensitivity analysis. The primary analyses are not re-defined.

---

## #9 — RSNA-direction Experiment D population is thinned by a label-dependent exclusion

**Date:** 2026-11-03, after both final runs were delivered and all D verdicts had been computed.
**Stage:** after data analysis. Nothing below changes a criterion or a verdict.

The pre-registered population (#4) is the NIH-full arm "restricted to images ... not in the
model's training/validation pool". In the RSNA direction that pool was sampled by RSNA class
(up to 5,000 "Lung Opacity" and 5,000 "Normal"; "No Lung Opacity / Not Normal" never sampled),
so whether a covered NIH image is excluded depends on its reference label. Covered counts by
direction (Kermany direction: no exclusion applied):

| NIH label / RSNA class | Kermany dir. | RSNA dir. | removed |
|---|---|---|---|
| Pneumonia / Lung Opacity | 414 | 155 | 63% |
| Pneumonia / Not Normal | 334 | 325 | 3% |
| Pneumonia / Normal | 143 | 87 | 39% |
| No Finding / Lung Opacity | 60 | 28 | 53% |
| No Finding / Not Normal | 169 | 163 | 4% |
| No Finding / Normal | 335 | 193 | 42% |

The RSNA-direction covered set is therefore enriched for NIH-positive / RSNA-negative images,
which pushes its PPV (0.273) and markedness (0.200) below the Kermany-direction values (0.465,
0.358) and the all-mapped-images context value (0.464, 0.374).

**Reporting:** both directions' verdicts are reported exactly as computed (D-P1 Kermany NOT
CONFIRMED, RSNA REFUTED). The paper states that the RSNA-direction value is not an unbiased
estimate of NIH label quality, for the reason above, and that the Kermany-direction value is the
less biased one (post-hoc observation).

**Robustness (approximate, from the printed medians):** with M = 0.358 instead of 0.200, the
RSNA-direction D-P2 median ratio is about 0.49 (still below the 0.5 refutation threshold) and the
D-P3 median error is about 0.10 (still above 0.05). The D-P2 and D-P3 refutations do not depend
on the biased M.

## #10 — Exploratory decomposition of the NIH-full drop (added after D-P4 was refuted)

**Date:** 2026-11-03, after both final runs were delivered and every D verdict was known.
**Stage:** after data analysis. Exploratory; no criterion or verdict changes.

D-P4 predicted that label noise would explain at least 60% of the RSNA-direction drop. It was
refuted in both directions (label share 0.409 RSNA, 0.331 Kermany). To ask where the rest of the
drop comes from, the notebook (Section 22, cell after temperature scaling) re-scores the same
per-image predictions along a chain in which each step changes one thing:

1. in-domain test → covered NIH copies, RSNA/STR label, Lung Opacity vs Normal (image and
   population shift; the label task matches RSNA training);
2. → Lung Opacity vs rest (radiologist "No Lung Opacity / Not Normal" films become negatives);
3. → NIH NLP label on the same images (label provenance; equals the same-image gap);
4. → the whole NIH-full arm (images the radiologists did not re-read).

The steps add up exactly to the drop. Because a sequential decomposition depends on order, the
label and spectrum steps are also reported in the reverse order, and the chain is repeated on
patient-disjoint images (#8). Summaries are means over models with in-domain AUC ≥ 0.70, so the
steps add up to the mean drop.

**Reporting:** the decomposition is labelled exploratory (post hoc) in every table, figure and
caption that shows it (Table 9 / Table S12 per direction, Figure 8 / fig32, and the journal
package's Figure 5 and Table 4). It is not used to revise D-P4, and the paper says that it was
designed after D-P4 had failed.

Same date, not a deviation but recorded here: `count_params` counted only trainable parameters,
so frozen-encoder linear probes reported about 0.002M. It now counts every parameter used at
inference; trainable parameters are reported in a separate column (Table 2, Table S11).

---

## #11 — Erratum: the patient-disjoint sensitivity analyses (#8) dropped nothing when R1 was cached

**Date:** 2026-11-04, found while checking the third pair of runs (journal package).
**Stage:** after data analysis. Bug fix in a sensitivity analysis; no criterion or verdict changes.

The R1 table is written to the cache once and read back with `pd.read_csv` on later runs. Read
back, the zero-padded NIH patient ID ("00000001") became an integer (1), so comparing it with the
first 8 characters of `Image Index` never matched and `patient_in_pool` was False for every image.
Every run after the first read the cached table, including all RSNA-direction runs. As a result,
the patient-disjoint results promised in #8 for the NIH-full arm and the same-image set
(`gap_patient_disjoint`, `auc_nihfull_arm_patient_disjoint`, the decomposition's
"covered, patient-disjoint" rows) equalled the unrestricted results. The real-patient audit of
the RSNA test split was not affected (both sides read the same column), and neither was any
pre-specified verdict, since these all use the full covered set.

Kermany-trained models have no NIH patient in training, so in that direction the patient-disjoint
and unrestricted sets are correctly identical.

**Fix:** the cached table is read with these columns as text; the Experiment D cell prints how
many covered images share a patient with the training pool, and `flow_counts.json` records it.
`tests/test_notebook_exec.py` checks the cached read, and the e2e harness now plants follow-up
films of covered patients in the RSNA training pool and checks that they leave the
patient-disjoint set. The RSNA direction must be re-run (inference only) to replace these numbers.

**Result after the fix (RSNA direction re-run, 2026-11-05; inference only, verdicts identical):**
482 of the 951 covered images belong to a patient with another image in the RSNA train/val pool,
so the patient-disjoint covered set has 469 images. The same-image gap is not explained by
patient overlap: median 0.113 [IQR 0.101-0.121] on patient-disjoint images vs 0.099 on all
covered images, positive for all 19 architectures (lowest 0.084). In the decomposition the shift
step rises from 0.004 to 0.029 on patient-disjoint images, about the same as the in-domain
optimism from shared patients (mean 0.027, median 0.024 across models), because the chain still
starts from the all-image internal AUC.

---

## #12 — Exploratory summaries and presentation changes added before submission to Medinformatics

**Date:** 2026-12-04, while preparing the manuscript for Medinformatics, after every verdict was known.
**Stage:** after data analysis. Exploratory; no model was retrained, no image was re-scored, and no
criterion or verdict changed.

`manuscript/src/derived_stats_medin.py` computes the following from the per-architecture result
tables the notebook wrote (Supplementary File S2) and stores them as Table S53:

1. the number of architectures whose 95% image-level bootstrap CI of the same-image gap excludes 0
   (Kermany direction 18 of 19, the exception being Rad-DINO with a CI entirely below 0; RSNA
   direction 19 of 19);
2. the gap, label share and NIH-full drop without Rad-DINO, whose encoder was pretrained without
   labels on all ChestX-ray14 images (median gap 0.091 and 0.101; NIH-full drop 0.278 and 0.209);
3. the RSNA-direction D-P4 label share recomputed with the patient-disjoint internal AUC
   (Table S44): median 0.45 (IQR 0.41-0.52), still below the 0.60 threshold;
4. the order-averaged (two-factor Shapley) shares of the label and case-mix steps of the
   exploratory decomposition (#10), the mean of the forward and reverse orders: label 40% and 72%,
   case mix 29% and 43% (Kermany and RSNA directions).

Not done, because they need per-image scores that the result tables do not hold: a CI for the
median gap across architectures, a patient-clustered bootstrap, and a three-class noise model.
D-P5 stays NOT EVALUATED (the R2 adjudicated labels were not obtained).

Presentation only: Figures 1-6 were redrawn from the same result tables by
`manuscript/src/make_figures_medin.py`; Figure 3c now shows one marker per architecture with its
bootstrap CI. Table 5 adds "borderline (CI includes 0.35)" to the Kermany-direction D-P1 verdict,
which the notebook reports as NOT CONFIRMED (refutation threshold not crossed); the verdict is
unchanged.

**Addendum, 2026-12-05** (same stage; exploratory; no criterion or verdict changed). Also computed by
`derived_stats_medin.py` and stored in Table S53:

5. the drop on every external set as the median [IQR] across the 19 architectures, with the SD with
   and without Rad-DINO (Kermany-trained models on RSNA: SD 0.059, 0.033 without Rad-DINO), so that
   the text reports the statistic Figure 2 plots;
6. for Not Normal radiographs, the mean score of NLP-positive minus NLP-negative radiographs within
   each architecture (Tables S23 and S47), with an exact two-sided sign test across the 19
   architectures: median 0.193 [0.122-0.207], 19 of 19 positive, in the RSNA direction and 0.030
   [0.013-0.049], 17 of 19, in the Kermany direction (both p < 0.001). The architectures share the
   same radiographs, so the test describes consistency across architectures, not sampling
   uncertainty.

Presentation only: the closed-form figure moved to the supplement (Figure S47) and the
per-architecture decomposition bars became Figure S48, so the main text has Figures 1-5; Figure 1
was redrawn as a design table and a study-flow diagram; Table 3 lost its lower cross-tabulation and
Table 4 its decomposition panel (both duplicated figures); Table 5 has one column per element of
each prediction. The D-P5 wording now says only what was verified: the files placed as R2 had the
14 NIH finding columns and no airspace-opacity column.

## #13 — D-P5 evaluated; image-level analyses from the per-image scores

**Date:** 2026-12-05, after every other verdict was known.
**Stage:** after data analysis. D-P5 was evaluated with its pre-registered rule and threshold;
everything else below is post hoc. No model was retrained, no image was re-scored and no other
criterion or verdict changed.

**Inputs.** `manuscript/src/image_level_medin.py` read the notebook's per-image scores
(`results/predictions/*.npz`) of both final runs. It rebuilt R1 from RSNA's mapping and adjudicated
annotation files (SHA-256 `803ce79e…10bf27` and `f8f5c54b…b18fb`) with the notebook's rules and
stopped unless it reproduced every published same-image AUC of the 114 model-seeds, the NIH-full
arm AUCs, the flow counts and both cross-tabulations (largest absolute difference 1.1e-16). The
output, `manuscript/src/image_level_medin.json`, feeds Tables 3-5, Figure 1b, Figure 3c and
Supplementary File S2, Tables S54 to S58.

**Source change for R2.** The plan named Google's public bucket
`gcs-public-data--healthcare-nih-chest-xray-labels/four_findings_expert_labels/`, which returned
HTTP 403 on 2026-12-05. The labels were taken instead from the copy redistributed with
torchxrayvision (`google2019_nih-chest-xray-labels.csv.gz`, SHA-256 `1d1b846e…8048`; 4,376 rows:
2,414 validation and 1,962 test, against the 2,412 validation images reported by Majkowska et al.).
Its NIH "Finding Labels" column matched the NIH label of every arm image it covers (asserted by the
script). Reference positive: adjudicated airspace opacity present, as planned.

**Population.** The NIH-full arm restricted to images with an R2 label: 230 radiographs (76
NLP-positive) in the Kermany direction and 207 (60) in the RSNA direction, above the 30/30 minimum.
The one RSNA-pool image removed at the same-image step (`00030079_066.png`) has no R2 label, so the
population is the one the plan specifies. Only 63 and 41 of these radiographs were also re-read by
RSNA/STR.

**D-P5 result.** PPV 0.776 (Wilson 95% CI 0.671-0.855) and 0.767 (0.646-0.856): CONFIRMED in both
directions by the plan's rule (refuted only if the lower limit exceeds 0.80). The upper limits
exceed 0.80, so the data do not exclude a PPV above 0.80; the paper says so. NPV 0.682 and 0.667;
markedness 0.458 (0.340-0.576) and 0.433 (0.302-0.562).

**Post hoc analyses** (labelled post hoc in the paper; Tables S54 to S58):

1. Same-image gap against R2 (median 0.162 and 0.155; positive for 19 of 19 architectures in both
   directions) and R1 vs R2 agreement on the radiographs with both labels (kappa 0.63 and 0.45;
   R2 called airspace opacity on 12 of the 21 radiographs that RSNA/STR called Not Normal in each
   direction). Table S54.
2. Patient-cluster bootstrap (2,000 resamples of the 1,200 and 839 patients with all their
   radiographs, internal test radiographs resampled independently; seed 1337): median gap 0.089
   (0.060-0.118) and 0.099 (0.061-0.140); median label share 0.331 (0.228-0.394) and 0.409
   (0.274-0.526), so the RSNA upper limit stays below the D-P4 threshold of 0.60. Table S55.
3. Three-class noise model (Equation 3 of the paper; classes Lung Opacity, Not Normal, Normal):
   median observed/predicted ratio over 57 model-seeds 0.888 [IQR 0.802-0.955] and 0.580
   [0.530-0.685], against 0.514 and 0.376 under the two-class model. D-P2 is not re-judged with it.
   Table S56.
4. Operating point at 90% sensitivity on internal validation: sensitivity against the NLP label
   0.582 and 0.637, against the radiologist label 0.756 and 0.907 (medians across architectures).
   Table S57.
5. NLP labels for the other adjudicated findings against R2: markedness 0.43 (pneumothorax) and
   0.47 (nodule or mass), against 0.49 for pneumonia vs airspace opacity. Table S58.

The items listed as not done in #12 (a CI for the median gap, a patient-clustered bootstrap and a
three-class model) are covered by items 2 and 3. Patient-level retraining was not done.
