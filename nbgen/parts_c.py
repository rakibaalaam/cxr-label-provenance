"""Notebook cells: metrics (DeLong), model runs, CV, significance testing, ablation, efficiency."""

MD_METRICS = r"""## 7. Metrics

*(Deliverable 1: full independent-test metrics; Deliverable 3: significance testing)*

Implemented below:

- Accuracy, Precision, Recall, F1 — **macro and per-class**
- **AUC-ROC with DeLong 95% confidence intervals** (DeLong, DeLong & Clarke-Pearson, *Biometrics*
  1988) — the fast algorithm of Sun & Xu, *IEEE SPL* 2014
- **Matthews Correlation Coefficient**, which unlike F1 is well behaved under class imbalance
- Confusion matrix with counts **and** row-normalised percentages
- **DeLong's paired test** for comparing two AUCs on the same test set
- **McNemar's test** for comparing two classifiers' error patterns on the same test set

McNemar and paired DeLong are the correct tests here because every model is evaluated on the
*identical* test set — the samples are paired, so an unpaired two-sample test would be wrong and
would overstate significance.
"""

CODE_METRICS = r"""#@title Metrics, DeLong CIs, McNemar
from sklearn.metrics import (precision_recall_fscore_support, confusion_matrix,
                             matthews_corrcoef, roc_curve, precision_recall_curve,
                             average_precision_score, brier_score_loss)
from scipy import stats as sps
from statsmodels.stats.contingency_tables import mcnemar

# ---------------------------------------------------------------- DeLong
def _compute_midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x)
    T = np.zeros(N, dtype=float); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, dtype=float); out[J] = T
    return out

def _fast_delong(predictions_sorted_transposed, label_1_count):
    '''Fast DeLong structural components (Sun & Xu, IEEE SPL 2014).'''
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m]); ty = np.empty([k, n]); tz = np.empty([k, m + n])
    for r in range(k):
        tx[r] = _compute_midrank(pos[r]); ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(predictions_sorted_transposed[r])

    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01); sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov

def _delong_prepare(labels, *score_arrays):
    order = (-labels).argsort(kind="mergesort")
    label_1_count = int(labels.sum())
    preds = np.vstack([s[order] for s in score_arrays])
    return preds, label_1_count

def delong_auc_ci(labels, scores, alpha=0.95):
    '''AUC with a DeLong confidence interval.'''
    labels = np.asarray(labels).astype(int); scores = np.asarray(scores, float)
    preds, m = _delong_prepare(labels, scores)
    auc, cov = _fast_delong(preds, m)
    auc = float(auc[0]); se = float(np.sqrt(np.atleast_2d(cov)[0, 0]))
    z = sps.norm.ppf(1 - (1 - alpha) / 2)
    return auc, (max(0.0, auc - z * se), min(1.0, auc + z * se)), se

def delong_paired_test(labels, scores_a, scores_b):
    '''Paired DeLong test that two AUCs on the SAME samples differ. Returns (dAUC, z, p).'''
    labels = np.asarray(labels).astype(int)
    preds, m = _delong_prepare(labels, np.asarray(scores_a, float), np.asarray(scores_b, float))
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0] - aucs[1]), 0.0, 1.0
    z = float((aucs[0] - aucs[1]) / np.sqrt(var))
    return float(aucs[0] - aucs[1]), z, float(2 * (1 - sps.norm.cdf(abs(z))))

# ---------------------------------------------------------------- full report
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

def full_metrics(labels, probs, threshold=0.5, name="model"):
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, float)
    preds = (probs >= threshold).astype(int)

    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(labels, preds, average="macro",
                                                             zero_division=0)
    p_cls, r_cls, f_cls, sup = precision_recall_fscore_support(labels, preds, average=None,
                                                               labels=[0, 1], zero_division=0)
    auc, (lo, hi), se = delong_auc_ci(labels, probs)
    cm = confusion_matrix(labels, preds, labels=[0, 1])

    return {
        "model": name,
        "accuracy": float(accuracy_score(labels, preds)),
        "precision_macro": float(p_mac), "recall_macro": float(r_mac), "f1_macro": float(f_mac),
        "precision_normal": float(p_cls[0]), "recall_normal": float(r_cls[0]),
        "f1_normal": float(f_cls[0]),
        "precision_pneumonia": float(p_cls[1]), "recall_pneumonia": float(r_cls[1]),
        "f1_pneumonia": float(f_cls[1]),
        "auc": auc, "auc_ci_low": lo, "auc_ci_high": hi, "auc_se": se,
        "mcc": float(matthews_corrcoef(labels, preds)),
        "avg_precision": float(average_precision_score(labels, probs)),
        "brier": float(brier_score_loss(labels, probs)),
        "specificity": float(cm[0, 0] / max(cm[0].sum(), 1)),
        "sensitivity": float(cm[1, 1] / max(cm[1].sum(), 1)),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        "support_normal": int(sup[0]), "support_pneumonia": int(sup[1]),
    }

def mcnemar_test(labels, probs_a, probs_b, threshold=0.5):
    '''McNemar on the discordant pairs. exact=True when discordants are few.'''
    labels = np.asarray(labels).astype(int)
    a = (np.asarray(probs_a) >= threshold).astype(int) == labels
    b = (np.asarray(probs_b) >= threshold).astype(int) == labels
    n01 = int(np.sum(a & ~b)); n10 = int(np.sum(~a & b))
    table = [[int(np.sum(a & b)), n01], [n10, int(np.sum(~a & ~b))]]
    res = mcnemar(table, exact=(n01 + n10) < 25, correction=True)
    return {"n01_only_a_correct": n01, "n10_only_b_correct": n10,
            "statistic": float(res.statistic), "p_value": float(res.pvalue)}

print("Metric utilities ready.")
"""

CODE_SANITY_METRICS = r"""#@title Sanity-check the metric implementations before trusting any result
_rng = np.random.default_rng(0)
_y = _rng.integers(0, 2, 600)
_s = np.clip(_y * 0.35 + _rng.normal(0.4, 0.2, 600), 0, 1)

_auc, (_lo, _hi), _se = delong_auc_ci(_y, _s)
_sk = roc_auc_score(_y, _s)
assert abs(_auc - _sk) < 1e-6, f"DeLong AUC {_auc} != sklearn {_sk}"
print(f"DeLong AUC matches sklearn: {_auc:.6f}  CI [{_lo:.4f}, {_hi:.4f}]")

_d, _z, _p = delong_paired_test(_y, _s, _s)
assert _p > 0.99, "identical scores must not differ significantly"
print(f"Paired DeLong on identical scores: dAUC={_d:.2e}, p={_p:.3f}  (correct)")

_s2 = np.clip(_s + _rng.normal(0, 0.35, 600), 0, 1)
_d, _z, _p = delong_paired_test(_y, _s, _s2)
print(f"Paired DeLong on degraded scores: dAUC={_d:+.4f}, p={_p:.2e}  (should be small p)")

_m = mcnemar_test(_y, _s, _s2)
print(f"McNemar: n01={_m['n01_only_a_correct']} n10={_m['n10_only_b_correct']} p={_m['p_value']:.2e}")
print("\nAll metric sanity checks passed.")
"""

MD_RUNS = r"""## 8. Training every model

*(Deliverables 4, 5: ablation and backbone comparison)*

Each model is a separate resumable stage. If the session dies during model 9 of 17, re-running the
notebook resumes at model 9 — completed models are skipped via the manifest.

**Fairness protocol, applied identically to all models:** same splits, same augmentation, same
epoch budget, same optimizer family, same early-stopping rule, same seed. The only differences are
architecture and the fine-tune/linear-probe distinction, which is dictated by what fits in 16 GB and
is reported explicitly in the results table.

> **On free-tier T4, expect roughly 8–25 min per CNN and longer for the transformers.** The full
> sweep is several sessions' work. Set `QUICK_MODE = True` to run a reduced sweep first and confirm
> the whole pipeline produces sane numbers before committing.
"""

CODE_RUNALL = r"""#@title Train proposed variants + baselines (resumable)
# Driven by SMOKE_TEST from the run-mode cell -- there is no second switch to forget.
if SMOKE_TEST:
    BASELINES_RUN = BASELINES[:SMOKE["n_baselines"]]
    print(f"SMOKE: {CFG.epochs} epochs, {len(BASELINES_RUN)} baselines, "
          f"{len(train_df)} training images.")
    print("Rehearsal numbers only -- not paper results.")
else:
    BASELINES_RUN = BASELINES
    print(f"FULL RUN: {CFG.epochs} epochs, {len(BASELINES_RUN)} baselines "
          f"+ {len(WSFNet.VARIANTS)} proposed variants + HuggingFace encoders, "
          f"x{CFG.n_seeds} seeds ({CFG.n_seeds_baseline} for baselines).")

PRED_DIR = RESULTS_DIR / "predictions"
PRED_DIR.mkdir(exist_ok=True, parents=True)

def save_predictions(tag, split, res, seed_idx=0):
    np.savez_compressed(PRED_DIR / f"{tag}__s{seed_idx}__{split}.npz",
                        prob=res["prob"], label=res["label"])

def load_predictions(tag, split, seed_idx=0):
    f = PRED_DIR / f"{tag}__s{seed_idx}__{split}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    return {"prob": d["prob"], "label": d["label"]}

def load_all_seeds(tag, split):
    '''Every replicate of one model, for mean +/- SD reporting.'''
    out = []
    for f in sorted(PRED_DIR.glob(f"{tag}__s*__{split}.npz")):
        d = np.load(f)
        out.append({"prob": d["prob"], "label": d["label"],
                    "seed_idx": int(f.name.split("__s")[1].split("__")[0])})
    return out

def model_tags(split="test"):
    '''Distinct model tags with predictions for `split`.'''
    return sorted({f.name.split("__s")[0] for f in PRED_DIR.glob(f"*__s*__{split}.npz")})


def create_timm_backbone(model_id, pretrained=True, img_size=None):
    '''Build a timm feature extractor, passing img_size where the model accepts it.

    Some ViT-family checkpoints default to a different resolution than ours -- DINOv2 is 518,
    not 224 -- so the position embeddings must be resized at construction. Models that take no
    img_size argument raise TypeError, which is the signal to build them plainly.
    '''
    img_size = img_size or CFG.img_size
    try:
        return timm.create_model(model_id, pretrained=pretrained, num_classes=0,
                                 img_size=img_size)
    except TypeError:
        return timm.create_model(model_id, pretrained=pretrained, num_classes=0)


def feature_dim_of(backbone, img_size=None):
    '''Measure the real output width with a dummy forward instead of reading num_features.

    `backbone.num_features` is NOT reliable across timm versions. In timm >= 1.0 it means the
    feature-map channel count, while a num_classes=0 model returns the POST-pre-logits vector.
    For mobilenetv3_large_100 those are 960 and 1280, so a head built from num_features fails
    with "mat1 and mat2 shapes cannot be multiplied (32x1280 and 960x2)" -- and only once that
    model's turn comes up, hours into the sweep. Measuring costs one forward pass and is
    correct on every version and every architecture.
    '''
    img_size = img_size or CFG.img_size
    was_training = backbone.training
    backbone.eval()
    with torch.no_grad():
        dim = int(backbone(torch.zeros(1, 3, img_size, img_size)).shape[1])
    backbone.train(was_training)
    return dim


class TimmWrapper(nn.Module):
    '''Adapts a timm backbone to the (x3, x1) calling convention. x1 is ignored.'''
    def __init__(self, model_id, pretrained=True, finetune=True, n_classes=2):
        super().__init__()
        self.backbone = create_timm_backbone(model_id, pretrained=pretrained)
        if not finetune:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.head = nn.Linear(feature_dim_of(self.backbone), n_classes)
        self.finetune = finetune

    def forward(self, x3, x1=None):
        if self.finetune:
            f = self.backbone(x3)
        else:
            with torch.no_grad():
                f = self.backbone(x3)
        return self.head(f)


train_loader = make_loader(train_df, train=True)
val_loader   = make_loader(val_df)
test_loader  = make_loader(test_df)
EXT_LOADERS  = {ds: make_loader(g) for ds, g in EXT_DFS.items()}

HISTORIES = {}

def run_one(tag, build_fn, lr=None, n_seeds=None):
    '''Train CFG.n_seeds independent replicates; each replicate is its own resumable stage.

    Multi-seed is not optional here. A controlled comparison showed that shifting only the RNG
    stream moved AUCs by up to 0.0488 -- larger than every component effect being measured. A
    single-seed number cannot separate a real effect from initialisation luck, so any claim
    built on one would be unsafe.
    '''
    for si in range(n_seeds or CFG.n_seeds):
        stage = f"train::{tag}::s{si}"
        run_tag = f"{tag}__s{si}"

        if STATE.is_done(stage) and load_predictions(tag, "test", si) is not None:
            print(f"[{tag} seed{si}] done previously -- skipping.")
            h = load_checkpoint(CKPT_DIR / f"{run_tag}.pt")
            if h and si == 0:
                HISTORIES[tag] = h["history"]
            continue

        s = seed_for(tag, si)
        set_seed(s)
        # Loader seeded per (model, replicate), so training ORDER cannot leak between models.
        tr_loader = make_loader(train_df, train=True, seed=s)

        model = build_fn()
        model, hist = train_model(model, run_tag, tr_loader, val_loader,
                                  needs_wavelet=True, lr=lr)
        if si == 0:
            HISTORIES[tag] = hist

        save_predictions(tag, "val", evaluate(model, val_loader), si)
        save_predictions(tag, "test", evaluate(model, test_loader), si)
        for ds, loader in EXT_LOADERS.items():
            save_predictions(tag, f"ext_{ds}", evaluate(model, loader), si)

        STATE.mark_done(stage)
        if globals().get("SLIM_FINISHED_CHECKPOINTS"):
            slim_resume_checkpoint(CKPT_DIR / f"{run_tag}.pt")   # keeps Drive under quota
        del model
        torch.cuda.empty_cache()

# ---- proposed model and its ablation ladder
for variant in WSFNet.VARIANTS:
    run_one(variant, lambda v=variant: WSFNet(variant=v, pretrained=True))

# ---- baselines
FAILED_BASELINES = []
for disp, model_id, finetune in BASELINES_RUN:
    tag = f"baseline_{disp.replace('/', '').replace('-', '_')}"
    # One incompatible checkpoint must not abort a multi-hour sweep and strand every model
    # after it. Record the failure, keep going, and report the omission at the end -- a
    # baseline silently missing from the comparison table is the thing to avoid.
    try:
        run_one(tag, lambda m=model_id, f=finetune: TimmWrapper(m, True, f),
                lr=CFG.lr if finetune else 1e-3, n_seeds=CFG.n_seeds_baseline)
    except Exception as e:
        FAILED_BASELINES.append((disp, f"{type(e).__name__}: {e}"))
        print("")
        print(f"[{tag}] FAILED -- continuing with the rest of the sweep")
        print(f"    {type(e).__name__}: {str(e)[:300]}")
        print("")
        torch.cuda.empty_cache()

if FAILED_BASELINES:
    print("")
    print("=" * 74)
    print(f"{len(FAILED_BASELINES)} BASELINE(S) FAILED and are absent from the comparison:")
    for d, err in FAILED_BASELINES:
        print(f"  {d:<20} {err[:150]}")
    print("Report these as omissions in the paper rather than dropping them silently.")
    print("=" * 74)

print("\nAll scheduled runs complete.")
STATE.summary()
"""

CODE_HF_MODELS = r"""#@title Rad-DINO and BiomedCLIP (HuggingFace encoders, linear probe)
def build_hf_encoder(repo):
    from transformers import AutoModel, AutoImageProcessor
    enc = AutoModel.from_pretrained(repo)
    for p in enc.parameters():
        p.requires_grad = False

    class HFWrap(nn.Module):
        def __init__(self, enc, dim, n_classes=2):
            super().__init__()
            self.enc = enc
            self.head = nn.Linear(dim, n_classes)

        def forward(self, x3, x1=None):
            with torch.no_grad():
                out = self.enc(pixel_values=x3)
                f = out.pooler_output if getattr(out, "pooler_output", None) is not None \
                    else out.last_hidden_state.mean(1)
            return self.head(f)

    dim = getattr(enc.config, "hidden_size", 768)
    return HFWrap(enc, dim)

HF_MODELS = [("Rad-DINO", "microsoft/rad-dino")]

if SMOKE_TEST:
    HF_MODELS = []
    print("SMOKE: HuggingFace encoders skipped (large downloads). They run in the full pass.")

for disp, repo in HF_MODELS:
    tag = f"baseline_{disp.replace('-', '_')}"
    try:
        run_one(tag, lambda r=repo: build_hf_encoder(r), lr=1e-3)
    except Exception as e:
        print(f"[{tag}] SKIPPED -- {type(e).__name__}: {e}")
        print("  (gated repo or download failure; note the omission in the paper rather than")
        print("   silently dropping the baseline from the comparison table)")
"""

MD_RESULTS_TABLE = r"""## 9. Independent test-set results

*(Deliverable 1)*
"""

CODE_RESULTS = r"""#@title Assemble the results table
def collect_results(split="test"):
    '''Metrics at the fixed 0.5 threshold AND at a threshold chosen on VALIDATION data.

    Every run so far showed the same pathology on shifted domains: sensitivity ~1.0 with
    specificity ~0.1-0.3, i.e. the model calls pneumonia on almost everything. That is not a
    discrimination failure -- AUC stays high -- it is a THRESHOLD failure: 0.5 was implicitly
    calibrated on the source domain and does not transfer.

    Reporting only fixed-0.5 accuracy on a shifted domain understates the model and misleads.
    Reporting only the tuned threshold overstates it. Q1 practice is to report both and say
    which is which. The threshold is fitted on validation predictions ONLY -- never on test,
    never on the external set -- so no target-domain labels are used.
    '''
    rows = []
    for tag in model_tags(split):
        reps = [r for r in load_all_seeds(tag, split) if len(np.unique(r["label"])) > 1]
        if not reps:
            print(f"  skipping {tag}: only one class present in {split}")
            continue

        per_seed = []
        for r in reps:
            m = full_metrics(r["label"], r["prob"], name=tag)
            v = load_predictions(tag, "val", r["seed_idx"])
            if v is not None and len(np.unique(v["label"])) > 1:
                thr = youden_threshold(v["label"], v["prob"])
                mt = full_metrics(r["label"], r["prob"], threshold=thr, name=tag)
                m.update({"threshold_tuned": thr,
                          "accuracy_tuned": mt["accuracy"],
                          "f1_macro_tuned": mt["f1_macro"],
                          "sensitivity_tuned": mt["sensitivity"],
                          "specificity_tuned": mt["specificity"],
                          "mcc_tuned": mt["mcc"]})
            per_seed.append(m)

        # Mean over replicates, with the seed-to-seed SD alongside. With >1 seed the SD, not
        # the DeLong CI, is the honest uncertainty on a headline number: DeLong describes
        # sampling error on one fitted model, and says nothing about initialisation variance.
        agg = {"model": tag, "n_seeds": len(per_seed)}
        for k in [k for k, v in per_seed[0].items() if isinstance(v, (int, float))]:
            vals = [p[k] for p in per_seed if k in p]
            agg[k] = float(np.mean(vals))
            agg[k + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(agg)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)

results = collect_results("test")
results.to_csv(RESULTS_DIR / "test_results.csv", index=False)

show = [c for c in ["model", "n_seeds", "accuracy", "auc", "auc_sd", "auc_ci_low",
                    "auc_ci_high", "f1_macro", "mcc", "sensitivity", "specificity",
                    "accuracy_tuned", "sensitivity_tuned", "specificity_tuned"]
        if c in results.columns]
pd.set_option("display.width", 200, "display.max_columns", 50)
print(results[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

best = results.iloc[0]
print(f"\nTop model by AUC: {best['model']}  "
      f"AUC={best['auc']:.4f} [{best['auc_ci_low']:.4f}, {best['auc_ci_high']:.4f}]")

# BACKBONE PARITY. The proposed model's spatial branch is CFG.backbone. If a baseline with a
# DIFFERENT backbone tops the table, "wsfnet_full vs that baseline" confounds backbone family
# with the wavelet contribution -- and the natural reviewer question is what the same backbone
# plus wavelet would do. The ablation ladder is unaffected (it shares CFG.backbone throughout);
# only the leaderboard comparison is confounded.
top_baselines = [m for m in results["model"] if m.startswith("baseline_")][:1]
if top_baselines:
    tb = top_baselines[0].replace("baseline_", "")
    fam = CFG.backbone.split("_")[0].lower()
    if fam not in tb.lower().replace("-", "").replace("_", ""):
        prop_auc = results.set_index("model").get("auc", {}).get("wsfnet_full", float("nan"))
        base_auc = results.set_index("model").loc[top_baselines[0], "auc"]
        print(f"\nBACKBONE PARITY WARNING")
        print(f"  Proposed spatial branch : {CFG.backbone}")
        print(f"  Top baseline            : {tb}  (AUC {base_auc:.4f} vs proposed {prop_auc:.4f})")
        print("  These differ in backbone family, so the head-to-head mixes 'wavelet helps'")
        print("  with 'this backbone is better'. Two honest options:")
        print(f"    (a) set CFG.backbone to the winning family and re-run the ladder, or")
        print("    (b) report the head-to-head as a leaderboard result only, and base the")
        print("        wavelet claim solely on wsfnet_full vs spatial_only (same backbone).")
if not best["model"].startswith("wsfnet"):
    print("\nNOTE: the proposed model is NOT top-ranked. That is the finding. Report it, and")
    print("consider whether the wavelet branch helps under shift (Section 13) even if it does")
    print("not win in-distribution -- that is a legitimate and publishable result.")
"""

MD_SIGNIFICANCE = r"""## 10. Statistical significance

*(Deliverable 3)*

Two paired tests against every baseline: **McNemar** on the error patterns and **paired DeLong** on
the AUCs. Holm–Bonferroni correction is applied across the family of comparisons, because running
16 uncorrected tests guarantees a spurious "significant" result.
"""

CODE_SIGNIFICANCE = r"""#@title McNemar + paired DeLong vs every baseline
PROPOSED = "wsfnet_full"

def significance_table(proposed=PROPOSED, split="test"):
    ref = load_predictions(proposed, split)
    if ref is None:
        print(f"No predictions for {proposed}; run Section 8 first.")
        return pd.DataFrame()

    rows = []
    for tag in model_tags(split):
        if tag == proposed:
            continue
        # Pair replicate i of the proposed model with replicate i of the baseline: same seed,
        # same data order, so the comparison is matched on everything except architecture.
        deltas, dps, mps = [], [], []
        for si in range(CFG.n_seeds):
            a, b = load_predictions(proposed, split, si), load_predictions(tag, split, si)
            if a is None or b is None:
                continue
            assert np.array_equal(a["label"], b["label"]), \
                f"{tag} evaluated on different labels -- paired tests would be invalid"
            d, z, p = delong_paired_test(a["label"], a["prob"], b["prob"])
            deltas.append(d); dps.append(p)
            mps.append(mcnemar_test(a["label"], a["prob"], b["prob"])["p_value"])
        if not deltas:
            continue
        rows.append({
            "baseline": tag, "n_seeds": len(deltas),
            "delta_auc": float(np.mean(deltas)),
            "delta_auc_sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
            "seeds_favouring_proposed": int(sum(d > 0 for d in deltas)),
            "seeds_sig_delong": int(sum(p < 0.05 for p in dps)),
            "delong_p": float(np.median(dps)),
            "mcnemar_p": float(np.median(mps)),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in ("delong_p", "mcnemar_p"):
        order = df[col].argsort().to_numpy()
        m, running, adj = len(df), 0.0, np.empty(len(df))
        for i, idx in enumerate(order):
            running = max(running, min(1.0, (m - i) * df[col].iloc[idx]))
            adj[idx] = running
        df[col + "_holm"] = adj
    return df.sort_values("delta_auc", ascending=False).reset_index(drop=True)

def minimum_detectable_delta_auc(split="test", proposed=PROPOSED, power=0.80, alpha=0.05):
    '''Smallest |dAUC| this test set could detect, from the observed DeLong SE.

    Without this number, small differences get over-read. In the smoke runs EVERY component
    difference (+0.007, -0.006, +0.014) sat far below the floor, yet one of them came out
    "significant" at p=0.027 in one direction and exactly 0.0000 in the other -- the signature
    of a false positive from small n, not of an effect.
    '''
    ref = load_predictions(proposed, split)
    if ref is None or len(np.unique(ref["label"])) < 2:
        return None
    _, _, se = delong_auc_ci(ref["label"], ref["prob"])
    se_diff = se * np.sqrt(2) * 0.7        # paired comparisons are correlated; ~0.7 is typical
    z_a, z_b = sps.norm.ppf(1 - alpha / 2), sps.norm.ppf(power)
    return float((z_a + z_b) * se_diff), int(len(ref["label"]))


sig = significance_table()
if not sig.empty:
    sig.to_csv(RESULTS_DIR / "significance_tests.csv", index=False)
    print(sig.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    n_sig = int((sig["delong_p_holm"] < 0.05).sum())
    print(f"\n{n_sig}/{len(sig)} baselines significantly different by paired DeLong "
          f"(Holm-corrected, alpha=0.05).")

    mde = minimum_detectable_delta_auc()
    if mde:
        floor, n = mde
        print(f"\nMINIMUM DETECTABLE |dAUC| at n={n} (power {0.80:.0%}, alpha 0.05): "
              f"~{floor:.3f}")
        below = sig[sig["delta_auc"].abs() < floor]
        if len(below):
            print(f"  {len(below)}/{len(sig)} comparisons are BELOW this floor and cannot be "
                  "interpreted:")
            print("   ", ", ".join(f"{r.baseline} ({r.delta_auc:+.4f})"
                                   for r in below.itertuples()))
            print("  Any of these reaching p<0.05 is more likely a small-sample artefact than")
            print("  an effect. Check whether it replicates in the other training direction.")

    if CFG.n_seeds > 1 and "delta_auc_sd" in sig:
        print(f"\nSEED CONSISTENCY across {CFG.n_seeds} replicates "
              "(the decisive column at this effect size):")
        for r in sig.itertuples():
            robust = (r.seeds_favouring_proposed in (0, r.n_seeds)) and \
                     abs(r.delta_auc) > 2 * (r.delta_auc_sd or 1e-9)
            mark = "ROBUST " if robust else "unstable"
            print(f"  {r.baseline:<24} dAUC {r.delta_auc:+.4f} +/- {r.delta_auc_sd:.4f}   "
                  f"{r.seeds_favouring_proposed}/{r.n_seeds} seeds favour proposed   {mark}")
        print("\n  A difference that changes sign across seeds is initialisation luck, not an")
        print("  effect -- whatever its p-value on any single seed.")
    else:
        print("\nCFG.n_seeds == 1: these numbers cannot distinguish a real effect from")
        print("initialisation luck. Set n_seeds >= 3 before drawing any conclusion.")

    print("\nReport delta AUC WITH these p-values. A +0.004 AUC gain at p=0.61 is not a result.")
"""

MD_CV = r"""## 11. Stratified cross-validation

*(Deliverable 2)*

5-fold stratified CV on the merged train+val+test pool, reporting mean ± SD for every metric.
Each fold is separately checkpointed and resumable.

Cross-validation here measures *stability*, not generalisation to a new hospital — every fold draws
from the same institution. Section 13's external validation is what measures generalisation, and the
paper must not conflate the two.
"""

CODE_CV = r"""#@title 5-fold stratified CV (resumable per fold)
RUN_CV = True   #@param {type:"boolean"}

def run_cross_validation(n_folds=None, variant="wsfnet_full"):
    n_folds = n_folds or CFG.n_folds
    # CV runs on the TRAINING SOURCE only -- pooling an external domain in would measure
    # something else entirely (cross-domain performance, not model stability).
    pool = index[(index.split.isin(["train", "val", "test"])) &
                 (index.dataset == TRAIN_SOURCE)].reset_index(drop=True)
    if SMOKE_TEST:
        # Without this the "smoke" CV silently ran on the full 5,824-image pool -- slower than
        # the entire rest of the rehearsal, and producing AUCs far above the main run's, which
        # looks like a discrepancy but is only a difference in training-set size.
        pool = stratified_subsample(pool, SMOKE["n_train"] + SMOKE["n_test"]).reset_index(drop=True)
        print(f"SMOKE: CV pool subsampled to {len(pool)} images")
    # Group-aware folds when patient IDs exist, otherwise plain stratified. Without grouping,
    # CV on a multi-image-per-patient dataset measures memorisation, not generalisation.
    if has_patient_split and pool["patient_id"].notna().all():
        from sklearn.model_selection import StratifiedGroupKFold
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=CFG.seed)
        fold_iter = splitter.split(pool, pool["label"], groups=pool["patient_id"].astype(str))
        print(f"CV: patient-grouped folds ({pool['patient_id'].nunique()} patients)")
    else:
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=CFG.seed)
        fold_iter = splitter.split(pool, pool["label"])
        print("CV: image-level folds (no patient IDs) -- scores are optimistically biased")

    fold_rows = []
    for fold, (tr_i, te_i) in enumerate(fold_iter):
        tag = f"cv{fold}_{variant}"
        stage = f"cv::{tag}"
        pred_file = PRED_DIR / f"{tag}__cvtest.npz"

        if STATE.is_done(stage) and pred_file.exists():
            print(f"[fold {fold}] cached.")
        else:
            tr_df = pool.iloc[tr_i]
            te_df = pool.iloc[te_i]
            if has_patient_split and tr_df["patient_id"].notna().all():
                gss = GroupShuffleSplit(n_splits=1, test_size=0.12, random_state=CFG.seed)
                a, b = next(gss.split(tr_df, tr_df["label"],
                                      groups=tr_df["patient_id"].astype(str)))
                inner_tr, inner_va = tr_df.iloc[a], tr_df.iloc[b]
            else:
                inner_tr, inner_va = train_test_split(
                    tr_df, test_size=0.12, stratify=tr_df["label"], random_state=CFG.seed)
            set_seed(CFG.seed + fold)
            model = WSFNet(variant=variant, pretrained=True)
            model, _ = train_model(model, tag,
                                   make_loader(inner_tr, train=True),
                                   make_loader(inner_va))
            res = evaluate(model, make_loader(te_df))
            np.savez_compressed(pred_file, prob=res["prob"], label=res["label"])
            STATE.mark_done(stage)
            del model; torch.cuda.empty_cache()

        d = np.load(pred_file)
        m = full_metrics(d["label"], d["prob"], name=f"fold{fold}")
        fold_rows.append(m)

    cv = pd.DataFrame(fold_rows)
    cv.to_csv(RESULTS_DIR / "cross_validation.csv", index=False)
    num = cv.select_dtypes(include=[np.number])
    summary = pd.DataFrame({"mean": num.mean(), "std": num.std()})
    print(f"\n{n_folds}-fold CV, {variant}\n" + "=" * 52)
    for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "auc", "mcc"):
        print(f"  {k:<18} {summary.loc[k, 'mean']:.4f} +/- {summary.loc[k, 'std']:.4f}")
    return cv, summary

if RUN_CV:
    cv_df, cv_summary = run_cross_validation()
else:
    print("CV skipped (set RUN_CV=True). It roughly multiplies training time by n_folds.")
"""

MD_EFFICIENCY = r"""## 12. Efficiency

*(Deliverable 20)*

Parameters, FLOPs and measured inference latency. Latency is timed after warm-up with CUDA
synchronisation — without both, the numbers are meaningless on a GPU.
"""

CODE_EFFICIENCY = r"""#@title Parameters / FLOPs / latency
def measure_efficiency(model, needs_wavelet=True, n_warmup=10, n_iter=50, bs=1):
    model = model.to(DEVICE).eval()
    x3 = torch.randn(bs, 3, CFG.img_size, CFG.img_size, device=DEVICE)
    x1 = torch.randn(bs, 1, CFG.img_size, CFG.img_size, device=DEVICE)

    flops = None
    try:
        from fvcore.nn import FlopCountAnalysis
        inputs = (x3, x1) if needs_wavelet else (x3,)
        fa = FlopCountAnalysis(model, inputs); fa.unsupported_ops_warnings(False)
        fa.uncalled_modules_warnings(False)
        flops = fa.total() / 1e9
    except Exception as e:
        print(f"  FLOPs unavailable: {type(e).__name__}")

    # Take the MEDIAN of several timing rounds, not one mean. A single round on a shared
    # Colab GPU is badly noisy: the first smoke run reported concat_no_faa at 15.0 ms and
    # wsfnet_full at 10.3 ms, which is impossible — the full model is strictly more compute
    # than its own ablation. Median-of-rounds makes the ordering trustworthy.
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x3, x1) if needs_wavelet else model(x3)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        rounds = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(n_iter):
                model(x3, x1) if needs_wavelet else model(x3)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            rounds.append((time.perf_counter() - t0) / n_iter * 1000)
        latency = float(np.median(rounds))
        spread = float(np.max(rounds) - np.min(rounds))

    return {"params_M": count_params(model) / 1e6,
            "trainable_params_M": count_params(model, trainable_only=True) / 1e6, "gflops": flops,
            "latency_ms": latency, "latency_spread_ms": spread}

eff_rows = []
for variant in WSFNet.VARIANTS:
    e = measure_efficiency(WSFNet(variant=variant, pretrained=False))
    eff_rows.append({"model": variant, **e}); print(f"{variant:<18} {e}")

for disp, model_id, finetune in BASELINES_RUN:
    try:
        e = measure_efficiency(TimmWrapper(model_id, pretrained=False, finetune=finetune),
                               needs_wavelet=True)
        eff_rows.append({"model": disp, **e}); print(f"{disp:<18} {e}")
    except Exception as ex:
        print(f"{disp:<18} skipped ({type(ex).__name__})")
    torch.cuda.empty_cache()

efficiency = pd.DataFrame(eff_rows)
efficiency.to_csv(RESULTS_DIR / "efficiency.csv", index=False)
print("\n" + efficiency.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# Params/FLOPs and latency can disagree sharply, and a paper claiming "efficient" has to say
# which one it means. EfficientNet-B0 wins on FLOPs and loses on wall-clock, because
# depthwise-separable convolutions under-utilise the GPU relative to ResNet's dense kernels.
if len(efficiency) and "wsfnet_full" in set(efficiency["model"]):
    prop = efficiency[efficiency.model == "wsfnet_full"].iloc[0]
    others = efficiency[~efficiency.model.isin(
        list(WSFNet.VARIANTS))]
    if len(others):
        print("\nEfficiency claim check (proposed vs baselines):")
        for col, lower_better in (("params_M", True), ("gflops", True), ("latency_ms", True)):
            if prop.get(col) is None or pd.isna(prop.get(col)):
                continue
            beaten = (others[col] > prop[col]).sum()
            print(f"  {col:<12} proposed={prop[col]:8.3f}  better than "
                  f"{beaten}/{len(others)} baselines")
        if not pd.isna(prop.get("latency_ms")) and \
           (others["latency_ms"] < prop["latency_ms"]).any():
            faster = others.loc[others["latency_ms"] < prop["latency_ms"], "model"].tolist()
            print(f"\n  WARNING: these baselines are FASTER in wall-clock: {faster}")
            print("  Do not claim efficiency on latency. Either claim it on parameters/FLOPs")
            print("  and report latency honestly, or swap the spatial backbone to a")
            print("  GPU-friendlier one (e.g. resnet18) via WSFNet(backbone=...) and re-measure.")
"""
