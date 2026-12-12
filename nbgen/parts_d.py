"""Notebook cells: external validation, robustness, interpretability, all figures, clinical analyses."""

MD_EXTERNAL = r"""## 13. External validation

*(Deliverable 9)*

Trained on **pediatric** Kermany; tested on **adult** NIH ChestX-ray14. This is the shift under
which Xin, Li & Yi (*Emergency Radiology* 2022, doi:10.1007/s10140-021-01954-x) measured
**AUC 0.95 → 0.54** — chance — with attributions on skull, mediastinum and abdomen.

Expect a large drop. A large drop is **not** a failed experiment; it is the single most important
number in the paper, and papers that omit it are the reason this subfield has a reproducibility
problem. The question worth answering is whether the wavelet branch degrades *less* than
spatial-only — which is exactly what the ablation ladder lets us test.

Two caveats that must appear in the manuscript:
- NIH labels are NLP-mined from reports; Oakden-Rayner (arXiv:1907.12720) found PPV 10–30% below
  the documented figure. Part of any drop is label noise, not model failure.
- Kermany is pediatric 1–5, NIH is adult. Population, pathology prevalence and label definition all
  move together, so the drop cannot be attributed to any single cause.

### Why two external domains, not one

RSNA and NIH are both adult, but their **labels come from different processes**: RSNA from
radiologist bounding-box annotation, NIH from NLP over free-text reports. If the degradation on
NIH is far larger than on RSNA, the difference cannot be population shift — the populations are
the same — and label quality becomes the leading explanation.

That comparison is worth stating explicitly, because the widely-cited pediatric→adult "collapse"
(Xin et al., AUC 0.95 → 0.54) was measured **on NIH**. A markedly smaller drop on
radiologist-labelled RSNA would mean the literature has been partly measuring label noise and
attributing it to domain shift. Confirm it at full scale before making the claim: RSNA
"pneumonia" is annotated as *lung opacity*, a more visually explicit target than NIH's mined
`Pneumonia`, so an easier-task explanation must be ruled out first.
"""

CODE_EXTERNAL = r"""#@title External validation results and degradation
if not EXT_LOADERS:
    print("No external set available -- check the downloads in Section 2.")
else:
    all_ext, frames = [], []
    for ds in EXT_LOADERS:
        r = collect_results(f"ext_{ds}")
        if r.empty:
            continue
        r.insert(1, "external_dataset", ds)
        all_ext.append(r)
    ext_results = pd.concat(all_ext, ignore_index=True) if all_ext else pd.DataFrame()
    ext_results.to_csv(RESULTS_DIR / "external_results.csv", index=False)

    # A model that never learned in-distribution cannot meaningfully "degrade": it starts at
    # chance and stays there, so it tops a smallest-drop ranking for the wrong reason. Excluding
    # these from the headline comparison is not cherry-picking; including them is the error.
    MIN_INTERNAL_AUC = 0.70
    internal = results.set_index("model")

    for ds, grp in ext_results.groupby("external_dataset"):
        e = grp.set_index("model")
        common = [m for m in internal.index if m in e.index]
        if not common:
            continue
        d = pd.DataFrame({
            "external_dataset": ds,
            "internal_auc": internal.loc[common, "auc"],
            "external_auc": e.loc[common, "auc"],
            "internal_acc": internal.loc[common, "accuracy"],
            "external_acc": e.loc[common, "accuracy"],
        })
        d["auc_drop"] = d["internal_auc"] - d["external_auc"]
        d["relative_drop_pct"] = 100 * d["auc_drop"] / d["internal_auc"]
        d["informative"] = d["internal_auc"] >= MIN_INTERNAL_AUC
        d = d.sort_values("auc_drop")
        frames.append(d)

        print(f"\n{'='*74}")
        print(f"TRAIN {TRAIN_SOURCE.upper()}  ->  EXTERNAL {ds.upper()}")
        print("=" * 74)
        print(d.drop(columns=["external_dataset"]).to_string(float_format=lambda v: f"{v:.4f}"))

        valid, excluded = d[d["informative"]], d[~d["informative"]]
        if len(excluded):
            print(f"\nExcluded (internal AUC < {MIN_INTERNAL_AUC}, so a small drop is "
                  f"meaningless): {', '.join(excluded.index)}")
        if len(valid):
            print(f"Mean AUC drop (informative models): {valid['auc_drop'].mean():.4f}")
            print(f"Smallest drop: {valid.index[0]} ({valid['auc_drop'].iloc[0]:.4f})")
            print(f"Largest drop : {valid.index[-1]} ({valid['auc_drop'].iloc[-1]:.4f})")
            wav = [m for m in valid.index if m in WSFNet.VARIANTS and m != "spatial_only"]
            base = [m for m in valid.index if m.startswith("baseline_")]
            if wav and base:
                mw = valid.loc[wav, "auc_drop"].mean()
                mb = valid.loc[base, "auc_drop"].mean()
                verdict = "SUPPORTED" if mw < mb else "NOT SUPPORTED"
                print(f"\nWavelet variants mean drop {mw:.4f} vs baselines {mb:.4f} "
                      f"-> hypothesis {verdict} on {ds}")

    drop = pd.concat(frames) if frames else pd.DataFrame()
    if len(drop):
        drop.to_csv(RESULTS_DIR / "external_degradation.csv")
    print("\nIf the wavelet variants show the smallest drops CONSISTENTLY across both external")
    print("domains AND both training directions, that is the paper's strongest claim. If the")
    print("ordering flips between directions, the effect is a dataset artefact and must be")
    print("reported as such -- that is exactly what the two-way design exists to detect.")
"""

MD_ROBUST = r"""## 14. Robustness to corruption

*(Deliverable 10)*

Gaussian noise, blur, contrast and brightness shifts at five severities each, following the
ImageNet-C protocol adapted to single-channel radiographs. Reports the degradation curve per model
and mean Corruption Error.

Motivated directly by *Impact of Exposure Parameters on Deep Learning Models in Chest Radiography*
(*Radiology: AI* 2026, doi:10.1148/ryai.250731), which identifies acquisition physics as a real
deployment shortcut.
"""

CODE_ROBUST = r"""#@title Corruption suite
from PIL import ImageFilter, ImageEnhance

def corrupt_gaussian_noise(sev):
    scale = [0.02, 0.05, 0.09, 0.14, 0.20][sev - 1]
    def f(img):
        a = np.asarray(img, np.float32) / 255.
        a = np.clip(a + np.random.normal(0, scale, a.shape), 0, 1)
        return Image.fromarray((a * 255).astype(np.uint8))
    return f

def corrupt_blur(sev):
    r = [0.5, 1.0, 1.7, 2.5, 3.5][sev - 1]
    return lambda img: img.filter(ImageFilter.GaussianBlur(radius=r))

def corrupt_contrast(sev):
    c = [0.85, 0.70, 0.55, 0.40, 0.28][sev - 1]
    return lambda img: ImageEnhance.Contrast(img).enhance(c)

def corrupt_brightness(sev):
    b = [1.15, 1.30, 1.45, 1.65, 1.85][sev - 1]
    return lambda img: ImageEnhance.Brightness(img).enhance(b)

CORRUPTIONS = {"gaussian_noise": corrupt_gaussian_noise, "blur": corrupt_blur,
               "contrast": corrupt_contrast, "brightness": corrupt_brightness}

RUN_ROBUSTNESS = True  #@param {type:"boolean"}

ROBUST_MODELS = ["wsfnet_full", "faa_uniform", "concat_no_faa", "spatial_only",
                 "wavelet_only", "baseline_ResNet50", "baseline_DenseNet121"]
SEVERITIES = tuple(range(1, 6))

if SMOKE_TEST:
    ROBUST_MODELS = ROBUST_MODELS[:SMOKE["robust_models"]]
    SEVERITIES = SMOKE["corruption_severities"]
    print(f"SMOKE: {len(ROBUST_MODELS)} models x {len(CORRUPTIONS)} corruptions "
          f"x severities {SEVERITIES}")

def run_robustness():
    # Cached results FIRST. The previous order checked for images before the cache and so
    # threw away a finished corruption suite whenever the images happened to be missing.
    out_csv = RESULTS_DIR / "robustness.csv"
    if STATE.is_done("robustness") and out_csv.exists():
        print("Cached."); return pd.read_csv(out_csv)
    if not all(os.path.exists(q) for q in test_df["path"]):
        print("SKIPPED: the corruption suite re-reads every test image, and some are not on")
        print("disk this session. Re-run once the image source is reachable.")
        return pd.DataFrame()

    rows = []
    for tag in ROBUST_MODELS:
        best = CKPT_DIR / f"{tag}__s0_best.pt"
        if not best.exists():
            print(f"  {tag}: no checkpoint, skipping"); continue

        if tag.startswith("baseline_"):
            disp = tag.replace("baseline_", "").replace("_", "-")
            match = [b for b in BASELINES if b[0].replace("/", "").replace("-", "_")
                     == tag.replace("baseline_", "")]
            if not match:
                continue
            model = TimmWrapper(match[0][1], pretrained=False, finetune=match[0][2])
        else:
            model = WSFNet(variant=tag, pretrained=False)
        model.load_state_dict(load_checkpoint(best)["model"])
        model = model.to(DEVICE).eval()

        clean = evaluate(model, test_loader)
        rows.append({"model": tag, "corruption": "clean", "severity": 0,
                     "acc": clean["acc"], "auc": clean["auc"]})
        print(f"  {tag}: clean acc={clean['acc']:.4f}")

        for cname, cfn in CORRUPTIONS.items():
            for sev in SEVERITIES:
                r = evaluate(model, make_loader(test_df, corruption=cfn(sev)))
                rows.append({"model": tag, "corruption": cname, "severity": sev,
                             "acc": r["acc"], "auc": r["auc"]})
            print(f"    {cname}: sev5 acc={rows[-1]['acc']:.4f}")
        del model; torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    STATE.mark_done("robustness")
    return df

if RUN_ROBUSTNESS:
    robust_df = run_robustness()
    if len(robust_df):
        piv = robust_df[robust_df.severity > 0].groupby("model")["acc"].mean()
        clean = robust_df[robust_df.severity == 0].set_index("model")["acc"]
        summary = pd.DataFrame({"clean_acc": clean, "mean_corrupted_acc": piv})
        summary["robustness_gap"] = summary["clean_acc"] - summary["mean_corrupted_acc"]
        print("\n" + summary.sort_values("robustness_gap").to_string(
            float_format=lambda v: f"{v:.4f}"))
"""

MD_GRADCAM = r"""## 15. Interpretability

*(Deliverables 7, 18: Grad-CAM / Grad-CAM++ for both branches)*

Two complementary views:

1. **Spatial branch** — Grad-CAM and Grad-CAM++ over the radiograph: which lung regions drove the
   decision.
2. **Wavelet branch** — the FAA attention weights over sub-bands: which *frequency* bands drove it.
   This is what the frequency pathway contributes that a spatial heat-map cannot show.

**A caution that belongs in the manuscript.** Saliency maps are unreliable on chest radiographs
specifically: Arun et al. (doi:10.1148/ryai.2021200267) found all eight tested methods failed at
least one trustworthiness criterion, and Saporta et al. (*Nat. Mach. Intell.* 2022,
doi:10.1038/s42256-022-00536-x) found all seven localized worse than radiologists. Present these
figures as qualitative illustration, never as evidence of correctness.
"""

CODE_GRADCAM = r"""#@title Grad-CAM and Grad-CAM++
class GradCAM:
    '''Grad-CAM (Selvaraju et al., ICCV 2017) and Grad-CAM++ (Chattopadhay et al., WACV 2018).'''

    def __init__(self, model, target_layer, plusplus=False):
        self.model, self.plusplus = model.eval(), plusplus
        self.acts = self.grads = None
        self.h1 = target_layer.register_forward_hook(self._fwd)
        self.h2 = target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, m, i, o): self.acts = o.detach()
    def _bwd(self, m, gi, go): self.grads = go[0].detach()

    def remove(self):
        self.h1.remove(); self.h2.remove()

    def __call__(self, x3, x1, class_idx=None):
        self.model.zero_grad(set_to_none=True)
        out = self.model(x3, x1)
        idx = out.argmax(1) if class_idx is None else torch.full((x3.size(0),), class_idx,
                                                                 device=out.device)
        out.gather(1, idx[:, None]).sum().backward()

        A, G = self.acts, self.grads
        if self.plusplus:
            g2, g3 = G ** 2, G ** 3
            denom = 2 * g2 + (A * g3).sum(dim=(2, 3), keepdim=True)
            alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
            w = (alpha * F.relu(G)).sum(dim=(2, 3), keepdim=True)
        else:
            w = G.mean(dim=(2, 3), keepdim=True)

        cam = F.relu((w * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x3.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)
        flat = cam.flatten(1)
        cam = (cam - flat.min(1)[0][:, None, None]) / \
              (flat.max(1)[0][:, None, None] - flat.min(1)[0][:, None, None] + 1e-8)
        return cam.cpu().numpy(), out.softmax(1).detach().cpu().numpy()


def get_spatial_target_layer(model):
    '''Last conv feature map of the spatial branch.'''
    b = model.spatial
    for attr in ("conv_head", "final_conv"):
        if hasattr(b, attr):
            return getattr(b, attr)
    convs = [m for m in b.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise RuntimeError("no Conv2d found for Grad-CAM")
    return convs[-1]


def load_proposed(variant="wsfnet_full", seed_idx=0):
    m = WSFNet(variant=variant, pretrained=False)
    # Seed 0 is the representative replicate for qualitative figures. Aggregate numbers come
    # from all replicates; a heat-map has to come from one concrete model.
    ck = load_checkpoint(CKPT_DIR / f"{variant}__s{seed_idx}_best.pt")
    if ck is None:
        raise FileNotFoundError(f"no checkpoint for {variant} seed {seed_idx}; run Section 8")
    m.load_state_dict(ck["model"])
    return m.to(DEVICE).eval()

print("Grad-CAM utilities ready.")
"""

CODE_GRADCAM_FIG = r"""#@title FIGURE 18: Grad-CAM on correct and incorrect predictions
def figure_gradcam(n_correct=3, n_wrong=3):
    if not IMAGES_AVAILABLE:
        print("SKIPPED: Grad-CAM needs the original images, unavailable this session.")
        return
    model = load_proposed()
    preds = load_predictions("wsfnet_full", "test")
    td = test_df.reset_index(drop=True).copy()
    td["prob"] = preds["prob"]; td["pred"] = (preds["prob"] > .5).astype(int)
    td["correct"] = td["pred"] == td["label"]

    picks = pd.concat([
        td[td.correct].sample(min(n_correct, td.correct.sum()), random_state=0),
        td[~td.correct].sample(min(n_wrong, (~td.correct).sum()), random_state=0),
    ])
    if picks.empty:
        print("nothing to plot"); return

    cam_std = GradCAM(model, get_spatial_target_layer(model), plusplus=False)
    cam_pp = GradCAM(model, get_spatial_target_layer(model), plusplus=True)

    fig, axes = plt.subplots(len(picks), 3, figsize=(11, 3.4 * len(picks)))
    axes = np.atleast_2d(axes)
    ds = CXRDataset(picks, train=False)

    for i in range(len(picks)):
        x3, x1, y = ds[i]
        x3, x1 = x3[None].to(DEVICE), x1[None].to(DEVICE)
        c1, p = cam_std(x3, x1)
        c2, _ = cam_pp(x3, x1)
        img = np.asarray(Image.open(picks.iloc[i]["path"]).convert("L")
                         .resize((CFG.img_size, CFG.img_size)))

        row = picks.iloc[i]
        ok = "CORRECT" if row["correct"] else "MISCLASSIFIED"
        axes[i, 0].imshow(img, cmap="gray")
        axes[i, 0].set_title(f"{ok}\ntrue={CLASS_NAMES[int(row['label'])]} "
                             f"p(pneu)={row['prob']:.3f}",
                             color="green" if row["correct"] else "red", fontsize=9)
        axes[i, 1].imshow(img, cmap="gray"); axes[i, 1].imshow(c1[0], cmap="jet", alpha=.45)
        axes[i, 1].set_title("Grad-CAM", fontsize=9)
        axes[i, 2].imshow(img, cmap="gray"); axes[i, 2].imshow(c2[0], cmap="jet", alpha=.45)
        axes[i, 2].set_title("Grad-CAM++", fontsize=9)
        for a in axes[i]:
            a.axis("off")

    cam_std.remove(); cam_pp.remove()
    plt.suptitle("Spatial-branch attribution: correct vs misclassified", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig18_gradcam.png", dpi=200, bbox_inches="tight")
    plt.show()
    del model; torch.cuda.empty_cache()

try:
    figure_gradcam()
except FileNotFoundError as e:
    print(f"Skipped: {e}")
"""

CODE_FAA_FIG = r"""#@title FIGURE 7b: which frequency sub-bands the model used (FAA weights)
def figure_faa_weights(n=64):
    avail = test_df[test_df["path"].map(os.path.exists)]
    if avail.empty:
        print("SKIPPED: the FAA figure needs test images, none on disk this session.")
        return
    model = load_proposed("wsfnet_full")
    names = [f"L{l+1}-{b}" for l in range(CFG.wavelet_levels) for b in ("LH", "HL", "HH")] + \
            [f"L{CFG.wavelet_levels}-LL"]

    loader = make_loader(avail.sample(min(n, len(avail)), random_state=0), bs=16)
    per_class, entropies = {0: [], 1: []}, []
    with torch.no_grad():
        for x3, x1, y in loader:
            model(x3.to(DEVICE), x1.to(DEVICE))
            if model.last_attn is None:
                print("No FAA weights (variant lacks attention)."); return
            entropies.append(attention_entropy(model.last_attn))
            for w, lab in zip(model.last_attn.cpu().numpy(), y.numpy()):
                per_class[int(lab)].append(w)

    ent = float(np.mean(entropies))
    allw = np.array(per_class[0] + per_class[1])
    band_means = allw.mean(0)
    ratio = float(band_means.max() / max(band_means.min(), 1e-9))
    cv = float(band_means.std() / band_means.mean())

    print(f"Attention entropy (normalised): {ent:.4f}   [1.0 = perfectly uniform]")
    print(f"Band weight range: {band_means.min():.4f} - {band_means.max():.4f}  "
          f"(max/min = {ratio:.2f}x, CV = {cv:.3f})")

    # Entropy alone is a poor collapse detector at N=7: weights spanning 0.05-0.18 still score
    # ~0.97 because entropy is dominated by the bulk of the distribution. The max/min ratio is
    # the sharper test of whether the module actually discriminates between bands.
    if ratio < 1.15:
        print("\n  *** FAA HAS COLLAPSED TO UNIFORM. ***")
        print("  Every band gets essentially 1/N, so the module is mathematically equivalent")
        print("  to mean-pooling. Compare against the faa_uniform control: if their AUCs match,")
        print("  attention contributes nothing and must not be claimed as a contribution.")
    elif ratio < 1.5:
        print("\n  Attention is weakly selective. Check wsfnet_full vs faa_uniform before")
        print("  claiming selectivity -- a weak preference may not translate to performance.")
    else:
        print(f"\n  Attention IS selective ({ratio:.2f}x spread across bands), despite entropy")
        print("  near 1.0 -- entropy saturates at small N and understates real structure here.")
        top = int(np.argmax(band_means)); bot = int(np.argmin(band_means))
        print(f"  Most weighted: {names[top]}   Least weighted: {names[bot]}")
        print("  The decisive test remains wsfnet_full vs faa_uniform (parameter-matched).")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    width, xs = 0.38, np.arange(len(names))
    for k, (lab, colour) in enumerate([(0, "#4C78A8"), (1, "#E45756")]):
        if not per_class[lab]:
            continue
        arr = np.array(per_class[lab])
        ax.bar(xs + (k - .5) * width, arr.mean(0), width,
               yerr=arr.std(0), capsize=3, label=CLASS_NAMES[lab], color=colour, alpha=.85)
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=30)
    ax.set_ylabel("mean FAA attention weight")
    ax.set_title("Frequency-Aware Attention: which sub-bands drive the decision")
    ax.legend(); ax.grid(axis="y", alpha=.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig07b_faa_weights.png", dpi=200, bbox_inches="tight")
    plt.show()
    del model; torch.cuda.empty_cache()

try:
    figure_faa_weights()
except FileNotFoundError as e:
    print(f"Skipped: {e}")
"""

CODE_WAVELET_RESCUE = r"""#@title Qualitative: cases the wavelet branch rescues (Deliverable 7)
def figure_wavelet_rescue(max_show=4):
    '''Cases spatial_only gets wrong and wsfnet_full gets right.

    This is the concrete evidence that the frequency pathway contributes something the spatial
    pathway alone does not. If the set is empty, say so -- an empty set is itself a result.
    '''
    sp = load_predictions("spatial_only", "test")
    fu = load_predictions("wsfnet_full", "test")
    if sp is None or fu is None:
        print("Need both spatial_only and wsfnet_full predictions."); return

    lab = fu["label"]
    sp_ok = (sp["prob"] > .5).astype(int) == lab
    fu_ok = (fu["prob"] > .5).astype(int) == lab
    rescued = np.flatnonzero(~sp_ok & fu_ok)
    broken = np.flatnonzero(sp_ok & ~fu_ok)

    print(f"Rescued by the wavelet branch: {len(rescued)}")
    print(f"Broken by the wavelet branch : {len(broken)}")
    print(f"Net gain: {len(rescued) - len(broken)}")
    if len(rescued) == 0:
        print("\nNo rescued cases. Report this honestly -- it means the wavelet branch does not")
        print("correct spatial errors on this test set, whatever the aggregate metrics show.")
        return

    td = test_df.reset_index(drop=True)
    if not IMAGES_AVAILABLE:
        print("(counts reported above; example images unavailable this session)")
        return
    sel = rescued[:max_show]
    fig, axes = plt.subplots(1, len(sel), figsize=(4 * len(sel), 4.6))
    axes = np.atleast_1d(axes)
    for a, i in zip(axes, sel):
        a.imshow(Image.open(td.iloc[i]["path"]).convert("L"), cmap="gray")
        a.set_title(f"true={CLASS_NAMES[int(lab[i])]}\n"
                    f"spatial p={sp['prob'][i]:.3f} (wrong)\n"
                    f"full    p={fu['prob'][i]:.3f} (right)", fontsize=9)
        a.axis("off")
    plt.suptitle("Cases corrected by the wavelet branch", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig07c_wavelet_rescue.png", dpi=200, bbox_inches="tight")
    plt.show()

figure_wavelet_rescue()
"""

MD_FIGURES = r"""## 16. Figures

*(Deliverables 14–17, 19–23)*
"""

CODE_FIGURES = r"""#@title FIGURES 14-17: training curves, ROC, PR, confusion matrix
import seaborn as sns
sns.set_style("whitegrid")

def figure_training_curves():
    if not HISTORIES:
        for tag in ("wsfnet_full", "spatial_only"):
            ck = load_checkpoint(CKPT_DIR / f"{tag}__s0.pt")   # multi-seed naming
            if ck and "history" in ck: HISTORIES[tag] = ck["history"]
    if not HISTORIES:
        print("No histories available."); return

    keys = [k for k in ("wsfnet_full", "spatial_only", "concat_no_faa") if k in HISTORIES]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for tag in keys:
        h = HISTORIES[tag]
        ep = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], "--", label=f"{tag} train")
        axes[0].plot(ep, h["val_loss"], "-", label=f"{tag} val")
        axes[1].plot(ep, h["train_acc"], "--", label=f"{tag} train")
        axes[1].plot(ep, h["val_acc"], "-", label=f"{tag} val")
    axes[0].set(xlabel="epoch", ylabel="loss", title="Training vs validation loss")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Training vs validation accuracy")
    for a in axes: a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig14_training_curves.png", dpi=200, bbox_inches="tight")
    plt.show()


def figure_roc_pr(split="test", top_k=10):
    files = sorted(PRED_DIR.glob(f"*__{split}.npz"))
    if not files: print("no predictions"); return
    ranked = results.head(top_k)["model"].tolist() if len(results) else \
             [f.name.split("__")[0] for f in files][:top_k]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for tag in ranked:
        d = load_predictions(tag, split)
        if d is None or len(np.unique(d["label"])) < 2: continue
        fpr, tpr, _ = roc_curve(d["label"], d["prob"])
        auc_v = roc_auc_score(d["label"], d["prob"])
        lw = 2.6 if tag.startswith("wsfnet") else 1.2
        axes[0].plot(fpr, tpr, lw=lw, label=f"{tag} ({auc_v:.4f})")
        pr, rc, _ = precision_recall_curve(d["label"], d["prob"])
        ap = average_precision_score(d["label"], d["prob"])
        axes[1].plot(rc, pr, lw=lw, label=f"{tag} ({ap:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=.8)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title=f"ROC — {split} set")
    axes[1].set(xlabel="Recall", ylabel="Precision", title=f"Precision–Recall — {split} set")
    for a in axes: a.legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"fig15_16_roc_pr_{split}.png", dpi=200, bbox_inches="tight")
    plt.show()


def figure_confusion(tag="wsfnet_full", split="test"):
    d = load_predictions(tag, split)
    if d is None: print(f"no predictions for {tag}"); return
    cm = confusion_matrix(d["label"], (d["prob"] > .5).astype(int), labels=[0, 1])
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    annot = np.array([[f"{cm[i,j]}\n({pct[i,j]:.1f}%)" for j in range(2)] for i in range(2)])

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                annot_kws={"fontsize": 13})
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title(f"Confusion matrix — {tag} ({split})\ncounts and row percentages")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"fig17_confusion_{tag}_{split}.png", dpi=200, bbox_inches="tight")
    plt.show()

figure_training_curves()
figure_roc_pr("test")
figure_confusion()
"""

CODE_FIG_ABLATION = r"""#@title FIGURES 19, 20, 22: ablation, efficiency, benchmark comparison
def figure_ablation():
    order = list(WSFNet.VARIANTS)
    sub = results[results.model.isin(order)].set_index("model").reindex(order).dropna(how="all")
    if sub.empty: print("no ablation results"); return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    xs = np.arange(len(sub))
    for ax, metric, err in ((axes[0], "accuracy", None), (axes[1], "auc", True)):
        vals = sub[metric].to_numpy()
        yerr = None
        if err:
            yerr = np.vstack([vals - sub["auc_ci_low"], sub["auc_ci_high"] - vals])
        # Colour by role, keyed on the variant NAME. A positional list silently mis-assigns
        # the highlight when the ladder length changes -- it painted faa_uniform as "proposed"
        # and wsfnet_full grey once the control was added.
        role = {"spatial_only": "#9CA3AF", "wavelet_only": "#9CA3AF",
                "concat_no_faa": "#60A5FA", "faa_uniform": "#60A5FA",
                "wsfnet_full": "#EF4444"}
        bars = ax.bar(xs, vals, yerr=yerr, capsize=4,
                      color=[role.get(m, "#9CA3AF") for m in sub.index])
        ax.set_xticks(xs); ax.set_xticklabels(sub.index, rotation=15)
        ax.set_ylabel(metric); ax.set_title(f"Ablation — {metric}")
        ax.set_ylim(max(0, vals.min() - .06), min(1.0, vals.max() + .04))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + .004, f"{v:.4f}",
                    ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig19_ablation.png", dpi=200, bbox_inches="tight")
    plt.show()

    print("\nIsolating each component (the only valid pairwise reads):")
    g = sub["auc"].to_dict()
    reads = [("wavelet branch          ", "spatial_only", "concat_no_faa"),
             ("capacity (embed+value)  ", "concat_no_faa", "faa_uniform"),
             ("ATTENTION selectivity   ", "faa_uniform", "wsfnet_full")]
    for label, a, b in reads:
        if a in g and b in g:
            print(f"  {label}: {g[b] - g[a]:+.4f} AUC")
    if "faa_uniform" in g and "concat_no_faa" in g and "wsfnet_full" in g:
        cap = g["faa_uniform"] - g["concat_no_faa"]
        sel = g["wsfnet_full"] - g["faa_uniform"]
        print(f"\n  Of the total FAA gain ({g['wsfnet_full'] - g['concat_no_faa']:+.4f}), "
              f"{cap:+.4f} is added capacity and {sel:+.4f} is attention selectivity.")
        if abs(cap) > abs(sel):
            print("  Most of the gain is CAPACITY, not selectivity. Claiming 'frequency-aware")
            print("  attention' as the contribution would misattribute the effect.")


def figure_efficiency():
    if "efficiency" not in globals() or efficiency.empty: return
    e = efficiency.dropna(subset=["params_M"]).copy()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, col, lbl in ((axes[0], "params_M", "Parameters (M)"),
                         (axes[1], "gflops", "GFLOPs"),
                         (axes[2], "latency_ms", "Latency (ms, bs=1)")):
        d = e.dropna(subset=[col]).sort_values(col)
        if d.empty: continue
        colours = ["#EF4444" if m.startswith("wsfnet") else "#94A3B8" for m in d["model"]]
        ax.barh(d["model"], d[col], color=colours)
        ax.set_xlabel(lbl); ax.set_title(lbl)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig20_efficiency.png", dpi=200, bbox_inches="tight")
    plt.show()


def figure_benchmark():
    if results.empty: return
    d = results.sort_values("auc").copy()
    fig, ax = plt.subplots(figsize=(10, max(5, .42 * len(d))))
    colours = ["#EF4444" if m.startswith("wsfnet") else
               "#60A5FA" if m in WSFNet.VARIANTS else
               "#94A3B8" for m in d["model"]]
    err = np.vstack([d["auc"] - d["auc_ci_low"], d["auc_ci_high"] - d["auc"]])
    ax.barh(d["model"], d["auc"], xerr=err, capsize=3, color=colours)
    ax.set_xlabel("AUC-ROC (with DeLong 95% CI)")
    ax.set_title("Benchmark comparison — proposed vs baselines")
    # Labels go to the right of the CI whisker, not of the bar end, so they never sit on top
    # of the error bar; the axis is widened just enough to hold them.
    ax.set_xlim(max(0.4, d["auc_ci_low"].min() - .03), min(1.06, d["auc_ci_high"].max() + .035))
    for i, (v, hi) in enumerate(zip(d["auc"], d["auc_ci_high"])):
        ax.text(hi + .003, i, f"{v:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig22_benchmark.png", dpi=200, bbox_inches="tight")
    plt.show()

figure_ablation(); figure_efficiency(); figure_benchmark()
"""

CODE_TSNE = r"""#@title FIGURE 21: feature-space visualisation (t-SNE / PCA)
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

@torch.no_grad()
def extract_features(model, loader, wsf=True):
    feats, labels = [], []
    for x3, x1, y in loader:
        x3, x1 = x3.to(DEVICE), x1.to(DEVICE)
        if wsf:
            parts = []
            if model.use_spatial:
                f_s = model.spatial(x3); parts.append(f_s)
            if model.use_wavelet:
                _, bands = model.dwt(x1)
                B_, N_ = x1.shape[0], len(bands)
                tok = model.band_enc(torch.cat(bands, 0)).view(N_, B_, -1).permute(1, 0, 2)
                parts.append(model.faa(f_s, tok)[0] if model.use_faa else tok.mean(1))
            f = torch.cat(parts, 1)
        else:
            f = model.backbone(x3)
        feats.append(f.float().cpu().numpy()); labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def figure_feature_space(n=None):
    if not IMAGES_AVAILABLE:
        print("SKIPPED: feature extraction re-reads the test images, unavailable this session.")
        return
    n = n or (SMOKE["tsne_n"] if SMOKE_TEST else 600)
    sub = test_df.sample(min(n, len(test_df)), random_state=0)
    loader = make_loader(sub, bs=32)
    panels = []

    try:
        panels.append(("WSF-Net (proposed)", *extract_features(load_proposed(), loader, True)))
    except FileNotFoundError:
        pass
    for tag, mid in (("baseline_ResNet50", "resnet50"), ("baseline_DenseNet121", "densenet121")):
        ck = load_checkpoint(CKPT_DIR / f"{tag}__s0_best.pt")      # multi-seed naming
        if ck is None: continue
        m = TimmWrapper(mid, pretrained=False)
        m.load_state_dict(ck["model"]); m = m.to(DEVICE).eval()
        panels.append((tag.replace("baseline_", ""), *extract_features(m, loader, False)))
        del m; torch.cuda.empty_cache()

    if not panels: print("no models available"); return
    fig, axes = plt.subplots(2, len(panels), figsize=(5.4 * len(panels), 10))
    axes = axes.reshape(2, len(panels))

    for c, (name, F_, y) in enumerate(panels):
        emb = TSNE(n_components=2, perplexity=min(30, max(5, len(F_) // 12)),
                   random_state=0, init="pca").fit_transform(F_)
        pca = PCA(n_components=2, random_state=0).fit_transform(F_)
        for r, (E, ttl) in enumerate(((emb, "t-SNE"), (pca, "PCA"))):
            for lab, colour in ((0, "#4C78A8"), (1, "#E45756")):
                m_ = y == lab
                axes[r, c].scatter(E[m_, 0], E[m_, 1], s=9, alpha=.6,
                                   c=colour, label=CLASS_NAMES[lab])
            axes[r, c].set_title(f"{name} — {ttl}", fontsize=10)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0 and c == 0: axes[r, c].legend(fontsize=8)

    plt.suptitle("Feature-space separability", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig21_feature_space.png", dpi=200, bbox_inches="tight")
    plt.show()

figure_feature_space()
"""

MD_ERROR = r"""## 17. Error analysis

*(Deliverables 8, 23)*

False positives and false negatives, with image statistics (mean intensity, contrast, sharpness) to
support hypotheses about *why* they fail, and the highest-confidence errors displayed for inspection.

Clinical asymmetry: a **false negative** is a missed pneumonia — potentially fatal. A **false
positive** costs an unnecessary follow-up. Any deployment threshold should be chosen against that
asymmetry, not to maximise accuracy, which is what Section 18's decision-curve analysis addresses.
"""

CODE_ERROR = r"""#@title Error analysis
def error_analysis(tag="wsfnet_full", n_show=4):
    if not IMAGES_AVAILABLE:
        print("SKIPPED: error analysis renders original images, unavailable this session.")
        return
    d = load_predictions(tag, "test")
    if d is None: print("no predictions"); return
    td = test_df.reset_index(drop=True).copy()
    td["prob"] = d["prob"]; td["pred"] = (d["prob"] > .5).astype(int)
    td["correct"] = td["pred"] == td["label"]

    fp = td[(td.label == 0) & (td.pred == 1)].copy()
    fn = td[(td.label == 1) & (td.pred == 0)].copy()
    print(f"False positives: {len(fp)}   False negatives: {len(fn)}")
    print(f"FN rate among true pneumonia: {len(fn)/max((td.label==1).sum(),1):.4f}  "
          "(the clinically costly error)")

    def stats_of(df_):
        rows = []
        for p in df_["path"]:
            a = np.asarray(Image.open(p).convert("L").resize((224, 224)), np.float32)
            gy, gx = np.gradient(a)
            rows.append({"mean_intensity": a.mean(), "contrast": a.std(),
                         "sharpness": np.sqrt(gx**2 + gy**2).mean()})
        return pd.DataFrame(rows)

    groups = {"correct": td[td.correct], "false_pos": fp, "false_neg": fn}
    comp = pd.DataFrame({k: stats_of(v).mean() for k, v in groups.items() if len(v)}).T
    print("\nImage statistics by outcome:")
    print(comp.to_string(float_format=lambda v: f"{v:.2f}"))
    comp.to_csv(RESULTS_DIR / "error_analysis_stats.csv")

    fp = fp.nlargest(min(n_show, len(fp)), "prob")
    fn = fn.nsmallest(min(n_show, len(fn)), "prob")
    show = pd.concat([fp, fn])
    if show.empty: print("\nNo errors to display."); return

    fig, axes = plt.subplots(1, len(show), figsize=(3.6 * len(show), 4.4))
    axes = np.atleast_1d(axes)
    for a, (_, r) in zip(axes, show.iterrows()):
        a.imshow(Image.open(r["path"]).convert("L"), cmap="gray")
        kind = "FALSE POS" if r["label"] == 0 else "FALSE NEG"
        a.set_title(f"{kind}\ntrue={CLASS_NAMES[int(r['label'])]}  p={r['prob']:.3f}",
                    color="darkorange" if r["label"] == 0 else "red", fontsize=9)
        a.axis("off")
    plt.suptitle("Highest-confidence errors", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig23_error_analysis.png", dpi=200, bbox_inches="tight")
    plt.show()

error_analysis()
"""

MD_CLINICAL = r"""## 18. Clinical analyses

*(Deliverable 24 — the parts that can legitimately be computed)*

Included: **calibration** (reliability curve, ECE, Brier), **decision curve analysis** (net benefit
across threshold probabilities), and **subgroup analysis**.

**Deliberately absent: the reader study and the prospective evaluation.** A reader study requires
radiologists reading these films under a defined protocol; prospective evaluation requires IRB
approval and new data collection. Neither can be produced by code, and generating numbers that
resembled them would be fabricated clinical evidence. They belong in the manuscript's Limitations
and Future Work.
"""

CODE_CLINICAL = r"""#@title Calibration, decision curve analysis, subgroups
from sklearn.calibration import calibration_curve

def expected_calibration_error(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.sum() == 0: continue
        ece += m.mean() * abs((y[m] == 1).mean() - p[m].mean())
    return float(ece)

def net_benefit(y, p, thresholds):
    '''Vickers & Elkin decision curve: NB = TP/n - FP/n * pt/(1-pt).'''
    n, out = len(y), []
    for pt in thresholds:
        pred = (p >= pt).astype(int)
        tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0))
        out.append(tp / n - (fp / n) * (pt / max(1 - pt, 1e-9)))
    return np.array(out)

def figure_clinical(tag="wsfnet_full"):
    d = load_predictions(tag, "test")
    if d is None: print("no predictions"); return
    y, p = d["label"].astype(int), d["prob"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
    axes[0].plot([0, 1], [0, 1], "k--", lw=.9, label="perfect")
    axes[0].plot(mean_p, frac, "o-", color="#EF4444", label=tag)
    ece = expected_calibration_error(y, p)
    axes[0].set(xlabel="mean predicted probability", ylabel="observed frequency",
                title=f"Calibration — ECE={ece:.4f}, Brier={brier_score_loss(y, p):.4f}")
    axes[0].legend()

    th = np.linspace(0.01, 0.75, 80)
    axes[1].plot(th, net_benefit(y, p, th), color="#EF4444", lw=2, label=tag)
    axes[1].plot(th, net_benefit(y, np.ones_like(p), th), "--", color="gray",
                 label="treat all")
    axes[1].axhline(0, color="k", lw=.8, label="treat none")
    axes[1].set(xlabel="threshold probability", ylabel="net benefit",
                title="Decision curve analysis", ylim=(-0.05, None))
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig24_clinical.png", dpi=200, bbox_inches="tight")
    plt.show()
    print(f"ECE={ece:.4f}  Brier={brier_score_loss(y, p):.4f}")
    print("An ECE above ~0.05 means the probabilities are not trustworthy as risk estimates;")
    print("report temperature scaling on the validation split if so.")


POPULATION = {"kermany": "pediatric", "rsna": "adult", "nih": "adult"}

def subgroup_analysis(tag="wsfnet_full"):
    '''Performance by population, in-domain and on every external domain separately.'''
    rows = []
    splits = [("test", f"{POPULATION.get(TRAIN_SOURCE, '?')} in-domain ({TRAIN_SOURCE})")]
    splits += [(f"ext_{ds}", f"{POPULATION.get(ds, '?')} external ({ds})") for ds in EXT_LOADERS]
    for split, pop in splits:
        d = load_predictions(tag, split)
        if d is None or len(np.unique(d["label"])) < 2: continue
        m = full_metrics(d["label"], d["prob"], name=pop)
        rows.append(m)
    if not rows:
        print("insufficient data for subgroups"); return
    sg = pd.DataFrame(rows)[["model", "accuracy", "auc", "auc_ci_low", "auc_ci_high",
                             "sensitivity", "specificity", "mcc"]]
    sg.to_csv(RESULTS_DIR / "subgroup_analysis.csv", index=False)
    print(sg.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    base = sg.iloc[0]
    for _, row in sg.iloc[1:].iterrows():
        if base["auc_ci_low"] > row["auc_ci_high"]:
            print(f"\nNon-overlapping DeLong CIs: in-domain vs '{row['model']}' is a real gap,")
            print("not sampling noise. This belongs in the abstract.")
        if row["specificity"] < 0.30 or row["sensitivity"] < 0.30:
            print(f"  NOTE: on '{row['model']}' the model is near-degenerate "
                  f"(sens={row['sensitivity']:.2f}, spec={row['specificity']:.2f}) -- it is")
            print("  predicting almost one class. AUC can look non-trivial while the")
            print("  thresholded classifier is useless; report BOTH.")

figure_clinical()
subgroup_analysis()
"""

CODE_EXPORT = r"""#@title Export everything for the manuscript
def _md_table(df, floatfmt):
    # pandas.to_markdown needs the optional 'tabulate' package; never let a missing
    # formatting dependency stop the export.
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"

def export_all():
    bundle = RESULTS_DIR / "manuscript_bundle"
    bundle.mkdir(exist_ok=True)
    for f in list(RESULTS_DIR.glob("*.csv")) + list(FIG_DIR.glob("*.png")):
        shutil.copy(f, bundle / f.name)

    lines = ["# Results summary", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')}", ""]
    if not results.empty:
        lines += ["## Test set", "", _md_table(results, ".4f"), ""]
    if (RESULTS_DIR / "significance_tests.csv").exists():
        lines += ["## Significance vs baselines", "",
                  _md_table(pd.read_csv(RESULTS_DIR / "significance_tests.csv"), ".4g"), ""]
    if (RESULTS_DIR / "external_degradation.csv").exists():
        lines += ["## External validation degradation", "",
                  _md_table(pd.read_csv(RESULTS_DIR / "external_degradation.csv"), ".4f"), ""]
    lines += ["## Not included, and why", "",
              "- **Reader study**: requires radiologists reading these films. Cannot be computed.",
              "- **Prospective evaluation**: requires IRB approval and new data collection.",
              "", "Both belong in Limitations, not Results."]
    (bundle / "RESULTS_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Exported to {bundle}")
    for f in sorted(bundle.iterdir()):
        print("  ", f.name)

export_all()
STATE.summary()
"""

MD_TWOWAY = r"""## 19. Cross-direction comparison — the point of the two-way design

Run this **after both directions have completed in the same mode** (`TRAIN_SOURCE = "kermany"`
then `"rsna"`). It reads both result sets off Drive and asks the only question that a single
direction cannot answer:

> Does any component help in **both** directions, or only in one?

A component that improves things when training on pediatric data and testing on adults, but not
in reverse, has not demonstrated a property of the method — it has demonstrated a property of one
dataset. Reviewers ask this. The two-way design answers it before they do.
"""

CODE_TWOWAY = r"""#@title Cross-direction comparison (run after BOTH directions finish)
def compare_directions(mode=None):
    mode = mode or RUN_NAME
    dirs = {}
    for src in ("kermany", "rsna"):
        f = DRIVE_ROOT / mode / src / "results" / "test_results.csv"
        g = DRIVE_ROOT / mode / src / "results" / "external_degradation.csv"
        if f.exists():
            dirs[src] = {"test": pd.read_csv(f),
                         "degradation": pd.read_csv(g) if g.exists() else None}

    if len(dirs) < 2:
        have = ", ".join(dirs) or "none"
        print(f"Only one direction available ({have}). Paths checked:")
        for src in ("kermany", "rsna"):
            f = DRIVE_ROOT / mode / src / "results" / "test_results.csv"
            print(f"   [{'x' if f.exists() else ' '}] {f}")
        print("\nBoth directions must have been run in the SAME mode "
              f"('{mode}'). Set TRAIN_SOURCE to the missing one, Run all, then re-run this cell.")
        return None

    print("=" * 78)
    print(f"CROSS-DIRECTION COMPARISON  (mode: {mode})")
    print("=" * 78)

    rows = []
    for src, d in dirs.items():
        t = d["test"].set_index("model")
        for m in t.index:
            rows.append({"direction": f"train_{src}", "model": m,
                         "auc": t.loc[m, "auc"], "accuracy": t.loc[m, "accuracy"],
                         "mcc": t.loc[m, "mcc"]})
    piv = pd.DataFrame(rows).pivot(index="model", columns="direction", values="auc")
    print("\nIn-domain AUC by training direction:")
    print(piv.to_string(float_format=lambda v: f"{v:.4f}"))

    # The decisive check: is each component's contribution consistent in sign?
    print("\n" + "-" * 78)
    print("COMPONENT CONSISTENCY (a contribution must hold in BOTH directions)")
    print("-" * 78)
    pairs = [("wavelet branch", "spatial_only", "concat_no_faa"),
             ("capacity (embed+value)", "concat_no_faa", "faa_uniform"),
             ("attention selectivity", "faa_uniform", "wsfnet_full"),
             ("full model vs spatial", "spatial_only", "wsfnet_full")]
    verdicts = {}
    for name, a, b in pairs:
        if a not in piv.index or b not in piv.index:
            continue
        deltas = {c: piv.loc[b, c] - piv.loc[a, c] for c in piv.columns
                  if pd.notna(piv.loc[a, c]) and pd.notna(piv.loc[b, c])}
        if len(deltas) < 2:
            continue
        vals = list(deltas.values())
        consistent = all(v > 0 for v in vals) or all(v < 0 for v in vals)
        sign = "helps" if all(v > 0 for v in vals) else \
               "hurts" if all(v < 0 for v in vals) else "INCONSISTENT"
        verdicts[name] = (consistent, sign)
        detail = "  ".join(f"{c}: {v:+.4f}" for c, v in deltas.items())
        print(f"  {name:<24} {detail}   -> {sign}")

    flipped = [n for n, (c, _) in verdicts.items() if not c]
    if flipped:
        print(f"\n  *** SIGN FLIPS BETWEEN DIRECTIONS: {flipped} ***")
        print("  These components are dataset artefacts, not contributions. Claiming them")
        print("  would be claiming an effect the experiment shows does not replicate.")
    elif verdicts:
        print("\n  All components keep a consistent sign across both directions.")

    print("\n" + "-" * 78)
    print("DEGRADATION UNDER SHIFT, BY DIRECTION")
    print("-" * 78)
    for src, d in dirs.items():
        if d["degradation"] is None:
            continue
        deg = d["degradation"]
        idcol = deg.columns[0]
        for ds, g in deg.groupby("external_dataset") if "external_dataset" in deg else [(None, deg)]:
            g = g[g["informative"]] if "informative" in g else g
            if not len(g):
                continue
            wav = g[g[idcol].isin(["wsfnet_full", "faa_uniform", "concat_no_faa", "wavelet_only"])]
            bas = g[g[idcol].str.startswith("baseline_")]
            if len(wav) and len(bas):
                mw, mb = wav["auc_drop"].mean(), bas["auc_drop"].mean()
                print(f"  train_{src} -> {ds}:  wavelet {mw:.4f} vs baselines {mb:.4f}"
                      f"   {'wavelet more robust' if mw < mb else 'baselines more robust'}")

    out = RESULTS_DIR / "cross_direction_comparison.csv"
    piv.to_csv(out)
    print(f"\nSaved: {out}")
    return piv

_ = compare_directions()
"""

MD_SMOKE_REPORT = r"""## 25. Run report

If `SMOKE_TEST = True`, this is the go/no-go. It checks that every stage actually produced its
artefact — a stage can complete without error and still emit nothing, which is exactly the failure
you want to catch now rather than after two days of training.
"""

CODE_SMOKE_REPORT = r"""#@title Run report — did every stage actually produce something?
def run_report():
    expected = [
        ("dataset index",        CACHE_DIR / "image_index.csv",           True),
        # Direction-scoped since the two-way restructure; the old fixed name always reported
        # MISSING even on a perfectly healthy run.
        ("splits",               CACHE_DIR / f"splits_{TRAIN_SOURCE}.csv", True),
        ("test results table",   RESULTS_DIR / "test_results.csv",        True),
        ("significance tests",   RESULTS_DIR / "significance_tests.csv",  True),
        ("cross-validation",     RESULTS_DIR / "cross_validation.csv",    False),
        ("efficiency",           RESULTS_DIR / "efficiency.csv",          True),
        ("external results",     RESULTS_DIR / "external_results.csv",    False),
        ("external degradation", RESULTS_DIR / "external_degradation.csv", False),
        ("cross-direction",      RESULTS_DIR / "cross_direction_comparison.csv", False),
        ("robustness",           RESULTS_DIR / "robustness.csv",          False),
        ("error analysis",       RESULTS_DIR / "error_analysis_stats.csv", True),
        ("subgroup analysis",    RESULTS_DIR / "subgroup_analysis.csv",   False),
        ("fig11 architecture",   FIG_DIR / "fig11_architecture.png",      True),
        ("fig13 wavelet decomp", FIG_DIR / "fig13_wavelet_decomposition.png", True),
        ("fig14 training curves", FIG_DIR / "fig14_training_curves.png",  True),
        ("fig15/16 ROC + PR",    FIG_DIR / "fig15_16_roc_pr_test.png",    True),
        ("fig17 confusion",      FIG_DIR / "fig17_confusion_wsfnet_full_test.png", True),
        ("fig18 Grad-CAM",       FIG_DIR / "fig18_gradcam.png",           True),
        ("fig19 ablation",       FIG_DIR / "fig19_ablation.png",          True),
        ("fig20 efficiency",     FIG_DIR / "fig20_efficiency.png",        True),
        ("fig21 feature space",  FIG_DIR / "fig21_feature_space.png",     True),
        ("fig22 benchmark",      FIG_DIR / "fig22_benchmark.png",         True),
        ("fig23 error analysis", FIG_DIR / "fig23_error_analysis.png",    True),
        ("fig24 clinical",       FIG_DIR / "fig24_clinical.png",          True),
        ("fig07b FAA weights",   FIG_DIR / "fig07b_faa_weights.png",      True),
        # Section 20 (label provenance). The label-swap control needs the full NIH set.
        ("label-swap control",   RESULTS_DIR / "label_swap_control.csv",  False),
        ("noise dose-response",  RESULTS_DIR / "label_noise_dose_response.csv", True),
        ("fig25 dose-response",  FIG_DIR / "fig25_label_noise_dose_response.png", True),
        ("CLAIM 2024 checklist", RESULTS_DIR / "CLAIM_2024_checklist.csv", True),
        # Section 21 (Experiment D) depends on the NIH-full arm and the RSNA reference files.
        ("Exp D label agreement", RESULTS_DIR / "expD_label_agreement.csv", False),
        ("Exp D same-image test", RESULTS_DIR / "expD_same_image.csv", False),
        ("Exp D verdicts",       RESULTS_DIR / "expD_preregistered_verdicts.csv", True),
        ("fig26 same-image",     FIG_DIR / "fig26_same_image_label_test.png", False),
        ("closed form (all seeds)", RESULTS_DIR / "closed_form_label_noise.csv", True),
        ("drop spread",          RESULTS_DIR / "external_drop_spread.csv", True),
        ("fig29 invariance",     FIG_DIR / "fig29_architecture_invariance.png", True),
        ("temperature scaling",  RESULTS_DIR / "calibration_temperature.csv", True),
        ("paper assets index",   RESULTS_DIR / "paper" / "INDEX.md", True),
        ("paper key numbers",    RESULTS_DIR / "paper" / "NUMBERS.md", True),
    ]

    print(f"{'artefact':<26} {'status':<10} note")
    print("-" * 76)
    hard_missing, soft_missing = [], []
    for name, path, required in expected:
        if path.exists():
            status, note = "OK", f"{path.stat().st_size / 1024:.0f} KB"
        elif required:
            status, note = "MISSING", "required — investigate before the full run"
            hard_missing.append(name)
        else:
            status, note = "absent", "optional (data-dependent)"
            soft_missing.append(name)
        print(f"{name:<26} {status:<10} {note}")

    test_files = list(PRED_DIR.glob("*__test.npz"))
    n_models = len({f.name.split("__")[0] for f in test_files})
    print(f"\nModels with cached test predictions: {n_models}  ({len(test_files)} model-seed files)")
    failed = globals().get("FAILED_BASELINES") or []
    if failed:
        print(f"Baselines that FAILED this session (absent from every table): "
              f"{', '.join(d for d, _ in failed)}")
    nih_arm = globals().get("NIH_PRIMARY_ARM")
    if nih_arm is not None:
        print(f"Section 20 NIH arm: '{nih_arm}'"
              + ("" if nih_arm == "nihfull" else "  <- FALLBACK (5% sample); re-run Section 20 "
                 "when the mirror is reachable"))

    print("\n" + "=" * 76)
    if hard_missing:
        print(f"NOT READY — {len(hard_missing)} required artefact(s) missing:")
        for m in hard_missing:
            print("   -", m)
        print("\nScroll up to the corresponding section and read the error.")
    elif SMOKE_TEST:
        print(f"SMOKE TEST PASSED for direction '{TRAIN_SOURCE}' — all artefacts present.")
        print("\nThe numbers above are meaningless (2 epochs, a few hundred images).")
        print("What was verified is that the PIPELINE runs end to end.")
        other = "rsna" if TRAIN_SOURCE == "kermany" else "kermany"
        other_done = (DRIVE_ROOT / "smoke" / other / "results" / "test_results.csv").exists()
        def _done(mode, d, f="test_results.csv"):
            return (DRIVE_ROOT / mode / d / "results" / f).exists()
        xdir = any(_done("full", d, "cross_direction_comparison.csv") for d in ("kermany", "rsna"))
        print("\nTwo-way study — progress:")
        print(f"  [x] smoke + {TRAIN_SOURCE}")
        print(f"  [{'x' if other_done else ' '}] smoke + {other}"
              + ("" if other_done else f"   <- set TRAIN_SOURCE = \"{other}\", Run all"))
        print(f"  [{'x' if _done('full', 'kermany') else ' '}] full  + kermany   (SMOKE_TEST = False)")
        print(f"  [{'x' if _done('full', 'rsna') else ' '}] full  + rsna")
        print(f"  [{'x' if xdir else ' '}] cross-direction comparison (Section 19, full mode)")
        if not other_done:
            print(f"\nDo the other SMOKE direction next — it exercises "
                  f"{'patient-level splits and RSNA conversion' if other == 'rsna' else 'the Kermany path'},")
            print("which this direction did not touch.")
    else:
        print(f"FULL RUN COMPLETE for direction '{TRAIN_SOURCE}'.")
        print(f"Manuscript bundle: {RESULTS_DIR / 'manuscript_bundle'}")
        other = "rsna" if TRAIN_SOURCE == "kermany" else "kermany"
        if not (DRIVE_ROOT / "full" / other / "results" / "test_results.csv").exists():
            print(f"\nStill to run: TRAIN_SOURCE = \"{other}\" (the other direction). Its run")
            print("writes the cross-direction tables, figures and verdicts (Section 24).")
        else:
            comb = DRIVE_ROOT / "full" / "paper_combined"
            print("\nBoth directions complete.")
            if (comb / "PREREGISTERED_VERDICTS.md").exists():
                print(f"Cross-direction tables, figures and verdicts: {comb}")
            else:
                print("Cross-direction assets are missing: re-run the Section 24 cells.")
    if soft_missing:
        print(f"\nOptional artefacts absent: {', '.join(soft_missing)}")
        print("Usually means the external set or CV was unavailable/skipped — check that this")
        print("is what you intended before writing the paper.")

run_report()
"""
