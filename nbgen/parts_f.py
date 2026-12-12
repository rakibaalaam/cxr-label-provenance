"""Checkpoint repair, Experiment D (measured label quality), calibration, architecture
invariance, and the manuscript tables/figures.

Experiment D was pre-registered in DEVIATIONS.md #4 before any reference label was read. Every
verdict printed here is computed mechanically from the criteria fixed there; nothing in this
file chooses a threshold after seeing data.
"""

# ======================================================================================
# Checkpoint audit + repair (placed BEFORE the training cells)
# ======================================================================================

MD_REPAIR = r"""### Checkpoint audit (runs before training)

Sections 20-21 re-run inference with each model's saved weights. A model-seed whose predictions
exist but whose best checkpoint is empty or unreadable cannot take part. Google Drive leaves
0-byte files when the quota runs out during sync. Such model-seeds are retrained here with the
same config and seed. All of their old predictions are first moved to `predictions/_stale/`,
so no reported number mixes two training runs. Old and new test AUCs are logged in
`checkpoint_repair_log.csv` (DEVIATIONS.md #6).

Each finished run also keeps a *resume* checkpoint (weights plus optimizer state), which is no
longer needed once the run is complete. Shrinking those to their training history frees roughly
half of the checkpoint storage on Drive, the resource that ran out.
"""

CODE_REPAIR = r"""#@title Checkpoint audit and repair (before training)
import zipfile as _zipfile

REPAIR_MISSING_CHECKPOINTS = True   #@param {type:"boolean"}
SLIM_FINISHED_CHECKPOINTS = True    #@param {type:"boolean"}
REPAIR_LOG = RESULTS_DIR / "checkpoint_repair_log.csv"
_PRED_DIR = RESULTS_DIR / "predictions"


def ckpt_ok(path):
    '''torch.save writes a zip archive; an empty or truncated file is not a valid one.'''
    p = Path(path)
    try:
        return p.exists() and p.stat().st_size > 0 and _zipfile.is_zipfile(p)
    except OSError:
        return False


def drive_free_gb(path=None):
    try:
        return shutil.disk_usage(str(path or RUN_DIR)).free / 1e9
    except Exception:
        return float("nan")


def slim_resume_checkpoint(path):
    '''Shrink a FINISHED run's resume checkpoint to its training history. Returns bytes freed.

    The best-weights checkpoint, which every later section loads, is never touched.'''
    p = Path(path)
    try:
        if not p.exists() or p.stat().st_size < (1 << 20):
            return 0
        ck = torch.load(p, map_location="cpu", weights_only=False)
    except Exception:
        return 0
    if not isinstance(ck, dict) or "model" not in ck:
        return 0
    before = p.stat().st_size
    save_checkpoint(p, history=ck.get("history", {}), epoch=ck.get("epoch"), slim=True)
    return before - p.stat().st_size


def _pred_runs():
    '''(tag, seed_idx, test-prediction file) for every model-seed with test predictions.'''
    out = []
    for f in sorted(_PRED_DIR.glob("*__s*__test.npz")):
        tag, rest = f.name.split("__s", 1)
        out.append((tag, int(rest.split("__")[0]), f))
    return out


def audit_checkpoints():
    rows = []
    for tag, si, f in _pred_runs():
        best = CKPT_DIR / f"{tag}__s{si}_best.pt"
        if ckpt_ok(best):
            continue
        d = np.load(f)
        y = d["label"].astype(int)
        old = float(roc_auc_score(y, d["prob"])) if len(np.unique(y)) > 1 else float("nan")
        rows.append({"model": tag, "seed_idx": si, "old_test_auc": old,
                     "best_ckpt_bytes": best.stat().st_size if best.exists() else -1})
    return pd.DataFrame(rows, columns=["model", "seed_idx", "old_test_auc", "best_ckpt_bytes"])


print(f"Free space reported for the run folder: {drive_free_gb():.1f} GB")
if SLIM_FINISHED_CHECKPOINTS and _PRED_DIR.exists():
    _freed, _n = 0, 0
    for _tag, _si, _ in _pred_runs():
        if STATE.is_done(f"train::{_tag}::s{_si}") and \
                ckpt_ok(CKPT_DIR / f"{_tag}__s{_si}_best.pt"):
            _b = slim_resume_checkpoint(CKPT_DIR / f"{_tag}__s{_si}.pt")
            _freed += _b
            _n += bool(_b)
    if _n:
        print(f"Shrank {_n} finished resume checkpoints to their history: "
              f"{_freed / 1e9:.2f} GB freed.")

broken = audit_checkpoints() if _PRED_DIR.exists() else pd.DataFrame()
if broken.empty:
    print("Checkpoint audit: every model-seed with predictions has a readable best checkpoint.")
else:
    print(f"Checkpoint audit: {len(broken)} model-seed(s) have predictions but NO readable "
          "weights:")
    print(broken.to_string(index=False))
    if not REPAIR_MISSING_CHECKPOINTS:
        print("REPAIR_MISSING_CHECKPOINTS is off: these stay as they are and are skipped in")
        print("Sections 20-21. Report the omission.")
    else:
        _need = 0.7 * len(broken)          # a ViT-B best + resume checkpoint is ~0.7 GB
        _free = drive_free_gb()
        if _free == _free and _free < _need + 1:
            print(f"WARNING: only {_free:.1f} GB free; retraining may need ~{_need:.1f} GB.")
            print("Empty Drive's trash and free space first, or the new checkpoints may be")
            print("stored as 0-byte files again.")
        _stamp = time.strftime("%Y%m%d_%H%M%S")
        _stale = _PRED_DIR / "_stale" / _stamp
        _stale.mkdir(parents=True, exist_ok=True)
        for _, _r in broken.iterrows():
            _tag, _si = _r["model"], int(_r["seed_idx"])
            for _f in _PRED_DIR.glob(f"{_tag}__s{_si}__*.npz"):
                shutil.move(str(_f), str(_stale / _f.name))
            for _name in (f"{_tag}__s{_si}_best.pt", f"{_tag}__s{_si}.pt"):
                for _c in (CKPT_DIR / _name, CKPT_DIR / (_name + ".tmp")):
                    _c.unlink(missing_ok=True)
            STATE.reset(f"train::{_tag}::s{_si}")
        _log = broken.assign(repaired_at=_stamp, stale_dir=str(_stale))
        if REPAIR_LOG.exists():
            _log = pd.concat([pd.read_csv(REPAIR_LOG), _log], ignore_index=True)
        _log.to_csv(REPAIR_LOG, index=False)
        print(f"Old predictions moved to {_stale}.")
        print("These model-seeds retrain in the next cells with their original config and seed.")
        print("The repair report after training compares old and new test AUCs.")
"""

CODE_REPAIR_REPORT = r"""#@title Checkpoint repair report
def repair_report():
    if not REPAIR_LOG.exists():
        print("No checkpoint repairs in this run folder.")
        return None
    log = pd.read_csv(REPAIR_LOG).drop_duplicates(["model", "seed_idx"], keep="last")
    rows = []
    for _, r in log.iterrows():
        tag, si = r["model"], int(r["seed_idx"])
        new = load_predictions(tag, "test", si)
        weights = ckpt_ok(CKPT_DIR / f"{tag}__s{si}_best.pt")
        if new is None:
            # Retraining did not finish (or the model failed to build). Put the old predictions
            # back so the model is not silently dropped from every table; the next session's
            # audit will try the repair again.
            back = 0
            for f in Path(r["stale_dir"]).glob(f"{tag}__s{si}__*.npz"):
                if not (PRED_DIR / f.name).exists():
                    shutil.copy(f, PRED_DIR / f.name)
                    back += 1
            status = f"NOT retrained: old predictions restored ({back} files), weights missing"
            new_auc = float("nan")
        else:
            y = new["label"].astype(int)
            new_auc = (float(roc_auc_score(y, new["prob"])) if len(np.unique(y)) > 1
                       else float("nan"))
            status = ("retrained" if weights else
                      "retrained, but the new checkpoint is NOT readable (Drive full?)")
        rows.append({**r.to_dict(), "new_test_auc": new_auc,
                     "auc_change": new_auc - r["old_test_auc"], "status": status})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "checkpoint_repair_report.csv", index=False)
    print(out[["model", "seed_idx", "old_test_auc", "new_test_auc", "auc_change", "status"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nReport the retraining in Methods (DEVIATIONS.md #6). A change of a few thousandths")
    print("is run-to-run noise from non-deterministic GPU kernels; config and seed are unchanged.")
    return out


repair_table = repair_report()
"""

# ======================================================================================
# Section 21: Experiment D
# ======================================================================================

MD_EXPD = r"""## 21. Experiment D: measured label quality (pre-registered)

Experiment C showed how much label noise *could* explain the drop. Experiment D measures how much
noise the NIH labels *have*, against radiologist reference standards, and tests whether that
measured amount predicts the drop. The predictions and refutation criteria were fixed in
`DEVIATIONS.md` #4 before any reference label was read. This section only computes them.

| Reference | Readers | Positive | Access |
|---|---|---|---|
| **R1**, RSNA/STR (Shih et al., *Radiol Artif Intell* 2019) | board-certified radiologists, adjudicated | "Lung Opacity" | public; downloaded below |
| **R2**, Google (Majkowska et al., *Radiology* 2020) | 3 radiologists, adjudicated | airspace opacity | Google Form; optional |

**Why this is a stronger test than A-C.** The RSNA images *are* NIH images. For every NIH image
that RSNA re-read, one model score can be evaluated twice: against the NLP-mined NIH label and
against the radiologist label. Image, scanner, patient and model are identical; only the label
differs. The AUC gap on identical images is the label component of the drop, measured rather
than simulated.

**The identity behind Experiment C.** Under class-conditional label noise that does not depend
on the model's score (Menon et al., ICML 2015),
`AUC_noisy - 0.5 = (AUC_ref - 0.5) x M`, with `M = PPV + NPV - 1` (markedness) of the noisy label
against the reference. Experiment C simulates exactly this curve. D-P2 tests whether real NIH
label errors behave like that. A ratio of observed to predicted gap near 1 means they do. A ratio
well below 1 means the errors fall on images that models score in between: the noise is
instance-dependent, and the simple correction overstates the damage.

| ID | Pre-registered prediction | Refuted if |
|---|---|---|
| D-P1 | markedness of NIH labels vs R1 in [0.45, 0.70] | `<= 0.35` or `>= 0.80` |
| D-P2 | AUC vs R1 > AUC vs NIH on identical images for >= 90% of model-seeds; observed/predicted gap ratio in [0.75, 1.33] | gap <= 0 for > 20%, or ratio < 0.5 or > 2 |
| D-P3 | RSNA direction: NIH-full AUC predicted from in-domain AUC and measured `M` within 0.05 | median error > 0.05 |
| D-P4 | label share of the drop >= 0.60 in the RSNA direction, and larger than in the Kermany direction | either fails |
| D-P5 | PPV of NIH "Pneumonia" vs R2 airspace opacity <= 0.80 | Wilson CI lower bound > 0.80 |

**Disclosed before the run** (DEVIATIONS.md #7): the label-level D-P1 value on all mapped NIH
images was computed while validating this code. It came out at markedness 0.374, outside the
predicted interval. The value reported against D-P1 is the one computed below on the evaluation
arm.

**To add R2 (optional).** Request the labels through the Google Form linked from Google Cloud's
"NIH Chest X-ray dataset" documentation page. Then copy `test_labels.csv` and
`validation_labels.csv` from its `four_findings_expert_labels/` folder into
`MyDrive/PneuCodeIV/reference_labels/four_findings_expert_labels/`. Without them, D-P5 is
reported as not evaluated.
"""

CODE_HELPERS = r"""#@title Shared helpers for Sections 21-24 (model names, families, colours, writers)
_BASE_INFO = {f"baseline_{d.replace('/', '').replace('-', '_')}": (d, ft) for d, _, ft in BASELINES}
_BASE_INFO["baseline_Rad_DINO"] = ("Rad-DINO", False)
_VARIANT_NAMES = {"wsfnet_full": "WSF-Net (full)", "faa_uniform": "WSF-Net, uniform FAA",
                  "concat_no_faa": "WSF-Net, concat (no FAA)",
                  "spatial_only": "Spatial branch only", "wavelet_only": "Wavelet branch only"}
FAMILY_COLOURS = {"WSF-Net ablation ladder": "#DC2626",
                  "Fine-tuned CNN": "#2563EB",
                  "Frozen ImageNet encoder + linear probe": "#059669",
                  "Frozen CXR foundation model + linear probe": "#D97706"}
EXT_NAMES = {"nih": "NIH 5% sample (NLP labels)", "nihfull": "NIH full (NLP labels)",
             "nihexpert": "NIH, radiologist-boxed positives", "nihnlponly": "NIH, NLP-only positives",
             "rsna": "RSNA (radiologist labels)", "kermany": "Kermany (pediatric)"}


def pretty(tag):
    if tag in _VARIANT_NAMES:
        return _VARIANT_NAMES[tag]
    return _BASE_INFO.get(tag, (tag.replace("baseline_", ""), None))[0]


def family(tag):
    if tag in _VARIANT_NAMES:
        return "WSF-Net ablation ladder"
    if tag == "baseline_Rad_DINO":
        return "Frozen CXR foundation model + linear probe"
    return ("Fine-tuned CNN" if _BASE_INFO.get(tag, (None, True))[1]
            else "Frozen ImageNet encoder + linear probe")


def colour(tag):
    return FAMILY_COLOURS[family(tag)]


def save_figure(fig, name):
    '''PNG for the notebook and manuscript drafts, PDF (vector) for the journal.'''
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    try:
        fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    except Exception as e:
        print(f"  (PDF not written for {name}: {type(e).__name__})")


def auc_rank(y, s):
    '''Mann-Whitney AUC; fast enough for thousands of bootstrap resamples.'''
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = sps.rankdata(np.asarray(s, float))
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def seed_aucs(tag, split):
    '''{seed_idx: AUC} for every replicate of `tag` on `split`.'''
    return {r["seed_idx"]: auc_rank(r["label"], r["prob"]) for r in load_all_seeds(tag, split)
            if len(np.unique(r["label"])) > 1}


def pm(m, s, k=4):
    if m != m:
        return "n/a"
    return f"{m:.{k}f} ± {s:.{k}f}" if s == s else f"{m:.{k}f}"


def ci(m, lo, hi, k=3):
    return "n/a" if m != m else f"{m:.{k}f} [{lo:.{k}f}, {hi:.{k}f}]"
"""

CODE_REFLABELS = r"""#@title D. Reference labels: RSNA/STR adjudication (R1) and Google's (R2, optional)
RSNA_REF_BASE = "https://s3.amazonaws.com/east1.public.rsna.org/AI/2018"
RSNA_REF_FILES = {"mapping": "pneumonia-challenge-dataset-mappings_2018.json",
                  "annotations": "pneumonia-challenge-annotations-adjudicated-kaggle_2018.json"}
REF_DIR = CACHE_DIR / "reference_labels"
R1_TABLE = REF_DIR / "r1_rsna_reference_for_nih.csv"
GOOGLE_REF_DIR = DRIVE_ROOT / "reference_labels" / "four_findings_expert_labels"


def build_r1():
    '''One row per NIH image in the RSNA challenge: NIH file, RSNA image id, final class.

    The mapping file links each RSNA image to its NIH file name. The md.ai export holds every
    individual annotation; its "Calculated" label group is the final adjudicated class.
    Images without a final class keep rsna_class = NaN (they still give the patient link).'''
    if R1_TABLE.exists():
        # As text: read_csv would turn the zero-padded NIH patient id "00000001" into 1, and
        # the patient-disjoint comparison against "Image Index"[:8] would then never match.
        t = pd.read_csv(R1_TABLE, dtype={"Image Index": str, "rsna_id": str, "nih_patient": str})
        print(f"R1 (cached): {int(t['rsna_class'].notna().sum())} NIH images with an RSNA/STR "
              "adjudicated class")
        return t
    REF_DIR.mkdir(parents=True, exist_ok=True)
    got = {}
    for key, name in RSNA_REF_FILES.items():
        dest = REF_DIR / name
        if not (dest.exists() and dest.stat().st_size > 0):
            print(f"Downloading {name} ...")
            if not http_download(f"{RSNA_REF_BASE}/{name}", dest, quiet=True):
                print(f"Could not download {name}. Experiment D cannot run (reported, not hidden).")
                return None
        got[key] = dest
    try:
        mapping = pd.DataFrame(json.loads(got["mapping"].read_text(encoding="utf-8")))
        export = json.loads(got["annotations"].read_text(encoding="utf-8"))
        need = {"img_id", "subset_img_id", "SOPInstanceUID"}
        if not need <= set(mapping.columns):
            raise ValueError(f"mapping file lacks {sorted(need - set(mapping.columns))}")
        calc = [g for g in export["labelGroups"]
                if str(g.get("name", "")).strip() == "Calculated"]
        if not calc:
            raise ValueError("no 'Calculated' label group in the annotation export")
        names = {lab["id"]: str(lab["name"]).strip() for lab in calc[0]["labels"]}
        classes = {}
        for ds in export.get("datasets", []):
            for a in ds.get("annotations", []):
                if a.get("labelId") in names:
                    classes.setdefault(a.get("SOPInstanceUID"), set()).add(names[a["labelId"]])
    except Exception as e:
        print(f"Reference files unreadable ({type(e).__name__}: {e}). Experiment D cannot run.")
        return None

    def final(uid):
        c = classes.get(uid)
        if not c:
            return None
        return "Lung Opacity" if "Lung Opacity" in c else sorted(c)[0]

    t = pd.DataFrame({"Image Index": mapping["img_id"].astype(str),
                      "rsna_id": mapping["subset_img_id"].astype(str),
                      "rsna_class": mapping["SOPInstanceUID"].map(final)})
    t["nih_patient"] = t["Image Index"].str[:8]
    t["r1_opacity"] = np.where(t["rsna_class"].isna(), np.nan,
                               (t["rsna_class"] == "Lung Opacity").astype(float))
    t.to_csv(R1_TABLE, index=False)
    print(f"R1: {len(t)} RSNA images mapped to NIH files; "
          f"{int(t['rsna_class'].notna().sum())} carry a final adjudicated class:")
    print("   " + str(t["rsna_class"].value_counts().to_dict()))
    return t


def load_r2():
    '''Google's adjudicated airspace-opacity labels, if they were placed on Drive.'''
    files = [GOOGLE_REF_DIR / "test_labels.csv", GOOGLE_REF_DIR / "validation_labels.csv"]
    found = [f for f in files if f.exists()]
    if not found:
        print(f"R2 not provided (looked in {GOOGLE_REF_DIR}). D-P5 will be reported as not "
              "evaluated; the markdown above says how to add it.")
        return None
    frames = []
    for f in found:
        try:
            d = pd.read_csv(f)
        except Exception as e:
            print(f"  {f.name}: unreadable ({type(e).__name__}); ignored")
            continue
        d.columns = [str(c).strip() for c in d.columns]
        op = next((c for c in d.columns if "opacity" in c.lower()), None)
        im = next((c for c in d.columns
                   if c.lower().replace("_", " ") in ("image index", "image id")), d.columns[0])
        if op is None:
            print(f"  {f.name}: no airspace-opacity column; ignored. Its columns are: "
                  f"{list(d.columns)[:20]}")
            continue
        v = d[op].astype(str).str.strip().str.upper().map({"YES": 1, "NO": 0})
        frames.append(pd.DataFrame({"Image Index": d[im].astype(str), "r2_opacity": v,
                                    "r2_split": f.stem}))
    if not frames:
        return None
    g = pd.concat(frames, ignore_index=True).dropna(subset=["r2_opacity"])
    g = g.drop_duplicates("Image Index").reset_index(drop=True)
    g["r2_opacity"] = g["r2_opacity"].astype(int)
    print(f"R2: {len(g)} NIH images with an adjudicated airspace-opacity label "
          f"({int(g['r2_opacity'].sum())} present)")
    return g


R1_ALL = build_r1()
R1 = None if R1_ALL is None else R1_ALL.dropna(subset=["rsna_class"]).reset_index(drop=True)
R2 = load_r2()
"""

CODE_EXPD_AGREEMENT = r"""#@title D-P1 and D-P5: how often do the NIH labels agree with radiologists?
EXPD_MIN_PER_CLASS = 5 if SMOKE_TEST else 30     # pre-registered minimum (DEVIATIONS.md #4)
EXPD_BOOT = 200 if SMOKE_TEST else 2000
DP_CRIT = {"P1": (0.45, 0.70, 0.35, 0.80), "P2_frac": 0.90, "P2_ratio": (0.75, 1.33, 0.5, 2.0),
           "P3_err": 0.05, "P4_share": 0.60, "P5_ppv": 0.80}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def agreement(y, ref, n_boot=None, seed=None):
    '''PPV, NPV and markedness of label `y` against reference `ref`, with 95% intervals.

    Markedness = PPV + NPV - 1 = P(ref+ | y+) - P(ref+ | y-); its interval is an image-level
    bootstrap stratified by the NIH label.'''
    y, ref = np.asarray(y).astype(int), np.asarray(ref).astype(int)
    pos, neg = ref[y == 1], ref[y == 0]
    ppv, ppv_lo, ppv_hi = wilson(int(pos.sum()), len(pos))
    npv, npv_lo, npv_hi = wilson(int((neg == 0).sum()), len(neg))
    rng = np.random.default_rng(CFG.seed if seed is None else seed)
    if len(pos) and len(neg):
        boots = [rng.choice(pos, len(pos)).mean() - rng.choice(neg, len(neg)).mean()
                 for _ in range(n_boot or EXPD_BOOT)]
        mlo, mhi = np.percentile(boots, [2.5, 97.5])
    else:
        mlo = mhi = float("nan")
    return {"n_nih_pos": int(len(pos)), "n_nih_neg": int(len(neg)),
            "ppv": ppv, "ppv_lo": ppv_lo, "ppv_hi": ppv_hi,
            "npv": npv, "npv_lo": npv_lo, "npv_hi": npv_hi,
            "markedness": ppv + npv - 1, "markedness_lo": float(mlo),
            "markedness_hi": float(mhi)}


def _rsna_pool_ids():
    '''RSNA image ids this direction trained on or selected checkpoints with (train + val).'''
    if "dataset" not in index.columns:
        return set()
    r = index[(index["dataset"] == "rsna") & index["split"].isin(["train", "val"])]
    return set(r["patient_id"].astype(str))


def label_agreement():
    out = {"available": False}
    if R1 is None:
        print("Experiment D not run: the R1 reference labels are unavailable.")
        return out
    pool_ids = _rsna_pool_ids()
    pool_patients = set(R1_ALL.loc[R1_ALL["rsna_id"].isin(pool_ids), "nih_patient"])
    rows = []

    def add(population, ref_name, y, ref, role):
        if len(y) == 0:
            return None
        a = agreement(y, ref)
        rows.append({"direction": TRAIN_SOURCE, "reference": ref_name, "population": population,
                     "role": role, **a})
        return a

    if NIH_EVAL is not None:
        ev = NIH_EVAL[["Image Index", "label"]].reset_index(drop=True).copy()
        ev["_pos"] = np.arange(len(ev))
        ev = ev.merge(R1[["Image Index", "rsna_id", "rsna_class", "r1_opacity"]],
                      on="Image Index", how="left").sort_values("_pos").reset_index(drop=True)
        ev["in_train_pool"] = ev["rsna_id"].isin(pool_ids)
        ev["patient_in_pool"] = ev["Image Index"].str[:8].isin(pool_patients)
        cov = (ev["rsna_class"].notna() & ~ev["in_train_pool"]).to_numpy()
        n_pool = int((ev["rsna_class"].notna() & ev["in_train_pool"]).sum())
        print(f"NIH-full arm: {len(ev)} images; {int(ev['rsna_class'].notna().sum())} re-read by "
              f"RSNA/STR; {n_pool} excluded because their RSNA copy is in this direction's "
              f"train/val pool; {int(cov.sum())} covered.")
        n_shared = int((cov & ev["patient_in_pool"].to_numpy()).sum())
        print(f"  {n_shared} covered images belong to a real patient with another image in that "
              "pool; the patient-disjoint sensitivity analyses leave them out.")
        d = ev[cov]
        a1 = add("NIH-full arm, covered (PRIMARY)", "R1 RSNA/STR: Lung Opacity",
                 d["label"], d["r1_opacity"], "pre-registered (D-P1)")
        add("NIH-full arm, covered", "R1 RSNA/STR: any abnormality (Opacity or Not Normal)",
            d["label"], (d["rsna_class"] != "Normal").astype(int), "exploratory")
        xt = pd.crosstab(d["label"].map({1: "NIH Pneumonia", 0: "NIH No Finding"}),
                         d["rsna_class"], margins=True, margins_name="total")
        xt.to_csv(RESULTS_DIR / "expD_crosstab_r1.csv")
        print("\nNIH label x RSNA/STR adjudicated class (covered images):")
        print(xt.to_string())
        if R2 is not None:
            e2 = ev.merge(R2[["Image Index", "r2_opacity"]], on="Image Index", how="left")
            d2 = e2[e2["r2_opacity"].notna()]
            add("NIH-full arm, covered by R2", "R2 Google: airspace opacity",
                d2["label"], d2["r2_opacity"], "pre-registered (D-P5)")
        out.update({"available": a1 is not None, "eval": ev, "covered": cov,
                    "M1": a1["markedness"] if a1 else float("nan"), "P1": a1,
                    "pool_patients": pool_patients})
    else:
        print("NIH-full arm unavailable: only the label-level context rows can be computed.")

    # Context: every mapped NIH image with an exact Pneumonia / No Finding label (no sampling,
    # no leakage removal). Reported next to the primary value, never instead of it.
    de_path = _get_csv(NIH_LABEL_FILE)
    if de_path is not None:
        de = pd.read_csv(de_path)
        de.columns = [c.strip() for c in de.columns]
        f = de["Finding Labels"].astype(str)
        de["label"] = np.where(f.str.contains("Pneumonia"), 1,
                               np.where(f.eq("No Finding"), 0, -1))
        ctx = de[de["label"] >= 0].merge(R1[["Image Index", "r1_opacity"]], on="Image Index")
        add("all mapped NIH images (context)", "R1 RSNA/STR: Lung Opacity",
            ctx["label"], ctx["r1_opacity"], "context")
        if R2 is not None:
            c2 = de[de["label"] >= 0].merge(R2[["Image Index", "r2_opacity"]], on="Image Index")
            add("all NIH images with R2 (context)", "R2 Google: airspace opacity",
                c2["label"], c2["r2_opacity"], "context")

    tab = pd.DataFrame(rows)
    if len(tab):
        tab.to_csv(RESULTS_DIR / "expD_label_agreement.csv", index=False)
        print("\nAgreement of the NIH label with each radiologist reference:")
        for _, r in tab.iterrows():
            print(f"  [{r['role']}] {r['reference']} | {r['population']}")
            print(f"      PPV {ci(r['ppv'], r['ppv_lo'], r['ppv_hi'])} (n={r['n_nih_pos']})   "
                  f"NPV {ci(r['npv'], r['npv_lo'], r['npv_hi'])} (n={r['n_nih_neg']})   "
                  f"markedness {ci(r['markedness'], r['markedness_lo'], r['markedness_hi'])}")
    out["table"] = tab
    return out


EXPD = label_agreement()
"""

CODE_EXPD_SAMEIMAGE = r"""#@title D-P2 and D-P3: same images, same model, two labels
def _aligned_full(tag, si):
    '''ext_nihfull predictions of one model-seed in NIH_EVAL order, or None.'''
    full = load_predictions(tag, "ext_nihfull", si)
    if full is None or len(full["label"]) != len(NIH_EVAL):
        return None
    if not np.array_equal(full["label"].astype(int), NIH_EVAL["label"].to_numpy().astype(int)):
        return None
    return full["prob"]


def same_image_test():
    if not EXPD.get("available") or NIH_EVAL is None or "nihfull" not in NIH_ARMS:
        print("D-P2/D-P3 not evaluated: they need the NIH-full arm and R1.")
        return None
    ev, cov, M = EXPD["eval"], EXPD["covered"], EXPD["M1"]
    d = ev[cov]
    y_nih = d["label"].to_numpy().astype(int)
    y_ref = d["r1_opacity"].to_numpy().astype(int)
    smallest = min(int(y_ref.sum()), int((y_ref == 0).sum()),
                   int(y_nih.sum()), int((y_nih == 0).sum()))
    if smallest < EXPD_MIN_PER_CLASS:
        print(f"D-P2 under-powered: smallest class has {smallest} images "
              f"(pre-registered minimum {EXPD_MIN_PER_CLASS}). Reported as not evaluated.")
        EXPD["underpowered"] = True
        return None
    pdj = ~d["patient_in_pool"].to_numpy()                 # patient-disjoint (DEVIATIONS #8)
    nn = (d["rsna_class"] != "No Lung Opacity / Not Normal").to_numpy()
    arm_pdj = ~ev["patient_in_pool"].to_numpy()
    y_arm = NIH_EVAL["label"].to_numpy().astype(int)
    rng = np.random.default_rng(CFG.seed)
    boot = [rng.integers(0, len(y_nih), len(y_nih)) for _ in range(EXPD_BOOT)]
    cls = d["label"].map({1: "NIH+", 0: "NIH-"}) + " / " + d["rsna_class"]

    per_seed, per_model, by_class = [], [], []
    for tag in model_tags("test"):
        a_in = seed_aucs(tag, "test")
        probs = []
        for si, ain in a_in.items():
            pf = _aligned_full(tag, si)
            if pf is None:
                continue
            p = pf[cov]
            a_nih, a_ref = auc_rank(y_nih, p), auc_rank(y_ref, p)
            pred_gap = (a_ref - 0.5) * (1 - M)
            gap = a_ref - a_nih
            a_arm = auc_rank(y_arm, pf)
            per_seed.append({
                "direction": TRAIN_SOURCE, "model": tag, "seed_idx": si,
                "auc_in_domain": ain, "auc_nihfull_arm": a_arm,
                "auc_nihfull_arm_patient_disjoint": auc_rank(y_arm[arm_pdj], pf[arm_pdj]),
                "auc_nih_label": a_nih, "auc_r1_label": a_ref, "gap": gap,
                "pred_gap_closed_form": pred_gap,
                "ratio_obs_pred": gap / pred_gap if pred_gap > 0 else float("nan"),
                "label_share": gap / (ain - a_nih) if ain - a_nih > 0 else float("nan"),
                "gap_patient_disjoint": (auc_rank(y_ref[pdj], p[pdj])
                                         - auc_rank(y_nih[pdj], p[pdj])),
                "gap_excl_not_normal": auc_rank(y_ref[nn], p[nn]) - auc_rank(y_nih[nn], p[nn]),
                "pred_nihfull_auc": 0.5 + (ain - 0.5) * M})
            probs.append(p)
        if not probs:
            continue
        pm_ = np.mean(probs, 0)                     # seed-averaged score for the bootstrap CI
        g = [auc_rank(y_ref[b], pm_[b]) - auc_rank(y_nih[b], pm_[b]) for b in boot]
        s = pd.DataFrame([r for r in per_seed if r["model"] == tag])
        row = {"direction": TRAIN_SOURCE, "model": tag, "family": family(tag),
               "n_seeds": len(s)}
        for c in s.columns:
            if c not in ("direction", "model", "seed_idx"):
                row[c] = float(s[c].mean())
                row[c + "_sd"] = float(s[c].std(ddof=1)) if len(s) > 1 else float("nan")
        row["gap_ci_lo"], row["gap_ci_hi"] = (float(v) for v in np.nanpercentile(g, [2.5, 97.5]))
        per_model.append(row)
        for k, grp in pd.Series(pm_).groupby(cls.to_numpy()):
            by_class.append({"direction": TRAIN_SOURCE, "model": tag, "cell": k,
                             "n": len(grp), "mean_score": float(grp.mean()),
                             "median_score": float(grp.median())})

    if not per_model:
        print("No model has aligned NIH-full predictions; run Section 20 first.")
        return None
    ps, pmod = pd.DataFrame(per_seed), pd.DataFrame(per_model)
    bc = pd.DataFrame(by_class)
    ps.to_csv(RESULTS_DIR / "expD_same_image_per_seed.csv", index=False)
    pmod = pmod.sort_values("auc_r1_label", ascending=False).reset_index(drop=True)
    pmod.to_csv(RESULTS_DIR / "expD_same_image.csv", index=False)
    bc.to_csv(RESULTS_DIR / "expD_score_by_class.csv", index=False)

    print(f"Covered images: {len(d)}  (NIH Pneumonia {int(y_nih.sum())}, "
          f"R1 Lung Opacity {int(y_ref.sum())});  measured markedness M = {M:.3f}\n")
    show = pmod[["model", "auc_in_domain", "auc_nih_label", "auc_r1_label", "gap",
                 "gap_ci_lo", "gap_ci_hi", "pred_gap_closed_form", "ratio_obs_pred",
                 "label_share"]].copy()
    show["model"] = show["model"].map(pretty)
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nModel-seeds with AUC(R1) > AUC(NIH) on identical images: "
          f"{int((ps['gap'] > 0).sum())}/{len(ps)}")
    print(f"Median observed/predicted gap ratio: {ps['ratio_obs_pred'].median():.3f}")

    # Instance dependence: under the class-conditional model, NIH-positive images that
    # radiologists call negative should score like other radiologist negatives.
    wide = bc.pivot_table(index="model", columns="cell", values="mean_score")
    a_, b_ = "NIH+ / No Lung Opacity / Not Normal", "NIH- / No Lung Opacity / Not Normal"
    if a_ in wide and b_ in wide:
        dd = (wide[a_] - wide[b_]).dropna()
        print(f"\nMean score, NIH+ vs NIH- among radiologist 'Not Normal' images: higher for "
              f"NIH+ in {int((dd > 0).sum())}/{len(dd)} models (median diff {dd.median():+.3f}).")
        print("Positive values mean the NLP false positives are not random negatives: the")
        print("models see something in them, and the class-conditional formula overstates the gap.")
    EXPD["same_image"], EXPD["same_image_seed"], EXPD["by_class"] = pmod, ps, bc
    return pmod


same_image_table = same_image_test()
"""

CODE_EXPD_AUDITS = r"""#@title D (exploratory). Pixel identity of RSNA/NIH pairs; RSNA real-patient leakage audit
def pixel_identity(n_max=200):
    '''Are RSNA and NIH copies the same pixels? Supports "zero image shift" in the paper.'''
    if R1_ALL is None or not NIHFULL_IMG.exists() or not RSNA_PNG_DIR.exists():
        print("Pixel-identity check skipped (needs R1 and both image sets on disk).")
        return None
    have_nih = {q.name for q in NIHFULL_IMG.glob("*.png")}
    have_rsna = {q.stem for q in RSNA_PNG_DIR.glob("*.png")}
    pairs = R1_ALL[R1_ALL["Image Index"].isin(have_nih) & R1_ALL["rsna_id"].isin(have_rsna)]
    if pairs.empty:
        print("Pixel-identity check: no RSNA/NIH pair has both files on disk.")
        return None
    pairs = pairs.sample(min(n_max, len(pairs)), random_state=CFG.seed)
    rows = []
    for _, r in pairs.iterrows():
        try:
            ia = Image.open(NIHFULL_IMG / r["Image Index"]).convert("L")
            ib = Image.open(RSNA_PNG_DIR / f"{r['rsna_id']}.png").convert("L")
            a = np.asarray(ia.resize((256, 256)), float).ravel()
            b = np.asarray(ib.resize((256, 256)), float).ravel()
            rows.append({"nih": r["Image Index"], "rsna_id": r["rsna_id"],
                         "pearson_r": float(np.corrcoef(a, b)[0, 1]),
                         "phash_hamming": int(imagehash.phash(ia) - imagehash.phash(ib))})
        except Exception:
            continue
    t = pd.DataFrame(rows)
    if t.empty:
        return None
    t.to_csv(RESULTS_DIR / "expD_pixel_identity.csv", index=False)
    print(f"Pixel identity over {len(t)} random RSNA/NIH pairs: median Pearson r "
          f"{t['pearson_r'].median():.4f} (min {t['pearson_r'].min():.4f}); "
          f"{100 * (t['pearson_r'] > 0.99).mean():.1f}% above 0.99; median pHash distance "
          f"{t['phash_hamming'].median():.0f}.")
    return t


def rsna_patient_audit():
    '''RSNA's patientId is per image. How many test images share a REAL patient with train/val?'''
    if TRAIN_SOURCE != "rsna":
        print("Real-patient audit applies to the RSNA direction only.")
        return None
    if R1_ALL is None:
        print("Real-patient audit skipped (mapping unavailable).")
        return None
    to_pat = dict(zip(R1_ALL["rsna_id"], R1_ALL["nih_patient"]))
    rs = index[index["dataset"] == "rsna"].copy()
    rs["nih_patient"] = rs["patient_id"].astype(str).map(to_pat)
    trv = set(rs.loc[rs["split"].isin(["train", "val"]), "nih_patient"].dropna())
    te = test_df.reset_index(drop=True)
    te_pat = te["patient_id"].astype(str).map(to_pat)
    shared = te_pat.isin(trv).to_numpy()
    print(f"RSNA test images: {len(te)}; mapped to an NIH patient: {int(te_pat.notna().sum())}; "
          f"sharing a real patient with train/val: {int(shared.sum())} "
          f"({100 * shared.mean():.1f}%).")
    y_te = te["label"].to_numpy().astype(int)
    rows = []
    for tag in model_tags("test"):
        a_all, a_dis = [], []
        for r in load_all_seeds(tag, "test"):
            if len(r["label"]) != len(te) or not np.array_equal(r["label"].astype(int), y_te):
                continue
            a_all.append(auc_rank(r["label"], r["prob"]))
            a_dis.append(auc_rank(r["label"][~shared], r["prob"][~shared]))
        if a_all:
            rows.append({"model": tag, "n_test": len(te), "n_shared_patient": int(shared.sum()),
                         "auc_all_test": float(np.mean(a_all)),
                         "auc_patient_disjoint_test": float(np.mean(a_dis)),
                         "difference": float(np.mean(a_all) - np.mean(a_dis))})
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(RESULTS_DIR / "rsna_true_patient_audit.csv", index=False)
        print(t.assign(model=t["model"].map(pretty))
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\nLargest optimism from shared patients: {t['difference'].max():+.4f} AUC. "
              "Report the patient-disjoint column as the RSNA in-domain result's sensitivity check.")
    return t


pixel_table = pixel_identity()
patient_audit = rsna_patient_audit()
"""

CODE_EXPD_VERDICTS = r"""#@title D. Pre-registered verdicts and Figures 26-28
def _verdict_interval(v, lo, hi, rlo, rhi):
    if v != v:
        return "NOT EVALUATED"
    if lo <= v <= hi:
        return "CONFIRMED"
    if v <= rlo or v >= rhi:
        return "REFUTED"
    return "NOT CONFIRMED (outside the predicted interval; refutation threshold not crossed)"


def expd_verdicts():
    rows = []

    def add(pid, prediction, observed, verdict, note=""):
        rows.append({"direction": TRAIN_SOURCE, "id": pid, "prediction": prediction,
                     "observed": observed, "verdict": verdict, "note": note})

    lo, hi, rlo, rhi = DP_CRIT["P1"]
    p1 = EXPD.get("P1")
    if p1:
        add("D-P1", f"markedness vs R1 in [{lo}, {hi}]",
            f"{ci(p1['markedness'], p1['markedness_lo'], p1['markedness_hi'])} "
            f"(PPV {p1['ppv']:.3f}, NPV {p1['npv']:.3f}, "
            f"n={p1['n_nih_pos']}+{p1['n_nih_neg']})",
            _verdict_interval(p1["markedness"], lo, hi, rlo, rhi))
    else:
        add("D-P1", f"markedness vs R1 in [{lo}, {hi}]", "n/a", "NOT EVALUATED",
            "R1 or the NIH-full arm unavailable")

    ps = EXPD.get("same_image_seed")
    flo, fhi, frlo, frhi = DP_CRIT["P2_ratio"]
    if ps is not None and len(ps):
        frac = float((ps["gap"] > 0).mean())
        ratio = float(ps["ratio_obs_pred"].median())
        if frac >= DP_CRIT["P2_frac"] and flo <= ratio <= fhi:
            v = "CONFIRMED"
        elif (1 - frac) > 0.20 or ratio < frlo or ratio > frhi:
            v = "REFUTED"
        else:
            v = "NOT CONFIRMED (inconclusive zone)"
        add("D-P2", f"gap > 0 for >= 90% of model-seeds and median ratio in [{flo}, {fhi}]",
            f"gap > 0 in {int((ps['gap'] > 0).sum())}/{len(ps)} model-seeds; "
            f"median gap {ps['gap'].median():.4f}; median ratio {ratio:.3f}", v)
    else:
        add("D-P2", "same-image gap", "n/a", "NOT EVALUATED",
            "under-powered or arm unavailable" if EXPD.get("underpowered") else
            "arm or R1 unavailable")

    if ps is not None and len(ps):
        pm_ = ps.groupby("model")[["auc_nihfull_arm", "pred_nihfull_auc", "label_share"]].mean()
        err = (pm_["pred_nihfull_auc"] - pm_["auc_nihfull_arm"]).abs()
        obs = (f"median |predicted - observed| NIH-full AUC = {err.median():.4f} "
               f"(predicted median {pm_['pred_nihfull_auc'].median():.4f}, observed median "
               f"{pm_['auc_nihfull_arm'].median():.4f})")
        if TRAIN_SOURCE == "rsna":
            add("D-P3", f"median error <= {DP_CRIT['P3_err']}", obs,
                "CONFIRMED" if err.median() <= DP_CRIT["P3_err"] else "REFUTED")
        else:
            add("D-P3", "pre-registered for the RSNA direction only", obs,
                "EXPLORATORY ONLY", "pediatric->adult shift adds an image component here")
        add("D-P4 (input)", "median label share of the drop on covered images",
            f"{pm_['label_share'].median():.3f}", "EVALUATED IN THE CROSS-DIRECTION CELL")
    if R2 is None:
        add("D-P5", f"PPV vs R2 <= {DP_CRIT['P5_ppv']}", "n/a", "NOT EVALUATED",
            "R2 labels not provided")
    else:
        t = EXPD.get("table")
        r = t[t["role"].str.contains("D-P5")] if t is not None and len(t) else pd.DataFrame()
        if r.empty or r.iloc[0]["n_nih_pos"] == 0:
            add("D-P5", f"PPV vs R2 <= {DP_CRIT['P5_ppv']}", "no NIH positives in R2",
                "NOT EVALUATED")
        else:
            r = r.iloc[0]
            v = ("REFUTED" if r["ppv_lo"] > DP_CRIT["P5_ppv"] else
                 "CONFIRMED" if r["ppv"] <= DP_CRIT["P5_ppv"] else
                 "NOT CONFIRMED (inconclusive zone)")
            add("D-P5", f"PPV vs R2 <= {DP_CRIT['P5_ppv']}",
                f"PPV {ci(r['ppv'], r['ppv_lo'], r['ppv_hi'])} (n={int(r['n_nih_pos'])})", v)
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS_DIR / "expD_preregistered_verdicts.csv", index=False)
    print("PRE-REGISTERED VERDICTS (criteria fixed in DEVIATIONS.md #4; not editable here)\n")
    for _, r in t.iterrows():
        print(f"  {r['id']:<13} {r['verdict']}")
        print(f"      predicted: {r['prediction']}")
        print(f"      observed : {r['observed']}" + (f"   [{r['note']}]" if r["note"] else ""))
    return t


def figure_same_image():
    t = EXPD.get("same_image")
    ps = EXPD.get("same_image_seed")
    if t is None or ps is None:
        print("Figure 26 skipped (no same-image results).")
        return
    t = t.sort_values("auc_r1_label")
    fig, axes = plt.subplots(1, 2, figsize=(14, max(4.8, 0.36 * len(t) + 1.5)),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    yy = np.arange(len(t))
    for i, (_, r) in enumerate(t.iterrows()):
        ax.plot([r["auc_nih_label"], r["auc_r1_label"]], [i, i], color="#CBD5E1", lw=2, zorder=1)
    ax.scatter(t["auc_nih_label"], yy, color="#F97316", s=36, zorder=2,
               label="scored against NIH NLP label")
    ax.scatter(t["auc_r1_label"], yy, color="#1D4ED8", s=36, zorder=3,
               label="scored against RSNA/STR radiologist label")
    ax.set_yticks(yy)
    ax.set_yticklabels([pretty(m) for m in t["model"]], fontsize=8)
    ax.set_xlabel("AUC on the same NIH images (mean over seeds)")
    ax.set_title(f"Same images, same model: only the label differs\n"
                 f"(n = {int(EXPD['covered'].sum())} NIH images re-read by radiologists)",
                 fontsize=10)
    # Below the axes, like the right panel: inside, it covered the lowest-ranked model's points.
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False)
    ax.grid(axis="x", alpha=.3)

    ax = axes[1]
    for fam, g in ps.groupby(ps["model"].map(family)):
        ax.scatter(g["pred_gap_closed_form"], g["gap"], s=22, alpha=.85,
                   color=FAMILY_COLOURS[fam], label=fam)
    x, y = ps["pred_gap_closed_form"], ps["gap"]
    x0, x1 = min(0.0, x.min()), max(x.max(), 1e-3)
    y0, y1 = min(0.0, y.min()), max(y.max(), x1)
    px, py = .05 * (x1 - x0), .05 * (y1 - y0)
    xs = np.linspace(0, x1 + px, 50)
    ax.plot(xs, xs, "k--", lw=1, label="observed = predicted")
    lo_, hi_ = DP_CRIT["P2_ratio"][:2]
    ax.fill_between(xs, lo_ * xs, hi_ * xs, color="#94A3B8", alpha=.18,
                    label=f"pre-registered ratio band [{lo_}, {hi_}]")
    ax.axhline(0, color="#64748B", lw=.8, zorder=0)
    ax.set_xlim(x0 - px, x1 + px)
    ax.set_ylim(y0 - py, y1 + py)
    ax.set_xlabel("gap predicted by the class-conditional closed form, (AUC_R1 - 0.5)(1 - M)")
    ax.set_ylabel("observed gap, AUC_R1 - AUC_NIH")
    ax.set_title(f"Does the closed form predict the gap? (M = {EXPD['M1']:.3f})", fontsize=10)
    # Below the axes: wherever the points land, the legend cannot cover them.
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False)
    ax.grid(alpha=.3)
    plt.tight_layout()
    save_figure(fig, "fig26_same_image_label_test")
    plt.show()


def figure_score_by_class():
    bc = EXPD.get("by_class")
    if bc is None or bc.empty:
        print("Figure 27 skipped.")
        return
    order = ["NIH+ / Lung Opacity", "NIH+ / No Lung Opacity / Not Normal", "NIH+ / Normal",
             "NIH- / Lung Opacity", "NIH- / No Lung Opacity / Not Normal", "NIH- / Normal"]
    order = [c for c in order if c in set(bc["cell"])]
    wide = bc.pivot_table(index="model", columns="cell", values="mean_score")[order]
    wide = wide.loc[wide.mean(1).sort_values().index]
    n = bc.groupby("cell")["n"].first()
    fig, axes = plt.subplots(1, 2, figsize=(15, max(4.5, 0.32 * len(wide) + 1.8)),
                             gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    for m in wide.index:
        ax.plot(range(len(order)), wide.loc[m].to_numpy(), "-o", ms=3, lw=1, alpha=.8,
                color=colour(m))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{c.replace(' / ', chr(10))}\n(n={int(n.get(c, 0))})" for c in order],
                       fontsize=7)
    ax.set_ylabel("mean predicted probability of pneumonia")
    ax.set_title("Where do the disagreements score?\n(one line per model, coloured by family)",
                 fontsize=10)
    for fam in dict.fromkeys(family(m) for m in wide.index):
        ax.plot([], [], "-o", ms=3, lw=1, color=FAMILY_COLOURS[fam], label=fam)
    ax.legend(fontsize=7, loc="best", framealpha=.9)
    ax.grid(alpha=.3)
    ax = axes[1]
    ax.grid(False)                     # seaborn's global whitegrid would draw over the cells
    im = ax.imshow(wide.to_numpy(), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([c.replace(" / ", "\n") for c in order], fontsize=7)
    ax.set_yticks(range(len(wide)))
    ax.set_yticklabels([pretty(m) for m in wide.index], fontsize=7)
    for i in range(wide.shape[0]):
        for j in range(wide.shape[1]):
            v = wide.iat[i, j]
            if v == v:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if v < .55 else "black")
    fig.colorbar(im, ax=ax, fraction=.03)
    ax.set_title("Mean score by NIH label x radiologist class", fontsize=10)
    plt.tight_layout()
    save_figure(fig, "fig27_scores_by_reference_class")
    plt.show()


def figure_closed_form_prediction():
    t = EXPD.get("same_image")
    p1 = EXPD.get("P1")
    if t is None or not p1:
        print("Figure 28 skipped.")
        return
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    for fam, g in t.groupby("family"):
        ax.scatter(g["auc_in_domain"], g["auc_nihfull_arm"], s=40, color=FAMILY_COLOURS[fam],
                   label=fam, zorder=3)
    x0 = min(t["auc_in_domain"].min(), 0.9) - 0.02
    xs = np.linspace(x0, 1.0, 50)
    M, Mlo, Mhi = p1["markedness"], p1["markedness_lo"], p1["markedness_hi"]
    ax.plot(xs, 0.5 + (xs - 0.5) * M, color="#1D4ED8", lw=2,
            label=f"closed form with measured M = {M:.3f}")
    ax.fill_between(xs, 0.5 + (xs - 0.5) * Mlo, 0.5 + (xs - 0.5) * Mhi, color="#1D4ED8",
                    alpha=.15, label="95% CI of measured M")
    for v, ls in ((0.889, ":"), (0.66, "-."), (0.444, "--")):
        ax.plot(xs, 0.5 + (xs - 0.5) * v, ls, color="#6B7280", lw=1,
                label=f"if PPV = {v} (Wang et al.), NPV = 1")
    ax.plot(xs, xs, color="black", lw=.8, label="no drop")
    ax.set_xlabel("in-domain test AUC")
    ax.set_ylabel("NIH-full AUC against NIH labels")
    ax.set_title(f"Does measured label quality predict the external AUC?\n"
                 f"(training source: {TRAIN_SOURCE})", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=.3)
    plt.tight_layout()
    save_figure(fig, "fig28_closed_form_prediction")
    plt.show()


verdicts_d = expd_verdicts()
figure_same_image()
figure_score_by_class()
figure_closed_form_prediction()
"""

# ======================================================================================
# Section 22: closed form, architecture invariance, calibration
# ======================================================================================

MD_SUPPORT = r"""## 22. Closed form, architecture invariance, calibration

* **Closed form, all seeds.** Experiment C reported seed 0 with a Monte Carlo. Here every seed
  goes through the identity directly: the label markedness implied by each model's drop is
  `M_implied = (AUC_ext - 0.5) / (AUC_in - 0.5)`. Values below 0.5 cannot be produced by label
  noise with PPV >= 0.5 alone.
* **Architecture invariance.** If the drop on an external set is a property of that set's labels,
  every architecture should lose about the same amount there. If it reflects what each model
  learned, the spread across models should be wide. The spread (SD, range, max/min) is compared
  across external sets and label sources.
* **Drop decomposition (exploratory, post-hoc, DEVIATIONS.md #10).** After D-P4 was refuted,
  the NIH-full drop is split into image shift, spectrum, label and selection steps on the same
  scores. See the cell after temperature scaling.
* **Temperature scaling.** One scalar per model-seed, fitted on validation predictions only,
  applied to test and external predictions. AUC is unchanged by construction; ECE and Brier
  score are reported before and after.
"""

CODE_CLOSED_FORM = r"""#@title Closed form (all seeds) and architecture invariance of the external drop
def closed_form_table():
    arm = NIH_PRIMARY_ARM
    rows = []
    for tag in model_tags("test"):
        a_in = seed_aucs(tag, "test")
        a_ex = seed_aucs(tag, f"ext_{arm}")
        for si in sorted(set(a_in) & set(a_ex)):
            rows.append({"model": tag, "seed_idx": si, "auc_in": a_in[si], "auc_ext": a_ex[si],
                         "drop": a_in[si] - a_ex[si],
                         "implied_markedness": (a_ex[si] - 0.5) / (a_in[si] - 0.5)
                         if abs(a_in[si] - 0.5) > 1e-9 else float("nan")})
    if not rows:
        print("No model has both in-domain and NIH predictions.")
        return None
    s = pd.DataFrame(rows)
    s.to_csv(RESULTS_DIR / "closed_form_label_noise_per_seed.csv", index=False)
    g = s.groupby("model")
    t = pd.DataFrame({"n_seeds": g.size(), "auc_in": g["auc_in"].mean(),
                      "auc_ext": g["auc_ext"].mean(), "drop": g["drop"].mean(),
                      "drop_sd": g["drop"].std(ddof=1),
                      "implied_markedness": g["implied_markedness"].mean(),
                      "implied_markedness_sd": g["implied_markedness"].std(ddof=1)})
    dd = t["drop"].where(t["drop"].abs() > 1e-9)   # no drop, nothing to explain
    for v in (0.889, 0.66, 0.444):                 # Wang et al.'s Pneumonia precision values
        t[f"pct_drop_explained_ppv_{v}"] = 100 * (t["auc_in"] - 0.5) * (1 - v) / dd
    M = EXPD.get("M1", float("nan")) if isinstance(globals().get("EXPD"), dict) else float("nan")
    if M == M:
        t["pct_drop_explained_measured_M"] = 100 * (t["auc_in"] - 0.5) * (1 - M) / dd
    t = t.reset_index().sort_values("implied_markedness", ascending=False)
    t.insert(1, "family", t["model"].map(family))
    # Same rule as Section 13: a model near chance in-domain has no drop to explain, and the
    # ratio (AUC_ext - 0.5) / (AUC_in - 0.5) is meaningless for it.
    t["informative"] = t["auc_in"] >= 0.70
    t.to_csv(RESULTS_DIR / "closed_form_label_noise.csv", index=False)
    ti = t[t["informative"]]
    if ti.empty:
        print("No model reaches in-domain AUC 0.70; the closed form is not interpretable.")
        return t
    im = ti["implied_markedness"]
    inside = int(((im >= 0.444) & (im <= 0.889)).sum())
    print(f"External arm: {arm}. Implied label markedness, mean over seeds "
          f"({len(ti)} models with in-domain AUC >= 0.70):")
    print(f"  median {im.median():.3f}, range {im.min():.3f}-{im.max():.3f}, SD {im.std():.3f}; "
          f"inside Wang et al.'s 0.444-0.889: {inside}/{len(ti)} models")
    if M == M:
        pe = ti["pct_drop_explained_measured_M"]
        print(f"  share of the drop the closed form attributes to labels at the MEASURED "
              f"M = {M:.3f}: median {pe.median():.0f}% (range {pe.min():.0f}-{pe.max():.0f}%)")
        print("  (over 100% means the class-conditional model over-predicts the drop)")
    return t


def drop_spread():
    sets = [f"ext_{ds}" for ds in EXT_LOADERS] + [f"ext_{a}" for a in NIH_ARMS]
    rows = []
    for tag in model_tags("test"):
        a_in = seed_aucs(tag, "test")
        if not a_in:
            continue
        ain = float(np.mean(list(a_in.values())))
        for sp in dict.fromkeys(sets):
            a = seed_aucs(tag, sp)
            if a:
                ext = float(np.mean(list(a.values())))
                rows.append({"model": tag, "family": family(tag),
                             "external": sp.replace("ext_", ""), "auc_in": ain,
                             "auc_ext": ext, "auc_ext_sd": float(np.std(list(a.values()), ddof=1))
                             if len(a) > 1 else float("nan"), "drop": ain - ext})
    if not rows:
        print("No external predictions.")
        return None, None
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS_DIR / "external_drops_by_model.csv", index=False)
    inf = d[d["auc_in"] >= 0.70]                     # same rule as Section 13
    g = inf.groupby("external")["drop"]
    s = pd.DataFrame({"n_models": g.size(), "mean_drop": g.mean(), "sd_drop": g.std(ddof=1),
                      "min_drop": g.min(), "max_drop": g.max()})
    s["range"] = s["max_drop"] - s["min_drop"]
    # A ratio over a near-zero drop is noise, not information.
    s["max_over_min"] = np.where(s["min_drop"] > 0.01, s["max_drop"] / s["min_drop"], np.nan)
    s["cv"] = np.where(s["mean_drop"] > 0.01, s["sd_drop"] / s["mean_drop"], np.nan)
    s = s.reset_index()
    s.insert(1, "external_name", s["external"].map(lambda k: EXT_NAMES.get(k, k)))
    s.to_csv(RESULTS_DIR / "external_drop_spread.csv", index=False)
    print("\nSpread of the AUC drop across architectures (models with in-domain AUC >= 0.70):")
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nA narrow spread (small SD, max/min near 1) means every architecture loses about the")
    print("same: the drop is a property of the external set. A wide spread means it depends on")
    print("what each model learned.")
    return d, s


def figure_invariance(d, s):
    if d is None or d.empty:
        return
    informative = d["auc_in"] >= 0.70
    base = d[informative] if informative.any() else d
    ext_order = list(base.groupby("external")["drop"].mean().sort_values().index)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [2, 1]})
    ax = axes[0]
    rng = np.random.default_rng(0)
    for i, e in enumerate(ext_order):
        g = d[d["external"] == e]
        gi, gx = g[g["auc_in"] >= 0.70], g[g["auc_in"] < 0.70]
        ax.scatter(i + rng.uniform(-.18, .18, len(gi)), gi["drop"], s=26,
                   c=[colour(m) for m in gi["model"]], edgecolor="white", lw=.4, zorder=3)
        # Near-chance models are shown hollow and kept out of the median and the spread.
        ax.scatter(i + rng.uniform(-.18, .18, len(gx)), gx["drop"], s=22, facecolors="none",
                   edgecolors=[colour(m) for m in gx["model"]], lw=.9, zorder=2)
        if len(gi):
            ax.hlines(gi["drop"].median(), i - .3, i + .3, color="black", lw=1.5, zorder=4)
    ax.axhline(0, color="#64748B", lw=.8, zorder=1)
    ax.set_xticks(range(len(ext_order)))
    ax.set_xticklabels([EXT_NAMES.get(e, e).replace(" (", "\n(") for e in ext_order], fontsize=8)
    ax.set_ylabel("AUC drop from in-domain test (mean over seeds)")
    ax.set_title(f"External drop by architecture (training source: {TRAIN_SOURCE})", fontsize=10)
    for fam, c in FAMILY_COLOURS.items():
        ax.scatter([], [], color=c, label=fam)
    if (~informative).any():
        ax.scatter([], [], facecolors="none", edgecolors="#475569",
                   label="in-domain AUC < 0.70 (not in median or spread)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, frameon=False)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", alpha=.3)
    ax = axes[1]
    ss = (s.set_index("external").reindex(ext_order).dropna(subset=["sd_drop"])
          if s is not None and not s.empty else pd.DataFrame())
    if ss.empty:
        ax.axis("off")
        ax.text(.5, .5, "No external set has two or more models\nwith in-domain AUC >= 0.70: "
                "spread not computed.", ha="center", va="center", fontsize=9)
        plt.tight_layout()
        save_figure(fig, "fig29_architecture_invariance")
        plt.show()
        return
    ext_order = list(ss.index)
    ax.barh([EXT_NAMES.get(e, e) for e in ext_order], ss["sd_drop"], color="#475569")
    for i, (sd, mm) in enumerate(zip(ss["sd_drop"], ss["max_over_min"])):
        ax.text(sd, i, f"  SD {sd:.3f}" + (f", max/min {mm:.1f}x" if mm == mm else ""),
                va="center", fontsize=7)
    ax.set_xlabel("SD of the drop across architectures")
    ax.set_xlim(0, ss["sd_drop"].max() * 1.8 if ss["sd_drop"].max() == ss["sd_drop"].max() else 1)
    ax.set_title("Spread across architectures", fontsize=10)
    ax.tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    save_figure(fig, "fig29_architecture_invariance")
    plt.show()


closed_form = closed_form_table()
drops_by_model, drop_spread_table = drop_spread()
figure_invariance(drops_by_model, drop_spread_table)
"""

CODE_TEMPERATURE = r"""#@title Calibration: temperature scaling fitted on validation predictions only
from scipy.optimize import minimize_scalar


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_temperature(y, p):
    '''One scalar T minimising validation NLL. Softmax over two logits is sigmoid(z1 - z0), so
    dividing the logits by T is the same as dividing logit(p) by T.'''
    z, y = _logit(p), np.asarray(y).astype(float)

    def nll(t):
        q = np.clip(1 / (1 + np.exp(-z / t)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def apply_temperature(p, t):
    return 1 / (1 + np.exp(-_logit(p) / t))


def temperature_scaling():
    splits = ["test"] + [f"ext_{ds}" for ds in EXT_LOADERS]
    if NIH_PRIMARY_ARM == "nihfull":
        splits.append("ext_nihfull")
    rows = []
    for tag in model_tags("test"):
        for v in load_all_seeds(tag, "val"):
            if len(np.unique(v["label"])) < 2:
                continue
            T = fit_temperature(v["label"], v["prob"])
            for sp in splits:
                d = load_predictions(tag, sp, v["seed_idx"])
                if d is None or len(d["label"]) == 0:
                    continue
                y = d["label"].astype(int)
                q = apply_temperature(d["prob"], T)
                rows.append({"model": tag, "seed_idx": v["seed_idx"], "split": sp,
                             "temperature": T,
                             "ece_raw": expected_calibration_error(y, d["prob"]),
                             "ece_ts": expected_calibration_error(y, q),
                             "brier_raw": float(brier_score_loss(y, d["prob"])),
                             "brier_ts": float(brier_score_loss(y, q))})
    if not rows:
        print("No validation predictions found.")
        return None
    s = pd.DataFrame(rows)
    s.to_csv(RESULTS_DIR / "calibration_temperature_per_seed.csv", index=False)
    t = s.groupby(["model", "split"]).mean(numeric_only=True).drop(columns="seed_idx").reset_index()
    t.to_csv(RESULTS_DIR / "calibration_temperature.csv", index=False)
    show = t[t["split"] == "test"].sort_values("ece_ts")
    print("In-domain test calibration (mean over seeds):")
    print(show.assign(model=show["model"].map(pretty))
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    ext = t[t["split"] != "test"]
    if len(ext):
        print("\nExternal sets: median ECE before -> after (temperature fitted in-domain):")
        for sp, g in ext.groupby("split"):
            print(f"  {sp:<14} {g['ece_raw'].median():.4f} -> {g['ece_ts'].median():.4f}")
        print("Temperature fitted on in-domain validation data cannot fix miscalibration caused")
        print("by a prevalence or label shift; report the external ECE as is.")
    return t


def figure_temperature(tag=None):
    tag = tag or PROPOSED
    v, d = load_predictions(tag, "val", 0), load_predictions(tag, "test", 0)
    if v is None or d is None or len(np.unique(v["label"])) < 2:
        print("Figure 30 skipped.")
        return
    T = fit_temperature(v["label"], v["prob"])
    y = d["label"].astype(int)
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.plot([0, 1], [0, 1], "k--", lw=.9, label="perfect calibration")
    for p, lab, c in ((d["prob"], "before", "#F97316"),
                      (apply_temperature(d["prob"], T), f"after (T = {T:.2f})", "#1D4ED8")):
        frac, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mp, frac, "o-", color=c,
                label=f"{lab}: ECE {expected_calibration_error(y, p):.4f}")
    ax.set_xlabel("mean predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title(f"{pretty(tag)}, seed 0, in-domain test\n(temperature fitted on validation only)",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    plt.tight_layout()
    save_figure(fig, "fig30_temperature_scaling")
    plt.show()


calibration_ts = temperature_scaling()
figure_temperature()
"""

# ======================================================================================
# Section 24: manuscript tables and figures
# ======================================================================================

MD_PAPER = r"""## 24. Manuscript tables and figures

Everything the manuscript needs for this training direction is written to
`results/paper/` (CSV, Markdown and LaTeX tables; 300-dpi PNG and vector PDF figures). An
`INDEX.md` lists every item with a draft caption and its source file, and `NUMBERS.md` collects
the numbers the abstract and results text quote. Both are generated from the result files, so no
number is typed by hand.

After **both** directions have run, the second cell also writes `paper_combined/` next to the two
run folders, with the cross-direction tables, figures and the full list of pre-registered verdicts
(including D-P4, which needs both directions).
"""

CODE_PAPER_DIRECTION = r"""#@title Manuscript tables and figures for this direction
from matplotlib.patches import FancyBboxPatch

PAPER_DIR = RESULTS_DIR / "paper"
PAPER_INDEX = []


def _read(name):
    f = RESULTS_DIR / name
    if not f.exists():
        return None
    # Verdict files hold the literal text "n/a"; pandas would otherwise turn it into NaN.
    try:
        return pd.read_csv(f, keep_default_na="verdicts" not in name)
    except pd.errors.EmptyDataError:            # a cell had nothing to write; not fatal here
        return None


def write_table(df, name, caption, floatfmt=".4f"):
    if df is None or len(df) == 0:
        PAPER_INDEX.append(("table", name, caption, "NOT PRODUCED (source data absent)"))
        return
    d = PAPER_DIR / "tables"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False)
    (d / f"{name}.md").write_text(f"**{name}.** {caption}\n\n{_md_table(df, floatfmt)}\n",
                                  encoding="utf-8")
    try:
        tex = df.to_latex(index=False, caption=caption, label=f"tab:{name}",
                          float_format=("{:" + floatfmt + "}").format)
        (d / f"{name}.tex").write_text(tex.replace("±", "$\\pm$"), encoding="utf-8")
    except Exception:
        pass                                       # LaTeX needs jinja2; CSV/MD always exist
    PAPER_INDEX.append(("table", name, caption, f"tables/{name}.csv"))


def place_figure(name, source, caption):
    d = PAPER_DIR / "figures"
    d.mkdir(parents=True, exist_ok=True)
    got = []
    for ext in (".png", ".pdf"):
        f = FIG_DIR / f"{source}{ext}"
        if f.exists():
            shutil.copy(f, d / f"{name}{ext}")
            got.append(ext)
    PAPER_INDEX.append(("figure", name, caption,
                        f"figures/{name}.png" if got else f"NOT PRODUCED ({source})"))


def figure_study_flow():
    '''Figure 1: data flow with every count read from this run's index and arms.'''
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, text, fc, w=0.27, h=0.085):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc=fc, ec="#334155", lw=1))
        ax.text(x, y, text, ha="center", va="center", fontsize=8)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#334155", lw=1))

    def cnt(df):
        return f"n = {len(df):,} ({int(df['label'].sum()):,} pos)"

    src = index[index["dataset"] == TRAIN_SOURCE]
    box(0.17, 0.92, f"Training source: {TRAIN_SOURCE}\n{cnt(src)}", "#DBEAFE")
    for i, sp in enumerate(("train", "val", "test")):        # three branches, not a chain
        g = src[src["split"] == sp]
        x = 0.075 + i * 0.095
        box(x, 0.72, f"{sp}\nn = {len(g):,}\n({int(g['label'].sum()):,} pos)", "#EFF6FF",
            w=0.088, h=0.1)
        arrow(0.17, 0.875, x, 0.772)
    split_kind = "image-level" if TRAIN_SOURCE == "kermany" else \
        "grouped by RSNA image id\n(not real patients; DEVIATIONS #8)"
    ax.text(0.17, 0.6, f"split: {split_kind}", ha="center", va="top", fontsize=7,
            color="#475569")
    nm = len(model_tags("test"))
    box(0.17, 0.28, f"{nm} models x {CFG.n_seeds} seeds\n(5 WSF-Net variants + baselines)",
        "#FEF3C7")
    box(0.17, 0.12, "best checkpoint by validation AUC\nthreshold fitted on validation",
        "#FEF3C7")
    arrow(0.17, 0.235, 0.17, 0.165)

    for i, (ds, g) in enumerate(EXT_DFS.items()):
        box(0.5, 0.92 - i * 0.13, f"External: {EXT_NAMES.get(ds, ds)}\n{cnt(g)}", "#DCFCE7")

    if NIH_EVAL is not None:
        sel = pd.read_csv(NIH_META) if NIH_META.exists() else None
        box(0.83, 0.92, "NIH ChestX-ray14, v2020 labels\n112,120 images", "#FCE7F3")
        if sel is not None:
            box(0.83, 0.79, f"selection: all Pneumonia + 3:1 No Finding\n"
                            f"n = {len(sel):,} ({int(sel['label'].sum()):,} pos)", "#FDF2F8")
            arrow(0.83, 0.875, 0.83, 0.835)
            arrow(0.83, 0.745, 0.83, 0.705)
        leak = globals().get("NIH_LEAK_REMOVED", "?")
        box(0.83, 0.66, f"pHash leakage removal vs training pool: -{leak}\n"
                        f"NIH-full arm: {cnt(NIH_EVAL)}", "#FDF2F8")
        y = 0.53
        for k in ("nihexpert", "nihnlponly"):
            if k in NIH_ARMS:
                g = NIH_EVAL[NIH_ARMS[k]]
                box(0.83, y, f"Exp. B arm: {EXT_NAMES.get(k, k)}\n{cnt(g)}", "#FDF2F8")
                y -= 0.12
        if EXPD.get("available"):
            cov = EXPD["covered"]
            g = EXPD["eval"][cov]
            box(0.83, y - 0.01, f"Exp. D: re-read by RSNA/STR radiologists,\n"
                                f"not in training pool: n = {int(cov.sum()):,}\n"
                                f"({int(g['label'].sum())} NIH+, "
                                f"{int(g['r1_opacity'].sum())} radiologist+)", "#E0E7FF", h=0.1)
        arrow(0.83, 0.615, 0.83, 0.575)
    ax.set_title(f"Study design and data flow (training source: {TRAIN_SOURCE})", fontsize=11)
    save_figure(fig, "fig31_study_flow")
    plt.close(fig)


def build_direction_tables():
    # Table 1: datasets
    lab_src = {"kermany": "clinical diagnosis, expert-graded", "rsna": "radiologist (RSNA/STR)",
               "nih": "NLP-mined from reports"}
    rows = []
    for (ds, sp), g in index.groupby(["dataset", "split"]):
        rows.append({"dataset": ds, "split": sp, "population": POPULATION.get(ds, "?"),
                     "label source": lab_src.get(ds, "?"), "images": len(g),
                     "positives": int(g["label"].sum()), "prevalence": g["label"].mean()})
    if NIH_EVAL is not None:
        for k, msk in NIH_ARMS.items():
            g = NIH_EVAL[msk]
            rows.append({"dataset": "nih (full CXR14)", "split": f"external arm: {k}",
                         "population": "adult", "label source": lab_src["nih"],
                         "images": len(g), "positives": int(g["label"].sum()),
                         "prevalence": g["label"].mean()})
    if EXPD.get("available"):
        g = EXPD["eval"][EXPD["covered"]]
        rows.append({"dataset": "nih (full CXR14)", "split": "Exp. D covered (R1)",
                     "population": "adult", "label source": "NLP + radiologist (R1)",
                     "images": len(g), "positives": int(g["label"].sum()),
                     "prevalence": g["label"].mean()})
    write_table(_read("cohort_characteristics.csv"), "Table1b_cohort_characteristics",
                "Age, sex and view position per set, from the NIH metadata (RSNA radiographs "
                "linked through the RSNA mapping file). Not released for Kermany.", ".1f")
    write_table(pd.DataFrame(rows), "Table1_datasets",
                f"Datasets, splits and evaluation arms (training source: {TRAIN_SOURCE}). "
                "Positives are counted with each dataset's own label.", ".3f")

    # Table 2: in-domain performance + calibration + efficiency
    r = _read("test_results.csv")
    if r is not None:
        cal = _read("calibration_temperature.csv")
        eff = _read("efficiency.csv")
        t = pd.DataFrame({
            "model": r["model"].map(pretty), "family": r["model"].map(family),
            "seeds": r["n_seeds"],
            "AUC (mean ± SD)": [pm(a, b) for a, b in zip(r["auc"], r["auc_sd"])],
            "DeLong 95% CI": [f"[{a:.4f}, {b:.4f}]" for a, b in
                              zip(r["auc_ci_low"], r["auc_ci_high"])],
            "sensitivity*": r.get("sensitivity_tuned", np.nan),
            "specificity*": r.get("specificity_tuned", np.nan),
            "MCC*": r.get("mcc_tuned", np.nan), "Brier": r.get("brier", np.nan)})
        if cal is not None:
            c = cal[cal["split"] == "test"].set_index("model")
            t["ECE"] = r["model"].map(c["ece_raw"])
            t["ECE after TS"] = r["model"].map(c["ece_ts"])
        if eff is not None:
            e = eff.copy()
            e["key"] = e["model"].map(lambda m: m if m in _VARIANT_NAMES else pretty(
                "baseline_" + str(m).replace("/", "").replace("-", "_")))
            e = e.drop_duplicates("key").set_index("key")
            for col, name in (("params_M", "params (M)"),
                              ("trainable_params_M", "trainable params (M)"),
                              ("gflops", "GFLOPs"), ("latency_ms", "latency (ms)")):
                if col in e:
                    t[name] = r["model"].map(lambda m: e[col].get(
                        m if m in _VARIANT_NAMES else pretty(m), np.nan))
        write_table(t, "Table2_in_domain",
                    f"In-domain test performance, training source {TRAIN_SOURCE}. AUC: mean ± SD "
                    "over seeds; DeLong CI averaged over seeds. *At the Youden threshold fitted "
                    "on validation. ECE before/after temperature scaling fitted on validation.")

    s = _read("significance_tests.csv")
    if s is not None:
        s = s.copy()
        s["baseline"] = s["baseline"].map(pretty)
        write_table(s, "Table3_significance",
                    "Paired comparison of WSF-Net (full) against every other model on the "
                    "in-domain test set: replicate i vs replicate i. Holm-adjusted p-values over "
                    "the median per-seed p.", ".4g")

    d = _read("external_drops_by_model.csv")
    if d is not None:
        d = d.copy()
        d["cell"] = [f"{a:.4f} ({-b:+.4f})" for a, b in zip(d["auc_ext"], d["drop"])]
        piv = d.pivot_table(index="model", columns="external", values="cell", aggfunc="first")
        piv.columns = [EXT_NAMES.get(c, c) for c in piv.columns]
        ain = d.groupby("model")["auc_in"].first()
        piv.insert(0, "in-domain AUC", ain.map(lambda v: f"{v:.4f}"))
        piv = piv.loc[ain.sort_values(ascending=False).index].reset_index()
        piv["model"] = piv["model"].map(pretty)
        write_table(piv, "Table4_external",
                    "External AUC (change from in-domain) by external set, mean over seeds.")
    write_table(_read("external_drop_spread.csv"), "Table4b_drop_spread",
                "Spread of the external AUC drop across architectures (models with in-domain "
                "AUC >= 0.70).")

    ls = _read("label_swap_control.csv")
    if ls is not None:
        ls = ls.copy()
        ls["model"] = ls["model"].map(pretty)
        write_table(ls, "Table5_label_swap",
                    "Experiment B: AUC on NIH arms whose positives are radiologist-boxed vs "
                    "NLP-only, same negatives. Mean over seeds.")

    ag = _read("expD_label_agreement.csv")
    if ag is not None:
        t = pd.DataFrame({
            "role": ag["role"], "reference": ag["reference"], "population": ag["population"],
            "NIH+ (n)": ag["n_nih_pos"], "NIH- (n)": ag["n_nih_neg"],
            "PPV [95% CI]": [ci(a, b, c) for a, b, c in zip(ag["ppv"], ag["ppv_lo"], ag["ppv_hi"])],
            "NPV [95% CI]": [ci(a, b, c) for a, b, c in zip(ag["npv"], ag["npv_lo"], ag["npv_hi"])],
            "markedness [95% CI]": [ci(a, b, c) for a, b, c in
                                    zip(ag["markedness"], ag["markedness_lo"],
                                        ag["markedness_hi"])]})
        write_table(t, "Table6_label_agreement",
                    "Experiment D: agreement of NIH ChestX-ray14 labels (Pneumonia vs No Finding) "
                    "with radiologist reference standards. Wilson intervals for PPV/NPV; "
                    "bootstrap interval for markedness.")
    xt = RESULTS_DIR / "expD_crosstab_r1.csv"
    if xt.exists():
        write_table(pd.read_csv(xt), "Table6b_crosstab",
                    "NIH label by RSNA/STR adjudicated class, covered images.", ".0f")

    si = _read("expD_same_image.csv")
    if si is not None:
        t = pd.DataFrame({
            "model": si["model"].map(pretty), "family": si["family"],
            "in-domain AUC": si["auc_in_domain"], "NIH-full arm AUC": si["auc_nihfull_arm"],
            "AUC vs NIH label": si["auc_nih_label"], "AUC vs R1 label": si["auc_r1_label"],
            "gap [95% CI]": [ci(a, b, c, 4) for a, b, c in
                             zip(si["gap"], si["gap_ci_lo"], si["gap_ci_hi"])],
            "predicted gap": si["pred_gap_closed_form"], "ratio obs/pred": si["ratio_obs_pred"],
            "label share of drop": si["label_share"],
            "gap, patient-disjoint": si["gap_patient_disjoint"],
            "gap, Not Normal excluded": si["gap_excl_not_normal"]})
        write_table(t, "Table7_same_image",
                    "Experiment D same-image test: one score per image, evaluated against the NIH "
                    "label and the RSNA/STR radiologist label on identical images. Mean over "
                    "seeds; CI from an image bootstrap of the seed-averaged score.")

    v = _read("expD_preregistered_verdicts.csv")
    cf = _read("closed_form_label_noise.csv")
    if v is not None or cf is not None:
        rows = [] if v is None else v.to_dict("records")
        if cf is not None:
            if "informative" in cf:
                cf = cf[cf["informative"].astype(bool)]
            im = cf["implied_markedness"]
            inside = int(((im >= 0.444) & (im <= 0.889)).sum())
            rows.append({"direction": TRAIN_SOURCE, "id": "H4 (post-hoc)",
                         "prediction": "implied PPV inside 0.444-0.889 and consistent across models",
                         "observed": f"{inside}/{len(cf)} inside; median {im.median():.3f}, "
                                     f"SD {im.std():.3f}",
                         "verdict": "criterion met" if inside == len(cf) else "criterion NOT met",
                         "note": "post-hoc (DEVIATIONS.md #3)"})
        write_table(pd.DataFrame(rows), "Table8_preregistered_verdicts",
                    "Pre-registered predictions (DEVIATIONS.md #4) and their verdicts, computed "
                    "mechanically from the criteria fixed before the reference labels were read.")

    write_table(_read("drop_decomposition_summary.csv"), "Table9_drop_decomposition",
                "EXPLORATORY (post-hoc, DEVIATIONS.md #10). Decomposition of the drop from "
                "in-domain to NIH-full AUC; mean over models with in-domain AUC >= 0.70. Steps "
                "add up to the total drop.")
    for name, f, cap, fmt in (
            ("TableS12_drop_decomposition_by_model", "drop_decomposition.csv",
             "EXPLORATORY decomposition of the NIH-full drop, per model (mean over seeds).",
             ".4f"),
            ("TableS1_cross_validation", "cross_validation.csv",
             "Cross-validation of WSF-Net (full).", ".4f"),
            ("TableS2_robustness", "robustness.csv", "Corruption robustness.", ".4f"),
            ("TableS3_calibration", "calibration_temperature.csv",
             "Calibration before/after temperature scaling, by split.", ".4f"),
            ("TableS4_closed_form", "closed_form_label_noise.csv",
             "Closed-form label-noise analysis, all seeds.", ".4f"),
            ("TableS5_subgroups", "subgroup_analysis.csv", "Subgroups by population.", ".4f"),
            ("TableS6_rsna_patient_audit", "rsna_true_patient_audit.csv",
             "RSNA direction: in-domain AUC on the test images whose real NIH patient has no "
             "image in train/val.", ".4f"),
            ("TableS7_pixel_identity", "expD_pixel_identity.csv",
             "Pixel identity of mapped RSNA/NIH image pairs.", ".4f"),
            ("TableS8_checkpoint_repair", "checkpoint_repair_report.csv",
             "Model-seeds retrained because their checkpoint was lost.", ".4f"),
            ("TableS9_score_by_class", "expD_score_by_class.csv",
             "Mean model score by NIH label x radiologist class.", ".4f"),
            ("TableS10_CLAIM_2024", "CLAIM_2024_checklist.csv", "CLAIM 2024 checklist.", ".4f"),
            ("TableS11_efficiency", "efficiency.csv",
             "Model size and speed. params_M counts every parameter used at inference; "
             "trainable_params_M counts only those updated in training (a frozen encoder + "
             "linear probe trains about 0.002M).", ".3f")):
        write_table(_read(f), name, cap, fmt)


FIGURES = [
    ("Figure1_study_flow", "fig31_study_flow", "Study design and data flow."),
    ("Figure2_in_domain_benchmark", "fig22_benchmark", "In-domain test AUC with DeLong 95% CI."),
    ("Figure3_architecture_invariance", "fig29_architecture_invariance",
     "External AUC drop by architecture and external set."),
    ("Figure4_same_image_label_test", "fig26_same_image_label_test",
     "Same images scored against NLP and radiologist labels; closed-form prediction."),
    ("Figure5_scores_by_reference_class", "fig27_scores_by_reference_class",
     "Model scores by NIH label x radiologist class."),
    ("Figure6_closed_form_prediction", "fig28_closed_form_prediction",
     "In-domain vs NIH-full AUC with the closed-form prediction from measured label quality."),
    ("Figure7_label_noise_dose_response", "fig25_label_noise_dose_response",
     "Experiment C dose-response and implied label PPV per model."),
    ("Figure8_drop_decomposition", "fig32_drop_decomposition",
     "EXPLORATORY decomposition of the NIH-full drop into shift, spectrum, label and selection."),
    ("FigureS1_architecture", "fig11_architecture", "WSF-Net architecture."),
    ("FigureS2_wavelet_decomposition", "fig13_wavelet_decomposition", "Wavelet sub-bands."),
    ("FigureS3_training_curves", "fig14_training_curves", "Training curves."),
    ("FigureS4_roc_pr", "fig15_16_roc_pr_test", "ROC and precision-recall curves."),
    ("FigureS5_confusion", "fig17_confusion_wsfnet_full_test", "Confusion matrix."),
    ("FigureS6_gradcam", "fig18_gradcam", "Grad-CAM."),
    ("FigureS7_faa_weights", "fig07b_faa_weights", "Frequency-aware attention weights."),
    ("FigureS8_wavelet_rescue", "fig07c_wavelet_rescue", "Wavelet-branch rescue cases."),
    ("FigureS9_ablation", "fig19_ablation", "Ablation ladder."),
    ("FigureS10_efficiency", "fig20_efficiency", "Accuracy vs cost."),
    ("FigureS11_feature_space", "fig21_feature_space", "Feature space (t-SNE)."),
    ("FigureS12_error_analysis", "fig23_error_analysis", "Error analysis."),
    ("FigureS13_calibration_dca", "fig24_clinical", "Calibration and decision curve."),
    ("FigureS14_temperature_scaling", "fig30_temperature_scaling", "Temperature scaling."),
]


def write_numbers():
    L = [f"# Key numbers, training source: {TRAIN_SOURCE}", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} from the result files. Quote from here.", ""]
    r = _read("test_results.csv")
    if r is not None and len(r):
        top = r.iloc[0]
        L.append(f"- Best in-domain AUC: {pretty(top['model'])} {pm(top['auc'], top['auc_sd'])}")
        if PROPOSED in set(r["model"]):
            w = r[r["model"] == PROPOSED].iloc[0]
            L.append(f"- WSF-Net (full): AUC {pm(w['auc'], w['auc_sd'])}, rank "
                     f"{int(r.index[r['model'] == PROPOSED][0]) + 1}/{len(r)}")
    s = _read("significance_tests.csv")
    if s is not None and "delong_p_holm" in s:
        L.append(f"- Baselines significantly different from WSF-Net after Holm: "
                 f"{int((s['delong_p_holm'] < 0.05).sum())}/{len(s)}")
    sp = _read("external_drop_spread.csv")
    if sp is not None:
        for _, x in sp.iterrows():
            L.append(f"- Drop on {x['external_name']}: mean {x['mean_drop']:.3f}, SD "
                     f"{x['sd_drop']:.3f}, range {x['min_drop']:.3f}-{x['max_drop']:.3f} "
                     f"({int(x['n_models'])} models)")
    ag = _read("expD_label_agreement.csv")
    if ag is not None:
        for _, x in ag.iterrows():
            L.append(f"- [{x['role']}] {x['reference']} / {x['population']}: PPV "
                     f"{ci(x['ppv'], x['ppv_lo'], x['ppv_hi'])}, NPV "
                     f"{ci(x['npv'], x['npv_lo'], x['npv_hi'])}, markedness "
                     f"{ci(x['markedness'], x['markedness_lo'], x['markedness_hi'])}")
    ps = _read("expD_same_image_per_seed.csv")
    if ps is not None and len(ps):
        L.append(f"- Same-image gap (AUC vs R1 minus AUC vs NIH): median {ps['gap'].median():.4f}, "
                 f"range {ps['gap'].min():.4f} to {ps['gap'].max():.4f}; positive in "
                 f"{int((ps['gap'] > 0).sum())}/{len(ps)} model-seeds; median observed/predicted "
                 f"{ps['ratio_obs_pred'].median():.3f}")
    v = _read("expD_preregistered_verdicts.csv")
    if v is not None:
        for _, x in v.iterrows():
            L.append(f"- {x['id']}: {x['verdict']} ({x['observed']})")
    dz = _read("drop_decomposition_summary.csv")
    if dz is not None and len(dz):
        for _, x in dz[dz["population"] == "covered"].iterrows():
            L.append(f"- EXPLORATORY decomposition, {x['description']}: mean "
                     f"{x['mean']:+.4f} (SD {x['sd']:.4f}), {x['pct_of_mean_drop']:.0f}% of the "
                     f"mean drop ({int(x['n_models'])} models)")
    c = _read("calibration_temperature.csv")
    if c is not None:
        w = c[(c["model"] == PROPOSED) & (c["split"] == "test")]
        if len(w):
            L.append(f"- WSF-Net ECE {w['ece_raw'].iloc[0]:.4f} -> {w['ece_ts'].iloc[0]:.4f} "
                     "after temperature scaling")
    a = _read("rsna_true_patient_audit.csv")
    if a is not None and len(a):
        L.append(f"- RSNA test images sharing a real patient with train/val: "
                 f"{int(a['n_shared_patient'].iloc[0])}/{int(a['n_test'].iloc[0])}; largest AUC "
                 f"difference all vs patient-disjoint {a['difference'].max():+.4f}")
    (PAPER_DIR / "NUMBERS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def build_paper_assets():
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    try:
        figure_study_flow()
    except Exception as e:
        print(f"Figure 1 (study flow) failed: {type(e).__name__}: {e}")
    build_direction_tables()
    for name, src, cap in FIGURES:
        place_figure(name, src, cap)
    lines = [f"# Manuscript assets, training source: {TRAIN_SOURCE}", "",
             "| kind | item | draft caption | file |", "|---|---|---|---|"]
    lines += [f"| {k} | {n} | {c} | {f} |" for k, n, c, f in PAPER_INDEX]
    (PAPER_DIR / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    missing = [n for _, n, _, f in PAPER_INDEX if f.startswith("NOT PRODUCED")]
    print(f"Wrote {len(PAPER_INDEX) - len(missing)} items to {PAPER_DIR}")
    if missing:
        print(f"Not produced (source data absent this run): {', '.join(missing)}")
    print()
    write_numbers()


build_paper_assets()
"""

CODE_PAPER_COMBINED = r"""#@title Cross-direction tables, figures and verdicts (after BOTH directions)
COMBINED_DIR = DRIVE_ROOT / RUN_NAME / "paper_combined"


def _dir_read(src, name):
    f = DRIVE_ROOT / RUN_NAME / src / "results" / name
    if not f.exists():
        return None
    return pd.read_csv(f, keep_default_na="verdicts" not in name)


def build_combined():
    have = [s for s in ("kermany", "rsna") if _dir_read(s, "test_results.csv") is not None]
    if len(have) < 2:
        print(f"Cross-direction assets need both directions in mode '{RUN_NAME}'; found: "
              f"{have or 'none'}. Run the other direction, then this cell writes them.")
        return None
    out_t, out_f = COMBINED_DIR / "tables", COMBINED_DIR / "figures"
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    label = {"kermany": "trained on Kermany (pediatric)", "rsna": "trained on RSNA (adult)"}

    def save(df, name, caption, floatfmt=".4f"):
        df.to_csv(out_t / f"{name}.csv", index=False)
        (out_t / f"{name}.md").write_text(f"**{name}.** {caption}\n\n{_md_table(df, floatfmt)}\n",
                                          encoding="utf-8")
        print(f"  {name}")

    # C1: in-domain AUC, both directions
    frames = []
    for s in have:
        r = _dir_read(s, "test_results.csv")
        frames.append(pd.DataFrame({"model": r["model"],
                                    label[s]: [pm(a, b) for a, b in zip(r["auc"], r["auc_sd"])]}))
    c1 = frames[0].merge(frames[1], on="model", how="outer")
    c1.insert(1, "family", c1["model"].map(family))
    c1["model"] = c1["model"].map(pretty)
    save(c1, "TableC1_in_domain_both_directions", "In-domain test AUC, mean ± SD over seeds.")

    # C2: components (from the Section 19 cell)
    cx = _dir_read(TRAIN_SOURCE, "cross_direction_comparison.csv")
    if cx is not None:
        piv = cx.set_index(cx.columns[0])
        rows = []
        for name, a, b in (("wavelet branch", "spatial_only", "concat_no_faa"),
                           ("capacity (embed+value)", "concat_no_faa", "faa_uniform"),
                           ("attention selectivity", "faa_uniform", "wsfnet_full"),
                           ("full model vs spatial only", "spatial_only", "wsfnet_full")):
            if a in piv.index and b in piv.index:
                rows.append({"component": name, **{c: piv.loc[b, c] - piv.loc[a, c]
                                                   for c in piv.columns}})
        if rows:
            c2 = pd.DataFrame(rows)
            dcols = [c for c in c2.columns if c != "component"]
            c2["consistent sign"] = c2[dcols].apply(
                lambda x: "yes" if (x > 0).all() or (x < 0).all() else "NO", axis=1)
            save(c2, "TableC2_components_both_directions",
                 "Change in in-domain AUC from adding each WSF-Net component, per direction.")

    # C3: drop spread, both directions
    sp = [(_dir_read(s, "external_drop_spread.csv"), s) for s in have]
    sp = [d.assign(direction=label[s]) for d, s in sp if d is not None]
    if sp:
        c3 = pd.concat(sp, ignore_index=True)
        c3 = c3[["direction", "external_name", "n_models", "mean_drop", "sd_drop", "min_drop",
                 "max_drop", "max_over_min", "cv"]]
        save(c3, "TableC3_drop_spread_both_directions",
             "External AUC drop across architectures, both training directions.")

    # C4: Experiment D, both directions + D-P4
    rows, shares = [], {}
    for s in have:
        ag = _dir_read(s, "expD_label_agreement.csv")
        ps = _dir_read(s, "expD_same_image_per_seed.csv")
        si = _dir_read(s, "expD_same_image.csv")
        r = {"direction": label[s]}
        if ag is not None:
            p = ag[ag["role"].str.contains("D-P1", na=False)]
            if len(p):
                p = p.iloc[0]
                r.update({"covered NIH+": int(p["n_nih_pos"]), "covered NIH-": int(p["n_nih_neg"]),
                          "PPV": ci(p["ppv"], p["ppv_lo"], p["ppv_hi"]),
                          "NPV": ci(p["npv"], p["npv_lo"], p["npv_hi"]),
                          "markedness": ci(p["markedness"], p["markedness_lo"],
                                           p["markedness_hi"])})
        if ps is not None and len(ps):
            r.update({"gap > 0": f"{int((ps['gap'] > 0).sum())}/{len(ps)}",
                      "median gap": ps["gap"].median(),
                      "median obs/pred": ps["ratio_obs_pred"].median()})
        if si is not None and len(si):
            shares[s] = float(si["label_share"].median())
            r["median label share"] = shares[s]
        rows.append(r)
    c4 = pd.DataFrame(rows)
    save(c4, "TableC4_experiment_D_both_directions",
         "Experiment D in both directions: label agreement and same-image gap.")

    # Verdicts, both directions, plus D-P4 which needs both
    vs = [_dir_read(s, "expD_preregistered_verdicts.csv") for s in have]
    vs = [v for v in vs if v is not None]
    v = pd.concat(vs, ignore_index=True) if vs else pd.DataFrame()
    if {"kermany", "rsna"} <= set(shares):
        ok = shares["rsna"] >= DP_CRIT["P4_share"] and shares["rsna"] > shares["kermany"]
        p4 = {"direction": "both", "id": "D-P4",
              "prediction": f"label share >= {DP_CRIT['P4_share']} (RSNA) and > Kermany",
              "observed": f"RSNA {shares['rsna']:.3f}, Kermany {shares['kermany']:.3f}",
              "verdict": "CONFIRMED" if ok else "REFUTED", "note": ""}
    else:
        p4 = {"direction": "both", "id": "D-P4", "prediction": "label share comparison",
              "observed": "n/a", "verdict": "NOT EVALUATED",
              "note": "same-image results missing in a direction"}
    v = pd.concat([v, pd.DataFrame([p4])], ignore_index=True)
    v = v[~v["id"].astype(str).str.startswith("D-P4 (input)")]
    save(v, "TableC5_preregistered_verdicts_all", "All pre-registered verdicts.")
    md = ["# Pre-registered verdicts (DEVIATIONS.md #4)", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Criteria were fixed before any "
          "reference label was read. Report every row, including refutations.", ""]
    for _, x in v.iterrows():
        md.append(f"- **{x['id']}** ({x['direction']}): {x['verdict']} | predicted: "
                  f"{x['prediction']} | observed: {x['observed']}")
    (COMBINED_DIR / "PREREGISTERED_VERDICTS.md").write_text("\n".join(md) + "\n",
                                                           encoding="utf-8")

    # Figures: invariance and same-image test, both directions side by side
    dd = {s: _dir_read(s, "external_drops_by_model.csv") for s in have}
    if all(x is not None for x in dd.values()):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.6), sharey=True)
        rng = np.random.default_rng(0)
        any_low = False
        for ax, s in zip(axes, have):
            d = dd[s]
            ok = d["auc_in"] >= 0.70
            any_low |= bool((~ok).any())
            order = list((d[ok] if ok.any() else d).groupby("external")["drop"].mean()
                         .sort_values().index)
            for i, e in enumerate(order):
                g = d[d["external"] == e]
                gi, gx = g[g["auc_in"] >= 0.70], g[g["auc_in"] < 0.70]
                ax.scatter(i + rng.uniform(-.18, .18, len(gi)), gi["drop"], s=24,
                           c=[colour(m) for m in gi["model"]], edgecolor="white", lw=.4, zorder=3)
                ax.scatter(i + rng.uniform(-.18, .18, len(gx)), gx["drop"], s=20,
                           facecolors="none", edgecolors=[colour(m) for m in gx["model"]],
                           lw=.9, zorder=2)
                if len(gi):
                    ax.hlines(gi["drop"].median(), i - .3, i + .3, color="black", lw=1.5,
                              zorder=4)
            ax.axhline(0, color="#64748B", lw=.8, zorder=1)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([EXT_NAMES.get(e, e).replace(" (", "\n(") for e in order],
                               fontsize=7)
            ax.set_title(label[s], fontsize=10)
            ax.grid(axis="x", visible=False)
            ax.grid(axis="y", alpha=.3)
        axes[0].set_ylabel("AUC drop from in-domain test")
        for fam, c in FAMILY_COLOURS.items():
            axes[0].scatter([], [], color=c, label=fam)
        if any_low:
            axes[0].scatter([], [], facecolors="none", edgecolors="#475569",
                            label="in-domain AUC < 0.70 (not in median)")
        fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7, loc="lower center",
                   bbox_to_anchor=(.5, -.06), ncol=5, frameon=False)
        plt.tight_layout()
        fig.savefig(out_f / "FigureC1_architecture_invariance_both.png", dpi=300,
                    bbox_inches="tight")
        fig.savefig(out_f / "FigureC1_architecture_invariance_both.pdf", bbox_inches="tight")
        plt.show()

    sm = {s: _dir_read(s, "expD_same_image.csv") for s in have}
    if all(x is not None and len(x) for x in sm.values()):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharex=True)
        for ax, s in zip(axes, have):
            t = sm[s].sort_values("auc_r1_label")
            yy = np.arange(len(t))
            for i, (_, r) in enumerate(t.iterrows()):
                ax.plot([r["auc_nih_label"], r["auc_r1_label"]], [i, i], color="#CBD5E1", lw=2)
            ax.scatter(t["auc_nih_label"], yy, color="#F97316", s=30, label="vs NIH NLP label")
            ax.scatter(t["auc_r1_label"], yy, color="#1D4ED8", s=30,
                       label="vs RSNA/STR radiologist label")
            ax.set_yticks(yy)
            ax.set_yticklabels([pretty(m) for m in t["model"]], fontsize=7)
            ax.set_title(label[s], fontsize=10)
            ax.grid(axis="x", alpha=.3)
        axes[0].set_xlabel("AUC on identical NIH images")
        axes[1].set_xlabel("AUC on identical NIH images")
        axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2,
                       frameon=False)
        plt.tight_layout()
        fig.savefig(out_f / "FigureC2_same_image_both.png", dpi=300, bbox_inches="tight")
        fig.savefig(out_f / "FigureC2_same_image_both.pdf", bbox_inches="tight")
        plt.show()

    print(f"\nCross-direction assets written to {COMBINED_DIR}")
    print(v[["direction", "id", "verdict"]].to_string(index=False))
    return v


combined_verdicts = build_combined()
"""
