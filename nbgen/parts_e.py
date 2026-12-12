"""Section 20: label-provenance experiments + reporting checklist.

ADDITIVE ONLY. These cells never touch the existing index, splits, checkpoints or manifest
stages. They add new evaluation arms and post-hoc analyses, so nothing already computed is
invalidated and no model is retrained.
"""

MD_LABELPROV = r"""## 20. Label provenance — is the "domain gap" actually label noise?

### The observation this section tests

Training on adult RSNA and testing externally:

| External set | Population vs training | Label process | AUC | Drop |
|---|---|---|---|---|
| Kermany | **pediatric** (large shift) | clinical diagnosis | 0.9336 | 0.052 |
| NIH ChestX-ray14 | **adult** (no shift) | NLP-mined from reports | 0.7861 | 0.200 |

The *same-population* set degrades ~4x more than the *cross-population* set. If that holds up, a
large share of the pediatric-vs-adult "domain gap" in this literature is measurement error rather
than distribution shift.

### Why this is worth the effort

Rafferty & Rajan (*Phil Trans R Soc A*, doi:10.1098/rsta.2025.0129) is the closest current
work. It audits label quality in MIMIC-CXR and CheXpert, leaves ChestX-ray14 out of its expert
audit, and does not separate label noise from domain shift. Oakden-Rayner (*Acad Radiol* 2020)
found ChestX-ray14 visual PPVs 10-30% below the documented figures, but did not ask what that does
to external-validation AUC. Experiments B-D below ask exactly that.

### What the NIH authors themselves report

Wang et al. (CVPR 2017), the dataset paper, validate their text-mining **against report text,
never against the images**, and state that *"no gold-standard labels exist for our dataset"*.
Their own precision for the Pneumonia class:

| Evaluation | Pneumonia precision |
|---|---|
| ChestX-ray8 vs OpenI | **0.66** (lowest of all classes) |
| ChestX-ray14 vs OpenI | **0.444** |
| ChestX-ray14 vs 900 in-house reports | 0.889 |

Pneumonia is among the dataset's weakest classes: the lowest text-mining precision in the
ChestX-ray8 evaluation, and a small positive population (1,431 of 112,120 images in the v2020
label file used here). Experiment C calibrates a noise simulation to these published numbers
rather than to an assumed noise level.

### Three independent lines of evidence

| | Experiment | Addresses |
|---|---|---|
| **A** | Full ChestX-ray14 instead of the 5% sample | the 50-positive power problem |
| **B** | Radiologist-localised vs NLP-labelled positives, same images | "different dataset / easier task" confound |
| **C** | Label-noise dose-response calibrated to Wang et al.'s own precision | how much noise is needed to explain the drop |

No model is retrained. A and B are inference on cached checkpoints; C is pure post-hoc arithmetic.
Section 21 adds **Experiment D**, which *measures* the label quality against radiologist
reference standards instead of assuming it.
"""

CODE_NIH_FULL = r"""#@title A. Full ChestX-ray14 + the radiologist-annotated subset
# SOURCE. The HuggingFace mirror alkzar90/NIH-Chest-X-ray-dataset is the primary source. It was
# checked against the official release before being used here: 112,120 images, 30,805
# patients, 984 radiologist boxes (120 for Pneumonia, matching Wang et al.'s own tables).
# It ships the CORRECTED v2020 labels (Kaggle's copy is the stale 2017 file) and splits the
# images into 12 zips of 2-4 GB, and it is not subject to Kaggle's per-account download quota.
#
# RESUMABILITY. Three layers, so a session timeout never costs more than the archive in flight:
#   1. downloads continue from the last byte received (HTTP Range);
#   2. after each archive, the images it contributed are packed to a per-part tar ON DRIVE;
#   3. a restarted session restores every finished part from Drive instead of re-downloading.
#
# FAILURE POLICY. This cell never raises. If the full set cannot be obtained, Section 20 falls
# back to the 5% NIH sample already on disk and labels every result as coming from it.
import urllib.request, urllib.error, zipfile, tarfile

NIH_HF_BASE = "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data"
NIH_LABEL_FILE = "Data_Entry_2017_v2020.csv"
NIH_BBOX_FILE = "BBox_List_2017.csv"
NIH_N_PARTS = 12
NIHFULL_DIR = DATA_ROOT / "nih_full"
NIHFULL_IMG = NIHFULL_DIR / "images"
NIH_DRIVE = CACHE_DIR / "nih_full"           # per-part tars + the CSVs, on Drive
# Versioned name: an earlier, broken revision of this section cached a selection under
# "nih_full_index.csv" built from Kaggle's stale 2017 labels. A new name guarantees that file
# is never trusted; it is simply ignored.
NIH_META = CACHE_DIR / "nih_full_selection_v2020.csv"
NEG_PER_POS = 3                              # negatives per positive
NIH_MIN_FREE_GB = 6                          # never start an archive without this much headroom


def _free_gb(path):
    try:
        return shutil.disk_usage(str(path)).free / 1e9
    except Exception:
        return float("inf")


def http_download(url, dest, retries=5, chunk=1 << 20, quiet=False):
    '''Resumable download to `dest`. Returns True on success, never raises.

    A partially downloaded `.part` file is continued with an HTTP Range request rather than
    restarted, which matters for 4 GB archives on a connection that drops.
    '''
    dest = Path(dest)
    part = Path(str(dest) + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "PneuCodeIV/1.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers),
                                        timeout=180) as r:
                if have and r.getcode() == 200:      # server ignored Range: start over
                    have = 0
                expected = None                      # full file size, when the server says
                total = (r.headers.get("Content-Range") or "").rpartition("/")[2]
                if total.isdigit():
                    expected = int(total)
                elif (r.headers.get("Content-Length") or "").isdigit():
                    expected = have + int(r.headers["Content-Length"])
                with open(part, "ab" if have else "wb") as fh:
                    while True:
                        buf = r.read(chunk)
                        if not buf:
                            break
                        fh.write(buf)
            # http.client returns b"" on a dropped connection instead of raising, so a short
            # file would otherwise be accepted as complete. Keep the .part and resume instead.
            got = part.stat().st_size
            if expected is not None and got < expected:
                raise IOError(f"connection dropped at {got / 1e9:.2f}/{expected / 1e9:.2f} GB")
            os.replace(part, dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists():      # nothing left to fetch: already complete
                os.replace(part, dest)
                return True
            transient = e.code in (408, 425, 429, 500, 502, 503, 504)
            if not quiet:
                print(f"    HTTP {e.code} on {dest.name} (attempt {attempt + 1}/{retries})")
            if not transient:
                return False
        except Exception as e:
            if not quiet:
                print(f"    {type(e).__name__} on {dest.name} (attempt {attempt + 1}/{retries})")
        time.sleep(min(120, 10 * 2 ** attempt))
    return False


def _get_csv(name):
    '''A small metadata file: Drive copy, else the HF mirror, else Kaggle. None if all fail.'''
    on_drive = NIH_DRIVE / name
    if on_drive.exists() and on_drive.stat().st_size > 0:
        return on_drive
    NIH_DRIVE.mkdir(parents=True, exist_ok=True)
    if http_download(f"{NIH_HF_BASE}/{name}", on_drive):
        return on_drive
    alt = name.replace("_v2020", "")                 # Kaggle carries the 2017 file
    r = subprocess.run(f'kaggle datasets download -d nih-chest-xrays/data -f {alt} '
                       f'-p "{NIH_DRIVE}" --force', shell=True, capture_output=True, text=True)
    for z in NIH_DRIVE.glob(alt + "*.zip"):
        try:
            with zipfile.ZipFile(z) as zz:
                zz.extractall(NIH_DRIVE)
        finally:
            z.unlink(missing_ok=True)
    hit = NIH_DRIVE / alt
    return hit if hit.exists() else None


def build_nih_full_index():
    '''Choose the images Section 20 needs. Returns None if the label file is unobtainable.'''
    if NIH_META.exists():
        m = pd.read_csv(NIH_META)
        print(f"Cached NIH-full selection: {len(m)} images")
        return m
    de_path = _get_csv(NIH_LABEL_FILE)
    bb_path = _get_csv(NIH_BBOX_FILE)
    if de_path is None:
        print("Could not obtain the NIH label file from any source.")
        return None
    d = pd.read_csv(de_path)
    d.columns = [c.strip() for c in d.columns]
    find = d["Finding Labels"].astype(str)
    pos = d[find.str.contains("Pneumonia")].copy()
    pos["label"] = 1
    neg = d[find.eq("No Finding")].copy()
    neg["label"] = 0
    neg = neg.sample(min(len(neg), NEG_PER_POS * len(pos)), random_state=CFG.seed)
    print(f"NIH full ({de_path.name}): {len(pos)} Pneumonia positives, "
          f"{len(neg)} 'No Finding' negatives sampled")

    expert = set()
    if bb_path is not None:
        b = pd.read_csv(bb_path)
        b.columns = [c.strip() for c in b.columns]
        lab = [c for c in b.columns if "Finding" in c or "Label" in c][0]
        img = [c for c in b.columns if "Image" in c][0]
        pn = b[b[lab].astype(str).str.contains("Pneumonia", case=False)]
        expert = set(pn[img].astype(str))
        print(f"NIH bbox file: {len(b)} boxes, {len(pn)} Pneumonia boxes on "
              f"{len(expert)} images")
    else:
        print("BBox file unavailable -- Experiment B will be skipped.")

    m = pd.concat([pos, neg], ignore_index=True)[["Image Index", "Finding Labels", "label"]]
    m["expert_box"] = m["Image Index"].isin(expert)
    m["label_source"] = de_path.name
    m.to_csv(NIH_META, index=False)        # only reached when the label file was obtained
    print(f"  radiologist-localised positives in the selection: {int(m.expert_box.sum())}")
    return m


def _have():
    return {q.name for q in NIHFULL_IMG.glob("*.png")}


def _restore_part(k):
    tar_path = NIH_DRIVE / f"part_{k:03d}.tar"
    if not tar_path.exists():
        return 0
    n = 0
    try:
        with tarfile.open(tar_path, "r") as tf:
            for m in tf:
                if not (m.isfile() and m.name.endswith(".png") and "/" not in m.name
                        and not m.name.startswith("..")):
                    continue
                tmp = NIHFULL_IMG / (m.name + ".part")    # atomic per file (see RSNA restore)
                with tf.extractfile(m) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(tmp, NIHFULL_IMG / m.name)
                n += 1
    except Exception as e:
        print(f"    part {k:03d} cache unreadable ({type(e).__name__}); will re-download")
        tar_path.unlink(missing_ok=True)
        STATE.reset(f"nihfull::part::{k:03d}")
    return n


def _pack_part(k, names):
    '''Archive one part's images to Drive. Best-effort: returns False instead of raising.

    Always written, even when empty: the tar's existence is what marks the part as cached.
    A full Drive (checkpoints from two directions are large) must cost only the cache, never
    the run -- the images are already on local disk for this session.'''
    tmp = NIH_DRIVE / f"part_{k:03d}.tar.tmp"
    try:
        with tarfile.open(tmp, "w") as tf:
            for nm in sorted(names):
                tf.add(NIHFULL_IMG / nm, arcname=nm)
        os.replace(tmp, NIH_DRIVE / f"part_{k:03d}.tar")
        return True
    except OSError as e:
        tmp.unlink(missing_ok=True)
        print(f"  part {k:03d}: could not cache to Drive ({type(e).__name__}: {e}). "
              "Continuing; a new session will re-download this part.")
        return False


def _part_cached(k):
    # The tar itself is the marker: it is written atomically (tmp + rename), so existing means
    # complete. NIH_DRIVE is shared by both training directions while STATE is per direction,
    # so keying on STATE would make the second direction re-download all ~42 GB.
    return (NIH_DRIVE / f"part_{k:03d}.tar").exists()


def _fetch_part(k, want):
    '''Download + extract one archive. Returns the wanted names it contained, or None.'''
    zpath = NIHFULL_DIR / f"images_{k:03d}.zip"
    print(f"  part {k:03d}/{NIH_N_PARTS}: downloading...", flush=True)
    if not http_download(f"{NIH_HF_BASE}/images/images_{k:03d}.zip", zpath):
        print(f"  part {k:03d}: download failed after retries")
        return None
    in_part = set()
    try:
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                base = info.filename.rsplit("/", 1)[-1]
                # skip directories and macOS resource forks ("__MACOSX/._x.png")
                if (info.is_dir() or "__MACOSX" in info.filename
                        or not base.endswith(".png") or base not in want):
                    continue
                in_part.add(base)
                if not (NIHFULL_IMG / base).exists():
                    tmp = NIHFULL_IMG / (base + ".tmp")
                    with zf.open(info) as src, open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    os.replace(tmp, NIHFULL_IMG / base)
    except (zipfile.BadZipFile, OSError, EOFError) as e:
        print(f"  part {k:03d}: archive unreadable ({type(e).__name__}) -- deleted")
        return None
    finally:
        zpath.unlink(missing_ok=True)
    return in_part


def fetch_nih_images(meta, attempts=3):
    '''Make every selected image available locally. Returns how many are present.'''
    NIHFULL_IMG.mkdir(parents=True, exist_ok=True)
    NIH_DRIVE.mkdir(parents=True, exist_ok=True)
    want = set(meta["Image Index"])

    for k in range(1, NIH_N_PARTS + 1):              # cheap path first: Drive caches
        if want <= _have():
            break
        if _part_cached(k):
            got = _restore_part(k)
            if got:
                print(f"  part {k:03d}: restored {got} images from Drive")
    if want <= _have():
        print(f"All {len(want)} NIH images available locally.")
        return len(want)

    # Up to `attempts` passes, so one dropped archive is retried in this run rather than
    # silently pushing Section 20 onto the fallback.
    fetched = set()        # parts on local disk this session even if Drive caching failed
    for attempt in range(attempts):
        pending = [k for k in range(1, NIH_N_PARTS + 1)
                   if not _part_cached(k) and k not in fetched]
        if not pending or want <= _have():
            break
        if attempt:
            print(f"  retry pass {attempt + 1}/{attempts} for parts {pending}")
        for k in pending:
            if want <= _have():
                break
            if _free_gb(NIHFULL_DIR) < NIH_MIN_FREE_GB:
                print(f"  stopping: only {_free_gb(NIHFULL_DIR):.1f} GB free "
                      f"(need {NIH_MIN_FREE_GB}). Free disk and re-run; finished parts are kept.")
                break
            in_part = _fetch_part(k, want)
            if in_part is None:
                continue
            fetched.add(k)
            cached = _pack_part(k, in_part & _have())
            if cached:
                STATE.mark_done(f"nihfull::part::{k:03d}", n_images=len(in_part))
            print(f"  part {k:03d}: {len(in_part)} images"
                  + (", cached to Drive" if cached else " (local only)")
                  + f" (local {len(_have() & want)}/{len(want)})")

    have = len(_have() & want)
    print(f"NIH images available: {have}/{len(want)}")
    return have


nih_meta = build_nih_full_index()
NIH_FULL_OK = False
if nih_meta is not None:
    n_have = fetch_nih_images(nih_meta)
    NIH_FULL_OK = n_have >= 0.95 * len(nih_meta)
    if not NIH_FULL_OK:
        print(f"Only {n_have}/{len(nih_meta)} NIH images obtained. Re-running this cell later "
              "resumes where it stopped; for now Section 20 uses what is available.")

if nih_meta is None or not NIH_FULL_OK:
    print("")
    print("FALLBACK: the full NIH set is not (fully) available. Section 20 will run on the 5% "
          "NIH sample already on disk. Experiment B needs the radiologist subset and is skipped; "
          "Experiment C runs but is under-powered. Every output below is labelled accordingly.")
"""

CODE_NIH_ARMS = r"""#@title A/B. Build the evaluation arms (with leakage control)
# NIH_PRIMARY_ARM names the external NIH prediction set that the rest of Section 20 reads.
#   full set available -> "nihfull" (+ the expert / NLP-only arms for Experiment B)
#   otherwise          -> "nih", the 5% sample whose predictions are already cached
NIH_ARMS, NIH_EVAL = {}, None
NIH_PRIMARY_ARM = "nihfull" if NIH_FULL_OK else "nih"

if NIH_FULL_OK:
    nih_meta["path"] = nih_meta["Image Index"].map(lambda n: str(NIHFULL_IMG / n))
    nih_meta = nih_meta[nih_meta["path"].map(os.path.exists)].reset_index(drop=True)
    nih_meta["dataset"] = "nihfull"
    print(f"NIH-full images on disk: {len(nih_meta)}")

    # Cross-dataset leakage. RSNA is drawn from the NIH CXR8 pool, so a model trained on RSNA
    # may have SEEN these exact images; without this check Section 20 would partly measure
    # memorisation. Only train/val matter: they shape the weights and the checkpoint choice.
    print("Hashing NIH-full for cross-dataset leakage against the training pool...")
    ph = []
    for q in nih_meta["path"]:
        try:
            ph.append(str(imagehash.phash(Image.open(q).convert("L"))))
        except Exception:
            ph.append(None)
    nih_meta["phash"] = ph
    pool = index[index.split.isin(["train", "val"])][["path", "phash"]].copy()
    combined = pd.concat([pool.assign(src="train"),
                          nih_meta[["path", "phash"]].assign(src="nih")], ignore_index=True)
    leaked = set()
    for _, members in phash_clusters(combined["phash"].tolist(), max_hamming=5).items():
        if len({combined.iloc[m]["src"] for m in members}) > 1:
            leaked |= {combined.iloc[m]["path"] for m in members
                       if combined.iloc[m]["src"] == "nih"}
    before = len(nih_meta)
    nih_meta = nih_meta[~nih_meta["path"].isin(leaked)].reset_index(drop=True)
    NIH_LEAK_REMOVED = before - len(nih_meta)
    print(f"Removed {NIH_LEAK_REMOVED} NIH images that also appear in the training pool.")

    # One ordered evaluation set; the arms are boolean masks over it, so every arm uses the
    # same per-image predictions -- required for the paired expert-vs-NLP comparison.
    NIH_EVAL = nih_meta.sort_values(["label", "Image Index"], ascending=[False, True])
    NIH_EVAL = NIH_EVAL.reset_index(drop=True)
    is_pos, is_exp = NIH_EVAL["label"].eq(1), NIH_EVAL["expert_box"].astype(bool)
    NIH_ARMS["nihfull"] = np.ones(len(NIH_EVAL), bool)
    if int((is_pos & is_exp).sum()) >= 20:
        NIH_ARMS["nihexpert"] = (~is_pos | is_exp).to_numpy()
        NIH_ARMS["nihnlponly"] = (~is_pos | (is_pos & ~is_exp)).to_numpy()
    else:
        print(f"Only {int((is_pos & is_exp).sum())} radiologist-localised positives remain -- "
              "Experiment B is under-powered and is skipped (reported, not hidden).")
    for k, msk in NIH_ARMS.items():
        sub = NIH_EVAL[msk]
        print(f"  arm {k:<11} n={len(sub):>6}  pos={int(sub.label.sum()):>5}  "
              f"neg={int((sub.label == 0).sum()):>5}  prevalence={sub.label.mean():.3f}")
    NIH_EVAL[["Image Index", "label", "expert_box"]].to_csv(
        RESULTS_DIR / "nih_eval_order.csv", index=False)
else:
    have_sample = sum(1 for t_ in model_tags("test") if load_predictions(t_, "ext_nih", 0))
    print(f"Using the cached 5% NIH sample arm ('ext_nih'): {have_sample} models have it.")
"""

CODE_REEVAL = r"""#@title A/B. Re-evaluate every cached checkpoint on the NIH arms (inference only)
def rebuild(tag):
    '''Reconstruct a trained model from its checkpoint name. No training happens here.'''
    if tag in WSFNet.VARIANTS:
        return WSFNet(variant=tag, pretrained=False), True
    disp = tag.replace("baseline_", "")
    for d, mid, ft in BASELINES:
        if d.replace("/", "").replace("-", "_") == disp:
            return TimmWrapper(mid, pretrained=False, finetune=ft), True
    if "Rad" in disp and "DINO" in disp:
        try:
            return build_hf_encoder("microsoft/rad-dino"), True
        except Exception as e:
            print(f"  Rad-DINO encoder unavailable ({type(e).__name__}); skipping it")
            return None, False
    return None, False


def _save_arms(tag, si, full):
    '''Write the full-set predictions and derive every other arm by masking them.'''
    for arm, msk in NIH_ARMS.items():
        save_predictions(tag, f"ext_{arm}",
                         {"prob": full["prob"][msk], "label": full["label"][msk]}, si)


def reevaluate_arms():
    if NIH_EVAL is None or not NIH_ARMS:
        print("No new NIH arms to evaluate (fallback to the cached sample).")
        return
    tags = model_tags("test")
    # Seeds that were actually trained for each model (baselines may use a different count).
    todo = [(t_, r["seed_idx"]) for t_ in tags for r in load_all_seeds(t_, "test")
            if any(load_predictions(t_, f"ext_{a}", r["seed_idx"]) is None for a in NIH_ARMS)]
    if not todo:
        print("All NIH arms already evaluated.")
        return
    print(f"{len(todo)} model-seeds pending -- one inference pass each, no training.")
    loader = make_loader(NIH_EVAL)
    done = skipped = 0
    for tag, si in todo:
        full = load_predictions(tag, "ext_nihfull", si)
        aligned = (full is not None
                   and len(full["label"]) == len(NIH_EVAL)
                   and np.array_equal(full["label"].astype(int), NIH_EVAL["label"].to_numpy()))
        if aligned:
            _save_arms(tag, si, full)          # arms missing but full set cached: just mask
            done += 1
            continue
        ck = load_checkpoint(CKPT_DIR / f"{tag}__s{si}_best.pt")
        model, ok = rebuild(tag)
        if ck is None or not ok:
            skipped += 1
            print(f"  {tag} s{si}: no checkpoint or builder -- skipped")
            continue
        try:
            model.load_state_dict(ck["model"])
        except Exception as e:
            skipped += 1
            print(f"  {tag} s{si}: weights do not fit the rebuilt model ({type(e).__name__})")
            continue
        model = model.to(DEVICE).eval()
        res = evaluate(model, loader)
        if len(res["label"]) != len(NIH_EVAL):
            skipped += 1
            print(f"  {tag} s{si}: got {len(res['label'])}/{len(NIH_EVAL)} predictions -- skipped")
        else:
            _save_arms(tag, si, res)
            done += 1
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  {tag} s{si}: done", flush=True)
    print(f"Evaluated {done} model-seeds; skipped {skipped}.")
    STATE.mark_done("nihfull::reeval", done=done, skipped=skipped)


reevaluate_arms()
"""

CODE_LABELSWAP = r"""#@title B. Label-swap control: radiologist-boxed vs NLP-only positives
def label_swap_analysis():
    if "nihexpert" not in NIH_ARMS:
        print("Experiment B unavailable (too few radiologist-localised positives).")
        return None
    rows = []
    for tag in model_tags("test"):
        rec = {"model": tag}
        for arm in ("nihfull", "nihexpert", "nihnlponly"):
            vals = [roc_auc_score(r["label"], r["prob"])
                    for r in load_all_seeds(tag, f"ext_{arm}")
                    if len(np.unique(r["label"])) > 1]
            if vals:
                rec[arm] = float(np.mean(vals))
                rec[arm + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if "nihexpert" in rec and "nihnlponly" in rec:
            rec["gap_expert_minus_nlp"] = rec["nihexpert"] - rec["nihnlponly"]
            rows.append(rec)
    if not rows:
        print("No overlapping predictions.")
        return None
    t = pd.DataFrame(rows).sort_values("gap_expert_minus_nlp", ascending=False)
    t.to_csv(RESULTS_DIR / "label_swap_control.csv", index=False)
    print("AUC on the SAME NIH images and the SAME negative pool, positives differing only in")
    print("how their label was produced:\n")
    print(t[["model", "nihexpert", "nihnlponly", "gap_expert_minus_nlp"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    g = t["gap_expert_minus_nlp"]
    print(f"\nMean gap {g.mean():+.4f}  (median {g.median():+.4f}, "
          f"{int((g > 0).sum())}/{len(g)} models favour radiologist-localised positives)")

    a = load_predictions(PROPOSED, "ext_nihexpert", 0)
    b = load_predictions(PROPOSED, "ext_nihnlponly", 0)
    if a is not None and b is not None:
        ea, (la, ha), _ = delong_auc_ci(a["label"], a["prob"])
        eb, (lb, hb), _ = delong_auc_ci(b["label"], b["prob"])
        print(f"\n{PROPOSED} seed0:")
        print(f"  radiologist-localised positives  AUC {ea:.4f}  [{la:.4f}, {ha:.4f}]  "
              f"n_pos={int(a['label'].sum())}")
        print(f"  NLP-only positives               AUC {eb:.4f}  [{lb:.4f}, {hb:.4f}]  "
              f"n_pos={int(b['label'].sum())}")
        print(f"  non-overlapping 95% CIs: {ha < lb or hb < la}")

    print("\nINTERPRETATION AND ITS LIMIT (state both in the paper).")
    print("  Wang et al. do not document whether the radiologist boxed every sampled image or")
    print("  only those where the finding was identifiable. Their stated 1,600 selected")
    print("  instances versus the 984 released boxes implies ~38% attrition that the paper")
    print("  never explains. The boxed subset is therefore 'radiologist-LOCALISABLE', not")
    print("  provably 'expert-CONFIRMED', and selection toward obvious cases cannot be ruled")
    print("  out. Report the gap as CONSISTENT WITH positive-label noise, not proof of it, and")
    print("  carry the quantitative argument with Experiment C.")
    return t


label_swap_table = label_swap_analysis()
"""

CODE_NOISESIM = r"""#@title C. Label-noise dose-response, calibrated to Wang et al.'s own precision
# Zero GPU. Takes the CLEAN in-domain test labels and the cached predictions, corrupts only the
# LABELS to a controlled positive predictive value, and measures the AUC an evaluator would then
# report. The model never changes -- only the yardstick does. That isolates the measurement
# channel from anything about the images.
WANG_PPV = {"ChestX-ray14 vs 900 in-house reports": 0.889,
            "ChestX-ray8 vs OpenI": 0.660,
            "ChestX-ray14 vs OpenI": 0.444}


def relabel_to_ppv(y, ppv, rng):
    '''Hold the LABELLED-POSITIVE set size fixed; vary only its composition.

    At PPV p the labelled-positive set is p*n_pos true positives plus (1-p)*n_pos negatives
    promoted to positive; the remaining negatives stay negative. Set size is constant across
    the sweep, so AUC changes reflect composition alone rather than a shrinking test set.

    A naive "add false positives until PPV falls" scheme fails on a balanced set: it exhausts
    the negative pool and collapses to a single class, leaving AUC undefined. This design does
    not, and returns (None, None) when a target is genuinely infeasible.
    '''
    y = np.asarray(y).astype(int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_lab = len(pos)
    n_true = int(round(ppv * n_lab))
    n_false = n_lab - n_true
    if n_false > len(neg) or n_true == 0 or n_true > len(pos):
        return None, None
    keep = rng.choice(pos, n_true, replace=False)
    fake = rng.choice(neg, n_false, replace=False)
    rest = np.setdiff1d(neg, fake)
    idx = np.concatenate([keep, fake, rest])
    lab = np.concatenate([np.ones(n_true, int), np.ones(n_false, int), np.zeros(len(rest), int)])
    return idx, lab


def noise_dose_response(ext_arm="nihfull", n_rep=40, grid=None):
    '''Dose-response for EVERY model. Agreement across architectures is the point: if the
    effect lives in the labels rather than the models, the required PPV should barely move
    between a MobileNet and a foundation model.'''
    grid = grid if grid is not None else np.round(np.arange(0.50, 1.001, 0.025), 3)
    rows, curves = [], {}
    for tag in model_tags("test"):
        d = load_predictions(tag, "test", 0)
        e = load_predictions(tag, f"ext_{ext_arm}", 0)
        if d is None or e is None or len(np.unique(e["label"])) < 2:
            continue
        y, p = d["label"].astype(int), d["prob"]
        clean = roc_auc_score(y, p)
        obs = float(clean - roc_auc_score(e["label"], e["prob"]))
        rng = np.random.default_rng(CFG.seed)
        g = {}
        for ppv in grid:
            a = []
            for _ in range(n_rep):
                i, l = relabel_to_ppv(y, ppv, rng)
                if i is not None and len(np.unique(l)) > 1:
                    a.append(roc_auc_score(l, p[i]))
            if a:
                g[float(ppv)] = float(clean - np.mean(a))
        if not g:
            continue
        s = pd.Series(g)
        curves[tag] = s
        at = {f"drop_at_ppv_{v}": float(s.iloc[(s.index - v).__abs__().argmin()])
              for v in WANG_PPV.values() if v >= min(s.index)}
        # Only a POSITIVE drop that the grid can reach has a "required PPV". With no drop there
        # is nothing to explain; a drop beyond what PPV 0.50 produces is not explained by
        # label noise alone. Neither may be reported as a PPV value.
        status = ("no_external_drop" if obs <= 0 else
                  "exceeds_grid" if obs > s.max() else "ok")
        rows.append({"model": tag, "clean_auc": clean, "observed_drop": obs,
                     "ppv_explaining_drop": (float(s.sub(obs).abs().idxmin())
                                             if status == "ok" else np.nan),
                     "status": status, **at})
    if not rows:
        print("No model has both clean and external predictions yet.")
        return None, None
    t = pd.DataFrame(rows)
    key = [c for c in t.columns if c.startswith("drop_at_ppv_0.66")]
    if key:
        t["pct_explained_at_0.66"] = np.where(t["observed_drop"] > 0,
                                              100 * t[key[0]] / t["observed_drop"], np.nan)
        t = t.sort_values("pct_explained_at_0.66", ascending=False, na_position="last")
    t.to_csv(RESULTS_DIR / "label_noise_dose_response.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS_DIR / "label_noise_curves.csv")

    print(f"External arm: {ext_arm}.  Labels corrupted; predictions untouched.\n")
    show = (["model", "clean_auc", "observed_drop", "ppv_explaining_drop"]
            + (["pct_explained_at_0.66"] if "pct_explained_at_0.66" in t else []) + ["status"])
    print(t[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    n_nodrop = int((t["status"] == "no_external_drop").sum())
    n_beyond = int((t["status"] == "exceeds_grid").sum())
    if n_nodrop:
        print(f"\n{n_nodrop}/{len(t)} model(s) show NO external drop (external AUC >= internal):")
        print("  nothing to explain -- excluded from the PPV summary, and reported as such.")
    if n_beyond:
        print(f"\n{n_beyond}/{len(t)} model(s) drop MORE than label noise at PPV "
              f"{min(grid):.2f} can produce:")
        print("  label noise alone cannot account for these -- a genuine domain effect remains.")
    q = t["ppv_explaining_drop"].dropna()
    if q.empty:
        print("\nNo model has an interpretable required PPV on this arm.")
        return t, curves
    print(f"\nPPV required to explain the whole drop by label noise alone:")
    print(f"  median {q.median():.3f}   range {q.min():.3f}-{q.max():.3f}   "
          f"across {len(q)}/{len(t)} models")
    print(f"Wang et al.'s own reported Pneumonia precision: "
          f"{min(WANG_PPV.values()):.3f}-{max(WANG_PPV.values()):.3f}")
    inside = (q >= min(WANG_PPV.values())) & (q <= max(WANG_PPV.values()))
    print(f"  models whose required PPV falls INSIDE that published range: "
          f"{int(inside.sum())}/{len(t)}  (denominator: every model evaluated)")
    if "pct_explained_at_0.66" in t:
        pe = t["pct_explained_at_0.66"].dropna()
        if len(pe):
            print(f"\nShare of the drop explained at PPV 0.66 (their OpenI figure): "
                  f"median {pe.median():.1f}%  range {pe.min():.1f}-{pe.max():.1f}%  "
                  f"({len(pe)} models with a positive drop)")
    print("\nWHY AGREEMENT ACROSS MODELS MATTERS: the required PPV is a property of the")
    print("LABELS, not of any architecture. If CNNs, ViTs and a CXR foundation model all need")
    print("the same PPV, the shared cause is the measurement, not the models. A wide spread")
    print("would instead point at model-specific domain sensitivity -- report whichever holds.")
    print("\nSTATED LIMITS: precision-side noise only (what Wang et al. quantify); false")
    print("positives drawn uniformly at random, whereas real text-mining errors may concentrate")
    print("on atypical cases; and this bounds how much label noise COULD explain, which is not")
    print("the same as proving it does.")
    return t, curves


print(f"External NIH arm used: '{NIH_PRIMARY_ARM}'"
      + ("" if NIH_PRIMARY_ARM == "nihfull"
         else "  (FALLBACK: 5% sample, ~50 positives -- under-powered, label it as such)"))
dose_response, dose_curves = noise_dose_response(ext_arm=NIH_PRIMARY_ARM)
"""

CODE_NOISEFIG = r"""#@title FIGURE 25: label-noise dose-response vs observed external drop
def figure_dose_response():
    cf = RESULTS_DIR / "label_noise_curves.csv"
    sf = RESULTS_DIR / "label_noise_dose_response.csv"
    if not (cf.exists() and sf.exists()):
        print("run Experiment C first")
        return
    curves = pd.read_csv(cf, index_col=0)
    summ = pd.read_csv(sf)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    ax = axes[0]
    for col in curves.columns:
        prop = col in WSFNet.VARIANTS
        ax.plot(curves.index, curves[col], lw=2.2 if prop else 0.9,
                color="#EF4444" if col == "wsfnet_full" else ("#60A5FA" if prop else "#CBD5E1"),
                zorder=3 if prop else 1,
                label=col if prop else None)
    obs = summ["observed_drop"]
    ax.axhspan(obs.min(), obs.max(), color="#1F2937", alpha=.12, zorder=0)
    ax.axhline(obs.median(), ls="--", color="#1F2937", lw=1.6,
               label=f"observed external drop (median {obs.median():.3f})")
    top = ax.get_ylim()[1]
    for name, v in WANG_PPV.items():
        if v < curves.index.min():
            continue
        ax.axvline(v, ls=":", color="#6B7280", lw=1.2)
        ax.text(v, top * .97, f" PPV {v:g}", rotation=90, va="top", fontsize=8, color="#374151")
    ax.set_xlabel("positive predictive value of the labels")
    ax.set_ylabel("AUC drop caused by label noise alone")
    ax.set_title("Dose-response, all models\n(dotted = Pneumonia precision reported by Wang et al. 2017)")
    ax.invert_xaxis()
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=.3)

    ax = axes[1]
    # Closed form of the same quantity, defined for EVERY model: the label PPV (with clean
    # negatives) at which label noise alone reproduces the observed drop. The Monte Carlo grid
    # stops at 0.50 and leaves models beyond it blank; the closed form does not.
    q = summ.assign(implied=1 - summ["observed_drop"] / (summ["clean_auc"] - 0.5))
    q = q.sort_values("implied")
    cols = ["#EF4444" if m == "wsfnet_full" else ("#60A5FA" if m in WSFNet.VARIANTS else "#94A3B8")
            for m in q["model"]]
    ax.barh(q["model"], q["implied"], color=cols)
    lo, hi = min(WANG_PPV.values()), max(WANG_PPV.values())
    ax.axvspan(lo, hi, color="#10B981", alpha=.18,
               label=f"precision reported by Wang et al. ({lo:g}-{hi:g})")
    ax.axvline(0.5, color="#B91C1C", ls="--", lw=1,
               label="below 0.5: label noise alone cannot explain the drop")
    ax.set_xlabel("label PPV implied by the observed drop (closed form, clean negatives)")
    ax.set_title("Implied label PPV per model")
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(axis="x", alpha=.3)
    ax.tick_params(axis="y", labelsize=7)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig25_label_noise_dose_response.png", dpi=200, bbox_inches="tight")
    plt.show()


figure_dose_response()
"""

MD_CLAIM = r"""## 23. Reporting checklist (CLAIM 2024)

European Radiology Experimental asks AI studies to follow CLAIM. The cell below writes the 44
items of the CLAIM 2024 update (Tejani et al., *Radiol Artif Intell* 2024;6(4):e240300) with
the answer options the update introduced (Yes / No / NA), the manuscript section that answers
each item, and a note on where the evidence comes from. Items this study does **not** satisfy
are answered `No` with the reason, not left out; reviewers check the checklist against the
paper. Two items (43, 44) need information only the authors have and are marked `To complete`.
Page and line numbers are added after the manuscript is laid out.
"""

CODE_CLAIM = r"""#@title Generate the CLAIM 2024 checklist (44 items)
# (number, section, item, answer, where in the manuscript, note)
CLAIM_ROWS = [
 (1, "Title/Abstract", "Identification as a study of AI methodology, specifying the category "
  "of technology used", "Yes", "Title; Abstract", "deep learning (convolutional and transformer "
  "classifiers)"),
 (2, "Abstract", "Summary of study design, methods, results, and conclusions", "Yes",
  "Abstract (Objectives / Materials and methods / Results / Conclusion)", ""),
 (3, "Introduction", "Scientific and/or clinical background, including the intended use and "
  "role of the AI approach", "Yes", "Introduction", ""),
 (4, "Introduction", "Study aims, objectives, and hypotheses", "Yes",
  "Introduction, last paragraph", "predictions fixed before reference labels were read "
  "(DEVIATIONS.md #4); H4 post-hoc (#3)"),
 (5, "Methods: study design", "Prospective or retrospective study", "Yes",
  "Methods, first paragraph", "retrospective; public de-identified datasets"),
 (6, "Methods: study design", "Study goal", "Yes", "Methods, first paragraph",
  "evaluation study of external testing; models are not intended for clinical use"),
 (7, "Methods: data", "Data sources", "Yes", "Methods: datasets", "notebook Sections 2, 20, 21"),
 (8, "Methods: data", "Inclusion and exclusion criteria", "Yes", "Methods: datasets; Fig. 1",
  "NIH multi-finding images excluded; RSNA 'No Lung Opacity / Not Normal' excluded from "
  "training (DEVIATIONS.md #9)"),
 (9, "Methods: data", "Data preprocessing", "Yes", "Methods: preprocessing",
  "notebook Section 5"),
 (10, "Methods: data", "Selection of data subsets", "Yes", "Methods: datasets",
  "NIH: all Pneumonia + 3:1 No Finding; RSNA: balanced classes"),
 (11, "Methods: data", "De-identification methods", "NA", "Methods, first paragraph",
  "data released de-identified by their providers; no protected health information handled"),
 (12, "Methods: data", "How missing data were handled", "Yes", "Methods: datasets",
  "unreadable images dropped and counted; NIH ages above 100 years treated as missing"),
 (13, "Methods: data", "Image acquisition protocol", "No", "Discussion: limitations",
  "not released for the public datasets beyond view position"),
 (14, "Methods: reference standard", "Definition of method(s) used to obtain reference "
  "standard", "Yes", "Methods: reference standards", "Kermany expert grading; RSNA/STR "
  "adjudication; NIH report text mining"),
 (15, "Methods: reference standard", "Rationale for choosing the reference standard", "Yes",
  "Methods: reference standards", ""),
 (16, "Methods: reference standard", "Source of reference standard annotations", "Yes",
  "Methods: reference standards", "published annotation processes cited"),
 (17, "Methods: reference standard", "Annotation of test set", "Yes",
  "Methods: reference standards", "labels used as released; no new annotation"),
 (18, "Methods: reference standard", "Measures of inter- and intrarater variability", "No",
  "Methods; Discussion: limitations", "no reader study; agreement of NLP labels with "
  "radiologist adjudication is measured instead (Table 3)"),
 (19, "Methods: data partitions", "How data were assigned to partitions", "Yes",
  "Methods: partitions", "notebook Section 2"),
 (20, "Methods: data partitions", "Level at which partitions are disjoint", "Yes",
  "Methods: partitions; Discussion: limitations", "Kermany image level; RSNA image id, not "
  "patient (DEVIATIONS.md #8); real-patient audit in the Additional file"),
 (21, "Methods: testing data", "Intended sample size", "Yes", "Methods: statistical analysis",
  "minimum detectable AUC difference per split; pre-specified 30 per class for the "
  "same-image test"),
 (22, "Methods: model", "Detailed description of model", "Yes",
  "Methods: models; Additional file", "19 architectures in 4 families"),
 (23, "Methods: model", "Software libraries, frameworks, and packages", "Yes",
  "Methods: models; Additional file", "versions printed in notebook Section 1"),
 (24, "Methods: model", "Initialization of model parameters", "Yes", "Methods: models",
  "ImageNet or chest-radiograph pretrained weights; frozen encoders stated"),
 (25, "Methods: training", "Details of training approach", "Yes",
  "Methods: training; Additional file", "notebook Section 6"),
 (26, "Methods: training", "Method of selecting the final model", "Yes", "Methods: training",
  "best validation AUC; all 3 seeds reported"),
 (27, "Methods: training", "Ensembling techniques", "NA", "", "no ensembling"),
 (28, "Methods: evaluation", "Metrics of model performance", "Yes",
  "Methods: statistical analysis", "AUC primary"),
 (29, "Methods: evaluation", "Statistical measures of significance and uncertainty", "Yes",
  "Methods: statistical analysis", "DeLong, Holm, bootstrap, Wilson intervals"),
 (30, "Methods: evaluation", "Robustness or sensitivity analysis", "Yes",
  "Methods; Results; Additional file", "patient-disjoint subsets, 'Not Normal' excluded, "
  "decomposition order, image corruptions"),
 (31, "Methods: evaluation", "Methods for explainability or interpretability", "Yes",
  "Additional file", "Grad-CAM, qualitative only; not validated against annotations"),
 (32, "Methods: evaluation", "Evaluation on internal data", "Yes", "Results; Table 2",
  "internal test set of each training source"),
 (33, "Methods: evaluation", "Testing on external data", "Yes", "Results; Tables 2-4",
  "NIH ChestX-ray14 and the other training source"),
 (34, "Methods: evaluation", "Clinical trial registration", "NA", "Methods",
  "not a clinical trial; analysis plan fixed in the project repository before reference "
  "labels were read, not in a public registry"),
 (35, "Results: data", "Numbers of patients or examinations included and excluded", "Yes",
  "Results, first paragraph; Fig. 1", ""),
 (36, "Results: data", "Demographic and clinical characteristics of cases in each partition",
  "Yes", "Table 1", "age, sex and view where released; not released for Kermany"),
 (37, "Results: model performance", "Performance metrics and measures of statistical "
  "uncertainty", "Yes", "Table 2", ""),
 (38, "Results: model performance", "Estimates of diagnostic performance and their precision",
  "Yes", "Tables 2-4", ""),
 (39, "Results: model performance", "Failure analysis of incorrectly classified cases", "Yes",
  "Fig. 4; Additional file", "scores by radiologist class; error analysis"),
 (40, "Discussion", "Study limitations", "Yes", "Discussion, third paragraph", ""),
 (41, "Discussion", "Implications for practice, including intended use and/or clinical role",
  "Yes", "Discussion, fourth paragraph", ""),
 (42, "Other information", "Reference to the full study protocol or additional technical "
  "details", "Yes", "Methods; Additional file", "PREREGISTRATION.md, DEVIATIONS.md, notebook"),
 (43, "Other information", "Statement about the availability of software, trained model, "
  "and/or data", "To complete", "Declarations: availability of data and materials",
  "deposit the notebook and analysis plan in a public repository with a DOI"),
 (44, "Other information", "Sources of funding and other support; role of funders",
  "To complete", "Declarations: funding", "authors to state"),
]
claim = pd.DataFrame(CLAIM_ROWS, columns=["No.", "Section", "CLAIM 2024 item", "Answer",
                                          "Where in the manuscript", "Note"])
assert len(claim) == 44 and list(claim["No."]) == list(range(1, 45))
claim.to_csv(RESULTS_DIR / "CLAIM_2024_checklist.csv", index=False)
print(claim[["No.", "Answer", "CLAIM 2024 item"]].to_string(index=False))
print("\n" + str(claim["Answer"].value_counts().to_dict()))
print("\n'No' answers belong in the Limitations paragraph, not out of the checklist.")
print(f"Saved: {RESULTS_DIR / 'CLAIM_2024_checklist.csv'}")
"""
