"""Notebook cells: setup, Drive-backed resume infrastructure, data, preprocessing."""

MD_TITLE = r"""# Wavelet-Spatial Fusion for Pneumonia Detection on Chest Radiographs

**Colab-free-tier safe.** Every stage checkpoints to Google Drive and resumes after a session
timeout. Re-running the notebook from the top after a disconnect skips completed work.

---

### Research-integrity notes (read before running)

1. **No result is guaranteed in advance.** The proposed model competes on identical data, identical
   augmentation, identical epoch budget and identical tuning protocol as every baseline. If it loses,
   the notebook reports that it lost. Code that forces a predetermined winner is fabrication.
2. **No reader study, no prospective evaluation.** Those require radiologists and IRB-approved data
   collection. They cannot be simulated. Calibration, decision-curve and subgroup analyses *are*
   included (Section 18).
3. **RSNA is a subset of NIH ChestX-ray14** (Shih et al., *Radiology: AI* 2019,
   doi:10.1148/ryai.2019180041 — 30,000 images drawn from the 112,120-image NIH CXR8 collection).
   They are therefore **not** independent domains and are never both counted as external validation.
4. **COVIDx is excluded** — its classes correlate with source repository by construction, which is
   self-refuting in any paper discussing shortcut learning.
"""

MD_SETUP = r"""## 1. Environment, Drive mount, and resume state

All persistent artefacts live in Drive. Raw images live on local disk (fast, and re-downloadable),
so a session timeout costs download time but never training progress.
"""

CODE_INSTALL = r"""#@title Install dependencies (idempotent)
import subprocess, sys, importlib

PKGS = {
    "timm": "timm>=1.0.7",
    "pywt": "PyWavelets>=1.4",
    "imagehash": "imagehash>=4.3",
    "pydicom": "pydicom>=2.4",
    "sklearn": "scikit-learn>=1.3",
    "statsmodels": "statsmodels>=0.14",
    "seaborn": "seaborn>=0.13",
    "cv2": "opencv-python-headless",
}
# Nice-to-have: the notebook has a fallback for each, so a failed install never stops the run.
OPTIONAL_PKGS = {
    # RSNA DICOMs can use compressed transfer syntaxes that pydicom cannot decode alone.
    "pylibjpeg": "pylibjpeg",
    "libjpeg": "pylibjpeg-libjpeg",
    "tabulate": "tabulate",      # markdown tables in the export cell (plain text otherwise)
    "fvcore": "fvcore",          # FLOP counts (reported as unavailable otherwise)
    "docx": "python-docx",       # Word tables for the journal package (CSV otherwise)
    "openpyxl": "openpyxl",      # Excel supplementary tables (zip of CSVs otherwise)
}

def _missing(pkgs):
    out = []
    for mod, spec in pkgs.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            out.append(spec)
    return out

missing = _missing(PKGS)
if missing:
    print("Installing:", missing)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
else:
    print("All required dependencies already present.")
for spec in _missing(OPTIONAL_PKGS):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec], check=False)
    if r.returncode != 0:
        print(f"  optional package {spec} could not be installed -- continuing without it")
importlib.invalidate_caches()
"""

CODE_SMOKE_SWITCH = r"""#@title *** RUN MODE *** — set these first
SMOKE_TEST = True        #@param {type:"boolean"}
TRAIN_SOURCE = "kermany" #@param ["kermany", "rsna"]

# ---------------------------------------------------------------------------------------
# TWO-WAY (BIDIRECTIONAL) STUDY
#
#   TRAIN_SOURCE = "kermany"  -> train pediatric, external-test on RSNA (adult) + NIH
#   TRAIN_SOURCE = "rsna"     -> train adult, external-test on Kermany (pediatric) + NIH
#
# Run BOTH. A single direction cannot separate "pediatric models fail on adults" from
# "models trained on small pediatric sets fail generally" — only the reverse direction can,
# and it is the reverse direction that turns a one-sided observation into evidence about
# shift itself. It also doubles as a robustness check: a component that helps in only one
# direction is a dataset artefact, not a contribution.
#
# The RSNA direction additionally supports PATIENT-LEVEL splits (RSNA ships patientId;
# Kermany does not), which removes the leakage objection that inflates every Kermany result.
#
# Each (mode, direction) pair is isolated on Drive, so all four can coexist:
#     MyDrive/PneuCodeIV/{smoke,full}/{kermany,rsna}/...
#
# Suggested order:
#   1. SMOKE + kermany   2. SMOKE + rsna   3. FULL + kermany   4. FULL + rsna
#   5. Run the final cross-direction comparison cell.
# ---------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------
# SMOKE_TEST = True   fast end-to-end rehearsal (~15-25 min on a T4)
#     - ~400 train / 100 val / 100 test images instead of the full set
#     - 2 epochs, 3 baselines, 2 CV folds, 2 corruption severities
#     - exercises EVERY downstream cell: metrics, significance, Grad-CAM, t-SNE,
#       external validation, robustness, calibration, all figures, export
#
# SMOKE_TEST = False  the real experiment (several sessions)
#
# The two modes are FULLY ISOLATED on Drive:
#     MyDrive/PneuCodeIV/smoke/...   <- rehearsal checkpoints, manifest, results
#     MyDrive/PneuCodeIV/full/...    <- real checkpoints, manifest, results
#
# That isolation is not cosmetic. Without it, a 2-epoch smoke model would be written to the
# real checkpoint path and its stage marked "done" in the shared manifest, so the real run
# would SKIP that model and silently report rehearsal numbers as final results.
#
# Only the dataset index, hashes and splits are shared (they are mode-independent), so
# flipping the switch does not re-download or re-hash anything.
# ---------------------------------------------------------------------------------------

RUN_NAME = "smoke" if SMOKE_TEST else "full"
EXTERNAL_SOURCES = [d for d in ("kermany", "rsna", "nih") if d != TRAIN_SOURCE]
print(f"RUN MODE : {RUN_NAME.upper()}")
print(f"DIRECTION: train on {TRAIN_SOURCE.upper()} -> external test on "
      f"{', '.join(s.upper() for s in EXTERNAL_SOURCES)}")
if SMOKE_TEST:
    print("\nRehearsal only. Numbers produced in this mode are NOT paper results --")
    print("2 epochs on a few hundred images cannot support any claim.")
    print("When every section completes without error, set SMOKE_TEST = False and Run all.")
else:
    print("\nFull experiment. Expect multiple sessions; progress is checkpointed to Drive.")
"""

CODE_MOUNT = r"""#@title Mount Drive and define the experiment layout
import os, json, time, hashlib, random, shutil
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    DRIVE_ROOT = Path("/content/drive/MyDrive/PneuCodeIV")
    DATA_ROOT = Path("/content/data")          # local scratch, re-downloadable
else:
    DRIVE_ROOT = Path("./drive_sim/PneuCodeIV")  # local dry-run
    DATA_ROOT = Path("./data")

# Scoped by BOTH mode and direction, so smoke/full x kermany/rsna never collide.
RUN_DIR     = DRIVE_ROOT / RUN_NAME / TRAIN_SOURCE
CKPT_DIR    = RUN_DIR / "checkpoints"
RESULTS_DIR = RUN_DIR / "results"
FIG_DIR     = RUN_DIR / "figures"
LOG_DIR     = RUN_DIR / "logs"
# Shared across modes: the dataset index, hashes and splits are mode-independent, so the
# expensive hashing pass runs once regardless of how often you flip the switch.
CACHE_DIR   = DRIVE_ROOT / "cache"

for d in (CKPT_DIR, RESULTS_DIR, FIG_DIR, CACHE_DIR, LOG_DIR, DATA_ROOT):
    d.mkdir(parents=True, exist_ok=True)

print(f"Run directory : {RUN_DIR}")
print(f"Shared cache  : {CACHE_DIR}")

SEED = 1337
def set_seed(seed=SEED):
    import numpy as np, torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed()
print("Drive root :", DRIVE_ROOT)
print("Data root  :", DATA_ROOT)
"""

CODE_STATE = r"""#@title Resume manifest — the core of timeout safety
class ExperimentState:
    '''Tracks which stages finished, so a re-run after disconnect skips them.

    Writes are atomic (tmp file + os.replace): a session killed mid-write cannot corrupt the
    manifest, which would otherwise silently re-run or silently skip work.
    '''

    def __init__(self, path):
        self.path = Path(path)
        self.state = self._load()

    def _load(self):
        if self.path.exists():
            try:
                return json.loads(self.path.read_text())
            except json.JSONDecodeError:
                bad = self.path.with_suffix(".corrupt")
                shutil.copy(self.path, bad)
                print(f"WARNING: manifest corrupt, backed up to {bad}; starting fresh.")
        return {"stages": {}, "created": time.time()}

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        os.replace(tmp, self.path)

    def is_done(self, stage):
        return self.state["stages"].get(stage, {}).get("status") == "done"

    def mark_done(self, stage, **meta):
        self.state["stages"][stage] = {"status": "done", "ts": time.time(), **meta}
        self._save()

    def reset(self, stage):
        self.state["stages"].pop(stage, None)
        self._save()
        print(f"Stage '{stage}' reset — it will re-run.")

    def summary(self):
        if not self.state["stages"]:
            print("No stages completed yet.")
            return
        print(f"{'stage':<42} {'status':<8} completed")
        print("-" * 78)
        for k, v in self.state["stages"].items():
            ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(v.get("ts", 0)))
            print(f"{k:<42} {v.get('status', '?'):<8} {ts}")

STATE = ExperimentState(RUN_DIR / "state.json")   # mode-scoped, never shared
print(f"Manifest: {STATE.path}\n")
STATE.summary()

# To force a stage to re-run:  STATE.reset("train::wsfnet_full")
# To wipe this mode entirely:  shutil.rmtree(RUN_DIR)   (the other mode is untouched)
"""

CODE_CONFIG = r"""#@title Experiment configuration
from dataclasses import dataclass, field, asdict

@dataclass
class Config:
    img_size: int = 224
    batch_size: int = 32
    epochs: int = 25
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    num_workers: int = 2
    amp: bool = True
    patience: int = 7                  # early stopping
    n_folds: int = 5
    # Independent replicates per model. A controlled test showed RNG-stream shifts alone
    # move AUC by up to 0.0488 -- as large as every effect of interest -- so a single seed
    # cannot separate signal from initialisation luck. Costs n_seeds x training time.
    n_seeds: int = 3
    # Replicates for the 13 timm baselines. Seeds matter most where effects are small --
    # that is the ablation ladder, not the baseline leaderboard. Dropping this to 1 nearly
    # halves the full run; the cost is no seed error bar on the head-to-head comparison.
    n_seeds_baseline: int = 3
    # Scratch-initialised parts (wavelet branch, FAA, heads) learn at this multiple of the
    # base LR. Applied to every model, so baselines get the same head-LR benefit.
    scratch_lr_mult: float = 5.0
    # Spatial backbone of the proposed model. Keep this matched to the strongest baseline:
    # comparing EfficientNet-B0+wavelet against DenseNet121 confounds backbone family with
    # the wavelet contribution, and a reviewer will read the loss as the wavelet's fault.
    backbone: str = "efficientnet_b0"
    wavelet: str = "db2"
    wavelet_levels: int = 2
    # Checkpoint cadence. Colab free sessions die without warning; every-epoch saves cost
    # seconds and save hours.
    save_every_epoch: bool = True
    seed: int = SEED

CFG = Config()

# ---- smoke overrides -------------------------------------------------------------------
# Chosen so every code path executes but nothing takes long. Sample sizes stay above the
# minimum each downstream analysis needs: >=2 classes for AUC, enough test images for a
# non-degenerate confusion matrix, and enough points for t-SNE to fit.
SMOKE = {
    "epochs": 2,
    "n_folds": 2,
    "n_train": 400,
    "n_val": 100,
    "n_test": 100,
    "n_external": 100,
    "n_baselines": 3,
    "corruption_severities": (1, 5),
    "robust_models": 3,
    "tsne_n": 150,
    # 2, not 1: one replicate would leave the whole aggregation path (per-seed files,
    # mean +/- SD, seed-consistency reporting) untested until the real run.
    "n_seeds": 2,
}

if SMOKE_TEST:
    CFG.epochs = SMOKE["epochs"]
    CFG.n_folds = SMOKE["n_folds"]
    CFG.patience = 99          # never early-stop out of a 2-epoch run
    CFG.n_seeds = SMOKE["n_seeds"]

BASELINES = [
    # (display name, timm model id, finetune?)  -- linear probes for the large/foundation encoders
    ("ResNet18",        "resnet18",                    True),
    ("ResNet50",        "resnet50",                    True),
    ("DenseNet121",     "densenet121",                 True),
    ("MobileNetV2",     "mobilenetv2_100",             True),
    ("MobileNetV3",     "mobilenetv3_large_100",       True),
    ("EfficientNet-B0", "efficientnet_b0",             True),
    ("EfficientNetV2",  "tf_efficientnetv2_s",         True),
    ("ViT-B/16",        "vit_base_patch16_224",        False),
    ("Swin-T",          "swin_tiny_patch4_window7_224", False),
    ("DeiT-S",          "deit_small_patch16_224",      False),
    ("ConvNeXt-T",      "convnext_tiny",               False),
    ("EVA-02",          "eva02_base_patch14_224.mim_in22k", False),
    ("DINOv2-B",        "vit_base_patch14_dinov2.lvd142m",  False),
]
# Rad-DINO and BiomedCLIP load from HuggingFace, handled separately in Section 5.

print(json.dumps(asdict(CFG), indent=2))
if SMOKE_TEST:
    print(f"\nSMOKE overrides active: {SMOKE}")
    print(f"Baselines this run: {SMOKE['n_baselines']} of {len(BASELINES)}")
else:
    print(f"\n{len(BASELINES)} timm baselines + Rad-DINO + proposed model and 3 ablations")
"""

CODE_PREFLIGHT = r"""#@title Pre-flight checks — fail here, not three hours in
import torch

checks, warnings_ = [], []

gpu = torch.cuda.is_available()
checks.append(("GPU available", gpu,
               torch.cuda.get_device_name(0) if gpu else "Runtime > Change runtime type > T4 GPU"))
if gpu:
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    checks.append(("VRAM >= 12 GB", vram >= 11.5, f"{vram:.1f} GB"))

try:
    probe = RUN_DIR / ".write_probe"
    probe.write_text("ok"); probe.unlink()
    drive_ok = True; detail = str(RUN_DIR)
except Exception as e:
    drive_ok = False; detail = f"{type(e).__name__}: {e}"
checks.append(("Drive writable", drive_ok, detail))

try:
    import shutil as _sh
    free = _sh.disk_usage("/content" if IN_COLAB else ".").free / 1e9
    checks.append(("Local disk > 10 GB free", free > 10, f"{free:.1f} GB free"))
except Exception:
    pass

for mod in ("timm", "pywt", "sklearn", "statsmodels", "imagehash"):
    try:
        __import__(mod); checks.append((f"import {mod}", True, ""))
    except ImportError as e:
        checks.append((f"import {mod}", False, str(e)))

print(f"{'check':<28} {'result':<8} detail")
print("-" * 78)
failed = 0
for name, ok, detail in checks:
    print(f"{name:<28} {'OK' if ok else 'FAIL':<8} {detail}")
    failed += (not ok)

if failed:
    print(f"\n{failed} pre-flight check(s) failed. Fix these before continuing —")
    print("they will not resolve themselves partway through training.")
else:
    print(f"\nAll pre-flight checks passed. Mode: {RUN_NAME.upper()}")
"""

MD_DATA = r"""## 2. Datasets

| Dataset | Population | Labels | Patient IDs | Source |
|---|---|---|---|---|
| **Kermany** Chest X-Ray Pneumonia | Pediatric 1–5, Guangzhou | Clinical diagnosis | **No** | Kaggle `paultimothymooney/chest-xray-pneumonia` |
| **RSNA** Pneumonia Detection Challenge | Adult, NIH Clinical Center | **Radiologist-annotated** | **Yes** | Kaggle `c/rsna-pneumonia-detection-challenge` |
| **NIH ChestX-ray14** (sample) | Adult, NIH | NLP-mined from reports | Yes | Kaggle `nih-chest-xrays/sample` |

Whichever dataset `TRAIN_SOURCE` names becomes train/val/test; the other two become independent
external test sets, reported **separately**.

**Two caveats that must appear in the manuscript:**

- **RSNA is drawn from NIH CXR8** (Shih et al., doi:10.1148/ryai.2019180041 — 30,000 images from
  the 112,120-image collection), so RSNA↔NIH is *not* a cross-institution test. The genuine shift
  here is **pediatric ↔ adult**, the shift under which Xin et al. measured AUC 0.95 → 0.54
  (doi:10.1007/s10140-021-01954-x). Near-duplicate detection across datasets (Section 2) removes
  any image the two actually share.
- **Kermany has no patient IDs**, so that direction can only use image-level splits and its
  in-distribution scores are optimistically biased. The RSNA direction uses genuine patient-level
  splits, which is precisely why running both matters: it brackets the leakage effect rather than
  leaving it unquantified.

Set your Kaggle credentials below. Get `kaggle.json` from Kaggle → Account → Create New API Token.
"""

CODE_KAGGLE = r"""#@title Kaggle credentials + live authentication check
KAGGLE_JSON = DRIVE_ROOT / "kaggle.json"

if not KAGGLE_JSON.exists():
    print("kaggle.json not found in Drive.")
    print(f"Upload it once to: {KAGGLE_JSON}")
    if IN_COLAB:
        from google.colab import files
        up = files.upload()
        if "kaggle.json" in up:
            KAGGLE_JSON.write_bytes(up["kaggle.json"])
            print("Saved to Drive — you will not be asked again.")

if KAGGLE_JSON.exists():
    # Different kaggle CLI versions look in different places. Write both, and also export the
    # env vars, which take precedence over either file and sidestep the whole question.
    for d in ("~/.kaggle", "~/.config/kaggle"):
        dd = os.path.expanduser(d)
        os.makedirs(dd, exist_ok=True)
        shutil.copy(KAGGLE_JSON, os.path.join(dd, "kaggle.json"))
        os.chmod(os.path.join(dd, "kaggle.json"), 0o600)

    _cred = json.loads(KAGGLE_JSON.read_text())
    os.environ["KAGGLE_USERNAME"] = _cred.get("username", "")
    os.environ["KAGGLE_KEY"] = _cred.get("key", "")
    print(f"Kaggle API configured for user: {_cred.get('username')}")
    print("NOTE: competition rules must be accepted by THIS account. If you accepted them")
    print("      while signed in as a different user, the download will 403.")

    v = subprocess.run("kaggle --version", shell=True, capture_output=True, text=True)
    print("CLI:", (v.stdout or v.stderr).strip())

    auth = subprocess.run("kaggle competitions list -s pneumonia",
                          shell=True, capture_output=True, text=True)
    if auth.returncode == 0:
        print("Authentication OK.")
    else:
        print("AUTHENTICATION FAILED — the token itself is not working:")
        print((auth.stderr or auth.stdout)[:800])
"""

CODE_DOWNLOAD = r"""#@title Download datasets (skipped if already present)
def sh(cmd):
    print("$", cmd)
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)

KERMANY_DIR = DATA_ROOT / "kermany"
RSNA_DIR    = DATA_ROOT / "rsna"
NIH_DIR     = DATA_ROOT / "nih_sample"

RSNA_COMP = "rsna-pneumonia-detection-challenge"


# Set once a 429 survives the backoff. A rate limit lasts minutes to hours, so every later
# Kaggle call this session tries once instead of re-paying two minutes of backoff per source.
KAGGLE_RATE_LIMITED = False


def _is_429(text):
    return "429" in text or "too many requests" in text.lower()


def kaggle_fetch(cmd, what):
    '''Run one Kaggle CLI download. Retries rate limits / network drops, prints the CLI's own
    output and a diagnosis on failure, and returns True/False -- never raises.'''
    global KAGGLE_RATE_LIMITED
    tries = 1 if KAGGLE_RATE_LIMITED else 3
    for attempt in range(tries):
        r = sh(cmd)
        combined = (r.stdout or "") + (r.stderr or "")
        low = combined.lower()
        if r.returncode == 0:
            return True
        if not (_is_429(combined) or "timeout" in low or "connection" in low):
            break
        if attempt + 1 < tries:
            wait = 20 * (attempt + 1)
            print(f"  {what}: transient failure; retrying in {wait}s [{attempt + 1}/{tries}]")
            time.sleep(wait)
    if _is_429(combined):
        if KAGGLE_RATE_LIMITED:
            print(f"  {what}: still rate-limited (429) -- skipping; the gate decides if it matters")
            return False
        KAGGLE_RATE_LIMITED = True
    print(f"\n--- kaggle CLI output for {what} (verbatim) ---")
    print(combined.strip()[:2000] or "(no output captured)")
    print("--- end ---\n")
    cause, steps = _diagnose_kaggle_error(combined)
    print("DIAGNOSIS:", cause)
    for line in steps:
        print("  -", line)
    return False


def download_kermany():
    if (KERMANY_DIR / "chest_xray").exists():
        print("Kermany already present."); return True
    KERMANY_DIR.mkdir(parents=True, exist_ok=True)
    kaggle_fetch(f"kaggle datasets download -d paultimothymooney/chest-xray-pneumonia "
                 f"-p {KERMANY_DIR} --unzip", "Kermany")
    ok = (KERMANY_DIR / "chest_xray").exists()
    print("Kermany ready." if ok else "Kermany NOT available this session.")
    return ok

def download_nih_sample():
    if (NIH_DIR / "sample").exists() or list(NIH_DIR.glob("**/*.png"))[:1]:
        print("NIH sample already present."); return True
    NIH_DIR.mkdir(parents=True, exist_ok=True)
    kaggle_fetch(f"kaggle datasets download -d nih-chest-xrays/sample -p {NIH_DIR} --unzip",
                 "NIH sample")
    ok = bool(list(NIH_DIR.glob("**/*.png"))[:1])
    print("NIH sample ready." if ok else "NIH sample NOT available this session.")
    return ok

RSNA_PNG_DIR = DATA_ROOT / "rsna_png"
# Converted PNGs are cached to Drive as ONE tar, not ~10k loose files. Drive FUSE is slow per
# file but fine for a single large sequential read, so this turns a 3.7 GB Kaggle download plus
# 10k DICOM conversions into a ~1-minute extract on every session after the first.
RSNA_PNG_TAR = CACHE_DIR / "rsna_png.tar"


def pack_rsna_png_cache():
    '''Archive the converted PNGs to Drive so the next session need not rebuild them.

    Uses Python's tarfile rather than shelling out: no shell quoting, no path-parsing quirks,
    and it works the same on any platform. The write is atomic (tmp + os.replace), so a session
    killed mid-pack cannot leave a truncated archive that a later run would trust.
    '''
    import tarfile
    pngs = sorted(RSNA_PNG_DIR.glob("*.png"))
    if not pngs:
        return False
    tmp = Path(str(RSNA_PNG_TAR) + ".tmp")
    try:
        with tarfile.open(tmp, "w") as tf:
            for q in pngs:
                tf.add(q, arcname=q.name)
        os.replace(tmp, RSNA_PNG_TAR)
    except Exception as e:
        print(f"  (could not pack PNG cache: {type(e).__name__}: {e})")
        tmp.unlink(missing_ok=True)
        return False
    print(f"  cached {len(pngs)} PNGs to Drive: {RSNA_PNG_TAR.name} "
          f"({RSNA_PNG_TAR.stat().st_size / 1e6:.0f} MB) -- next session restores in seconds")
    return True


def restore_rsna_png_cache():
    '''Extract the Drive PNG archive back to local scratch. Returns how many landed.'''
    import tarfile
    if not RSNA_PNG_TAR.exists():
        return 0
    RSNA_PNG_DIR.mkdir(parents=True, exist_ok=True)
    before = len(list(RSNA_PNG_DIR.glob("*.png")))
    print(f"  restoring PNG cache from Drive ({RSNA_PNG_TAR.stat().st_size / 1e6:.0f} MB)...")
    try:
        with tarfile.open(RSNA_PNG_TAR, "r") as tf:
            # Only plain .png members, no paths: an archive is untrusted input and a member
            # named "../x" would otherwise write outside the target directory.
            for m in tf:
                if not (m.isfile() and m.name.endswith(".png") and "/" not in m.name
                        and not m.name.startswith("..")):
                    continue
                # tmp + rename per file: a session killed mid-restore must not leave a
                # truncated PNG under its final name, which a later DataLoader would trust.
                tmp = RSNA_PNG_DIR / (m.name + ".part")
                with tf.extractfile(m) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.replace(tmp, RSNA_PNG_DIR / m.name)
    except Exception as e:
        print(f"  (PNG cache unreadable: {type(e).__name__}: {e}) -- discarded; "
              "falling back to DICOM")
        RSNA_PNG_TAR.unlink(missing_ok=True)   # never let a bad archive block a re-download
        return 0
    gained = len(list(RSNA_PNG_DIR.glob("*.png"))) - before
    print(f"  restored {gained} PNGs from the Drive cache")
    return gained


def rsna_pngs_restorable():
    '''True when every RSNA image the cached index references is on local disk -- restoring
    the Drive PNG archive first if needed. Then the 3.7 GB DICOM archive is not needed at all,
    and not re-pulling it every session is what keeps Kaggle from rate-limiting the account.'''
    idx_csv = CACHE_DIR / "image_index.csv"
    if not (idx_csv.exists() and STATE.is_done("data::index")):
        return False                      # first build: the DICOMs are genuinely needed
    try:
        import pandas as pd
        rs = pd.read_csv(idx_csv, usecols=["dataset", "path"])
        rs = rs.loc[rs["dataset"] == "rsna", "path"]
    except Exception:
        return False
    if rs.empty:
        return False
    if not rs.map(os.path.exists).all() and RSNA_PNG_TAR.exists():
        restore_rsna_png_cache()
    return bool(rs.map(os.path.exists).all())

def _diagnose_kaggle_error(text):
    '''Map the CLI's actual message to the actual cause. Guessing wastes hours.'''
    t = (text or "").lower()
    if "403" in t or "forbidden" in t or "accept" in t and "rule" in t:
        return ("403 Forbidden — rules not accepted BY THIS ACCOUNT.",
                [f"Open https://www.kaggle.com/competitions/{RSNA_COMP}/rules while signed in",
                 f"as '{os.environ.get('KAGGLE_USERNAME', '?')}' (the token's account), click",
                 "'I Understand and Accept', then re-run this cell.",
                 "If you accepted as a different user, regenerate kaggle.json from that account."])
    if "429" in t or "too many requests" in t:
        return ("429 Too Many Requests — Kaggle is rate-limiting this account.",
                ["This is a quota, not a configuration problem: too many downloads from this",
                 "account in a short time (usually the 3.7 GB RSNA archive being re-pulled",
                 "after session resets). It clears on its own, typically within minutes to",
                 "a few hours. Further Kaggle calls this session will try once, not wait.",
                 "You do NOT need to sit and wait: Section 20 (label provenance) reads cached",
                 "checkpoints and NIH images only, never an RSNA training image. The integrity",
                 "gate below will say whether the missing files actually block this session.",
                 "Once it succeeds once, the PNGs are archived to Drive and this stops recurring."])
    if "401" in t or "unauthorized" in t:
        return ("401 Unauthorized — the API token is invalid or revoked.",
                ["Kaggle > Settings > API > 'Expire Token', then 'Create New Token',",
                 f"and replace {KAGGLE_JSON}."])
    if "404" in t or "not found" in t:
        return ("404 — competition slug not found.",
                ["The CLI may be outdated. Run: pip install -q --upgrade kaggle"])
    if "no space" in t or "disk" in t:
        return ("Out of disk space (the archive is ~3.7 GB, ~12 GB unpacked).",
                ["Free space on /content or restart the runtime."])
    if "connection" in t or "timeout" in t or "ssl" in t:
        return ("Network failure mid-transfer.", ["Just re-run the cell; it resumes."])
    return ("Unrecognised failure.", ["Read the raw output above — it is the ground truth."])


def download_rsna():
    if list(RSNA_DIR.glob("**/*.dcm"))[:1]:
        print("RSNA already present."); return True
    if rsna_pngs_restorable():
        print("RSNA: every converted PNG is available from the Drive archive -- the 3.7 GB "
              "DICOM download is not needed.")
        return True
    RSNA_DIR.mkdir(parents=True, exist_ok=True)

    # A 429 is transient, so retry with backoff before declaring failure. Three short waits
    # cost two minutes and often clear a soft rate limit.
    global KAGGLE_RATE_LIMITED
    tries = 1 if KAGGLE_RATE_LIMITED else 3
    for attempt in range(tries):
        r = sh(f"kaggle competitions download -c {RSNA_COMP} -p {RSNA_DIR}")
        combined = (r.stdout or "") + (r.stderr or "")
        if r.returncode == 0 or not _is_429(combined):
            break
        if attempt + 1 < tries:
            wait = 20 * (attempt + 1)
            print(f"  rate-limited (429); retrying in {wait}s [{attempt + 1}/{tries}]")
            time.sleep(wait)
    if r.returncode != 0 and _is_429(combined):
        if KAGGLE_RATE_LIMITED:
            print("  RSNA: still rate-limited (429) -- skipping; the gate decides if it matters")
            return False
        KAGGLE_RATE_LIMITED = True

    if r.returncode != 0:
        # Print the REAL error. A previous version of this cell swallowed it and asserted
        # "you must accept the rules", which sent users chasing a setting that was already correct.
        print("\n--- kaggle CLI output (verbatim) ---")
        print(combined.strip()[:2000] or "(no output captured)")
        print("--- end ---\n")
        cause, steps = _diagnose_kaggle_error(combined)
        print("DIAGNOSIS:", cause)
        for s in steps:
            print("  -", s)

        print("\nTrying kagglehub as a fallback (different auth path)...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=False)
            import kagglehub
            p = kagglehub.competition_download(RSNA_COMP)
            print("kagglehub succeeded:", p)
            for item in Path(p).iterdir():
                dest = RSNA_DIR / item.name
                if not dest.exists():
                    (shutil.copytree if item.is_dir() else shutil.copy2)(item, dest)
        except Exception as e:
            print(f"kagglehub also failed: {type(e).__name__}: {e}")
            print("\nContinuing with Kermany + NIH. RSNA is optional but STRONGLY recommended:")
            print("it is the only adult source here with patient IDs and radiologist labels.")
            return False

    zips = list(RSNA_DIR.glob("*.zip"))
    if zips:
        print(f"Unpacking {len(zips)} archive(s)...")
        u = sh(f"cd {RSNA_DIR} && unzip -q -o '*.zip' && rm -f *.zip")
        if u.returncode != 0:
            print("Unzip failed:", (u.stderr or "")[:500])
            return False

    n = len(list(RSNA_DIR.glob("**/*.dcm")))
    print(f"RSNA ready: {n} DICOM files")
    return n > 0

if not STATE.is_done("data::download"):
    download_kermany()
    download_nih_sample()
    download_rsna()
    STATE.mark_done("data::download")
else:
    print("Download stage already complete (per manifest).")
    # Local disk is wiped on reconnect even though the manifest persists, so verify EACH
    # source independently. Checking only Kermany was a real bug: when Kermany survived but
    # the RSNA DICOMs did not, nothing re-downloaded, the PNG repair had no source to
    # regenerate from, and the first failure surfaced hours later inside a figure.
    refetch = {}
    if not (KERMANY_DIR / "chest_xray").exists():
        refetch["kermany"] = download_kermany()
    if not list(NIH_DIR.glob("**/*.png"))[:1]:
        refetch["nih"] = download_nih_sample()
    if not list(RSNA_DIR.glob("**/*.dcm"))[:1]:
        refetch["rsna"] = download_rsna()
    if not refetch:
        print("  all local sources present")
    for k, ok in refetch.items():
        print(f"  {k:<8} {'restored' if ok else 'NOT restored -- the integrity gate decides if this blocks'}")
"""

CODE_INDEX = r"""#@title Build a unified image index with de-duplication
import numpy as np, pandas as pd
from PIL import Image
import imagehash

def md5_of(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()

def index_kermany():
    rows = []
    for split in ("train", "val", "test"):
        for cls, label in (("NORMAL", 0), ("PNEUMONIA", 1)):
            for p in (KERMANY_DIR / "chest_xray" / split / cls).glob("*.jpeg"):
                rows.append({"path": str(p), "label": label, "orig_split": split,
                             "dataset": "kermany", "population": "pediatric"})
    return pd.DataFrame(rows)

def index_nih_sample():
    csvs = list(NIH_DIR.glob("**/sample_labels.csv"))
    if not csvs:
        return pd.DataFrame()
    df = pd.read_csv(csvs[0])
    img_dirs = {p.name: p for p in NIH_DIR.glob("**/images/*.png")}
    rows = []
    for _, r in df.iterrows():
        p = img_dirs.get(r["Image Index"])
        if p is None:
            continue
        findings = str(r["Finding Labels"])
        # Binary target: Pneumonia vs No Finding. Ambiguous multi-finding rows are dropped rather
        # than forced into a class, because that would inject label noise into external validation.
        if findings == "No Finding":
            label = 0
        elif "Pneumonia" in findings:
            label = 1
        else:
            continue
        rows.append({"path": str(p), "label": label, "orig_split": "external",
                     "dataset": "nih", "population": "adult",
                     "patient_id": r.get("Patient ID"), "age": r.get("Patient Age"),
                     "sex": r.get("Patient Gender")})
    return pd.DataFrame(rows)



def index_rsna(max_per_class=None):
    '''RSNA: DICOM -> PNG, with radiologist labels and patient IDs.

    RSNA matters more than its size suggests. It is the only adult source here with
    (a) radiologist-annotated labels rather than NLP-mined ones, and (b) patient IDs, which
    are what make patient-level splits possible.

    Label mapping (deliberately conservative):
        Target == 1                      -> pneumonia (1)
        class == "Normal"                -> normal (0)
        "No Lung Opacity / Not Normal"   -> DROPPED, not forced into a class
    That middle class is abnormal-but-not-pneumonia; folding it into "normal" would inject
    label noise into the very set we use to measure generalisation.
    '''
    lab_csv = next(iter(RSNA_DIR.glob("**/stage_2_train_labels.csv")), None)
    cls_csv = next(iter(RSNA_DIR.glob("**/stage_2_detailed_class_info.csv")), None)
    img_dirs = [p for p in RSNA_DIR.glob("**/stage_2_train_images") if p.is_dir()]
    if lab_csv is None or not img_dirs:
        print("RSNA not available — skipping (download failed or was declined).")
        return pd.DataFrame()

    lab = pd.read_csv(lab_csv).drop_duplicates("patientId")   # one row per patient
    if cls_csv is not None:
        cls = pd.read_csv(cls_csv).drop_duplicates("patientId")
        lab = lab.merge(cls, on="patientId", how="left")
        keep = (lab["Target"] == 1) | (lab["class"] == "Normal")
        dropped = (~keep).sum()
        lab = lab[keep]
        print(f"RSNA: dropped {dropped} ambiguous 'No Lung Opacity / Not Normal' studies")
    lab["label"] = lab["Target"].astype(int)

    # More images when RSNA is the training source; a smaller balanced slice suffices when it
    # is only an external test set (3000 positives already give a tight AUC CI).
    if max_per_class is None:
        max_per_class = 5000 if TRAIN_SOURCE == "rsna" else 3000
    balanced = pd.concat([g.sample(min(max_per_class, len(g)), random_state=CFG.seed)
                          for _, g in lab.groupby("label")])
    print(f"RSNA: converting {len(balanced)} DICOM -> PNG "
          f"({balanced['label'].value_counts().to_dict()})")

    import pydicom
    RSNA_PNG_DIR.mkdir(parents=True, exist_ok=True)
    src = img_dirs[0]
    rows, done, failed, first_errors = [], 0, 0, []
    for _, r in balanced.iterrows():
        pid = r["patientId"]
        out = RSNA_PNG_DIR / f"{pid}.png"
        if not out.exists():                          # resumable across sessions
            try:
                arr = pydicom.dcmread(str(src / f"{pid}.dcm")).pixel_array
                # np.ptp(arr), NOT arr.ptp(): the ndarray METHOD was removed in NumPy 2.0.
                # Colab ships NumPy 2.x, so arr.ptp() raises AttributeError on every single
                # file. A previous version used the method and silently lost all 6000 images.
                rng_ = float(np.ptp(arr))
                arr = ((arr - arr.min()) / (rng_ if rng_ > 0 else 1.0) * 255).astype(np.uint8)
                Image.fromarray(arr).save(out)
            except Exception as e:
                failed += 1
                if len(first_errors) < 3:             # surface the CAUSE, never just a count
                    first_errors.append(f"{type(e).__name__}: {e}")
                continue
        rows.append({"path": str(out), "label": int(r["label"]), "orig_split": "pool",
                     "dataset": "rsna", "population": "adult", "patient_id": pid})
        done += 1
        if done % 1000 == 0:
            print(f"  {done}/{len(balanced)}")

    if failed:
        print(f"  {failed}/{len(balanced)} DICOM files failed. First errors:")
        for e in first_errors:
            print("    ", e)
    if done == 0:
        # A 100% failure rate is never "a few corrupt files" -- it is one systematic bug
        # affecting every image. Refusing to continue quietly is the whole point.
        raise RuntimeError(
            f"Every RSNA DICOM failed to convert ({failed} attempted). This is systematic, "
            "not data corruption. Common causes: (1) NumPy 2.x removed ndarray.ptp(); "
            "(2) compressed transfer syntax needing pylibjpeg or gdcm — "
            "run: pip install pylibjpeg pylibjpeg-libjpeg python-gdcm. "
            f"First errors: {first_errors}"
        )
    print(f"RSNA: {done} images converted successfully")
    return pd.DataFrame(rows)


def phash_clusters(hashes, max_hamming=5, n_bands=6):
    '''Near-duplicate clusters under Hamming distance, without O(n^2) comparisons.

    Exact-equality de-duplication (what an earlier version did) misses the failure mode that
    actually matters: the same radiograph re-encoded, resized or re-windowed. Those differ in a
    few bits, so they survive exact matching and quietly inflate results.

    Banding is exact, not approximate: splitting 64 bits into 6 bands means at most 5 differing
    bits can contaminate at most 5 bands, so any true pair within Hamming <= 5 shares at least
    one band exactly. Comparing only within bands is therefore lossless for this threshold.
    '''
    idx = [i for i, h in enumerate(hashes) if isinstance(h, str) and len(h) == 16]
    ints = {i: int(hashes[i], 16) for i in idx}

    edges, bounds = [], np.linspace(0, 64, n_bands + 1).astype(int)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        width = int(hi - lo)
        mask = ((1 << width) - 1) << int(lo)
        buckets = {}
        for i in idx:
            buckets.setdefault(ints[i] & mask, []).append(i)
        for group in buckets.values():
            if len(group) < 2 or len(group) > 500:   # runaway bucket = uninformative band
                continue
            for a in range(len(group)):
                for b in range(a + 1, len(group)):
                    i, j = group[a], group[b]
                    if bin(ints[i] ^ ints[j]).count("1") <= max_hamming:
                        edges.append((i, j))

    parent = {i: i for i in idx}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    clusters = {}
    for i in idx:
        clusters.setdefault(find(i), []).append(i)
    return {r: m for r, m in clusters.items() if len(m) > 1}

INDEX_CSV = CACHE_DIR / "image_index.csv"

def repair_missing_files(index, verbose=True, strict=False):
    '''Regenerate derived files that a new Colab session wiped.

    THE BUG THIS FIXES. DATA_ROOT is local scratch and vanishes when the runtime restarts; the
    index that references it lives on Drive and does not. A resumed run therefore holds an index
    full of paths to files that no longer exist. Because the index is cached, index_rsna() is
    skipped and the DICOM->PNG conversion never re-runs.

    The failure surfaces as FileNotFoundError inside a DataLoader worker, during EXTERNAL
    evaluation -- i.e. after the model has already been trained. Hours of GPU time, then a crash
    on a missing file. Checking here costs a second and fails (or repairs) before any training.

    PNGs stay on local disk for training (10k small files over Drive FUSE would make every
    epoch I/O-bound), but are ALSO archived to Drive as a single tar. Restore order is therefore:
    Drive tar (seconds) -> DICOM conversion (minutes) -> re-download DICOMs (tens of minutes).
    '''
    exists = index["path"].map(os.path.exists)
    missing = index[~exists]
    if missing.empty:
        if verbose:
            print(f"Integrity check: all {len(index)} indexed files present.")
        return 0

    print(f"INTEGRITY: {len(missing)}/{len(index)} indexed files are missing "
          "(local scratch was wiped by a session restart).")
    print(missing.groupby("dataset").size().to_frame("missing").to_string())

    # Cheapest restore first: a single sequential read from Drive beats re-downloading 3.7 GB
    # and re-decoding 10k DICOMs.
    if (missing.dataset == "rsna").any() and restore_rsna_png_cache():
        missing = index[~index["path"].map(os.path.exists)]
        if missing.empty:
            print("  All files restored from the Drive PNG cache.")
            return 0

    rsna_missing = missing[missing.dataset == "rsna"]
    if len(rsna_missing):
        img_dirs = [p for p in RSNA_DIR.glob("**/stage_2_train_images") if p.is_dir()]
        if not img_dirs:
            print("  RSNA DICOMs are also gone. Re-run the download cell first:")
            print("    STATE.reset('data::download')")
        else:
            import pydicom
            src = img_dirs[0]
            RSNA_PNG_DIR.mkdir(parents=True, exist_ok=True)
            ok, fail, errs = 0, 0, []
            print(f"  Regenerating {len(rsna_missing)} RSNA PNGs from DICOM...")
            for n, (_, r) in enumerate(rsna_missing.iterrows(), 1):
                pid = r.get("patient_id")
                if not isinstance(pid, str) or not pid:
                    pid = Path(r["path"]).stem
                try:
                    arr = pydicom.dcmread(str(src / f"{pid}.dcm")).pixel_array
                    rng_ = float(np.ptp(arr))
                    arr = ((arr - arr.min()) / (rng_ if rng_ > 0 else 1.0) * 255).astype(np.uint8)
                    Image.fromarray(arr).save(r["path"])
                    ok += 1
                except Exception as e:
                    fail += 1
                    if len(errs) < 3:
                        errs.append(f"{type(e).__name__}: {e}")
                if n % 2000 == 0:
                    print(f"    {n}/{len(rsna_missing)}")
            print(f"  RSNA: regenerated {ok}, failed {fail}")
            if ok:
                pack_rsna_png_cache()
            for e in errs:
                print("    ", e)

    still = index[~index["path"].map(os.path.exists)]
    if len(still):
        print(f"  STILL MISSING: {len(still)}")
        print(still.groupby("dataset").size().to_frame("missing").to_string())
        print("  For kermany/nih, re-run the download cell: STATE.reset('data::download')")
        if strict:
            raise FileNotFoundError(
                f"{len(still)} indexed images could not be restored "
                f"({still.groupby('dataset').size().to_dict()}). Continuing would fail later "
                "inside a figure or a DataLoader worker with an opaque error. Re-run the "
                "download cell with STATE.reset('data::download'), then re-run this cell.")
    else:
        print("  All files restored — safe to continue.")
    return len(missing) - len(still)


if INDEX_CSV.exists() and STATE.is_done("data::index"):
    index = pd.read_csv(INDEX_CSV)
    print(f"Loaded cached index: {len(index)} images")
    repair_missing_files(index)
else:
    parts = [index_kermany(), index_nih_sample(), index_rsna()]
    index = pd.concat([p for p in parts if len(p)], ignore_index=True)
    print(f"Indexed {len(index)} images before de-duplication")

    # MD5 catches byte-identical files; perceptual hash catches re-encoded/resized duplicates,
    # which is the failure mode that actually inflates results in assembled CXR corpora.
    print("Hashing (MD5 + pHash)...")
    md5s, phashes = [], []
    for p in index["path"]:
        md5s.append(md5_of(p))
        try:
            phashes.append(str(imagehash.phash(Image.open(p).convert("L"))))
        except Exception:
            phashes.append(None)
    index["md5"] = md5s
    index["phash"] = phashes

    before = len(index)
    index = index.drop_duplicates(subset=["md5"]).reset_index(drop=True)
    print(f"  MD5 duplicates removed: {before - len(index)}")

    before = len(index)
    drop_idx = set()
    for _, members in phash_clusters(index["phash"].tolist(), max_hamming=5).items():
        by_ds = {}
        for m in members:
            by_ds.setdefault(index.iloc[m]["dataset"], []).append(m)
        for same in by_ds.values():          # within-dataset duplicates: keep one
            drop_idx.update(same[1:])
    index = index.drop(index.index[list(drop_idx)]).reset_index(drop=True)
    print(f"  pHash near-duplicates removed (Hamming<=5, within dataset): {before - len(index)}")

    index.to_csv(INDEX_CSV, index=False)
    STATE.mark_done("data::index", n_images=len(index))

print(index.groupby(["dataset", "population", "label"]).size().to_frame("n"))
"""

CODE_CROSSDUP = r"""#@title Cross-dataset leakage check
# Duplicates ACROSS datasets are the dangerous kind: an image in both the training pool and the
# external set turns external validation into a memorisation test.
# This check is no longer hypothetical now that RSNA is indexed: the RSNA challenge set is
# 30,000 images drawn from the NIH CXR8 collection (Shih et al., doi:10.1148/ryai.2019180041),
# so RSNA and the NIH sample can contain the SAME radiograph. Any overlap between two sets we
# call "external" would double-count the same images.
clusters = phash_clusters(index["phash"].tolist(), max_hamming=5)
cross, drop_rows = 0, []
for _, members in clusters.items():
    ds = {index.iloc[m]["dataset"] for m in members}
    if len(ds) > 1:
        cross += 1
        # Keep the training-pool copy; drop external copies so external validation is honest.
        keep_pref = ["kermany", "rsna", "nih"]
        members_sorted = sorted(members,
                                key=lambda m: keep_pref.index(index.iloc[m]["dataset"])
                                if index.iloc[m]["dataset"] in keep_pref else 99)
        drop_rows += members_sorted[1:]

print(f"Cross-dataset near-duplicate clusters (Hamming<=5): {cross}")
if drop_rows:
    index = index.drop(index.index[drop_rows]).reset_index(drop=True)
    index.to_csv(INDEX_CSV, index=False)
    print(f"Dropped {len(drop_rows)} duplicated rows across datasets.")
    print(index.groupby(['dataset', 'label']).size().to_frame('n'))
else:
    print("Clean — no cross-dataset leakage detected.")
"""

CODE_INTEGRITY_GATE = r"""#@title Integrity gate — scope-aware, runs BEFORE anything opens an image
ALLOW_MISSING_IMAGES = False  #@param {type:"boolean"}

# Local scratch is wiped on every new Colab session while the Drive-cached index survives, so a
# resumed run holds an index full of paths to files that no longer exist. This gate runs before
# the first figure so the failure is legible rather than an opaque PIL error three cells later.
#
# It is SCOPE-AWARE on purpose. Not every session reads every image: once training is complete,
# Section 20 reads cached checkpoints and its own NIH arms and never opens an RSNA training
# image. Blocking such a session on files it will not touch is a false alarm -- and a costly one
# when the source is rate-limited and cannot be re-fetched on demand.

def _missing_now():
    return index[~index["path"].map(os.path.exists)]

_stages = STATE.state.get("stages", {})
_train_keys = [k for k in _stages if k.startswith("train::")]
_cv_keys = [k for k in _stages if k.startswith("cv::")]
_training_complete = bool(_train_keys) and all(
    _stages[k].get("status") == "done" for k in _train_keys)
_cv_complete = bool(_cv_keys) and all(_stages[k].get("status") == "done" for k in _cv_keys)
_robust_done = STATE.is_done("robustness")

# Splits whose IMAGE FILES will actually be opened this session.
_required = set()
if not _training_complete:
    _required |= {"train", "val"}        # training iterates these
if not _cv_complete:
    _required |= {"train", "val", "test"}  # cross-validation refits on the pooled source
if not _robust_done:
    _required |= {"test"}                # the corruption suite re-reads the test images

_missing = _missing_now()
if len(_missing):
    print(f"{len(_missing)} of {len(index)} indexed files are missing. Repairing...")
    print(_missing.groupby(["dataset", "split"]).size().to_frame("missing").to_string())

    repair_missing_files(index, strict=False)          # Drive PNG cache, then DICOM conversion

    if len(_missing_now()):
        print("")
        print("Source archives are missing as well -- re-fetching automatically.")
        STATE.reset("data::download")
        download_kermany()
        download_nih_sample()
        download_rsna()
        STATE.mark_done("data::download")
        repair_missing_files(index, strict=False)

_still = _missing_now()
if len(_still):
    _blocking = _still[_still["split"].isin(_required)]
    print("")
    print("=" * 74)
    print(f"{len(_still)} file(s) could not be restored.")
    print(_still.groupby(["dataset", "split"]).size().to_frame("missing").to_string())
    print(f"Splits this session will actually read: {sorted(_required) or 'none'}")
    print(f"  training complete: {_training_complete} | CV complete: {_cv_complete} | "
          f"robustness done: {_robust_done}")
    if len(_blocking) and not ALLOW_MISSING_IMAGES:
        print("=" * 74)
        raise FileNotFoundError(
            f"{len(_blocking)} missing file(s) are in splits this session MUST read "
            f"({sorted(set(_blocking['split']))}). Continuing would crash inside a DataLoader "
            "worker. If the source is rate-limited, wait and re-run; the gate retries "
            "automatically. To proceed anyway and skip the affected cells, set "
            "ALLOW_MISSING_IMAGES = True above.")
    print("NOT BLOCKING: none of the missing files belong to a split this session reads.")
    print("Cells that open these images (some figures, the corruption suite) will SKIP and")
    print("say so. Cached predictions, checkpoints and Section 20 are unaffected.")
    print("=" * 74)
    IMAGES_AVAILABLE = False
else:
    print(f"Integrity gate: all {len(index)} indexed files present.")
    IMAGES_AVAILABLE = True
    if list(RSNA_PNG_DIR.glob("*.png")) and not RSNA_PNG_TAR.exists():
        pack_rsna_png_cache()   # seed the Drive cache so the next session restores in seconds

print(f"  files per dataset: {index.groupby('dataset').size().to_dict()}")
"""

CODE_SPLITS = r"""#@title Splits — patient-level wherever patient IDs exist
from sklearn.model_selection import train_test_split, StratifiedKFold, GroupShuffleSplit

SPLIT_CSV = CACHE_DIR / f"splits_{TRAIN_SOURCE}.csv"   # direction-specific, never shared


def assign_splits(idx, source, seed=CFG.seed):
    '''Split `source` into train/val/test; every other dataset becomes external.

    Uses GroupShuffleSplit on patient_id when available. This is the difference between a
    defensible result and an inflated one: with image-level splits, several radiographs of the
    same patient land in both train and test, and the model is scored partly on memorisation.
    RSNA ships patientId, so the RSNA direction gets genuine patient-level separation.
    Kermany ships none, so its direction cannot -- which is itself a finding worth reporting.
    '''
    idx = idx.copy()
    idx["split"] = "external"
    src = idx[idx.dataset == source]
    if len(src) == 0:
        raise RuntimeError(
            f"TRAIN_SOURCE='{source}' has no indexed images. "
            "For 'rsna', check that the DICOM conversion succeeded in the previous cell."
        )

    has_pid = "patient_id" in src.columns and src["patient_id"].notna().all()

    if has_pid:
        groups = src["patient_id"].astype(str)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        tr_pos, rest_pos = next(gss.split(src, src["label"], groups=groups))
        rest = src.iloc[rest_pos]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
        va_pos, te_pos = next(gss2.split(rest, rest["label"],
                                         groups=rest["patient_id"].astype(str)))
        idx.loc[src.index[tr_pos], "split"] = "train"
        idx.loc[rest.index[va_pos], "split"] = "val"
        idx.loc[rest.index[te_pos], "split"] = "test"
    else:
        # Kermany's official val split is 16 images -- far too small for early stopping or
        # threshold selection, a well-documented flaw. Re-split from pooled train+val, but
        # keep the official test set so numbers stay comparable with the literature.
        if "orig_split" in src.columns and (src["orig_split"] == "test").any():
            pool = src[src.orig_split.isin(["train", "val"])]
            test = src[src.orig_split == "test"]
        else:
            pool, test = train_test_split(src, test_size=0.15, stratify=src["label"],
                                          random_state=seed)
        tr, va = train_test_split(pool, test_size=0.15, stratify=pool["label"],
                                  random_state=seed)
        idx.loc[tr.index, "split"] = "train"
        idx.loc[va.index, "split"] = "val"
        idx.loc[test.index, "split"] = "test"
    return idx, has_pid


if SPLIT_CSV.exists() and STATE.is_done("data::splits"):
    index = pd.read_csv(SPLIT_CSV)
    has_patient_split = index[index.split == "train"]["patient_id"].notna().all() \
        if "patient_id" in index.columns else False
    print(f"Loaded cached splits for direction '{TRAIN_SOURCE}'.")
else:
    index, has_patient_split = assign_splits(index, TRAIN_SOURCE)
    index.to_csv(SPLIT_CSV, index=False)
    STATE.mark_done("data::splits")

# Leakage assertion: no patient may appear in more than one split. This is cheap to check and
# catastrophic to get wrong, so it is an assert rather than a printed warning.
if has_patient_split:
    seen, overlap = {}, set()
    for sp in ("train", "val", "test"):
        for p in index[index.split == sp]["patient_id"].dropna().astype(str).unique():
            if p in seen and seen[p] != sp:
                overlap.add(p)
            seen[p] = sp
    assert not overlap, f"PATIENT LEAKAGE: {len(overlap)} patients span splits, e.g. {list(overlap)[:5]}"
    print(f"Patient-level splits verified: 0 patients shared across train/val/test "
          f"({len(seen)} unique patients).")
else:
    print(f"WARNING: '{TRAIN_SOURCE}' has no patient IDs -- splits are IMAGE-level.")
    print("Images from one patient can appear in both train and test, which inflates")
    print("in-distribution scores. This must be stated as a limitation.")

print(index.groupby(["split", "label"]).size().to_frame("n"))
print("\nExternal composition by source:")
ext = index[index.split == "external"]
if len(ext):
    print(ext.groupby(["dataset", "population", "label"]).size().to_frame("n"))
    for ds, g in ext.groupby("dataset"):
        pos = int((g["label"] == 1).sum())
        flag = "" if pos >= 200 else "   <-- too few positives for a tight AUC CI"
        print(f"  {ds}: {pos} positives{flag}")

n_pid = index["patient_id"].notna().sum() if "patient_id" in index.columns else 0
print(f"\nRows with patient IDs: {n_pid} / {len(index)}")
print(f"Direction: TRAIN on {TRAIN_SOURCE} -> EXTERNAL {EXTERNAL_SOURCES}")
"""
