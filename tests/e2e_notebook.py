"""End-to-end execution of the REAL notebook, cell by cell, the way Colab runs it.

Every bug that reached Colab so far passed syntax checks and unit tests: a comment that ate a
statement, a deleted function still being called, a gate placed after the code it guards, a
batch probe reading wiped files. They are all failures of *the notebook running as a whole*.
This harness runs it as a whole.

Each scenario runs in a fresh Python process (a new Colab kernel) against a persistent
simulated Drive, so session restarts, wiped local scratch, Kaggle rate limits and an
unreachable mirror can be reproduced deterministically.

Test-only substitutions are listed in SUBSTITUTIONS. Each must match exactly once; if the
notebook changes so that one no longer matches, the harness fails loudly rather than silently
testing something different.

Usage:
    python tests/e2e_notebook.py --workdir <dir> --scenario <name> [--reset]
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "PneumoniaWSFNet_Experiment.ipynb"

# --------------------------------------------------------------------------------------
# Synthetic data. Distinct low-frequency structure per image so perceptual hashes do not
# collide by accident; a bright blob makes "pneumonia" learnable so metrics are non-trivial.
# --------------------------------------------------------------------------------------

def synth_img(label: int, seed: int, size: int = 96) -> Image.Image:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    a = rng.normal(100, 18, (size, size))
    for _ in range(4):
        cx, cy = rng.uniform(0, size, 2)
        s = rng.uniform(10, 30)
        a += rng.uniform(-45, 45) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    if label == 1:
        cx, cy = rng.integers(25, size - 25, 2)
        a += 70 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 11 ** 2))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def write_dicom(path: Path, arr: np.ndarray) -> None:
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = arr.astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def rsna_render(seed: int, target: int) -> Image.Image:
    '''Exactly what the notebook's DICOM->PNG step produces for a synthetic RSNA patient.'''
    arr = np.asarray(synth_img(target, seed), np.uint16) * 16
    rng_ = float(np.ptp(arr))
    return Image.fromarray(((arr - arr.min()) / (rng_ if rng_ > 0 else 1.0) * 255).astype(np.uint8))


def build_pristine(p: Path) -> dict:
    '''Synthetic copies of every dataset, in the exact on-disk layouts the notebook expects.'''
    if (p / "DONE").exists():
        return json.loads((p / "DONE").read_text())
    shutil.rmtree(p, ignore_errors=True)
    info = {}

    # Kermany: official train/val/test folders
    k = 0
    base = p / "kermany" / "chest_xray"
    for split, (nn, npn) in {"train": (60, 60), "val": (8, 8), "test": (20, 20)}.items():
        for cls, lab, cnt in (("NORMAL", 0, nn), ("PNEUMONIA", 1, npn)):
            d = base / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(cnt):
                synth_img(lab, 1000 + k).save(d / f"{cls}-{split}-{i:03d}.jpeg", quality=95)
                k += 1
    info["kermany_leak_src"] = str(base / "train" / "NORMAL" / "NORMAL-train-000.jpeg")

    # NIH 5% sample
    d = p / "nih_sample" / "sample"
    (d / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(45):
        lab = 1 if i >= 30 else 0
        name = f"{50000 + i:08d}_000.png"
        synth_img(lab, 5000 + i).save(d / "images" / name)
        rows.append({"Image Index": name, "Finding Labels": "Pneumonia" if lab else "No Finding",
                     "Follow-up #": 0, "Patient ID": 50000 + i, "Patient Age": 50,
                     "Patient Gender": "M"})
    pd.DataFrame(rows).to_csv(d / "sample_labels.csv", index=False)

    # RSNA: DICOMs + label CSVs (incl. the ambiguous class the notebook must drop)
    rb = p / "rsna"
    (rb / "stage_2_train_images").mkdir(parents=True, exist_ok=True)
    labels, classes, k = [], [], 0
    for cls, target, cnt in (("Lung Opacity", 1, 50), ("Normal", 0, 50),
                             ("No Lung Opacity / Not Normal", 0, 12)):
        for i in range(cnt):
            pid = f"rsna-{k:05d}"
            write_dicom(rb / "stage_2_train_images" / f"{pid}.dcm",
                        np.asarray(synth_img(target, 20000 + k), np.uint16) * 16)
            labels.append({"patientId": pid, "x": "", "y": "", "width": "", "height": "",
                           "Target": target})
            classes.append({"patientId": pid, "class": cls})
            k += 1
    pd.DataFrame(labels).to_csv(rb / "stage_2_train_labels.csv", index=False)
    pd.DataFrame(classes).to_csv(rb / "stage_2_detailed_class_info.csv", index=False)

    # NIH full, laid out like the HuggingFace mirror: data/{csvs, images/images_NNN.zip}
    hf = p / "hf" / "data"
    (hf / "images").mkdir(parents=True, exist_ok=True)
    rows, parts, k = [], {i: [] for i in range(1, 13)}, 0
    for lab_str, lab, cnt in (("Pneumonia", 1, 40), ("No Finding", 0, 100),
                              ("Effusion", 0, 20)):
        for i in range(cnt):
            name = f"{60000 + k:08d}_000.png"
            rows.append({"Image Index": name, "Finding Labels": lab_str, "Follow-up #": 0,
                         "Patient ID": 60000 + k, "Patient Age": 55, "Patient Gender": "F",
                         "View Position": "PA", "OriginalImage[Width": 96, "Height]": 96,
                         "OriginalImagePixelSpacing[x": 0.14, "y]": 0.14})
            buf = io.BytesIO()
            synth_img(lab, 30000 + k).save(buf, "PNG")
            parts[(k % 12) + 1].append((name, buf.getvalue()))
            k += 1
    # Leakage plant: a byte-for-byte copy of a Kermany TRAIN image disguised as an NIH
    # "No Finding". Section 20's leakage control must remove it in the Kermany direction.
    leak_name = "99999999_000.png"
    buf = io.BytesIO()
    Image.open(info["kermany_leak_src"]).convert("L").save(buf, "PNG")
    parts[3].append((leak_name, buf.getvalue()))
    rows.append({"Image Index": leak_name, "Finding Labels": "No Finding", "Follow-up #": 0,
                 "Patient ID": 99999, "Patient Age": 40, "Patient Gender": "M",
                 "View Position": "PA", "OriginalImage[Width": 96, "Height]": 96,
                 "OriginalImagePixelSpacing[x": 0.14, "y]": 0.14})
    info["leak_name"] = leak_name
    de = pd.DataFrame(rows)
    de.to_csv(hf / "Data_Entry_2017_v2020.csv", index=False)
    pneu = de[de["Finding Labels"] == "Pneumonia"]["Image Index"].tolist()[:25]
    bb = [{"Image Index": n, "Finding Label": "Pneumonia", "Bbox [x": 10, "y": 10, "w": 30,
           "h]": 30} for n in pneu]
    bb += [{"Image Index": f"{70000 + j:08d}_000.png", "Finding Label": "Atelectasis",
            "Bbox [x": 5, "y": 5, "w": 9, "h]": 9} for j in range(6)]
    pd.DataFrame(bb).to_csv(hf / "BBox_List_2017.csv", index=False)
    for part, items in parts.items():
        with zipfile.ZipFile(hf / "images" / f"images_{part:03d}.zip", "w") as z:
            z.writestr("images/", "")
            z.writestr("__MACOSX/._images", b"resource-fork junk")
            for name, data in items:
                z.writestr(f"images/{name}", data)
    info["n_expert"] = len(pneu)
    (p / "DONE").write_text(json.dumps(info))
    return info


def build_reference(p: Path) -> dict:
    """RSNA's mapping file and md.ai annotation export, shaped like the real ones.

    NIH Pneumonia 0-19 map to RSNA ids that ARE in the Kaggle training set (so the RSNA
    direction must exclude the ones in its train/val pool); Pneumonia 20-39 and No Finding
    40-89 map to ids that are not (like RSNA's held-out stage-2 test images). Two RSNA training
    images share one real NIH patient, which the real-patient audit must find, and eight RSNA
    Normal images are follow-up films of covered NIH patients. Decoy
    annotations in a non-final label group must be ignored, and one mapped image has no final
    class at all."""
    d = p / "hf" / "rsnaref"
    d.mkdir(parents=True, exist_ok=True)
    mapping, anns = [], []

    def add(nih_name, rsna_id, cls, k):
        uid = f"1.2.826.0.1.{k}"
        mapping.append({"img_id": nih_name, "subset_img_id": rsna_id, "subset_group": 0,
                        "subset_init_label": 1, "orig_labels": ["x"], "SOPInstanceUID": uid,
                        "StudyInstanceUID": uid + ".1", "SeriesInstanceUID": uid + ".2"})
        if cls is None:
            return
        lid = {"Lung Opacity": "L_v8n", "Normal": "L_o8w",
               "No Lung Opacity / Not Normal": "L_yd0"}[cls]
        for _ in range(2 if cls == "Lung Opacity" else 1):          # one row per box
            anns.append({"labelId": lid, "SOPInstanceUID": uid})
        anns.append({"labelId": "L_x0w", "SOPInstanceUID": uid})     # decoy: not 'Calculated'

    k = 0
    for i in range(40):                                            # NIH Pneumonia
        name = f"{60000 + i:08d}_000.png"
        rid = f"rsna-{i:05d}" if i < 20 else f"rsnatest-{i:05d}"
        cls = ("Lung Opacity" if i % 20 < 11 else
               "No Lung Opacity / Not Normal" if i % 20 < 17 else "Normal")
        add(name, rid, None if i == 39 else cls, k)
        k += 1
    for i in range(40, 90):                                        # NIH No Finding
        cls = ("Lung Opacity" if i % 10 == 0 else
               "No Lung Opacity / Not Normal" if i % 10 < 4 else "Normal")
        add(f"{60000 + i:08d}_000.png", f"rsnatest-{i:05d}", cls, k)
        k += 1
    for j in range(50, 112):                       # other RSNA training images, not in NIH-full
        nih = f"{80000:08d}_000.png" if j == 100 else (
            f"{80000:08d}_001.png" if j == 101 else f"{81000 + j:08d}_000.png")
        if 60 <= j < 68:
            # Follow-up films of the patients behind covered NIH Pneumonia 20-27: the RSNA
            # direction's patient-disjoint analyses must drop those covered images.
            nih = f"{60000 + j - 40:08d}_001.png"
        add(nih, f"rsna-{j:05d}", "Lung Opacity" if j < 50 else "Normal", k)
        k += 1
    export = {"id": "x", "name": "synthetic", "labelGroups": [
        {"id": "G_z36", "name": "Default group",
         "labels": [{"id": "L_x0w", "name": "Normal", "type": "global"}]},
        {"id": "G_qwj", "name": "Calculated",
         "labels": [{"id": "L_o8w", "name": "Normal", "type": "global"},
                    {"id": "L_yd0", "name": "No Lung Opacity / Not Normal", "type": "global"},
                    {"id": "L_v8n", "name": "Lung Opacity", "type": "local"}]}],
        "datasets": [{"id": "D_1", "name": "Dataset", "annotations": anns}]}
    (d / "pneumonia-challenge-dataset-mappings_2018.json").write_text(json.dumps(mapping))
    (d / "pneumonia-challenge-annotations-adjudicated-kaggle_2018.json").write_text(
        json.dumps(export))
    return {"n_mapped": len(mapping)}


def place_google_labels(drive: Path):
    """A synthetic R2 file in the layout Google distributes (YES/NO adjudicated columns)."""
    d = drive / "reference_labels" / "four_findings_expert_labels"
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"Image Index": f"{60000 + i:08d}_000.png", "Patient ID": 60000 + i,
             "Fracture": "NO", "Pneumothorax": "NO",
             "Airspace opacity": "YES" if (i < 40 and i % 3) or (i >= 40 and i % 9 == 0) else "NO",
             "Nodule or mass": "NO"} for i in range(0, 120, 2)]
    pd.DataFrame(rows).to_csv(d / "test_labels.csv", index=False)


# --------------------------------------------------------------------------------------
# Fakes: a Kaggle CLI that can rate-limit, and an HF mirror that supports Range and can fail.
# --------------------------------------------------------------------------------------

FAKE_KAGGLE = r'''
import os, sys, shutil
from pathlib import Path
args, mode = sys.argv[1:], os.environ.get("FAKE_KAGGLE_MODE", "ok")
pristine = Path(os.environ["FAKE_KAGGLE_PRISTINE"])
log = Path(os.environ["FAKE_KAGGLE_LOG"])
with open(log, "a") as fh:
    fh.write(" ".join(args) + "\n")
if args[:1] == ["--version"]:
    print("Kaggle CLI 9.9.9 (fake)"); sys.exit(0)
if args[:2] == ["competitions", "list"]:
    print("ref title"); sys.exit(0)
if "download" in args:
    if mode == "429" or (mode == "429comp" and args[0] == "competitions"):
        print("429 Client Error: Too Many Requests for url: https://api.kaggle.com/v1/x")
        sys.exit(1)
    dest = Path(args[args.index("-p") + 1])
    dest.mkdir(parents=True, exist_ok=True)
    ident = args[args.index("-d") + 1] if "-d" in args else args[args.index("-c") + 1]
    src = {"paultimothymooney/chest-xray-pneumonia": pristine / "kermany",
           "nih-chest-xrays/sample": pristine / "nih_sample",
           "rsna-pneumonia-detection-challenge": pristine / "rsna"}.get(ident)
    if "-f" in args:
        f = args[args.index("-f") + 1].replace("Data_Entry_2017.csv", "Data_Entry_2017_v2020.csv")
        s = pristine / "hf" / "data" / f
        if s.exists():
            shutil.copy(s, dest / args[args.index("-f") + 1]); sys.exit(0)
        print("404 Not Found"); sys.exit(1)
    if src is None:
        print("404 Not Found"); sys.exit(1)
    shutil.copytree(src, dest, dirs_exist_ok=True)
    sys.exit(0)
sys.exit(0)
'''

STATE_HTTP = {"mode": "up", "truncate": set()}


class RangeHandler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if STATE_HTTP["mode"] == "down":
            self.send_error(503)
            return
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        start = 0
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng[6:].split("-")[0] or 0)
            if start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(size - start))
        self.end_headers()
        name = os.path.basename(path)
        with open(path, "rb") as f:
            f.seek(start)
            if name in STATE_HTTP["truncate"] and start == 0:
                STATE_HTTP["truncate"].discard(name)       # drop the connection mid-file, once
                self.wfile.write(f.read(max(1, (size - start) // 3)))
                self.wfile.flush()
                self.close_connection = True
                return
            shutil.copyfileobj(f, self.wfile)


def start_server(root: Path) -> tuple[ThreadingHTTPServer, int]:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    handler = lambda *a, **kw: RangeHandler(*a, directory=str(root), **kw)  # noqa: E731
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


# --------------------------------------------------------------------------------------
# Notebook execution
# --------------------------------------------------------------------------------------

def substitutions(port: int, smoke: bool, source: str) -> list[tuple[str, str, str]]:
    '''(needle, replacement, reason). Each needle must match the notebook exactly once.'''
    full_mode = [] if smoke else [
        # FULL mode keeps every full-only branch (all robustness models and severities, 5 CV
        # folds, 3 seeds, t-SNE n=600) but shrinks per-model cost. The baseline subset keeps a
        # fine-tuned CNN in ROBUST_MODELS, the timm>=1.0 width case (MobileNetV3) and a
        # linear-probe transformer (DeiT-S), and leaves DenseNet121 out on purpose so the
        # analysis cells meet a model that is listed but absent.
        ("    epochs: int = 25", "    epochs: int = 1", "CPU speed (full mode)"),
        ("# Rad-DINO and BiomedCLIP load from HuggingFace, handled separately in Section 5.",
         "BASELINES = [b for b in BASELINES if b[0] in ('ResNet50', 'MobileNetV3', 'DeiT-S')]",
         "CPU speed (full mode)"),
        ('HF_MODELS = [("Rad-DINO", "microsoft/rad-dino")]', "HF_MODELS = []",
         "no 350 MB HuggingFace download in tests"),
        ("EXPD_MIN_PER_CLASS = 5 if SMOKE_TEST else 30", "EXPD_MIN_PER_CLASS = 5",
         "synthetic reference set is far below the pre-registered 30 per class"),
    ]
    return full_mode + [
        ('SMOKE_TEST = True        #@param {type:"boolean"}',
         f'SMOKE_TEST = {smoke}        #@param {{type:"boolean"}}', "scenario"),
        ('TRAIN_SOURCE = "kermany" #@param ["kermany", "rsna"]',
         f'TRAIN_SOURCE = "{source}" #@param ["kermany", "rsna"]', "scenario"),
        ("    img_size: int = 224", "    img_size: int = 64", "CPU speed"),
        ("    num_workers: int = 2", "    num_workers: int = 0",
         "Windows spawn cannot pickle classes defined in exec'd cells; Colab forks"),
        ('"n_train": 400,', '"n_train": 48,', "CPU speed"),
        ('"n_val": 100,', '"n_val": 16,', "CPU speed"),
        ('"n_test": 100,', '"n_test": 24,', "CPU speed"),
        ('"n_external": 100,', '"n_external": 24,', "CPU speed"),
        ('"tsne_n": 150,', '"tsne_n": 24,', "CPU speed"),
        ('NIH_HF_BASE = "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/'
         'resolve/main/data"',
         f'NIH_HF_BASE = "http://127.0.0.1:{port}/data"', "local mirror"),
        ('RSNA_REF_BASE = "https://s3.amazonaws.com/east1.public.rsna.org/AI/2018"',
         f'RSNA_REF_BASE = "http://127.0.0.1:{port}/rsnaref"', "local RSNA reference files"),
        ("        time.sleep(min(120, 10 * 2 ** attempt))",
         "        time.sleep(0)", "no real backoff waits in tests"),
        ("        time.sleep(wait)", "        time.sleep(0)", "no real backoff waits in tests"),
        ('subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], '
         'check=False)', "None", "never pip-install into the host Python"),
    ]


def run_notebook(workdir: Path, port: int, smoke: bool, source: str,
                 allow_missing: bool = False, pre_exec=None) -> dict:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cells = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
    joined = "\n\x00\n".join(cells)
    for needle, repl, why in substitutions(port, smoke, source):
        n = joined.count(needle)
        if n != 1 and not (why.startswith("no real backoff") and n >= 1):
            raise SystemExit(f"HARNESS: substitution ({why}) matched {n}x, expected 1:\n  {needle}")
        joined = joined.replace(needle, repl)
    if allow_missing:
        joined = joined.replace("ALLOW_MISSING_IMAGES = False", "ALLOW_MISSING_IMAGES = True", 1)
    cells = joined.split("\n\x00\n")

    import matplotlib
    matplotlib.use("Agg")
    import timm
    _orig = timm.create_model
    timm.create_model = lambda *a, **kw: _orig(*a, **{**kw, "pretrained": False})

    G = {"__name__": "__main__"}
    if pre_exec is not None:
        pre_exec()
    log_path = workdir / "logs" / f"run_{time.strftime('%H%M%S')}_{source}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(workdir)
    result = {"cells": len(cells), "failed_cell": None, "log": str(log_path)}
    with open(log_path, "w", encoding="utf-8") as log:
        for i, src in enumerate(cells):
            title = (src.splitlines()[0] if src.strip() else "").replace("#@title", "").strip()
            if "Install dependencies" in title:
                src = "import subprocess, sys, importlib"     # never pip-install in tests
            t0 = time.time()
            old_out, old_err = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = log
            log.write(f"\n===== CELL {i}: {title} =====\n")
            try:
                exec(compile(src, f"<cell {i}: {title[:40]}>", "exec"), G)
                ok, err = True, None
            except SystemExit as e:
                ok, err = False, f"SystemExit({e.code})"
            except BaseException:
                ok, err = False, traceback.format_exc()
            finally:
                sys.stdout, sys.stderr = old_out, old_err
            dt = time.time() - t0
            print(f"  [{'ok ' if ok else 'ERR'}] cell {i:>2} {dt:6.1f}s  {title[:66]}", flush=True)
            if not ok:
                result["failed_cell"] = {"index": i, "title": title, "traceback": err}
                break
    for k in ("IMAGES_AVAILABLE", "NIH_FULL_OK", "NIH_PRIMARY_ARM"):
        result[k] = G.get(k, "<unset>")
    if G.get("NIH_EVAL") is not None:
        result["nih_eval_names"] = set(G["NIH_EVAL"]["Image Index"])
    result["nih_arms"] = sorted(G.get("NIH_ARMS", {}) or {})
    return result


# --------------------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------------------

def _section21_checks(expect, res: Path, figs: Path) -> list:
    out = []
    for f, what in (("expD_label_agreement.csv", "Exp D label agreement"),
                    ("expD_same_image.csv", "Exp D same-image test"),
                    ("expD_preregistered_verdicts.csv", "Exp D verdicts"),
                    ("closed_form_label_noise.csv", "closed form, all seeds"),
                    ("external_drop_spread.csv", "drop spread"),
                    ("calibration_temperature.csv", "temperature scaling"),
                    ("paper/INDEX.md", "paper index"), ("paper/NUMBERS.md", "paper numbers"),
                    ("paper/tables/Table7_same_image.csv", "Table 7"),
                    ("paper/tables/Table8_preregistered_verdicts.csv", "Table 8"),
                    ("paper/figures/Figure1_study_flow.png", "Figure 1"),
                    ("paper/figures/Figure4_same_image_label_test.png", "Figure 4"),
                    ("drop_decomposition_summary.csv", "drop decomposition (exploratory)"),
                    ("cohort_characteristics.csv", "cohort characteristics"),
                    ("flow_counts.json", "flowchart counts")):
        out.append(expect((res / f).exists(), what))
    # Table 9 exists only if some model reaches in-domain AUC 0.70 (synthetic full mode: none).
    sm = res / "drop_decomposition_summary.csv"
    n_inf = len(pd.read_csv(sm)) if sm.exists() else 0
    out.append(expect((res / "paper/tables/Table9_drop_decomposition.csv").exists() == (n_inf > 0),
                      f"Table 9 written iff the summary has rows ({n_inf})"))
    for f in ("fig26_same_image_label_test.png", "fig27_scores_by_reference_class.png",
              "fig28_closed_form_prediction.png", "fig29_architecture_invariance.png",
              "fig30_temperature_scaling.png", "fig32_drop_decomposition.png"):
        out.append(expect((figs / f).exists(), f))
    if (res / "expD_preregistered_verdicts.csv").exists():
        v = pd.read_csv(res / "expD_preregistered_verdicts.csv")
        p2 = v[v["id"] == "D-P2"]
        out.append(expect(len(p2) == 1 and not p2["verdict"].iloc[0].startswith("NOT EVAL"),
                          "D-P2 evaluated (not skipped)"))
    return out


def _patient_disjoint_check(expect, res: Path):
    '''RSNA direction: covered images whose patient has an RSNA training film must drop out of
    the patient-disjoint population. Runs on the CACHED reference table (built by the first
    direction), which is where zero-padded patient ids used to turn into integers.'''
    fc = res / "flow_counts.json"
    if not fc.exists():
        return expect(False, "patient-disjoint check: flow_counts.json missing")
    f = json.loads(fc.read_text())
    n_cov, n_pdj = f.get("covered", [0])[0], f.get("covered_patient_disjoint", -1)
    return expect(0 <= n_pdj < n_cov,
                  f"patient-disjoint covered set drops the shared-patient films ({n_pdj} of {n_cov})")


def wipe_local(workdir: Path):
    shutil.rmtree(workdir / "data", ignore_errors=True)       # Colab session restart


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    work = Path(a.workdir).resolve()
    if a.reset:
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)

    pristine = work / "pristine"
    info = build_pristine(pristine)
    info.update(build_reference(pristine))

    bindir = work / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "fake_kaggle.py").write_text(FAKE_KAGGLE)
    (bindir / "kaggle.cmd").write_text(f'@echo off\r\n"{sys.executable}" "%~dp0fake_kaggle.py" %*\r\n')
    (bindir / "kaggle").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$(dirname "$0")/fake_kaggle.py" "$@"\n')
    os.environ["PATH"] = str(bindir) + os.pathsep + os.environ["PATH"]
    os.environ["FAKE_KAGGLE_PRISTINE"] = str(pristine)
    os.environ["FAKE_KAGGLE_LOG"] = str(work / "kaggle_calls.log")

    srv, port = start_server(pristine / "hf")
    sc = a.scenario
    drive = work / "drive_sim" / "PneuCodeIV"

    def expect(cond, msg):
        print(f"    {'PASS' if cond else 'FAIL'}  {msg}")
        return bool(cond)

    checks = []
    print(f"\n### SCENARIO {sc} ###")

    if sc == "S1_fresh_kermany":
        os.environ["FAKE_KAGGLE_MODE"] = "ok"
        STATE_HTTP["truncate"].add("images_005.zip")     # exercise resumable download
        r = run_notebook(work, port, smoke=True, source="kermany")
        checks += [expect(r["failed_cell"] is None, "every cell ran"),
                   expect(r["IMAGES_AVAILABLE"] is True, "images available on a fresh run"),
                   expect(r["NIH_FULL_OK"] is True, "full NIH set obtained from the mirror"),
                   expect(r["NIH_PRIMARY_ARM"] == "nihfull", "Section 20 uses the full arm"),
                   expect("nihexpert" in r["nih_arms"], "Experiment B arms built"),
                   expect(info["leak_name"] not in r.get("nih_eval_names", {info["leak_name"]}),
                          "planted Kermany->NIH duplicate removed by leakage control"),
                   expect((drive / "cache" / "rsna_png.tar").exists(),
                          "RSNA PNGs archived to Drive"),
                   expect(len(list((drive / "cache" / "nih_full").glob("part_*.tar"))) == 12,
                          "all 12 NIH parts cached to Drive")]
        res = drive / "smoke" / "kermany" / "results"
        checks += _section21_checks(expect, res, drive / "smoke" / "kermany" / "figures")

    elif sc == "S2_fresh_rsna":
        os.environ["FAKE_KAGGLE_MODE"] = "ok"
        r = run_notebook(work, port, smoke=True, source="rsna")
        res = drive / "smoke" / "rsna" / "results"
        checks += [expect(r["failed_cell"] is None, "every cell ran"),
                   expect((res / "cross_direction_comparison.csv").exists(),
                          "cross-direction comparison produced (both directions exist)"),
                   expect((res / "label_swap_control.csv").exists(), "label-swap control"),
                   expect((res / "label_noise_dose_response.csv").exists(), "dose-response"),
                   expect((res / "CLAIM_2024_checklist.csv").exists(), "CLAIM checklist")]
        checks += _section21_checks(expect, res, drive / "smoke" / "rsna" / "figures")
        audit = res / "rsna_true_patient_audit.csv"
        checks += [expect(audit.exists(), "RSNA real-patient audit written"),
                   expect((drive / "smoke" / "paper_combined" / "PREREGISTERED_VERDICTS.md").exists(),
                          "cross-direction paper assets written once both directions exist")]
        if (res / "expD_label_agreement.csv").exists():
            ag = pd.read_csv(res / "expD_label_agreement.csv")
            prim = ag[ag["role"].str.contains("D-P1")]
            checks.append(expect(len(prim) == 1 and int(prim["n_nih_pos"].iloc[0]) < 39,
                                 "RSNA direction excluded NIH images whose RSNA copy is in "
                                 "its train/val pool"))
        checks.append(_patient_disjoint_check(expect, res))

    elif sc == "S3_resume_wipe_429_with_drive_cache":    # RSNA competition rate-limited
        wipe_local(work)
        os.environ["FAKE_KAGGLE_MODE"] = "429comp"
        calls = work / "kaggle_calls.log"
        n0 = len(calls.read_text().splitlines()) if calls.exists() else 0
        r = run_notebook(work, port, smoke=True, source="rsna")
        new = calls.read_text().splitlines()[n0:] if calls.exists() else []
        checks += [expect(r["failed_cell"] is None, "every cell ran despite wipe + 429"),
                   expect(r["IMAGES_AVAILABLE"] is True,
                          "all images back (RSNA from the Drive archive, others re-downloaded)"),
                   expect(not any(c.startswith("competitions download") for c in new),
                          "the 3.7 GB RSNA archive was NOT re-requested"),
                   expect(r["NIH_FULL_OK"] is True, "NIH restored from Drive part caches")]

    elif sc == "S3b_resume_wipe_all_kaggle_429":
        wipe_local(work)
        os.environ["FAKE_KAGGLE_MODE"] = "429"
        r = run_notebook(work, port, smoke=True, source="rsna")
        checks += [expect(r["failed_cell"] is None,
                          "every cell ran with Kaggle refusing every download"),
                   expect(r["IMAGES_AVAILABLE"] is False,
                          "reports Kermany/NIH-sample images unavailable (non-blocking)"),
                   expect(r["NIH_FULL_OK"] is True, "NIH-full unaffected (HF mirror)")]

    elif sc == "S4_resume_wipe_429_no_caches":           # the user's literal situation
        wipe_local(work)
        (drive / "cache" / "rsna_png.tar").unlink(missing_ok=True)
        shutil.rmtree(drive / "cache" / "nih_full", ignore_errors=True)
        (drive / "cache" / "nih_full_selection_v2020.csv").unlink(missing_ok=True)
        pdir = drive / "smoke" / "rsna" / "results" / "predictions"
        for f in list(pdir.glob("*ext_nihfull*")) + list(pdir.glob("*ext_nihexpert*")) + \
                list(pdir.glob("*ext_nihnlponly*")):
            f.unlink()
        st = json.loads((drive / "smoke" / "rsna" / "state.json").read_text())
        st["stages"] = {k: v for k, v in st["stages"].items() if not k.startswith("nihfull")}
        (drive / "smoke" / "rsna" / "state.json").write_text(json.dumps(st))
        os.environ["FAKE_KAGGLE_MODE"] = "429"
        r = run_notebook(work, port, smoke=True, source="rsna")
        res = drive / "smoke" / "rsna" / "results"
        checks += [expect(r["failed_cell"] is None, "every cell ran: RSNA unobtainable, no caches"),
                   expect(r["IMAGES_AVAILABLE"] is False, "correctly reports images unavailable"),
                   expect(r["NIH_FULL_OK"] is True, "full NIH still fetched from the mirror"),
                   expect(len(list(pdir.glob("*ext_nihfull*"))) > 0,
                          "re-evaluation ran WITHOUT any RSNA image on disk"),
                   expect((res / "label_noise_dose_response.csv").exists(), "dose-response")]

    elif sc == "S5_mirror_down_kaggle_429":
        wipe_local(work)
        shutil.rmtree(drive / "cache" / "nih_full", ignore_errors=True)
        (drive / "cache" / "nih_full_selection_v2020.csv").unlink(missing_ok=True)
        st = json.loads((drive / "smoke" / "rsna" / "state.json").read_text())
        st["stages"] = {k: v for k, v in st["stages"].items() if not k.startswith("nihfull")}
        (drive / "smoke" / "rsna" / "state.json").write_text(json.dumps(st))
        os.environ["FAKE_KAGGLE_MODE"] = "429"
        STATE_HTTP["mode"] = "down"
        r = run_notebook(work, port, smoke=True, source="rsna")
        checks += [expect(r["failed_cell"] is None, "every cell ran with every source down"),
                   expect(r["NIH_FULL_OK"] is False, "fallback engaged"),
                   expect(r["NIH_PRIMARY_ARM"] == "nih", "Section 20 fell back to the sample")]
    elif sc == "S6_drive_full_during_nih_cache":
        # Drive at quota while NIH parts are being archived. The images are already local, so
        # the run must continue; only the cache is lost. Also: the OTHER direction's state has
        # no part markers, which previously forced a full re-download.
        wipe_local(work)
        shutil.rmtree(drive / "cache" / "nih_full", ignore_errors=True)
        os.environ["FAKE_KAGGLE_MODE"] = "ok"
        STATE_HTTP["mode"] = "up"

        def drive_full():
            import tarfile
            real = tarfile.open

            def guarded(name=None, mode="r", *a, **kw):
                if "w" in str(mode) and "part_" in str(name):
                    raise OSError(28, "No space left on device (simulated Drive quota)")
                return real(name, mode, *a, **kw)
            tarfile.open = guarded

        r = run_notebook(work, port, smoke=True, source="kermany", pre_exec=drive_full)
        checks += [expect(r["failed_cell"] is None, "every cell ran with Drive full"),
                   expect(r["NIH_FULL_OK"] is True, "NIH images used from local disk"),
                   expect(not list((drive / "cache" / "nih_full").glob("part_*.tar")),
                          "no (partial) part archives left on Drive")]

    elif sc == "S6b_other_direction_reuses_shared_nih_cache":
        # Re-seed the shared caches, then a wiped session in the OTHER direction must restore
        # them from Drive without fetching a single archive.
        wipe_local(work)
        os.environ["FAKE_KAGGLE_MODE"] = "ok"
        r1 = run_notebook(work, port, smoke=True, source="kermany")
        wipe_local(work)
        STATE_HTTP["mode"] = "down"                  # any archive fetch would now fail
        r = run_notebook(work, port, smoke=True, source="rsna")
        checks += [expect(r1["failed_cell"] is None and r1["NIH_FULL_OK"] is True,
                          "kermany direction re-seeded the shared NIH cache"),
                   expect(r["failed_cell"] is None, "every cell ran"),
                   expect(r["NIH_FULL_OK"] is True,
                          "rsna direction restored NIH from Drive with the mirror DOWN")]

    elif sc == "S7_full_mode_kermany":
        STATE_HTTP["mode"] = "up"
        os.environ["FAKE_KAGGLE_MODE"] = "ok"
        place_google_labels(drive)
        r = run_notebook(work, port, smoke=False, source="kermany")
        res = drive / "full" / "kermany" / "results"
        checks += [expect(r["failed_cell"] is None, "every cell ran in FULL mode"),
                   expect((res / "robustness.csv").exists(), "full corruption suite"),
                   expect((res / "cross_validation.csv").exists(), "5-fold CV"),
                   expect(r["NIH_PRIMARY_ARM"] == "nihfull", "Section 20 on the full arm"),
                   expect(len(list((res / "predictions").glob("baseline_DeiT_S__s*__ext_nihfull.npz"))) == 3,
                          "linear-probe transformer rebuilt + re-evaluated for all 3 seeds"),
                   expect(len(list((res / "predictions").glob("baseline_MobileNetV3__s*__ext_nihfull.npz"))) == 3,
                          "MobileNetV3 rebuilt + re-evaluated for all 3 seeds")]
        checks += _section21_checks(expect, res, drive / "full" / "kermany" / "figures")
        v = pd.read_csv(res / "expD_preregistered_verdicts.csv")
        p5 = v[v["id"] == "D-P5"]
        checks.append(expect(len(p5) == 1 and not p5["verdict"].iloc[0].startswith("NOT EVAL"),
                             "D-P5 evaluated from the R2 file placed on Drive"))
        eff = pd.read_csv(res / "efficiency.csv")
        checks.append(expect(len(eff) == 5 + 3, "efficiency measured for every model run"))

    elif sc == "S8_repair_lost_checkpoint":
        # Drive stored a 0-byte best checkpoint for one model-seed (quota). The audit must move
        # its predictions aside, retrain it, re-evaluate it on the NIH arms, and log the change.
        res = drive / "full" / "kermany" / "results"
        ck = drive / "full" / "kermany" / "checkpoints" / "baseline_DeiT_S__s1_best.pt"
        ck.write_bytes(b"")
        before = (res / "predictions" / "baseline_DeiT_S__s1__ext_nihfull.npz").stat().st_mtime
        STATE_HTTP["mode"] = "up"
        os.environ["FAKE_KAGGLE_MODE"] = "ok"
        r = run_notebook(work, port, smoke=False, source="kermany")
        rep_ = res / "checkpoint_repair_report.csv"
        nf = res / "predictions" / "baseline_DeiT_S__s1__ext_nihfull.npz"
        checks += [expect(r["failed_cell"] is None, "every cell ran"),
                   expect(ck.exists() and ck.stat().st_size > 0, "checkpoint rebuilt"),
                   expect(rep_.exists() and "retrained" in rep_.read_text(),
                          "repair report says retrained"),
                   expect(nf.exists() and nf.stat().st_mtime > before,
                          "NIH-full predictions regenerated for the repaired model-seed"),
                   expect(any((res / "predictions" / "_stale").rglob("baseline_DeiT_S__s1__test.npz")),
                          "old predictions kept in _stale, not deleted"),
                   expect(not list((res / "predictions" / "_stale").rglob("baseline_DeiT_S__s0__*")),
                          "no other model-seed touched")]
        slim = drive / "full" / "kermany" / "checkpoints" / "baseline_ResNet50__s0.pt"
        import torch
        ckd = torch.load(slim, map_location="cpu", weights_only=False)
        checks.append(expect(ckd.get("slim") is True and "history" in ckd,
                             "finished resume checkpoints shrunk to their history"))

    elif sc == "S9_full_mode_rsna_combined":
        STATE_HTTP["mode"] = "up"
        os.environ["FAKE_KAGGLE_MODE"] = "ok"
        r = run_notebook(work, port, smoke=False, source="rsna")
        res = drive / "full" / "rsna" / "results"
        comb = drive / "full" / "paper_combined"
        checks += [expect(r["failed_cell"] is None, "every cell ran in FULL mode (rsna)")]
        checks += _section21_checks(expect, res, drive / "full" / "rsna" / "figures")
        checks.append(_patient_disjoint_check(expect, res))
        checks += [expect((comb / "PREREGISTERED_VERDICTS.md").exists(), "combined verdicts"),
                   expect((comb / "tables" / "TableC1_in_domain_both_directions.csv").exists(),
                          "combined in-domain table"),
                   expect((comb / "tables" / "TableC4_experiment_D_both_directions.csv").exists(),
                          "combined Experiment D table"),
                   expect((comb / "figures" / "FigureC1_architecture_invariance_both.png").exists(),
                          "combined invariance figure")]
        txt = (comb / "PREREGISTERED_VERDICTS.md").read_text(encoding="utf-8") \
            if (comb / "PREREGISTERED_VERDICTS.md").exists() else ""
        checks.append(expect("D-P4" in txt, "D-P4 evaluated across directions"))
        erx = drive / "full" / "erx_submission"
        checks += [expect(all((erx / f"figure_{n}.{x}").exists() for n in range(1, 7)
                              for x in ("tif", "pdf")), "journal figures 1-6 (TIFF + PDF)"),
                   expect(all((erx / f"table_{n}.csv").exists() for n in range(1, 6)),
                          "journal tables 1-5"),
                   expect((erx / "table_4.csv").exists() and
                          pd.read_csv(erx / "table_4.csv")["Measure"].is_unique and
                          sum(m.startswith("Gap, patient-disjoint") for m in
                              pd.read_csv(erx / "table_4.csv")["Measure"]) == 1,
                          "Table 4: one row per measure (labels do not vary by direction)"),
                   expect((erx / "Additional_file_1.pdf").exists(), "Additional file 1"),
                   expect(any((erx / f"Additional_file_2.{x}").exists() for x in ("xlsx", "zip")),
                          "Additional file 2"),
                   expect((erx / "SUBMISSION_CHECKLIST.md").exists(), "submission checklist"),
                   expect("failed" not in (erx / "SUBMISSION_CHECKLIST.md").read_text(
                       encoding="utf-8") if (erx / "SUBMISSION_CHECKLIST.md").exists() else False,
                          "no journal item failed")]
        try:
            from PIL import Image as _I
            with _I.open(erx / "figure_2.tif") as im:
                w_mm = im.width / im.info["dpi"][0] * 25.4
            checks.append(expect(abs(w_mm - 170) < 1, f"figure width 170 mm (got {w_mm:.1f})"))
        except Exception as e:
            checks.append(expect(False, f"figure width readable ({type(e).__name__})"))
    else:
        raise SystemExit(f"unknown scenario {sc}")

    srv.shutdown()
    if r["failed_cell"]:
        fc = r["failed_cell"]
        print(f"\n  FAILED at cell {fc['index']}: {fc['title']}")
        print("  " + fc["traceback"].strip().replace("\n", "\n  ")[-2500:])
    print(f"\n  log: {r['log']}")
    print(f"  RESULT {sc}: {'PASS' if all(checks) else 'FAIL'} ({sum(checks)}/{len(checks)})")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
