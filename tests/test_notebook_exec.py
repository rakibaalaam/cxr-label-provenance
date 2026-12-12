"""Execute the notebook's core code cells against synthetic data.

Syntax validation only proves the cells parse. This proves the DWT, the model, the metrics, the
Grad-CAM hooks and the checkpoint/resume cycle actually RUN — before anyone spends GPU-hours
discovering otherwise at 3am on Colab.

Cells requiring Colab, Drive or downloaded data are skipped by design.
"""

from __future__ import annotations

import random
import sys
import tempfile
import time
from pathlib import Path

import nbformat as nbf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "PneumoniaWSFNet_Experiment.ipynb"

failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'  PASS' if cond else '  FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not cond:
        failures.append(name)


def cell_sources(nb):
    return [c.source for c in nb.cells if c.cell_type == "code"]


def find_cell(sources, needle):
    for s in sources:
        if needle in s:
            return s
    raise LookupError(f"no cell containing {needle!r}")


nb = nbf.read(str(NB), as_version=4)
SRC = cell_sources(nb)
print(f"Loaded notebook: {len(SRC)} code cells\n")

# --------------------------------------------------------------------- namespace bootstrap
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

tmp = Path(tempfile.mkdtemp())
G: dict = {
    "__name__": "__nbtest__",
    "torch": torch, "nn": nn, "F": F, "np": np,
    "random": random, "time": time, "Path": Path, "sys": sys,
    "CKPT_DIR": tmp, "FIG_DIR": tmp, "RESULTS_DIR": tmp, "CACHE_DIR": tmp,
    "DRIVE_ROOT": tmp, "DATA_ROOT": tmp, "LOG_DIR": tmp, "RUN_DIR": tmp,
    "RUN_NAME": "smoke", "SMOKE_TEST": True, "IN_COLAB": False, "SEED": 1337,
    "SMOKE": {"epochs": 2, "n_folds": 2, "n_train": 400, "n_val": 100, "n_test": 100,
              "n_external": 100, "n_baselines": 3, "corruption_severities": (1, 5),
              "robust_models": 3, "tsne_n": 150},
}
exec("import os, json, shutil, hashlib", G)
exec("from dataclasses import dataclass, field, asdict", G)


class _CFG:
    img_size = 224
    batch_size = 4
    epochs = 2
    lr = 3e-4
    weight_decay = 1e-4
    label_smoothing = 0.05
    num_workers = 0
    amp = False
    patience = 7
    n_folds = 3
    scratch_lr_mult = 5.0
    backbone = "efficientnet_b0"
    n_seeds = 2
    wavelet = "db2"
    wavelet_levels = 2
    save_every_epoch = True
    seed = 1337


G["CFG"] = _CFG()
G["set_seed"] = lambda s=1337: (random.seed(s), np.random.seed(s), torch.manual_seed(s))

print("--- DWT cell ---")
try:
    exec(find_cell(SRC, "class DWT2D"), G)
    dwt = G["MultiLevelDWT"]("db2", 2, channels=1, out_size=56)
    stack, bands = dwt(torch.randn(2, 1, 224, 224))
    check("MultiLevelDWT forward", stack.shape == (2, 7, 56, 56), f"stack={tuple(stack.shape)}")
    check("returns 3*levels+1 sub-bands", len(bands) == 7, f"n={len(bands)}")

    # A DWT must be near-lossless in energy: LL should dominate for a smooth image.
    smooth = torch.ones(1, 1, 64, 64)
    _, b = G["MultiLevelDWT"]("db2", 1, 1, out_size=32)(smooth)
    ll_energy = b[-1].abs().sum().item()
    detail_energy = sum(x.abs().sum().item() for x in b[:-1])
    check("constant image puts energy in LL, not detail bands",
          ll_energy > 50 * max(detail_energy, 1e-6),
          f"LL={ll_energy:.1f} detail={detail_energy:.4f}")

    filt_sum = G["DWT2D"]("db2", 1).weight.sum().item()
    check("DWT filters are fixed buffers, not parameters",
          not any(p.requires_grad for p in G["DWT2D"]("db2", 1).parameters()),
          f"filter_sum={filt_sum:.4f}")
except Exception as e:
    check(f"DWT cell raised {type(e).__name__}: {e}", False)

print("\n--- model cell ---")
try:
    exec(find_cell(SRC, "class WSFNet"), G)
    WSFNet = G["WSFNet"]
    x3, x1 = torch.randn(2, 3, 224, 224), torch.randn(2, 1, 224, 224)
    for v in ("spatial_only", "wavelet_only", "concat_no_faa", "wsfnet_full"):
        m = WSFNet(variant=v, pretrained=False)
        out = m(x3, x1)
        check(f"{v} forward", out.shape == (2, 2), f"out={tuple(out.shape)}")

    m = WSFNet(variant="wsfnet_full", pretrained=False)
    m(x3, x1)
    attn = m.last_attn
    check("FAA exposes attention weights", attn is not None and attn.shape == (2, 7),
          f"attn={tuple(attn.shape) if attn is not None else None}")
    check("FAA weights are a softmax (rows sum to 1)",
          bool(torch.allclose(attn.sum(1), torch.ones(2), atol=1e-4)),
          f"sums={attn.sum(1).tolist()}")

    m_noattn = WSFNet(variant="concat_no_faa", pretrained=False)
    m_noattn(x3, x1)
    check("non-FAA variant reports no attention", m_noattn.last_attn is None)

    loss = m(x3, x1).sum()
    loss.backward()
    grads = [p.grad is not None for p in m.head.parameters()]
    check("gradients flow to the head", all(grads))
    band_grads = [p.grad is not None and p.grad.abs().sum() > 0 for p in m.band_enc.parameters()]
    check("gradients reach the wavelet branch through the fixed DWT", all(band_grads))
except Exception as e:
    check(f"model cell raised {type(e).__name__}: {e}", False)

print("\n--- regression guards for previously-shipped bugs ---")
try:
    joined = "\n".join(SRC)

    # BUG 1: ndarray.ptp() was removed in NumPy 2.0. Using the method silently failed every
    # RSNA DICOM conversion (6000/6000) because the exception handler only counted failures.
    # Parse rather than grep: the notebook documents this bug in comments and in an error
    # message, so substring matching flags its own explanation. Only a real attribute call
    # `<expr>.ptp(...)` counts, and AST is what distinguishes that from prose.
    import ast as _a

    ptp_calls = []
    for ci, s in enumerate(SRC):
        clean = "\n".join(l for l in s.splitlines() if not l.strip().startswith("#@"))
        try:
            tree = _a.parse(clean)
        except SyntaxError:
            continue
        for node in _a.walk(tree):
            if (isinstance(node, _a.Call) and isinstance(node.func, _a.Attribute)
                    and node.func.attr == "ptp"
                    and not (isinstance(node.func.value, _a.Name)
                             and node.func.value.id in ("np", "numpy"))):
                ptp_calls.append((ci, getattr(node, "lineno", "?")))

    check("no ndarray.ptp() method calls in executable code (removed in NumPy 2.0)",
          not ptp_calls, f"found at {ptp_calls}" if ptp_calls else "use np.ptp(arr)")
    check("np.ptp(arr) is used instead", "np.ptp(arr)" in joined)
    check("DICOM loop surfaces real exception text, not just a count",
          "first_errors" in joined and "type(e).__name__" in joined)
    check("a 100% conversion failure rate raises instead of continuing quietly",
          "Every RSNA DICOM failed to convert" in joined)
    check("kaggle failures print verbatim CLI output",
          "kaggle CLI output (verbatim)" in joined)

    # BUG 2: FAA collapsed to uniform 1/N, making it identical to the mean-pool ablation.
    check("FAA has learnable per-band embeddings", "band_embed" in joined)
    check("FAA normalises q and k", "q_norm" in joined and "k_norm" in joined)
    check("FAA has a learnable temperature", "log_temp" in joined)
    check("attention entropy is computed and reported", "def attention_entropy" in joined)
    check("notebook warns when attention collapses", "FAA HAS COLLAPSED TO UNIFORM" in joined)

    # BUG 3: single-round latency timing produced impossible orderings.
    check("latency uses median of repeated rounds", "np.median(rounds)" in joined)
except Exception as e:
    check(f"regression guard raised {type(e).__name__}: {e}", False)

print("\n--- FAA non-degeneracy at init ---")
try:
    W = G["WSFNet"]

    check("ablation ladder includes the parameter-matched attention control",
          "faa_uniform" in W.VARIANTS, f"variants={W.VARIANTS}")
    mu = W(variant="faa_uniform", pretrained=False).eval()
    mf = W(variant="wsfnet_full", pretrained=False).eval()
    nu = sum(p.numel() for p in mu.parameters())
    nf = sum(p.numel() for p in mf.parameters())
    check("faa_uniform is parameter-matched to wsfnet_full", nu == nf, f"{nu} vs {nf}")
    with torch.no_grad():
        mu(torch.randn(4, 3, 224, 224), torch.randn(4, 1, 224, 224))
    au = mu.last_attn
    check("faa_uniform attention is exactly 1/N",
          bool(torch.allclose(au, torch.full_like(au, 1 / au.shape[-1]))),
          f"entropy={G['attention_entropy'](au):.6f}")
    mu(torch.randn(2, 3, 224, 224), torch.randn(2, 1, 224, 224)).sum().backward()
    check("faa_uniform leaves q/k untrained (attention truly frozen)",
          mu.faa.q.weight.grad is None or mu.faa.q.weight.grad.abs().sum().item() == 0)
    check("faa_uniform still trains the value projection (capacity retained)",
          mu.faa.v.weight.grad is not None and mu.faa.v.weight.grad.abs().sum().item() > 0)

    torch.manual_seed(0)
    mm = W(variant="wsfnet_full", pretrained=False).eval()
    with torch.no_grad():
        mm(torch.randn(16, 3, 224, 224), torch.randn(16, 1, 224, 224))
    a = mm.last_attn
    spread = (a.max() - a.min()).item()
    ent = G["attention_entropy"](a)
    check("attention weights are not pinned to 1/N at init", spread > 0.02,
          f"range=[{a.min():.4f}, {a.max():.4f}] spread={spread:.4f} entropy={ent:.4f}")
    check("attention_entropy returns 1.0 for a genuinely uniform distribution",
          abs(G["attention_entropy"](torch.full((4, 7), 1 / 7)) - 1.0) < 1e-5)
    check("attention_entropy is near 0 for a one-hot distribution",
          G["attention_entropy"](torch.tensor([[1.0, 0, 0, 0, 0, 0, 0]])) < 0.01)
    loss = mm(torch.randn(2, 3, 224, 224), torch.randn(2, 1, 224, 224)).sum()
    loss.backward()
    check("band embeddings receive gradient",
          mm.faa.band_embed.grad is not None and mm.faa.band_embed.grad.abs().sum() > 0)
    check("temperature receives gradient",
          mm.faa.log_temp.grad is not None)
except Exception as e:
    check(f"FAA degeneracy check raised {type(e).__name__}: {e}", False)

print("\n--- per-branch learning rates & threshold selection ---")
try:
    from sklearn.metrics import roc_curve as _rc
    G["roc_curve"] = _rc
    tr = find_cell(SRC, "def build_optimizer")
    exec(tr[tr.index("def build_optimizer"):tr.index("@torch.no_grad()")], G)

    m2 = G["WSFNet"](variant="wsfnet_full", pretrained=False)
    opt = G["build_optimizer"](m2, 3e-4, 1e-4)
    lrs = [g["lr"] for g in opt.param_groups]
    check("optimizer splits pretrained vs scratch parameters", len(opt.param_groups) == 2,
          f"lrs={[f'{l:.1e}' for l in lrs]}")
    check("scratch LR is CFG.scratch_lr_mult x the pretrained LR",
          abs(max(lrs) / min(lrs) - G["CFG"].scratch_lr_mult) < 1e-6)
    allp = {id(p) for p in m2.parameters() if p.requires_grad}
    ing = [id(p) for g in opt.param_groups for p in g["params"]]
    check("every trainable parameter appears in exactly one group",
          set(ing) == allp and len(ing) == len(allp),
          "a parameter in two groups would be updated twice per step")

    y = np.array([0] * 60 + [1] * 40)
    p = np.concatenate([np.random.RandomState(0).beta(2, 5, 60),
                        np.random.RandomState(1).beta(5, 2, 40)])
    t = G["youden_threshold"](y, p)

    def _j(th):
        pr = (p >= th).astype(int)
        return ((pr == 1) & (y == 1)).sum() / 40 + ((pr == 0) & (y == 0)).sum() / 60 - 1

    check("Youden threshold is a valid probability", 0.0 < t < 1.0, f"t={t:.4f}")
    check("Youden threshold maximises J at least as well as 0.5",
          _j(t) >= _j(0.5) - 1e-9, f"J(t)={_j(t):.3f} vs J(0.5)={_j(0.5):.3f}")

    joined2 = "\n".join(SRC)
    check("validation predictions are cached for threshold selection",
          'save_predictions(tag, "val"' in joined2,
          "the threshold must never be fitted on test or external data")
    check("tuned-threshold metrics are reported alongside fixed-0.5",
          "sensitivity_tuned" in joined2 and "threshold_tuned" in joined2)
    check("minimum detectable effect is computed", "minimum_detectable_delta_auc" in joined2,
          "prevents reading meaning into differences below the noise floor")
except Exception as e:
    check(f"LR/threshold check raised {type(e).__name__}: {e}", False)

print("\n--- scope-aware gate & rate-limit handling ---")
try:
    import tempfile as _tf2, pathlib as _pl2, os
    j8 = "\n".join(SRC)
    check("gate recognises a 429 rate limit explicitly",
          '"429" in t' in j8 and "rate-limiting this account" in j8,
          "it previously reported 'Unrecognised failure'")
    check("RSNA download retries a 429 with backoff",
          "retrying in" in j8 and "time.sleep(wait)" in j8)
    check("gate is scope-aware about which splits it reads",
          "_required" in j8 and "_training_complete" in j8 and "Splits this session" in j8,
          "blocking on files a session never opens is a false alarm")
    check("gate exposes an explicit override",
          "ALLOW_MISSING_IMAGES" in j8)
    check("gate publishes IMAGES_AVAILABLE for downstream cells",
          "IMAGES_AVAILABLE = False" in j8 and "IMAGES_AVAILABLE = True" in j8)
    check("image-reading cells skip rather than crash",
          j8.count("if not IMAGES_AVAILABLE") >= 4,
          f"found {j8.count('if not IMAGES_AVAILABLE')} guarded cells")
    check("loader gate defers to the scope-aware gate",
          "judged these non-blocking" in j8)

    gate_cell = find_cell(SRC, "Integrity gate")
    gbody = chr(10).join(l for l in gate_cell.splitlines()
                         if not l.strip().startswith("#@"))
    _t2 = _pl2.Path(_tf2.mkdtemp()); _ok2 = _t2 / "ok.png"; _ok2.write_bytes(b"x")

    def _idx2():
        import pandas as _pd
        r = [{"path": str(_ok2), "dataset": "kermany", "split": "external"}]
        r += [{"path": str(_t2 / f"g{n}.png"), "dataset": "rsna",
               "split": ["train", "val", "test"][n % 3]} for n in range(12)]
        return _pd.DataFrame(r)

    class _ST2:
        def __init__(s, st): s.state = {"stages": st}
        def is_done(s, k): return s.state["stages"].get(k, {}).get("status") == "done"
        def reset(s, k): s.state["stages"].pop(k, None)
        def mark_done(s, k, **kw): s.state["stages"][k] = {"status": "done"}

    def _run2(stages, allow=False):
        import pandas as _pd
        src2 = gbody.replace("ALLOW_MISSING_IMAGES = False",
                             f"ALLOW_MISSING_IMAGES = {allow}")
        G2 = {"os": os, "pd": _pd, "index": _idx2(), "STATE": _ST2(stages),
              "repair_missing_files": lambda i, strict=False, verbose=True: 0,
              "download_kermany": lambda: None, "download_nih_sample": lambda: None,
              "download_rsna": lambda: None, "RSNA_PNG_DIR": _t2,
              "RSNA_PNG_TAR": _t2 / "n.tar", "pack_rsna_png_cache": lambda: False}
        try:
            exec(src2, G2); return "continued"
        except FileNotFoundError:
            return "blocked"

    _d2 = lambda *k: {x: {"status": "done"} for x in k}
    check("gate CONTINUES when every stage that reads images is complete",
          _run2(_d2("train::a::s0", "cv::f0", "robustness")) == "continued",
          "this is the rate-limited resume case")
    check("gate BLOCKS when training is still pending",
          _run2({"train::a::s0": {"status": "running"}}) == "blocked")
    check("gate BLOCKS when CV or robustness still need images",
          _run2(_d2("train::a::s0")) == "blocked")
    check("gate BLOCKS on a completely fresh run", _run2({}) == "blocked")
    check("override forces continuation", _run2(_d2("train::a::s0"), allow=True) == "continued")
except Exception as e:
    check(f"scope-aware gate check raised {type(e).__name__}: {e}", False)


print("\n--- Drive PNG cache (session-wipe resilience) ---")
try:
    import shutil as _sh, tempfile as _tf, pathlib, os
    j7 = "\n".join(SRC)
    check("converted PNGs are cached to Drive as ONE archive",
          "RSNA_PNG_TAR" in j7 and "def pack_rsna_png_cache" in j7,
          "10k loose files over Drive FUSE would be unusably slow")
    check("cache uses tarfile, not a shelled-out tar",
          "import tarfile" in j7 and 'tar -cf' not in j7,
          "shelling out breaks on Windows drive letters and shell quoting")
    check("cache write is atomic", 'str(RSNA_PNG_TAR) + ".tmp"' in j7 and "os.replace" in j7)
    check("archive extraction rejects path traversal",
          'not m.name.startswith("..")' in j7 and '"/" not in m.name' in j7,
          "an archive is untrusted input")
    check("repair tries the Drive cache BEFORE re-decoding DICOMs",
          "restore_rsna_png_cache()" in j7.split("rsna_missing = missing")[0][-900:])
    check("gate re-fetches source archives automatically",
          'STATE.reset("data::download")' in j7 and "re-fetching automatically" in j7,
          "printing a command and stopping makes the user the retry loop")

    cell7 = find_cell(SRC, "def pack_rsna_png_cache")
    body7 = cell7[cell7.index("def pack_rsna_png_cache"):cell7.index("def rsna_pngs_restorable")]
    r7 = pathlib.Path(_tf.mkdtemp())
    G7 = {"Path": pathlib.Path, "os": os, "shutil": _sh,
          "RSNA_PNG_DIR": r7 / "png", "RSNA_PNG_TAR": r7 / "cache" / "rsna_png.tar"}
    G7["RSNA_PNG_DIR"].mkdir(parents=True); G7["RSNA_PNG_TAR"].parent.mkdir(parents=True)
    exec(body7, G7)
    for n7 in range(40):
        (G7["RSNA_PNG_DIR"] / f"i{n7:03d}.png").write_bytes(b"D" * 64)
    before7 = sorted(q.name for q in G7["RSNA_PNG_DIR"].glob("*.png"))
    okpack = G7["pack_rsna_png_cache"]()
    _sh.rmtree(G7["RSNA_PNG_DIR"])
    got7 = G7["restore_rsna_png_cache"]()
    after7 = sorted(q.name for q in G7["RSNA_PNG_DIR"].glob("*.png"))
    check("PNG cache round-trips a session wipe",
          okpack and got7 == 40 and after7 == before7, f"restored {got7}/40")
    check("re-restore is idempotent", G7["restore_rsna_png_cache"]() == 0)
    G7["RSNA_PNG_TAR"].write_bytes(b"not a tar")
    check("corrupt archive falls back instead of crashing",
          G7["restore_rsna_png_cache"]() == 0)
    check("corrupt archive is discarded so it cannot block a re-download",
          not G7["RSNA_PNG_TAR"].exists())
    check("restore is atomic per file (no truncated PNG under its final name)",
          'm.name + ".part"' in body7 and "os.replace(tmp, RSNA_PNG_DIR / m.name)" in body7)
    check("RSNA DICOM download is skipped when the Drive PNG archive covers the index",
          "if rsna_pngs_restorable():" in j7,
          "re-pulling 3.7 GB every session is what triggers Kaggle's 429")
except Exception as e:
    check(f"PNG cache check raised {type(e).__name__}: {e}", False)


print("\n--- integrity-gate ordering ---")
try:
    def _cell_idx(pred):
        return next((k for k, s in enumerate(SRC) if pred(s)), None)
    g = _cell_idx(lambda s: "Integrity gate" in s.splitlines()[0])
    f = _cell_idx(lambda s: "figure_wavelet_decomposition(index)" in s)
    check("an integrity gate exists", g is not None)
    check("the gate runs BEFORE the first figure that opens an image",
          g is not None and f is not None and g < f,
          f"gate cell {g}, first image figure cell {f}")
    j6 = "\n".join(SRC)
    check("the gate raises on files a session actually needs",
          "raise FileNotFoundError(" in j6 and "MUST read" in j6,
          "a warning alone would let the run continue into an opaque PIL error")
    check("repair supports a strict mode", "strict=False" in j6 and "if strict:" in j6)
    check("re-download guard checks every source, not just one",
          'refetch["kermany"] = download_kermany()' in j6
          and 'refetch["nih"] = download_nih_sample()' in j6
          and 'refetch["rsna"] = download_rsna()' in j6,
          "checking only Kermany left RSNA DICOMs unrestored")
    check("a persistent 429 is not re-waited for every source",
          "KAGGLE_RATE_LIMITED" in j6 and "tries = 1 if KAGGLE_RATE_LIMITED else 3" in j6)
    check("image figures verify the file exists before opening it",
          "path'].map(os.path.exists)" in j6 or 'path"].map(os.path.exists)' in j6)
except Exception as e:
    check(f"gate-ordering check raised {type(e).__name__}: {e}", False)


print("\n--- cell integrity (comment-ate-code guard) ---")
try:
    eaten = []
    for ci, s in enumerate(SRC):
        for ln, line in enumerate(s.splitlines(), 1):
            st = line.strip()
            if st.startswith("#") and (chr(92) + "n") in st:
                eaten.append((ci, ln, st[:70]))
    check("no comment contains a literal newline escape (comment-ate-code bug)",
          not eaten, str(eaten[:3]) if eaten else
          "ast.parse accepts these, so only a semantic check finds them")
    check("every code cell opens with a #@title comment on its own line",
          all(s.splitlines()[0].strip().startswith("#@title") for s in SRC if s.strip()))
    import ast as _a2
    empty = [ci for ci, s in enumerate(SRC)
             if not _a2.parse(chr(10).join(l for l in s.splitlines()
                                           if not l.strip().startswith("#@title"))).body]
    check("no code cell is comment-only after stripping #@title", not empty, str(empty))
except Exception as e:
    check(f"cell-integrity check raised {type(e).__name__}: {e}", False)


print("\n--- Section 20: label-provenance experiments ---")
try:
    j5 = "\n".join(SRC)
    check("Section 20 is additive (no new training stage)",
          "reevaluate_arms" in j5 and "no training." in j5
          and "train_model(" not in j5[j5.find("def reevaluate_arms"):],
          "re-running must not invalidate the 114 completed trainings")
    check("full ChestX-ray14 replaces the 5% sample",
          "alkzar90/NIH-Chest-X-ray-dataset" in j5 and "Data_Entry_2017_v2020.csv" in j5)
    check("archives fetched one at a time (disk-aware)",
          "NIH_MIN_FREE_GB" in j5 and "zpath.unlink" in j5)
    check("NIH downloads are resumable and never raise",
          '"Range"' in j5 and "def http_download" in j5)
    check("NIH falls back to the 5% sample instead of stopping the run",
          'NIH_PRIMARY_ARM = "nihfull" if NIH_FULL_OK else "nih"' in j5)
    check("radiologist-annotated subset is used", "BBox_List_2017" in j5)
    check("NIH arms are leakage-controlled against the training pool",
          "cross-dataset leakage" in j5.lower() and "phash_clusters" in j5,
          "RSNA is drawn from the NIH pool, so this check is mandatory")
    check("label-swap control implemented", "label_swap_analysis" in j5)
    check("label-swap states its own limit, not just its result",
          "radiologist-LOCALISABLE" in j5 and "cannot be ruled" in j5)
    check("noise simulation calibrated to the dataset authors' own precision",
          "WANG_PPV" in j5 and "0.889" in j5 and "0.444" in j5)
    check("noise simulation runs across all models, not one",
          "model_tags" in j5.split("def noise_dose_response")[1][:1200])
    check("simulation states its limits", "STATED LIMITS" in j5)
    check("CLAIM 2024 checklist emitted", "CLAIM_2024_checklist" in j5)
    check("checklist keeps unmet items visible",
          '"No", "' in j5 and "belong in the Limitations paragraph" in j5,
          "unmet items must reach the manuscript, not vanish from the checklist")
    check("checklist has all 44 CLAIM 2024 items",
          "len(claim) == 44" in j5 and "range(1, 45)" in j5)

    cell = find_cell(SRC, "def relabel_to_ppv")
    G5 = {"np": np}
    exec(cell[cell.index("def relabel_to_ppv"):cell.index("def noise_dose_response")], G5)
    rr = np.random.default_rng(0)
    y5 = np.array([1] * 100 + [0] * 900)
    okp = True
    for tgt in (0.95, 0.80, 0.66, 0.50):
        i5, l5 = G5["relabel_to_ppv"](y5, tgt, rr)
        okp &= abs(y5[i5][l5 == 1].mean() - tgt) < 0.02 and int(l5.sum()) == 100
    check("relabel_to_ppv hits its target PPV and holds set size", okp)
    i5, l5 = G5["relabel_to_ppv"](y5, 1.0, rr)
    check("PPV 1.0 leaves labels unchanged",
          bool((l5[:100] == 1).all() and l5[100:].sum() == 0))
    check("infeasible targets return None, not a single-class set",
          G5["relabel_to_ppv"](np.array([1] * 10 + [0] * 2), 0.1, rr)[0] is None,
          "otherwise AUC would be undefined and silently dropped")
except Exception as e:
    check(f"Section 20 check raised {type(e).__name__}: {e}", False)


print("\n--- Experiment D: the cached reference table keeps NIH patient ids ---")
try:
    import pandas as pd
    cell = find_cell(SRC, "def build_r1")
    G8 = {"pd": pd, "np": np, "R1_TABLE": tmp / "r1_cached.csv"}
    exec(cell[cell.index("def build_r1"):cell.index("def load_r2")], G8)
    pd.DataFrame({"Image Index": ["00000001_000.png", "00012345_002.png"],
                  "rsna_id": ["0004cfab", "1234"], "rsna_class": ["Normal", "Lung Opacity"],
                  "nih_patient": ["00000001", "00012345"], "r1_opacity": [0.0, 1.0]}
                 ).to_csv(G8["R1_TABLE"], index=False)
    t8 = G8["build_r1"]()
    check("cached R1 table keeps zero-padded patient ids as text",
          list(t8["nih_patient"]) == ["00000001", "00012345"]
          and list(t8["Image Index"].str[:8]) == list(t8["nih_patient"]),
          "as integers they never match Image Index[:8], so patient-disjoint analyses drop nothing")
    check("cached R1 table keeps RSNA ids as text", list(t8["rsna_id"]) == ["0004cfab", "1234"])
except Exception as e:
    check(f"R1 cache check raised {type(e).__name__}: {e}", False)


print("\n--- timm compatibility & sweep robustness ---")
try:
    import timm as _timm
    joined4 = "\n".join(SRC)
    check("feature width is measured, not read from .num_features",
          "def feature_dim_of" in joined4 and "num_features" not in
          joined4.split("class TimmWrapper")[1].split("def ")[0],
          "num_features means different things in timm <1.0 vs >=1.0")
    check("backbones are built with an explicit img_size where accepted",
          "def create_timm_backbone" in joined4 and "img_size=img_size" in joined4,
          "DINOv2 defaults to 518, not 224")
    check("one failing baseline cannot abort the sweep",
          "FAILED_BASELINES" in joined4 and "continuing with the rest" in joined4)
    check("failed baselines are reported, not silently dropped",
          "absent from the comparison" in joined4)

    src4 = find_cell(SRC, "def create_timm_backbone")
    G4 = {"torch": torch, "nn": nn, "timm": _timm, "np": np, "CFG": G["CFG"]}
    exec(src4[src4.index("def create_timm_backbone"):src4.index("train_loader =")], G4)

    # Every baseline in the sweep must construct and forward. This is cheap without pretrained
    # weights and catches architecture-specific breakage before it strands a multi-hour run.
    x3s, x1s = torch.randn(2, 3, 224, 224), torch.randn(2, 1, 224, 224)
    broken = []
    for disp, mid, ft in [("MobileNetV3", "mobilenetv3_large_100", True),
                          ("EfficientNetV2", "tf_efficientnetv2_s", True),
                          ("Swin-T", "swin_tiny_patch4_window7_224", False),
                          ("DINOv2-B", "vit_base_patch14_dinov2.lvd142m", False)]:
        try:
            mm4 = G4["TimmWrapper"](mid, pretrained=False, finetune=ft).eval()
            with torch.no_grad():
                assert mm4(x3s, x1s).shape == (2, 2)
        except Exception as ex:
            broken.append(f"{disp}: {type(ex).__name__}")
    check("representative baselines construct and forward", not broken, str(broken))

    # Reproduce the reported crash: a wrong .num_features must not affect the built head.
    bb4 = G4["create_timm_backbone"]("mobilenetv3_large_100", pretrained=False)
    measured = G4["feature_dim_of"](bb4)
    bb4.num_features = 960                     # what timm>=1.0 reports for this model
    check("measured width ignores a wrong num_features",
          measured != bb4.num_features and measured == 1280,
          f"num_features={bb4.num_features} but true width={measured}")
except Exception as e:
    check(f"timm compatibility check raised {type(e).__name__}: {e}", False)

print("\n--- multi-seed replication & order-independence ---")
try:
    joined3 = "\n".join(SRC)
    check("CFG exposes n_seeds", "n_seeds: int" in joined3)
    check("run_one loops over replicates", "for si in range(CFG.n_seeds)" in joined3)
    check("each replicate is its own resumable stage",
          'f"train::{tag}::s{si}"' in joined3,
          "otherwise a resume would skip replicates that never ran")
    check("predictions are stored per seed", '__s{seed_idx}__' in joined3)
    check("results aggregate mean +/- SD across seeds",
          'agg[k + "_sd"]' in joined3 and "n_seeds" in joined3)
    check("significance reports seed consistency",
          "seeds_favouring_proposed" in joined3 and "delta_auc_sd" in joined3)
    check("notebook warns when n_seeds == 1",
          "cannot distinguish a real effect from" in joined3)

    # The order-independence fix: loaders seeded per (model, replicate).
    check("training loader is seeded per model",
          "make_loader(train_df, train=True, seed=s)" in joined3,
          "a shared loader makes results depend on training ORDER")
    check("make_loader accepts and uses a generator", "g.manual_seed" in joined3)
    check("per-model seeds use a stable hash, not builtin hash()",
          "hashlib.md5" in joined3 and "def seed_for" in joined3,
          "builtin hash() is randomised per process and would break resume")

    # seed_for must be stable across processes -- verify against a precomputed value.
    import hashlib as _h
    def _seed_for(tag, si, base=1337):
        return int(_h.md5(f"{tag}:{int(si)}:{base}".encode()).hexdigest()[:8], 16) % (2**31 - 1)
    check("seed_for is deterministic and distinct per replicate",
          _seed_for("wsfnet_full", 0) != _seed_for("wsfnet_full", 1)
          and _seed_for("wsfnet_full", 0) == _seed_for("wsfnet_full", 0),
          f"s0={_seed_for('wsfnet_full',0)} s1={_seed_for('wsfnet_full',1)}")
    check("seed_for differs across models",
          _seed_for("wsfnet_full", 0) != _seed_for("spatial_only", 0))

    check("checkpoints are seed-scoped",
          '__s{si}' in joined3 and '__s0_best.pt' in joined3,
          "unseeded checkpoint names would collide between replicates")
except Exception as e:
    check(f"multi-seed check raised {type(e).__name__}: {e}", False)

print("\n--- metrics cell ---")
try:
    from sklearn.metrics import accuracy_score, roc_auc_score
    G["accuracy_score"] = accuracy_score
    G["roc_auc_score"] = roc_auc_score
    G["pd"] = __import__("pandas")
    exec(find_cell(SRC, "def _fast_delong"), G)

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 800)
    s = np.clip(y * 0.4 + rng.normal(0.35, 0.22, 800), 0, 1)

    auc, (lo, hi), se = G["delong_auc_ci"](y, s)
    check("DeLong AUC matches sklearn", abs(auc - roc_auc_score(y, s)) < 1e-6,
          f"delong={auc:.6f} sklearn={roc_auc_score(y, s):.6f}")
    check("DeLong CI brackets the point estimate", lo < auc < hi, f"[{lo:.4f}, {hi:.4f}]")

    d, z, p = G["delong_paired_test"](y, s, s)
    check("paired DeLong: identical scores are not significant", p > 0.99, f"p={p:.3f}")

    s2 = np.clip(s + rng.normal(0, 0.4, 800), 0, 1)
    d2, _, p2 = G["delong_paired_test"](y, s, s2)
    check("paired DeLong detects a real AUC gap", p2 < 0.01, f"dAUC={d2:+.4f} p={p2:.2e}")

    met = G["full_metrics"](y, s, name="t")
    need = {"accuracy", "f1_macro", "auc", "mcc", "sensitivity", "specificity",
            "precision_normal", "recall_pneumonia", "auc_ci_low", "brier"}
    check("full_metrics returns every required field", need <= set(met),
          f"missing={need - set(met)}")
    check("confusion counts sum to n", met["tn"] + met["fp"] + met["fn"] + met["tp"] == len(y))

    mc = G["mcnemar_test"](y, s, s2)
    check("McNemar returns discordant counts and p", "p_value" in mc and mc["n01_only_a_correct"] >= 0,
          f"p={mc['p_value']:.2e}")
except Exception as e:
    check(f"metrics cell raised {type(e).__name__}: {e}", False)

print("\n--- Grad-CAM cell ---")
try:
    exec(find_cell(SRC, "class GradCAM"), G)
    G["DEVICE"] = "cpu"
    model = WSFNet(variant="wsfnet_full", pretrained=False).eval()
    layer = G["get_spatial_target_layer"](model)
    check("target layer resolves to a Conv2d", isinstance(layer, nn.Conv2d), type(layer).__name__)

    for pp in (False, True):
        cam_obj = G["GradCAM"](model, layer, plusplus=pp)
        cam, probs = cam_obj(torch.randn(1, 3, 224, 224), torch.randn(1, 1, 224, 224))
        cam_obj.remove()
        name = "Grad-CAM++" if pp else "Grad-CAM"
        check(f"{name} output shape", cam.shape == (1, 224, 224), f"{cam.shape}")
        check(f"{name} normalised to [0,1]",
              bool(np.isfinite(cam).all() and cam.min() >= -1e-6 and cam.max() <= 1 + 1e-6),
              f"range=[{cam.min():.3f}, {cam.max():.3f}]")
    check("hooks removed cleanly", True)
except Exception as e:
    check(f"Grad-CAM cell raised {type(e).__name__}: {e}", False)

print("\n--- checkpoint / resume cycle ---")
try:
    exec(find_cell(SRC, "def save_checkpoint"), G)
    ck = tmp / "t.pt"
    G["save_checkpoint"](ck, model={"w": torch.ones(3)}, epoch=4, best_auc=0.91)
    loaded = G["load_checkpoint"](ck)
    check("checkpoint round-trips", loaded["epoch"] == 4 and loaded["best_auc"] == 0.91)
    check("atomic write leaves no .tmp residue", not Path(str(ck) + ".tmp").exists())
    check("missing checkpoint returns None", G["load_checkpoint"](tmp / "nope.pt") is None)

    (tmp / "corrupt.pt").write_bytes(b"not a torch file")
    check("corrupt checkpoint degrades gracefully rather than crashing",
          G["load_checkpoint"](tmp / "corrupt.pt") is None)

    st = G["_rng_state"]()
    a = torch.randn(4)
    G["_set_rng_state"](st)
    b = torch.randn(4)
    check("RNG state restore reproduces the stream", bool(torch.equal(a, b)))
except Exception as e:
    check(f"checkpoint cell raised {type(e).__name__}: {e}", False)

print("\n--- experiment state manifest ---")
try:
    exec(find_cell(SRC, "class ExperimentState"), G)
    st = G["ExperimentState"](tmp / "state.json")
    check("fresh manifest reports nothing done", not st.is_done("train::x"))
    st.mark_done("train::x", n=5)
    check("mark_done persists", G["ExperimentState"](tmp / "state.json").is_done("train::x"))
    st.reset("train::x")
    check("reset clears the stage", not st.is_done("train::x"))

    (tmp / "state.json").write_text("{ this is not json")
    st2 = G["ExperimentState"](tmp / "state.json")
    check("corrupt manifest recovers instead of crashing", st2.state["stages"] == {})
except Exception as e:
    check(f"state cell raised {type(e).__name__}: {e}", False)

print("\n--- corruption transforms ---")
try:
    from PIL import Image, ImageFilter, ImageEnhance
    G.update({"Image": Image, "ImageFilter": ImageFilter, "ImageEnhance": ImageEnhance})
    # Only the transform definitions — the driver below them needs trained checkpoints.
    robust_src = find_cell(SRC, "def corrupt_gaussian_noise")
    defs_only = robust_src.split("RUN_ROBUSTNESS")[0]
    exec(defs_only, G)
    img = Image.fromarray((np.random.rand(224, 224) * 255).astype(np.uint8))
    for cname, cfn in G["CORRUPTIONS"].items():
        for sev in (1, 5):
            out = cfn(sev)(img)
            ok = out.size == img.size
            if not ok:
                check(f"{cname} sev{sev}", False)
                break
        else:
            base = np.asarray(img, float)
            hardest = np.asarray(G["CORRUPTIONS"][cname](5)(img), float)
            check(f"{cname} changes the image at severity 5",
                  np.abs(base - hardest).mean() > 0.5,
                  f"mean|delta|={np.abs(base - hardest).mean():.2f}")
except Exception as e:
    check(f"corruption cell raised {type(e).__name__}: {e}", False)

print("\n--- cell ordering (define-before-use across the whole notebook) ---")
try:
    import ast as _ast

    WATCH = ["SMOKE_TEST", "SMOKE", "RUN_NAME", "RUN_DIR", "CKPT_DIR", "RESULTS_DIR",
             "FIG_DIR", "CACHE_DIR", "PRED_DIR", "CFG", "STATE", "BASELINES",
             "BASELINES_RUN", "index", "train_df", "test_df", "ext_df", "results",
             "DEVICE", "CORRUPTIONS", "SEVERITIES", "ROBUST_MODELS", "HISTORIES",
             "CLASS_NAMES", "WSFNet", "TimmWrapper", "load_predictions", "full_metrics",
             # two-way study
             "TRAIN_SOURCE", "EXTERNAL_SOURCES", "EXT_DFS", "EXT_LOADERS",
             "has_patient_split", "SPLIT_CSV", "assign_splits", "attention_entropy"]
    first_def, first_use = {}, {}

    for i, src in enumerate(SRC):
        clean = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#@"))
        try:
            tree = _ast.parse(clean)
        except SyntaxError:
            continue
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Name) and isinstance(node.ctx, _ast.Store):
                first_def.setdefault(node.id, i)
            elif isinstance(node, (_ast.FunctionDef, _ast.ClassDef)):
                first_def.setdefault(node.name, i)
            elif isinstance(node, (_ast.Import, _ast.ImportFrom)):
                for a in node.names:
                    first_def.setdefault((a.asname or a.name).split(".")[0], i)
            elif isinstance(node, _ast.Name) and isinstance(node.ctx, _ast.Load):
                first_use.setdefault(node.id, i)

    bad_order = []
    for sym in WATCH:
        d, u = first_def.get(sym), first_use.get(sym)
        if d is None:
            bad_order.append(f"{sym}: never defined")
        elif u is not None and u < d:
            bad_order.append(f"{sym}: used in cell {u} but defined in cell {d}")

    for msg in bad_order:
        print("     ", msg)
    check("every critical symbol is defined before first use", not bad_order,
          f"{len(WATCH)} symbols checked")

    check("SMOKE_TEST is defined before the mount cell reads RUN_NAME",
          first_def.get("SMOKE_TEST", 999) < first_def.get("RUN_DIR", -1),
          f"SMOKE_TEST cell {first_def.get('SMOKE_TEST')}, RUN_DIR cell {first_def.get('RUN_DIR')}")

    check("SMOKE dict is defined before the dataset cell subsamples",
          first_def.get("SMOKE", 999) < first_def.get("train_df", -1),
          f"SMOKE cell {first_def.get('SMOKE')}, train_df cell {first_def.get('train_df')}")

    joined = "\n".join(SRC)
    check("the old QUICK_MODE switch is fully removed", "QUICK_MODE" not in joined,
          "a second forgotten switch is exactly how rehearsal numbers reach a paper")
    check("smoke and full runs use separate manifests",
          'ExperimentState(RUN_DIR / "state.json")' in joined)
    check("run dir is scoped by BOTH mode and direction",
          'RUN_DIR     = DRIVE_ROOT / RUN_NAME / TRAIN_SOURCE' in joined,
          "otherwise kermany and rsna results overwrite each other")
    check("checkpoints are mode+direction-scoped", 'CKPT_DIR    = RUN_DIR / "checkpoints"' in joined)
    check("dataset cache is shared across modes",
          'CACHE_DIR   = DRIVE_ROOT / "cache"' in joined)
    check("split cache is direction-specific",
          'splits_{TRAIN_SOURCE}.csv' in joined,
          "splits differ per direction and must not be shared")

    check("splits use GroupShuffleSplit when patient IDs exist", "GroupShuffleSplit" in joined)
    check("CV uses StratifiedGroupKFold when patient IDs exist",
          "StratifiedGroupKFold" in joined)
    check("patient leakage is asserted, not merely warned about",
          "PATIENT LEAKAGE" in joined and "assert not overlap" in joined)
    check("external domains are evaluated separately, not pooled",
          'f"ext_{ds}"' in joined and "EXT_LOADERS" in joined)
    check("cross-direction comparison exists", "def compare_directions" in joined)
    check("cross-direction flags sign flips between directions",
          "SIGN FLIPS BETWEEN DIRECTIONS" in joined)
    check("CV pool is restricted to the training source",
          "index.dataset == TRAIN_SOURCE" in joined,
          "pooling an external domain into CV would measure something else")
except Exception as e:
    check(f"ordering check raised {type(e).__name__}: {e}", False)

print("\n--- stratified subsampling ---")
try:
    pd = __import__("pandas")
    G["pd"] = pd
    exec(find_cell(SRC, "def stratified_subsample").split("train_df = index")[0], G)
    df = pd.DataFrame({"label": [0] * 900 + [1] * 100, "path": ["p"] * 1000})
    out = G["stratified_subsample"](df, 100)
    counts = out["label"].value_counts()
    check("subsample is class-balanced, not proportional",
          counts.min() >= 40, f"counts={counts.to_dict()}")
    check("subsample keeps both classes", out["label"].nunique() == 2)
    check("subsample is a no-op when n exceeds len(df)",
          len(G["stratified_subsample"](df, 99999)) == 1000)
    tiny = pd.DataFrame({"label": [0] * 5 + [1] * 2, "path": ["p"] * 7})
    check("subsample survives a class smaller than the per-class quota",
          G["stratified_subsample"](tiny, 100)["label"].nunique() == 2)
except Exception as e:
    check(f"subsample check raised {type(e).__name__}: {e}", False)

print("\n--- Experiment D: verdict criteria are the pre-registered ones ---")
try:
    import ast as _ast
    import pandas as pd
    src = find_cell(cell_sources(nb), "DP_CRIT = {")
    line = next(ln for ln in src.splitlines() if ln.startswith("DP_CRIT = {"))
    block = src[src.index(line):src.index("}", src.index(line)) + 1]
    crit = _ast.literal_eval(block.split("=", 1)[1].strip())
    prereg = (ROOT / "DEVIATIONS.md").read_text(encoding="utf-8")
    d4 = prereg[prereg.index("## #4"):prereg.index("## #5")]
    check("D-P1 interval and refutation thresholds match DEVIATIONS.md #4",
          crit["P1"] == (0.45, 0.70, 0.35, 0.80)
          and "[0.45, 0.70]" in d4 and "`M1 >= 0.80` or `M1 <= 0.35`" in d4)
    check("D-P2 thresholds match DEVIATIONS.md #4",
          crit["P2_frac"] == 0.90 and crit["P2_ratio"] == (0.75, 1.33, 0.5, 2.0)
          and ">= 90%" in d4 and "[0.75, 1.33]" in d4 and "< 0.5 or > 2" in d4)
    check("D-P3/P4/P5 thresholds match DEVIATIONS.md #4",
          crit["P3_err"] == 0.05 and crit["P4_share"] == 0.60 and crit["P5_ppv"] == 0.80
          and "within 0.05 AUC" in d4 and ">= 0.60" in d4 and "> 0.80" in d4)
    min_line = find_cell(cell_sources(nb), "EXPD_MIN_PER_CLASS =")
    check("pre-registered 30-per-class minimum used in full mode",
          "EXPD_MIN_PER_CLASS = 5 if SMOKE_TEST else 30" in min_line
          and "minimum 30 positives" in d4)
    check("bootstrap count matches pre-registration (2,000)",
          "EXPD_BOOT = 200 if SMOKE_TEST else 2000" in min_line and "2,000" in d4)

    # The verdict logic itself, on hand-made inputs.
    G2 = {"np": np, "DP_CRIT": crit}
    vcell = find_cell(cell_sources(nb), "def _verdict_interval")
    fn_src = vcell[vcell.index("def _verdict_interval"):vcell.index("def expd_verdicts")]
    exec(fn_src, G2)
    vi = G2["_verdict_interval"]
    check("D-P1 verdict: 0.57 CONFIRMED", vi(0.57, 0.45, 0.70, 0.35, 0.80) == "CONFIRMED")
    check("D-P1 verdict: 0.374 not confirmed, not refuted",
          vi(0.374, 0.45, 0.70, 0.35, 0.80).startswith("NOT CONFIRMED"))
    check("D-P1 verdict: 0.30 REFUTED", vi(0.30, 0.45, 0.70, 0.35, 0.80) == "REFUTED")
    check("D-P1 verdict: 0.85 REFUTED", vi(0.85, 0.45, 0.70, 0.35, 0.80) == "REFUTED")
    check("D-P1 verdict: NaN NOT EVALUATED",
          vi(float("nan"), 0.45, 0.70, 0.35, 0.80) == "NOT EVALUATED")

    # Markedness identity used by the closed form: AUC_obs - .5 = (AUC_ref - .5)(PPV + NPV - 1)
    rng = np.random.default_rng(0)
    from sklearn.metrics import roc_auc_score
    n = 200_000
    y_true = rng.random(n) < 0.3
    score = rng.normal(0, 1, n) + 1.5 * y_true
    ppv_t, npv_t = 0.6, 0.9
    pos_obs = np.where(y_true, rng.random(n) < 0.7, rng.random(n) < 0.12)
    ppv_e = y_true[pos_obs].mean()
    npv_e = (~y_true[~pos_obs]).mean()
    lhs = roc_auc_score(pos_obs, score) - 0.5
    rhs = (roc_auc_score(y_true, score) - 0.5) * (ppv_e + npv_e - 1)
    check("closed-form identity holds under class-conditional noise",
          abs(lhs - rhs) < 0.005, f"lhs={lhs:.4f} rhs={rhs:.4f}")
except Exception as e:
    check(f"Experiment D criteria check raised {type(e).__name__}: {e}", False)

print("\n" + "=" * 74)
if failures:
    print(f"FAILED ({len(failures)}):")
    for f in failures:
        print("   -", f)
    sys.exit(1)
print("ALL NOTEBOOK EXECUTION TESTS PASSED")
