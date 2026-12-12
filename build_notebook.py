"""Assemble the single experiment notebook from nbgen/ parts, then validate it.

Run:  python build_notebook.py
Out:  PneumoniaWSFNet_Experiment.ipynb
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).parent))
from nbgen import parts_a as A, parts_b as B, parts_c as C, parts_d as D, parts_e as E  # noqa: E402
from nbgen import parts_f as F  # noqa: E402
from nbgen import parts_g as G  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "PneumoniaWSFNet_Experiment.ipynb"

# --------------------------------------------------------------------------- extra cells
MD_ARCH_FIG = r"""### Architecture diagram (Deliverable 11 — mandatory)

Rendered below with matplotlib so it regenerates with the code and never drifts out of sync with
the implementation.
"""

CODE_ARCH_FIG = r"""#@title FIGURE 11: architecture diagram
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

def figure_architecture():
    fig, ax = plt.subplots(figsize=(15, 8.5))
    ax.set_xlim(0, 15); ax.set_ylim(0, 9); ax.axis("off")

    def box(x, y, w, h, text, fc, fs=9.5, tc="black"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                    fc=fc, ec="#334155", lw=1.4))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, weight="bold")

    def arrow(x1, y1, x2, y2, style="-|>", colour="#334155"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=16, lw=1.6, color=colour))

    box(0.3, 4.0, 1.9, 1.1, "Chest X-ray\n1x224x224", "#E2E8F0")

    # spatial branch
    box(3.0, 6.3, 2.7, 1.1, "Spatial Branch\nEfficientNet-B0", "#BFDBFE")
    box(6.3, 6.3, 2.2, 1.1, "$f_s$\n(1280-d)", "#DBEAFE")

    # wavelet branch
    box(3.0, 1.6, 2.7, 1.1, "MultiLevelDWT\ndb2, 2 levels", "#FECACA")
    box(6.3, 1.0, 2.2, 2.3,
        "7 sub-bands\nL1: LH HL HH\nL2: LH HL HH\nL2: LL", "#FEE2E2", fs=8.5)
    box(9.0, 1.6, 2.2, 1.1, "Sub-band\nEncoder\n(shared)", "#FCA5A5", fs=9)

    # fusion
    box(9.0, 4.0, 2.4, 1.4, "FAA\nFrequency-Aware\nAttention", "#FDE68A", fs=9.5)
    box(12.0, 4.15, 2.5, 1.1, "concat\n$[f_s ; f_w]$", "#D9F99D")
    box(12.0, 6.3, 2.5, 1.1, "MLP Head\n-> 2 logits", "#BBF7D0")

    arrow(2.2, 4.9, 3.0, 6.7); arrow(2.2, 4.3, 3.0, 2.2)
    arrow(5.7, 6.85, 6.3, 6.85); arrow(5.7, 2.15, 6.3, 2.15)
    arrow(8.5, 2.15, 9.0, 2.15)
    arrow(10.1, 2.7, 10.1, 4.0)                      # tokens -> FAA
    arrow(8.5, 6.5, 10.2, 5.4)                       # f_s -> FAA (query)
    arrow(11.4, 4.7, 12.0, 4.7)
    arrow(13.25, 5.25, 13.25, 6.3)
    arrow(8.5, 6.85, 12.0, 6.85, colour="#1D4ED8")   # spatial skip to concat

    ax.text(9.35, 5.75, "query", fontsize=8, style="italic", color="#1D4ED8")
    ax.text(10.35, 3.35, "keys/values", fontsize=8, style="italic", color="#B91C1C")
    ax.text(0.3, 8.4, "WSF-Net — Wavelet–Spatial Fusion Network", fontsize=15, weight="bold")
    ax.text(0.3, 7.95,
            r"$f_w=\sum_i \alpha_i z_i$   with   "
            r"$\alpha=\mathrm{softmax}\left(\frac{(W_q f_s)(W_k Z)^\top}{\sqrt{d}}\right)$",
            fontsize=11)

    ax.legend(handles=[mpatches.Patch(color="#BFDBFE", label="Spatial pathway"),
                       mpatches.Patch(color="#FECACA", label="Wavelet pathway"),
                       mpatches.Patch(color="#FDE68A", label="Fusion (FAA)")],
              loc="lower left", fontsize=9, ncol=3, frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig11_architecture.png", dpi=220, bbox_inches="tight")
    plt.show()

figure_architecture()
"""

MD_HOWTO = r"""## 0. How to run this notebook on free Colab

**Runtime → Change runtime type → T4 GPU.**

### Final run after both directions have already trained (the usual case now)

Nothing that finished is re-trained. With `SMOKE_TEST = False`:

1. **Free Google Drive space first** and empty Drive's trash. Lost checkpoints (0-byte files) are
   what Drive leaves when the quota runs out. The checkpoint audit (end of Section 7) shrinks finished
   runs' resume checkpoints to their history, which frees several GB on its own.
2. *(Optional)* For the second radiologist reference (R2), request Google's adjudicated NIH
   labels through the form linked from Google Cloud's "NIH Chest X-ray dataset" page, then copy
   `test_labels.csv` and `validation_labels.csv` into
   `MyDrive/PneuCodeIV/reference_labels/four_findings_expert_labels/`.
3. `TRAIN_SOURCE = "kermany"`, **Run all**. Only model-seeds whose weights were lost retrain;
   everything after training (Sections 9-24) re-runs on the cached predictions, including
   Experiment D and the manuscript tables and figures.
4. `TRAIN_SOURCE = "rsna"`, **Run all**. At the end, Section 24 also writes
   `MyDrive/PneuCodeIV/full/paper_combined/`, holding both directions and every pre-registered
   verdict, and Section 24b writes `MyDrive/PneuCodeIV/full/erx_submission/`, the figures,
   tables and additional files formatted for European Radiology Experimental.

Re-running is safe at any point: every finished stage is skipped.

### Run the smoke test first — twice through, in this order

**Pass 1 — rehearsal (~15–25 min).** `SMOKE_TEST = True` is the default in the next section.
Runtime → Run all. This trains 2 epochs on ~400 images with 3 baselines and executes *every*
downstream cell: metrics, DeLong, McNemar, cross-validation, Grad-CAM, t-SNE, external validation,
robustness, calibration, all figures, export. Section 25 then reports whether each stage actually
produced its artefact.

The numbers from this pass are meaningless. The point is that a crash in the t-SNE cell surfaces in
20 minutes instead of on day three, with every trained model already on disk and the session about
to expire.

**Pass 2 — the real experiment.** When Section 25 says `SMOKE TEST PASSED`, set
`SMOKE_TEST = False` and Run all again.

### The two modes cannot contaminate each other

```
MyDrive/PneuCodeIV/smoke/    rehearsal checkpoints, manifest, results, figures
MyDrive/PneuCodeIV/full/     the real ones
MyDrive/PneuCodeIV/cache/    shared: image index, hashes, splits (mode-independent)
```

Separate manifests matter. If both modes shared one, a 2-epoch rehearsal model would be marked
`done`, and the full run would skip it and report rehearsal numbers as final results. Flipping the
switch also does not re-download or re-hash anything, because the cache is shared.

### When the session drops (it will)

Free tier caps at roughly 12 h and disconnects on idle.

1. Reopen and **Run all**.
2. Setup and download re-run — a few minutes. Local disk is wiped; Drive is not.
3. Completed stages are **skipped** via the manifest.
4. A model interrupted mid-training **resumes from its last completed epoch**, with optimizer,
   scheduler, AMP scaler and RNG state restored.

### Controls

```python
STATE.summary()                    # what has finished in the current mode
STATE.reset("train::wsfnet_full")  # force one stage to re-run
shutil.rmtree(RUN_DIR)             # wipe the current mode; the other is untouched
CFG.epochs = 40                    # finished models keep their original budget
```

**Full-run budget on a T4:** ~10–25 min per fine-tuned CNN, longer for transformers, times 17
models, plus 5-fold CV. Several sessions. The checkpointing is what makes that survivable.
"""


def md(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip("\n"))


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip("\n"))


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(A.MD_TITLE), md(MD_HOWTO),
        md(A.MD_SETUP), code(A.CODE_INSTALL), code(A.CODE_SMOKE_SWITCH), code(A.CODE_MOUNT),
        code(A.CODE_STATE), code(A.CODE_CONFIG), code(A.CODE_PREFLIGHT),
        md(A.MD_DATA), code(A.CODE_KAGGLE), code(A.CODE_DOWNLOAD),
        code(A.CODE_INDEX), code(A.CODE_CROSSDUP), code(A.CODE_SPLITS),
        code(A.CODE_INTEGRITY_GATE),

        md(B.MD_WAVELET), code(B.CODE_DWT), code(B.CODE_WAVELET_FIG),
        md(B.MD_ARCH), code(B.CODE_MODEL),
        md(MD_ARCH_FIG), code(CODE_ARCH_FIG),
        md(B.MD_DATALOADER), code(B.CODE_DATASET),
        md(B.MD_TRAIN), code(B.CODE_TRAINER),

        md(C.MD_METRICS), code(C.CODE_METRICS), code(C.CODE_SANITY_METRICS),
        md(F.MD_REPAIR), code(F.CODE_REPAIR),
        md(C.MD_RUNS), code(C.CODE_RUNALL), code(C.CODE_HF_MODELS), code(F.CODE_REPAIR_REPORT),
        md(C.MD_RESULTS_TABLE), code(C.CODE_RESULTS),
        md(C.MD_SIGNIFICANCE), code(C.CODE_SIGNIFICANCE),
        md(C.MD_CV), code(C.CODE_CV),
        md(C.MD_EFFICIENCY), code(C.CODE_EFFICIENCY),

        md(D.MD_EXTERNAL), code(D.CODE_EXTERNAL),
        md(D.MD_ROBUST), code(D.CODE_ROBUST),
        md(D.MD_GRADCAM), code(D.CODE_GRADCAM), code(D.CODE_GRADCAM_FIG),
        code(D.CODE_FAA_FIG), code(D.CODE_WAVELET_RESCUE),
        md(D.MD_FIGURES), code(D.CODE_FIGURES), code(D.CODE_FIG_ABLATION), code(D.CODE_TSNE),
        md(D.MD_ERROR), code(D.CODE_ERROR),
        md(D.MD_CLINICAL), code(D.CODE_CLINICAL), code(D.CODE_EXPORT),
        md(D.MD_TWOWAY), code(D.CODE_TWOWAY),
        md(E.MD_LABELPROV), code(E.CODE_NIH_FULL), code(E.CODE_NIH_ARMS),
        code(E.CODE_REEVAL), code(E.CODE_LABELSWAP),
        code(E.CODE_NOISESIM), code(E.CODE_NOISEFIG),
        md(F.MD_EXPD), code(F.CODE_HELPERS), code(F.CODE_REFLABELS),
        code(F.CODE_EXPD_AGREEMENT), code(F.CODE_EXPD_SAMEIMAGE), code(F.CODE_EXPD_AUDITS),
        code(F.CODE_EXPD_VERDICTS),
        md(F.MD_SUPPORT), code(F.CODE_CLOSED_FORM), code(F.CODE_TEMPERATURE),
        md(G.MD_DECOMP), code(G.CODE_DECOMP),
        md(E.MD_CLAIM), code(E.CODE_CLAIM),
        md(F.MD_PAPER), code(G.CODE_COHORT), code(F.CODE_PAPER_DIRECTION),
        code(F.CODE_PAPER_COMBINED),
        md(G.MD_ERX), code(G.CODE_ERX),
        md(D.MD_SMOKE_REPORT), code(D.CODE_SMOKE_REPORT),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {"provenance": [], "toc_visible": True},
        "accelerator": "GPU",
    }
    return nb


def validate(nb: nbf.NotebookNode) -> int:
    """Parse every code cell. A notebook that ships with a SyntaxError is worse than none."""
    bad = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = "\n".join(
            line for line in cell.source.splitlines() if not line.strip().startswith("#@title")
        )
        # SEMANTIC check first. A comment that swallowed a statement is still VALID Python,
        # so ast.parse happily accepts it -- that is exactly how a broken "#@title ...\n<code>"
        # line shipped once, silently commenting out the first statement of a cell.
        for ln_no, line in enumerate(cell.source.splitlines(), 1):
            st = line.strip()
            if st.startswith("#") and (chr(92) + "n") in st:
                bad += 1
                print(f"  COMMENT ATE CODE in cell {i} line {ln_no}: {st[:100]}")
        try:
            ast.parse(src)
        except SyntaxError as e:
            bad += 1
            print(f"  SYNTAX ERROR in cell {i} line {e.lineno}: {e.msg}")
            for n, line in enumerate(src.splitlines()[max(0, e.lineno - 3):e.lineno + 2],
                                     start=max(1, e.lineno - 2)):
                print(f"      {n:>4}| {line}")
    return bad


if __name__ == "__main__":
    nb = build()
    n_code = sum(c.cell_type == "code" for c in nb.cells)
    n_md = sum(c.cell_type == "markdown" for c in nb.cells)
    print(f"Built {len(nb.cells)} cells ({n_code} code, {n_md} markdown)")

    print("Validating Python syntax in every code cell...")
    bad = validate(nb)
    if bad:
        print(f"\nFAILED: {bad} cell(s) contain syntax errors. Notebook not written.")
        sys.exit(1)
    print("  all code cells parse cleanly.")

    nbf.validate(nb)
    nbf.write(nb, str(OUT))
    print(f"\nWrote {OUT}  ({OUT.stat().st_size / 1024:.0f} KB)")
