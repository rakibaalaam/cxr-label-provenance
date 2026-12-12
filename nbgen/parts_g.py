"""Section 22 add-on (drop decomposition), cohort table, and the European Radiology
Experimental submission package (Section 24b).

Every number below is read from result files written earlier in the run; nothing is typed in.
"""

# ======================================================================================
# Section 22 add-on: exploratory decomposition of the NIH-full drop (DEVIATIONS.md #10)
# ======================================================================================

MD_DECOMP = r"""### Exploratory: what the NIH-full drop is made of (post-hoc, DEVIATIONS.md #10)

D-P4 asked whether label noise explains most (≥ 60%) of the drop. It did not (refuted in both
directions). This cell asks the follow-up question, **after** seeing that result, so it is
labelled exploratory everywhere it appears.

The same per-image scores are re-scored along a chain of populations and labels. Each step
changes one thing, so the steps add up exactly to the observed drop:

| Step | From | To | What changes |
|---|---|---|---|
| shift | in-domain test | covered NIH copies, radiologist label, Lung Opacity vs Normal | images and population; the label task matches RSNA training |
| spectrum | Lung Opacity vs Normal | Lung Opacity vs rest | radiologist "Not Normal" films join the negatives |
| label | radiologist label | NIH NLP label | label provenance only (the same-image gap) |
| selection | covered images | the whole NIH-full arm | images the radiologists did not re-read |

A sequential decomposition depends on the order of the steps. The label and spectrum steps are
therefore also computed in the reverse order (label first, on Lung Opacity vs Normal films
only), and the whole chain is repeated on patient-disjoint images (DEVIATIONS.md #8). Means
across models with in-domain AUC ≥ 0.70 are reported because means of the steps add up to the
mean drop; medians do not.
"""

CODE_DECOMP = r"""#@title Exploratory: decomposition of the NIH-full drop (post-hoc, DEVIATIONS.md #10)
DECOMP_MIN_AUC_IN = 0.70                    # same rule as the drop-spread table
DECOMP_STEPS = [("c_shift", "image and population shift"),
                ("c_spectrum", "other abnormalities scored as negatives"),
                ("c_label", "NLP label instead of radiologist label"),
                ("c_selection", "images not re-read by radiologists")]
DECOMP_COLOURS = {"c_shift": "#7F7F7F", "c_spectrum": "#E69F00", "c_label": "#0072B2",
                  "c_selection": "#CC79A7"}
NOT_NORMAL = "No Lung Opacity / Not Normal"


def _chain(ain, pf, cov_mask, cls, y_nih, y_arm):
    '''AUC at each stage of the chain, and the step contributions (positive = AUC lost).'''
    p = pf[cov_mask]
    c, yn = cls[cov_mask], y_nih[cov_mask]
    lo = (c == "Lung Opacity").astype(int)
    ln = c != NOT_NORMAL
    a1 = auc_rank(lo[ln], p[ln])           # radiologist label, Lung Opacity vs Normal
    a2 = auc_rank(lo, p)                   # radiologist label, Lung Opacity vs rest
    a3 = auc_rank(yn, p)                   # NIH label, same images
    a4 = auc_rank(y_arm, pf)               # NIH label, whole arm
    b2 = auc_rank(yn[ln], p[ln])           # NIH label, Lung Opacity vs Normal films only
    return {"auc_in": ain, "auc_lo_vs_normal": a1, "auc_lo_vs_rest": a2,
            "auc_nih_covered": a3, "auc_arm": a4, "total": ain - a4,
            "c_shift": ain - a1, "c_spectrum": a1 - a2, "c_label": a2 - a3,
            "c_selection": a3 - a4, "c_label_alt": a1 - b2, "c_spectrum_alt": b2 - a3,
            "n_covered": int(cov_mask.sum())}


def drop_decomposition():
    if not EXPD.get("available") or NIH_EVAL is None or "nihfull" not in NIH_ARMS:
        print("Decomposition not run: it needs the NIH-full arm and the R1 labels.")
        return None
    ev, cov = EXPD["eval"], EXPD["covered"]
    cls = ev["rsna_class"].fillna("").to_numpy()
    y_nih = ev["label"].to_numpy().astype(int)
    y_arm = NIH_EVAL["label"].to_numpy().astype(int)
    pops = {"covered": cov, "covered, patient-disjoint": cov & ~ev["patient_in_pool"].to_numpy()}
    rows = []
    for tag in model_tags("test"):
        for si, ain in seed_aucs(tag, "test").items():
            pf = _aligned_full(tag, si)
            if pf is None:
                continue
            for pop, msk in pops.items():
                if msk.sum() == 0:
                    continue
                rows.append({"direction": TRAIN_SOURCE, "model": tag, "seed_idx": si,
                             "population": pop, **_chain(ain, pf, msk, cls, y_nih, y_arm)})
    if not rows:
        print("No model has aligned NIH-full predictions; nothing to decompose.")
        return None
    ps = pd.DataFrame(rows)
    ps.to_csv(RESULTS_DIR / "drop_decomposition_per_seed.csv", index=False)
    num = [c for c in ps.columns if c.startswith(("auc_", "c_")) or c in ("total", "n_covered")]
    pm_ = ps.groupby(["direction", "population", "model"])[num].mean().reset_index()
    pm_.insert(3, "family", pm_["model"].map(family))
    pm_["informative"] = pm_["auc_in"] >= DECOMP_MIN_AUC_IN
    pm_.to_csv(RESULTS_DIR / "drop_decomposition.csv", index=False)

    summ = []
    for pop, g in pm_[pm_["informative"]].groupby("population"):
        tot = g["total"].mean()
        for key, name in [("total", "total drop")] + DECOMP_STEPS + [
                ("c_label_alt", "label step, reverse order"),
                ("c_spectrum_alt", "spectrum step, reverse order")]:
            v = g[key]
            summ.append({"direction": TRAIN_SOURCE, "population": pop, "step": key,
                         "description": name, "n_models": len(g), "mean": v.mean(),
                         "sd": v.std(ddof=1) if len(g) > 1 else float("nan"),
                         "median": v.median(), "min": v.min(), "max": v.max(),
                         "pct_of_mean_drop": 100 * v.mean() / tot if abs(tot) > 1e-9
                         else float("nan")})
    # Explicit columns: with no informative model the file still has a header, so readers get
    # an empty table instead of a file pandas cannot parse.
    sm = pd.DataFrame(summ, columns=["direction", "population", "step", "description",
                                     "n_models", "mean", "sd", "median", "min", "max",
                                     "pct_of_mean_drop"])
    sm.to_csv(RESULTS_DIR / "drop_decomposition_summary.csv", index=False)
    if sm.empty:
        print(f"No model reaches in-domain AUC {DECOMP_MIN_AUC_IN}; summary not computed.")
        return pm_
    print(f"EXPLORATORY (post-hoc, DEVIATIONS.md #10). Mean over {int(sm['n_models'].iloc[0])} "
          f"models with in-domain AUC >= {DECOMP_MIN_AUC_IN}; steps add up to the total.\n")
    for pop, g in sm.groupby("population", sort=False):
        print(f"  population: {pop}")
        for _, r in g.iterrows():
            print(f"    {r['description']:<44} {r['mean']:+.4f} (SD {r['sd']:.4f})  "
                  f"{r['pct_of_mean_drop']:5.0f}% of the drop")
    return pm_


def plot_decomposition(ax, pm_, order=None, show_names=True, bar_h=.72, name_size=None):
    '''Stacked bars, one row per model: gains left of zero, losses right; tick = total.'''
    d = pm_.set_index("model")
    order = [m for m in (order or list(d.sort_values("total").index)) if m in d.index]
    inf = d.loc[order, "informative"].astype(bool)
    mean_row = d.loc[[m for m in order if inf[m]]][[k for k, _ in DECOMP_STEPS] + ["total"]].mean()
    rows = [(f"mean (internal AUC ≥ {DECOMP_MIN_AUC_IN:.2f})", mean_row, True)] + \
           [(m, d.loc[m], bool(inf[m])) for m in order]
    for i, (_, r, ok) in enumerate(rows):
        y = -i - (0.6 if i else 0)          # small gap under the mean row
        pos = neg = 0.0
        for k, _ in DECOMP_STEPS:
            v = r[k]
            if v != v:
                continue
            left = pos if v >= 0 else neg
            ax.barh(y, v, left=left, height=bar_h, color=DECOMP_COLOURS[k],
                    alpha=1 if ok else .35, lw=0)
            if v >= 0:
                pos += v
            else:
                neg += v
        ax.plot([r["total"]] * 2, [y - bar_h / 2, y + bar_h / 2], color="black", lw=1.2)
    ys = [-i - (0.6 if i else 0) for i in range(len(rows))]
    ax.set_yticks(ys)
    ax.set_yticklabels([n if i == 0 else pretty(n) for i, (n, _, _) in enumerate(rows)]
                       if show_names else [], fontsize=name_size)
    ax.axvline(0, color="#475569", lw=.8)
    ax.set_ylim(min(ys) - .7, .7)
    return rows


def figure_decomposition(pm_):
    if pm_ is None or pm_.empty:
        return
    d = pm_[pm_["population"] == "covered"]
    fig, ax = plt.subplots(figsize=(9, max(4.5, .32 * len(d) + 2)))
    plot_decomposition(ax, d, name_size=8)
    hs = [plt.Rectangle((0, 0), 1, 1, color=DECOMP_COLOURS[k], label=name)
          for k, name in DECOMP_STEPS] + \
         [plt.Line2D([], [], color="black", lw=1.2,
                     label="total drop (in-domain minus NIH-full AUC)")]
    ax.set_xlabel("AUC points (positive = lost, negative = gained)")
    ax.set_title(f"Exploratory decomposition of the NIH-full drop (training source: "
                 f"{TRAIN_SOURCE})\nfaded rows: in-domain AUC < {DECOMP_MIN_AUC_IN}, not in the "
                 "mean", fontsize=10)
    ax.legend(handles=hs, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2,
              frameon=False)
    ax.grid(axis="x", alpha=.3)
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    save_figure(fig, "fig32_drop_decomposition")
    plt.show()


decomposition = drop_decomposition()
figure_decomposition(decomposition)
"""

# ======================================================================================
# Section 24 add-on: cohort characteristics and flow counts
# ======================================================================================

CODE_COHORT = r"""#@title Cohort characteristics (age, sex, view) and flow counts for the study flowchart
def _nih_demographics():
    '''Image-level NIH metadata. Ages above 100 years are data-entry errors in the release.'''
    path = _get_csv(NIH_LABEL_FILE)
    if path is None:
        return None, 0
    de = pd.read_csv(path)
    de.columns = [c.strip() for c in de.columns]
    keep = [c for c in ("Image Index", "Patient ID", "Patient Age", "Patient Gender",
                        "View Position") if c in de.columns]
    de = de[keep].drop_duplicates("Image Index").copy()
    n_bad = 0
    if "Patient Age" in de:
        age = pd.to_numeric(de["Patient Age"].astype(str).str.extract(r"(\d+)")[0],
                            errors="coerce")
        n_bad = int((age > 100).sum())
        de["age"] = age.where(age <= 100)
    return de, n_bad


def _rsna_to_nih():
    if globals().get("R1_ALL") is None:
        return {}
    return dict(zip(R1_ALL["rsna_id"].astype(str), R1_ALL["Image Index"].astype(str)))


def _describe(cohort, g, label_source, demo, image_index=None):
    r = {"direction": TRAIN_SOURCE, "cohort": cohort, "label source": label_source,
         "images": len(g), "positives": int(g["label"].sum()),
         "positives_pct": 100 * float(g["label"].mean()) if len(g) else float("nan")}
    names = image_index if image_index is not None else (
        g["Image Index"] if "Image Index" in g else None)
    if demo is None or names is None:
        r.update({"demographics": "not released"})
        return r
    m = pd.DataFrame({"Image Index": pd.Series(names).astype(str).to_numpy()}).merge(
        demo, on="Image Index", how="left")
    found = m["Patient ID"].notna() if "Patient ID" in m else pd.Series(False, index=m.index)
    r["demographics"] = f"{int(found.sum())}/{len(m)} images linked to NIH metadata"
    if not found.any():
        return r
    m = m[found]
    r["patients"] = int(m["Patient ID"].nunique())
    if "age" in m and m["age"].notna().any():
        q1, q2, q3 = m["age"].quantile([.25, .5, .75])
        r.update({"age_median": q2, "age_q1": q1, "age_q3": q3})
    if "Patient Gender" in m and m["Patient Gender"].notna().any():
        sx = m["Patient Gender"].dropna().astype(str).str.upper()
        r.update({"female_n": int((sx == "F").sum()), "female_pct": 100 * (sx == "F").mean()})
    if "View Position" in m and m["View Position"].notna().any():
        vp = m["View Position"].dropna().astype(str).str.upper()
        r.update({"ap_n": int((vp == "AP").sum()), "ap_pct": 100 * (vp == "AP").mean()})
    return r


def cohort_characteristics():
    demo, n_bad_age = _nih_demographics()
    to_nih = _rsna_to_nih()
    src_label = {"kermany": "expert-graded diagnosis", "rsna": "radiologist (RSNA/STR)",
                 "nih": "NLP-mined from reports"}
    rows = []

    def names_for(ds, g):
        if ds == "rsna":
            return g["patient_id"].astype(str).map(to_nih)
        if ds == "nih":
            return g["path"].map(lambda q: Path(str(q)).name)
        return None

    src = index[index["dataset"] == TRAIN_SOURCE]
    for sp in ("train", "val", "test"):
        g = src[src["split"] == sp]
        if len(g):
            rows.append(_describe(f"{TRAIN_SOURCE} {sp}", g, src_label.get(TRAIN_SOURCE, "?"),
                                  demo, names_for(TRAIN_SOURCE, g)))
    for ds, g in EXT_DFS.items():
        rows.append(_describe(f"external: {EXT_NAMES.get(ds, ds)}", g, src_label.get(ds, "?"),
                              demo, names_for(ds, g)))
    if NIH_EVAL is not None:
        rows.append(_describe("external: NIH-full arm", NIH_EVAL, src_label["nih"], demo))
    if EXPD.get("available"):
        rows.append(_describe("same-image test set (covered)", EXPD["eval"][EXPD["covered"]],
                              "NLP label and radiologist label (R1)", demo))
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS_DIR / "cohort_characteristics.csv", index=False)
    show = [c for c in ("cohort", "images", "patients", "positives", "age_median", "female_pct",
                        "ap_pct", "demographics") if c in t]
    print(t[show].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    if n_bad_age:
        print(f"\n{n_bad_age} NIH images list an age above 100 years; treated as missing.")

    # Counts for the journal flowchart (Figure 1 of the submission package).
    flow = {"direction": TRAIN_SOURCE, "n_bad_age": n_bad_age,
            "splits": {sp: [int(len(g)), int(g["label"].sum())]
                       for sp, g in src.groupby("split")},
            "external": {ds: [int(len(g)), int(g["label"].sum())] for ds, g in EXT_DFS.items()},
            "n_models": len(model_tags("test")), "n_seeds": int(CFG.n_seeds)}
    if NIH_META.exists():
        sel = pd.read_csv(NIH_META)
        flow["nih_selection"] = [int(len(sel)), int(sel["label"].sum())]
    if NIH_EVAL is not None:
        flow["nih_leak_removed"] = int(globals().get("NIH_LEAK_REMOVED", 0) or 0)
        flow["nih_arm"] = [int(len(NIH_EVAL)), int(NIH_EVAL["label"].sum())]
    if EXPD.get("available"):
        ev, cov = EXPD["eval"], EXPD["covered"]
        reread = ev["rsna_class"].notna()
        d = ev[cov]
        flow.update({"reread": int(reread.sum()),
                     "reread_in_pool": int((reread & ev["in_train_pool"]).sum()),
                     "covered": [int(cov.sum()), int(d["label"].sum()),
                                 int(d["r1_opacity"].sum())],
                     "covered_patient_disjoint": int((cov & ~ev["patient_in_pool"].to_numpy()).sum()),
                     "covered_classes": {str(k): int(v) for k, v in
                                         d["rsna_class"].value_counts().items()}})
    (RESULTS_DIR / "flow_counts.json").write_text(json.dumps(flow, indent=1), encoding="utf-8")
    return t


cohort = cohort_characteristics()
"""

# ======================================================================================
# Section 24b: European Radiology Experimental submission package
# ======================================================================================

MD_ERX = r"""### 24b. European Radiology Experimental submission package

Target: **European Radiology Experimental**, article type *Original Article* (main text ≤ 3,000
words, ≤ 6 figures, ≤ 5 tables, structured abstract ≤ 250 words, three key points, 3-5
keywords, graphical abstract, Declarations). The cell below runs once **both** directions have
finished and writes `erx_submission/` next to the two run folders:

| File | Contents |
|---|---|
| `figure_1` … `figure_6` (`.tif`, `.pdf`) | Main figures drawn at final size: 170 mm wide, sans-serif 7-8 pt, lower-case bold panel letters, no titles or figure numbers inside the image. TIFF is 600 dpi with LZW compression; the PDF is vector |
| `table_1` … `table_5` (`.docx`, `.csv`) | Main tables, editable, no colour or shading, abbreviations defined in a footnote |
| `Additional_file_1.pdf` | Every supplementary figure from both directions, numbered Fig. S1… with its caption |
| `Additional_file_2.xlsx` | Every supplementary table, one sheet each, with an index sheet (a zip of CSVs if Excel writing is unavailable) |
| `CLAIM_2024_checklist.docx` | The 44-item checklist (Section 23) |
| `graphical_abstract_visual` (`.tif`, `.pdf`) | The central image for the journal's graphical-abstract template (PowerPoint, from the journal's website) |
| `SUBMISSION_CHECKLIST.md` | Figure captions, table titles, key numbers, and the journal's formatting rules |

Figure 1 is the study flowchart the journal asks for. Figure 5 and the decomposition rows of
Table 4 are exploratory (DEVIATIONS.md #10) and are labelled so in their captions.
"""

CODE_ERX = r"""#@title European Radiology Experimental package: figures, tables, additional files
import io
import logging
import textwrap
import zipfile as _zip
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from PIL import Image as _PILImage

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
ERX_DIR = DRIVE_ROOT / RUN_NAME / "erx_submission"
MM = 1 / 25.4
ERX_W = 170 * MM                         # double-column width; single column is 85 mm
ERX_DPI = 600                            # Springer: combination artwork 600 dpi
ERX_RC = {"font.family": "sans-serif",
          "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
          "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
          "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
          "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
          "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
          "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
          "figure.facecolor": "white", "axes.facecolor": "white"}
DIRS = ("kermany", "rsna")
DLABEL = {"kermany": "Trained on Kermany (paediatric)", "rsna": "Trained on RSNA (adult)"}
DSHORT = {"kermany": "Kermany-trained", "rsna": "RSNA-trained"}
EXT_SHORT = {"nih": "NIH 5% sample\n(NLP label)", "nihfull": "NIH full\n(NLP label)",
             "nihexpert": "NIH, boxed\npositives", "nihnlponly": "NIH, NLP-only\npositives",
             "rsna": "RSNA\n(radiologist)", "kermany": "Kermany\n(paediatric)"}
FAM_SHORT = {"WSF-Net ablation ladder": "WSF-Net ablation ladder",
             "Fine-tuned CNN": "Fine-tuned CNN",
             "Frozen ImageNet encoder + linear probe": "Frozen ImageNet encoder, linear probe",
             "Frozen CXR foundation model + linear probe": "Frozen CXR foundation model, linear probe"}
ERX_LOG = {"figures": [], "tables": [], "notes": []}


def _r(s, name, sub=""):
    f = DRIVE_ROOT / RUN_NAME / s / "results" / sub / name
    if not f.exists():
        return None
    if f.suffix == ".json":
        return json.loads(f.read_text(encoding="utf-8"))
    try:
        return pd.read_csv(f, keep_default_na="verdicts" not in name)
    except pd.errors.EmptyDataError:
        return None


def fmt_p(p):
    '''Journal style: p < 0.001; three decimals when small or near 0.05; two otherwise.'''
    if p != p:
        return "n/a"
    if p < 0.001:
        return "p < 0.001"
    if p > 0.99:
        return "p > 0.99"
    if p < 0.01 or 0.04 <= p < 0.06:
        return f"p = {p:.3f}"
    return f"p = {p:.2f}"


def f3(v, k=3):
    return "n/a" if v is None or v != v else f"{v:.{k}f}"


def panel(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom")


def erx_figure(n, fig, caption):
    '''Save at exactly the drawn size: vector PDF and 600-dpi LZW TIFF (RGB).'''
    ERX_DIR.mkdir(parents=True, exist_ok=True)
    w_mm = fig.get_figwidth() / MM
    pdf, tif = ERX_DIR / f"figure_{n}.pdf", ERX_DIR / f"figure_{n}.tif"
    fig.savefig(pdf)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=ERX_DPI)
    im = _PILImage.open(buf).convert("RGB")
    im.save(tif, compression="tiff_lzw", dpi=(ERX_DPI, ERX_DPI))
    mb = tif.stat().st_size / 1e6
    if mb > 10:                                   # journal limit per file
        im.resize((im.width // 2, im.height // 2), _PILImage.LANCZOS).save(
            tif, compression="tiff_lzw", dpi=(ERX_DPI // 2, ERX_DPI // 2))
        mb = tif.stat().st_size / 1e6
    ERX_LOG["figures"].append((n, caption, f"{w_mm:.0f} x {fig.get_figheight() / MM:.0f} mm",
                               f"{mb:.1f} MB"))
    print(f"  figure_{n}: {w_mm:.0f} x {fig.get_figheight() / MM:.0f} mm, TIFF {mb:.1f} MB")
    plt.show()
    plt.close(fig)


def _docx_table(path, title, df, footnote):
    try:
        import docx
        from docx.enum.section import WD_ORIENT
        from docx.shared import Pt
    except ImportError:
        return False
    doc = docx.Document()
    st = doc.styles["Normal"]
    st.font.name = "Arial"
    st.font.size = Pt(9)
    if df.shape[1] > 6:
        sec = doc.sections[0]
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    head, _, rest = title.partition(" ")
    num, _, text = rest.partition(" ")
    p = doc.add_paragraph()
    p.add_run(f"{head} {num}").bold = True
    p.add_run(f" {text}")
    t = doc.add_table(rows=1, cols=df.shape[1])
    t.style = "Table Grid"
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        cell.text = ""
        cell.paragraphs[0].add_run(str(c)).bold = True
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row):
            s = str(v)
            par = cells[j].paragraphs[0]
            if s.startswith("p ") or s.startswith("p<"):
                par.add_run("p").italic = True     # journal style: italic lower-case p
                par.add_run(s[1:])
            else:
                par.add_run(s)
    for line in footnote:
        fp = doc.add_paragraph()
        fp.add_run(line).font.size = Pt(8)
    doc.save(str(path))
    return True


def erx_table(n, df, title, footnote):
    '''title: "Table N Words..." (<= 15 words after the number); footnote: list of lines.'''
    ERX_DIR.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(f3)
    df = df.fillna("n/a").astype(str)
    df.to_csv(ERX_DIR / f"table_{n}.csv", index=False)
    ok = _docx_table(ERX_DIR / f"table_{n}.docx", title, df, footnote)
    n_words = len(title.split()) - 2
    ERX_LOG["tables"].append((n, title, footnote, "docx + csv" if ok else "csv only"))
    if n_words > 15:
        ERX_LOG["notes"].append(f"Table {n} title has {n_words} words (journal limit 15).")
    print(f"  table_{n}: {len(df)} rows x {df.shape[1]} columns"
          + ("" if ok else " (python-docx missing: CSV only)"))


# ------------------------------------------------------------------ main figures
def fig1_flow():
    fl = {s: _r(s, "flow_counts.json") for s in DIRS}
    if any(v is None for v in fl.values()):
        print("  figure_1 skipped: flow_counts.json missing in a direction")
        return
    K, R = fl["kermany"], fl["rsna"]
    fig = plt.figure(figsize=(ERX_W, 135 * MM))
    ax = fig.add_axes([.005, .005, .99, .99])     # the whole canvas: no default margins
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, text, w=.27, h=.085, fc="white", ls="-"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, linestyle=ls,
                                    boxstyle="round,pad=0.003,rounding_size=0.008",
                                    fc=fc, ec="black", lw=.6))
        ax.text(x, y, text, ha="center", va="center", fontsize=6.3, linespacing=1.25)

    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=.6,
                                    mutation_scale=6, shrinkA=0, shrinkB=0))

    def sp(f, s):
        v = f["splits"].get(s, [0, 0])
        return f"{v[0]} ({v[1]})"

    def side(y, x_from, x_to):            # exclusion branch off the main NIH path
        ax.plot([x_from, x_to], [y, y], color="black", lw=.6)
        arr(x_to - .001, y, x_to, y)

    # left block: the two training sources
    box(.13, .93, "Kermany paediatric\nradiographs\nlabel: expert-graded diagnosis",
        w=.245, h=.1, fc="#F2F2F2")
    box(.385, .93, "RSNA Pneumonia Detection\nChallenge (adult)\nlabel: radiologists (RSNA/STR)",
        w=.245, h=.1, fc="#F2F2F2")
    box(.13, .74, f"Train {sp(K, 'train')}\nValidation {sp(K, 'val')}\n"
                  f"Internal test {sp(K, 'test')}", w=.245, h=.12)
    box(.385, .74, f"Lung Opacity vs Normal only\nTrain {sp(R, 'train')}\n"
                   f"Validation {sp(R, 'val')}\nInternal test {sp(R, 'test')}", w=.245, h=.14)
    arr(.13, .88, .13, .80)
    arr(.385, .88, .385, .81)
    box(.26, .50, f"{K['n_models']} architectures x {K['n_seeds']} seeds,\n"
                  "trained once per source;\ncheckpoint chosen on\nvalidation AUC", w=.27, h=.13)
    arr(.13, .68, .21, .565)
    arr(.385, .67, .31, .565)
    box(.26, .24, "Internal testing: own test split\nExternal testing: the other\n"
                  "source, the NIH-full set and\nthe same-image test set", w=.3, h=.13)
    arr(.26, .435, .26, .305)
    # right block: NIH main path (x = xm) with exclusions branching right
    xm, xs = .66, .895
    box(xm, .93, "NIH ChestX-ray14\n112,120 radiographs\nlabel: NLP-mined from reports",
        w=.26, h=.1, fc="#F2F2F2")
    sel = K.get("nih_selection", [0, 0])
    box(xm, .74, f"Selected: all Pneumonia\nradiographs + 3 No Finding\nper Pneumonia\n"
                 f"n = {sel[0]} ({sel[1]} Pneumonia)", w=.26, h=.13)
    arr(xm, .88, xm, .805)
    box(xs, .615, f"Excluded: duplicate of\na training radiograph\n"
                  f"Kermany-trained {K.get('nih_leak_removed', 'n/a')}\n"
                  f"RSNA-trained {R.get('nih_leak_removed', 'n/a')}", w=.2, h=.12,
        fc="#F2F2F2", ls="--")
    side(.615, xm, xs - .1)
    ka, ra = K.get("nih_arm", [0, 0]), R.get("nih_arm", [0, 0])
    box(xm, .47, f"NIH-full external test set\nKermany-trained {ka[0]} ({ka[1]})\n"
                 f"RSNA-trained {ra[0]} ({ra[1]})", w=.26, h=.11)
    arr(xm, .675, xm, .525)
    nk = ka[0] - K.get("reread", 0)
    nr = ra[0] - R.get("reread", 0)
    box(xs, .325, f"Excluded: not re-read by\nRSNA/STR radiologists\n"
                  f"Kermany-trained {nk}\nRSNA-trained {nr}\nRSNA copy in training pool\n"
                  f"RSNA-trained {R.get('reread_in_pool', 'n/a')}", w=.2, h=.19,
        fc="#F2F2F2", ls="--")
    side(.325, xm, xs - .1)
    kc, rc = K.get("covered", [0, 0, 0]), R.get("covered", [0, 0, 0])
    box(xm, .12, f"Same-image test set\nKermany-trained {kc[0]}\n(NLP+ {kc[1]}, "
                 f"radiologist+ {kc[2]})\nRSNA-trained {rc[0]}\n(NLP+ {rc[1]}, "
                 f"radiologist+ {rc[2]})", w=.26, h=.17)
    arr(xm, .415, xm, .205)
    arr(.41, .24, xm - .13, .44)
    erx_figure(1, fig,
               "Study flowchart. Counts are radiographs, with positives in parentheses. Each "
               "architecture was trained separately on the Kermany and on the RSNA training "
               "split and tested on its own internal test split, on the other source, and on "
               "the NIH-full set. Dashed boxes are exclusions. The same-image test set holds "
               "NIH radiographs that RSNA/STR radiologists re-read for the RSNA challenge; each "
               "has both an NLP label and a radiologist label. Lung Opacity vs Normal: RSNA "
               "radiographs labelled 'No Lung Opacity / Not Normal' were not used for training. "
               "NIH, National Institutes of Health; NLP, natural language processing; RSNA, "
               "Radiological Society of North America; STR, Society of Thoracic Radiology")


def fig2_invariance():
    dd = {s: _r(s, "external_drops_by_model.csv") for s in DIRS}
    if any(v is None for v in dd.values()):
        print("  figure_2 skipped")
        return
    fig, axes = plt.subplots(1, 2, figsize=(ERX_W, 82 * MM), sharey=True, layout="constrained")
    rng = np.random.default_rng(0)
    low = False
    for ax, s, L in zip(axes, DIRS, "ab"):
        d = dd[s]
        ok = d["auc_in"] >= 0.70
        low |= bool((~ok).any())
        order = list((d[ok] if ok.any() else d).groupby("external")["drop"].mean()
                     .sort_values().index)
        for i, e in enumerate(order):
            g = d[d["external"] == e]
            gi, gx = g[g["auc_in"] >= 0.70], g[g["auc_in"] < 0.70]
            ax.scatter(i + rng.uniform(-.2, .2, len(gi)), gi["drop"], s=9,
                       c=[colour(m) for m in gi["model"]], lw=0, zorder=3)
            ax.scatter(i + rng.uniform(-.2, .2, len(gx)), gx["drop"], s=8, facecolors="none",
                       edgecolors=[colour(m) for m in gx["model"]], lw=.6, zorder=2)
            if len(gi):
                ax.hlines(gi["drop"].median(), i - .32, i + .32, color="black", lw=1, zorder=4)
        ax.axhline(0, color="#7F7F7F", lw=.5, zorder=1)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([EXT_SHORT.get(e, e) for e in order], fontsize=6)
        ax.set_title(DLABEL[s], loc="left")
        panel(ax, L)
    axes[0].set_ylabel("Drop in AUC from the internal test")
    hs = [plt.Line2D([], [], ls="", marker="o", ms=3.5, color=c, label=FAM_SHORT[f])
          for f, c in FAMILY_COLOURS.items()]
    hs.append(plt.Line2D([], [], color="black", lw=1, label="median"))
    if low:
        hs.append(plt.Line2D([], [], ls="", marker="o", ms=3.5, mfc="none", mec="#475569",
                             label="internal AUC < 0.70 (not in median)"))
    fig.legend(handles=hs, loc="outside lower center", ncol=3, frameon=False)
    erx_figure(2, fig,
               "Drop in area under the receiver operating characteristic curve (AUC) from the "
               "internal test to each external test set, one point per architecture (mean of "
               "three seeds), coloured by model family; black bars are medians. **a** Models "
               "trained on Kermany paediatric radiographs. **b** Models trained on RSNA adult "
               "radiographs. Boxed positives: NIH Pneumonia radiographs with a radiologist-drawn "
               "box; NLP-only positives: the remaining NIH Pneumonia radiographs; both arms share "
               "the same negatives. The spread of each drop across architectures is in "
               "Additional file 2. NIH, National Institutes "
               "of Health; NLP, natural language processing; RSNA, Radiological Society of "
               "North America")


def _model_order(frames, col):
    allm = pd.concat([f[["model", col]] for f in frames]).groupby("model")[col].mean()
    return list(allm.sort_values().index)


def fig3_same_image():
    sm = {s: _r(s, "expD_same_image.csv") for s in DIRS}
    ps = {s: _r(s, "expD_same_image_per_seed.csv") for s in DIRS}
    ag = {s: _r(s, "expD_label_agreement.csv") for s in DIRS}
    if any(v is None or not len(v) for v in list(sm.values()) + list(ps.values())):
        print("  figure_3 skipped")
        return
    order = _model_order(list(sm.values()), "auc_r1_label")
    fig = plt.figure(figsize=(ERX_W, 105 * MM), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15])
    a0 = fig.add_subplot(gs[0])
    a1 = fig.add_subplot(gs[1], sharey=a0)
    a2 = fig.add_subplot(gs[2])
    for ax, s, L in ((a0, "kermany", "a"), (a1, "rsna", "b")):
        t = sm[s].set_index("model").reindex(order)
        yy = np.arange(len(order))
        ax.hlines(yy, t["auc_nih_label"], t["auc_r1_label"], color="#BFBFBF", lw=1.2)
        ax.scatter(t["auc_nih_label"], yy, s=10, color="#E69F00", zorder=3,
                   label="scored against the NLP label")
        ax.scatter(t["auc_r1_label"], yy, s=10, color="#0072B2", zorder=3,
                   label="scored against the radiologist label")
        ax.set_yticks(yy)
        ax.set_yticklabels([pretty(m) for m in order], fontsize=5.8)
        ax.set_xlabel("AUC on identical radiographs")
        ax.set_title(DSHORT[s], loc="left")
        panel(ax, L)
    plt.setp(a1.get_yticklabels(), visible=False)
    markers = {"kermany": "o", "rsna": "s"}
    lo_, hi_ = DP_CRIT["P2_ratio"][:2]
    hs = [plt.Line2D([], [], ls="", marker="o", ms=3.5, color="#E69F00",
                     label="a, b: AUC against NLP label"),
          plt.Line2D([], [], ls="", marker="o", ms=3.5, color="#0072B2",
                     label="a, b: AUC against radiologist label")] + \
         [plt.Line2D([], [], ls="", marker=markers[s], ms=3.5, color="#475569",
                     label=f"c: {DSHORT[s]}") for s in DIRS] + \
         [plt.Line2D([], [], ls="", marker="o", ms=3.5, color=c, label=f"c: {FAM_SHORT[f]}")
          for f, c in FAMILY_COLOURS.items()] + \
         [plt.Line2D([], [], ls="--", color="black", lw=.7, label="c: observed = predicted"),
          plt.Rectangle((0, 0), 1, 1, color="#BFBFBF", alpha=.35,
                        label=f"c: pre-specified ratio band {lo_}-{hi_}")]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, frameon=False, fontsize=6.3,
               columnspacing=1.2, handletextpad=.3)
    xmax = 0
    for s in DIRS:
        p = ps[s]
        xmax = max(xmax, float(p["pred_gap_closed_form"].max()), float(p["gap"].max()))
        a2.scatter(p["pred_gap_closed_form"], p["gap"], s=8, marker=markers[s], lw=0, alpha=.85,
                   c=[colour(m) for m in p["model"]], label=DSHORT[s])
    xs = np.linspace(0, xmax * 1.08, 50)
    a2.plot(xs, xs, "k--", lw=.7)
    a2.fill_between(xs, lo_ * xs, hi_ * xs, color="#BFBFBF", alpha=.35, lw=0)
    a2.axhline(0, color="#7F7F7F", lw=.5)
    a2.set_xlabel("Predicted gap (closed form)")
    a2.set_ylabel("Observed gap (radiologist-label AUC\nminus NLP-label AUC)")
    panel(a2, "c", x=-0.12)
    m = {s: (ag[s][ag[s]["role"].str.contains("D-P1", na=False)]["markedness"].iloc[0]
             if ag[s] is not None and ag[s]["role"].str.contains("D-P1", na=False).any()
             else float("nan")) for s in DIRS}
    erx_figure(3, fig,
               "Same-image test. Each model scores each radiograph once; the score is then "
               "evaluated against the NIH NLP label and against the RSNA/STR radiologist "
               "label of the same radiograph. **a, b** AUC against each label per architecture "
               "(mean of three seeds) for Kermany-trained (**a**) and RSNA-trained (**b**) "
               "models. **c** Observed gap against the gap predicted by the class-conditional "
               "label-noise formula, (AUC against the radiologist label minus 0.5) x (1 minus "
               f"markedness), with markedness measured on these radiographs "
               f"({f3(m['kermany'])} and {f3(m['rsna'])}); one point per model and seed, "
               "coloured by model family. AUC, area under the receiver operating "
               "characteristic curve; NIH, National Institutes of Health; NLP, natural "
               "language processing; RSNA, Radiological Society of North America; STR, "
               "Society of Thoracic Radiology")


def fig4_score_by_class():
    bc = {s: _r(s, "expD_score_by_class.csv") for s in DIRS}
    if any(v is None or not len(v) for v in bc.values()):
        print("  figure_4 skipped")
        return
    order = ["NIH+ / Lung Opacity", f"NIH+ / {NOT_NORMAL}", "NIH+ / Normal",
             "NIH- / Lung Opacity", f"NIH- / {NOT_NORMAL}", "NIH- / Normal"]
    short = {"Lung Opacity": "opacity", NOT_NORMAL: "not normal", "Normal": "normal"}
    fig, axes = plt.subplots(1, 2, figsize=(ERX_W, 78 * MM), sharey=True, layout="constrained")
    rng = np.random.default_rng(1)
    for ax, s, L in zip(axes, DIRS, "ab"):
        b = bc[s]
        cells = [c for c in order if c in set(b["cell"])]
        n = b.groupby("cell")["n"].first()
        for i, c in enumerate(cells):
            g = b[b["cell"] == c]
            ax.scatter(i + rng.uniform(-.2, .2, len(g)), g["mean_score"], s=7, lw=0,
                       c=[colour(m) for m in g["model"]], zorder=3)
            ax.hlines(g["mean_score"].median(), i - .3, i + .3, color="black", lw=1, zorder=4)
        ax.set_xticks(range(len(cells)))
        lab = []
        for c in cells:
            nih, _, rad = c.partition(" / ")
            lab.append(f"NLP {'+' if nih.endswith('+') else '-'}\nradiologist:\n"
                       f"{short.get(rad, rad)}\nn = {int(n.get(c, 0))}")
        ax.set_xticklabels(lab, fontsize=5.8)
        ax.axvline(2.5, color="#BFBFBF", lw=.5)
        ax.set_title(DLABEL[s], loc="left")
        ax.set_ylim(0, 1)
        panel(ax, L)
    axes[0].set_ylabel("Mean predicted probability of pneumonia")
    hs = [plt.Line2D([], [], ls="", marker="o", ms=3.5, color=c, label=FAM_SHORT[f])
          for f, c in FAMILY_COLOURS.items()] + \
         [plt.Line2D([], [], color="black", lw=1, label="median")]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, frameon=False)
    erx_figure(4, fig,
               "Where the two labels disagree. Mean predicted probability of pneumonia per "
               "architecture (mean of three seeds), in each combination of NIH NLP label and "
               "RSNA/STR radiologist class, on the same-image test set. **a** Kermany-trained. "
               "**b** RSNA-trained. Models score radiographs by the radiologist class: NLP-"
               "positive radiographs that radiologists called normal score low, and "
               "NLP-negative radiographs with radiologist-confirmed opacity score high. "
               "'Not normal' is the RSNA class 'No Lung Opacity / Not Normal'. NIH, National "
               "Institutes of Health; NLP, natural language processing; RSNA, Radiological "
               "Society of North America; STR, Society of Thoracic Radiology")


def fig5_decomposition():
    dm = {s: _r(s, "drop_decomposition.csv") for s in DIRS}
    if any(v is None or not len(v) for v in dm.values()):
        print("  figure_5 skipped")
        return
    dm = {s: v[v["population"] == "covered"] for s, v in dm.items()}
    order = _model_order(list(dm.values()), "total")[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(ERX_W, 112 * MM), sharex=True, layout="constrained")
    for ax, s, L in zip(axes, DIRS, "ab"):
        plot_decomposition(ax, dm[s], order=order, show_names=(s == DIRS[0]), bar_h=.7,
                           name_size=5.8)
        ax.set_title(DLABEL[s], loc="left")
        ax.set_xlabel("AUC points (positive = lost)")
        panel(ax, L)
    hs = [plt.Rectangle((0, 0), 1, 1, color=DECOMP_COLOURS[k], label=nm)
          for k, nm in DECOMP_STEPS] + \
         [plt.Line2D([], [], color="black", lw=1.2, label="total drop to the NIH-full set")]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, frameon=False)
    erx_figure(5, fig,
               "Exploratory (post hoc) decomposition of the drop from the internal test to the "
               "NIH-full set. The same scores are re-evaluated along a chain in which each step "
               "changes one thing: the radiographs (NIH copies re-read by radiologists, "
               "Lung Opacity vs Normal, as in RSNA training), the negatives (radiologist 'Not "
               "Normal' radiographs added), the label (NLP instead of radiologist), and the "
               "population (radiographs not re-read). The steps add up to the total drop "
               "(black tick). Top row: mean of models with internal AUC of at least 0.70; "
               "faded rows are excluded from it. **a** Kermany-trained. **b** RSNA-trained. "
               "AUC, area under the receiver operating characteristic curve; NIH, National "
               "Institutes of Health; NLP, natural language processing; RSNA, Radiological "
               "Society of North America")


def fig6_closed_form():
    sm = {s: _r(s, "expD_same_image.csv") for s in DIRS}
    ag = {s: _r(s, "expD_label_agreement.csv") for s in DIRS}
    if any(v is None or not len(v) for v in list(sm.values()) + list(ag.values())):
        print("  figure_6 skipped")
        return
    fig, axes = plt.subplots(1, 2, figsize=(ERX_W, 80 * MM), sharey=True, layout="constrained")
    for ax, s, L in zip(axes, DIRS, "ab"):
        t = sm[s]
        p = ag[s][ag[s]["role"].str.contains("D-P1", na=False)]
        ax.scatter(t["auc_in_domain"], t["auc_nihfull_arm"], s=10, lw=0,
                   c=[colour(m) for m in t["model"]], zorder=3)
        x0 = min(float(t["auc_in_domain"].min()), .85) - .02
        xs = np.linspace(x0, 1, 50)
        if len(p):
            M, lo, hi = p.iloc[0][["markedness", "markedness_lo", "markedness_hi"]]
            ax.plot(xs, .5 + (xs - .5) * M, color="#0072B2", lw=1,
                    label=f"predicted from measured markedness ({M:.3f})")
            ax.fill_between(xs, .5 + (xs - .5) * lo, .5 + (xs - .5) * hi, color="#0072B2",
                            alpha=.15, lw=0, label="95% confidence interval")
        ax.plot(xs, xs, color="black", lw=.5, ls=":", label="no drop")
        ax.set_xlabel("Internal test AUC")
        ax.set_title(DLABEL[s], loc="left")
        ax.legend(loc="upper left", frameon=False)
        panel(ax, L)
    axes[0].set_ylabel("NIH-full AUC (NLP label)")
    fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", ms=3.5, color=c, label=FAM_SHORT[f])
                        for f, c in FAMILY_COLOURS.items()],
               loc="outside lower center", ncol=len(FAMILY_COLOURS), frameon=False)
    erx_figure(6, fig,
               "External AUC on the NIH-full set against internal test AUC, one point per "
               "architecture (mean of three seeds), coloured by model family. The blue line is "
               "the class-conditional label-noise prediction, 0.5 + (internal AUC minus 0.5) x "
               "markedness, with markedness of the NLP label measured against RSNA/STR "
               "radiologists; the band is its 95% confidence interval. **a** Kermany-trained. "
               "**b** RSNA-trained. AUC, area under the receiver operating characteristic "
               "curve; NIH, National Institutes of Health; NLP, natural language processing; "
               "RSNA, Radiological Society of North America; STR, Society of Thoracic "
               "Radiology")


def graphical_abstract_visual():
    dm = {s: _r(s, "drop_decomposition.csv") for s in DIRS}
    if any(v is None or not len(v) for v in dm.values()):
        return
    stages = [("auc_in", "Internal\ntest"), ("auc_lo_vs_normal", "NIH copies,\nradiologist label"),
              ("auc_lo_vs_rest", "+ other\nabnormalities"), ("auc_nih_covered", "NLP label,\nsame images"),
              ("auc_arm", "Full NIH\nset")]
    fig, ax = plt.subplots(figsize=(120 * MM, 70 * MM), layout="constrained")
    for s, mk, c in (("kermany", "o", "#E69F00"), ("rsna", "s", "#0072B2")):
        d = dm[s]
        d = d[(d["population"] == "covered") & d["informative"].astype(bool)]
        if d.empty:
            continue
        ys = [d[k].median() for k, _ in stages]
        ax.plot(range(len(stages)), ys, marker=mk, ms=4, color=c, lw=1.2, label=DSHORT[s])
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([n for _, n in stages], fontsize=6.5)
    ax.set_ylabel("Median AUC across architectures")
    ax.legend(frameon=False, loc="lower left")
    ERX_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ERX_DIR / "graphical_abstract_visual.pdf")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=ERX_DPI)
    _PILImage.open(buf).convert("RGB").save(ERX_DIR / "graphical_abstract_visual.tif",
                                            compression="tiff_lzw", dpi=(ERX_DPI, ERX_DPI))
    plt.show()
    plt.close(fig)


# ------------------------------------------------------------------ main tables
def table1_cohort():
    rows = []
    for s in DIRS:
        c = _r(s, "cohort_characteristics.csv")
        if c is None:
            continue
        for _, r in c.iterrows():
            age = (f"{r['age_median']:.0f} [{r['age_q1']:.0f}-{r['age_q3']:.0f}]"
                   if "age_median" in r and r["age_median"] == r["age_median"] else "n/a")
            fem = (f"{int(r['female_n'])} ({r['female_pct']:.1f})"
                   if "female_n" in r and r["female_n"] == r["female_n"] else "n/a")
            ap = (f"{int(r['ap_n'])} ({r['ap_pct']:.1f})"
                  if "ap_n" in r and r["ap_n"] == r["ap_n"] else "n/a")
            pts = (str(int(r["patients"])) if "patients" in r and r["patients"] == r["patients"]
                   else "n/a")
            rows.append({"Training source": DSHORT[s], "Set": r["cohort"],
                         "Reference label": r["label source"], "Radiographs": int(r["images"]),
                         "Patients": pts,
                         "Positive, n (%)": f"{int(r['positives'])} ({r['positives_pct']:.1f})",
                         "Age, median [IQR]": age, "Female, n (%)": fem, "AP view, n (%)": ap})
    if not rows:
        print("  table_1 skipped")
        return
    erx_table(1, pd.DataFrame(rows), "Table 1 Characteristics of the radiographs in each "
              "training, internal test and external test set",
              ["AP, anteroposterior; IQR, interquartile range; NIH, National Institutes of "
               "Health; NLP, natural language processing; R1, RSNA/STR adjudicated label; "
               "RSNA, Radiological Society of North America; STR, Society of Thoracic "
               "Radiology; n/a, not available.",
               "Age, sex and view were taken from the NIH metadata, linked to RSNA radiographs "
               "through the RSNA mapping file. Kermany: age and sex were not released per "
               "radiograph (children aged 1-5 years according to the source publication). "
               "NIH ages above 100 years (data-entry errors) were treated as missing.",
               "Positives follow each set's own reference label."])


def table2_auc():
    rows = {}
    for s in DIRS:
        d = _r(s, "external_drops_by_model.csv")
        if d is None:
            continue
        other = "rsna" if s == "kermany" else "kermany"
        for m, g in d.groupby("model"):
            r = rows.setdefault(m, {"Model": pretty(m), "Family": FAM_SHORT[family(m)]})
            r[f"{DSHORT[s]}: internal"] = g["auc_in"].iloc[0]
            for e, nm in (("nihfull", "NIH-full"), (other, "other source")):
                v = g.loc[g["external"] == e, "auc_ext"]
                r[f"{DSHORT[s]}: {nm}"] = float(v.iloc[0]) if len(v) else float("nan")
    if not rows:
        print("  table_2 skipped")
        return
    t = pd.DataFrame(rows.values())
    key = [c for c in t.columns if c.endswith(": internal")]
    t = t.sort_values(["Family", key[-1]], ascending=[True, False]).reset_index(drop=True)
    med = {"Model": "Median, all models", "Family": ""}
    med.update({c: t[c].median() for c in t.columns if c not in ("Model", "Family")})
    t = pd.concat([t, pd.DataFrame([med])], ignore_index=True)
    notes = ["AUC, area under the receiver operating characteristic curve, mean of three "
             "seeds; CXR, chest radiograph; NIH, National Institutes of Health; CNN, "
             "convolutional neural network.",
             "Other source: RSNA for Kermany-trained models and Kermany for RSNA-trained "
             "models. Standard deviations and DeLong confidence intervals are in Additional "
             "file 2.",
             "WSF-Net ablation ladder: the wavelet-spatial fusion network and four reduced "
             "variants (Additional file 1)."]
    au = _r("rsna", "rsna_true_patient_audit.csv")       # DEVIATIONS.md #8
    if au is not None and len(au) and int(au["n_shared_patient"].iloc[0]) > 0:
        notes.append(
            f"RSNA identifiers are per radiograph, so the RSNA split is not patient-level: "
            f"{int(au['n_shared_patient'].iloc[0])} of {int(au['n_test'].iloc[0])} RSNA "
            f"internal test radiographs share a patient with the training or validation "
            f"split. On the patient-disjoint remainder the internal AUC is lower by a median "
            f"of {au['difference'].median():.3f} (range {au['difference'].min():.3f}-"
            f"{au['difference'].max():.3f}; Additional file 2).")
    erx_table(2, t, "Table 2 Internal and external test AUC of every architecture in both "
              "training directions", notes)


def table3_agreement():
    rows = []
    for s in DIRS:
        a = _r(s, "expD_label_agreement.csv")
        if a is None:
            continue
        for _, r in a.iterrows():
            ref = ("RSNA/STR: Lung Opacity" if "Lung Opacity" in r["reference"]
                   and "any" not in r["reference"] else "RSNA/STR: any abnormality"
                   if "any" in r["reference"] else "Google: airspace opacity"
                   if "Google" in r["reference"] else r["reference"])
            ctx = r["role"] == "context"
            rows.append({"Training source": "both (no exclusions)" if ctx else DSHORT[s],
                         "Population": r["population"].replace(" (PRIMARY)", ""),
                         "Radiologist reference": ref,
                         "Analysis": ("primary, pre-specified" if "D-P1" in r["role"]
                                      else "pre-specified" if "D-P5" in r["role"]
                                      else r["role"]),
                         "NLP+ (n)": int(r["n_nih_pos"]), "NLP- (n)": int(r["n_nih_neg"]),
                         "PPV [95% CI]": ci(r["ppv"], r["ppv_lo"], r["ppv_hi"]),
                         "NPV [95% CI]": ci(r["npv"], r["npv_lo"], r["npv_hi"]),
                         "Markedness [95% CI]": ci(r["markedness"], r["markedness_lo"],
                                                   r["markedness_hi"])})
    if not rows:
        print("  table_3 skipped")
        return
    t = pd.DataFrame(rows).drop_duplicates(subset=["Population", "Radiologist reference",
                                                   "NLP+ (n)", "NLP- (n)"])
    erx_table(3, t, "Table 3 Agreement of the NIH NLP pneumonia label with radiologist "
              "adjudication",
              ["CI, confidence interval; NLP, natural language processing (NIH label "
               "Pneumonia vs No Finding); NPV, negative predictive value; PPV, positive "
               "predictive value; NIH, National Institutes of Health.",
               "Markedness = PPV + NPV - 1. Wilson intervals for PPV and NPV; bootstrap "
               "interval (2000 resamples) for markedness.",
               "Covered: NIH-full radiographs re-read by RSNA/STR radiologists and not in that "
               "direction's training pool. Any abnormality: radiologist class Lung Opacity or "
               "'No Lung Opacity / Not Normal'. Context rows use every mapped NIH radiograph "
               "with a Pneumonia or No Finding label, without exclusions."])


def table4_same_image():
    def iqr(v):
        q1, q2, q3 = v.quantile([.25, .5, .75])
        return f"{q2:.3f} [{q1:.3f}-{q3:.3f}]"

    cols = {}
    for s in DIRS:
        ps, sm = _r(s, "expD_same_image_per_seed.csv"), _r(s, "expD_same_image.csv")
        ds, fl = _r(s, "drop_decomposition_summary.csv"), _r(s, "flow_counts.json")
        c = {}
        if fl and "covered" in fl:
            k = fl["covered"]
            c["Same-image test set: radiographs (NLP+, radiologist+)"] = \
                f"{k[0]} ({k[1]}, {k[2]})"
        if sm is not None and len(sm):
            c["AUC against the NLP label, median [IQR]"] = iqr(sm["auc_nih_label"])
            c["AUC against the radiologist label, median [IQR]"] = iqr(sm["auc_r1_label"])
            c["Gap, median [IQR]"] = iqr(sm["gap"])
        if ps is not None and len(ps):
            # Same unit as the rows above (architectures, mean of seeds); the two pre-specified
            # D-P2 statistics are over model-seeds and say so.
            pm_ = ps.groupby("model")[["gap_patient_disjoint", "gap_excl_not_normal"]].mean()
            n_pdj = fl.get("covered_patient_disjoint") if fl else None
            c["Gap, patient-disjoint radiographs, median [IQR] (n)"] = \
                iqr(pm_["gap_patient_disjoint"]) + (f" ({n_pdj})" if n_pdj is not None else "")
            c["Gap, 'Not Normal' radiographs excluded, median [IQR]"] = \
                iqr(pm_["gap_excl_not_normal"])
            c["Model-seeds with a positive gap (pre-specified)"] = \
                f"{int((ps['gap'] > 0).sum())}/{len(ps)}"
            c["Observed/predicted gap ratio, median of model-seeds (pre-specified)"] = \
                f3(ps["ratio_obs_pred"].median())
        if ds is not None and len(ds):
            d = ds[ds["population"] == "covered"].set_index("step")
            if "total" in d.index:
                c["Exploratory decomposition, models (n)"] = str(int(d.loc["total", "n_models"]))
                for k, nm in [("total", "Total drop to NIH-full")] + [
                        (k, v[0].upper() + v[1:]) for k, v in DECOMP_STEPS] + [
                        ("c_label_alt", "Label step, reverse order")]:
                    if k in d.index:
                        r = d.loc[k]
                        c[f"  {nm}, mean (% of drop)"] = \
                            f"{r['mean']:+.3f} ({r['pct_of_mean_drop']:.0f}%)"
        cols[DSHORT[s]] = c
    if not cols:
        print("  table_4 skipped")
        return
    keys = list(dict.fromkeys(k for c in cols.values() for k in c))
    t = pd.DataFrame({"Measure": keys, **{s: [c.get(k, "n/a") for k in keys]
                                          for s, c in cols.items()}})
    erx_table(4, t, "Table 4 Same-image test and exploratory decomposition of the external "
              "drop",
              ["AUC, area under the receiver operating characteristic curve; IQR, "
               "interquartile range across architectures; NLP, natural language processing; "
               "NIH, National Institutes of Health.",
               "Gap: AUC against the radiologist label minus AUC against the NLP label, same "
               "radiographs and same scores. Predicted gap: (radiologist-label AUC minus 0.5) "
               "x (1 minus markedness). Gap rows: median [IQR] across architectures, each the "
               "mean of three seeds; rows marked pre-specified are over model-seeds. "
               "Patient-disjoint (n): radiographs whose patient has no radiograph in that "
               "direction's training or validation split, and their number.",
               "Decomposition rows are exploratory (defined after the pre-specified results "
               "were known) and use models with internal AUC of at least 0.70; steps add up "
               "to the total. Positive values are AUC lost."])


def table5_verdicts():
    f = COMBINED_DIR / "tables" / "TableC5_preregistered_verdicts_all.csv"
    if not f.exists():
        print("  table_5 skipped")
        return
    v = pd.read_csv(f, keep_default_na=False)
    lab = {"kermany": "Kermany-trained", "rsna": "RSNA-trained", "both": "both"}
    t = pd.DataFrame({"Prediction": v["id"], "Training source": v["direction"].map(
                          lambda d: lab.get(d, d)),
                      "Criterion": v["prediction"], "Observed": v["observed"],
                      "Verdict": v["verdict"].str.replace(
                          " (outside the predicted interval; refutation threshold not crossed)",
                          "", regex=False)})
    erx_table(5, t, "Table 5 Pre-specified predictions and their verdicts in both training "
              "directions",
              ["Criteria and refutation thresholds were fixed before any radiologist "
               "reference label was read (project analysis plan, DEVIATIONS.md #4) and were "
               "not changed afterwards.",
               "NOT CONFIRMED: outside the predicted interval without crossing the refutation "
               "threshold. D-P3 was pre-specified for the RSNA-trained direction only. "
               "Not evaluated: data required by the criterion were unavailable.",
               "CI, confidence interval; NIH, National Institutes of Health; NPV, negative "
               "predictive value; PPV, positive predictive value; R1, RSNA/STR adjudicated "
               "label; R2, Google adjudicated label."])


# ------------------------------------------------------------------ additional files
def additional_file_1():
    '''Every supplementary figure from both directions in one PDF, one per page.'''
    entries = []
    for s in DIRS:
        idx = DRIVE_ROOT / RUN_NAME / s / "results" / "paper" / "figures"
        for name, _, cap in FIGURES:
            f = idx / f"{name}.png"
            if f.exists():
                entries.append((f, f"{DLABEL[s]}. {cap}"))
    combined_titles = {
        "FigureC1_architecture_invariance_both": "External AUC drop by architecture and "
                                                 "external set, side by side.",
        "FigureC2_same_image_both": "Same radiographs scored against the NLP and the "
                                    "radiologist label, side by side."}
    for f in sorted((COMBINED_DIR / "figures").glob("*.png")):
        entries.append((f, "Both training directions. "
                        + combined_titles.get(f.stem, f.stem.replace("_", " ") + ".")))
    if not entries:
        return []
    out = ERX_DIR / "Additional_file_1.pdf"
    with plt.rc_context({"pdf.fonttype": 42}), PdfPages(out) as pdf:
        fig = plt.figure(figsize=(210 * MM, 297 * MM))
        fig.text(.08, .92, "Additional file 1. Supplementary figures", fontsize=12,
                 fontweight="bold")
        y = .88
        for k, (_, cap) in enumerate(entries, 1):
            for line in textwrap.wrap(f"Fig. S{k}. {cap}", 110):
                fig.text(.08, y, line, fontsize=7)
                y -= .014
            if y < .06:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(210 * MM, 297 * MM))
                y = .94
        pdf.savefig(fig)
        plt.close(fig)
        for k, (f, cap) in enumerate(entries, 1):
            im = _PILImage.open(f).convert("RGB")
            if im.width > 2400:                    # keeps the file a reasonable size
                im = im.resize((2400, int(im.height * 2400 / im.width)), _PILImage.LANCZOS)
            fig = plt.figure(figsize=(210 * MM, 297 * MM))
            ax = fig.add_axes([.06, .16, .88, .76])
            ax.imshow(np.asarray(im))
            ax.axis("off")
            fig.text(.06, .95, f"Fig. S{k}", fontsize=10, fontweight="bold")
            fig.text(.06, .12, "\n".join(textwrap.wrap(cap, 115)), fontsize=8, va="top")
            pdf.savefig(fig)
            plt.close(fig)
    print(f"  Additional_file_1.pdf: {len(entries)} figures, "
          f"{out.stat().st_size / 1e6:.1f} MB")
    return entries


def additional_file_2():
    '''Every supplementary table (both directions + combined) as one workbook.'''
    sheets = []
    for s in DIRS:
        tdir = DRIVE_ROOT / RUN_NAME / s / "results" / "paper" / "tables"
        for f in sorted(tdir.glob("*.csv")):
            sheets.append((f"{s[0].upper()} {f.stem}", f, f"{DLABEL[s]}: {f.stem}"))
    for f in sorted((COMBINED_DIR / "tables").glob("*.csv")):
        sheets.append((f"C {f.stem}", f, f"Both directions: {f.stem}"))
    if not sheets:
        return []
    names, rows = [], []
    for k, (nm, f, desc) in enumerate(sheets, 1):
        sheet = f"S{k} " + nm[:24]
        names.append(sheet[:31])
        rows.append({"Sheet": sheet[:31], "Table": f"Table S{k}", "Contents": desc})
    try:
        import openpyxl  # noqa: F401
        out = ERX_DIR / "Additional_file_2.xlsx"
        with pd.ExcelWriter(out) as xw:
            pd.DataFrame(rows).to_excel(xw, sheet_name="Index", index=False)
            for sheet, (_, f, _) in zip(names, sheets):
                pd.read_csv(f).to_excel(xw, sheet_name=sheet, index=False)
    except ImportError:
        out = ERX_DIR / "Additional_file_2.zip"
        with _zip.ZipFile(out, "w", _zip.ZIP_DEFLATED) as z:
            z.writestr("Index.csv", pd.DataFrame(rows).to_csv(index=False))
            for r, (_, f, _) in zip(rows, sheets):
                z.write(f, f"{r['Table'].replace(' ', '_')}_{f.name}")
    print(f"  {out.name}: {len(sheets)} supplementary tables")
    return rows


def claim_docx():
    f = DRIVE_ROOT / RUN_NAME / DIRS[-1] / "results" / "CLAIM_2024_checklist.csv"
    if not f.exists():
        return
    c = pd.read_csv(f, keep_default_na=False)
    c["Page/line"] = ""
    _docx_table(ERX_DIR / "CLAIM_2024_checklist.docx",
                "Checklist CLAIM 2024 (Tejani et al., Radiol Artif Intell 2024;6(4):e240300)",
                c, ["Answer options as in the 2024 update: Yes, No, NA (not applicable). "
                    "Add page and line numbers after layout."])
    c.to_csv(ERX_DIR / "CLAIM_2024_checklist.csv", index=False)


def write_checklist(sup_figs, sup_tabs):
    L = ["# European Radiology Experimental: submission checklist", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} from both directions' result files.", "",
         "## Article type: Original Article",
         "- Main text at most 3,000 words (Introduction, Methods, Results, Discussion); "
         "Introduction at most 400 words; Discussion in four paragraphs (summary of "
         "findings, comparison with literature, limitations, conclusions/implications).",
         "- Structured abstract at most 250 words: Objectives, Materials and methods, "
         "Results, Conclusion.",
         "- Key points: Question (20-25 words), Findings (20-25 words), Clinical relevance "
         "statement (at most 40 words); no abbreviations beyond common ones.",
         "- 3-5 keywords (body part, disease, modality, problem studied), e.g. Radiography, "
         "thoracic; Pneumonia; Deep learning; Reference standards; Data accuracy.",
         "- At most 6 figures and 5 tables; Figure 1 is the flowchart.",
         "- Methods start with ethics (public de-identified datasets; approval and consent "
         "waived), study design (retrospective) and data date ranges.",
         "- Results start with the final number of radiographs (Fig. 1) and demographics "
         "(Table 1).",
         "- Main document in Word (no LaTeX or PDF); pages numbered; references in square "
         "brackets in order of appearance; every reference must have a DOI.",
         "- p-values: italic lower-case p, zero before the decimal point, two decimals "
         "(three when small or near 0.05), p < 0.001 for smaller ones.",
         "- CLAIM 2024 terms: 'internal testing' / 'external testing' (not 'validation'), "
         "'reference standard' (not 'ground truth').",
         "- Declarations: Ethics approval and consent to participate; Consent for "
         "publication; Availability of data and materials; Competing interests; Funding; "
         "Authors' contributions; Acknowledgements.",
         "- Springer AI policy: describe any large language model use in the Methods "
         "(e.g. code assistance); an LLM cannot be an author.",
         "- Graphical abstract: required at revision, on the journal's PowerPoint template; "
         "graphical_abstract_visual.tif/.pdf is the central image.", "",
         "## Main figures (upload each as its own file)"]
    for n, cap, size, mb in ERX_LOG["figures"]:
        L.append(f"- **Fig. {n}** (`figure_{n}.tif` / `.pdf`, {size}, {mb}). {cap}.")
    L += ["", "## Main tables"]
    for n, title, foot, kind in ERX_LOG["tables"]:
        L.append(f"- `table_{n}` ({kind}): **{title}**. Footnote: {' '.join(foot)}")
    L += ["", f"## Additional files",
          f"- Additional file 1 (PDF): {len(sup_figs)} supplementary figures.",
          f"- Additional file 2 (workbook): {len(sup_tabs)} supplementary tables.",
          "- CLAIM_2024_checklist.docx: completed checklist, add page/line numbers.", "",
          "## Key numbers (quote from here, not from memory)"]
    for s in DIRS:
        f = DRIVE_ROOT / RUN_NAME / s / "results" / "paper" / "NUMBERS.md"
        if f.exists():
            L += [f"### {DLABEL[s]}"] + [x for x in f.read_text(encoding="utf-8").splitlines()
                                        if x.startswith("- ")]
    if ERX_LOG["notes"]:
        L += ["", "## Warnings"] + [f"- {x}" for x in ERX_LOG["notes"]]
    (ERX_DIR / "SUBMISSION_CHECKLIST.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def build_erx_package():
    have = [s for s in DIRS if _r(s, "test_results.csv") is not None]
    if len(have) < 2:
        print(f"The journal package needs both directions in mode '{RUN_NAME}'; found: "
              f"{have or 'none'}. Run the other direction, then re-run this cell.")
        return None
    ERX_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing the European Radiology Experimental package to {ERX_DIR}\n")
    with plt.rc_context(ERX_RC):
        for step in (fig1_flow, fig2_invariance, fig3_same_image, fig4_score_by_class,
                     fig5_decomposition, fig6_closed_form, graphical_abstract_visual,
                     table1_cohort, table2_auc, table3_agreement, table4_same_image,
                     table5_verdicts):
            try:
                step()
            except Exception as e:                # one broken item must not cost the rest
                ERX_LOG["notes"].append(f"{step.__name__} failed: {type(e).__name__}: {e}")
                print(f"  {step.__name__} FAILED: {type(e).__name__}: {e}")
    sup_figs, sup_tabs = additional_file_1(), additional_file_2()
    claim_docx()
    write_checklist(sup_figs, sup_tabs)
    n_f, n_t = len(ERX_LOG["figures"]), len(ERX_LOG["tables"])
    print(f"\n{n_f}/6 main figures, {n_t}/5 main tables. Captions, titles and formatting "
          f"rules: {ERX_DIR / 'SUBMISSION_CHECKLIST.md'}")
    for x in ERX_LOG["notes"]:
        print(f"  NOTE: {x}")
    return ERX_LOG


erx_package = build_erx_package()
"""
