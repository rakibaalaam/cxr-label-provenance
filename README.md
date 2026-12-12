# Label provenance in external validation: report-mined labels and chest radiograph pneumonia classifiers

Code, dated analysis plan and supplementary files for:

> Alam, R., Sayeed, M. S., Abdul Razak, S. F., Altahat, S. H., & Kanan, T. G. Label provenance in
> external validation: A same-image study of report-mined labels and chest radiograph pneumonia
> classifiers.

## What the study measures

Pneumonia classifiers trained on chest radiographs lose accuracy on NIH ChestX-ray14, whose labels
were mined from radiology reports by natural language processing (NLP). About 30,000 of those
radiographs were re-read by RSNA/STR radiologists for the RSNA Pneumonia Detection Challenge, so the
same model scores can be evaluated against both labels. We trained 19 architectures (three seeds
each) on paediatric (Kermany) and adult (RSNA) radiographs and used this same-image design to
separate the effect of the label from that of the images.

On identical radiographs, AUC was higher against the radiologist label by a median of 0.089 and
0.099 (patient-level 95% CI 0.060-0.118 and 0.061-0.140); the 95% CI of this gap excluded zero for
18 of 19 and 19 of 19 architectures, and the gap was 0.113 on radiographs of patients absent from
training. That is one third to two fifths of the external-testing drop. Five predictions with
refutation thresholds were fixed before any radiologist label was read; their verdicts, including
the refutations, are in the paper, and the plan and every later deviation are dated in
`DEVIATIONS.md`. The fifth (D-P5), evaluated last against the adjudicated airspace-opacity labels of
Majkowska et al. (2020), was confirmed: the NLP label's PPV was 0.776 and 0.767, at most 0.80 as
predicted (`DEVIATIONS.md` #13).

## Layout

| Path | Contents |
|---|---|
| `PneumoniaWSFNet_Experiment.ipynb` | The Colab notebook that runs every experiment (generated; do not edit by hand) |
| `build_notebook.py`, `nbgen/` | Notebook sources and the builder (`python build_notebook.py`) |
| `tests/` | Regression tests, including the locked Experiment D thresholds, and an end-to-end harness |
| `src/` | Estimator and shortcut utilities from the study's first (withdrawn) design, kept for completeness |
| `scores/` | Per-image model scores of the two final runs (`kermany/`, `rsna/`): validation, internal test and NIH-full for all 57 model-seeds, with the NIH evaluation order and the four result tables the image-level script checks itself against |
| `PREREGISTRATION.md` | The original pre-registration |
| `DEVIATIONS.md` | Every later deviation, dated; #4 is the Experiment D analysis plan written before any radiologist label was read; #12 lists the post hoc summaries added after the main results; #13 records the D-P5 evaluation and the image-level analyses |

## Data

No images are redistributed here, and no labels beyond those in `scores/` (each model's scores with
the binary label it was evaluated against, without image identifiers, and the NIH image indices and
NIH labels of the evaluation set). The notebook downloads the data from the providers:

- Kermany paediatric dataset: Mendeley Data, https://doi.org/10.17632/rscbjbr9sj.2 (the notebook uses
  the Kaggle copy `paultimothymooney/chest-xray-pneumonia`).
- NIH ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC (2020 label release; images through
  the public mirror named in `nbgen/parts_e.py`).
- RSNA Pneumonia Detection Challenge: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge
  (accept the competition rules with the same Kaggle account you use below), plus RSNA's
  RSNA-to-NIH mapping file at https://s3.amazonaws.com/east1.public.rsna.org/AI/2018.

Kaggle access needs a `kaggle.json` API token placed on your Google Drive, as the notebook explains.
Never commit that file; `.gitignore` excludes it.

## Running the experiments

1. Open `PneumoniaWSFNet_Experiment.ipynb` in Google Colab with a GPU runtime (a free T4 is enough;
   checkpoints are written to Google Drive so interrupted runs resume).
2. Set `TRAIN_SOURCE = "kermany"`, set `SMOKE_TEST = False`, and choose Run all.
3. Repeat with `TRAIN_SOURCE = "rsna"`.
4. Tables, figures and the journal package are written under the run folder on Drive.

To rebuild the notebook after editing `nbgen/`, run `python build_notebook.py`. Tests:

```
pip install -r requirements.txt
python -m pytest tests/test_notebook_exec.py tests/test_smoke.py
python tests/e2e_notebook.py --workdir <empty folder> --scenario <name>
```

## Citation

See `CITATION.cff`. Please cite the paper once published.

## License

Code: MIT (see `LICENSE`). The datasets keep their own licences and terms of use.
