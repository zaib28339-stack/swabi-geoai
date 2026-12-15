"""Rebuild the foundation-model result files from an executed copy of notebook 03.

The first Colab run (T4 GPU) finished Prithvi part A, TerraMind fold 0 (both experiments) and fold 1 (space),
but its files lived only in the Colab session and were lost when the GPU quota ended it. Its printed output
survived in the saved notebook. This script reads that notebook and writes:

  outputs/fm/colab_run1.ipynb        the executed notebook, with the Earth Engine sign-in output removed
  outputs/metrics_prithvi.json       exactly what src.fm.prithvi_check printed for both events
  outputs/figures/prithvi_check.png  the figure as displayed in the notebook, with its footnote cropped off: the
                                     footnote said "grey = not assessed", but grey is an assessed cell with no
                                     flood and white is not assessed (fixed in prithvi_check.py for new runs)
  outputs/fm/plan_f<k>_run1.json     the fold plans printed by src.fm.terramind_data (later runs write plan_f<k>.json)
  outputs/metrics_terramind_run1.json  the gentle-terrain results printed by src.fm.terramind_eval (partial:
                                     the run's own file also held all-terrain and PR-difference results,
                                     which were never printed)

    python -m src.fm.recover_run path/to/03_foundation_models.ipynb
"""
import argparse
import ast
import base64
import json
import re
from pathlib import Path

import config as C

NOTE = ("Rebuilt by src/fm/recover_run.py from the printed output of the first Colab run "
        "(outputs/fm/colab_run1.ipynb); the run's own files were lost when its Colab session ended.")
AUTH = "ee.Authenticate"
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
LINE = re.compile(r"^(f(\d)_(space|event)): gentle terrain n=(\d+) \| TerraMind ROC ([\d.]+) PR ([\d.]+) \| "
                  r"XGBoost both ROC ([\d.]+) PR ([\d.]+) \| TerraMind - XGBoost ROC (\{.*\})$")


def text_of(cell):
    out = []
    for o in cell.get("outputs", []):
        if "text" in o:
            out.append("".join(o["text"]))
        elif o.get("output_type") == "error":
            out.append(f"ERROR {o.get('ename')}: {o.get('evalue')}")
    return ANSI.sub("", "".join(out)).replace("\r", "\n")


def json_blocks(text):
    """Top-level JSON objects printed with json.dumps(indent=...): from a line '{' to the next line '}'."""
    blocks, buf = [], None
    for line in text.splitlines():
        if line == "{":
            buf = [line]
        elif buf is not None:
            buf.append(line)
            if line == "}":
                blocks.append(json.loads("\n".join(buf)))
                buf = None
    return blocks


def find(cells, needle):
    hits = [c for c in cells if c["cell_type"] == "code" and needle in "".join(c["source"])]
    assert len(hits) == 1, f"expected one code cell containing {needle!r}, found {len(hits)}"
    return hits[0]


def clean_notebook(nb):
    """Drop the sign-in cell's output (its link and one-time code) and any widget state."""
    for c in nb["cells"]:
        if c["cell_type"] == "code" and AUTH in "".join(c["source"]):
            c["outputs"] = []
    nb.get("metadata", {}).pop("widgets", None)
    return nb


def prithvi(cells):
    c = find(cells, 'run("src.fm.prithvi_check", "--project", PROJECT)\n')
    t = text_of(c)
    info = ast.literal_eval(re.search(r"^Prithvi loaded: (\{.*\})$", t, re.M).group(1))
    days = re.findall(r"^(\d{4}): Sentinel-2 days in ", t, re.M)
    ev = json_blocks(t)
    assert len(ev) == len(days) == 2 and all(e["tiles"] == 64 for e in ev), "expected two full events of 64 tiles"
    assert "saved /content/repo/outputs/metrics_prithvi.json" in t, "the run did not finish"
    rep = dict(model=info, note="Prithvi detects surface water on one clear Sentinel-2 day in the post-event window; "
                                "Sentinel-1 labels use a median of the whole window. Neither is ground truth.",
               smoke_test=False, events=dict(zip(days, ev)), recovered_from=NOTE)
    png = [o["data"]["image/png"] for o in c["outputs"] if "image/png" in o.get("data", {})]
    assert len(png) == 1, "expected the figure in the cell output"
    return rep, base64.b64decode(png[0])


def crop_footnote(png):
    """Cut the bottom text line off the figure: the last band of non-white rows below a white gap."""
    import io
    import numpy as np
    from PIL import Image
    im = Image.open(io.BytesIO(png))
    ink = (np.asarray(im.convert("L")) < 250).any(axis=1)
    rows = np.flatnonzero(ink)
    gaps = np.flatnonzero(np.diff(rows) > 15)                       # white gaps taller than 15 px
    assert len(gaps), "no white gap above the footnote"
    cut = rows[gaps[-1]] + 12                                       # just below the panels
    assert im.height - cut < 0.06 * im.height, "the band to cut is larger than a footnote"
    buf = io.BytesIO()
    im.crop((0, 0, im.width, cut)).save(buf, format="PNG", dpi=im.info.get("dpi", (180, 180)))
    return buf.getvalue()


def epochs(text):
    """Last epoch index reached by each successive training run in a cell's output."""
    runs, last = [], None
    for m in re.finditer(r"Epoch (\d+)/(\d+)", text):
        e = int(m.group(1))
        if last is not None and e < last:
            runs.append(last)
        last = e
    return runs + ([last] if last is not None else [])


def terramind(cells):
    fold0 = find(cells, 'for exp in ("space", "event"):\n    !terratorch fit')        # B2 training cell
    later = find(cells, "for FOLD in (1, 2, 3, 4):")                                   # B3 loop
    plans, folds = {}, {}
    for c in (find(cells, '"--fold", FOLD)\n!cd'), later):
        for b in json_blocks(text_of(c)):
            if "by_split" in b:
                plans[b["fold"]] = b
    summary = None
    for c in (fold0, later):
        t = text_of(c)
        for line in t.splitlines():
            m = LINE.match(line.strip())
            if not m:
                continue
            tag, fold, exp = m.group(1), int(m.group(2)), m.group(3)
            folds[tag] = dict(gentle=dict(
                n=int(m.group(4)),
                terramind=dict(roc_auc=float(m.group(5)), pr_auc=float(m.group(6))),
                xgb_both=dict(roc_auc=float(m.group(7)), pr_auc=float(m.group(8))),
                terramind_minus_xgb_both=dict(roc_auc=ast.literal_eval(m.group(9)))),
                setup=dict(fold=fold, terramind_patches=plans[fold]["by_split"]))
        for b in json_blocks(t):
            if "space" in b and "mean_fold_gentle_roc" in b["space"]:
                summary = b
    runs = epochs(text_of(fold0)) + epochs(text_of(later))
    return plans, folds, summary, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    a = ap.parse_args()
    nb = json.loads(Path(a.notebook).read_text(encoding="utf-8"))
    cells = nb["cells"]

    rep, png = prithvi(cells)
    plans, folds, summary, runs = terramind(cells)
    order = ["f0_space", "f0_event", "f1_space", "f1_event"]          # the order the notebook trains them
    for t, last in zip(order, runs):
        if t in folds:
            folds[t]["setup"]["epochs_trained"] = last + 1
    incomplete = {t: f"training stopped at epoch {last} of 40 when the Colab session ended; not evaluated"
                  for t, last in zip(order, runs) if t not in folds}
    tm = dict(recovered_from=NOTE,
              partial=("Only what the run printed: gentle-terrain ROC/PR of TerraMind and XGBoost (engineered + "
                       "embedding features) and the paired block-bootstrap 95% interval of their ROC difference. "
                       "All-terrain results, PR differences and per-point predictions were not printed."),
              fold_split=("scikit-learn < 1.9 GroupKFold as installed in Colab: blocks of equal size are ordered by "
                          "numpy's unstable sort, which puts 1,018 of the 15,000 points in a different fold than "
                          "scikit-learn 1.9 does. TerraMind and XGBoost used the same split, so their comparison is "
                          "paired."),
              checked=("The fold plans and the XGBoost side were re-computed outside Colab on this split: every "
                       "printed plan count and every printed XGBoost n, ROC-AUC and PR-AUC is reproduced exactly."),
              folds=folds, incomplete=incomplete, summary_fold0=summary)

    out = C.OUT
    (out / "fm").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "fm" / "colab_run1.ipynb").write_text(json.dumps(clean_notebook(nb), indent=1, ensure_ascii=False),
                                                encoding="utf-8")
    (out / "metrics_prithvi.json").write_text(json.dumps(rep, indent=2))
    (out / "figures" / "prithvi_check.png").write_bytes(crop_footnote(png))
    for k, p in plans.items():
        (out / "fm" / f"plan_f{k}_run1.json").write_text(json.dumps(p, indent=2))   # never overwrite a later run's plan
    (out / "metrics_terramind_run1.json").write_text(json.dumps(tm, indent=2))   # later runs write metrics_terramind.json
    print("Prithvi events:", list(rep["events"]), "| TerraMind evaluated:", list(folds), "| incomplete:", list(incomplete))
    for t, r in folds.items():
        g = r["gentle"]
        print(f"  {t}: n={g['n']} TerraMind ROC {g['terramind']['roc_auc']} vs XGBoost {g['xgb_both']['roc_auc']}, "
              f"diff {g['terramind_minus_xgb_both']['roc_auc']['diff']} {g['terramind_minus_xgb_both']['roc_auc']['ci95']}, "
              f"epochs {r['setup'].get('epochs_trained')}")


if __name__ == "__main__":
    main()
