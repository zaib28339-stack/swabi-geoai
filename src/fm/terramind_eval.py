"""TerraMind fine-tuning, part 2: score the held-out points and compare with XGBoost on the same points.

For each evaluation point the fine-tuned model sees the 224 x 224 patch centred on it (pre-event inputs
only); its flood probability is the mean of the central 9 x 9 pixels (the point's 90 m cell). XGBoost is
trained with the cross-event script's fixed parameters on the tabular points of the same training blocks
(all non-held-out blocks; for the event experiment only 2022) and scored on the same points.

Main comparison: gentle terrain (point slope < 5 deg), because TerraMind never saw steep pixels in training
(they are ignored there, as Sentinel-1 cannot map floods on slopes). All points are reported as well.
95 % intervals: paired bootstrap over the held-out 10 km blocks.

    python -m src.fm.terramind_eval --root /content/tm --fold 0 --exp space
    python -m src.fm.terramind_eval --root /content/tm --fold 0 --exp event
    python -m src.fm.terramind_eval --summary      # pool every fold run so far (per-fold and pooled results)
    python -m src.fm.terramind_eval --root /content/tm_smoke --exp space --out /content/tm_smoke/out   # smoke test
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config as C
from src.data import drop_collinear, load_points
from src.fm.terramind_data import CENTRE, MEANS, MODS, STDS, folds, tag

OUT_JSON = C.OUT / "metrics_terramind.json"
PTS = C.OUT / "fm"
DESC = {"space": "both events, held-out 10 km blocks", "event": "train 2022, test 2025 in held-out blocks"}
MAX_SLOPE = C.LABEL_MAX_SLOPE_DEG


# ---------------------------------------------------------------- statistics (unit-tested)
def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if len(np.unique(y)) < 2:
        return dict(n=int(len(y)), roc_auc=None, pr_auc=None)
    return dict(n=int(len(y)), flood_share=round(float(y.mean()), 3),
                roc_auc=round(float(roc_auc_score(y, p)), 3), pr_auc=round(float(average_precision_score(y, p)), 3))


def paired_block_bootstrap(y, pa, pb, blocks, n_boot=1000, seed=C.SEED):
    """95 % interval of (model a - model b) for ROC-AUC and PR-AUC, resampling held-out blocks."""
    y, pa, pb, blocks = map(np.asarray, (y, pa, pb, blocks))
    if len(np.unique(y)) < 2:                                # one class only (tiny smoke-test samples)
        return {k: dict(diff=None, ci95=None, n_boot=0) for k in ("roc_auc", "pr_auc")}
    ub = np.unique(blocks)
    idx = {b: np.flatnonzero(blocks == b) for b in ub}
    rng = np.random.default_rng(seed)
    d = {"roc_auc": [], "pr_auc": []}
    for _ in range(n_boot):
        ii = np.concatenate([idx[b] for b in rng.choice(ub, len(ub), replace=True)])
        if len(np.unique(y[ii])) < 2:
            continue
        d["roc_auc"].append(roc_auc_score(y[ii], pa[ii]) - roc_auc_score(y[ii], pb[ii]))
        d["pr_auc"].append(average_precision_score(y[ii], pa[ii]) - average_precision_score(y[ii], pb[ii]))
    out = {}
    for k, v in d.items():
        full = (roc_auc_score if k == "roc_auc" else average_precision_score)
        out[k] = dict(diff=round(float(full(y, pa) - full(y, pb)), 3),
                      ci95=[round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])] if v else None, n_boot=len(v))
    return out


def compare(E, models, n_boot=1000):
    """E: evaluation points with label, slope, block; models: {name: probability array aligned with E}."""
    res = {}
    for subset, m in (("gentle", E.slope.values < MAX_SLOPE), ("all", np.ones(len(E), bool))):
        e = E[m]
        r = {name: scores(e.label, p[m]) for name, p in models.items()}
        r["terramind_minus_xgb_both"] = paired_block_bootstrap(e.label, models["terramind"][m],
                                                               models["xgb_both"][m], e.block, n_boot)
        r["terramind_minus_xgb_engineered"] = paired_block_bootstrap(e.label, models["terramind"][m],
                                                                     models["xgb_engineered"][m], e.block, n_boot)
        r["held_out_blocks"] = int(e.block.nunique())
        res[subset] = r
    return res


def xgb_baseline(df, E, exp, fold):
    """XGBoost (cross_event.make_model, fixed parameters) trained on the non-held-out blocks."""
    from src.cross_event import make_model
    tr = df[df.fold != fold]
    if exp == "event":
        tr = tr[tr.event == 2022]
    eng, _ = drop_collinear(df, C.FEATURES)          # same call as the cross-event script
    pos_w = (tr.label == 0).sum() / max(1, (tr.label == 1).sum())
    te = df.loc[E.point]
    out = {}
    for name, cols in (("xgb_both", eng + C.EMBED), ("xgb_engineered", eng)):
        out[name] = make_model(cols, pos_w).fit(tr[cols], tr.label).predict_proba(te[cols])[:, 1]
    return out, dict(train_points=int(len(tr)), train_events=sorted(int(v) for v in tr.event.unique()))


# ---------------------------------------------------------------- TerraMind inference (Colab)
def read_inputs(stem):
    """The three modalities of one patch, normalised exactly as TerraTorch does (NaN -> 0, then z-score)."""
    import rasterio
    x = {}
    for m in MODS:
        with rasterio.open(f"{stem}_{m}.tif") as r:
            a = np.nan_to_num(r.read().astype("float32"), nan=0.0)
        x[m] = (a - np.array(MEANS[m], "float32")[:, None, None]) / np.array(STDS[m], "float32")[:, None, None]
    return x


def predict_points(root, fold, exp, ckpt, batch=16):
    import torch
    from terratorch.cli_tools import LightningInferenceModel
    t = tag(fold, exp)
    E = pd.read_csv(Path(root) / f"eval_{t}.csv")
    inf = LightningInferenceModel.from_config(str(Path(root) / f"{t}.yaml"), str(ckpt))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    task = inf.model.to(dev).eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(E), batch):
            xs = [read_inputs(Path(root) / "data" / pid) for pid in E.pid.iloc[i:i + batch]]
            x = {m: torch.from_numpy(np.stack([s[m] for s in xs])).to(dev) for m in MODS}
            with torch.autocast(dev, enabled=dev == "cuda"):
                logits = task(x).output
            p = torch.softmax(logits.float(), 1)[:, 1, CENTRE, CENTRE].mean((1, 2))
            probs.append(p.cpu().numpy())
            print(f"  scored {min(i + batch, len(E))}/{len(E)}", end="\r")
    E["p_terramind"] = np.concatenate(probs)
    return E


def evaluate_fold(root, fold, exp, ckpt, n_boot):
    t = tag(fold, exp)
    E = predict_points(root, fold, exp, ckpt)
    df = load_points()
    df["fold"] = folds(df)
    assert (df.loc[E.point, "fold"] == fold).all() and (df.loc[E.point, "label"].values == E.label.values).all()
    xgb, info = xgb_baseline(df, E, exp, fold)
    E["slope"], E["block"] = df.loc[E.point, "slope"].values, df.loc[E.point, "block"].values
    for k, v in xgb.items():
        E[f"p_{k}"] = v
    E["fold"] = fold
    PTS.mkdir(parents=True, exist_ok=True)
    E.to_csv(PTS / f"terramind_{t}_points.csv", index=False)
    res = compare(E, {"terramind": E.p_terramind.values, **xgb}, n_boot)
    plan = json.loads((Path(root) / f"plan_f{fold}.json").read_text())
    res["setup"] = dict(info, fold=fold, checkpoint=str(Path(ckpt).name), terramind_patches=plan["by_split"],
                        description=DESC[exp])
    return res


def summary(n_boot):
    """Per-fold and pooled results over every fold evaluated so far."""
    out = {}
    for exp in ("space", "event"):
        files = sorted(PTS.glob(f"terramind_f*_{exp}_points.csv"))
        if not files:
            continue
        E = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        models = {m: E[f"p_{m}"].values for m in ("terramind", "xgb_both", "xgb_engineered")}
        per = {}
        for f, e in E.groupby("fold"):
            g = e[e.slope < MAX_SLOPE]
            per[int(f)] = {m: scores(g.label, g[f"p_{m}"])["roc_auc"] for m in models}
        out[exp] = dict(folds=sorted(per), description=DESC[exp], per_fold_gentle_roc=per,
                        mean_fold_gentle_roc={m: round(float(np.mean([v[m] for v in per.values()])), 3) for m in models},
                        pooled=compare(E, models, n_boot))
    return out


def main():
    global OUT_JSON, PTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/tm")
    ap.add_argument("--fold", type=int, default=0, choices=range(C.N_FOLDS))
    ap.add_argument("--exp", choices=["space", "event"])
    ap.add_argument("--ckpt", default=None, help="default: <root>/runs/f<fold>_<exp>/ckpt/best.ckpt")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--out", default=str(C.OUT), help="folder for metrics_terramind.json and fm/ (smoke tests: their own)")
    a = ap.parse_args()
    OUT_JSON, PTS = Path(a.out) / "metrics_terramind.json", Path(a.out) / "fm"
    PTS.mkdir(parents=True, exist_ok=True)

    allm = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    if a.summary:
        allm["summary"] = summary(a.n_boot)
        OUT_JSON.write_text(json.dumps(allm, indent=2))
        print(json.dumps({k: {"folds": v["folds"], "mean_fold_gentle_roc": v["mean_fold_gentle_roc"],
                              "pooled_gentle_diff_roc": v["pooled"]["gentle"]["terramind_minus_xgb_both"]["roc_auc"]}
                          for k, v in allm["summary"].items()}, indent=2))
        return
    assert a.exp, "--exp is required unless --summary"
    t = tag(a.fold, a.exp)
    ckpt = Path(a.ckpt or Path(a.root) / "runs" / t / "ckpt" / "best.ckpt")
    res = evaluate_fold(a.root, a.fold, a.exp, ckpt, a.n_boot)
    allm.setdefault("folds", {})[t] = res
    OUT_JSON.write_text(json.dumps(allm, indent=2))
    g = res["gentle"]
    print(f"\n{t}: gentle terrain n={g['terramind']['n']} | TerraMind ROC {g['terramind']['roc_auc']} "
          f"PR {g['terramind']['pr_auc']} | XGBoost both ROC {g['xgb_both']['roc_auc']} PR {g['xgb_both']['pr_auc']} "
          f"| TerraMind - XGBoost ROC {g['terramind_minus_xgb_both']['roc_auc']}")


if __name__ == "__main__":
    main()
