"""Design-based accuracy of the flood map (Wadoux et al. 2021) next to spatial cross-validation.

The training points are a stratified random sample: for each event, 5,000 dry and 2,500 flooded 90 m cells drawn
at random from all labelled valley cells (gee/export.py, export_points). With the stratum sizes N (counted in
Earth Engine, data/raw/label_strata.csv) every point stands for N/n cells of its event and class, so
inclusion-weighted metrics of out-of-sample predictions estimate the map's accuracy over the whole labelled
valley, at its true flood share, rather than over a sample that is one-third flooded.

Two questions, two validations:
  random 5-fold CV, weighted  -> how well the map reproduces 2022/2025 flooding across the valley it was made
                                 for (design-based; Wadoux et al. 2021 show random CV is nearly unbiased for this
                                 under probability sampling)
  spatial 10 km block CV      -> how well the model transfers to places it has not seen (Roberts et al. 2017)

Both use one model (src/cross_event.make_model, fixed parameters), so they differ only in the split.
Population: labelled valley cells with every predictor present (cells left unlabelled near floods, permanent
water and missing data are outside it). 95 % intervals: stratified bootstrap of the evaluation points.

    python -m src.design_accuracy
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import config as C
from src.data import drop_collinear, fold_splits, load_points

STRATA_CSV = C.RAW / "label_strata.csv"
OUT_JSON = C.OUT / "metrics_design_accuracy.json"


# ---------------------------------------------------------------- weights and metrics (unit-tested)
def inclusion_weights(df, strata):
    """N_stratum / n_stratum for each point (stratum = event x label)."""
    n = df.groupby(["event", "label"]).size()
    N = strata.set_index("event")[["n_dry", "n_flood"]].rename(columns={"n_dry": 0, "n_flood": 1}).stack()
    N.index.names = ["event", "label"]
    w = (N / n).rename("w")
    missing = set(n.index) - set(w.dropna().index)
    assert not missing, f"no stratum size for {missing}"
    return df[["event", "label"]].merge(w.reset_index(), on=["event", "label"], how="left")["w"].values


def metrics(y, p, w, thr=0.5):
    y, p, w = np.asarray(y), np.asarray(p), np.asarray(w, "float64")
    pos = p >= thr
    tp, fp, fn = w[pos & (y == 1)].sum(), w[pos & (y == 0)].sum(), w[~pos & (y == 1)].sum()
    prec = tp / (tp + fp) if tp + fp > 0 else np.nan
    rec = tp / (tp + fn) if tp + fn > 0 else np.nan
    return dict(roc_auc=float(roc_auc_score(y, p, sample_weight=w)),
                pr_auc=float(average_precision_score(y, p, sample_weight=w)),
                flood_share=float(w[y == 1].sum() / w.sum()),
                precision_at_0_5=float(prec), recall_at_0_5=float(rec),
                f1_at_0_5=float(2 * prec * rec / (prec + rec)) if prec + rec > 0 else np.nan)


def stratified_bootstrap(y, p, w, strata_key, n_boot=1000, seed=C.SEED):
    """95 % intervals: resample points within each stratum (keeps the design), recompute weighted metrics."""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(strata_key == k) for k in np.unique(strata_key)]
    draws = []
    for _ in range(n_boot):
        ii = np.concatenate([rng.choice(g, len(g), replace=True) for g in idx])
        draws.append(metrics(y[ii], p[ii], w[ii]))
    d = pd.DataFrame(draws)
    return {k: [round(float(v), 4) for v in d[k].quantile([0.025, 0.975])] for k in d.columns}


def summarise(y, p, w, key, n_boot):
    point = {k: round(v, 4) for k, v in metrics(y, p, w).items()}
    return dict(point, ci95=stratified_bootstrap(y, p, w, key, n_boot))


# ---------------------------------------------------------------- predictions
def oof(df, cols, splits, pos_w):
    from src.cross_event import make_model
    p = np.full(len(df), np.nan)
    for tr, te in splits:
        p[te] = make_model(cols, pos_w).fit(df.iloc[tr][cols], df.label.iloc[tr]).predict_proba(df.iloc[te][cols])[:, 1]
    return p


def run(n_boot=1000):
    df = load_points()
    strata = pd.read_csv(STRATA_CSV)
    w = inclusion_weights(df, strata)
    eng, _ = drop_collinear(df, C.FEATURES)
    cols = eng + C.EMBED
    y = df.label.values
    pos_w = (y == 0).sum() / max(1, (y == 1).sum())
    key = df.event.astype(str).values + "_" + df.label.astype(str).values

    rand = list(StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED).split(df, key))
    spat = fold_splits(df)
    preds = {"random_cv": oof(df, cols, rand, pos_w), "spatial_cv": oof(df, cols, spat, pos_w)}

    res = dict(population="labelled valley cells (90 m) with every predictor present, 2022 and 2025 events",
               strata=strata.to_dict(orient="records"),
               sample=df.groupby(["event", "label"]).size().rename("n").reset_index().to_dict(orient="records"),
               model="XGBoost, fixed parameters (src/cross_event.PARAMS), engineered + AlphaEarth features")
    for name, p in preds.items():
        res[name] = dict(
            unweighted={k: round(v, 4) for k, v in metrics(y, p, np.ones(len(y))).items()},
            design_weighted=summarise(y, p, w, key, n_boot),
            by_event={int(e): {k: round(v, 4) for k, v in metrics(y[m], p[m], w[m]).items()}
                      for e in sorted(df.event.unique()) for m in [df.event.values == e]})
    OUT_JSON.write_text(json.dumps(res, indent=2))
    for name in preds:
        u, d = res[name]["unweighted"], res[name]["design_weighted"]
        print(f"{name:10s} sample: ROC {u['roc_auc']:.3f} PR {u['pr_auc']:.3f} | valley (weighted): ROC {d['roc_auc']:.3f} "
              f"PR {d['pr_auc']:.3f} {d['ci95']['pr_auc']} at flood share {d['flood_share']:.3f}")
    return res


if __name__ == "__main__":
    run()
