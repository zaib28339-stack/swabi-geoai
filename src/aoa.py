"""Area of applicability (AOA) of the flood susceptibility model (Meyer & Pebesma 2021, 2022).

A prediction is only as good as the training data near it in predictor space. For every 90 m pixel of Swabi
the dissimilarity index DI is the distance to the nearest training point, divided by the mean distance between
training points, in the model's own input space (median-imputed numbers and one-hot land cover), each column
standardised and weighted by its mean |SHAP| importance. Pixels with DI above a threshold are outside the AOA:
the model is extrapolating there and its map should not be trusted at face value.

Threshold (CAST method): DI of each training point to the training points of the OTHER spatial folds (so that
neighbours from the same 10 km block do not count), then the largest such DI that is not an outlier
(<= Q3 + 1.5 IQR).

Weights: mean |SHAP| (XGBoost TreeSHAP) of a model with the project's fixed parameters (src/cross_event.PARAMS)
fitted on all points; the final model's saved top-20 importances are only used as a cross-check, because
the saved list is incomplete and the final model needs scikit-learn 1.6.1 to load.

Outputs: outputs/maps/aoa_di.tif (DI per pixel), outputs/aoa_cells.csv (per 1 km cell: mean DI, share of pixels
outside), outputs/metrics_aoa.json.

    python -m src.aoa
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config as C
from src.data import drop_collinear, fold_splits, load_points, read_grid, read_stack

OUT_JSON = C.OUT / "metrics_aoa.json"
OUT_TIF = C.OUT / "maps" / "aoa_di.tif"
OUT_CELLS = C.OUT / "aoa_cells.csv"


# ---------------------------------------------------------------- distances (pure numpy, unit-tested)
def nearest_dist(A, B, chunk=512):
    """Euclidean distance from each row of A to its nearest row of B (float64, chunked)."""
    A, B = np.asarray(A, "float64"), np.asarray(B, "float64")
    bb = (B * B).sum(1)
    out = np.empty(len(A))
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        d2 = (a * a).sum(1)[:, None] + bb[None] - 2 * a @ B.T
        out[i:i + chunk] = np.sqrt(np.clip(d2.min(1), 0, None))
    return out


def mean_pairwise(B, chunk=512):
    """Mean Euclidean distance over all distinct pairs of rows of B."""
    B = np.asarray(B, "float64")
    bb = (B * B).sum(1)
    total, n = 0.0, len(B)
    for i in range(0, n, chunk):
        a = B[i:i + chunk]
        d = np.sqrt(np.clip((a * a).sum(1)[:, None] + bb[None] - 2 * a @ B.T, 0, None))
        d[np.arange(len(a)), np.arange(i, i + len(a))] = 0.0         # exact zero on the diagonal
        total += d.sum()
    return total / (n * (n - 1))          # the full sum counts each distinct pair twice


def train_di(Xw, folds, dbar, chunk=512):
    """CV dissimilarity of each training row: nearest row in a different fold, divided by dbar."""
    di = np.empty(len(Xw))
    for f in np.unique(folds):
        m = folds == f
        di[m] = nearest_dist(Xw[m], Xw[~m], chunk) / dbar
    return di


def threshold(di_train):
    """CAST: the largest training DI that is not an outlier (<= upper whisker Q3 + 1.5 IQR)."""
    q1, q3 = np.percentile(di_train, [25, 75])
    whisker = q3 + 1.5 * (q3 - q1)
    return float(di_train[di_train <= whisker].max())


def weighted_space(Xt, mu, sd, w):
    sd = np.where(sd > 0, sd, 1.0)
    return (np.asarray(Xt, "float64") - mu) / sd * w


# ---------------------------------------------------------------- model space and weights
def model_columns(df):
    eng, _ = drop_collinear(df, C.FEATURES)          # as train_tabular / cross_event
    return eng + C.EMBED


def fit_reference(df, cols):
    """Fixed-parameter XGBoost on all points: its preprocessor defines the space, TreeSHAP gives the weights."""
    import xgboost as xgb
    from src.cross_event import make_model
    y = df.label.values
    pos_w = (y == 0).sum() / max(1, (y == 1).sum())
    model = make_model(cols, pos_w).fit(df[cols], y)
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    Xt = pre.transform(df[cols])
    contrib = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[:, :-1]
    names = pre.get_feature_names_out()
    w = np.abs(contrib).mean(0)
    return pre, Xt, names, w, pos_w


def group(names):
    """One-hot columns back to their feature (lc_40 -> lc), as the saved SHAP importances are grouped."""
    return [n.split("_")[0] if any(n.startswith(c + "_") for c in C.CATEGORICAL) else n for n in names]


def oof_predictions(df, cols, folds, pos_w):
    from src.cross_event import make_model
    p = np.full(len(df), np.nan)
    for f in np.unique(folds):
        tr = folds != f
        p[~tr] = make_model(cols, pos_w).fit(df.loc[tr, cols], df.label[tr]).predict_proba(df.loc[~tr, cols])[:, 1]
    return p


def scores(y, p):
    if len(np.unique(y)) < 2:
        return dict(n=int(len(y)), roc_auc=None, pr_auc=None, flood_share=round(float(np.mean(y)), 3))
    return dict(n=int(len(y)), roc_auc=round(float(roc_auc_score(y, p)), 3),
                pr_auc=round(float(average_precision_score(y, p)), 3), flood_share=round(float(np.mean(y)), 3))


# ---------------------------------------------------------------- run
def run():
    import rasterio
    from rasterio.features import rasterize
    df = load_points()
    cols = model_columns(df)
    folds = np.full(len(df), -1)
    for k, (_, te) in enumerate(fold_splits(df)):
        folds[te] = k

    pre, Xt, names, w, pos_w = fit_reference(df, cols)
    mu, sd = Xt.mean(0), Xt.std(0)
    Xw = weighted_space(Xt, mu, sd, w)
    dbar = mean_pairwise(Xw)
    di_tr = train_di(Xw, folds, dbar)
    thr = threshold(di_tr)
    print(f"AOA: {len(cols)} predictors ({Xt.shape[1]} model columns), mean training distance {dbar:.3f}, "
          f"threshold DI {thr:.3f}; {np.mean(di_tr > thr):.1%} of training points beyond it under CV")

    # cross-check the weights against the final model's saved top-20 SHAP importances
    imp = pd.Series(w, index=group(names)).groupby(level=0).sum().sort_values(ascending=False)
    saved = pd.Series(json.loads((C.OUT / "metrics_tabular.json").read_text())["shap_importance"])
    both = saved.index.intersection(imp.index)
    rho = float(pd.Series(imp[both].rank()).corr(saved[both].rank(), method="pearson"))
    top20_overlap = len(set(imp.index[:20]) & set(saved.index))

    # does predictive skill fall with DI? (spatial-CV out-of-fold predictions, quintiles of CV DI)
    p = oof_predictions(df, cols, folds, pos_w)
    y = df.label.values
    q = pd.qcut(di_tr, 5, labels=False, duplicates="drop")
    by_q = []
    for k in sorted(np.unique(q)):
        m = q == k
        by_q.append(dict(quintile=int(k) + 1, di_range=[round(float(di_tr[m].min()), 3), round(float(di_tr[m].max()), 3)],
                         **scores(y[m], p[m])))
    inside = di_tr <= thr

    # map over Swabi
    arr, prof = read_stack(C.SWABI_TIF)
    nb, h, wd = arr.shape
    assert nb == len(C.SWABI_BANDS), f"swabi_stack has {nb} bands, expected {len(C.SWABI_BANDS)}"
    flat = pd.DataFrame(arr.reshape(nb, -1).T, columns=C.SWABI_BANDS)
    valid = flat[C.FEATURES[:3]].notna().all(axis=1).values               # as predict_map
    di = np.full(h * wd, np.nan, dtype="float32")
    di[valid] = nearest_dist(weighted_space(pre.transform(flat.loc[valid, cols]), mu, sd, w), Xw) / dbar
    OUT_TIF.parent.mkdir(parents=True, exist_ok=True)
    p_out = prof.copy()
    p_out.update(count=1, dtype="float32", nodata=C.NODATA, compress="deflate")
    with rasterio.open(OUT_TIF, "w", **p_out) as dst:
        dst.write(np.where(np.isfinite(di), di, C.NODATA).reshape(h, wd).astype("float32"), 1)

    grid = read_grid().to_crs(prof["crs"]).reset_index(drop=True)
    cell = rasterize(zip(grid.geometry, grid.index), out_shape=(h, wd), transform=prof["transform"],
                     fill=-1, dtype="int32").ravel()
    ins = valid & (cell >= 0)
    out = di[ins] > thr
    pop = np.nan_to_num(flat["pop"].values[ins])
    d = pd.DataFrame({"i": cell[ins], "di": di[ins], "out": out})
    cells = d.groupby("i").agg(di_mean=("di", "mean"), share_outside_aoa=("out", "mean"))
    cells.index = grid.loc[cells.index, "cell_id"].values
    cells.index.name = "cell_id"
    cells.round(4).to_csv(OUT_CELLS)

    from src.build_app_data import steep_share
    steep = steep_share(grid)
    hill_px = None
    if steep is not None:
        hill_cell = pd.Series(steep.values >= C.STEEP_CELL_SHARE, index=grid.index)
        is_hill = hill_cell.reindex(cell[ins]).fillna(False).values
        hill_px = dict(share_of_pixels_in_hill_cells=round(float(is_hill.mean()), 3),
                       share_of_outside_pixels_in_hill_cells=round(float(is_hill[out].mean()), 3) if out.any() else None,
                       share_outside_in_hill_cells=round(float(out[is_hill].mean()), 3) if is_hill.any() else None,
                       share_outside_in_other_cells=round(float(out[~is_hill].mean()), 3))

    res = dict(
        method="Meyer & Pebesma 2021 dissimilarity index; SHAP-weighted, standardised model inputs; "
               "threshold = largest non-outlier spatial-CV training DI (CAST)",
        n_training_points=int(len(df)), predictors=len(cols), model_columns=int(Xt.shape[1]),
        mean_training_distance=round(float(dbar), 4), threshold_di=round(thr, 4),
        training_points_beyond_threshold_cv=round(float(np.mean(~inside)), 4),
        weights_check=dict(rank_correlation_with_saved_top20=round(rho, 3), top20_overlap=int(top20_overlap)),
        swabi=dict(pixels=int(ins.sum()), share_pixels_outside_aoa=round(float(out.mean()), 4),
                   share_people_outside_aoa=round(float(pop[out].sum() / pop.sum()), 4),
                   cells_with_any_outside=int((cells.share_outside_aoa > 0).sum()),
                   cells_mostly_outside=int((cells.share_outside_aoa > 0.5).sum()), cells=int(len(cells)),
                   di_median=round(float(np.median(di[ins])), 4), **(hill_px or {})),
        skill_by_cv_di_quintile=by_q,
        skill_inside_vs_outside=dict(inside=scores(y[inside], p[inside]), outside=scores(y[~inside], p[~inside])),
    )
    OUT_JSON.write_text(json.dumps(res, indent=2))
    s = res["swabi"]
    print(f"Swabi: {s['share_pixels_outside_aoa']:.1%} of pixels and {s['share_people_outside_aoa']:.1%} of people "
          f"outside the AOA; {s['cells_mostly_outside']} of {s['cells']} cells mostly outside")
    return res


if __name__ == "__main__":
    run()
