"""Apply the selected model to the Swabi stack.

Writes
  outputs/maps/susceptibility.tif, conformal.tif, ahp.tif
  data/processed/flood_cells.csv   per-1 km-cell flood criteria + top SHAP drivers
  outputs/metrics_validation.json  flash-flood and news-point validation

    python -m src.predict_map
"""
import json

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize

import config as C
from src import ahp
from src.data import read_stack
from src.prevalence import scenario_table, shift_probs, training_prior
from src.train_tabular import conformal_label

MAPS = C.OUT / "maps"
MAPS.mkdir(exist_ok=True)


def write(path, arr, prof, dtype="float32", nodata=C.NODATA):
    p = prof.copy(); p.update(count=1, dtype=dtype, nodata=nodata, compress="deflate")
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr.astype(dtype), 1)


def group_name(f):
    if f.startswith("A") and f[1:].isdigit():
        return "AlphaEarth embedding"
    if f.startswith("lc"):
        return "land cover"
    return f


def sample_points(path, arr, prof, valid_scores):
    """Return model score percentiles at lon/lat points from a CSV (or None)."""
    if not path.exists():
        return None
    pts = pd.read_csv(path)
    if pts.empty:
        return None
    tf = Transformer.from_crs("EPSG:4326", prof["crs"], always_xy=True)
    x, y = tf.transform(pts.longitude.values, pts.latitude.values)
    rows, cols = rasterio.transform.rowcol(prof["transform"], x, y)
    rows, cols = np.array(rows), np.array(cols)
    ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
    vals = arr[rows[ok], cols[ok]]
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return None
    srt = np.sort(valid_scores)
    pct = np.searchsorted(srt, vals) / len(srt) * 100
    return {"n_points": int(len(vals)), "median_percentile": round(float(np.median(pct)), 1),
            "share_in_top20pct": round(float((pct >= 80).mean()), 3),
            "share_in_top10pct": round(float((pct >= 90).mean()), 3)}


def run():
    bundle = joblib.load(C.OUT / "models" / "final.joblib")
    model, cols, q = bundle["model"], bundle["features"], bundle["qhat"]
    arr, prof = read_stack(C.SWABI_TIF)
    nb, h, w = arr.shape
    assert nb == len(C.SWABI_BANDS), f"swabi_stack has {nb} bands, expected {len(C.SWABI_BANDS)}"
    flat = pd.DataFrame(arr.reshape(nb, -1).T, columns=C.SWABI_BANDS)
    valid = flat[C.FEATURES[:3]].notna().all(1).values
    X = flat.loc[valid, cols]

    prob = np.full(h * w, np.nan, dtype="float32")
    prob[valid] = model.predict_proba(X)[:, 1]
    pi_eff = training_prior(model)
    prob_cal = np.full(h * w, np.nan, dtype="float32")
    prob_cal[valid] = shift_probs(prob[valid], C.FLOOD_PREVALENCE, pi_eff)
    lab = np.full(h * w, -1, dtype="int16")
    cl = conformal_label(prob[valid], q)
    lab[valid] = np.select([cl == "low", cl == "uncertain", cl == "high"], [0, 1, 2])

    a = json.loads((C.OUT / "ahp.json").read_text())
    ahp_s = np.full(h * w, np.nan, dtype="float32")
    ahp_s[valid] = ahp.score(flat.loc[valid], [a["weights"][c] for c in ahp.CRITERIA], a["bounds"])

    write(MAPS / "susceptibility.tif", prob.reshape(h, w), prof)
    write(MAPS / "conformal.tif", lab.reshape(h, w), prof, dtype="int16", nodata=-1)
    write(MAPS / "ahp.tif", ahp_s.reshape(h, w), prof)
    write(MAPS / "susceptibility_cal.tif", prob_cal.reshape(h, w), prof)

    # ---- per-pixel drivers (XGBoost exact TreeSHAP contributions)
    drivers = None
    clf = model.named_steps["clf"]
    if bundle["name"] == "XGBoost":
        import xgboost as xgb
        Xt = model.named_steps["pre"].transform(X)
        names = model.named_steps["pre"].get_feature_names_out()
        contrib = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[:, :-1]
        g = pd.DataFrame(contrib, columns=names).T.groupby(group_name).sum().T
        drivers = g

    # ---- aggregate to 1 km decision cells
    grid = gpd.read_file(C.GRID_GEOJSON).to_crs(prof["crs"])
    grid["idx"] = np.arange(len(grid))
    cell = rasterize(zip(grid.geometry, grid.idx), out_shape=(h, w), transform=prof["transform"],
                     fill=-1, dtype="int32").ravel()
    px_ha = abs(prof["transform"].a * prof["transform"].e) / 1e4
    d = pd.DataFrame({"idx": cell, "prob": prob, "lab": lab, "ahp": ahp_s,
                      "pop": flat["pop"].values, "crop": flat["crop"].values,
                      "pcal": prob_cal})
    d = d[(d.idx >= 0) & ~np.isnan(d.prob)]
    d["high"] = (d.lab == 2).astype(float)
    d["unc"] = (d.lab == 1).astype(float)
    agg = d.groupby("idx").agg(
        flood_prob=("prob", "mean"), flood_prob_p90=("prob", lambda s: s.quantile(0.9)),
        share_high=("high", "mean"), share_uncertain=("unc", "mean"), ahp=("ahp", "mean"),
        pop_total=("pop", "sum"), crop_ha=("crop", lambda s: s.sum() * px_ha), n_px=("prob", "size"))
    d["pop_high"] = d["pop"] * d["high"]
    d["crop_high"] = d["crop"] * d["high"] * px_ha
    agg["pop_exposed"] = d.groupby("idx")["pop_high"].sum()
    agg["crop_exposed_ha"] = d.groupby("idx")["crop_high"].sum()
    d["pop_exp"] = d["pop"].fillna(0) * d["pcal"]
    d["crop_exp"] = d["crop"].fillna(0) * d["pcal"] * px_ha
    agg["flood_prob_cal"] = d.groupby("idx")["pcal"].mean()
    agg["pop_expected"] = d.groupby("idx")["pop_exp"].sum()
    agg["crop_expected_ha"] = d.groupby("idx")["crop_exp"].sum()
    agg["area_expected_ha"] = d.groupby("idx")["pcal"].sum() * px_ha
    if drivers is not None:
        dv = drivers.copy(); dv["idx"] = cell[valid]
        dv = dv[dv.idx >= 0].groupby("idx").mean()
        agg["top_drivers"] = dv.apply(lambda r: ", ".join(r.sort_values(ascending=False).index[:3]), axis=1)
        dv.columns = [f"shap_{c}" for c in dv.columns]
        agg = agg.join(dv)
    out = grid[["idx", "cell_id"]].merge(agg, left_on="idx", right_index=True).drop(columns="idx")
    out.to_csv(C.PROC / "flood_cells.csv", index=False)

    # ---- expected exposure under several assumed flood prevalences (pixels inside the grid)
    ins = valid & (cell >= 0)
    expo = scenario_table(prob[ins], flat["pop"].values[ins], flat["crop"].values[ins], px_ha,
                          pi_eff, C.FLOOD_PREVALENCE, C.PREVALENCE_SCENARIOS)
    (C.OUT / "metrics_exposure.json").write_text(json.dumps(expo, indent=2))
    print(json.dumps(expo, indent=2))

    # ---- validation on independent points
    vs = prob[valid]
    val = {"flash_flood_scars_2025": sample_points(C.FLASH_CSV, prob.reshape(h, w), prof, vs),
           "news_agent_points": sample_points(C.NEWS_CSV, prob.reshape(h, w), prof, vs),
           "ahp_flash_flood_scars_2025": sample_points(C.FLASH_CSV, ahp_s.reshape(h, w), prof, ahp_s[valid]),
           "map_share": {"high": round(float((lab == 2).sum() / valid.sum()), 3),
                         "uncertain": round(float((lab == 1).sum() / valid.sum()), 3),
                         "low": round(float((lab == 0).sum() / valid.sum()), 3)}}
    (C.OUT / "metrics_validation.json").write_text(json.dumps(val, indent=2))
    print(json.dumps(val, indent=2))
    print(f"{len(out)} cells written to {C.PROC / 'flood_cells.csv'}")


if __name__ == "__main__":
    run()
