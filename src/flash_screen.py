"""Refinement 3 (revised): which hill factors separate flash-flood scars from other hill pixels?

No model is trained: the scar points (a few distinct pixels in one area) are too few and too
clustered for a spatial cross-validation. Instead each factor and the AHP overlay is scored
against the scar pixels:

  positives : stack pixels under flash_points.csv that lie in the hills
  reference : all other hill pixels more than --buffer-m from any scar point
  AUC       : 0.5 = no signal. Above 0.5 means higher values go with scars, below 0.5 lower.

    python -m src.flash_screen
"""
import argparse
import json

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from sklearn.metrics import roc_auc_score

import config as C
from src import ahp
from src.data import read_stack, spatial_blocks


def run(buffer_m, min_slope, min_elev, block_km):
    arr, prof = read_stack(C.SWABI_TIF)
    nb, h, w = arr.shape
    assert nb == len(C.SWABI_BANDS), f"stack has {nb} bands, expected {len(C.SWABI_BANDS)}"
    flat = pd.DataFrame(arr.reshape(nb, -1).T, columns=C.SWABI_BANDS)
    ok = flat[["elev", "slope"]].notna().all(axis=1).values
    dom = ok & (flat.elev.values > min_elev) & (flat.slope.values > min_slope)

    pts = pd.read_csv(C.FLASH_CSV)
    px = prof["transform"]
    x, y = Transformer.from_crs("EPSG:4326", prof["crs"], always_xy=True).transform(
        pts.longitude.values, pts.latitude.values)
    r, c = rasterio.transform.rowcol(px, x, y)
    r, c = np.array(r), np.array(c)
    inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    idx_all = np.unique(r[inside] * w + c[inside])
    idx_pos = idx_all[dom[idx_all]]

    buf = max(1, int(round(buffer_m / C.SCALE_M)))
    near = np.zeros((h, w), bool)
    for q in idx_pos:
        r0, c0 = q // w, q % w
        near[max(0, r0 - buf):r0 + buf + 1, max(0, c0 - buf):c0 + buf + 1] = True
    idx_dom = np.where(dom)[0]
    is_pos = np.isin(idx_dom, idx_pos)
    is_ref = (~is_pos) & (~near.reshape(-1)[idx_dom])
    D = flat.iloc[idx_dom].reset_index(drop=True)

    xs, ys = rasterio.transform.xy(px, idx_pos // w, idx_pos % w)
    lon, lat = Transformer.from_crs(prof["crs"], "EPSG:4326", always_xy=True).transform(
        np.array(xs), np.array(ys))
    n_blocks = len(np.unique(spatial_blocks(lon, lat, block_km)))
    print(f"hill domain: {dom.sum():,} pixels | scar points {len(pts)} -> {len(idx_all)} distinct pixels "
          f"-> {len(idx_pos)} in hills | reference pixels {int(is_ref.sum()):,}")
    note = " (effectively one local area)" if n_blocks <= 2 else ""
    print(f"scar pixels span {n_blocks} block(s) of {block_km} km{note}\n")

    keep = is_pos | is_ref
    yv = is_pos[keep].astype(int)
    rows = []
    num = [f for f in C.FEATURES if f not in C.CATEGORICAL]
    for f in num:
        v = D.loc[keep, f].values
        m = ~np.isnan(v)
        if len(np.unique(yv[m])) < 2:
            continue
        auc = roc_auc_score(yv[m], v[m])
        rows.append(dict(factor=f, auc=round(auc, 3), strength=round(abs(auc - 0.5) * 2, 3),
                         direction="higher = more scars" if auc >= 0.5 else "lower = more scars",
                         scar_median=round(float(np.median(v[m][yv[m] == 1])), 3),
                         hill_median=round(float(np.median(v[m][yv[m] == 0])), 3)))

    # AHP overlay on the same pixels
    a = json.loads((C.OUT / "ahp.json").read_text())
    sc = ahp.score(flat.iloc[idx_dom[keep]], [a["weights"][k] for k in ahp.CRITERIA], a["bounds"])
    m = ~np.isnan(sc)
    ahp_auc = round(roc_auc_score(yv[m], np.asarray(sc)[m]), 3)

    tab = pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)
    print(tab.to_string(index=False))
    print(f"\nAHP overlay (valley weights) on the same pixels: AUC {ahp_auc}")

    lc = (pd.crosstab(D.loc[keep, "lc"], yv, normalize="columns").round(3)
          .rename(columns={0: "hill_share", 1: "scar_share"}).rename_axis(columns=None))
    print("\nland cover (ESA WorldCover code): share of scar pixels vs share of other hill pixels")
    print(lc.to_string())

    out = dict(setup=dict(domain=f"elev>{min_elev} m and slope>{min_slope} deg", buffer_m=buffer_m,
                          scar_points=int(len(pts)), distinct_pixels=int(len(idx_all)),
                          scar_pixels_in_hills=int(len(idx_pos)), reference_pixels=int(is_ref.sum()),
                          blocks=int(n_blocks),
                          caveat="scar pixels come from one small area and one storm; labels are "
                                 "NDVI-loss pixels, not verified flash floods; no model was trained; "
                                 "reference pixels may include unmapped scars"),
               factors=tab.to_dict(orient="records"), ahp_auc=ahp_auc,
               land_cover=lc.reset_index().rename(columns={"lc": "code"}).to_dict(orient="records"))
    (C.OUT / "metrics_flash_screen.json").write_text(json.dumps(out, indent=2))
    (C.APP_DATA / "metrics_flash_screen.json").write_text(json.dumps(out, indent=2))
    print("\nsaved outputs/metrics_flash_screen.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer-m", type=int, default=300)
    ap.add_argument("--min-slope", type=float, default=5)
    ap.add_argument("--min-elev", type=float, default=500)
    ap.add_argument("--block-km", type=float, default=5)
    a = ap.parse_args()
    run(a.buffer_m, a.min_slope, a.min_elev, a.block_km)