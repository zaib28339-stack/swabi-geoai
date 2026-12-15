"""Merge flood + water criteria per cell and package everything the app needs.

Adds, per 1 km cell, the share of pixels steeper than the flood-label slope limit
(steep_share), a flag for cells outside the flood model's domain (hill_cell) and, when src.aoa has run,
the share of pixels outside the model's area of applicability (share_outside_aoa).
Overlays are re-rendered only when their GeoTIFF exists; otherwise the current PNG is kept.

    python -m src.build_app_data
"""
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import rasterio
from matplotlib import colormaps
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject

import config as C
from src.data import read_grid


def to_wgs84(src_tif, nodata):
    """Read band 1 (nodata -> NaN) and reproject it to EPSG:4326 for a web-map overlay."""
    with rasterio.open(src_tif) as src:
        tr, w, h = calculate_default_transform(src.crs, "EPSG:4326", src.width, src.height, *src.bounds)
        dst = np.full((h, w), np.nan, dtype="float32")
        a = src.read(1).astype("float32"); a[a == nodata] = np.nan
        reproject(a, dst, src_transform=src.transform, src_crs=src.crs, dst_transform=tr,
                  dst_crs="EPSG:4326", resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    west, north = tr.c, tr.f
    return dst, [[north + tr.e * h, west], [north, west + tr.a * w]]


def overlay(src_tif, png, cmap, vmin, vmax, nodata):
    dst, bounds = to_wgs84(src_tif, nodata)
    rgba = colormaps[cmap]((np.clip(dst, vmin, vmax) - vmin) / (vmax - vmin))
    rgba[..., 3] = np.where(np.isnan(dst), 0, 0.75)
    Image.fromarray((rgba * 255).astype("uint8")).save(png)
    return bounds


def aoa_overlay(src_tif, png, threshold, color=(94, 60, 153)):
    """Pixels outside the area of applicability (DI > threshold) in one colour; everything else transparent."""
    dst, bounds = to_wgs84(src_tif, C.NODATA)
    out = np.nan_to_num(dst, nan=-1) > threshold
    rgba = np.zeros(dst.shape + (4,), dtype="uint8")
    rgba[out] = (*color, 200)
    Image.fromarray(rgba).save(png)
    return bounds


def steep_share(grid):
    """Share of each cell's valid pixels with slope >= LABEL_MAX_SLOPE_DEG (from swabi_stack.tif)."""
    if not C.SWABI_TIF.exists():
        print("swabi_stack.tif not found: steep_share not computed")
        return None
    from rasterio.features import rasterize
    with rasterio.open(C.SWABI_TIF) as src:
        slope = src.read(C.SWABI_BANDS.index("slope") + 1).astype("float32")
        tr, crs, nod = src.transform, src.crs, src.nodata
    slope[slope == C.NODATA] = np.nan
    if nod is not None:
        slope[slope == nod] = np.nan
    g = grid.to_crs(crs).reset_index(drop=True)
    idx = rasterize(zip(g.geometry, g.index), out_shape=slope.shape, transform=tr, fill=-1, dtype="int32")
    d = pd.DataFrame({"i": idx.ravel(), "s": slope.ravel()})
    d = d[(d.i >= 0) & d.s.notna()]
    share = (d.s >= C.LABEL_MAX_SLOPE_DEG).groupby(d.i).mean()
    return pd.Series(share.reindex(g.index).values, index=g["cell_id"].values)


def run():
    grid = read_grid()
    ss = steep_share(grid)
    grid = grid.to_crs("EPSG:4326")
    f = pd.read_csv(C.PROC / "flood_cells.csv")
    cells = grid[["cell_id", "geometry"]].merge(f, on="cell_id", how="inner")
    wpath = C.PROC / "water_cells.csv"
    if wpath.exists():
        cells = cells.merge(pd.read_csv(wpath), on="cell_id", how="left")
    aoa_cells = C.OUT / "aoa_cells.csv"
    if aoa_cells.exists():
        a = pd.read_csv(aoa_cells).rename(columns={"di_mean": "aoa_di_mean"})
        cells = cells.merge(a, on="cell_id", how="left")
        print(f"cells mostly outside the area of applicability: {int((cells.share_outside_aoa > 0.5).sum())}")
    if ss is not None:
        cells["steep_share"] = cells["cell_id"].map(ss)
        cells["hill_cell"] = cells["steep_share"] >= C.STEEP_CELL_SHARE
        print(f"cells outside the flood-label domain (>= {C.STEEP_CELL_SHARE:.0%} of pixels with slope "
              f">= {C.LABEL_MAX_SLOPE_DEG:g} deg): {int(cells.hill_cell.sum())} of {len(cells)}")
    shap_cols = [c for c in cells.columns if c.startswith("shap_")]
    cells = cells.drop(columns=shap_cols)
    num = cells.select_dtypes("number").columns
    cells[num] = cells[num].round(4)
    cells.to_file(C.APP_DATA / "cells.geojson", driver="GeoJSON")

    maps = C.OUT / "maps"
    ov_path = C.APP_DATA / "overlays.json"
    b = json.loads(ov_path.read_text()) if ov_path.exists() else {}
    for name, cmap, vmin, vmax, nod in (("susceptibility", "YlOrRd", 0, 1, C.NODATA), ("ahp", "YlOrRd", 0, 1, C.NODATA),
                                        ("conformal", "RdYlBu_r", 0, 2, -1)):
        tif = maps / f"{name}.tif"
        if tif.exists():
            b[name] = overlay(tif, C.APP_DATA / f"{name}.png", cmap, vmin, vmax, nod)
        else:
            print(f"{tif.name} not found: keeping the existing {name}.png overlay")
    aoa_tif, aoa_json = maps / "aoa_di.tif", C.OUT / "metrics_aoa.json"
    if aoa_tif.exists() and aoa_json.exists():
        b["aoa"] = aoa_overlay(aoa_tif, C.APP_DATA / "aoa.png", json.loads(aoa_json.read_text())["threshold_di"])
    ov_path.write_text(json.dumps(b))

    for j in C.OUT.glob("*.json"):
        shutil.copy(j, C.APP_DATA / j.name)
    for csv in ("model_comparison.csv", "news_points_verified.csv"):
        if (C.OUT / csv).exists():
            shutil.copy(C.OUT / csv, C.APP_DATA / csv)
    figs = C.APP_DATA / "figures"; figs.mkdir(exist_ok=True)
    for p in (C.OUT / "figures").glob("*.png"):
        shutil.copy(p, figs / p.name)
    print(f"{len(cells)} cells, overlays and metrics copied to {C.APP_DATA}")


if __name__ == "__main__":
    run()
