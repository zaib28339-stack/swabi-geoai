"""Merge flood + water criteria per cell and package everything the app needs.

    python -m src.build_app_data
"""
import json
import shutil

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import rasterio
from matplotlib import colormaps
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject

import config as C


def overlay(src_tif, png, cmap, vmin, vmax, nodata):
    with rasterio.open(src_tif) as src:
        tr, w, h = calculate_default_transform(src.crs, "EPSG:4326", src.width, src.height, *src.bounds)
        dst = np.full((h, w), np.nan, dtype="float32")
        a = src.read(1).astype("float32"); a[a == nodata] = np.nan
        reproject(a, dst, src_transform=src.transform, src_crs=src.crs, dst_transform=tr,
                  dst_crs="EPSG:4326", resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    rgba = colormaps[cmap]((np.clip(dst, vmin, vmax) - vmin) / (vmax - vmin))
    rgba[..., 3] = np.where(np.isnan(dst), 0, 0.75)
    Image.fromarray((rgba * 255).astype("uint8")).save(png)
    west, north = tr.c, tr.f
    east, south = west + tr.a * w, north + tr.e * h
    return [[south, west], [north, east]]


def run():
    grid = gpd.read_file(C.GRID_GEOJSON).to_crs("EPSG:4326")
    f = pd.read_csv(C.PROC / "flood_cells.csv")
    cells = grid[["cell_id", "geometry"]].merge(f, on="cell_id", how="inner")
    wpath = C.PROC / "water_cells.csv"
    if wpath.exists():
        cells = cells.merge(pd.read_csv(wpath), on="cell_id", how="left")
    shap_cols = [c for c in cells.columns if c.startswith("shap_")]
    cells = cells.drop(columns=shap_cols)
    num = cells.select_dtypes("number").columns
    cells[num] = cells[num].round(4)
    cells.to_file(C.APP_DATA / "cells.geojson", driver="GeoJSON")

    maps = C.OUT / "maps"
    b = {"susceptibility": overlay(maps / "susceptibility.tif", C.APP_DATA / "susceptibility.png", "YlOrRd", 0, 1, C.NODATA),
         "ahp": overlay(maps / "ahp.tif", C.APP_DATA / "ahp.png", "YlOrRd", 0, 1, C.NODATA),
         "conformal": overlay(maps / "conformal.tif", C.APP_DATA / "conformal.png", "RdYlBu_r", 0, 2, -1)}
    (C.APP_DATA / "overlays.json").write_text(json.dumps(b))

    for j in C.OUT.glob("*.json"):
        shutil.copy(j, C.APP_DATA / j.name)
    for csv in ("model_comparison.csv",):
        if (C.OUT / csv).exists():
            shutil.copy(C.OUT / csv, C.APP_DATA / csv)
    figs = C.APP_DATA / "figures"; figs.mkdir(exist_ok=True)
    for p in (C.OUT / "figures").glob("*.png"):
        shutil.copy(p, figs / p.name)
    print(f"{len(cells)} cells, overlays and metrics copied to {C.APP_DATA}")


if __name__ == "__main__":
    run()
