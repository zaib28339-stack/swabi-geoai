"""Merge new flood columns (from predict_map) into app/data/cells.geojson WITHOUT touching
the water columns. Use when build_app_data cannot be run locally.

    python -m src.merge_flood_cells
"""
import shutil

import geopandas as gpd
import pandas as pd

import config as C


def main():
    gpath = C.APP_DATA / "cells.geojson"
    g = gpd.read_file(gpath)
    f = pd.read_csv(C.PROC / "flood_cells.csv")
    f = f.drop(columns=[c for c in f.columns if c.startswith("shap_")]).set_index("cell_id")
    g = g.set_index("cell_id")
    missing = g.index.difference(f.index)
    extra = f.index.difference(g.index)
    print(f"cells in app: {len(g)} | in new flood table: {len(f)} | missing from new: {len(missing)} | not in app: {len(extra)}")
    if len(missing) > 0.02 * len(g):
        raise SystemExit("Too many cells missing from flood_cells.csv: stopping, nothing written.")
    for c in f.columns:
        g[c] = f[c]
    num = g.select_dtypes("number").columns
    g[num] = g[num].round(4)
    g.reset_index().to_file(gpath, driver="GeoJSON")
    ex = C.OUT / "metrics_exposure.json"
    if ex.exists():
        shutil.copy(ex, C.APP_DATA / ex.name)
    new = [c for c in ("flood_prob_cal", "pop_expected", "crop_expected_ha", "area_expected_ha") if c in g]
    print("updated", gpath, "| new columns:", new)


if __name__ == "__main__":
    main()