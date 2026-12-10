"""Loading, cleaning, spatial blocks and preprocessing shared by all models."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C

FEATURE_SETS = {
    "engineered": C.FEATURES,
    "embedding": C.EMBED,
    "both": C.FEATURES + C.EMBED,
}


def load_points(path=C.POINTS_CSV):
    df = pd.read_csv(path)
    df = df.replace(C.NODATA, np.nan)
    df = df.dropna(subset=["label", "longitude", "latitude"])
    df["label"] = df["label"].astype(int)
    df["block"] = spatial_blocks(df["longitude"].values, df["latitude"].values)
    return df.reset_index(drop=True)


def spatial_blocks(lon, lat, km=C.BLOCK_KM):
    """Assign each point to a km x km square block (for spatial cross-validation)."""
    lat0 = np.nanmean(lat)
    x = lon * 111.32 * np.cos(np.radians(lat0))
    y = lat * 110.57
    bx, by = np.floor(x / km).astype(int), np.floor(y / km).astype(int)
    return pd.Series([f"{a}_{b}" for a, b in zip(bx, by)]).astype("category").cat.codes.values


def drop_collinear(df, cols, thr=0.95):
    """Greedy removal of one feature from each pair with |r| > thr. Returns kept, dropped."""
    num = [c for c in cols if c not in C.CATEGORICAL]
    corr = df[num].corr().abs()
    dropped = []
    for i, a in enumerate(num):
        if a in dropped:
            continue
        for b in num[i + 1:]:
            if b not in dropped and corr.loc[a, b] > thr:
                dropped.append(b)
    return [c for c in cols if c not in dropped], dropped


def make_preprocessor(cols, scale=True):
    num = [c for c in cols if c not in C.CATEGORICAL]
    cat = [c for c in cols if c in C.CATEGORICAL]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    parts = [("num", Pipeline(num_steps), num)]
    if cat:
        parts.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(categories=[C.WORLDCOVER_CLASSES] * len(cat),
                                     handle_unknown="ignore", sparse_output=False)),
        ]), cat))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def read_stack(path):
    """Read a GeoTIFF stack -> (array[bands, h, w] with NaN for nodata, profile)."""
    import rasterio
    with rasterio.open(path) as src:
        arr = src.read().astype("float32")
        prof = src.profile
        nod = src.nodata
    arr[arr == C.NODATA] = np.nan
    if nod is not None:
        arr[arr == nod] = np.nan
    return arr, prof


def read_grid(path=None):
    """Read the 1 km decision grid (cell_id = "ix,iy", 1 km indices in UTM 43N / EPSG:32643).

    Earth Engine sometimes exports the grid with null geometry; the squares are then rebuilt
    from the cell_id indices, which is exact for coveringGrid cells.
    """
    import geopandas as gpd
    from shapely.geometry import box
    g = gpd.read_file(path or C.GRID_GEOJSON)
    if g.geometry.isna().any() or g.geometry.is_empty.any():
        ij = g["cell_id"].astype(str).str.split(",", expand=True).astype(int)
        geom = [box(i * 1000, j * 1000, (i + 1) * 1000, (j + 1) * 1000) for i, j in zip(ij[0], ij[1])]
        g = gpd.GeoDataFrame(g.drop(columns="geometry"), geometry=geom, crs="EPSG:32643")
    return g
