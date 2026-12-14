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


FOLDS_CSV = C.ROOT / "data" / "spatial_folds.csv"


def make_spatial_folds(df, n_splits=C.N_FOLDS):
    """How data/spatial_folds.csv was made: GroupKFold over the 10 km blocks as in scikit-learn up to 1.8
    (largest blocks first, each to the fold with the fewest points so far). Blocks of equal size are taken
    in np.argsort's default (unstable) order, which is not guaranteed across numpy builds and CPUs, and
    scikit-learn 1.9 switched to a stable order that moves 1,018 of the 15,000 points. So the split is
    frozen in the CSV, and models read it with spatial_folds(); this function only documents its origin."""
    n = np.bincount(df["block"].values)
    order = np.argsort(n)[::-1]
    per_fold, fold = np.zeros(n_splits), np.zeros(len(n), int)
    for b in order:
        k = int(np.argmin(per_fold))
        per_fold[k] += n[b]
        fold[b] = k
    return pd.DataFrame(dict(block=np.arange(len(n)), n_points=n, fold=fold))


def spatial_folds(df):
    """Spatial CV fold (0..N_FOLDS-1) of each row, from data/spatial_folds.csv by its 10 km block.
    The same on every machine and scikit-learn version; used by every model and by the TerraMind runs."""
    t = pd.read_csv(FOLDS_CSV).set_index("block")
    missing = sorted(set(df["block"]) - set(t.index))
    if missing:
        raise ValueError(f"blocks {missing[:5]} are not in {FOLDS_CSV.name}: the points file has changed")
    if len(df) == t.n_points.sum():               # the full points file: every block must hold the same points
        n = df["block"].value_counts().reindex(t.index, fill_value=0)
        if not (n.values == t.n_points.values).all():
            raise ValueError(f"block sizes differ from {FOLDS_CSV.name}: the points file has changed")
    return df["block"].map(t.fold).astype(int).values


def fold_splits(df):
    """(train_index, test_index) per spatial fold, like GroupKFold(N_FOLDS).split over the blocks."""
    f = spatial_folds(df)
    return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(C.N_FOLDS)]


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
