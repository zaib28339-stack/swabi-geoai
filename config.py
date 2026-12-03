"""Shared configuration: paths, feature lists and the data contract between
the Earth Engine export (gee/export.py) and the Python pipeline (src/).

If you change a band order in gee/export.py, change it here too.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"          # files exported from Earth Engine go here
PROC = ROOT / "data" / "processed"   # intermediate files written by the pipeline
OUT = ROOT / "outputs"               # metrics, figures, models
APP_DATA = ROOT / "app" / "data"     # everything the Streamlit app reads

for p in (RAW, PROC, OUT, OUT / "figures", OUT / "models", APP_DATA):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
SCALE_M = 90                 # analysis resolution (matches MERIT Hydro HAND)
NODATA = -9999.0

# ---- Engineered flood-conditioning factors (order = band order in both stacks)
FEATURES = [
    "elev", "slope", "aspect_sin", "aspect_cos", "tpi", "rough",
    "hand", "upa_log", "twi", "spi_log", "dist_river", "dist_water",
    "rain_mean", "rain_max1d", "ndvi", "clay", "sand", "lc",
]
CATEGORICAL = ["lc"]         # ESA WorldCover class code (one-hot encoded)
WORLDCOVER_CLASSES = [10, 20, 30, 40, 50, 60, 80, 90]

# ---- AlphaEarth foundation-model embeddings (64-D)
EMBED = [f"A{i:02d}" for i in range(64)]

# ---- Extra bands in the Swabi stack (after FEATURES and EMBED)
SWABI_EXTRA = ["pop", "crop", "built"]
SWABI_BANDS = FEATURES + EMBED + SWABI_EXTRA
VALLEY_BANDS = FEATURES

# ---- Raw file names
POINTS_CSV = RAW / "points.csv"            # labelled samples (both events)
VALLEY_TIF = RAW / "valley_stack.tif"      # FEATURES for the Peshawar Valley
SWABI_TIF = RAW / "swabi_stack.tif"        # SWABI_BANDS for Swabi
GRID_GEOJSON = RAW / "grid.geojson"        # 1 km decision cells (cell_id)
WAPOR_CSV = RAW / "wapor_grid.csv"         # cell_id, start, aeti, ret, rain
FLASH_CSV = RAW / "flash_points.csv"       # lon, lat of Gadoon 2025 scars
NEWS_CSV = RAW / "news_points.csv"         # written by src/agent/news_agent.py

# ---- Spatial cross-validation
BLOCK_KM = 10
N_FOLDS = 5
CONFORMAL_ALPHA = 0.10       # 90 % coverage

# ---- Probability correction (src/prevalence.py)
# Assumed share of Swabi pixels inundated in an event of the size of 2022 / 2025.
# ASSUMPTION: replace with a measured value (share of flooded pixels in the Sentinel-1 labels).
FLOOD_PREVALENCE = 0.05
PREVALENCE_SCENARIOS = [0.01, 0.02, 0.05, 0.10, 0.20]
