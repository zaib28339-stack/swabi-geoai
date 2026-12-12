"""Earth Engine helpers for the foundation-model experiments (Prithvi cross-check, TerraMind fine-tuning).

Pixels are fetched with ee.data.computePixels on an explicit 10 m grid in UTM 43N (EPSG:32643), so no
Drive exports are needed and every array lines up with the 90 m analysis grid (9 x 9 pixels per cell).
The flood labels reuse gee/export.py, so they are built exactly as for the XGBoost samples.
"""
import time

import ee
import numpy as np

from gee import export as X

CRS = X.CRS
RES = 10                                                           # metres per pixel
L1C = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]  # Sen1Floods11 order
L2A = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]         # TerraMind S2L2A order
BAND_NAME = {"COASTAL_AEROSOL": "B1", "BLUE": "B2", "GREEN": "B3", "RED": "B4", "RED_EDGE_1": "B5",
             "RED_EDGE_2": "B6", "RED_EDGE_3": "B7", "NIR_BROAD": "B8", "NIR_NARROW": "B8A",
             "WATER_VAPOR": "B9", "CIRRUS": "B10", "SWIR_1": "B11", "SWIR_2": "B12"}
CLEAR = 0.6                    # Cloud Score+ cs_cdf threshold for a clear pixel
CS_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"


def init(project):
    ee.Initialize(project=project)


def dem30(aoi):
    return (ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(aoi).select("DEM").mosaic()
            .setDefaultProjection(ee.Projection("EPSG:4326").atScale(30)))


def slope30(aoi):
    return ee.Terrain.slope(dem30(aoi))


def flood10(valley_geom, event, slope):
    """10 m flood mask for an event, built as in gee/export.py label_image (Sentinel-1 change detection,
    plus historical MODIS floods for 2022). 1 = flood, 0 = no flood."""
    pre, post = X.EVENTS[event]
    f = X.s1_flood(valley_geom, pre, post, slope)
    if event == 2022:
        gfd = (ee.ImageCollection("GLOBAL_FLOOD_DB/MODIS_EVENTS/V1").filterBounds(valley_geom)
               .select(["flooded", "jrc_perm_water"]))
        hist = gfd.select("flooded").max().And(gfd.select("jrc_perm_water").max().Not()).unmask(0)
        f = f.max(hist)
    return f.rename("flood").toFloat()


def perm_water():
    """JRC occurrence >= 50 %: masked in the labels (as in label_image)."""
    return ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(50)


def seasonal_water():
    """JRC seasonality >= 10 months: removed from the Sentinel-1 flood mask (as in s1_flood)."""
    return ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("seasonality").unmask(0).gte(10)


def label10(valley_geom, event, slope):
    """Training label at 10 m: 1 flood, 0 dry, -1 ignored (steep, permanent water, outside the valley).
    Steep ground is ignored rather than counted as dry, matching the flood model's stated domain."""
    inside = ee.Image(1).clip(valley_geom).unmask(0)
    lab = flood10(valley_geom, event, slope)
    ignore = slope.gte(5).Or(perm_water()).Or(inside.Not())
    return lab.where(ignore, -1).rename("label").toFloat()


def _cs_linked(col):
    return col.linkCollection(ee.ImageCollection(CS_PLUS), ["cs_cdf"])


def s2_l1c_day(aoi, day):
    """Same-day Sentinel-2 L1C mosaic (13 bands, Sen1Floods11 order) and its Cloud Score+ band."""
    d0 = ee.Date(day)
    col = _cs_linked(ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(aoi)
                     .filterDate(d0, d0.advance(1, "day")))
    img = col.mosaic()
    return img.select(L1C).unmask(0).toFloat(), img.select("cs_cdf").unmask(0).rename("clear").toFloat()


def best_days(aoi, start, end, valid):
    """Sentinel-2 acquisition days in [start, end) ranked by clear share of the `valid` area."""
    col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(aoi).filterDate(start, end)
    days = sorted(set(col.aggregate_array("system:time_start")
                      .map(lambda t: ee.Date(t).format("YYYY-MM-dd")).getInfo()))
    out = []
    for d in days:
        _, cs = s2_l1c_day(aoi, d)
        clear = cs.gte(CLEAR).And(valid)
        stats = ee.Image.cat(clear.rename("c"), valid.rename("v")).reduceRegion(
            ee.Reducer.sum(), aoi, 100, maxPixels=1e10, tileScale=4).getInfo()
        share = (stats["c"] or 0) / max(1.0, stats["v"] or 0)
        out.append((d, round(share, 3)))
    return sorted(out, key=lambda t: -t[1])


def s2_l2a_composite(aoi, start, end):
    """Cloud-masked median Sentinel-2 L2A composite (12 bands, TerraMind order)."""
    col = _cs_linked(ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi).filterDate(start, end))
    col = col.map(lambda i: i.updateMask(i.select("cs_cdf").gte(CLEAR)))
    return col.select(L2A).median().unmask(0).toFloat()


def s1_composite(aoi, start, end):
    """Median Sentinel-1 GRD backscatter (VV, VH in dB) for TerraMind's S1GRD modality."""
    col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi).filterDate(start, end)
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    return col.select(["VV", "VH"]).median().unmask(-30).toFloat()


def fetch(image, x0, y0, width, height, res=RES, retries=6):
    """Pixels of `image` on the grid whose top-left corner is (x0, y0) in EPSG:32643.
    Returns (bands, height, width) float32 in the image's band order."""
    req = {"expression": image, "fileFormat": "NUMPY_NDARRAY",
           "grid": {"dimensions": {"width": int(width), "height": int(height)},
                    "affineTransform": {"scaleX": res, "shearX": 0, "translateX": float(x0),
                                        "shearY": 0, "scaleY": -res, "translateY": float(y0)},
                    "crsCode": CRS}}
    for k in range(retries):
        try:
            arr = ee.data.computePixels(req)
            return np.stack([arr[n].astype("float32") for n in arr.dtype.names])
        except ee.ee_exception.EEException as e:   # quota or transient server errors
            if k == retries - 1:
                raise
            wait = 2 ** k
            print(f"  computePixels retry in {wait}s: {str(e)[:120]}")
            time.sleep(wait)


def utm_xy(lon, lat):
    """Longitude/latitude to EPSG:32643 metres."""
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    return t.transform(np.asarray(lon), np.asarray(lat))
