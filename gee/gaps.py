"""Earth Engine exports for the checks suggested by the literature review (notebook 04).

All tables and images go to the Drive folder GAPS_FOLDER; copy them into data/raw/ afterwards.

  label_strata.csv    per event: how many labelled flood and dry 90 m cells the valley holds, counted over exactly
                      the pixels that export_points samples from (label defined and every predictor present).
                      These are the strata sizes of the stratified random sample -> design-based accuracy.
  swabi_pop_alt.tif   alternative population layers on the swabi_stack grid (GHS-POP 2020; Meta HRSL if the
                      community asset covers Swabi), as people per 90 m cell -> exposure sensitivity.
  mod16_grid.csv      MODIS MOD16A2GF evapotranspiration per 1 km grid cell and 8-day composite, cropland pixels
                      only, as WaPOR is exported -> WaPOR agreement check.
  chirps_jun_sep.csv  daily CHIRPS rainfall, June-September 2000-2025: valley mean, Swabi mean and Swabi maximum
                      -> what drove the 2022 and 2025 floods, and how unusual each was.
"""
import ee

from gee.export import (EVENTS, SCALE, _drive_image, _drive_table, embeddings, factors, grid, label_image,
                        proj90, to90)

GAPS_FOLDER = "swabi_sdss_gaps"


def sample_image(valley, swabi, event):
    """The image export_points draws its stratified sample from (same bands, same masks)."""
    feats, slope30 = factors(valley.geometry())
    in_swabi = ee.Image(0).paint(ee.FeatureCollection([swabi]), 1).rename("in_swabi").reproject(proj90())
    lonlat = ee.Image.pixelLonLat().reproject(proj90())
    lab = label_image(valley.geometry(), event, slope30)
    return (lab.addBands(feats).addBands(embeddings(valley.geometry(), event - 1))
            .addBands(lonlat).addBands(in_swabi))


def label_strata(valley, swabi):
    """Counts of label 0 / 1 cells where every band is present (stratifiedSample uses dropNulls=True)."""
    feats = []
    for ev in EVENTS:
        img = sample_image(valley, swabi, ev)
        valid = img.mask().reduce(ee.Reducer.min())
        hist = ee.Dictionary(img.select("label").updateMask(valid).reduceRegion(
            reducer=ee.Reducer.frequencyHistogram(), geometry=valley.geometry(), crs=proj90(), scale=SCALE,
            maxPixels=1e10, tileScale=16).get("label"))
        feats.append(ee.Feature(None, {"event": ev, "n_dry": hist.get("0", 0), "n_flood": hist.get("1", 0)}))
    return ee.FeatureCollection(feats)


def ghs_pop(aoi):
    """GHS-POP R2023A, epoch 2020, 100 m: treated exactly like WorldPop in swabi_extras (people per 90 m cell)."""
    img = (ee.ImageCollection("JRC/GHSL/P2023A/GHS_POP").filterDate("2020-01-01", "2020-12-31").first()
           .select("population_count"))
    return img.multiply((SCALE / 100) ** 2).resample("bilinear").reproject(proj90()).rename("pop_ghs")


def hrsl_pop(aoi):
    """Meta High Resolution Settlement Layer (~30 m) summed into 90 m cells, or None if no tile covers aoi."""
    try:
        col = ee.ImageCollection("projects/sat-io/open-datasets/hrsl/hrslpop").filterBounds(aoi)
        if col.size().getInfo() == 0:
            return None
    except Exception as e:  # community asset unavailable
        print(f"HRSL not available: {e}")
        return None
    img = col.mosaic().select(0).unmask(0).setDefaultProjection(ee.Projection("EPSG:4326").atScale(30))
    return to90(img, ee.Reducer.sum()).rename("pop_hrsl")


def export_pop_alt(swabi, folder=GAPS_FOLDER):
    g = swabi.geometry()
    bands = [ghs_pop(g)]
    hrsl = hrsl_pop(g)
    if hrsl is not None:
        bands.append(hrsl)
    img = ee.Image.cat(bands).clip(g).unmask(-9999).toFloat()
    print("population layers:", img.bandNames().getInfo())
    return _drive_image(img, "swabi_pop_alt", folder, g.bounds())


def export_mod16(swabi, folder=GAPS_FOLDER, start="2018-01-01", end="2025-01-01"):
    cells = grid(swabi)
    crop = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").eq(40)
    col = ee.ImageCollection("MODIS/061/MOD16A2GF").filterDate(start, end).select("ET")

    def per_image(img):
        et = img.updateMask(img.lt(32700)).multiply(0.1).rename("et").updateMask(crop)   # mm per composite
        # a single-band image would name the output "mean"; setOutputs keeps the column called "et"
        fc = et.reduceRegions(collection=cells, reducer=ee.Reducer.mean().setOutputs(["et"]), scale=100, tileScale=8)
        return fc.map(lambda f: f.set("start", ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")))

    fc = ee.FeatureCollection(col.map(per_image)).flatten()
    probe = ee.Feature(per_image(ee.Image(col.filterDate("2020-07-01", "2020-07-09").first()))
                       .filter(ee.Filter.notNull(["et"])).first()).toDictionary(["cell_id", "et"]).getInfo()
    assert probe.get("et") is not None, f"MOD16 test cell has no et value: {probe}"
    print("MOD16 check, one cropland cell, July 2020 composite:", probe)
    return _drive_table(fc, "mod16_grid", folder, selectors=["cell_id", "start", "et"])


def export_chirps_season(valley, swabi, folder=GAPS_FOLDER, first_year=2000, last_year=2025):
    col = (ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(f"{first_year}-06-01", f"{last_year}-10-01")
           .filter(ee.Filter.calendarRange(6, 9, "month")))
    v, s = valley.geometry(), swabi.geometry()

    def per_day(img):
        p = img.select("precipitation")
        mv = p.reduceRegion(ee.Reducer.mean(), v, 5566, maxPixels=1e9).get("precipitation")
        ms = p.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.max(), sharedInputs=True), s, 5566,
                            maxPixels=1e9)
        return ee.Feature(None, {"date": img.date().format("YYYY-MM-dd"), "valley_mean": mv,
                                 "swabi_mean": ms.get("precipitation_mean"), "swabi_max": ms.get("precipitation_max")})

    return _drive_table(ee.FeatureCollection(col.map(per_day)), "chirps_jun_sep", folder,
                        selectors=["date", "valley_mean", "swabi_mean", "swabi_max"])


def export_all(valley, swabi, folder=GAPS_FOLDER):
    return {"label_strata": _drive_table(label_strata(valley, swabi), "label_strata", folder,
                                         selectors=["event", "n_dry", "n_flood"]),
            "swabi_pop_alt": export_pop_alt(swabi, folder),
            "mod16_grid": export_mod16(swabi, folder),
            "chirps_jun_sep": export_chirps_season(valley, swabi, folder)}

