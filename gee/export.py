"""Google Earth Engine data preparation and export.

Run from notebooks/01_gee_export.ipynb (Colab). All exports go to a Google
Drive folder (default "swabi_sdss"); download them into data/raw/.

Outputs (see config.py for the data contract):
  points.csv        labelled flood / non-flood samples, Peshawar Valley
  valley_stack.tif  engineered factors, Peshawar Valley (CNN patches)
  swabi_stack.tif   factors + AlphaEarth 2024 + pop/crop/built, Swabi
  grid.geojson      1 km decision cells over Swabi
  wapor_grid.csv    dekadal AETI / RET / rain per cell (cropland only)
  flash_points.csv  Sentinel-2 flash-flood scar points, Gadoon 2025
"""
import ee

SCALE = 90
CRS = "EPSG:32643"  # WGS 84 / UTM 43N
FEATURES = [
    "elev", "slope", "aspect_sin", "aspect_cos", "tpi", "rough",
    "hand", "upa_log", "twi", "spi_log", "dist_river", "dist_water",
    "rain_mean", "rain_max1d", "ndvi", "clay", "sand", "lc",
]
DISTRICTS = {
    "Swabi": ["Swabi"],
    "Mardan": ["Mardan"],
    "Charsadda": ["Charsadda"],
    "Nowshera": ["Nowshera", "Nowshehra", "Naushahra"],
    "Peshawar": ["Peshawar"],
}
# Flood events: (pre-event window, post-event window)
EVENTS = {
    2022: (("2022-05-01", "2022-06-30"), ("2022-08-20", "2022-09-10")),
    2025: (("2025-05-01", "2025-06-30"), ("2025-08-15", "2025-09-05")),
}


def init(project):
    ee.Initialize(project=project)


def proj90():
    return ee.Projection(CRS).atScale(SCALE)


def to90(img, reducer=None):
    """Aggregate a finer image to the 90 m analysis grid."""
    reducer = reducer or ee.Reducer.mean()
    return img.reduceResolution(reducer=reducer, maxPixels=4096).reproject(proj90())


# --------------------------------------------------------------------------- AOI
def boundaries():
    """Return (valley FeatureCollection, swabi Feature). Tries GAUL, then geoBoundaries."""
    sources = [
        ("FAO/GAUL/2015/level2", "ADM2_NAME", ee.Filter.eq("ADM0_NAME", "Pakistan")),
        ("WM/geoLab/geoBoundaries/600/ADM2", "shapeName", ee.Filter.eq("shapeGroup", "PAK")),
    ]
    variants = sum(DISTRICTS.values(), [])
    for asset, field, f in sources:
        try:
            fc = ee.FeatureCollection(asset).filter(f).filter(ee.Filter.inList(field, variants))
            found = fc.aggregate_array(field).distinct().getInfo()
        except Exception as e:  # asset unavailable
            print(f"{asset}: {e}")
            continue
        print(f"{asset}: found {found}")
        if len(found) >= 5 and "Swabi" in found:
            swabi = fc.filter(ee.Filter.eq(field, "Swabi")).union().first()
            return fc.union(), ee.Feature(swabi)
    raise RuntimeError("Could not find all 5 districts; check names printed above.")


# --------------------------------------------------------------------------- flood labels
def s1_flood(aoi, pre, post, slope30):
    """Sentinel-1 VH change detection (UN-SPIDER recommended practice)."""
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(aoi)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
          .select("VH"))
    p10 = s1.first().projection()
    before = s1.filterDate(*pre).median().setDefaultProjection(p10).focal_mean(50, "circle", "meters")
    after = s1.filterDate(*post).median().setDefaultProjection(p10).focal_mean(50, "circle", "meters")
    ratio = after.divide(before)                       # dB values are negative
    flood = ratio.gt(1.25).And(after.lt(-18))
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    flood = flood.where(jrc.select("seasonality").gte(10), 0)
    flood = flood.updateMask(slope30.lt(5))
    flood = flood.updateMask(flood.connectedPixelCount(25, True).gte(8))
    return flood.unmask(0).setDefaultProjection(p10).rename("flood")


def label_image(aoi, event, slope30):
    """1 = flooded (>=30 % of 90 m cell), 0 = clearly dry, masked = edge/permanent water."""
    pre, post = EVENTS[event]
    f10 = s1_flood(aoi, pre, post, slope30)
    frac = to90(f10)
    if event == 2022:  # add historical MODIS floods (Global Flood Database, to 2018)
        gfd = (ee.ImageCollection("GLOBAL_FLOOD_DB/MODIS_EVENTS/V1").filterBounds(aoi)
               .select(["flooded", "jrc_perm_water"]))
        hist = gfd.select("flooded").max().And(gfd.select("jrc_perm_water").max().Not())
        hist = to90(hist.unmask(0).setDefaultProjection(ee.Projection("EPSG:4326").atScale(30)))
        frac = frac.max(hist)
    near = frac.gt(0).focal_max(2, "square", "pixels").reproject(proj90())
    perm = to90(ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(50))
    lab = ee.Image(0).where(frac.gte(0.3), 1)
    lab = lab.updateMask(frac.gte(0.3).Or(near.Not())).updateMask(perm.lt(0.5))
    return lab.rename("label").toInt().reproject(proj90())


# --------------------------------------------------------------------------- factors
def factors(aoi):
    dem30 = (ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(aoi).select("DEM")
             .mosaic().setDefaultProjection(ee.Projection("EPSG:4326").atScale(30)))
    slope30 = ee.Terrain.slope(dem30)
    aspect30 = ee.Terrain.aspect(dem30).multiply(3.14159265 / 180)
    elev = to90(dem30).rename("elev")
    slope = to90(slope30).rename("slope")
    asp_sin = to90(aspect30.sin()).rename("aspect_sin")
    asp_cos = to90(aspect30.cos()).rename("aspect_cos")
    tpi = elev.subtract(elev.focal_mean(5, "square", "pixels")).reproject(proj90()).rename("tpi")
    rough = elev.reduceNeighborhood(ee.Reducer.stdDev(), ee.Kernel.square(1)).reproject(proj90()).rename("rough")

    merit = ee.Image("MERIT/Hydro/v1_0_1")
    hand = merit.select("hnd").reproject(proj90()).rename("hand")
    upa = merit.select("upa").reproject(proj90())                    # km2
    tanb = slope.multiply(3.14159265 / 180).tan().add(0.001)
    a = upa.multiply(1e6).divide(SCALE)
    twi = a.divide(tanb).log().rename("twi")
    spi = a.multiply(tanb).add(1).log().rename("spi_log")
    upa_log = upa.add(0.01).log().rename("upa_log")
    dist_river = (upa.gt(50).unmask(0).reproject(proj90()).fastDistanceTransform(256)
                  .sqrt().multiply(SCALE).reproject(proj90()).rename("dist_river"))
    occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(50)
    dist_water = (to90(occ).gt(0.5).reproject(proj90()).fastDistanceTransform(256)
                  .sqrt().multiply(SCALE).reproject(proj90()).rename("dist_water"))

    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterBounds(aoi)
    years = ee.List.sequence(2001, 2020)
    tot = ee.ImageCollection(years.map(lambda y: chirps.filter(ee.Filter.calendarRange(y, y, "year")).sum()))
    mx = ee.ImageCollection(years.map(lambda y: chirps.filter(ee.Filter.calendarRange(y, y, "year")).max()))
    rain_mean = tot.mean().resample("bilinear").reproject(proj90()).rename("rain_mean")
    rain_max = mx.mean().resample("bilinear").reproject(proj90()).rename("rain_max1d")

    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(aoi)
          .filterDate("2021-01-01", "2022-01-01")
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20)))
    ndvi = s2.map(lambda i: i.normalizedDifference(["B8", "B4"])).median()
    ndvi = to90(ndvi.setDefaultProjection(ee.Projection("EPSG:4326").atScale(10))).rename("ndvi")

    clay = ee.Image("projects/soilgrids-isric/clay_mean").select("clay_0-5cm_mean").reproject(proj90()).rename("clay")
    sand = ee.Image("projects/soilgrids-isric/sand_mean").select("sand_0-5cm_mean").reproject(proj90()).rename("sand")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    lc = to90(wc, ee.Reducer.mode()).rename("lc")

    stack = ee.Image.cat([elev, slope, asp_sin, asp_cos, tpi, rough, hand, upa_log, twi, spi,
                          dist_river, dist_water, rain_mean, rain_max, ndvi, clay, sand, lc])
    return stack.select(FEATURES).toFloat(), slope30


def embeddings(aoi, year):
    emb = (ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01").filterBounds(aoi).mosaic()
           .setDefaultProjection(ee.Projection("EPSG:4326").atScale(10)))
    return to90(emb).toFloat()


def swabi_extras(aoi):
    pop = (ee.ImageCollection("WorldPop/GP/100m/pop").filter(ee.Filter.eq("country", "PAK"))
           .filter(ee.Filter.eq("year", 2020)).first().select("population"))
    pop = pop.multiply((SCALE / 100) ** 2).resample("bilinear").reproject(proj90()).rename("pop")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    crop = to90(wc.eq(40)).rename("crop")
    built = to90(wc.eq(50)).rename("built")
    return ee.Image.cat([pop, crop, built]).toFloat()


# --------------------------------------------------------------------------- exports
def _drive_table(fc, name, folder, selectors=None, fmt="CSV"):
    t = ee.batch.Export.table.toDrive(collection=fc, description=name, folder=folder,
                                      fileNamePrefix=name, fileFormat=fmt, selectors=selectors)
    t.start()
    return t


def _drive_image(img, name, folder, region):
    t = ee.batch.Export.image.toDrive(image=img, description=name, folder=folder,
                                      fileNamePrefix=name, region=region, crs=CRS, scale=SCALE,
                                      maxPixels=1e10, fileFormat="GeoTIFF")
    t.start()
    return t


def export_points(valley, swabi, folder, n_pos=2500, n_neg=5000):
    feats, slope30 = factors(valley.geometry())
    in_swabi = ee.Image(0).paint(ee.FeatureCollection([swabi]), 1).rename("in_swabi").reproject(proj90())
    lonlat = ee.Image.pixelLonLat().reproject(proj90())
    out = None
    for ev in EVENTS:
        lab = label_image(valley.geometry(), ev, slope30)
        img = (lab.addBands(feats).addBands(embeddings(valley.geometry(), ev - 1))
               .addBands(lonlat).addBands(in_swabi))
        s = img.stratifiedSample(numPoints=0, classBand="label", classValues=[0, 1],
                                 classPoints=[n_neg, n_pos], region=valley.geometry(),
                                 scale=SCALE, projection=proj90(), seed=ev, tileScale=16, dropNulls=True,
                                 geometries=False)
        s = s.map(lambda f, ev=ev: f.set("event", ev))
        out = s if out is None else out.merge(s)
    sel = ["event", "label", "longitude", "latitude", "in_swabi"] + FEATURES + [f"A{i:02d}" for i in range(64)]
    return _drive_table(out, "points", folder, selectors=sel)


def export_stacks(valley, swabi, folder):
    feats, _ = factors(valley.geometry())
    v = _drive_image(feats.unmask(-9999), "valley_stack", folder, valley.geometry().bounds())
    g = swabi.geometry()
    sw = (feats.addBands(embeddings(g, 2024)).addBands(swabi_extras(g))
          .clip(g).unmask(-9999).toFloat())
    s = _drive_image(sw, "swabi_stack", folder, g.bounds())
    return v, s


def grid(swabi):
    cells = swabi.geometry().coveringGrid(ee.Projection(CRS).atScale(1000))
    cells = cells.filterBounds(swabi.geometry())
    return cells.map(lambda f: f.set("cell_id", f.id()))


def export_grid(swabi, folder):
    return _drive_table(grid(swabi), "grid", folder, fmt="GeoJSON")


def dekad_end(d0):
    """End (exclusive) of the WaPOR dekad starting at d0: dekads start on days 1, 11 and 21, and the third
    one runs to the end of the month (8-11 days)."""
    first_of_next = ee.Date.fromYMD(d0.get("year"), d0.get("month"), 1).advance(1, "month")
    return ee.Date(ee.Algorithms.If(ee.Number(d0.get("day")).lt(21), d0.advance(10, "day"), first_of_next))


def dekad_rain(chirps, d0):
    """CHIRPS rainfall summed over the WaPOR dekad starting at d0 (its true 8-11 days), or a fully masked band
    (exported as missing) when any of those days is not yet in Earth Engine. CHIRPS daily arrives months late,
    and the sum of an empty or partial collection would read as no rain (a fake drought) or too little rain."""
    end = dekad_end(d0)
    days = chirps.filterDate(d0, end)
    n_days = end.difference(d0, "day").round()
    empty = ee.Image.constant(0).toFloat().updateMask(ee.Image.constant(0))
    return ee.Image(ee.Algorithms.If(days.size().eq(n_days), days.sum().toFloat(), empty)).rename("rain")


def export_wapor(swabi, folder, start="2018-01-01", end="2026-12-01"):
    cells = grid(swabi)
    g = swabi.geometry()
    aeti = ee.ImageCollection("projects/UNFAO/wapor/v3/L2-AETI-D").filterBounds(g).filterDate(start, end)
    ret = ee.ImageCollection("projects/UNFAO/wapor/v3/L1-RET-D").filterBounds(g).filterDate(start, end)
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
    crop = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").eq(40)
    join = ee.Join.saveFirst("ret").apply(
        aeti, ret, ee.Filter.maxDifference(difference=4 * 86400000, leftField="system:time_start",
                                         rightField="system:time_start"))

    def per_dekad(img):
        img = ee.Image(img)
        d0 = ee.Date(img.get("system:time_start"))
        r = ee.Image(img.get("ret")).select(0).rename("ret").resample("bilinear")
        rain = dekad_rain(chirps, d0).resample("bilinear")
        stack = img.select(0).rename("aeti").toFloat().addBands(r.toFloat()).addBands(rain).updateMask(crop)
        fc = stack.reduceRegions(collection=cells, reducer=ee.Reducer.mean(), scale=100, tileScale=8)
        return fc.map(lambda f: f.set("start", d0.format("YYYY-MM-dd")))

    fc = ee.FeatureCollection(ee.ImageCollection(join).map(per_dekad)).flatten()
    return _drive_table(fc, "wapor_grid", folder, selectors=["cell_id", "start", "aeti", "ret", "rain"])


def flash_scars(swabi):
    """Sentinel-2 vegetation-loss scars in hilly Swabi after the 18 Aug 2025 cloudburst."""
    g = swabi.geometry()

    def s2(a, b):
        col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(g).filterDate(a, b)
               .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40)))
        def mask(i):
            scl = i.select("SCL")
            return i.updateMask(scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)))
        return col.map(mask).map(lambda i: i.normalizedDifference(["B8", "B4"])).median()

    pre, post = s2("2025-05-01", "2025-08-15"), s2("2025-08-20", "2025-10-31")
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(g).select("DEM").mosaic() \
        .setDefaultProjection(ee.Projection("EPSG:4326").atScale(30))
    scar = (pre.subtract(post).gt(0.25).And(post.lt(0.25)).And(ee.Terrain.slope(dem).gt(5))
            .And(dem.gt(500)))
    scar = scar.selfMask().setDefaultProjection(ee.Projection("EPSG:4326").atScale(10))
    scar = scar.updateMask(scar.connectedPixelCount(100, True).gte(20)).rename("scar")
    return scar, pre, post


def export_flash(swabi, folder, n=400):
    scar, _, _ = flash_scars(swabi)
    pts = scar.toInt().addBands(ee.Image.pixelLonLat()).stratifiedSample(
        numPoints=n, classBand="scar", region=swabi.geometry(), scale=10, seed=1,
        tileScale=16, geometries=False)
    return _drive_table(pts, "flash_points", folder, selectors=["longitude", "latitude"])
