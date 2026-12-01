"""Generate synthetic files with exactly the same schema as the Earth Engine
exports, so the whole pipeline and app can be tested without GEE.

    python -m src.make_synthetic          # writes into data/raw/ (won't overwrite real data)
    python -m src.make_synthetic --force  # overwrite

Synthetic data is for testing only — never report results from it.
"""
import argparse
import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt, gaussian_filter
from pyproj import Transformer

import config as C

rng = np.random.default_rng(C.SEED)
CRS = "EPSG:32643"
PIX = 270.0                     # coarser than the real 90 m to keep tests fast
to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


def grid_for(lon0, lat0, lon1, lat1):
    x0, y0 = to_utm.transform(lon0, lat0)
    x1, y1 = to_utm.transform(lon1, lat1)
    w, h = int((x1 - x0) / PIX), int((y1 - y0) / PIX)
    return from_origin(x0, y1, PIX, PIX), w, h


def smooth(shape, sigma):
    z = gaussian_filter(rng.normal(size=shape), sigma)
    return (z - z.mean()) / (z.std() + 1e-9)


def synth_world():
    tr, w, h = grid_for(71.4, 33.75, 72.85, 34.5)
    yy, xx = np.mgrid[0:h, 0:w]
    north = 1 - yy / h
    east = xx / w
    elev = 300 + 900 * north ** 3 * (0.4 + east) + 60 * smooth((h, w), 8)
    # two rivers: Kabul (south-west → east) and Indus (east edge)
    river = np.zeros((h, w), bool)
    ky = (0.72 * h + 0.08 * h * np.sin(xx[0] / w * 6)).astype(int)
    river[np.clip(ky, 0, h - 1), xx[0]] = True
    ix = (0.93 * w + 0.03 * w * np.sin(yy[:, 0] / h * 5)).astype(int)
    river[yy[:, 0], np.clip(ix, 0, w - 1)] = True
    dist_river = distance_transform_edt(~river) * PIX
    water = river.copy()
    dist_water = dist_river.copy()
    gy, gx = np.gradient(elev, PIX)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.arctan2(gy, gx)
    tpi = elev - gaussian_filter(elev, 3)
    rough = np.sqrt(np.abs(gaussian_filter(elev ** 2, 1) - gaussian_filter(elev, 1) ** 2))
    hand = np.clip(0.004 * dist_river + 0.15 * (elev - 300) + 3 * smooth((h, w), 4), 0, None)
    upa = np.exp(6 - dist_river / 3000) + np.exp(2 * smooth((h, w), 3))
    tanb = np.tan(np.radians(slope)) + 0.001
    a = upa * 1e6 / C.SCALE_M
    rain_mean = 550 + 400 * north + 30 * smooth((h, w), 20)
    rain_max = 45 + 30 * north + 5 * smooth((h, w), 20)
    ndvi = np.clip(0.45 - 0.2 * north + 0.1 * smooth((h, w), 5), -0.1, 0.9)
    clay = 200 + 60 * smooth((h, w), 10)
    sand = 400 - 60 * smooth((h, w), 10)
    lc = np.where(slope > 12, 30, np.where(ndvi > 0.35, 40, 20))
    lc = np.where((smooth((h, w), 2) > 1.6) & (slope < 5), 50, lc)
    lc = np.where(water, 80, lc)
    f = dict(elev=elev, slope=slope, aspect_sin=np.sin(aspect), aspect_cos=np.cos(aspect),
             tpi=tpi, rough=rough, hand=hand, upa_log=np.log(upa + 0.01), twi=np.log(a / tanb),
             spi_log=np.log(a * tanb + 1), dist_river=dist_river, dist_water=dist_water,
             rain_mean=rain_mean, rain_max1d=rain_max, ndvi=ndvi, clay=clay, sand=sand,
             lc=lc.astype(float))
    # true flood susceptibility (unknown to the models)
    logit = (2.5 - 0.35 * hand - dist_river / 2500 - 0.15 * slope + 0.02 * (rain_max - 50)
             + 0.8 * smooth((h, w), 6))
    p = 1 / (1 + np.exp(-logit))
    return tr, w, h, f, p


def write_tif(path, tr, arrs, names):
    h, w = arrs[0].shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=len(arrs),
                       dtype="float32", crs=CRS, transform=tr, nodata=C.NODATA,
                       compress="deflate") as dst:
        for i, (a, n) in enumerate(zip(arrs, names), 1):
            dst.write(a.astype("float32"), i)
            dst.set_band_description(i, n)


def embed(fstack, p, year_shift):
    """Fake 64-D embeddings: a random projection of surface features + noise, unit-normalised."""
    keys = ["elev", "slope", "ndvi", "hand", "dist_river", "rain_mean", "lc"]
    X = np.stack([(fstack[k] - fstack[k].mean()) / (fstack[k].std() + 1e-9) for k in keys], -1)
    X = np.concatenate([X, (p - 0.5)[..., None] * 1.5], -1)   # weak info about wetness
    W = np.random.default_rng(7 + year_shift).normal(size=(X.shape[-1], 64))
    E = X @ W + rng.normal(scale=1.0, size=X.shape[:-1] + (64,))
    return E / np.linalg.norm(E, axis=-1, keepdims=True)


def main(force=False):
    if C.POINTS_CSV.exists() and not force:
        print("data/raw already has files; use --force to overwrite with synthetic data")
        return
    tr, w, h, f, p = synth_world()
    write_tif(C.VALLEY_TIF, tr, [f[k] for k in C.FEATURES], C.FEATURES)

    # Swabi polygon (rough box in the north-east of the valley)
    swabi_ll = [(72.15, 33.98), (72.80, 33.98), (72.80, 34.35), (72.15, 34.35)]
    xs, ys = to_utm.transform([q[0] for q in swabi_ll], [q[1] for q in swabi_ll])
    c0 = int((min(xs) - tr.c) / PIX); c1 = int((max(xs) - tr.c) / PIX)
    r0 = int((tr.f - max(ys)) / PIX); r1 = int((tr.f - min(ys)) / PIX)
    in_sw = np.zeros((h, w), bool); in_sw[r0:r1, c0:c1] = True

    # ---- points.csv
    rows = []
    for ev in (2022, 2025):
        E = embed(f, p, ev - 1)
        lab = rng.random((h, w)) < p * (0.9 if ev == 2022 else 0.5)
        for cls, n in ((1, 2500), (0, 5000)):
            rr, cc = np.where(lab == cls)
            k = rng.choice(len(rr), size=min(n, len(rr)), replace=False)
            for r, c in zip(rr[k], cc[k]):
                x, y = tr.c + (c + 0.5) * PIX, tr.f - (r + 0.5) * PIX
                lon, lat = to_ll.transform(x, y)
                d = {"event": ev, "label": cls, "longitude": lon, "latitude": lat,
                     "in_swabi": int(in_sw[r, c])}
                d.update({k2: f[k2][r, c] for k2 in C.FEATURES})
                d.update({e: E[r, c, i] for i, e in enumerate(C.EMBED)})
                rows.append(d)
    pts = pd.DataFrame(rows)
    pts.loc[rng.random(len(pts)) < 0.01, "ndvi"] = np.nan          # some missing values
    pts.to_csv(C.POINTS_CSV, index=False)

    # ---- swabi_stack.tif
    sl = (slice(r0, r1), slice(c0, c1))
    E = embed(f, p, 2024)
    pop = np.clip(np.exp(2 + 1.5 * smooth((h, w), 3)) * (f["slope"] < 10), 0, None)
    crop = (f["lc"] == 40).astype(float)
    built = (f["lc"] == 50).astype(float)
    arrs = [f[k][sl] for k in C.FEATURES] + [E[sl][..., i] for i in range(64)] + [pop[sl], crop[sl], built[sl]]
    sw_tr = rasterio.transform.from_origin(tr.c + c0 * PIX, tr.f - r0 * PIX, PIX, PIX)
    write_tif(C.SWABI_TIF, sw_tr, arrs, C.SWABI_BANDS)

    # ---- grid.geojson (1 km cells in WGS84, like GEE's GeoJSON export)
    feats = []
    cid = 0
    for x in np.arange(min(xs), max(xs), 1000):
        for y in np.arange(min(ys), max(ys), 1000):
            ring = [to_ll.transform(*q) for q in ((x, y), (x + 1000, y), (x + 1000, y + 1000), (x, y + 1000), (x, y))]
            feats.append({"type": "Feature", "properties": {"cell_id": f"c{cid}"},
                          "geometry": {"type": "Polygon", "coordinates": [ring]}})
            cid += 1
    C.GRID_GEOJSON.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))

    # ---- wapor_grid.csv (raw WaPOR integers: AETI x10, RET x10 mm/day)
    dates = []
    for y in range(2018, 2027):
        for m in range(1, 13):
            for d in (1, 11, 21):
                if (y, m) <= (2026, 11):
                    dates.append(pd.Timestamp(y, m, d))
    nd = len(dates)
    doy = np.array([dt.day_of_year for dt in dates])
    ret = 4.5 - 3 * np.cos(2 * np.pi * (doy - 15) / 365)
    rows = []
    for i in range(cid):
        irrigated = rng.random() < 0.55
        base = 0.65 if irrigated else 0.35
        rain = np.clip(rng.gamma(0.6, 12, nd) * (1 + np.sin(2 * np.pi * (doy - 120) / 365)), 0, None)
        re = np.zeros(nd); eps = 0
        for t in range(nd):
            eps = 0.7 * eps + rng.normal(0, 0.05)
            seas = 0.15 * np.sin(2 * np.pi * (doy[t] - 60) / 182)
            re[t] = np.clip(base + seas + 0.004 * rain[max(0, t - 1)] * (not irrigated) + eps, 0.05, 1.1)
        aeti = re * ret
        for t in range(nd):
            rows.append((f"c{i}", dates[t].strftime("%Y-%m-%d"), aeti[t] * 10, ret[t] * 10, rain[t]))
    pd.DataFrame(rows, columns=["cell_id", "start", "aeti", "ret", "rain"]).to_csv(C.WAPOR_CSV, index=False)

    # ---- flash_points.csv: points in steep north-east hills of "Swabi"
    rr, cc = np.where(in_sw & (f["slope"] > 2) & (p > np.quantile(p[in_sw], 0.6)))
    k = rng.choice(len(rr), size=min(200, len(rr)), replace=False)
    lon, lat = to_ll.transform(tr.c + (cc[k] + 0.5) * PIX, tr.f - (rr[k] + 0.5) * PIX)
    pd.DataFrame({"longitude": lon, "latitude": lat}).to_csv(C.FLASH_CSV, index=False)
    print(f"synthetic data written to {C.RAW} ({len(pts)} points, {cid} cells)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
