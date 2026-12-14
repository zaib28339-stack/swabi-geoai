"""Prithvi cross-check: an independent optical flood map for the 2022 and 2025 events over Swabi.

For each event, the clearest Sentinel-2 day inside the same post-event window as the Sentinel-1 labels is
mapped with IBM/NASA's Prithvi-EO-2.0 model fine-tuned on Sen1Floods11 (no training here). Two checks:

  1. label check     : agreement between Prithvi water and the Sentinel-1 flood mask, 10 m pixels
  2. map validation  : how well the XGBoost susceptibility map ranks Prithvi-flooded 90 m cells

Comparisons use only pixels that are inside Swabi, clear (Cloud Score+), gentler than 5 degrees and not
seasonal or permanent water (the same exclusions as the Sentinel-1 labels).

Run in Colab with a GPU from the repository root:
    python -m src.fm.prithvi_check --susc /content/drive/MyDrive/swabi_sdss/susceptibility.tif
    python -m src.fm.prithvi_check --max-tiles 2 --events 2025          # smoke test (writes outputs/fm_smoke/ only)
"""
import argparse
import glob
import json
import os
import queue
import threading

import numpy as np

import config as C

REPO = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL-Sen1Floods11"
CELLS = 64                 # 90 m cells per tile side
SUB = 9                    # 10 m pixels per 90 m cell
TILE = CELLS * SUB         # 576 px = 5.76 km, divisible by 9 and by 16 (ViT patch size)
NODATA = C.NODATA


# ---------------------------------------------------------------- model
def _find_resize(transforms):
    for t in transforms or []:
        if isinstance(t, dict) and str(t.get("class_path", "")).endswith("Resize"):
            a = t.get("init_args", {})
            return int(a.get("height")), int(a.get("width"))
    return None


def load_prithvi(device):
    """Build the fine-tuned model from the Hugging Face repo's own config and checkpoint."""
    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from terratorch.datamodules.sen1floods11 import MEANS, STDS
    from terratorch.tasks import SemanticSegmentationTask
    from terratorch.utils import remove_unexpected_prefix

    d = snapshot_download(REPO)
    cfg_path = next(p for p in sorted(glob.glob(f"{d}/**/*.yaml", recursive=True))
                    if "model:" in open(p).read())
    ckpt = sorted(glob.glob(f"{d}/**/*.pt", recursive=True) + glob.glob(f"{d}/**/*.ckpt", recursive=True))[0]
    cfg = yaml.safe_load(open(cfg_path))
    margs = dict(cfg["model"]["init_args"])
    margs["model_args"] = dict(margs["model_args"], backbone_pretrained=False)
    task = SemanticSegmentationTask(**margs)
    try:
        w = torch.load(ckpt, map_location="cpu", weights_only=True)
    except Exception:
        w = torch.load(ckpt, map_location="cpu", weights_only=False)
    w = w.get("state_dict", w)
    w = remove_unexpected_prefix(w)
    w = {(k[6:] if k.startswith("model.") else k): v for k, v in w.items()}
    res = task.model.load_state_dict(w, strict=False)
    n_model = len(task.model.state_dict())
    if len(res.missing_keys) > 0.02 * n_model:
        raise RuntimeError(f"checkpoint does not match the model: {len(res.missing_keys)} of {n_model} weights missing")
    task = task.eval().to(device)

    data = cfg.get("data", {}).get("init_args", {})
    bands = data.get("bands") or margs["model_args"].get("backbone_bands")
    from src.fm.ee_tools import BAND_NAME, L1C
    idx = [L1C.index(BAND_NAME[b]) for b in bands]
    resize = _find_resize(data.get("test_transform")) or _find_resize(data.get("val_transform"))
    info = dict(repo=REPO, config=os.path.basename(cfg_path), checkpoint=os.path.basename(ckpt), bands=bands,
                constant_scale=float(data.get("constant_scale", 1e-4)), resize=resize,
                missing_weights=len(res.missing_keys), unexpected_weights=len(res.unexpected_keys))
    mean = np.array([MEANS[b] for b in bands], "float32")[:, None, None]
    std = np.array([STDS[b] for b in bands], "float32")[:, None, None]
    print("Prithvi loaded:", info)
    return task, idx, mean, std, info


def model_size(n, resize):
    """Input size: native, or rescaled like training (Sen1Floods11 512 px tiles resized to `resize`),
    rounded to the ViT patch size of 16."""
    if not resize:
        return n
    return int(round(n * resize[0] / 512 / 16) * 16)


def predict_water(task, l1c, idx, mean, std, scale, resize, device):
    """Probability of water for one tile of 13-band L1C digital numbers (13, H, W)."""
    import torch
    import torch.nn.functional as F
    x = (l1c[idx] * scale - mean) / std
    t = torch.from_numpy(np.ascontiguousarray(x[None])).float().to(device)
    h, w = t.shape[-2:]
    m = model_size(h, resize)
    if m != h:
        t = F.interpolate(t, size=(m, m), mode="bilinear", align_corners=False)
    with torch.no_grad(), torch.autocast("cuda", enabled=(device == "cuda")):
        logits = task(t).output.float()
    if logits.shape[-1] != w:
        logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
    return torch.softmax(logits, 1)[0, 1].cpu().numpy()


# ---------------------------------------------------------------- aggregation (pure numpy, unit-tested)
def to_cells(mask, valid):
    """10 m boolean arrays (H, W) -> per 90 m cell (fraction of valid pixels that are True, valid count)."""
    h, w = mask.shape[0] // SUB, mask.shape[1] // SUB
    m = (mask & valid)[:h * SUB, :w * SUB].reshape(h, SUB, w, SUB).sum((1, 3))
    v = valid[:h * SUB, :w * SUB].reshape(h, SUB, w, SUB).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v > 0, m / np.maximum(v, 1), np.nan), v


def cell_labels(frac, nvalid, min_valid=41, flood_thr=0.3):
    """90 m labels as in gee/export.py: 1 if >= 30 % flooded, 0 if no flooded pixel within 2 cells,
    NaN otherwise (edge cells, or fewer than half the pixels valid)."""
    from scipy.ndimage import maximum_filter
    ok = nvalid >= min_valid
    f = np.where(ok, frac, np.nan)
    near = maximum_filter(np.nan_to_num(f, nan=0) > 0, size=5)
    lab = np.full(f.shape, np.nan)
    lab[ok & (f >= flood_thr)] = 1
    lab[ok & ~near] = 0
    return lab


def score_map(score, lab, ref):
    """ROC/PR of a 90 m score map against 90 m labels; percentile of flooded cells among `ref` cells."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    k = np.isfinite(lab) & np.isfinite(score)
    y, s = lab[k].astype(int), score[k]
    out = dict(n_flood=int(y.sum()), n_dry=int((y == 0).sum()))
    if y.sum() == 0 or (y == 0).sum() == 0:
        return out
    srt = np.sort(ref[np.isfinite(ref)])
    pct = np.searchsorted(srt, s[y == 1]) / len(srt) * 100
    out.update(roc_auc=round(float(roc_auc_score(y, s)), 3), pr_auc=round(float(average_precision_score(y, s)), 3),
               base_rate=round(float(y.mean()), 3), median_percentile=round(float(np.median(pct)), 1),
               share_in_top20pct=round(float((pct >= 80).mean()), 3))
    return out


def pixel_agreement(tp, fp, fn, tn):
    tot = tp + fp + fn + tn
    return dict(pixels=int(tot), s1_flood_share=round((tp + fn) / max(1, tot), 4),
                prithvi_flood_share=round((tp + fp) / max(1, tot), 4),
                iou=round(tp / max(1, tp + fp + fn), 3),
                s1_flood_found_by_prithvi=round(tp / max(1, tp + fn), 3),
                prithvi_flood_confirmed_by_s1=round(tp / max(1, tp + fp), 3))


# ---------------------------------------------------------------- driver
def tiles_for(score):
    """Tile origins (row, col in 90 m cells) covering finite cells, most data first."""
    h, w = score.shape
    t = [(r, c, int(np.isfinite(score[r:r + CELLS, c:c + CELLS]).sum()))
         for r in range(0, h, CELLS) for c in range(0, w, CELLS)]
    return [(r, c) for r, c, n in sorted(t, key=lambda x: -x[2]) if n > 0]


def run_event(event, score, tr, ahp, task, idx, mean, std, info, device, max_tiles, out_dir):
    import ee
    from src.fm import ee_tools as E
    from gee import export as X

    valley, swabi = X.boundaries()
    vg, sg = valley.geometry(), swabi.geometry()
    slope = E.slope30(vg)
    pre, post = X.EVENTS[event]
    inside = ee.Image(1).clip(sg).unmask(0)
    plains = inside.And(slope.lt(5)).And(E.seasonal_water().Not())
    days = E.best_days(sg, post[0], post[1], plains)
    print(f"{event}: Sentinel-2 days in {post[0]}..{post[1]} by clear share of the Swabi plains: {days}")
    if not days or days[0][1] < 0.05:
        return dict(skipped=f"no Sentinel-2 day with at least 5 % clear plains in {post}", candidates=days)
    day, share = days[0]
    l1c_img, clear = E.s2_l1c_day(sg, day)
    s1 = X.s1_flood(vg, pre, post, slope).rename("s1flood").toFloat()
    aux = ee.Image.cat(s1, slope.rename("slope").toFloat(), E.seasonal_water().rename("seas").toFloat(),
                       inside.rename("inside").toFloat(), clear)

    H, W = score.shape
    P = np.full((H, W), np.nan, "float32"); S1 = np.full((H, W), np.nan, "float32"); V = np.zeros((H, W), "int16")
    conf = np.zeros(4, "int64")                    # tp, fp, fn, tn
    todo = tiles_for(score)[:max_tiles] if max_tiles else tiles_for(score)
    q = queue.Queue(maxsize=4)

    def producer():
        for r, c in todo:
            x0, y0 = tr.c + c * tr.a, tr.f + r * tr.e
            q.put((r, c, E.fetch(l1c_img, x0, y0, TILE, TILE), E.fetch(aux, x0, y0, TILE, TILE)))
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    n = 0
    while (item := q.get()) is not None:
        r, c, l1c, ax = item
        s1f, slp, seas, ins, cs = ax
        valid = (ins > 0) & (cs >= E.CLEAR) & (slp < 5) & (seas == 0) & (l1c[1] > 0)
        water = predict_water(task, l1c, idx, mean, std, info["constant_scale"], info["resize"], device) >= 0.5
        s1b = s1f > 0.5
        conf += [int((water & s1b & valid).sum()), int((water & ~s1b & valid).sum()),
                 int((~water & s1b & valid).sum()), int((~water & ~s1b & valid).sum())]
        pf, nv = to_cells(water, valid)
        sf, _ = to_cells(s1b, valid)
        hh, ww = min(CELLS, H - r), min(CELLS, W - c)
        P[r:r + hh, c:c + ww], S1[r:r + hh, c:c + ww] = pf[:hh, :ww], sf[:hh, :ww]
        V[r:r + hh, c:c + ww] = nv[:hh, :ww]
        n += 1
        print(f"  tile {n}/{len(todo)}  clear plains pixels {int(valid.sum()):,}")

    lab_p, lab_s = cell_labels(P, V), cell_labels(S1, V)
    res = dict(sentinel2_day=day, clear_share_of_plains=share, candidates=days, tiles=n,
               pixel_agreement=pixel_agreement(*conf),
               cells_flooded_prithvi=int(np.nansum(lab_p == 1)), cells_flooded_s1=int(np.nansum(lab_s == 1)),
               s1_flood_cells_also_prithvi=round(float(np.nanmean(lab_p[lab_s == 1] == 1)), 3) if (lab_s == 1).any() else None,
               susceptibility_vs_prithvi=score_map(score, lab_p, score),
               susceptibility_vs_s1_same_clear_cells=score_map(score, lab_s, score))
    if ahp is not None:
        res["ahp_vs_prithvi"] = score_map(ahp, lab_p, ahp)
    np.savez_compressed(out_dir / f"prithvi_{event}.npz", prithvi_frac=P, s1_frac=S1, valid=V, transform=np.array(tr)[:6])
    return res


def figure(events, out_png, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("w", ["#f2f2f2", "#9dc8f7", "#2370cd", "#0e3d7e"])
    ev = [e for e in events if (out_dir / f"prithvi_{e}.npz").exists()]
    if not ev:
        return
    fig, axs = plt.subplots(len(ev), 2, figsize=(9, 4.3 * len(ev)), dpi=180, squeeze=False)
    for i, e in enumerate(ev):
        z = np.load(out_dir / f"prithvi_{e}.npz")
        for j, (k, t) in enumerate((("s1_frac", "Sentinel-1 flood labels"), ("prithvi_frac", "Prithvi-EO-2.0 (Sentinel-2)"))):
            a = np.where(z["valid"] >= 41, z[k], np.nan)
            axs[i, j].imshow(a, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            axs[i, j].set_title(f"{e}: {t}", fontsize=9); axs[i, j].set_axis_off()
    fig.text(0.5, 0.01, "Flooded share of each 90 m cell (light grey = assessed, no flood; white = not assessed: "
                        "cloudy, steep, permanent or seasonal water, or outside Swabi)",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out_png); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="lulc-475005")
    ap.add_argument("--events", type=int, nargs="+", default=[2022, 2025])
    ap.add_argument("--susc", default=str(C.OUT / "maps" / "susceptibility.tif"))
    ap.add_argument("--ahp", default=str(C.OUT / "maps" / "ahp.tif"))
    ap.add_argument("--max-tiles", type=int, default=0)
    a = ap.parse_args()

    import rasterio
    import torch
    from src.fm import ee_tools as E
    E.init(a.project)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU; Prithvi will be slow (Runtime > Change runtime type > T4 GPU)")
    with rasterio.open(a.susc) as r:
        score, tr, epsg, nod = r.read(1).astype("float32"), r.transform, r.crs.to_epsg(), r.nodata
    score[(score == NODATA) | ~np.isfinite(score)] = np.nan
    if nod is not None:
        score[score == nod] = np.nan
    assert abs(tr.a - 90) < 1e-6 and epsg == 32643, \
        f"susceptibility.tif must be the 90 m EPSG:32643 map from src.predict_map (got {tr.a} m, EPSG:{epsg})"
    ahp = None
    if os.path.exists(a.ahp):
        with rasterio.open(a.ahp) as r:
            ahp = r.read(1).astype("float32"); ahp[(ahp == NODATA) | (ahp < -1e30)] = np.nan
    task, idx, mean, std, info = load_prithvi(device)
    base = C.OUT / "fm_smoke" if a.max_tiles else C.OUT           # a smoke test never touches the real results
    out_dir = base if a.max_tiles else C.OUT / "fm"
    out_dir.mkdir(parents=True, exist_ok=True); (base / "figures").mkdir(parents=True, exist_ok=True)
    rep = dict(model=info, note="Prithvi detects surface water on one clear Sentinel-2 day in the post-event window; "
                                "Sentinel-1 labels use a median of the whole window. Neither is ground truth.",
               smoke_test=bool(a.max_tiles), events={})
    for e in a.events:
        rep["events"][str(e)] = run_event(e, score, tr, ahp, task, idx, mean, std, info, device, a.max_tiles, out_dir)
        print(json.dumps(rep["events"][str(e)], indent=1))
    name = "metrics_prithvi_smoke.json" if a.max_tiles else "metrics_prithvi.json"
    (base / name).write_text(json.dumps(rep, indent=2))
    figure(a.events, base / "figures" / "prithvi_check.png", out_dir)
    print("saved", base / name)


if __name__ == "__main__":
    main()
