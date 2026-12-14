"""TerraMind fine-tuning, part 1: patch dataset, splits and TerraTorch configs.

Task, same as the XGBoost model: from PRE-event inputs only, predict where the 2022 / 2025 floods went.
  inputs : Sentinel-2 L2A median of the pre-event window (12 bands), Sentinel-1 VV/VH median (dB) of the
           same window, Copernicus DEM; all at 10 m in 224 x 224 patches (2.24 km)
  label  : 10 m flood mask of the event, built as for the XGBoost samples (Sentinel-1 change detection,
           plus historical MODIS floods for 2022). Steep ground (>= 5 deg), permanent water and areas
           outside the valley are ignored (-1), matching the flood model's stated domain.

Splits use the same 10 km blocks and spatial folds as the tabular models (data/spatial_folds.csv); the blocks of
one fold are held out (--fold, 0..4; later folds reuse many patches because patches are named after their centre
point). --exp event fetches only what the event experiment needs (2022 training patches, 2025 evaluation points).
  space : train on both events, test at the sample points of the held-out blocks
  event : train on 2022 only, test at the 2025 sample points of the held-out blocks (unseen event and places)
No training or validation patch comes within 100 m of a held-out block, and no training patch reaches into a
validation block, so no scored pixel was ever trained on. (An evaluation patch near a block edge can still
show surrounding pre-event imagery from a training area as context, as the tabular neighbourhood features do.)

    python -m src.fm.terramind_data --root /content/tm --fold 0
    python -m src.fm.terramind_data --root /content/tm --fold 3 --exp event
    python -m src.fm.terramind_data --root /content/tm_smoke --n-patch 8 --n-eval 6 --batch-size 2 --epochs 1
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from src.data import load_points, spatial_folds

SIZE = 224                       # TerraMind input size (14 x 14 tokens of 16 px)
HALF = SIZE * 10 // 2            # 1,120 m
BUFFER = 100                     # m kept between training pixels and held-out blocks (scored window is 90 m)
MODS = ["S2L2A", "S1GRD", "DEM"]
BANDS = {"S2L2A": 12, "S1GRD": 2, "DEM": 1}
# TerraMind standardisation values (IBM/terramind configs/terramind_v1_*_sen1floods11.yaml)
MEANS = {"S2L2A": [1390.458, 1503.317, 1718.197, 1853.910, 2199.100, 2779.975, 2987.011, 3083.234, 3132.220,
                   3162.988, 2424.884, 1857.648], "S1GRD": [-12.599, -20.293], "DEM": [670.665]}
STDS = {"S2L2A": [2106.761, 2141.107, 2038.973, 2134.138, 2085.321, 1889.926, 1820.257, 1871.918, 1753.829,
                  1797.379, 1434.261, 1334.311], "S1GRD": [5.195, 5.890], "DEM": [951.272]}


# ---------------------------------------------------------------- splits (pure python, unit-tested)
def block_keys(lon, lat, lat0, km=C.BLOCK_KM):
    """Same block arithmetic as src.data.spatial_blocks, but returning stable 'bx_by' keys."""
    x = np.asarray(lon) * 111.32 * np.cos(np.radians(lat0))
    y = np.asarray(lat) * 110.57
    return [f"{a}_{b}" for a, b in zip(np.floor(x / km).astype(int), np.floor(y / km).astype(int))]


def folds(df):
    """Fold index per row: the project's fixed spatial folds (data/spatial_folds.csv), as in the tabular models."""
    return spatial_folds(df)


def patch_origin(x, y):
    """Top-left corner of the 224 px patch whose pixel (112, 112) contains (x, y), on the 10 m grid.
    The scored 90 m window is then pixels 108..116 in both directions, centred on the point (+/- 5 m)."""
    return (np.round((np.asarray(x) - HALF - 5) / 10) * 10,
            np.round((np.asarray(y) + HALF + 5) / 10) * 10)


CENTRE = slice(SIZE // 2 - 4, SIZE // 2 + 5)                       # pixels 108..116


def footprint_keys(x0, y0, lat0, buffer=BUFFER):
    """Block keys touched by a patch grown by `buffer` metres, sampled on a 5 x 5 grid (blocks are 10 km,
    patches 2.24 km, and the block grid is turned ~1.4 deg against UTM, so corners alone could miss one)."""
    from pyproj import Transformer
    inv = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    g = np.linspace(-buffer, SIZE * 10 + buffer, 5)
    xs, ys = np.meshgrid(x0 + g, y0 - g)
    lon, lat = inv.transform(xs.ravel(), ys.ravel())
    return set(block_keys(lon, lat, lat0))


def pick_val_blocks(P, val_share, seed, tries=200):
    """Validation blocks whose patches resemble the whole set: of `tries` seeded random draws, the one whose
    share of patches and share of flood-centred patches are closest to val_share and to the overall share."""
    blocks = np.array(sorted(P.bkey.unique()))
    k = max(1, int(round(val_share * len(blocks))))
    rng = np.random.default_rng(seed)
    target = P.centre_label.mean()
    best, best_cost = None, np.inf
    for _ in range(tries):
        vb = set(rng.choice(blocks, k, replace=False))
        v = P.bkey.isin(vb)
        if v.sum() == 0 or v.all():
            continue
        both = P.loc[v, "centre_label"].nunique() == 2                  # tiny smoke-test plans may lack one class
        cost = abs(P.loc[v, "centre_label"].mean() - target) + abs(v.mean() - val_share) + (0 if both else 10)
        if cost < best_cost:
            best, best_cost = vb, cost
    return best


def pid_of(point):
    """Patch name = its centre point (row of points.csv), so folds share patches."""
    return f"pt{int(point):05d}"


def plan(df, fold, n_patch, n_eval, val_share=0.15, seed=C.SEED):
    """Training/validation patch centres and evaluation points for one held-out fold.
    Candidate points are visited in one fixed random order for every fold, so the folds overlap as much
    as their exclusions allow and later folds download few new patches."""
    from src.fm.ee_tools import utm_xy
    lat0 = float(np.nanmean(df["latitude"]))
    df = df.assign(bkey=block_keys(df["longitude"], df["latitude"], lat0), fold=folds(df))
    test_keys = set(df.loc[df.fold == fold, "bkey"])
    df["x"], df["y"] = utm_xy(df["longitude"].values, df["latitude"].values)
    order = pd.Series(np.random.default_rng(seed).permutation(len(df)), index=df.index)   # fold-independent

    rows = []
    for ev in sorted(df["event"].unique()):
        cand = df[(df.event == ev) & (df.fold != fold)]
        for lab, n in ((1, n_patch // 2), (0, n_patch - n_patch // 2)):
            pool = cand[cand.label == lab].loc[lambda d: order[d.index].sort_values().index]
            kept = 0
            for i, r in pool.iterrows():
                x0, y0 = patch_origin(r.x, r.y)
                fk = footprint_keys(x0, y0, lat0)
                if fk & test_keys:
                    continue                                   # would touch a held-out block
                rows.append(dict(pid=pid_of(i), event=int(ev), centre_label=int(lab),
                                 point=int(i), x0=float(x0), y0=float(y0), bkey=r.bkey, fkeys=fk))
                kept += 1
                if kept == n:
                    break
    P = pd.DataFrame(rows)
    val_blocks = pick_val_blocks(P, val_share, seed + fold)
    P["split"] = np.where(P.bkey.isin(val_blocks), "val", "train")
    # a training patch may not reach into a validation block either (it would overlap validation pixels)
    P = P[(P.split == "val") | ~P.fkeys.map(lambda k: bool(k & val_blocks))].reset_index(drop=True)
    P["fkeys"] = P.fkeys.map(lambda k: " ".join(sorted(k)))

    te = df[df.fold == fold]
    E = pd.concat([g.sample(n=min(n_eval, len(g)), random_state=seed) for _, g in te.groupby("event")])
    x0, y0 = patch_origin(E.x.values, E.y.values)
    E = pd.DataFrame(dict(pid=[pid_of(i) for i in E.index], point=E.index, event=E.event.astype(int).values,
                          label=E.label.astype(int).values, x0=x0, y0=y0, bkey=E.bkey.values))
    return P, E, dict(fold=int(fold), lat0=lat0, test_blocks=len(test_keys), val_blocks=len(val_blocks))


def splits(P, E):
    """Split files and evaluation lists per experiment."""
    out = {}
    for exp, evs, test_ev in (("space", (2022, 2025), (2022, 2025)), ("event", (2022,), (2025,))):
        p = P[P.event.isin(evs)]
        out[exp] = dict(train=sorted(p[p.split == "train"].pid), val=sorted(p[p.split == "val"].pid),
                        eval=E[E.event.isin(test_ev)])
    return out


# ---------------------------------------------------------------- data writing
def write_patch(path_stem, arr, x0, y0):
    """arr (16, 224, 224): S2L2A 12, S1GRD 2, DEM 1, label 1 -> one GeoTIFF per modality + label."""
    import rasterio
    from rasterio.transform import from_origin
    tr = from_origin(x0, y0, 10, 10)
    parts = {"S2L2A": (arr[:12], "uint16"), "S1GRD": (arr[12:14], "float32"), "DEM": (arr[14:15], "float32"),
             "label": (arr[15:16], "int16")}
    for name, (a, dt) in parts.items():                   # label last: its file marks a complete patch
        if dt == "uint16":
            a = np.clip(np.round(np.nan_to_num(a)), 0, 65535)
        if dt == "int16":
            a = np.where(np.isfinite(a), np.round(a), -1)
        tmp = f"{path_stem}_{name}.part.tif"                 # renamed when complete, so a cut-off run leaves no half file
        with rasterio.open(tmp, "w", driver="GTiff", width=SIZE, height=SIZE, count=a.shape[0],
                           dtype=dt, crs="EPSG:32643", transform=tr, compress="deflate") as dst:
            dst.write(a.astype(dt))
        os.replace(tmp, f"{path_stem}_{name}.tif")


def tag(fold, exp):
    return f"f{fold}_{exp}"


def config(root, fold, exp, epochs, batch, backbone, lr):
    t = tag(fold, exp)
    d, sp, run = str(Path(root) / "data"), Path(root) / "splits", Path(root) / "runs" / t
    roots = {m: d for m in MODS}
    return {
        "seed_everything": C.SEED,
        "trainer": {"accelerator": "auto", "devices": 1, "precision": "16-mixed", "max_epochs": epochs,
                    "log_every_n_steps": 5, "default_root_dir": str(run),
                    "logger": {"class_path": "lightning.pytorch.loggers.CSVLogger", "init_args": {"save_dir": str(run), "name": "logs"}},
                    "callbacks": [
                        {"class_path": "lightning.pytorch.callbacks.EarlyStopping",
                         "init_args": {"monitor": "val/loss", "patience": 8}},
                        {"class_path": "lightning.pytorch.callbacks.ModelCheckpoint",
                         "init_args": {"dirpath": str(run / "ckpt"), "filename": "best", "monitor": "val/loss",
                                       "mode": "min", "save_top_k": 1,
                                       "enable_version_counter": False}}]},   # a re-run replaces best.ckpt
        "data": {"class_path": "terratorch.datamodules.GenericMultiModalDataModule", "init_args": {
            "task": "segmentation", "batch_size": batch, "num_workers": 2, "modalities": MODS,
            "rgb_modality": "S2L2A", "rgb_indices": [3, 2, 1],
            "train_data_root": roots, "val_data_root": roots, "test_data_root": roots,
            "train_label_data_root": d, "val_label_data_root": d, "test_label_data_root": d,
            "train_split": str(sp / f"{t}_train.txt"), "val_split": str(sp / f"{t}_val.txt"),
            "test_split": str(sp / f"{t}_val.txt"),
            "image_grep": {m: f"*_{m}.tif" for m in MODS}, "label_grep": "*_label.tif",
            "no_label_replace": -1, "no_data_replace": 0, "num_classes": 2,
            "means": MEANS, "stds": STDS,
            "train_transform": [{"class_path": "albumentations.D4"},
                                {"class_path": "albumentations.pytorch.transforms.ToTensorV2"}]}},
        "model": {"class_path": "terratorch.tasks.SemanticSegmentationTask", "init_args": {
            "model_factory": "EncoderDecoderFactory",
            "model_args": {"backbone": backbone, "backbone_pretrained": True, "backbone_modalities": MODS,
                           "backbone_merge_method": "mean",
                           "necks": [{"name": "SelectIndices", "indices": [2, 5, 8, 11]},
                                     {"name": "ReshapeTokensToImage", "remove_cls_token": False},
                                     {"name": "LearnedInterpolateToPyramidal"}],
                           "decoder": "UNetDecoder", "decoder_channels": [256, 128, 64, 32],
                           "head_dropout": 0.1, "num_classes": 2},
            "loss": "dice", "ignore_index": -1, "freeze_backbone": True, "freeze_decoder": False,
            "class_names": ["Dry", "Flood"]}},
        "optimizer": {"class_path": "torch.optim.AdamW", "init_args": {"lr": lr, "weight_decay": 0.05}},
        "lr_scheduler": {"class_path": "ReduceLROnPlateau", "init_args": {"monitor": "val/loss", "factor": 0.5, "patience": 4}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/tm")
    ap.add_argument("--fold", type=int, default=0, choices=range(C.N_FOLDS), help="held-out fold")
    ap.add_argument("--project", default="lulc-475005")
    ap.add_argument("--n-patch", type=int, default=450, help="training + validation patches per event")
    ap.add_argument("--n-eval", type=int, default=300, help="held-out sample points to score, per event")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--backbone", default="terramind_v1_small")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--exp", choices=["space", "event", "both"], default="both",
                    help="experiments to prepare; only their splits, configs and patches are written")
    ap.add_argument("--plan-only", action="store_true", help="write splits and configs, fetch nothing")
    a = ap.parse_args()
    exps = ("space", "event") if a.exp == "both" else (a.exp,)

    import yaml
    root = Path(a.root)
    for sub in ("data", "splits"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    df = load_points()
    P, E, meta = plan(df, a.fold, a.n_patch, a.n_eval)
    S = splits(P, E)
    P.to_csv(root / f"patches_f{a.fold}.csv", index=False)
    for exp in exps:
        s, t = S[exp], tag(a.fold, exp)
        (root / "splits" / f"{t}_train.txt").write_text("\n".join(s["train"]) + "\n")
        (root / "splits" / f"{t}_val.txt").write_text("\n".join(s["val"]) + "\n")
        s["eval"].to_csv(root / f"eval_{t}.csv", index=False)
        cfg = config(root, a.fold, exp, a.epochs, a.batch_size, a.backbone, a.lr)
        (root / f"{t}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    summary = dict(meta, patches=int(len(P)),
                   by_split={f"{e}_{s}": int(n) for (e, s), n in P.groupby(["event", "split"]).size().items()},
                   flood_centre_share={s: round(float(g.centre_label.mean()), 3) for s, g in P.groupby("split")},
                   eval_points={exp: int(len(s["eval"])) for exp, s in S.items()},
                   eval_flood_share={exp: round(float(s["eval"].label.mean()), 3) for exp, s in S.items()},
                   experiments=list(exps))
    (root / f"plan_f{a.fold}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if a.plan_only:
        return

    import ee
    from gee import export as X
    from src.fm import ee_tools as E_
    E_.init(a.project)
    valley, _ = X.boundaries()
    vg = valley.geometry()
    slope = E_.slope30(vg)
    imgs = {}
    for ev in (2022, 2025):
        pre, _ = X.EVENTS[ev]
        imgs[ev] = ee.Image.cat(E_.s2_l2a_composite(vg, *pre), E_.s1_composite(vg, *pre),
                                E_.dem30(vg).resample("bilinear").rename("DEM").toFloat(),
                                E_.label10(vg, ev, slope))

    used = P[P.pid.isin(set().union(*[set(S[e]["train"]) | set(S[e]["val"]) for e in exps]))]
    allp = pd.concat([used, *[S[e]["eval"] for e in exps]]).drop_duplicates("pid")
    jobs = [(root / "data" / r.pid, r.event, r.x0, r.y0) for r in allp.itertuples()]
    n_all = len(jobs)
    jobs = [j for j in jobs if not Path(f"{j[0]}_label.tif").exists()]       # earlier folds / resume

    def work(j):
        stem, ev, x0, y0 = j
        write_patch(stem, E_.fetch(imgs[ev], x0, y0, SIZE, SIZE), x0, y0)

    print(f"fold {a.fold}: {n_all} patches needed, {n_all - len(jobs)} already on disk, "
          f"fetching {len(jobs)} with {a.workers} parallel requests")
    with ThreadPoolExecutor(a.workers) as pool:
        for k, _ in enumerate(pool.map(work, jobs), 1):
            if k % 50 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}")
    import rasterio
    counts = np.zeros(3)
    for p in used.pid:
        with rasterio.open(root / "data" / f"{p}_label.tif") as r:
            counts += np.bincount(r.read(1).ravel().astype(int) + 1, minlength=3)[:3]
    ign, dry, fl = counts / counts.sum()
    print(f"fold {a.fold} ({', '.join(exps)}) training/validation pixels: flood {fl:.3f}, dry {dry:.3f}, ignored {ign:.3f}")


if __name__ == "__main__":
    main()
