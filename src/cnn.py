"""Patch-based CNN for flood susceptibility.

Question: does the surrounding terrain (a 15 x 15 window = 1.35 km at 90 m)
improve prediction over single-pixel models? Same spatial block CV as the
tabular models. Aspect bands are dropped so that flip/rotation augmentation
is physically valid.

    python -m src.cnn [--epochs 20] [--patch 15]
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pyproj import Transformer
from sklearn.model_selection import GroupKFold

import config as C
from src.data import load_points, read_stack
from src.train_tabular import metrics

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(C.SEED); np.random.seed(C.SEED)
CNN_BANDS = [b for b in C.FEATURES if b not in ("aspect_sin", "aspect_cos", "lc")]


def prepare(patch):
    arr, prof = read_stack(C.VALLEY_TIF)
    idx = [C.VALLEY_BANDS.index(b) for b in CNN_BANDS]
    lc = arr[C.VALLEY_BANDS.index("lc")]
    x = arr[idx]
    for i in range(len(x)):                                # impute + standardise per band
        b = x[i]; med = np.nanmedian(b); b[np.isnan(b)] = med
        x[i] = (b - b.mean()) / (b.std() + 1e-6)
    onehot = np.stack([(lc == k).astype("float32") for k in C.WORLDCOVER_CLASSES])
    x = np.concatenate([x, onehot]).astype("float32")
    r = patch // 2
    x = np.pad(x, ((0, 0), (r, r), (r, r)), mode="reflect")

    df = load_points()
    tf = Transformer.from_crs("EPSG:4326", prof["crs"], always_xy=True)
    px, py = tf.transform(df.longitude.values, df.latitude.values)
    import rasterio
    rows, cols = rasterio.transform.rowcol(prof["transform"], px, py)
    rows, cols = np.array(rows), np.array(cols)
    ok = (rows >= 0) & (rows < arr.shape[1]) & (cols >= 0) & (cols < arr.shape[2])
    df, rows, cols = df[ok].reset_index(drop=True), rows[ok], cols[ok]
    P = np.stack([x[:, rr:rr + patch, cc:cc + patch] for rr, cc in zip(rows, cols)])
    return P, df


class Net(nn.Module):
    def __init__(self, cin):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(blk(cin, 32), blk(32, 32), nn.MaxPool2d(2), blk(32, 64), blk(64, 64),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        return self.f(x).squeeze(1)


def augment(x):
    k = np.random.randint(4)
    x = torch.rot90(x, k, (2, 3))
    return torch.flip(x, (3,)) if np.random.rand() < 0.5 else x


def fit_predict(Ptr, ytr, Pva, yva, Pte, epochs, pos_w):
    net = Net(Ptr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, device=dev))
    ds = torch.utils.data.TensorDataset(torch.tensor(Ptr), torch.tensor(ytr, dtype=torch.float32))
    dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)
    pred = lambda P: torch.cat([torch.sigmoid(net(torch.tensor(P[i:i + 1024]).to(dev))).detach().cpu()
                                for i in range(0, len(P), 1024)]).numpy()
    best, state, hist = 1e9, None, []
    for ep in range(epochs):
        net.train()
        for xb, yb in dl:
            opt.zero_grad(); l = lossf(net(augment(xb.to(dev))), yb.to(dev)); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = pred(Pva)
        vl = float(nn.functional.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6),
                                                      torch.tensor(yva, dtype=torch.float32)))
        hist.append(vl)
        if vl < best:
            best, state = vl, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return pred(Pte), hist


def run(epochs=20, patch=15):
    t0 = time.time()
    P, df = prepare(patch)
    y, g = df.label.values, df.block.values
    print(f"{len(P)} patches of {P.shape[1]}x{patch}x{patch} on {dev}")
    rows, hists = [], []
    for k, (tr, te) in enumerate(GroupKFold(C.N_FOLDS).split(P, y, g)):
        gb = np.unique(g[tr]); vb = np.random.default_rng(k).choice(gb, max(1, len(gb) // 8), replace=False)
        va = tr[np.isin(g[tr], vb)]; tr2 = tr[~np.isin(g[tr], vb)]
        pw = (y[tr2] == 0).sum() / max(1, (y[tr2] == 1).sum())
        p, h = fit_predict(P[tr2], y[tr2], P[va], y[va], P[te], epochs, pw)
        hists.append(h)
        rows.append(dict(fold=k, **metrics(y[te], p)))
        print(f"fold {k}: ROC-AUC {rows[-1]['roc_auc']:.3f} PR-AUC {rows[-1]['pr_auc']:.3f} ({time.time()-t0:.0f}s)")
    r = pd.DataFrame(rows)
    rep = {"patch_size": patch, "pixel_m": C.SCALE_M, "bands": CNN_BANDS + ["lc one-hot"],
           "n_patches": int(len(P)), "device": str(dev), "epochs": epochs,
           "mean": r.drop(columns="fold").mean().round(4).to_dict(),
           "std": r.drop(columns="fold").std().round(4).to_dict(), "folds": rows}
    (C.OUT / "metrics_cnn.json").write_text(json.dumps(rep, indent=2))
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, h in enumerate(hists):
        ax.plot(h, label=f"fold {i}")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation log-loss"); ax.set_title("Patch CNN training"); ax.legend()
    fig.tight_layout(); fig.savefig(C.OUT / "figures" / "cnn_training.png", dpi=130); plt.close(fig)
    print("CNN spatial-CV mean:", rep["mean"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patch", type=int, default=15)
    a = ap.parse_args()
    run(a.epochs, a.patch)
