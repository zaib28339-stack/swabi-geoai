"""Agricultural water stress from FAO WaPOR v3 + LSTM forecast.

Relative evapotranspiration RE = AETI / RET per 1 km cell and dekad (cropland only).
  * climatology and standardised anomaly per cell and dekad-of-year (2018–2023)
  * irrigated vs rain-fed cells from pre-monsoon (May–June) RE
  * LSTM (RNN) forecast of RE 1–3 dekads ahead vs persistence, climatology
    and XGBoost-with-lags baselines on a temporal hold-out
Writes data/processed/water_cells.csv, app/data/water_ts.csv.gz, outputs/metrics_water.json

    python -m src.water [--epochs 15]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from xgboost import XGBRegressor

import config as C

L, H = 9, 3                         # input length (dekads), forecast horizon
TRAIN_END, VAL_END = "2023-12-31", "2024-12-31"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(C.SEED)


def load():
    w = pd.read_csv(C.WAPOR_CSV).dropna(subset=["aeti", "ret"])
    # WaPOR rasters store mm/day x 10 as integers; rescale if needed
    for c in ("aeti", "ret"):
        if w[c].median() > 15:
            w[c] = w[c] / 10.0
    w["start"] = pd.to_datetime(w["start"])
    w["re"] = (w["aeti"] / w["ret"].clip(lower=0.1)).clip(0, 1.5)
    w["dek"] = (w.start.dt.month - 1) * 3 + np.minimum((w.start.dt.day - 1) // 10, 2)
    w["rain"] = w["rain"].fillna(0)
    piv = w.pivot_table(index="start", columns="cell_id", values="re")
    keep = piv.columns[piv.notna().mean() > 0.8]
    w = w[w.cell_id.isin(keep)]
    return w.sort_values(["cell_id", "start"]).reset_index(drop=True)


def climatology(w):
    base = w[w.start <= TRAIN_END]
    cl = base.groupby(["cell_id", "dek"])["re"].agg(clim="mean", sd="std").reset_index()
    cl["sd"] = cl["sd"].fillna(cl["sd"].median()).clip(lower=0.02)
    w = w.merge(cl, on=["cell_id", "dek"], how="left")
    w["z"] = (w["re"] - w["clim"]) / w["sd"]
    return w


def irrigated_status(w):
    pre = w[(w.start.dt.month.isin([5, 6])) & (w.start <= TRAIN_END)].groupby("cell_id")["re"].mean()
    # Otsu-style split of the bimodal distribution of pre-monsoon RE
    v = np.sort(pre.dropna().values)
    best, thr = -1, np.median(v)
    for t in np.quantile(v, np.linspace(0.1, 0.9, 81)):
        a, b = v[v <= t], v[v > t]
        if len(a) and len(b):
            s = len(a) * len(b) * (a.mean() - b.mean()) ** 2
            if s > best:
                best, thr = s, t
    return (pre > thr).rename("irrigated"), float(thr), pre.rename("re_premonsoon")


def windows(w):
    """Build (X[n, L, F], Y[n, H], meta) samples per cell."""
    Xs, Ys, meta = [], [], []
    for cid, g in w.groupby("cell_id"):
        g = g.sort_values("start")
        re = g.re.interpolate(limit_direction="both").values
        rain = np.log1p(g.rain.values)
        ang = 2 * np.pi * g.dek.values / 36
        clim = g.clim.values
        F = np.stack([re, rain, np.sin(ang), np.cos(ang), clim], 1)
        for t in range(L, len(g) - H + 1):
            Xs.append(F[t - L:t]); Ys.append(re[t:t + H])
            meta.append((cid, g.start.values[t], re[t - 1], clim[t:t + H]))
    m = pd.DataFrame(meta, columns=["cell_id", "target_start", "last", "clim"])
    return np.array(Xs, dtype="float32"), np.array(Ys, dtype="float32"), m


class LSTM(nn.Module):
    def __init__(self, nf, hid=64):
        super().__init__()
        self.lstm = nn.LSTM(nf, hid, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hid, H)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(o[:, -1])


def train_lstm(Xtr, Ytr, Xva, Yva, epochs):
    mu, sd = Xtr.reshape(-1, Xtr.shape[2]).mean(0), Xtr.reshape(-1, Xtr.shape[2]).std(0) + 1e-6
    norm = lambda X: torch.tensor((X - mu) / sd)
    net = LSTM(Xtr.shape[2]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    loss_fn = nn.L1Loss()
    tr = torch.utils.data.TensorDataset(norm(Xtr), torch.tensor(Ytr))
    dl = torch.utils.data.DataLoader(tr, batch_size=512, shuffle=True)
    Xv, Yv = norm(Xva).to(dev), torch.tensor(Yva).to(dev)
    best, state, hist = 1e9, None, []
    for ep in range(epochs):
        net.train()
        for xb, yb in dl:
            opt.zero_grad(); l = loss_fn(net(xb.to(dev)), yb.to(dev)); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(Xv), Yv).item()
        hist.append(v)
        if v < best:
            best, state = v, {k: t.clone() for k, t in net.state_dict().items()}
        print(f"  epoch {ep + 1:2d}  val MAE {v:.4f}")
    net.load_state_dict(state)
    predict = lambda X: net.eval()(norm(X).to(dev)).detach().cpu().numpy()
    return predict, hist


def scores(Y, P):
    return {f"h{h + 1}": {"mae": round(float(np.abs(Y[:, h] - P[:, h]).mean()), 4),
                          "rmse": round(float(np.sqrt(((Y[:, h] - P[:, h]) ** 2).mean())), 4)} for h in range(H)}


def run(epochs=15):
    w = climatology(load())
    irr, thr, pre = irrigated_status(w)
    X, Y, m = windows(w)
    t = pd.to_datetime(m.target_start)
    tr, va, te = t <= TRAIN_END, (t > TRAIN_END) & (t <= VAL_END), t > VAL_END
    print(f"windows: train {tr.sum()}, val {va.sum()}, test {te.sum()}")

    clim_te = np.stack(m.clim[te].values)
    preds = {"persistence": np.repeat(m["last"][te].values[:, None], H, 1),
             "climatology": clim_te}
    xgb_p, xgb_models = [], []
    flat = lambda A: A.reshape(len(A), -1)
    for h in range(H):
        r = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, tree_method="hist",
                         n_jobs=-1, random_state=C.SEED)
        r.fit(flat(X[tr]), Y[tr][:, h])
        xgb_p.append(r.predict(flat(X[te]))); xgb_models.append(r)
    preds["xgboost_lags"] = np.stack(xgb_p, 1)
    lstm_fn, hist = train_lstm(X[tr], Y[tr], X[va], Y[va], epochs)
    preds["lstm"] = np.concatenate([lstm_fn(X[te][i:i + 4096]) for i in range(0, te.sum(), 4096)])

    res = {k: scores(Y[te], p) for k, p in preds.items()}
    mean_mae = {k: np.mean([v[h]["mae"] for h in v]) for k, v in res.items()}
    best = min(mean_mae, key=mean_mae.get)
    clim_mae = mean_mae["climatology"]
    skill = {k: round(1 - v / clim_mae, 3) for k, v in mean_mae.items()}
    print(pd.DataFrame({"mean_MAE": mean_mae, "skill_vs_climatology": skill}).round(4))
    print(f"best forecaster on test: {best}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist); ax[0].set_title("LSTM validation MAE"); ax[0].set_xlabel("epoch")
    for k in res:
        ax[1].plot([1, 2, 3], [res[k][f"h{h}"]["mae"] for h in (1, 2, 3)], "o-", label=k)
    ax[1].set_xticks([1, 2, 3]); ax[1].set_xlabel("lead time (dekads)"); ax[1].set_ylabel("MAE (relative ET)")
    ax[1].set_title("Forecast error on 2025–26 test period"); ax[1].legend()
    fig.tight_layout(); fig.savefig(C.OUT / "figures" / "water_forecast.png", dpi=130); plt.close(fig)

    # ---- current status and forecast for each cell (latest window)
    last = w.groupby("cell_id").tail(1).set_index("cell_id")
    Xl, cells = [], []
    for cid, g in w.groupby("cell_id"):
        g = g.sort_values("start").tail(L)
        if len(g) < L:
            continue
        ang = 2 * np.pi * g.dek.values / 36
        Xl.append(np.stack([g.re.interpolate(limit_direction="both").values, np.log1p(g.rain.values),
                            np.sin(ang), np.cos(ang), g.clim.values], 1)); cells.append(cid)
    Xl = np.array(Xl, dtype="float32")
    if best == "lstm":
        fc = lstm_fn(Xl)
    elif best == "xgboost_lags":
        fc = np.stack([r.predict(flat(Xl)) for r in xgb_models], 1)
    else:
        fc = None
    out = pd.DataFrame(index=cells)
    out["re_now"] = last.loc[cells, "re"].values
    out["z_now"] = last.loc[cells, "z"].values
    out["date_now"] = last.loc[cells, "start"].dt.strftime("%Y-%m-%d").values
    nxt = (last.loc[cells, "dek"].values + 1) % 36
    cl = w.groupby(["cell_id", "dek"])[["clim", "sd"]].first()
    clim_n = np.array([cl.loc[(c, d), "clim"] if (c, d) in cl.index else np.nan for c, d in zip(cells, nxt)])
    sd_n = np.array([cl.loc[(c, d), "sd"] if (c, d) in cl.index else np.nan for c, d in zip(cells, nxt)])
    if fc is not None:
        out["re_fcst_next"] = fc[:, 0]
    else:
        out["re_fcst_next"] = clim_n if best == "climatology" else out["re_now"].values
    out["z_fcst_next"] = (out["re_fcst_next"] - clim_n) / sd_n
    out = out.join(irr).join(pre)
    out.index.name = "cell_id"
    out.reset_index().to_csv(C.PROC / "water_cells.csv", index=False)
    w[["cell_id", "start", "re", "clim", "rain"]].assign(start=w.start.dt.strftime("%Y-%m-%d")).round(4) \
        .to_csv(C.APP_DATA / "water_ts.csv.gz", index=False)

    rep = {"n_cells": int(w.cell_id.nunique()), "period": [str(w.start.min().date()), str(w.start.max().date())],
           "irrigated_threshold_re": round(thr, 3), "share_irrigated": round(float(irr.mean()), 3),
           "test_scores": res, "mean_mae": {k: round(v, 4) for k, v in mean_mae.items()},
           "skill_vs_climatology": skill, "selected_forecaster": best,
           "split": {"train_end": TRAIN_END, "val_end": VAL_END}}
    (C.OUT / "metrics_water.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    run(ap.parse_args().epochs)
