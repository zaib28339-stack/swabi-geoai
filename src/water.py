"""Agricultural water stress from FAO WaPOR v3 + LSTM forecast.

Relative evapotranspiration RE = AETI / RET per 1 km cell and dekad (cropland only).
  * climatology and standardised anomaly per cell and dekad-of-year (2018–2023)
  * irrigated vs rain-fed cells from pre-monsoon (May–June) RE
  * LSTM (RNN) forecast of RE 1–3 dekads ahead vs persistence, climatology
    and XGBoost-with-lags baselines on a temporal hold-out
Windows use consecutive dekads only (no gap bridging); train/validation/test are purged at the
split dates; the forecaster is chosen on 2024 validation, and the 2025-26 test is reported once.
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
NO_RAIN = [0, 2, 3, 4]              # feature columns without rainfall (relative ET, season, climatology)
USES_RAIN = {"persistence": False, "climatology": False, "xgboost_lags": True,
             "xgboost_no_rain": False, "lstm": True}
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
    w["rain"], missing_from = mark_missing_rain(w)
    piv = w.pivot_table(index="start", columns="cell_id", values="re")
    keep = piv.columns[piv.notna().mean() > 0.8]
    w = w[w.cell_id.isin(keep)].sort_values(["cell_id", "start"]).reset_index(drop=True)
    return w, missing_from


def mark_missing_rain(w):
    """CHIRPS daily reaches Earth Engine months after the fact, and summing an empty collection gives 0.
    The last dekads of an export can therefore show zero rain in every cell although no rain data exist yet.
    A trailing run of district-wide zero-rain dekads longer than any earlier such run is set to missing."""
    rain = w["rain"].astype(float).copy()
    tot = w.groupby("start")["rain"].apply(lambda r: r.fillna(0).abs().sum()).sort_index()
    dry = (tot == 0).values
    n_trail = 0
    for v in dry[::-1]:
        if not v:
            break
        n_trail += 1
    longest, cur = 0, 0
    for v in dry[:len(dry) - n_trail]:
        cur = cur + 1 if v else 0
        longest = max(longest, cur)
    missing_from = None
    if n_trail > longest:
        missing_from = tot.index[len(dry) - n_trail]
        rain[w["start"] >= missing_from] = np.nan
        print(f"rain: {n_trail} trailing dekads from {missing_from.date()} have zero rain in every cell (longest earlier "
              f"run: {longest}); treated as not yet published, not as drought")
    return rain, missing_from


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


def dekad_index(g):
    """Running dekad number (36 per year), so consecutive dekads differ by exactly 1."""
    return g.start.dt.year.values * 36 + g.dek.values


def windows(w):
    """Build (X[n, L, F], Y[n, H], meta, stats) samples per cell.

    Only windows made of L + H consecutive dekads are used. WaPOR gaps are never bridged, so
    "1-3 dekads ahead" is literal and every input and target is an observed value.
    """
    Xs, Ys, meta = [], [], []
    n_total = n_gap = n_norain = 0
    for cid, g in w.groupby("cell_id"):
        g = g.sort_values("start")
        re = g.re.values
        rain = np.log1p(g.rain.values)
        ang = 2 * np.pi * g.dek.values / 36
        clim = pd.Series(g.clim.values)
        clim = clim.fillna(clim.mean()).values
        k = dekad_index(g)
        starts = g.start.values
        F = np.stack([re, rain, np.sin(ang), np.cos(ang), clim], 1)
        for t in range(L, len(g) - H + 1):
            n_total += 1
            if k[t + H - 1] - k[t - L] != L + H - 1:          # a dekad is missing inside the window
                n_gap += 1
                continue
            if np.isnan(rain[t - L:t]).any():                  # rainfall not (yet) available for an input dekad
                n_norain += 1
                continue
            Xs.append(F[t - L:t]); Ys.append(re[t:t + H])
            meta.append((cid, starts[t], starts[t + H - 1], re[t - 1], clim[t:t + H]))
    m = pd.DataFrame(meta, columns=["cell_id", "target_start", "target_end", "last", "clim"])
    stats = {"windows_possible": n_total, "windows_dropped_for_gaps": n_gap,
             "share_dropped_for_gaps": round(n_gap / max(1, n_total), 4),
             "windows_dropped_for_missing_rain": n_norain}
    return np.array(Xs, dtype="float32"), np.array(Ys, dtype="float32"), m, stats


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
    w, rain_missing_from = load()
    w = climatology(w)
    irr, thr, pre = irrigated_status(w)
    X, Y, m, wstats = windows(w)
    ts, tend = pd.to_datetime(m.target_start), pd.to_datetime(m.target_end)
    # purged splits: no training or validation target may fall after the end of its period
    tr = tend <= TRAIN_END
    va = (ts > TRAIN_END) & (tend <= VAL_END)
    te = ts > VAL_END
    purged = int(((ts <= TRAIN_END) & ~tr).sum() + ((ts > TRAIN_END) & (ts <= VAL_END) & ~va).sum())
    print(f"windows: train {tr.sum()}, val {va.sum()}, test {te.sum()} | purged at split dates {purged} | "
          f"dropped for gaps {wstats['windows_dropped_for_gaps']} of {wstats['windows_possible']} "
          f"({wstats['share_dropped_for_gaps']:.1%})")

    flat = lambda A: A.reshape(len(A), -1)
    xgb_models = []
    for h in range(H):
        r = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, tree_method="hist",
                         n_jobs=-1, random_state=C.SEED)
        r.fit(flat(X[tr]), Y[tr][:, h])
        xgb_models.append(r)
    xgb_nr = []                                               # same model without rainfall inputs
    for h in range(H):
        r = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, tree_method="hist",
                         n_jobs=-1, random_state=C.SEED)
        r.fit(flat(X[tr][:, :, NO_RAIN]), Y[tr][:, h])
        xgb_nr.append(r)
    lstm_fn, hist = train_lstm(X[tr], Y[tr], X[va], Y[va], epochs)

    def predict_all(mask):
        Xm = X[mask]
        return {"persistence": np.repeat(m["last"][mask].values[:, None], H, 1),
                "climatology": np.stack(m.clim[mask].values),
                "xgboost_lags": np.stack([r.predict(flat(Xm)) for r in xgb_models], 1),
                "xgboost_no_rain": np.stack([r.predict(flat(Xm[:, :, NO_RAIN])) for r in xgb_nr], 1),
                "lstm": np.concatenate([lstm_fn(Xm[i:i + 4096]) for i in range(0, len(Xm), 4096)])}

    def summarise(mask):
        P = predict_all(mask)
        res = {k: scores(Y[mask], p) for k, p in P.items()}
        mm = {k: float(np.mean([v[h]["mae"] for h in v])) for k, v in res.items()}
        return P, res, mm

    _, res_va, mae_va = summarise(va)
    preds, res, mean_mae = summarise(te)
    best = min(mae_va, key=mae_va.get)                       # chosen on validation, not on test
    skill = {k: round(1 - v / mean_mae["climatology"], 3) for k, v in mean_mae.items()}
    skill_va = {k: round(1 - v / mae_va["climatology"], 3) for k, v in mae_va.items()}
    print(pd.DataFrame({"val_MAE": mae_va, "val_skill": skill_va,
                        "test_MAE": mean_mae, "test_skill": skill}).round(4))
    best_nr = min((k for k in mae_va if not USES_RAIN[k]), key=mae_va.get)
    print(f"forecaster selected on validation (2024): {best}; best without rainfall: {best_nr}")

    # 95 % intervals from a cell bootstrap (cells resampled with replacement)
    cells_te = m.cell_id[te].values
    pc = {k: pd.Series(np.abs(Y[te] - p).mean(1)).groupby(cells_te).mean() for k, p in preds.items()}
    rng = np.random.default_rng(C.SEED)
    n = len(pc["climatology"])
    boots = []
    for _ in range(500):
        pick = rng.integers(0, n, n)
        mp = {k: v.values[pick].mean() for k, v in pc.items()}
        b = {f"skill_{k}": 1 - mp[k] / mp["climatology"] for k in mp if k != "climatology"}
        b["mae_xgboost_minus_lstm"] = mp["xgboost_lags"] - mp["lstm"]
        boots.append(b)
    ci = {k: [round(float(np.percentile([b[k] for b in boots], 2.5)), 4),
              round(float(np.percentile([b[k] for b in boots], 97.5)), 4)] for k in boots[0]}
    print("95% cell-bootstrap intervals:", json.dumps(ci))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist); ax[0].set_title("LSTM validation MAE"); ax[0].set_xlabel("epoch")
    for k in res:
        ax[1].plot([1, 2, 3], [res[k][f"h{h}"]["mae"] for h in (1, 2, 3)], "o-", label=k)
    ax[1].set_xticks([1, 2, 3]); ax[1].set_xlabel("lead time (dekads)"); ax[1].set_ylabel("MAE (relative ET)")
    ax[1].set_title("Forecast error, 2025–26 test period (gap-free windows)"); ax[1].legend()
    fig.tight_layout(); fig.savefig(C.OUT / "figures" / "water_forecast.png", dpi=130); plt.close(fig)

    # ---- current status and forecast for each cell
    last = w.groupby("cell_id").tail(1).set_index("cell_id")
    gmax = w.start.max()
    Xl, cells_q = [], []
    for cid, g in w.groupby("cell_id"):
        g = g.sort_values("start").tail(L)
        if len(g) < L:
            continue
        k = dekad_index(g)
        if k[-1] - k[0] != L - 1 or g.start.iloc[-1] != gmax:    # 9 consecutive dekads up to the latest date
            continue
        ang = 2 * np.pi * g.dek.values / 36
        c = pd.Series(g.clim.values)
        Xl.append(np.stack([g.re.values, np.log1p(g.rain.values), np.sin(ang), np.cos(ang),
                            c.fillna(c.mean()).values], 1)); cells_q.append(cid)
    Xl = np.array(Xl, dtype="float32")
    cells = list(last.index)
    print(f"cells with a current, gap-free input window: {len(cells_q)} of {len(cells)}")
    out = pd.DataFrame(index=cells)
    out["re_now"] = last.loc[cells, "re"].values
    out["z_now"] = last.loc[cells, "z"].values
    out["date_now"] = last.loc[cells, "start"].dt.strftime("%Y-%m-%d").values
    nxt = (last.loc[cells, "dek"].values + 1) % 36
    cl = w.groupby(["cell_id", "dek"])[["clim", "sd"]].first()
    clim_n = np.array([cl.loc[(c, d), "clim"] if (c, d) in cl.index else np.nan for c, d in zip(cells, nxt)])
    sd_n = np.array([cl.loc[(c, d), "sd"] if (c, d) in cl.index else np.nan for c, d in zip(cells, nxt)])
    # default: climatology (the reference forecast); replaced by the selected model where its inputs exist,
    # otherwise by the best model that needs no rainfall (CHIRPS arrives months late)
    f1 = pd.Series(clim_n, index=cells)
    source = pd.Series("climatology", index=cells)

    def forecast(name, Xq):
        if name == "lstm":
            return lstm_fn(Xq)
        if name == "xgboost_lags":
            return np.stack([r.predict(flat(Xq)) for r in xgb_models], 1)
        if name == "xgboost_no_rain":
            return np.stack([r.predict(flat(Xq[:, :, NO_RAIN])) for r in xgb_nr], 1)
        return Xq[:, -1:, 0].repeat(H, 1)                    # persistence

    if len(cells_q):
        cq = np.array(cells_q)
        rain_ok = ~np.isnan(Xl[:, :, 1]).any(1)
        use_best = rain_ok if USES_RAIN[best] else np.ones(len(cq), bool)
        for name, mask in ((best, use_best), (best_nr, ~use_best)):
            if mask.any() and name != "climatology":
                f1.loc[cq[mask]] = forecast(name, Xl[mask])[:, 0]
                source.loc[cq[mask]] = name
    print("current forecast by:", source.value_counts().to_dict())
    out["re_fcst_next"] = f1.values
    out["fcst_source"] = source.values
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
           "selected_on": "validation (2024) mean MAE",
           "best_without_rainfall": best_nr,
           "lstm_val_mae_by_epoch": [round(float(v), 4) for v in hist],
           "rain_missing_from": str(rain_missing_from.date()) if rain_missing_from is not None else None,
           "current_forecast_by": source.value_counts().to_dict(),
           "val_mean_mae": {k: round(v, 4) for k, v in mae_va.items()}, "val_skill": skill_va,
           "skill_ci95_cell_bootstrap": ci,
           "windows": {**wstats, "train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()),
                       "purged_at_split_dates": purged},
           "cells_with_current_model_forecast": len(cells_q), "cells_total": len(cells),
           "split": {"train_end": TRAIN_END, "val_end": VAL_END}}
    (C.OUT / "metrics_water.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    run(ap.parse_args().epochs)
