"""Refinement 1: does the AlphaEarth embedding gain survive a change of flood event?

Two tests, both XGBoost with fixed parameters (no tuning, so no tuning leakage):

  A) event transfer      : train on event A (all blocks), test on event B (all blocks)
  B) event + space transfer: GroupKFold over 10 km blocks; train on event A in the
                           training blocks, test on event B in the held-out blocks.
                           This is the strict test: new event AND new places.

For each direction and feature set we report ROC-AUC and PR-AUC. For the gain
(both - engineered) we add a block-bootstrap 95 % interval.

    python -m src.cross_event          # full
    python -m src.cross_event --fast   # smoke test
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config as C
from src.data import drop_collinear, load_points, make_preprocessor

PARAMS = dict(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8,
              colsample_bytree=0.7, min_child_weight=3)


def make_model(cols, pos_w):
    clf = XGBClassifier(tree_method="hist", n_jobs=-1, eval_metric="logloss",
                        scale_pos_weight=pos_w, random_state=C.SEED, **PARAMS)
    return Pipeline([("pre", make_preprocessor(cols, scale=False)), ("clf", clf)])


def score(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def run(fast=False):
    df = load_points()
    eng, _ = drop_collinear(df, C.FEATURES)
    sets = {"engineered": eng, "embedding": C.EMBED, "both": eng + C.EMBED}
    events = sorted(df["event"].unique())
    assert len(events) == 2, f"expected two events, found {events}"
    rng = np.random.default_rng(C.SEED)
    n_boot = 50 if fast else 500
    rows, preds = [], {}

    for a in events:
        b = [e for e in events if e != a][0]
        dA, dB = df[df.event == a], df[df.event == b]
        pos_w = (dA.label == 0).sum() / max(1, (dA.label == 1).sum())
        for fs, cols in sets.items():
            # A) event transfer only
            m = make_model(cols, pos_w).fit(dA[cols], dA.label)
            roc, pr = score(dB.label, m.predict_proba(dB[cols])[:, 1])
            rows.append(dict(test="event", train_event=a, test_event=b, features=fs,
                             roc_auc=roc, pr_auc=pr))
            # B) event + spatial transfer
            p = pd.Series(np.nan, index=dB.index)
            for tr_b, te_b in GroupKFold(C.N_FOLDS).split(df, df.label, df.block):
                blocks_tr = set(df.block.iloc[tr_b]); blocks_te = set(df.block.iloc[te_b])
                tr = dA[dA.block.isin(blocks_tr)]
                te = dB[dB.block.isin(blocks_te)]
                if te.empty or tr.label.nunique() < 2:
                    continue
                mm = make_model(cols, pos_w).fit(tr[cols], tr.label)
                p.loc[te.index] = mm.predict_proba(te[cols])[:, 1]
            ok = p.notna()
            roc, pr = score(dB.label[ok], p[ok])
            rows.append(dict(test="event+space", train_event=a, test_event=b, features=fs,
                             roc_auc=roc, pr_auc=pr))
            preds[(a, b, fs)] = (dB.label[ok].values, p[ok].values, dB.block[ok].values)
            print(f"train {a} -> test {b} | {fs:10s} | event: ROC {rows[-2]['roc_auc']:.3f} "
                  f"PR {rows[-2]['pr_auc']:.3f} | event+space: ROC {roc:.3f} PR {pr:.3f}")

    res = pd.DataFrame(rows)

    # block-bootstrap CI of the gain (both - engineered) in the strict test
    gains = {}
    for a in events:
        b = [e for e in events if e != a][0]
        y, pe, bl = preds[(a, b, "engineered")]
        _, pb, _ = preds[(a, b, "both")]
        ub = np.unique(bl)
        idx_by_block = {k: np.where(bl == k)[0] for k in ub}
        g = []
        for _ in range(n_boot):
            pick = rng.choice(ub, len(ub), replace=True)
            ii = np.concatenate([idx_by_block[k] for k in pick])
            if len(np.unique(y[ii])) < 2:
                continue
            g.append(average_precision_score(y[ii], pb[ii]) - average_precision_score(y[ii], pe[ii]))
        gains[f"{a}->{b}"] = dict(pr_auc_gain=float(np.mean(g)),
                                  ci95=[float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))])
        print(f"PR-AUC gain (both - engineered) {a}->{b}: {np.mean(g):+.3f} "
              f"[{np.percentile(g, 2.5):+.3f}, {np.percentile(g, 97.5):+.3f}]")

    res.to_csv(C.OUT / "cross_event.csv", index=False)
    (C.OUT / "metrics_cross_event.json").write_text(json.dumps(
        dict(results=res.round(4).to_dict(orient="records"), embedding_gain=gains), indent=2))
    # the app reads from app/data
    (C.APP_DATA / "metrics_cross_event.json").write_text((C.OUT / "metrics_cross_event.json").read_text())
    print("saved outputs/cross_event.csv and metrics_cross_event.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    run(ap.parse_args().fast)
