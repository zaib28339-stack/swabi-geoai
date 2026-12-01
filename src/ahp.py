"""Knowledge-driven flood susceptibility: AHP weighted overlay.

Weights come from a Saaty pairwise-comparison matrix (expert judgement from
flood-susceptibility literature). The AHP map is validated against the same
flood inventory as the ML models.

    python -m src.ahp
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config as C
from src.data import load_points

CRITERIA = ["hand", "dist_river", "slope", "elev", "rain_max1d", "twi", "lc", "clay"]
DIRECTION = {"hand": -1, "dist_river": -1, "slope": -1, "elev": -1,
             "rain_max1d": 1, "twi": 1, "lc": 1, "clay": 1}
# WorldCover class -> flood-proneness score (0-1)
LC_SCORE = {10: 0.2, 20: 0.4, 30: 0.5, 40: 0.7, 50: 0.9, 60: 0.8, 80: 1.0, 90: 1.0, 95: 1.0, 100: 0.3}
# Saaty scale, rows/cols in CRITERIA order
PAIRWISE = np.array([
    [1,   2,   3,   3,   4,   4,   5,   6],
    [1/2, 1,   2,   2,   3,   3,   4,   5],
    [1/3, 1/2, 1,   1,   2,   2,   3,   4],
    [1/3, 1/2, 1,   1,   2,   2,   3,   4],
    [1/4, 1/3, 1/2, 1/2, 1,   1,   2,   3],
    [1/4, 1/3, 1/2, 1/2, 1,   1,   2,   3],
    [1/5, 1/4, 1/3, 1/3, 1/2, 1/2, 1,   2],
    [1/6, 1/5, 1/4, 1/4, 1/3, 1/3, 1/2, 1],
])
RANDOM_INDEX = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def ahp_weights(M):
    vals, vecs = np.linalg.eig(M)
    i = np.argmax(vals.real)
    w = np.abs(vecs[:, i].real); w /= w.sum()
    n = len(M)
    ci = (vals[i].real - n) / (n - 1)
    cr = ci / RANDOM_INDEX[n] if RANDOM_INDEX[n] else 0.0
    return w, float(cr)


def fit_bounds(df):
    return {c: (float(np.nanpercentile(df[c], 2)), float(np.nanpercentile(df[c], 98)))
            for c in CRITERIA if c != "lc"}


def score(df, weights, bounds):
    """df: DataFrame with CRITERIA columns -> AHP susceptibility in [0, 1]."""
    s = np.zeros(len(df))
    for c, w in zip(CRITERIA, weights):
        if c == "lc":
            v = df[c].round().map(LC_SCORE).fillna(0.5).values
        else:
            lo, hi = bounds[c]
            v = np.clip((df[c].values - lo) / (hi - lo + 1e-9), 0, 1)
            if DIRECTION[c] < 0:
                v = 1 - v
            v = np.nan_to_num(v, nan=0.5)
        s += w * v
    return s


def run():
    df = load_points()
    w, cr = ahp_weights(PAIRWISE)
    bounds = fit_bounds(df)
    s = score(df, w, bounds)
    y = df["label"].values
    res = {"criteria": CRITERIA, "weights": dict(zip(CRITERIA, np.round(w, 4).tolist())),
           "consistency_ratio": round(cr, 4), "bounds": bounds,
           "roc_auc": round(roc_auc_score(y, s), 4), "pr_auc": round(average_precision_score(y, s), 4)}
    if df.in_swabi.sum() > 0 and len(np.unique(y[df.in_swabi == 1])) == 2:
        m = df.in_swabi == 1
        res["swabi_roc_auc"] = round(roc_auc_score(y[m], s[m]), 4)
    (C.OUT / "ahp.json").write_text(json.dumps(res, indent=2))
    print(f"AHP CR={cr:.3f}  ROC-AUC={res['roc_auc']}  PR-AUC={res['pr_auc']}")
    print(pd.Series(res["weights"]).to_string())


if __name__ == "__main__":
    run()
