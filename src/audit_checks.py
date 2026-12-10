"""Quality audit on the real data. Run once; the results go into the report.

  A  Population layer     : is the WorldPop layer complete over Swabi? (census: 1.63 M in 2017, 1.89 M in 2023)
  B  Slope-mask coupling  : flood labels were built with a slope < 5 deg mask and slope is also a feature.
                            How much of the headline skill is that? Re-score the model on flat terrain only.
  C  Event overlap        : did 2022 and 2025 flood the same places?

    python -m src.audit_checks            # full (several minutes)
    python -m src.audit_checks --fast     # smoke test
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import config as C
from src.data import drop_collinear, load_points, make_preprocessor, read_stack

PARAMS = dict(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.8,
              colsample_bytree=0.7, min_child_weight=3)


def cv_scores(df, cols, n_est):
    y = df.label.values
    pos_w = (y == 0).sum() / max(1, (y == 1).sum())
    p = np.full(len(df), np.nan)
    for tr, te in GroupKFold(C.N_FOLDS).split(df, y, df.block):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = XGBClassifier(tree_method="hist", n_jobs=-1, eval_metric="logloss", scale_pos_weight=pos_w,
                            random_state=C.SEED, **{**PARAMS, "n_estimators": n_est})
        m = Pipeline([("pre", make_preprocessor(cols, scale=False)), ("clf", clf)])
        m.fit(df.iloc[tr][cols], y[tr])
        p[te] = m.predict_proba(df.iloc[te][cols])[:, 1]
    k = ~np.isnan(p)
    return dict(roc_auc=round(roc_auc_score(y[k], p[k]), 3), pr_auc=round(average_precision_score(y[k], p[k]), 3),
                n=int(k.sum()), flooded=int(y[k].sum()))


def population_check():
    arr, prof = read_stack(C.SWABI_TIF)
    flat = pd.DataFrame(arr.reshape(len(C.SWABI_BANDS), -1).T, columns=C.SWABI_BANDS)
    inside = flat["elev"].notna().values
    pop = flat["pop"].values
    n_in = int(inside.sum())
    out = dict(pixels_inside_swabi=n_in,
               area_km2=round(n_in * 0.81 / 100, 1), area_km2_official=1543,
               pop_missing_pixels=int((inside & np.isnan(pop)).sum()),
               pop_missing_share=round(float((inside & np.isnan(pop)).sum() / n_in), 4),
               pop_total_stack=round(float(np.nansum(pop[inside]))),
               pop_census_2017=C.CENSUS_POP_2017, pop_census_2023=C.CENSUS_POP_2023,
               crop_ha_stack=round(float(np.nansum(flat["crop"].values[inside]) * 0.81)),
               built_ha_stack=round(float(np.nansum(flat["built"].values[inside]) * 0.81)))
    out["pop_vs_census_2017"] = round(out["pop_total_stack"] / out["pop_census_2017"], 3)
    out["pop_vs_census_2023"] = round(out["pop_total_stack"] / out["pop_census_2023"], 3)
    return out


def slope_check(df, n_est, max_slope):
    eng, _ = drop_collinear(df, C.FEATURES)
    num = [f for f in C.FEATURES if f not in C.CATEGORICAL]
    single = []
    for f in num:
        v = df[f]
        k = v.notna()
        if k.sum() > 100 and df.label[k].nunique() == 2:
            a = roc_auc_score(df.label[k], v[k])
            single.append((f, round(max(a, 1 - a), 3), "higher" if a >= 0.5 else "lower"))
    single.sort(key=lambda t: -t[1])
    flat_df = df[df.slope < max_slope].reset_index(drop=True)
    out = dict(
        max_slope_deg=max_slope,
        share_of_dry_points_steeper=round(float((df[df.label == 0].slope >= max_slope).mean()), 3),
        share_of_flooded_points_steeper=round(float((df[df.label == 1].slope >= max_slope).mean()), 3),
        single_factor_auc=[dict(factor=f, auc=a, flooded_has=d) for f, a, d in single[:8]],
        all_points={}, flat_terrain_only={})
    for name, cols in (("engineered", eng), ("both", eng + C.EMBED)):
        out["all_points"][name] = cv_scores(df, cols, n_est)
        out["flat_terrain_only"][name] = cv_scores(flat_df, cols, n_est)
        print(f"  {name:10s} all points: {out['all_points'][name]} | flat terrain only: {out['flat_terrain_only'][name]}")
    return out


def event_overlap(df):
    lat0 = df.latitude.mean()
    xy = np.c_[df.longitude * 111.32 * np.cos(np.radians(lat0)), df.latitude * 110.57]
    ev = sorted(df.event.unique())
    out = {}
    for a, b in ((ev[0], ev[1]), (ev[1], ev[0])):
        A = xy[(df.event == a) & (df.label == 1)]
        B = xy[(df.event == b) & (df.label == 1)]
        d, _ = cKDTree(A).query(B)
        out[f"flooded_{b}_within_1km_of_flooded_{a}"] = round(float((d <= 1).mean()), 3)
        out[f"flooded_{b}_within_5km_of_flooded_{a}"] = round(float((d <= 5).mean()), 3)
    for e in ev:
        s = df[(df.event == e) & (df.label == 1)]
        out[f"flooded_{e}_share_inside_swabi"] = round(float(s.in_swabi.mean()), 3)
    return out


def main(fast=False):
    rep = {}
    print("A. population layer")
    rep["population"] = population_check()
    print(json.dumps(rep["population"], indent=2))
    df = load_points()
    n_est = 80 if fast else 300
    print("\nB. slope-mask coupling (pooled spatial-block CV, same settings in both rows)")
    rep["slope_coupling"] = slope_check(df, n_est, 2.0 if fast else 5.0)
    print(json.dumps({k: v for k, v in rep["slope_coupling"].items() if k.startswith(("share", "single"))}, indent=2))
    print("\nC. event overlap")
    rep["event_overlap"] = event_overlap(df)
    print(json.dumps(rep["event_overlap"], indent=2))
    (C.OUT / "audit_checks.json").write_text(json.dumps(rep, indent=2))
    (C.APP_DATA / "audit_checks.json").write_text(json.dumps(rep, indent=2))
    print("\nsaved outputs/audit_checks.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)