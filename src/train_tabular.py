"""Flood-susceptibility modelling on tabular features.

  * EDA and preprocessing report
  * 6 models (LR, DT, RF, SVM, XGBoost, MLP) x 3 feature sets
    (engineered factors / AlphaEarth embeddings / both)
  * nested spatial block cross-validation with hyper-parameter tuning
  * random-CV vs spatial-CV comparison, Swabi hold-out transfer test
  * calibration, SHAP, Mondrian split-conformal prediction
  * final model saved for map prediction

    python -m src.train_tabular            # full run
    python -m src.train_tabular --fast     # quick smoke test
"""
import argparse
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config as C
from src.data import FEATURE_SETS, drop_collinear, fold_splits, load_points, make_preprocessor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
FIG = C.OUT / "figures"


# --------------------------------------------------------------------------- models
def model_space(pos_weight):
    return {
        "LogReg": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                   {"clf__C": [0.01, 0.1, 1, 10]}),
        "DecisionTree": (DecisionTreeClassifier(class_weight="balanced", random_state=C.SEED),
                         {"clf__max_depth": [4, 6, 8, 12], "clf__min_samples_leaf": [5, 20, 50]}),
        "RandomForest": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=C.SEED),
                         {"clf__max_depth": [8, 16, None], "clf__min_samples_leaf": [1, 5, 10],
                          "clf__max_features": ["sqrt", 0.3]}),
        "SVM": (SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=C.SEED),
                {"clf__C": [0.3, 1, 3, 10], "clf__gamma": ["scale", 0.01, 0.1]}),
        "XGBoost": (XGBClassifier(tree_method="hist", n_jobs=-1, eval_metric="logloss",
                                  scale_pos_weight=pos_weight, random_state=C.SEED), "optuna"),
        "MLP": (MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=300,
                              random_state=C.SEED),
                {"clf__alpha": [1e-4, 1e-3, 1e-2], "clf__learning_rate_init": [1e-3, 3e-3],
                 "clf__hidden_layer_sizes": [(64,), (128, 64), (256, 128)]}),
    }


def tune(name, est, space, cols, X, y, groups, n_iter, scale):
    pipe = Pipeline([("pre", make_preprocessor(cols, scale=scale)), ("clf", est)])
    inner = GroupKFold(n_splits=3)           # tuning only: splits the training blocks again (tie order of equal-size
                                             # blocks can differ between scikit-learn versions; the outer folds are fixed)
    if space == "optuna":
        def objective(trial):
            p = dict(n_estimators=trial.suggest_int("n_estimators", 100, 600, step=100),
                     max_depth=trial.suggest_int("max_depth", 3, 9),
                     learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
                     subsample=trial.suggest_float("subsample", 0.6, 1.0),
                     colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                     min_child_weight=trial.suggest_float("min_child_weight", 1, 20, log=True))
            scores = []
            for tr, va in inner.split(X, y, groups):
                m = clone(pipe).set_params(**{f"clf__{k}": v for k, v in p.items()})
                m.fit(X.iloc[tr], y[tr])
                scores.append(average_precision_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
            return np.mean(scores)
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
        st.optimize(objective, n_trials=n_iter)
        best = pipe.set_params(**{f"clf__{k}": v for k, v in st.best_params.items()})
        return best.fit(X, y), {k: v for k, v in st.best_params.items()}
    rs = RandomizedSearchCV(pipe, space, n_iter=min(n_iter, np.prod([len(v) for v in space.values()])),
                            scoring="average_precision", cv=inner, random_state=C.SEED, n_jobs=1)
    rs.fit(X, y, groups=groups)
    return rs.best_estimator_, {k.replace("clf__", ""): v for k, v in rs.best_params_.items()}


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                f1=f1_score(y, yhat), precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat), accuracy=accuracy_score(y, yhat),
                brier=brier_score_loss(y, p))


# --------------------------------------------------------------------------- conformal
def mondrian_qhat(y_cal, p_cal, alpha=C.CONFORMAL_ALPHA):
    """Class-conditional split-conformal thresholds on the score 1 - p(true class)."""
    q = {}
    for cls in (0, 1):
        s = 1 - (p_cal[y_cal == cls] if cls == 1 else 1 - p_cal[y_cal == cls])
        n = len(s)
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        q[cls] = float(np.quantile(s, level, method="higher"))
    return q


def conformal_sets(p, q):
    """Returns (in1, in0): whether 'flood' / 'no flood' belong to the prediction set."""
    in1 = (1 - p) <= q[1]
    in0 = p <= q[0]
    return in1, in0


def conformal_label(p, q):
    in1, in0 = conformal_sets(p, q)
    lab = np.full(p.shape, "uncertain", dtype=object)
    lab[in1 & ~in0] = "high"
    lab[in0 & ~in1] = "low"
    return lab


# --------------------------------------------------------------------------- EDA
def eda(df, cols):
    rep = {"n_samples": len(df), "class_balance": df.groupby("event")["label"].value_counts().unstack().to_dict(),
           "missing_pct": (df[cols].isna().mean() * 100).round(2).loc[lambda s: s > 0].to_dict(),
           "n_blocks": int(df["block"].nunique())}
    num = [c for c in C.FEATURES if c not in C.CATEGORICAL]
    fig, axes = plt.subplots(3, 6, figsize=(18, 8))
    for ax, c in zip(axes.ravel(), num):
        for lab, col in ((0, "#4C78A8"), (1, "#E45756")):
            v = df.loc[df.label == lab, c].dropna()
            ax.hist(v, bins=40, alpha=0.55, density=True, color=col, label=["dry", "flooded"][lab])
        ax.set_title(c, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(num):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Factor distributions: flooded vs dry samples")
    fig.tight_layout(); fig.savefig(FIG / "eda_distributions.png", dpi=130); plt.close(fig)

    corr = df[num].corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num)), num, rotation=90, fontsize=8)
    ax.set_yticks(range(len(num)), num, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Correlation between conditioning factors")
    fig.tight_layout(); fig.savefig(FIG / "eda_correlation.png", dpi=130); plt.close(fig)

    # VIF
    from numpy.linalg import inv
    Z = df[num].fillna(df[num].median())
    Z = (Z - Z.mean()) / Z.std()
    try:
        vif = np.diag(inv(np.corrcoef(Z.values, rowvar=False)))
        rep["vif"] = dict(zip(num, np.round(vif, 2).tolist()))
    except np.linalg.LinAlgError:
        rep["vif"] = "singular"

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(df.longitude, df.latitude, c=df["block"] % 20, s=2, cmap="tab20")
    ax.scatter(df.loc[df.label == 1, "longitude"], df.loc[df.label == 1, "latitude"], s=1, c="k", alpha=0.3)
    ax.set_title(f"Spatial CV blocks ({C.BLOCK_KM} km) and flood samples (black)")
    fig.tight_layout(); fig.savefig(FIG / "spatial_blocks.png", dpi=130); plt.close(fig)
    return rep


# --------------------------------------------------------------------------- main
def run(fast=False):
    t0 = time.time()
    df = load_points()
    y = df["label"].values
    groups = df["block"].values
    pos_w = (y == 0).sum() / max(1, (y == 1).sum())
    n_iter = 4 if fast else 12

    report = {"eda": eda(df, C.FEATURES + C.EMBED)}
    eng, dropped = drop_collinear(df, C.FEATURES)
    report["eda"]["dropped_collinear"] = dropped
    sets = {"engineered": eng, "embedding": C.EMBED, "both": eng + C.EMBED}
    print(f"{len(df)} samples, {df.block.nunique()} blocks; dropped collinear: {dropped}")

    space = model_space(pos_w)
    if fast:
        space = {k: space[k] for k in ("LogReg", "XGBoost", "MLP")}
    plan = [(m, "engineered") for m in space] + \
           [(m, fs) for m in ("XGBoost", "MLP", "LogReg") if m in space for fs in ("embedding", "both")]

    folds = fold_splits(df)                 # the project's fixed spatial folds (data/spatial_folds.csv)
    rows, oof = [], {}
    for name, fs in plan:
        est, sp = space[name]
        cols = sets[fs]
        X = df[cols]
        p_oof = np.zeros(len(df))
        for k, (tr, te) in enumerate(folds):
            Xtr, ytr = X.iloc[tr], y[tr]
            if name == "SVM" and len(tr) > 4000:          # SVM is O(n^2): subsample for tuning
                sub = np.random.default_rng(k).choice(len(tr), 4000, replace=False)
                Xtr, ytr, gtr = Xtr.iloc[sub], ytr[sub], groups[tr][sub]
            else:
                gtr = groups[tr]
            t1 = time.time()
            m, params = tune(name, clone(est), sp, cols, Xtr, ytr, gtr,
                             n_iter=(6 if fast else 20) if sp == "optuna" else n_iter,
                             scale=name not in ("RandomForest", "DecisionTree", "XGBoost"))
            fit_s = time.time() - t1
            p = m.predict_proba(X.iloc[te])[:, 1]
            p_oof[te] = p
            rows.append(dict(model=name, features=fs, fold=k, fit_seconds=fit_s,
                             params=json.dumps(params, default=str), **metrics(y[te], p)))
        oof[(name, fs)] = p_oof
        r = pd.DataFrame([q for q in rows if q["model"] == name and q["features"] == fs])
        print(f"{name:13s} {fs:10s} ROC-AUC {r.roc_auc.mean():.3f}±{r.roc_auc.std():.3f} "
              f"PR-AUC {r.pr_auc.mean():.3f} F1 {r.f1.mean():.3f}  ({time.time()-t0:.0f}s)")

    cv = pd.DataFrame(rows)
    cv.to_csv(C.OUT / "cv_results.csv", index=False)
    summ = (cv.groupby(["model", "features"])
              [["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy", "brier", "fit_seconds"]]
              .agg(["mean", "std"]).round(4))
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index().sort_values("pr_auc_mean", ascending=False)
    summ.to_csv(C.OUT / "model_comparison.csv", index=False)
    best = summ.iloc[0]
    bname, bfs = best["model"], best["features"]
    print(f"\nSelected: {bname} on {bfs} features")
    report["selected"] = {"model": bname, "features": bfs}
    report["comparison"] = summ.to_dict(orient="records")

    # ---- curves
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for (name, fs), p in oof.items():
        if fs != "engineered" and not (name == bname and fs == bfs):
            continue
        lbl = f"{name} ({fs})"
        fpr, tpr, _ = roc_curve(y, p); axes[0].plot(fpr, tpr, label=lbl)
        pr, rc, _ = precision_recall_curve(y, p); axes[1].plot(rc, pr, label=lbl)
    pb = oof[(bname, bfs)]
    fr, mp = calibration_curve(y, pb, n_bins=10)
    axes[2].plot(mp, fr, "o-", label=f"{bname} ({bfs})"); axes[2].plot([0, 1], [0, 1], "k--")
    axes[0].plot([0, 1], [0, 1], "k--")
    for ax, t, xl, yl in zip(axes, ["ROC (spatial CV, out-of-fold)", "Precision–recall", "Calibration"],
                             ["False positive rate", "Recall", "Mean predicted probability"],
                             ["True positive rate", "Precision", "Observed flood frequency"]):
        ax.set_title(t); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "roc_pr_calibration.png", dpi=130); plt.close(fig)

    # ---- feature-set comparison chart
    fsc = summ[summ.model.isin(["XGBoost", "MLP", "LogReg"])].pivot(index="model", columns="features", values="pr_auc_mean")
    ax = fsc.plot(kind="bar", figsize=(7, 4), rot=0)
    ax.set_ylabel("PR-AUC (spatial CV)"); ax.set_title("Engineered factors vs AlphaEarth embeddings")
    plt.tight_layout(); plt.savefig(FIG / "featureset_comparison.png", dpi=130); plt.close()

    # ---- random CV vs spatial CV for the selected model
    cols = sets[bfs]
    est, sp = space[bname]
    params = json.loads(cv[(cv.model == bname) & (cv.features == bfs)].sort_values("pr_auc").iloc[-1]["params"])
    scale = bname not in ("RandomForest", "DecisionTree", "XGBoost")
    base = Pipeline([("pre", make_preprocessor(cols, scale=scale)), ("clf", clone(est))])
    base.set_params(**{f"clf__{k}": (tuple(v) if isinstance(v, list) else v) for k, v in params.items()})
    rnd = []
    for tr, te in StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED).split(df, y):
        m = clone(base).fit(df[cols].iloc[tr], y[tr])
        rnd.append(metrics(y[te], m.predict_proba(df[cols].iloc[te])[:, 1]))
    rnd = pd.DataFrame(rnd).mean()
    report["random_vs_spatial"] = {"random_cv": rnd[["roc_auc", "pr_auc", "f1"]].round(4).to_dict(),
                                   "spatial_cv": {k: float(best[f"{k}_mean"]) for k in ("roc_auc", "pr_auc", "f1")}}
    print("Random CV vs spatial CV:", report["random_vs_spatial"])

    # ---- transfer test: train outside Swabi, test inside Swabi
    if df.in_swabi.sum() > 50 and (df.in_swabi == 0).sum() > 50:
        tr, te = df.in_swabi == 0, df.in_swabi == 1
        m = clone(base).fit(df.loc[tr, cols], y[tr])
        if len(np.unique(y[te])) == 2:
            report["swabi_holdout"] = {k: round(v, 4) for k, v in
                                       metrics(y[te], m.predict_proba(df.loc[te, cols])[:, 1]).items()}
            print("Swabi hold-out:", report["swabi_holdout"])

    # ---- conformal coverage inside spatial CV
    cov = []
    for tr, te in folds:
        btr = np.unique(groups[tr])
        cal_b = np.random.default_rng(0).choice(btr, max(1, len(btr) // 5), replace=False)
        cal = np.isin(groups, cal_b) & np.isin(np.arange(len(df)), tr)
        fit = np.isin(np.arange(len(df)), tr) & ~cal
        m = clone(base).fit(df.loc[fit, cols], y[fit])
        q = mondrian_qhat(y[cal], m.predict_proba(df.loc[cal, cols])[:, 1])
        pt = m.predict_proba(df.iloc[te][cols])[:, 1]
        in1, in0 = conformal_sets(pt, q)
        covered = np.where(y[te] == 1, in1, in0)
        lab = conformal_label(pt, q)
        cov.append(dict(coverage=covered.mean(), coverage_flood=covered[y[te] == 1].mean(),
                        coverage_dry=covered[y[te] == 0].mean(),
                        share_high=(lab == "high").mean(), share_low=(lab == "low").mean(),
                        share_uncertain=(lab == "uncertain").mean()))
    report["conformal_cv"] = pd.DataFrame(cov).mean().round(4).to_dict()
    report["conformal_cv"]["target_coverage"] = 1 - C.CONFORMAL_ALPHA
    print("Conformal (spatial CV):", report["conformal_cv"])

    # ---- final model: fit on 80 % of blocks, calibrate conformal on 20 %
    ub = np.unique(groups)
    cal_b = np.random.default_rng(1).choice(ub, max(1, len(ub) // 5), replace=False)
    cal = np.isin(groups, cal_b)
    final = clone(base).fit(df.loc[~cal, cols], y[~cal])
    q = mondrian_qhat(y[cal], final.predict_proba(df.loc[cal, cols])[:, 1])
    joblib.dump({"model": final, "features": cols, "name": bname, "feature_set": bfs, "qhat": q},
                C.OUT / "models" / "final.joblib")
    report["final_qhat"] = q

    # ---- SHAP
    try:
        import shap
        Xs = df[cols].sample(min(2000, len(df)), random_state=C.SEED)
        Xt = final.named_steps["pre"].transform(Xs)
        names = final.named_steps["pre"].get_feature_names_out()
        clf = final.named_steps["clf"]
        if bname in ("XGBoost", "RandomForest", "DecisionTree"):
            sv = shap.TreeExplainer(clf).shap_values(Xt)
            sv = sv[..., 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
        else:
            bg = shap.sample(Xt, 100, random_state=0)
            sv = shap.KernelExplainer(lambda z: clf.predict_proba(z)[:, 1], bg).shap_values(Xt[:300], nsamples=200)
            Xt = Xt[:300]
        imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
        report["shap_importance"] = imp.head(20).round(5).to_dict()
        shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=15)
        plt.tight_layout(); plt.savefig(FIG / "shap_summary.png", dpi=130); plt.close()
    except Exception as e:
        print("SHAP failed:", e)

    report["runtime_minutes"] = round((time.time() - t0) / 60, 1)
    (C.OUT / "metrics_tabular.json").write_text(json.dumps(report, indent=2, default=str))
    np.save(C.OUT / "oof_best.npy", pb)
    print(f"done in {report['runtime_minutes']} min → outputs/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    run(ap.parse_args().fast)
