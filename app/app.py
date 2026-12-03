"""Swabi Water SDSS — Streamlit app.

    streamlit run app/app.py
"""
import json
from pathlib import Path

import branca.colormap as bcm
import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

D = Path(__file__).parent / "data"
st.set_page_config(page_title="Swabi Water SDSS", page_icon="💧", layout="wide")

# --------------------------------------------------------------------------- data
@st.cache_data
def load_cells():
    g = gpd.read_file(D / "cells.geojson")
    if "irrigated" in g:
        g["irrigated"] = g["irrigated"].astype(str).str.lower().map({"true": 1.0, "false": 0.0})
        g["rainfed"] = 1 - g["irrigated"]
    return g


@st.cache_data
def load_json(name):
    p = D / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_ts():
    p = D / "water_ts.csv.gz"
    return pd.read_csv(p, parse_dates=["start"]) if p.exists() else None


cells = load_cells()

def _c(new, old):
    return new if new in cells else old


DECISIONS = {
    "Flood protection & early warning": {
        "susceptibility": (_c("flood_prob_cal", "flood_prob"), 1, "Calibrated flood probability (mean)", 5),
        "people": (_c("pop_expected", "pop_exposed"), 1, "Expected people exposed", 4),
        "cropland": (_c("crop_expected_ha", "crop_exposed_ha"), 1, "Expected cropland (ha) flooded", 2),
        "uncertainty": ("share_uncertain", 1, "Share of pixels the model is unsure about", 0),
    },
    "Agricultural water support": {
        "stress_now": ("z_now", -1, "Current water stress (relative-ET anomaly)", 4),
        "stress_fcst": ("z_fcst_next", -1, "Forecast stress next dekad", 3),
        "rainfed": ("rainfed", 1, "Rain-fed (not canal-irrigated)", 3),
        "cropland": ("crop_ha", 1, "Cropland area (ha)", 2),
    },
}
RI = {2: 0, 3: 0.58, 4: 0.90, 5: 1.12}
SCALE = ["9", "7", "5", "3", "1", "1/3", "1/5", "1/7", "1/9"]
VAL = {"9": 9, "7": 7, "5": 5, "3": 3, "1": 1, "1/3": 1 / 3, "1/5": 1 / 5, "1/7": 1 / 7, "1/9": 1 / 9}


def norm_matrix(df, crit):
    cols = {}
    for k, (col, sign, _, _) in crit.items():
        v = df[col].astype(float) if col in df else pd.Series(np.nan, index=df.index)
        r = v.rank(pct=True)
        cols[k] = (r if sign > 0 else 1 - r).fillna(0)
    return pd.DataFrame(cols)


def ahp(M):
    vals, vecs = np.linalg.eig(M)
    i = np.argmax(vals.real)
    w = np.abs(vecs[:, i].real); w = w / w.sum()
    n = len(M)
    cr = ((vals[i].real - n) / (n - 1)) / RI[n] if RI.get(n) else 0
    return w, cr


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("💧 Swabi Water SDSS")
decision = st.sidebar.radio("Decision", list(DECISIONS))
crit = {k: v for k, v in DECISIONS[decision].items() if v[0] in cells}
mode = st.sidebar.radio("How to set weights", ["Sliders", "AHP pairwise comparison"], horizontal=True)
keys = list(crit)
if mode == "Sliders":
    raw = np.array([st.sidebar.slider(crit[k][2], 0, 10, crit[k][3], key=f"{decision}{k}") for k in keys], float)
    w = raw / raw.sum() if raw.sum() else np.ones(len(keys)) / len(keys)
    cr = None
else:
    st.sidebar.caption("How much more important is the left criterion than the right one?")
    M = np.ones((len(keys), len(keys)))
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            s = st.sidebar.select_slider(f"{keys[i]} vs {keys[j]}", SCALE, value="1", key=f"p{decision}{i}{j}")
            M[i, j] = VAL[s]; M[j, i] = 1 / VAL[s]
    w, cr = ahp(M)
    (st.sidebar.success if cr <= 0.1 else st.sidebar.warning)(
        f"Consistency ratio {cr:.3f} " + ("(acceptable)" if cr <= 0.1 else "(> 0.1 — revise judgements)"))
st.sidebar.markdown("**Weights:** " + ", ".join(f"{k} {v:.2f}" for k, v in zip(keys, w)))
top_k = st.sidebar.slider("Number of priority cells", 5, 100, 25, 5)
overlay = st.sidebar.selectbox("Background layer", ["none", "ML susceptibility", "AHP susceptibility",
                                                    "Conformal class (blue low · yellow uncertain · red high)"])

# --------------------------------------------------------------------------- scoring
X = norm_matrix(cells, crit)
cells["score"] = X.values @ w
cells["rank"] = cells["score"].rank(ascending=False, method="first").astype(int)
top = cells.nsmallest(top_k, "rank")

st.title(decision)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Decision cells (1 km)", f"{len(cells):,}")
c2.metric("Priority cells", top_k)
if "pop_expected" in cells:
    c3.metric("Expected people exposed (priority cells)", f"{top.pop_expected.sum():,.0f}")
elif "pop_exposed" in cells:
    c3.metric("People in high-risk pixels (priority cells)", f"{top.pop_exposed.sum():,.0f}")
if "crop_ha" in cells:
    c4.metric("Cropland in priority cells", f"{top.crop_ha.sum():,.0f} ha")

tab_map, tab_sens, tab_cell, tab_ev, tab_about = st.tabs(
    ["Map & ranking", "Sensitivity", "Cell explorer", "Model evidence", "About"])

# --------------------------------------------------------------------------- map
with tab_map:
    b = cells.total_bounds
    m = folium.Map(location=[(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], zoom_start=10, tiles="OpenStreetMap")
    ov = load_json("overlays.json") or {}
    png = {"ML susceptibility": "susceptibility", "AHP susceptibility": "ahp"}.get(overlay)
    if overlay.startswith("Conformal"):
        png = "conformal"
    if png and png in ov:
        folium.raster_layers.ImageOverlay(str(D / f"{png}.png"), bounds=ov[png], opacity=0.8, name=overlay).add_to(m)
    cmap = bcm.LinearColormap(["#ffffcc", "#fd8d3c", "#800026"], vmin=float(cells.score.min()),
                              vmax=float(cells.score.max()), caption="Priority score")
    topset = set(top.cell_id)
    show = [c for c in ["cell_id", "rank", "score", "flood_prob", "pop_exposed", "z_now", "irrigated", "top_drivers"] if c in cells]
    folium.GeoJson(
        cells[show + ["geometry"]].to_json(), name="Priority",
        style_function=lambda f: {"fillColor": cmap(f["properties"]["score"]),
                                  "color": "#000" if f["properties"]["cell_id"] in topset else "#999",
                                  "weight": 2 if f["properties"]["cell_id"] in topset else 0.2,
                                  "fillOpacity": 0.15 if png else 0.65},
        tooltip=folium.GeoJsonTooltip(fields=show, localize=True),
    ).add_to(m)
    cmap.add_to(m)
    folium.LayerControl().add_to(m)
    out = st_folium(m, height=560, use_container_width=True, returned_objects=["last_active_drawing"])
    if out and out.get("last_active_drawing"):
        st.session_state["cell"] = out["last_active_drawing"]["properties"]["cell_id"]
    st.caption("Black outlines = priority cells. Click a cell to open it in the Cell explorer tab.")
    cols = ["rank", "cell_id", "score"] + [crit[k][0] for k in keys] + \
           [c for c in ("share_high", "share_uncertain", "top_drivers") if c in cells]
    table = top.sort_values("rank")[list(dict.fromkeys(cols))].round(3)
    for c in ("pop_exposed", "crop_exposed_ha", "crop_ha", "pop_expected", "crop_expected_ha"):
        if c in table:
            table[c] = table[c].round(0)
    st.dataframe(table, hide_index=True, width="stretch")
    brief = [f"# Decision brief — {decision}", "",
             "Weights: " + ", ".join(f"{crit[k][2]} = {v:.2f}" for k, v in zip(keys, w)),
             f"Consistency ratio: {cr:.3f}" if cr is not None else "", "",
             f"Top {top_k} of {len(cells)} 1-km cells:", ""]
    brief += [f"{r['rank']}. {r['cell_id']} — score {r['score']:.2f}" +
              (f"; drivers: {r['top_drivers']}" if "top_drivers" in r and isinstance(r.get("top_drivers"), str) else "")
              for _, r in table.iterrows()]
    d1, d2 = st.columns(2)
    d1.download_button("Download ranking (CSV)", table.to_csv(index=False), "priority_ranking.csv")
    d2.download_button("Download decision brief (Markdown)", "\n".join(brief), "decision_brief.md")

# --------------------------------------------------------------------------- sensitivity
with tab_sens:
    st.markdown("How robust is the ranking if the weights were somewhat different? Weights are redrawn "
                "many times around your choice (Dirichlet sampling); each cell's stability is the share of "
                "draws in which it stays in the priority set.")
    kappa = st.slider("Confidence in the weights (higher = smaller perturbations)", 5, 200, 40)
    n = st.slider("Number of simulations", 100, 2000, 500, 100)
    rng = np.random.default_rng(0)
    W = rng.dirichlet(np.maximum(w * kappa, 0.05), size=n)
    S = W @ X.values.T
    kth = np.sort(S, axis=1)[:, -top_k][:, None]
    stab = (S >= kth).mean(0)
    cells["stability"] = stab
    s1, s2, s3 = st.columns(3)
    s1.metric("Priority cells stable in ≥ 90 % of draws", int((stab[cells.cell_id.isin(topset)] >= 0.9).sum()))
    s2.metric("Priority cells stable in < 50 % of draws", int((stab[cells.cell_id.isin(topset)] < 0.5).sum()))
    s3.metric("Other cells entering top set in ≥ 25 % of draws", int(((stab >= 0.25) & ~cells.cell_id.isin(topset)).sum()))
    st.dataframe(cells.loc[stab > 0.05, ["cell_id", "rank", "score", "stability"]].sort_values("stability", ascending=False)
                 .head(top_k * 2), hide_index=True, width="stretch")
    m2 = folium.Map(location=[(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], zoom_start=10, tiles="OpenStreetMap")
    cm2 = bcm.LinearColormap(["#f7fbff", "#6baed6", "#08306b"], vmin=0, vmax=1, caption="Probability of staying in priority set")
    folium.GeoJson(cells[["cell_id", "stability", "geometry"]].to_json(),
                   style_function=lambda f: {"fillColor": cm2(f["properties"]["stability"]), "weight": 0.2,
                                             "color": "#999", "fillOpacity": 0.7},
                   tooltip=folium.GeoJsonTooltip(["cell_id", "stability"])).add_to(m2)
    cm2.add_to(m2)
    st_folium(m2, height=450, use_container_width=True, returned_objects=[], key="sens")

# --------------------------------------------------------------------------- cell explorer
with tab_cell:
    ids = list(top.sort_values("rank").cell_id) + [c for c in cells.cell_id if c not in topset]
    default = st.session_state.get("cell", ids[0])
    cid = st.selectbox("Cell", ids, index=ids.index(default) if default in ids else 0)
    r = cells[cells.cell_id == cid].iloc[0]
    a, bcol = st.columns(2)
    with a:
        st.subheader("Flood")
        for lbl, col, fmt in [("Calibrated flood probability (mean)", "flood_prob_cal", "{:.3f}"),
                              ("Expected people exposed", "pop_expected", "{:,.0f}"),
                              ("Expected cropland flooded (ha)", "crop_expected_ha", "{:.1f}"),
                              ("Raw model score (mean, balanced-training scale)", "flood_prob", "{:.2f}"), ("90th percentile", "flood_prob_p90", "{:.2f}"),
                              ("High-risk share (conformal)", "share_high", "{:.0%}"),
                              ("Uncertain share (conformal)", "share_uncertain", "{:.0%}"),
                              ("AHP susceptibility", "ahp", "{:.2f}"), ("People exposed", "pop_exposed", "{:,.0f}")]:
            if col in r and pd.notna(r[col]):
                st.write(f"**{lbl}:** " + fmt.format(r[col]))
        if isinstance(r.get("top_drivers"), str):
            st.info(f"Main drivers of flood risk here (SHAP): {r['top_drivers']}")
    with bcol:
        st.subheader("Water")
        for lbl, col, fmt in [("Relative ET now", "re_now", "{:.2f}"), ("Anomaly now (z)", "z_now", "{:+.2f}"),
                              ("Forecast next dekad", "re_fcst_next", "{:.2f}"), ("Forecast anomaly (z)", "z_fcst_next", "{:+.2f}"),
                              ("Latest data", "date_now", "{}")]:
            if col in r and pd.notna(r[col]):
                st.write(f"**{lbl}:** " + fmt.format(r[col]))
        if "irrigated" in r and pd.notna(r["irrigated"]):
            st.write("**Status:** " + ("canal/tubewell irrigated" if bool(r["irrigated"]) else "rain-fed"))
    ts = load_ts()
    if ts is not None:
        t = ts[ts.cell_id == cid].set_index("start")[["re", "clim"]].rename(
            columns={"re": "relative ET (AETI/RET)", "clim": "2018–23 climatology"})
        if len(t):
            st.line_chart(t[t.index >= t.index.max() - pd.Timedelta(days=1095)])

# --------------------------------------------------------------------------- evidence
with tab_ev:
    mt = load_json("metrics_tabular.json") or {}
    ah = load_json("ahp.json") or {}
    cn = load_json("metrics_cnn.json") or {}
    va = load_json("metrics_validation.json") or {}
    wa = load_json("metrics_water.json") or {}
    ex = load_json("metrics_exposure.json")
    if ex:
        st.subheader("Probability correction and expected exposure")
        st.write(f"The models were trained on about 1 flooded : 2 dry samples with balanced class weights, so raw "
                 f"scores behave as if {ex['training_effective_prior']:.0%} of pixels flood. Probabilities are "
                 f"rescaled to an assumed flood prevalence of **{ex['prevalence_used']:.0%}** of pixels in an event "
                 f"of the size of 2022 / 2025. This is an assumption: the table shows how the totals change with it. "
                 f"Ranking of cells is not affected by the assumption.")
        st.dataframe(pd.DataFrame(ex["scenarios"]), hide_index=True, width="stretch")
        st.caption(f"Swabi total: {ex['total_people']:,} people, {ex['total_cropland_ha']:,} ha cropland. "
                   f"Raw model scores above 0.5 cover {ex['raw_share_score_above_0_5']:.0%} of pixels.")
    if mt:
        st.subheader("Flood susceptibility models (spatial block cross-validation)")
        st.write(f"Selected model: **{mt['selected']['model']}** on **{mt['selected']['features']}** features")
        cmp = pd.DataFrame(mt["comparison"])[["model", "features", "roc_auc_mean", "pr_auc_mean", "f1_mean", "brier_mean", "fit_seconds_mean"]]
        extra = []
        if cn:
            extra.append({"model": "Patch CNN", "features": "terrain patches", "roc_auc_mean": cn["mean"]["roc_auc"],
                          "pr_auc_mean": cn["mean"]["pr_auc"], "f1_mean": cn["mean"]["f1"], "brier_mean": cn["mean"]["brier"]})
        if ah:
            extra.append({"model": "AHP overlay", "features": "expert weights", "roc_auc_mean": ah["roc_auc"], "pr_auc_mean": ah["pr_auc"]})
        st.dataframe(pd.concat([cmp, pd.DataFrame(extra)]).round(3), hide_index=True, width="stretch")
        rv = mt.get("random_vs_spatial", {})
        c = st.columns(3)
        if rv:
            c[0].metric("ROC-AUC, random CV", rv["random_cv"]["roc_auc"])
            c[1].metric("ROC-AUC, spatial CV", round(rv["spatial_cv"]["roc_auc"], 4))
        if "swabi_holdout" in mt:
            c[2].metric("ROC-AUC, trained outside Swabi → tested in Swabi", mt["swabi_holdout"]["roc_auc"])
        if "conformal_cv" in mt:
            cc = mt["conformal_cv"]
            st.write(f"**Conformal prediction:** target coverage {cc['target_coverage']:.0%}, achieved "
                     f"{cc['coverage']:.1%} (flooded {cc['coverage_flood']:.1%}, dry {cc['coverage_dry']:.1%}); "
                     f"{cc['share_uncertain']:.0%} of samples flagged uncertain.")
    if va.get("flash_flood_scars_2025"):
        f = va["flash_flood_scars_2025"]; fa = va.get("ahp_flash_flood_scars_2025") or {}
        st.write(f"**Independent test — Gadoon 2025 flash-flood scars ({f['n_points']} points):** median ML percentile "
                 f"{f['median_percentile']}, {f['share_in_top20pct']:.0%} in top-20 % of Swabi" +
                 (f"; AHP: median {fa['median_percentile']}, {fa['share_in_top20pct']:.0%} in top-20 %." if fa else "."))
    if va.get("news_agent_points"):
        f = va["news_agent_points"]
        st.write(f"**Agent-extracted news locations ({f['n_points']}):** median percentile {f['median_percentile']}, "
                 f"{f['share_in_top20pct']:.0%} in top-20 %.")
    if wa:
        st.subheader("Water-stress forecast (temporal hold-out)")
        st.dataframe(pd.DataFrame({"mean MAE": wa["mean_mae"], "skill vs climatology": wa["skill_vs_climatology"]}),
                     width="stretch")
        st.write(f"Forecaster used in the app: **{wa['selected_forecaster']}** · irrigated cells: {wa['share_irrigated']:.0%}")
    figs = D / "figures"
    for name, cap in [("roc_pr_calibration", "ROC, precision–recall and calibration"),
                      ("featureset_comparison", "Engineered factors vs AlphaEarth embeddings"),
                      ("shap_summary", "SHAP feature effects"), ("water_forecast", "Water-stress forecast"),
                      ("eda_distributions", "Factor distributions"), ("cnn_training", "CNN training")]:
        if (figs / f"{name}.png").exists():
            st.image(str(figs / f"{name}.png"), caption=cap)

with tab_about:
    st.markdown("""
**Swabi Water SDSS** ranks 1 km cells of Swabi District for two decisions: flood protection / early warning
and agricultural water support.

* **Flood susceptibility:** machine-learning models trained on Sentinel-1 flood maps of the 2022 and 2025 events
  across the Peshawar Valley, validated with spatial block cross-validation, compared with an AHP weighted overlay,
  and tested on Sentinel-2 scars of the August 2025 Gadoon cloudburst. Uncertainty from split-conformal prediction.
* **Water stress:** FAO WaPOR v3 relative evapotranspiration (AETI/RET), anomalies against 2018–23 climatology,
  irrigated vs rain-fed classification, and 1–3 dekad forecasts.
* **Decision support:** user-set weights (sliders or AHP pairwise comparison with consistency check), ranking,
  Monte Carlo weight sensitivity and downloadable decision brief.

Susceptibility shows *where* flooding is likely, not *when*. The tool supports, and does not replace, expert judgement.

Data: Copernicus Sentinel-1/2 and DEM, MERIT Hydro, CHIRPS, FAO WaPOR, ESA WorldCover, WorldPop, JRC GSW, SoilGrids,
Global Flood Database. The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.
""")
