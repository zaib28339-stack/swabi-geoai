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
    if "hill_cell" in g:
        g["hill_cell"] = g["hill_cell"].astype(str).str.lower().eq("true")
    if "date_now" in g:          # GeoJSON dates come back as timestamps; show the date only
        g["date_now"] = pd.to_datetime(g["date_now"], errors="coerce").dt.strftime("%Y-%m-%d")
    return g


@st.cache_data
def load_csv(name):
    p = D / name
    return pd.read_csv(p) if p.exists() else None


FCST_LABEL = {"xgboost_lags": "XGBoost (relative ET and rainfall lags)",
              "xgboost_no_rain": "XGBoost without rainfall (rainfall not yet published)",
              "lstm": "LSTM", "persistence": "persistence (last value)",
              "climatology": "climatology (2018–23 average)"}


FCST_NAME = {"persistence": "Persistence", "climatology": "Climatology", "xgboost_lags": "XGBoost with rainfall",
             "xgboost_no_rain": "XGBoost without rainfall", "lstm": "LSTM"}
FCST_SHORT = {"xgboost_lags": "XGBoost with rainfall lags", "xgboost_no_rain": "XGBoost without rainfall",
              "lstm": "the LSTM", "persistence": "persistence", "climatology": "climatology"}


def fmt_ci(ci, pct=False, signed=False):
    if not ci or ci[0] is None:
        return "n/a"
    f = (lambda v: f"{v:+.0%}") if (pct and signed) else (lambda v: f"{v:.0%}") if pct else \
        (lambda v: f"{v:+.3f}") if signed else (lambda v: f"{v:.3f}")
    return f"[{f(ci[0])}, {f(ci[1])}]"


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
show_hills = st.sidebar.checkbox("Outline hill cells (outside the flood model's domain)",
                                 value=decision.startswith("Flood") and "hill_cell" in cells)
st.sidebar.caption("See the **Limitations** tab before using the ranking.")
overlay = st.sidebar.selectbox("Background layer", ["none", "ML susceptibility (relative score)", "AHP susceptibility",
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

tab_map, tab_sens, tab_cell, tab_ev, tab_lim, tab_about = st.tabs(
    ["Map & ranking", "Sensitivity", "Cell explorer", "Model evidence", "Limitations", "About"])

n_hill = int(cells["hill_cell"].sum()) if "hill_cell" in cells else None
HILL_NOTE = (f"{n_hill} of {len(cells):,} cells ({n_hill / len(cells):.0%}) are mostly steep (at least half their pixels "
             f"have slope ≥ 5°). The flood labels count only gentle terrain as floodable, so the flood model cannot "
             f"assess these cells: a low flood score there is not evidence of safety. The deadly Gadoon cloudburst of "
             f"August 2025 struck this kind of terrain." if n_hill is not None else "")

# --------------------------------------------------------------------------- map
with tab_map:
    b = cells.total_bounds
    m = folium.Map(location=[(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], zoom_start=10, tiles="OpenStreetMap")
    ov = load_json("overlays.json") or {}
    png = {"ML susceptibility (relative score)": "susceptibility", "AHP susceptibility": "ahp"}.get(overlay)
    if overlay.startswith("Conformal"):
        png = "conformal"
    if png and png in ov:
        folium.raster_layers.ImageOverlay(str(D / f"{png}.png"), bounds=ov[png], opacity=0.8, name=overlay).add_to(m)
    cmap = bcm.LinearColormap(["#ffffcc", "#fd8d3c", "#800026"], vmin=float(cells.score.min()),
                              vmax=float(cells.score.max()), caption="Priority score")
    topset = set(top.cell_id)
    show = [c for c in ["cell_id", "rank", "score", "flood_prob_cal", "pop_expected", "steep_share", "z_now", "irrigated",
                        "top_drivers"] if c in cells]
    folium.GeoJson(
        cells[show + ["geometry"]].to_json(), name="Priority",
        style_function=lambda f: {"fillColor": cmap(f["properties"]["score"]),
                                  "color": "#000" if f["properties"]["cell_id"] in topset else "#999",
                                  "weight": 2 if f["properties"]["cell_id"] in topset else 0.2,
                                  "fillOpacity": 0.15 if png else 0.65},
        tooltip=folium.GeoJsonTooltip(fields=show, localize=True),
    ).add_to(m)
    if show_hills and n_hill:
        folium.GeoJson(cells.loc[cells.hill_cell, ["cell_id", "geometry"]].to_json(), name="Hill cells (not assessed)",
                       style_function=lambda f: {"fillOpacity": 0, "color": "#3b3b3b", "weight": 1.2, "dashArray": "4 4"},
                       ).add_to(m)
    cmap.add_to(m)
    folium.LayerControl().add_to(m)
    out = st_folium(m, height=560, use_container_width=True, returned_objects=["last_active_drawing"])
    if out and out.get("last_active_drawing"):
        st.session_state["cell"] = out["last_active_drawing"]["properties"]["cell_id"]
    st.caption("Black outlines = priority cells" + (", dashed outlines = hill cells outside the flood model's domain"
               if show_hills and n_hill else "") + ". Click a cell to open it in the Cell explorer tab.")
    if decision.startswith("Flood") and n_hill:
        st.warning(HILL_NOTE)
    cols = ["rank", "cell_id", "score"] + [crit[k][0] for k in keys] + \
           [c for c in ("share_high", "share_uncertain", "top_drivers") if c in cells] + \
           (["hill_cell"] if decision.startswith("Flood") and "hill_cell" in cells else []) + \
           (["fcst_source"] if decision.startswith("Agri") and "fcst_source" in cells else [])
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
    brief += ["", "## Caveats (see the Limitations tab of the app)", ""]
    if decision.startswith("Flood"):
        brief += ["* Flood scores reflect river and plain flooding of the 2022 and 2025 events; skill across events is unproven.",
                  "* " + HILL_NOTE if HILL_NOTE else "",
                  "* Probabilities and exposure rest on an assumed flood prevalence; population is a WorldPop 2020 estimate."]
    else:
        brief += ["* Water stress uses FAO WaPOR relative ET; the forecast has modest skill over climatology.",
                  "* The irrigated / rain-fed split is a threshold on pre-monsoon relative ET and has not been field-checked."]
    brief += ["* The ranking supports, and does not replace, expert and local judgement."]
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
    if "hill_cell" in r and bool(r["hill_cell"]):
        st.warning(f"Hill cell: {r['steep_share']:.0%} of its pixels have slope ≥ 5°. The flood model cannot assess "
                   f"flash floods here, so its low flood score is not evidence of safety.")
    a, bcol = st.columns(2)
    with a:
        st.subheader("Flood")
        for lbl, col, fmt in [("Calibrated flood probability (mean)", "flood_prob_cal", "{:.3f}"),
                              ("Expected people exposed", "pop_expected", "{:,.0f}"),
                              ("Expected cropland flooded (ha)", "crop_expected_ha", "{:.1f}"),
                              ("Raw model score (mean, balanced-training scale)", "flood_prob", "{:.2f}"), ("90th percentile", "flood_prob_p90", "{:.2f}"),
                              ("High-risk share (conformal)", "share_high", "{:.0%}"),
                              ("Uncertain share (conformal)", "share_uncertain", "{:.0%}"),
                              ("AHP susceptibility", "ahp", "{:.2f}"), ("People in conformal high-risk pixels", "pop_exposed", "{:,.0f}"),
                              ("Share of steep pixels (≥ 5°)", "steep_share", "{:.0%}")]:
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
        if "fcst_source" in r and pd.notna(r["fcst_source"]):
            st.write("**Forecast from:** " + FCST_LABEL.get(r["fcst_source"], r["fcst_source"]))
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
        census = ((load_json("audit_checks.json") or {}).get("population") or {}).get("pop_census_2023", 1_894_600)
        k = census / ex["total_people"]
        sc = pd.DataFrame(ex["scenarios"]).rename(columns={
            "prevalence": "assumed prevalence", "mean_probability": "mean probability",
            "expected_flooded_km2": "expected flooded km²", "expected_people": "expected people (WorldPop 2020)",
            "expected_cropland_ha": "expected cropland ha", "share_pixels_p_above_0_5": "share of pixels p > 0.5"})
        sc["expected people (scaled to 2023 census)"] = (sc["expected people (WorldPop 2020)"] * k).round(-2)
        st.dataframe(sc, hide_index=True, width="stretch")
        st.caption(f"Swabi total in the maps: {ex['total_people']:,} people (WorldPop 2020), {ex['total_cropland_ha']:,} ha "
                   f"cropland. The 2023 census counts {census:,} people, so WorldPop totals are about "
                   f"{ex['total_people'] / census:.0%} of it; the scaled column multiplies by {k:.2f}, which assumes the "
                   f"shortfall is spread evenly. Raw model scores above 0.5 cover {ex['raw_share_score_above_0_5']:.0%} "
                   f"of pixels.")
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
    au = load_json("audit_checks.json") or {}
    if au.get("slope_coupling"):
        sl = au["slope_coupling"]
        st.subheader("Robustness: does the label slope mask inflate the score?")
        st.write("Flood labels exist only where slope < 5°, while dry samples include hills, and slope is a model "
                 "input. Re-scoring the same spatial-block CV on gentle terrain only shows the headline is not driven "
                 "by that shortcut:")
        st.dataframe(pd.DataFrame({
            "features": ["engineered + embeddings", "engineered only"],
            "ROC-AUC, all points": [sl["all_points"]["both"]["roc_auc"], sl["all_points"]["engineered"]["roc_auc"]],
            "PR-AUC, all points": [sl["all_points"]["both"]["pr_auc"], sl["all_points"]["engineered"]["pr_auc"]],
            f"ROC-AUC, slope < {sl['max_slope_deg']:g}° only": [sl["flat_terrain_only"]["both"]["roc_auc"], sl["flat_terrain_only"]["engineered"]["roc_auc"]],
            f"PR-AUC, slope < {sl['max_slope_deg']:g}° only": [sl["flat_terrain_only"]["both"]["pr_auc"], sl["flat_terrain_only"]["engineered"]["pr_auc"]],
        }), hide_index=True, width="stretch")
    ce = load_json("metrics_cross_event.json") or {}
    if ce.get("results"):
        st.subheader("Cross-event test: train on one flood, test on the other")
        r_ = pd.DataFrame(ce["results"])
        r_ = r_[r_.test == "event+space"].pivot_table(index=["train_event", "test_event"], columns="features",
                                                      values=["roc_auc", "pr_auc"]).round(3)
        r_.columns = [f"{a} {b}" for a, b in r_.columns]
        st.dataframe(r_.reset_index(), hide_index=True, width="stretch")
        g_ = ce.get("embedding_gain", {})
        st.write("PR-AUC gain from adding embeddings (95 % block-bootstrap interval): " + "; ".join(
            f"{k.replace('->', ' → ')}: {v['pr_auc_gain']:+.3f} {fmt_ci(v['ci95'], signed=True)}" for k, v in g_.items()) + ".")
        eo = au.get("event_overlap") or {}
        if eo:
            st.caption(f"The two label sets differ: {eo['flooded_2022_share_inside_swabi']:.0%} of 2022 flood samples lie in "
                       f"Swabi against {eo['flooded_2025_share_inside_swabi']:.0%} for 2025, only "
                       f"{eo['flooded_2025_within_1km_of_flooded_2022']:.0%} of 2025 flood samples lie within 1 km of a 2022 one, "
                       f"and 2022 also includes historical MODIS floods. This test therefore cannot separate poor "
                       f"transfer from differences in geography and label construction.")
    if va.get("flash_flood_scars_2025"):
        f = va["flash_flood_scars_2025"]; fa = va.get("ahp_flash_flood_scars_2025") or {}
        st.write(f"**Independent test — Gadoon 2025 flash-flood scars ({f['n_points']} points):** median ML percentile "
                 f"{f['median_percentile']}, {f['share_in_top20pct']:.0%} in top-20 % of Swabi" +
                 (f"; AHP: median {fa['median_percentile']}, {fa['share_in_top20pct']:.0%} in top-20 %." if fa else "."))
    if va.get("news_agent_points"):
        f = va["news_agent_points"]
        st.write(f"**Agent-extracted news locations ({f['n_points']} inside the Swabi stack):** median percentile "
                 f"{f['median_percentile']}, {f['share_in_top20pct']:.0%} in top-20 %. Both independent sources of hill "
                 f"flash-flood locations sit near the district median: the model ranks river and plain flooding.")
    fs = load_json("metrics_flash_screen.json") or {}
    if fs.get("factors"):
        st.subheader("Inside the hills: which factors separate flash-flood scars?")
        su = fs["setup"]
        st.write(f"No hill model was trained: the {su['scar_points']} scar points fall on {su['distinct_pixels']} distinct "
                 f"90 m pixels ({su['scar_pixels_in_hills']} in the hills, {su['blocks']} blocks of 5 km), too few and too "
                 f"clustered for spatial validation. Each factor is instead scored against the other hill pixels "
                 f"(AUC 0.5 = no signal; far from 0.5 in either direction = strong). The AHP overlay reaches AUC "
                 f"**{fs['ahp_auc']}** within the hills.")
        st.dataframe(pd.DataFrame(fs["factors"])[["factor", "auc", "direction", "scar_median", "hill_median"]].head(8),
                     hide_index=True, width="stretch")
        st.caption("Scars sit in valley floors: near channels, low HAND, low TPI, bare ground. One storm, one area; NDVI "
                   "separation is partly built into the scar definition. Descriptive, not a validated hill model.")
    ag = load_json("metrics_agent.json") or {}
    npv = load_csv("news_points_verified.csv")
    if ag:
        st.subheader("News-report agent")
        st.write(f"An LLM agent with tools (fetch article, geocode with OpenStreetMap, terrain check) read 10 reports of "
                 f"the 2025 floods and returned {ag['n_points']} distinct locations. All {ag['n_checked']} were checked on "
                 f"a map: precision {ag['precision']:.0%} (95 % interval {fmt_ci(ag.get('precision_ci95_wilson'), pct=True)}). "
                 f"This checks that each pin is at the named village, not that flooding occurred at that point.")
        if npv is not None:
            st.dataframe(npv[[c for c in ("place", "district", "event_type", "longitude", "latitude",
                                          "geocode_confidence", "verified", "source_url") if c in npv]],
                         hide_index=True, width="stretch")
    if wa:
        st.subheader("Water-stress forecast (temporal hold-out)")
        tbl = {"test MAE (2025–26)": wa["mean_mae"], "test skill vs climatology": wa["skill_vs_climatology"]}
        if wa.get("val_mean_mae"):
            tbl = {"validation MAE (2024)": wa["val_mean_mae"], **tbl}
        ci = wa.get("skill_ci95_cell_bootstrap") or {}
        tw = pd.DataFrame(tbl)
        if ci:
            tw["95 % interval of test skill"] = [fmt_ci(ci.get(f"skill_{k}")) if k != "climatology" else "reference"
                                                 for k in tw.index]
        tw.index = [FCST_NAME.get(k, k) for k in tw.index]
        st.dataframe(tw, width="stretch")
        sel = wa["selected_forecaster"]
        if wa.get("selected_on"):
            line = f"Forecaster selected on 2024 validation: **{FCST_NAME.get(sel, sel)}** (test reported once)"
        else:
            line = f"Forecaster used in the app: **{FCST_NAME.get(sel, sel)}**"
        nr = wa.get("best_without_rainfall")
        if wa.get("rain_missing_from") and nr:
            line += f"; today's forecast uses **{FCST_NAME.get(nr, nr)}** because recent rainfall is not yet published"
        line += f" · irrigated cells: {wa['share_irrigated']:.0%}"
        st.write(line)
        if ci.get("mae_xgboost_minus_lstm"):
            st.caption(f"Test MAE of XGBoost minus LSTM: 95 % interval {fmt_ci(ci['mae_xgboost_minus_lstm'], signed=True)} "
                       f"(negative = XGBoost better).")
        ts_ = wa.get("test_scores") or {}
        if "climatology" in ts_:
            ph = pd.DataFrame({k: {f"{h[1]} dekad{'s' if h[1] != '1' else ''} ahead":
                                   round(1 - v[h]["mae"] / ts_["climatology"][h]["mae"], 3) for h in v}
                               for k, v in ts_.items() if k != "climatology"}).T
            ph.index = [FCST_NAME.get(k, k) for k in ph.index]
            st.write("Test skill over climatology by lead time (the app uses the 1-dekad forecast):")
            st.dataframe(ph, width="stretch")
        if wa.get("lstm_val_mae_by_epoch"):
            ep = wa["lstm_val_mae_by_epoch"]
            st.caption(f"LSTM: lowest validation error after training round {int(np.argmin(ep)) + 1} of {len(ep)}; "
                       f"that checkpoint is the one evaluated.")
        if wa.get("rain_missing_from"):
            by = ", ".join(f"{FCST_SHORT.get(k, k)}: {v} cells" for k, v in (wa.get("current_forecast_by") or {}).items())
            st.caption(f"CHIRPS rainfall reaches Earth Engine months late and was not yet published from "
                       f"{wa['rain_missing_from']}. Those dekads count as missing (not as zero rain): evaluation windows "
                       f"that would use them are left out, and today's forecast comes from the best model without a "
                       f"rainfall input ({by}).")
        if wa.get("windows"):
            wi = wa["windows"]
            nq, nt = wa.get("cells_with_current_model_forecast"), wa.get("cells_total")
            cov = (f"All {nt:,} cells have a current model forecast." if nq is not None and nq == nt else
                   f"{nq} of {nt} cells have a current model forecast; the rest use climatology.")
            st.caption(f"Only windows of consecutive dekads are used ({wi['share_dropped_for_gaps']:.0%} dropped for data "
                       f"gaps); {wi['purged_at_split_dates']:,} windows whose targets crossed a split date were removed. "
                       + cov)
    figs = D / "figures"
    for name, cap in [("roc_pr_calibration", "ROC, precision–recall and calibration"),
                      ("featureset_comparison", "Engineered factors vs AlphaEarth embeddings"),
                      ("shap_summary", "SHAP feature effects"), ("water_forecast", "Water-stress forecast"),
                      ("eda_distributions", "Factor distributions"), ("cnn_training", "CNN training")]:
        if (figs / f"{name}.png").exists():
            st.image(str(figs / f"{name}.png"), caption=cap)

def water_limitation(wa_):
    txt = "Relative ET (AETI/RET) from FAO WaPOR v3 is a proxy for crop water stress. "
    if wa_:
        b = wa_["selected_forecaster"]
        ci = (wa_.get("skill_ci95_cell_bootstrap") or {}).get("skill_" + b)
        txt += (f"The selected forecaster, {FCST_SHORT.get(b, b)}, has a 2025–26 test skill of "
                f"{wa_['skill_vs_climatology'][b]:.2f} over climatology" + (f" (95 % interval {fmt_ci(ci)})" if ci else ""))
        if wa_.get("val_skill"):
            txt += f" but {wa_['val_skill'][b]:.2f} on 2024, so skill varies more between years than the interval shows"
        ts_ = wa_.get("test_scores") or {}
        if b in ts_ and "climatology" in ts_:
            sk = [1 - ts_[b][h]["mae"] / ts_["climatology"][h]["mae"] for h in ("h1", "h2", "h3")]
            txt += f"; skill falls from {sk[0]:.2f} one dekad ahead to {sk[2]:.2f} three dekads ahead"
        txt += ". "
        if wa_.get("rain_missing_from"):
            nr = wa_.get("best_without_rainfall", "climatology")
            txt += (f"Rainfall was not yet published from {wa_['rain_missing_from']}, so today's forecast uses "
                    f"{FCST_SHORT.get(nr, nr)}, with a test skill of {wa_['skill_vs_climatology'].get(nr, 0):.2f}. ")
    return txt + ("Anomalies (z) compare with only six seasons (2018–23), so values far outside ±3 mean 'outside the "
                  "2018–23 range' rather than a precise rarity. The irrigated / rain-fed split is a threshold on "
                  "pre-monsoon relative ET and has not been field-checked.")


with tab_lim:
    mt_ = load_json("metrics_tabular.json") or {}
    ce_ = load_json("metrics_cross_event.json") or {}
    va_ = load_json("metrics_validation.json") or {}
    ex_ = load_json("metrics_exposure.json") or {}
    au_ = load_json("audit_checks.json") or {}
    wa_ = load_json("metrics_water.json") or {}
    cc_ = mt_.get("conformal_cv") or {}
    g_ = ce_.get("embedding_gain") or {}
    rr = [r for r in ce_.get("results", []) if r["test"] == "event+space"]
    roc_rng = f"{min(r['roc_auc'] for r in rr):.2f}–{max(r['roc_auc'] for r in rr):.2f}" if rr else "n/a"
    sc_ = ex_.get("scenarios") or []
    ppl = [s_["expected_people"] for s_ in sc_]
    pop_ = au_.get("population") or {}
    scar = va_.get("flash_flood_scars_2025") or {}
    news = va_.get("news_agent_points") or {}
    st.markdown("Read these before acting on the ranking. Numbers come from the files under *Model evidence*.")
    items = [
        ("The flood model maps the footprint of known events; skill on a new event is unproven.",
         f"Spatial-CV ROC-AUC {mt_.get('random_vs_spatial', {}).get('spatial_cv', {}).get('roc_auc', float('nan')):.3f} "
         f"measures unseen places within the 2022 and 2025 events. Trained on one event and tested on the other "
         f"(new places too), ROC-AUC was {roc_rng}, and the embedding gain did not carry over ("
         + "; ".join(f"{k.replace('->', ' → ')}: {v['pr_auc_gain']:+.3f} {fmt_ci(v['ci95'], signed=True)}" for k, v in g_.items())
         + "). The two label sets differ in where they flooded and how they were built, and the model has no "
           "event-rainfall input."),
        ("Hills are outside the flood model's domain.",
         (HILL_NOTE + " ") + (f"Within Swabi, the Gadoon 2025 scar points have a median percentile of "
         f"{scar['median_percentile']:.0f} ({scar['share_in_top20pct']:.0%} in the top 20 %), and the news-reported places "
         f"{news['median_percentile']:.0f} ({news['share_in_top20pct']:.0%} in the top 20 %)." if scar and news else "")),
        ("Probabilities and exposure rest on an assumed flood prevalence.",
         f"Scores are rescaled to {ex_.get('prevalence_used', 0.05):.0%} of pixels flooding in an event like 2022/2025. "
         f"The model is overconfident, so expected people exposed only moves from {min(ppl):,} to {max(ppl):,} across "
         f"1–20 % prevalence. Report a range, not a single number." if ppl else "See Model evidence."),
        ("Population counts are estimates and likely low.",
         f"WorldPop 2020 sums to {pop_.get('pop_total_stack', 0):,} in the district, "
         f"{pop_.get('pop_vs_census_2023', float('nan')):.0%} of the 2023 census ({pop_.get('pop_census_2023', 0):,}). "
         f"A census-scaled column is shown for comparison only." if pop_ else "WorldPop 2020 is used for population."),
        ("Uncertainty classes are slightly under-covered.",
         f"Conformal sets target 90 % coverage; under spatial CV they reached {cc_.get('coverage', float('nan')):.1%} "
         f"(dry samples {cc_.get('coverage_dry', float('nan')):.1%}); the guarantee assumes exchangeable data, which "
         f"new places do not provide." if cc_ else "Conformal coverage is nominal."),
        ("The expert AHP overlay is weak on the plains.",
         "ROC-AUC 0.64 on the valley labels. Within the hills it ranks the scars well (AUC 0.96), consistent with its "
         "weight on low HAND and closeness to rivers, but that rests on one storm area."),
        ("Water stress and its forecast are approximate.", water_limitation(wa_)),
        ("Several evidence sets are small.",
         "Hill scars: 56 pixels in one area from one storm. News agent: 8 places (geocoding checked, flooding not). "
         "Treat both as indications, not validation."),
        ("Susceptibility is not a forecast.",
         "The map shows where flooding has been likely, not when. The tool supports, and does not replace, expert "
         "and local judgement. Prithvi and TerraMind fine-tuning were not done."),
    ]
    for i, (head, body) in enumerate(items, 1):
        st.markdown(f"**{i}. {head}** {body}")
    if au_.get("slope_coupling"):
        fl = au_["slope_coupling"]["flat_terrain_only"]["both"]
        st.info(f"Checked and not a problem: restricting the evaluation to gentle terrain leaves the headline unchanged "
                f"(ROC-AUC {fl['roc_auc']}, PR-AUC {fl['pr_auc']}), so the slope mask in the labels does not inflate it.")

with tab_about:
    st.markdown("""
**Swabi Water SDSS** ranks 1 km cells of Swabi District for two decisions: flood protection / early warning
and agricultural water support.

* **Flood susceptibility:** machine-learning models trained on Sentinel-1 flood maps of the 2022 and 2025 events
  across the Peshawar Valley, validated with spatial block cross-validation, compared with an AHP weighted overlay,
  and tested on Sentinel-2 scars of the August 2025 Gadoon cloudburst and on places named in news reports
  (extracted by an LLM agent with tools). Uncertainty from split-conformal prediction. Hill cells are flagged as
  outside the model's domain.
* **Water stress:** FAO WaPOR v3 relative evapotranspiration (AETI/RET), anomalies against 2018–23 climatology,
  irrigated vs rain-fed classification, and 1–3 dekad forecasts chosen on a 2024 validation year.
* **Decision support:** user-set weights (sliders or AHP pairwise comparison with consistency check), ranking,
  Monte Carlo weight sensitivity and downloadable decision brief.

Susceptibility shows *where* flooding is likely, not *when*. The tool supports, and does not replace, expert judgement.

Data: Copernicus Sentinel-1/2 and DEM, MERIT Hydro, CHIRPS, FAO WaPOR, ESA WorldCover, WorldPop, JRC GSW, SoilGrids,
Global Flood Database. The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.
""")
