"""Swabi Water SDSS — Streamlit app.

    streamlit run app/app.py

Pages: Overview · Priorities (map and ranking, robustness, cell details) · Evidence · Limitations · About.
Every number shown is read from the files in app/data, which src/build_app_data.py copies from outputs/.
"""
import html
import json
from pathlib import Path

import branca.colormap as bcm
import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from branca.element import MacroElement, Template
from folium.plugins import Fullscreen
from streamlit_folium import st_folium

D = Path(__file__).parent / "data"
st.set_page_config(page_title="Swabi Water SDSS", page_icon="💧", layout="wide")
if (D / "logo.svg").exists():
    st.logo(str(D / "logo.svg"), size="large")
st.markdown("""<style>
.sdss-kicker {text-transform: uppercase; letter-spacing: .07em; font-size: .78rem; font-weight: 600; color: #5B6B7F;}
.sdss-lead {font-size: 1.12rem; line-height: 1.5; color: #3D4B5C; max-width: 58rem;}
[data-testid="stMainBlockContainer"] {padding-top: 4.2rem;}
.sdss-w {margin: 0 0 .55rem 0; font-size: .88rem; color: #1B2733;}
.sdss-w .row {display: flex; justify-content: space-between; gap: .5rem;}
.sdss-w .bar {height: 6px; border-radius: 3px; background: #E3E9F1; margin-top: 3px;}
.sdss-w .bar span {display: block; height: 6px; border-radius: 3px; background: #1565C0;}
</style>""", unsafe_allow_html=True)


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


@st.cache_data
def load_json(name):
    p = D / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_ts():
    p = D / "water_ts.csv.gz"
    return pd.read_csv(p, parse_dates=["start"]) if p.exists() else None


FCST_LABEL = {"xgboost_lags": "XGBoost (relative ET and rainfall lags)",
              "xgboost_no_rain": "XGBoost without rainfall (rainfall not yet published)",
              "lstm": "LSTM", "persistence": "persistence (last value)",
              "climatology": "climatology (2018–23 average)"}
FCST_NAME = {"persistence": "Persistence", "climatology": "Climatology", "xgboost_lags": "XGBoost with rainfall",
             "xgboost_no_rain": "XGBoost without rainfall", "lstm": "LSTM"}
FCST_SHORT = {"xgboost_lags": "XGBoost with rainfall lags", "xgboost_no_rain": "XGBoost without rainfall",
              "lstm": "the LSTM", "persistence": "persistence", "climatology": "climatology"}
DRIVER = {"dist_water": "distance to surface water", "dist_river": "distance to river", "rain_mean": "mean rainfall",
          "upa_log": "upstream area", "tpi": "topographic position", "elev": "elevation", "slope": "slope",
          "sand": "soil sand", "clay": "soil clay", "spi_log": "stream power", "ndvi": "vegetation (NDVI)",
          "aspect_cos": "aspect", "aspect_sin": "aspect", "hand": "height above drainage", "twi": "wetness index",
          "land cover": "land cover", "AlphaEarth embedding": "AlphaEarth embedding"}


MODEL_NAME = {"LogReg": "Logistic regression", "RandomForest": "Random forest", "DecisionTree": "Decision tree",
              "SVM": "SVM (RBF)", "XGBoost": "XGBoost", "MLP": "MLP"}
FEATURE_NAME = {"both": "engineered factors + embeddings", "engineered": "engineered factors",
                "embedding": "AlphaEarth embeddings"}


def drivers_text(s):
    if not isinstance(s, str):
        return ""
    return ", ".join(dict.fromkeys(DRIVER.get(x.strip(), x.strip()) for x in s.split(",")))


def fmt_ci(ci, pct=False, signed=False):
    if not ci or ci[0] is None:
        return "n/a"
    f = (lambda v: f"{v:+.0%}") if (pct and signed) else (lambda v: f"{v:.0%}") if pct else \
        (lambda v: f"{v:+.3f}") if signed else (lambda v: f"{v:.3f}")
    return f"[{f(ci[0])}, {f(ci[1])}]"


def season(window):
    """'07-01 to 09-10' -> '1 Jul–10 Sep'."""
    try:
        a, b = (pd.Timestamp(f"2000-{d.strip()}") for d in window.split(" to "))
        return f"{a.day} {a:%b}–{b.day} {b:%b}"
    except Exception:
        return window


CELLS = load_cells()


def _c(new, old):
    return new if new in CELLS else old


# criterion: (column, sign, slider label, default weight, short name)
DECISIONS = {
    "Flood protection & early warning": {
        "susceptibility": (_c("flood_prob_cal", "flood_prob"), 1, "Calibrated flood probability (mean)", 5, "flood probability"),
        "people": (_c("pop_expected", "pop_exposed"), 1, "Expected people exposed", 4, "people exposed"),
        "cropland": (_c("crop_expected_ha", "crop_exposed_ha"), 1, "Expected cropland (ha) flooded", 2, "cropland exposed"),
        "uncertainty": ("share_uncertain", 1, "Share of pixels the model is unsure about", 0, "model uncertainty"),
    },
    "Agricultural water support": {
        "stress_now": ("z_now", -1, "Current water stress (relative-ET anomaly)", 4, "stress now"),
        "stress_fcst": ("z_fcst_next", -1, "Forecast stress next dekad", 3, "forecast stress"),
        "rainfed": ("rainfed", 1, "Rain-fed (not canal-irrigated)", 3, "rain-fed"),
        "cropland": ("crop_ha", 1, "Cropland area (ha)", 2, "cropland area"),
    },
}
DEC_NAMES = list(DECISIONS)
DEC_META = {
    DEC_NAMES[0]: {"slug": "flood", "short": "Flood protection", "icon": ":material/flood:",
                   "ramp": ["#fff1de", "#fdc089", "#ea5a3f", "#930000"],
                   "what": "Where should flood protection and early-warning effort go first?",
                   "how": "Ranks cells by calibrated flood probability, expected people and cropland flooded, and "
                          "model uncertainty."},
    DEC_NAMES[1]: {"slug": "water", "short": "Water support", "icon": ":material/water_drop:",
                   "ramp": ["#fffcd6", "#feca5d", "#e56910", "#792b05"],
                   "what": "Where should agricultural water support go first?",
                   "how": "Ranks cropland cells by current and forecast water stress (FAO WaPOR relative "
                          "evapotranspiration), rain-fed status and cropland area."},
}
RI = {2: 0, 3: 0.58, 4: 0.90, 5: 1.12}
SCALE = ["9", "7", "5", "3", "1", "1/3", "1/5", "1/7", "1/9"]
VAL = {"9": 9, "7": 7, "5": 5, "3": 3, "1": 1, "1/3": 1 / 3, "1/5": 1 / 5, "1/7": 1 / 7, "1/9": 1 / 9}
AOA_LAYER = "Where the flood model extrapolates (purple)"
BG_LAYERS = {"None": None, "ML susceptibility (relative score)": "susceptibility", "AHP susceptibility": "ahp",
             "Conformal class (blue low · yellow uncertain · red high)": "conformal", AOA_LAYER: "aoa"}
BASEMAPS = {                     # providers that need no API key (CARTO tiles now do)
    "Light": ("Esri.WorldGrayCanvas", None),
    "Streets": ("OpenStreetMap", None),
    "Satellite": ("Esri.WorldImagery", None),
}


def norm_matrix(df, crit):
    cols = {}
    for k, (col, sign, *_rest) in crit.items():
        v = df[col].astype(float) if col in df else pd.Series(np.nan, index=df.index)
        r = v.rank(pct=True)
        cols[k] = (r if sign > 0 else 1 - r).fillna(0)
    return pd.DataFrame(cols)


def ahp(M):
    vals, vecs = np.linalg.eig(M)
    i = np.argmax(vals.real)
    w = np.abs(vecs[:, i].real); w = w / w.sum()
    n = len(M)
    cr = max(0.0, ((vals[i].real - n) / (n - 1)) / RI[n]) if RI.get(n) else 0.0
    return w, cr


N_HILL = int(CELLS["hill_cell"].sum()) if "hill_cell" in CELLS else None
HILL_NOTE = (f"{N_HILL} of {len(CELLS):,} cells ({N_HILL / len(CELLS):.0%}) are mostly steep (at least half their pixels "
             f"have slope ≥ 5°). The flood labels count only gentle terrain as floodable, so the flood model cannot "
             f"assess these cells: a low flood score there is not evidence of safety. The deadly Gadoon cloudburst of "
             f"August 2025 struck this kind of terrain." if N_HILL is not None else "")


def cross_event_range():
    rr = [r for r in (load_json("metrics_cross_event.json") or {}).get("results", []) if r["test"] == "event+space"]
    return (min(r["roc_auc"] for r in rr), max(r["roc_auc"] for r in rr)) if rr else None


def kicker(text):
    st.markdown(f'<div class="sdss-kicker">{html.escape(text)}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- map helpers
TOOLTIP_CSS = ("background-color: #FFFFFF; border: 1px solid #DCE3EC; border-radius: 6px; "
               "box-shadow: 0 2px 6px rgba(0,0,0,.15); font-family: system-ui, 'Segoe UI', Roboto, sans-serif; "
               "font-size: 13px; padding: 6px 8px;")


def swatch_box(fill="transparent", border="#0B1F33", width=2.4, dash=False, opacity=1.0):
    return (f'<span style="display:inline-block;width:18px;height:14px;background:{fill};opacity:{opacity};'
            f'border:{width}px {"dashed" if dash else "solid"} {border};border-radius:2px"></span>')


def swatch_ramp(colors):
    return (f'<span style="display:inline-block;width:96px;height:11px;border-radius:2px;'
            f'background:linear-gradient(90deg,{",".join(colors)})"></span>')


def swatch_dot(color):
    return (f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:{color};'
            f'border:2px solid #FFFFFF;box-shadow:0 0 0 1px #0B1F33"></span>')


def add_legend(m, title, rows):
    body = "".join(f'<div class="lg-row"><span class="lg-sw">{sw}</span><span>{html.escape(lbl)}</span></div>'
                   for sw, lbl in rows)
    tpl = ("{% macro html(this, kwargs) %}"
           f'<div class="sdss-legend"><div class="lg-title">{html.escape(title)}</div>{body}</div>'
           "<style>.sdss-legend{position:absolute;z-index:9999;bottom:30px;right:12px;background:rgba(255,255,255,.95);"
           "padding:9px 12px;border-radius:8px;box-shadow:0 1px 5px rgba(0,0,0,.25);max-width:270px;"
           "font:13px/1.35 system-ui,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#1B2733}"
           ".sdss-legend .lg-title{font-weight:600;margin-bottom:5px}"
           ".sdss-legend .lg-row{display:flex;align-items:center;gap:8px;margin:4px 0}"
           ".sdss-legend .lg-sw{flex:0 0 auto;display:inline-flex}</style>"
           "{% endmacro %}")
    macro = MacroElement()
    macro._template = Template(tpl)
    m.get_root().add_child(macro)


def base_map(basemap):
    b = CELLS.total_bounds
    tiles, attr = BASEMAPS.get(basemap, BASEMAPS["Light"])
    m = folium.Map(location=[(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], zoom_start=10, tiles=None)
    folium.TileLayer(tiles, attr=attr, name=basemap, control=False).add_to(m)
    m.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
    Fullscreen(position="topleft", title="Full screen", title_cancel="Exit full screen").add_to(m)
    scale = MacroElement()                       # metric scale bar only
    scale._template = Template("{% macro script(this, kwargs) %}L.control.scale({imperial: false, position: 'bottomleft'})"
                               ".addTo(" + m.get_name() + ");{% endmacro %}")
    m.add_child(scale)
    return m


def tooltip_frame(c, decision):
    """Readable, pre-formatted hover fields (the map shows these strings as they are)."""
    t = pd.DataFrame({"cell_id": c["cell_id"], "Rank": c["rank"].astype(int).astype(str),
                      "Priority score": c["score"].map(lambda v: f"{v:.2f}")}, index=c.index)
    num = lambda col, f: c[col].map(lambda v: f.format(v) if pd.notna(v) else "–") if col in c else None
    if decision == DEC_NAMES[0]:
        extra = {"Flood probability": num("flood_prob_cal", "{:.3f}"), "Expected people": num("pop_expected", "{:,.0f}"),
                 "Expected cropland (ha)": num("crop_expected_ha", "{:,.1f}"),
                 "Uncertain share": num("share_uncertain", "{:.0%}"), "Steep ground": num("steep_share", "{:.0%}"),
                 "Main drivers": c["top_drivers"].map(drivers_text) if "top_drivers" in c else None}
    else:
        extra = {"Anomaly now (z)": num("z_now", "{:+.2f}"), "Forecast anomaly (z)": num("z_fcst_next", "{:+.2f}"),
                 "Status": c["irrigated"].map(lambda v: "–" if pd.isna(v) else ("irrigated" if v else "rain-fed"))
                 if "irrigated" in c else None,
                 "Cropland (ha)": num("crop_ha", "{:,.0f}"), "Latest data": num("date_now", "{}")}
    for k, v in extra.items():
        if v is not None:
            t[k] = v
    return t


def build_priority_map(cells, topset, decision, top_k, show_hills, basemap, png, ov):
    """Folium map of the priority score with outlines, optional background raster, news places and a legend."""
    flood = decision == DEC_NAMES[0]
    m = base_map(basemap)
    if png:
        folium.raster_layers.ImageOverlay(str(D / f"{png}.png"), bounds=ov[png], opacity=0.8,
                                          name=next(k for k, v in BG_LAYERS.items() if v == png)).add_to(m)
    ramp = DEC_META[decision]["ramp"]
    cmap = bcm.LinearColormap(ramp, vmin=float(cells.score.min()), vmax=float(cells.score.max()))
    tt = tooltip_frame(cells, decision)
    g = gpd.GeoDataFrame(tt.assign(_score=cells["score"].round(4), _top=cells.cell_id.isin(topset),
                                   _hill=cells["hill_cell"] if (show_hills and "hill_cell" in cells) else False),
                         geometry=cells.geometry, crs=cells.crs)
    g = g.sort_values(["_top", "_hill"]).reset_index(drop=True)      # priority cells drawn last: outlines on top
    fields = [c for c in tt.columns if c != "cell_id"]
    fill_op = 0.15 if png else 0.72

    def style(f):
        p = f["properties"]
        if p["_top"]:
            return {"fillColor": cmap(p["_score"]), "fillOpacity": fill_op, "color": "#0B1F33", "weight": 2.4}
        if p["_hill"]:
            return {"fillColor": cmap(p["_score"]), "fillOpacity": fill_op, "color": "#6B7785", "weight": 0.8,
                    "dashArray": "2 3"}
        return {"fillColor": cmap(p["_score"]), "fillOpacity": fill_op, "color": "#FFFFFF", "weight": 0.3}

    folium.GeoJson(g.to_json(), name="Priority score", style_function=style,
                   highlight_function=lambda f: {"weight": 3, "color": "#1565C0"},
                   tooltip=folium.GeoJsonTooltip(fields=fields, aliases=[f"{x}:" for x in fields], sticky=True,
                                                 style=TOOLTIP_CSS)).add_to(m)
    npv = load_csv("news_points_verified.csv")
    if flood and npv is not None and {"longitude", "latitude"} <= set(npv.columns):
        fg = folium.FeatureGroup(name="Places named in 2025 flood reports", show=True)
        ok = npv["verified"].astype(str).isin(["1", "True", "true"]) if "verified" in npv else pd.Series(True, index=npv.index)
        for _, r in npv[ok].iterrows():
            folium.CircleMarker([r.latitude, r.longitude], radius=6, color="#FFFFFF", weight=2, fill=True,
                                fill_color="#0B1F33", fill_opacity=1,
                                tooltip=f"{html.escape(str(r.place))} — {html.escape(str(r.event_type))} flood "
                                        f"(news report)").add_to(fg)
        fg.add_to(m)
        folium.LayerControl(position="topright", collapsed=True).add_to(m)

    rows = [(swatch_ramp(ramp), "Priority score (low → high)"), (swatch_box(), f"Top {top_k} priority cells")]
    if show_hills and N_HILL:
        rows.append((swatch_box(border="#6B7785", width=1.4, dash=True), "Hill cell, outside the flood model's domain"))
    if flood and npv is not None:
        rows.append((swatch_dot("#0B1F33"), "Place named in a 2025 flood report"))
    if png in ("susceptibility", "ahp"):
        rows.append((swatch_ramp(["#ffffcc", "#fec05b", "#f54026", "#800026"]),
                     ("ML" if png == "susceptibility" else "AHP") + " susceptibility (low → high)"))
    elif png == "conformal":
        rows += [(swatch_box("#313695", "#313695", 1), "Conformal class: low risk"),
                 (swatch_box("#fffebe", "#B8B07A", 1), "Conformal class: uncertain"),
                 (swatch_box("#a50026", "#a50026", 1), "Conformal class: high risk")]
    elif png == "aoa":
        rows.append((swatch_box("#5e3c99", "#5e3c99", 1, opacity=0.8), "Outside the area of applicability"))
    add_legend(m, DEC_META[decision]["short"], rows)
    return m, npv


# --------------------------------------------------------------------------- decision state
def decision_controls():
    """Decision switch (main area) and weights (sidebar). Values persist across pages."""
    st.session_state.setdefault("w_decision", DEC_NAMES[0])
    decision = st.segmented_control(
        "Decision", DEC_NAMES, key="w_decision", required=True, persist_state="session",
        format_func=lambda d: f"{DEC_META[d]['icon']} {d}", label_visibility="collapsed")
    meta = DEC_META[decision]
    crit = {k: v for k, v in DECISIONS[decision].items() if v[0] in CELLS}
    keys = list(crit)
    with st.sidebar:
        st.subheader("Weights")
        st.caption(f"How much each criterion counts for **{meta['short'].lower()}**.")
        st.session_state.setdefault("w_mode", "Sliders")
        mode = st.radio("How to set weights", ["Sliders", "AHP pairwise comparison"], key="w_mode",
                        horizontal=True, persist_state="session")
        if mode == "Sliders":
            raw = []
            for k in keys:
                sk = f"w_{meta['slug']}_{k}"
                st.session_state.setdefault(sk, crit[k][3])
                raw.append(st.slider(crit[k][2], 0, 10, key=sk, persist_state="session"))
            raw = np.array(raw, float)
            w = raw / raw.sum() if raw.sum() else np.ones(len(keys)) / len(keys)
            cr = None
        else:
            st.caption("How much more important is the left criterion than the right one?")
            M = np.ones((len(keys), len(keys)))
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    pk = f"w_p_{meta['slug']}_{i}_{j}"
                    st.session_state.setdefault(pk, "1")
                    s = st.select_slider(f"{crit[keys[i]][4].capitalize()} vs {crit[keys[j]][4]}", SCALE, key=pk,
                                         persist_state="session")
                    M[i, j] = VAL[s]; M[j, i] = 1 / VAL[s]
            w, cr = ahp(M)
            (st.success if cr <= 0.1 else st.warning)(
                f"Consistency ratio {cr:.3f} " + ("(acceptable)" if cr <= 0.1 else "(> 0.1 — revise judgements)"))
        st.markdown("**Resulting weights**")
        st.markdown("".join(
            f'<div class="sdss-w"><div class="row"><span>{html.escape(crit[k][4].capitalize())}</span>'
            f'<b>{v:.2f}</b></div><div class="bar"><span style="width:{100 * v:.1f}%"></span></div></div>'
            for k, v in zip(keys, w)), unsafe_allow_html=True)
        st.divider()
        st.session_state.setdefault("w_top_k", 25)
        top_k = st.slider("Number of priority cells", 5, 100, step=5, key="w_top_k", persist_state="session")
        show_hills = False
        if decision == DEC_NAMES[0] and N_HILL:
            st.session_state.setdefault("w_hills", True)
            show_hills = st.checkbox("Outline hill cells (outside the flood model's domain)", key="w_hills",
                                     persist_state="session")
        st.page_link(PAGES["limitations"], label="Read the limitations before using the ranking",
                     icon=":material/warning:")
    return decision, crit, keys, w, cr, top_k, show_hills


def score(decision, crit, w, top_k):
    c = CELLS.copy()
    X = norm_matrix(c, crit)
    c["score"] = X.values @ w
    c["rank"] = c["score"].rank(ascending=False, method="first").astype(int)
    return c, X, c.nsmallest(top_k, "rank")


# --------------------------------------------------------------------------- pages
def page_overview():
    kicker("Swabi District · Khyber Pakhtunkhwa · Pakistan")
    st.title("Too much and too little water")
    st.markdown(f'<p class="sdss-lead">A GeoAI spatial decision support system that ranks {len(CELLS):,} one-kilometre '
                f'cells of Swabi for two decisions, shows how robust each ranking is, and states the evidence and '
                f'limits behind it.</p>', unsafe_allow_html=True)
    st.write("")
    cols = st.columns(2, gap="medium")
    for col, d in zip(cols, DEC_NAMES):
        meta = DEC_META[d]
        with col.container(border=True):
            st.subheader(f"{meta['icon']} {d}", anchor=False)
            st.markdown(f"**{meta['what']}**  \n{meta['how']}")
            if st.button(f"Open {meta['short'].lower()} priorities", key=f"go_{meta['slug']}", type="primary",
                         icon=":material/arrow_forward:"):
                st.session_state["w_decision"] = d
                st.switch_page(PAGES["priorities"])

    st.write("")
    kicker("Headline numbers")
    mt = load_json("metrics_tabular.json") or {}
    pl = load_json("metrics_population_layers.json") or {}
    wa = load_json("metrics_water.json") or {}
    m = st.columns(4)
    m[0].metric("Cells ranked", f"{len(CELLS):,}", border=True, help="1 km grid over Swabi District")
    rv = (mt.get("random_vs_spatial") or {}).get("spatial_cv") or {}
    if rv:
        m[1].metric("Flood model ROC-AUC", f"{rv['roc_auc']:.3f}", border=True,
                    help="XGBoost on engineered factors and AlphaEarth embeddings, scored on unseen 10 km blocks "
                         "(spatial cross-validation) within the 2022 and 2025 floods")
    rng = pl.get("census_scaled_expected_people_across_layers")
    if rng:
        m[2].metric("Expected exposure", f"{rng[0] / 1000:.0f}k–{rng[1] / 1000:.0f}k", border=True,
                    help=f"Expected people exposed, census-scaled: {rng[0]:,} with GHS-POP to {rng[1]:,} with WorldPop, "
                         f"at an assumed {pl['prevalence']:.0%} flood prevalence")
    if wa:
        b = wa["selected_forecaster"]
        m[3].metric("Water-stress forecast skill", f"{wa['skill_vs_climatology'][b]:.2f}", border=True,
                    help=f"{FCST_NAME.get(b, b)}, 1–3 dekads ahead, 2025–26 test, relative to climatology "
                         f"(0 = no better than the seasonal average)")

    st.write("")
    kicker("How to use it")
    steps = st.columns(3, gap="medium")
    for col, (icon, head, body) in zip(steps, [
            (":material/tune:", "1. Set the decision and weights",
             "Choose flood protection or water support, then weight the criteria with sliders or AHP pairwise "
             "comparison."),
            (":material/map:", "2. Read the priority map",
             "See the top-ranked cells, test how stable they are when the weights shift, and open any cell for "
             "its details."),
            (":material/fact_check:", "3. Check the evidence and limits",
             "Every model result and its limits are on the Evidence and Limitations pages; the decision brief "
             "download carries the caveats.")]):
        with col.container(border=True):
            st.markdown(f"**{icon} {head}**")
            st.caption(body)

    st.write("")
    da = ((load_json("metrics_design_accuracy.json") or {}).get("spatial_cv") or {}).get("design_weighted") or {}
    ce = cross_event_range()
    pts = []
    if ce:
        pts.append(f"The flood model maps the footprint of the 2022 and 2025 floods well, but trained on one flood and "
                   f"tested on the other its ROC-AUC was {ce[0]:.2f}–{ce[1]:.2f}: skill on a new event is unproven.")
    if N_HILL:
        pts.append(f"{N_HILL} hill cells ({N_HILL / len(CELLS):.0%}) are outside the flood model's domain; a low flood "
                   f"score there is not evidence of safety.")
    if da:
        pts.append(f"At the valley's true flood share about {da['precision_at_0_5']:.0%} of cells flagged as flooded "
                   f"actually flooded: use the map to rank cells, not to count flooded ones.")
    with st.container(border=True):
        st.markdown("**:material/warning: Read before using the rankings**")
        st.markdown("\n".join(f"- {p}" for p in pts))
        st.page_link(PAGES["limitations"], label="All limitations, with the numbers behind them",
                     icon=":material/arrow_forward:")


def page_priorities():
    decision, crit, keys, w, cr, top_k, show_hills = decision_controls()
    cells, X, top = score(decision, crit, w, top_k)
    topset = set(top.cell_id)
    flood = decision == DEC_NAMES[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Decision cells (1 km)", f"{len(cells):,}", border=True)
    c2.metric("Priority cells", top_k, border=True)
    if flood:
        if "pop_expected" in cells:
            c3.metric("Expected people exposed", f"{top.pop_expected.sum():,.0f}", border=True,
                      help="Sum over the priority cells, at the assumed flood prevalence (WorldPop 2020)")
        elif "pop_exposed" in cells:
            c3.metric("People in high-risk pixels", f"{top.pop_exposed.sum():,.0f}", border=True,
                      help="Sum over the priority cells")
    elif "rainfed" in cells:
        c3.metric("Rain-fed among priority cells", f"{int(top.rainfed.fillna(0).sum())} of {top_k}", border=True)
    if "crop_ha" in cells:
        c4.metric("Cropland in priority cells", f"{top.crop_ha.sum():,.0f} ha", border=True)

    tab_map, tab_sens, tab_cell = st.tabs([":material/map: Map and ranking", ":material/tune: Robustness",
                                           ":material/location_on: Cell details"])
    with tab_map:
        priorities_map(cells, top, topset, decision, crit, keys, w, cr, top_k, show_hills)
    with tab_sens:
        robustness(cells, X, w, topset, top_k)
    with tab_cell:
        cell_details(cells, top, topset)


def priorities_map(cells, top, topset, decision, crit, keys, w, cr, top_k, show_hills):
    flood = decision == DEC_NAMES[0]
    ov = load_json("overlays.json") or {}
    a, b = st.columns([1, 2], vertical_alignment="bottom")
    st.session_state.setdefault("w_basemap", "Light")
    basemap = a.segmented_control("Basemap", list(BASEMAPS), key="w_basemap", required=True, persist_state="session")
    options = [k for k, v in BG_LAYERS.items() if v is None or (v in ov and (D / f"{v}.png").exists())]
    st.session_state.setdefault("w_bg", "None")
    if st.session_state["w_bg"] not in options:
        st.session_state["w_bg"] = "None"
    overlay = b.selectbox("Background layer", options, key="w_bg", persist_state="session")
    png = BG_LAYERS.get(overlay)

    m, npv = build_priority_map(cells, topset, decision, top_k, show_hills, basemap, png, ov)

    out = st_folium(m, height=620, use_container_width=True, returned_objects=["last_active_drawing"],
                    key=f"map_{DEC_META[decision]['slug']}")
    if out and out.get("last_active_drawing"):
        st.session_state["cell"] = out["last_active_drawing"]["properties"]["cell_id"]
    st.caption("Hover a cell for its details; click it to open it in the Cell details tab."
               + (" Purple = pixels outside the flood model's area of applicability (unlike any training point, see "
                  "Limitations)." if png == "aoa" else ""))
    if flood and N_HILL:
        st.warning(HILL_NOTE, icon=":material/landslide:")

    cols = ["rank", "cell_id", "score"] + [crit[k][0] for k in keys] + \
           ([c for c in ("share_high", "share_uncertain", "top_drivers") if c in cells] if flood else []) + \
           (["hill_cell"] if flood and "hill_cell" in cells else []) + \
           (["fcst_source"] if not flood and "fcst_source" in cells else [])
    table = top.sort_values("rank")[list(dict.fromkeys(cols))].round(3)
    for c in ("pop_exposed", "crop_exposed_ha", "crop_ha", "pop_expected", "crop_expected_ha"):
        if c in table:
            table[c] = table[c].round(0)
    view = table.copy()
    if "top_drivers" in view:
        view["top_drivers"] = view["top_drivers"].map(drivers_text)
    if "fcst_source" in view:
        view["fcst_source"] = view["fcst_source"].map(lambda v: FCST_NAME.get(v, v) if isinstance(v, str) else "")
    if "rainfed" in view:
        view["rainfed"] = view["rainfed"].map(lambda v: None if pd.isna(v) else bool(v))
    for c in ("share_uncertain", "share_high"):
        if c in view:
            view[c] = view[c] * 100
    cc = st.column_config
    st.subheader(f"Top {top_k} cells")
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "rank": cc.NumberColumn("Rank", format="%d", width="small"),
        "cell_id": cc.TextColumn("Cell"),
        "score": cc.ProgressColumn("Priority score", min_value=0.0, max_value=1.0, format="%.2f"),
        "flood_prob_cal": cc.NumberColumn("Flood probability", format="%.3f"),
        "flood_prob": cc.NumberColumn("Flood score", format="%.3f"),
        "pop_expected": cc.NumberColumn("Expected people", format="localized"),
        "pop_exposed": cc.NumberColumn("People in high-risk pixels", format="localized"),
        "crop_expected_ha": cc.NumberColumn("Expected cropland (ha)", format="localized"),
        "crop_exposed_ha": cc.NumberColumn("Cropland in high-risk pixels (ha)", format="localized"),
        "share_uncertain": cc.NumberColumn("Uncertain share", format="%.0f%%"),
        "share_high": cc.NumberColumn("High-risk share", format="%.0f%%"),
        "top_drivers": cc.TextColumn("Main drivers (SHAP)", width="medium"),
        "hill_cell": cc.CheckboxColumn("Hill cell"),
        "z_now": cc.NumberColumn("Anomaly now (z)", format="%+.2f"),
        "z_fcst_next": cc.NumberColumn("Forecast anomaly (z)", format="%+.2f"),
        "rainfed": cc.CheckboxColumn("Rain-fed"),
        "crop_ha": cc.NumberColumn("Cropland (ha)", format="localized"),
        "fcst_source": cc.TextColumn("Forecast from")})

    brief = [f"# Decision brief — {decision}", "",
             "Weights: " + ", ".join(f"{crit[k][2]} = {v:.2f}" for k, v in zip(keys, w)),
             f"Consistency ratio: {cr:.3f}" if cr is not None else "", "",
             f"Top {top_k} of {len(cells)} 1-km cells:", ""]
    brief += [f"{r['rank']}. {r['cell_id']} — score {r['score']:.2f}" +
              (f"; drivers: {r['top_drivers']}" if "top_drivers" in r and isinstance(r.get("top_drivers"), str) else "")
              for _, r in table.iterrows()]
    brief += ["", "## Caveats (see the Limitations page of the app)", ""]
    if flood:
        pr_ = (load_json("metrics_population_layers.json") or {}).get("census_scaled_expected_people_across_layers")
        brief += ["* Flood scores reflect river and plain flooding of the 2022 and 2025 events; skill across events is unproven.",
                  "* " + HILL_NOTE if HILL_NOTE else "",
                  "* Probabilities and exposure rest on an assumed flood prevalence; population is a WorldPop 2020 estimate"
                  + (f" (expected people exposed, census-scaled: {pr_[0]:,} with GHS-POP 2020 to {pr_[1]:,} with WorldPop)."
                     if pr_ else ".")]
    else:
        wc_ = (load_json("metrics_wapor_check.json") or {}).get("all_cells") or {}
        brief += ["* Water stress uses FAO WaPOR relative ET; the forecast has modest skill over climatology.",
                  (f"* WaPOR's month-to-month anomalies agree only weakly with MODIS MOD16 (median correlation "
                   f"{wc_['anomaly_r_quartiles'][1]:.2f} per cell), so treat single-cell anomalies with caution."
                   if wc_ else ""),
                  "* The irrigated / rain-fed split is a threshold on pre-monsoon relative ET and has not been field-checked."]
    brief += ["* The ranking supports, and does not replace, expert and local judgement."]
    with st.container(horizontal=True):
        st.download_button("Ranking (CSV)", table.to_csv(index=False), "priority_ranking.csv",
                           icon=":material/download:", width="content")
        st.download_button("Decision brief", "\n".join(brief), "decision_brief.md",
                           icon=":material/description:", width="content")


def robustness(cells, X, w, topset, top_k):
    st.markdown("How robust is the ranking if the weights were somewhat different? Weights are redrawn "
                "many times around your choice (Dirichlet sampling); each cell's stability is the share of "
                "draws in which it stays in the priority set.")
    a, b = st.columns(2)
    st.session_state.setdefault("w_kappa", 40)
    st.session_state.setdefault("w_nsim", 500)
    kappa = a.slider("Confidence in the weights (higher = smaller perturbations)", 5, 200, key="w_kappa",
                     persist_state="session")
    n = b.slider("Number of simulations", 100, 2000, step=100, key="w_nsim", persist_state="session")
    rng = np.random.default_rng(0)
    W = rng.dirichlet(np.maximum(w * kappa, 0.05), size=n)
    S = W @ X.values.T
    kth = np.sort(S, axis=1)[:, -top_k][:, None]
    stab = (S >= kth).mean(0)
    cells["stability"] = stab
    s1, s2, s3 = st.columns(3)
    s1.metric("Priority cells stable in ≥ 90 % of draws", int((stab[cells.cell_id.isin(topset)] >= 0.9).sum()), border=True)
    s2.metric("Priority cells stable in < 50 % of draws", int((stab[cells.cell_id.isin(topset)] < 0.5).sum()), border=True)
    s3.metric("Other cells entering top set in ≥ 25 % of draws",
              int(((stab >= 0.25) & ~cells.cell_id.isin(topset)).sum()), border=True)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        m2 = base_map(st.session_state.get("w_basemap", "Light"))
        blues = ["#eef5fc", "#a6cee4", "#3b8bc2", "#083c7d"]
        cm2 = bcm.LinearColormap(blues, vmin=0, vmax=1)
        g = gpd.GeoDataFrame({"Cell": cells.cell_id, "Rank": cells["rank"].astype(str),
                              "Stability": cells.stability.map(lambda v: f"{v:.0%}"), "_s": cells.stability.round(4)},
                             geometry=cells.geometry, crs=cells.crs)
        folium.GeoJson(g.to_json(),
                       style_function=lambda f: {"fillColor": cm2(f["properties"]["_s"]), "weight": 0.3,
                                                 "color": "#FFFFFF", "fillOpacity": 0.75},
                       tooltip=folium.GeoJsonTooltip(["Cell", "Rank", "Stability"], aliases=["Cell:", "Rank:", "Stability:"],
                                                     sticky=True, style=TOOLTIP_CSS)).add_to(m2)
        add_legend(m2, "Robustness", [(swatch_ramp(blues), "Chance of staying in the priority set (0 → 100 %)")])
        st_folium(m2, height=480, use_container_width=True, returned_objects=[], key="sens")
    with right:
        st.dataframe(cells.loc[stab > 0.05, ["cell_id", "rank", "score", "stability"]]
                     .sort_values("stability", ascending=False).head(top_k * 2),
                     hide_index=True, width="stretch", height=480, column_config={
                         "cell_id": st.column_config.TextColumn("Cell"),
                         "rank": st.column_config.NumberColumn("Rank", format="%d"),
                         "score": st.column_config.NumberColumn("Score", format="%.3f"),
                         "stability": st.column_config.ProgressColumn("Stability", min_value=0.0, max_value=1.0,
                                                                      format="percent")})


def cell_details(cells, top, topset):
    ids = list(top.sort_values("rank").cell_id) + [c for c in cells.cell_id if c not in topset]
    default = st.session_state.get("cell", ids[0])
    cid = st.selectbox("Cell (priority cells first; or click a cell on the map)", ids,
                       index=ids.index(default) if default in ids else 0)
    r = cells[cells.cell_id == cid].iloc[0]
    st.caption(f"Rank {int(r['rank'])} of {len(cells):,} for the current decision and weights · priority score "
               f"{r['score']:.2f}")
    if "hill_cell" in r and bool(r["hill_cell"]):
        st.warning(f"Hill cell: {r['steep_share']:.0%} of its pixels have slope ≥ 5°. The flood model cannot assess "
                   f"flash floods here, so its low flood score is not evidence of safety.", icon=":material/landslide:")
    if "share_outside_aoa" in r and pd.notna(r["share_outside_aoa"]) and r["share_outside_aoa"] > 0.5:
        st.warning(f"{r['share_outside_aoa']:.0%} of this cell lies outside the flood model's area of applicability: "
                   f"its terrain and land cover are unlike any training point, so its flood score is an extrapolation.")
    a, bcol = st.columns(2, gap="medium")
    with a.container(border=True):
        st.subheader(":material/flood: Flood")
        main = [("Flood probability", "flood_prob_cal", "{:.3f}", "Calibrated flood probability, mean over the cell"),
                ("Expected people", "pop_expected", "{:,.0f}", "Expected people exposed (WorldPop 2020)"),
                ("Expected cropland", "crop_expected_ha", "{:.1f} ha", "Expected cropland flooded"),
                ("High-risk share", "share_high", "{:.0%}", "Share of pixels in the conformal high-risk class"),
                ("Uncertain share", "share_uncertain", "{:.0%}", "Share of pixels in the conformal uncertain class"),
                ("AHP susceptibility", "ahp", "{:.2f}", "Expert weighted overlay, 0–1")]
        grid = st.columns(3)
        for i, (lbl, col, fmt, hlp) in enumerate([x for x in main if x[1] in r and pd.notna(r[x[1]])]):
            grid[i % 3].metric(lbl, fmt.format(r[col]), help=hlp)
        if isinstance(r.get("top_drivers"), str):
            st.info(f"Main drivers of flood risk here (SHAP): {drivers_text(r['top_drivers'])}")
        more = [("Raw model score (mean, balanced-training scale)", "flood_prob", "{:.2f}"),
                ("90th percentile", "flood_prob_p90", "{:.2f}"),
                ("People in conformal high-risk pixels", "pop_exposed", "{:,.0f}"),
                ("Share of steep pixels (≥ 5°)", "steep_share", "{:.0%}"),
                ("Share outside the area of applicability", "share_outside_aoa", "{:.0%}")]
        rows = [{"measure": lbl, "value": fmt.format(r[col])} for lbl, col, fmt in more if col in r and pd.notna(r[col])]
        if rows:
            with st.expander("More flood measures"):
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with bcol.container(border=True):
        st.subheader(":material/water_drop: Water")
        main = [("Relative ET now", "re_now", "{:.2f}"), ("Anomaly now (z)", "z_now", "{:+.2f}"),
                ("Forecast next dekad", "re_fcst_next", "{:.2f}"), ("Forecast anomaly (z)", "z_fcst_next", "{:+.2f}")]
        grid = st.columns(2)
        shown = [x for x in main if x[1] in r and pd.notna(r[x[1]])]
        for i, (lbl, col, fmt) in enumerate(shown):
            grid[i % 2].metric(lbl, fmt.format(r[col]))
        facts = []
        if "date_now" in r and pd.notna(r["date_now"]):
            facts.append(f"**Latest data:** {r['date_now']}")
        if "fcst_source" in r and pd.notna(r["fcst_source"]):
            facts.append("**Forecast from:** " + FCST_LABEL.get(r["fcst_source"], r["fcst_source"]))
        if "irrigated" in r and pd.notna(r["irrigated"]):
            facts.append("**Status:** " + ("canal/tubewell irrigated" if bool(r["irrigated"]) else "rain-fed"))
        if facts:
            st.markdown("  \n".join(facts))
        if any(c in r and pd.notna(r[c]) and abs(r[c]) > 3 for c in ("z_now", "z_fcst_next")):
            st.caption("Anomalies compare with only six seasons (2018–23): values far outside ±3 mean 'outside the "
                       "2018–23 range' rather than a precise rarity.")
        if not shown:
            st.caption("No cropland water-stress data for this cell.")
    ts = load_ts()
    if ts is not None:
        t = ts[ts.cell_id == cid].set_index("start")[["re", "clim"]].rename(
            columns={"re": "relative ET (AETI/RET)", "clim": "2018–23 climatology"})
        if len(t):
            st.markdown("**Relative evapotranspiration, last three years**")
            st.line_chart(t[t.index >= t.index.max() - pd.Timedelta(days=1095)], x_label="dekad",
                          y_label="relative ET (AETI / RET)", color=["#1565C0", "#9AA8B8"])


# --------------------------------------------------------------------------- evidence
def figure(name, caption):
    p = D / "figures" / f"{name}.png"
    if p.exists():
        st.image(str(p), caption=caption)


def ev_flood_model():
    mt = load_json("metrics_tabular.json") or {}
    ah = load_json("ahp.json") or {}
    cn = load_json("metrics_cnn.json") or {}
    if mt:
        st.subheader("Flood susceptibility models (spatial block cross-validation)")
        st.write(f"Selected model: **{MODEL_NAME.get(mt['selected']['model'], mt['selected']['model'])}** on "
                 f"**{FEATURE_NAME.get(mt['selected']['features'], mt['selected']['features'])}**")
        cmp = pd.DataFrame(mt["comparison"])[["model", "features", "roc_auc_mean", "pr_auc_mean", "f1_mean", "brier_mean", "fit_seconds_mean"]]
        extra = []
        if cn:
            extra.append({"model": "Patch CNN", "features": "terrain patches", "roc_auc_mean": cn["mean"]["roc_auc"],
                          "pr_auc_mean": cn["mean"]["pr_auc"], "f1_mean": cn["mean"]["f1"], "brier_mean": cn["mean"]["brier"]})
        if ah:
            extra.append({"model": "AHP overlay", "features": "expert weights", "roc_auc_mean": ah["roc_auc"], "pr_auc_mean": ah["pr_auc"]})
        cc = st.column_config
        tab_ = pd.concat([cmp, pd.DataFrame(extra)]).round(3)
        tab_["model"] = tab_["model"].map(lambda v: MODEL_NAME.get(v, v))
        tab_["features"] = tab_["features"].map(lambda v: FEATURE_NAME.get(v, v))
        st.dataframe(tab_, hide_index=True, width="stretch", column_config={
            "model": cc.TextColumn("Model"), "features": cc.TextColumn("Features"),
            "roc_auc_mean": cc.NumberColumn("ROC-AUC", format="%.3f"), "pr_auc_mean": cc.NumberColumn("PR-AUC", format="%.3f"),
            "f1_mean": cc.NumberColumn("F1", format="%.3f"), "brier_mean": cc.NumberColumn("Brier", format="%.3f"),
            "fit_seconds_mean": cc.NumberColumn("Fit time (s)", format="%.1f")})
        rv = mt.get("random_vs_spatial", {})
        c = st.columns(3)
        if rv:
            c[0].metric("ROC-AUC, random CV", rv["random_cv"]["roc_auc"], border=True)
            c[1].metric("ROC-AUC, spatial CV", round(rv["spatial_cv"]["roc_auc"], 4), border=True)
        if "swabi_holdout" in mt:
            c[2].metric("ROC-AUC, trained outside Swabi → tested in Swabi", mt["swabi_holdout"]["roc_auc"], border=True)
        if "conformal_cv" in mt:
            cc_ = mt["conformal_cv"]
            st.write(f"**Conformal prediction:** target coverage {cc_['target_coverage']:.0%}, achieved "
                     f"{cc_['coverage']:.1%} (flooded {cc_['coverage_flood']:.1%}, dry {cc_['coverage_dry']:.1%}); "
                     f"{cc_['share_uncertain']:.0%} of samples flagged uncertain.")
    figure("roc_pr_calibration", "ROC, precision–recall and calibration")
    figure("featureset_comparison", "Engineered factors vs AlphaEarth embeddings")
    figure("shap_summary", "SHAP feature effects")
    with st.expander("Factor distributions and CNN training"):
        figure("eda_distributions", "Factor distributions")
        figure("cnn_training", "CNN training")


def ev_stress_tests():
    da = load_json("metrics_design_accuracy.json") or {}
    if da.get("spatial_cv"):
        fs_ = da["spatial_cv"]["design_weighted"]["flood_share"]
        st.subheader("Accuracy at the valley's true flood share (design-based)")
        st.write(f"The scores on the Flood model tab are on the training sample, which holds one flooded point for every "
                 f"two dry ones. In the labelled valley only {fs_:.1%} of cells flooded. Weighting each sample point by "
                 f"the number of valley cells it stands for (a design-based estimate, Wadoux et al. 2021) gives the "
                 f"accuracy a user of the map would see:")
        rows = []
        for cv_, lab in (("random_cv", "random CV"), ("spatial_cv", "spatial CV (10 km blocks)")):
            s_, w_ = da[cv_]["unweighted"], da[cv_]["design_weighted"]
            rows.append({"validation": lab, "ROC-AUC, sample": s_["roc_auc"], "PR-AUC, sample": s_["pr_auc"],
                         "ROC-AUC, valley": w_["roc_auc"], "PR-AUC, valley": w_["pr_auc"],
                         "PR-AUC, valley, 95 % interval": fmt_ci(w_["ci95"]["pr_auc"]),
                         "precision at 0.5, valley": w_["precision_at_0_5"], "recall at 0.5, valley": w_["recall_at_0_5"]})
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.caption(f"Ranking (ROC-AUC) does not depend on how rare floods are; precision does. Model: {da['model']}. "
                   f"Intervals from a stratified bootstrap. Valley = {da['population']}.")
    au = load_json("audit_checks.json") or {}
    if au.get("slope_coupling"):
        sl = au["slope_coupling"]
        st.subheader("Does the label slope mask inflate the score?")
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
        edr = load_json("metrics_event_drivers.json") or {}
        if edr.get("events"):
            e22, e25 = edr["events"]["2022"], edr["events"]["2025"]
            st.caption(f"Neither season stood out in CHIRPS rainfall ({season(edr['window'])}, {edr['years'][0]}–"
                       f"{edr['years'][1]}): valley totals rank {e22['valley_total_mm']['rank']} (2022) and "
                       f"{e25['valley_total_mm']['rank']} (2025) of {e22['valley_total_mm']['of']} years, and the wettest "
                       f"day at any Swabi pixel ranks {e22['swabi_max_1day_pixel_mm']['rank']} and "
                       f"{e25['swabi_max_1day_pixel_mm']['rank']}. Rainfall measured at CHIRPS's ~5 km scale does not "
                       f"explain either event.")
    ao = load_json("metrics_aoa.json") or {}
    if ao.get("swabi"):
        st.subheader("Where the model extrapolates (area of applicability)")
        st.write(f"{ao['swabi']['share_pixels_outside_aoa']:.1%} of Swabi's pixels ({ao['swabi']['share_people_outside_aoa']:.1%} "
                 f"of its people) have predictors unlike any training point (outside the area of applicability, Meyer & "
                 f"Pebesma 2021); {ao['swabi']['share_of_outside_pixels_in_hill_cells']:.0%} of them lie in hill cells. "
                 f"Under spatial CV, ROC-AUC falls from {ao['skill_by_cv_di_quintile'][0]['roc_auc']:.3f} for the training "
                 f"points most like the rest to {ao['skill_by_cv_di_quintile'][-1]['roc_auc']:.3f} for the least alike. "
                 f"On the Priorities map, choose the background layer '{AOA_LAYER}'.")


def ev_foundation_models():
    pm = load_json("metrics_prithvi.json") or {}
    tm = load_json("metrics_terramind.json") or {}
    t1 = load_json("metrics_terramind_run1.json") or {}
    if pm.get("events"):
        st.subheader("Prithvi-EO-2.0: an independent look at the flood labels")
        st.write("**Prithvi-EO-2.0, fine-tuned on Sen1Floods11,** maps surface water on one clear Sentinel-2 day after "
                 "each flood: an independent look at the flood labels and at the map.")
        st.dataframe(pd.DataFrame([{
            "event": e, "Sentinel-2 day": v["sentinel2_day"],
            "overlap with Sentinel-1 labels (IoU)": v["pixel_agreement"]["iou"],
            "Sentinel-1 flood pixels Prithvi also finds": f"{v['pixel_agreement']['s1_flood_found_by_prithvi']:.0%}",
            "ROC-AUC of the susceptibility map on Prithvi water": v["susceptibility_vs_prithvi"]["roc_auc"],
            "ROC-AUC of the AHP overlay on Prithvi water": v["ahp_vs_prithvi"]["roc_auc"]}
            for e, v in pm["events"].items()]), hide_index=True, width="stretch")
        iou = {e: v["pixel_agreement"]["iou"] for e, v in pm["events"].items()}
        st.caption(pm.get("note", "") + " The susceptibility map ranks Prithvi's water highly in both years."
                   + (" The labels agree far less in 2025 than in 2022: in the figure below, the 2025 "
                      "Sentinel-1 labels are scattered field-sized patches while Prithvi sees water mainly along the "
                      "rivers, so part of the 2025 labels may be ponding or irrigation rather than river flooding."
                      if iou.get("2025", 1) < 0.5 * iou.get("2022", 0) else ""))
        figure("prithvi_check", "Prithvi-EO-2.0 water vs Sentinel-1 flood labels, flooded share of each 90 m cell "
                                "(light grey = assessed, no flood; white = not assessed)")
    if tm.get("folds"):
        st.subheader("TerraMind: does a fine-tuned foundation model transfer between floods?")
        rows = []
        for t_, v in sorted(tm["folds"].items(), key=lambda kv: kv[1]["setup"]["fold"]):
            g, d_ = v["gentle"], v["gentle"]["terramind_minus_xgb_both"]["roc_auc"]
            rows.append({"fold": v["setup"]["fold"], "test points (slope < 5°)": g["terramind"].get("n"),
                         "TerraMind ROC-AUC": g["terramind"]["roc_auc"], "XGBoost ROC-AUC": g["xgb_both"]["roc_auc"],
                         "difference, 95 % block-bootstrap interval": f"{d_['diff']:+.3f} {fmt_ci(d_['ci95'], signed=True)}"})
        st.write("**TerraMind** (small version, frozen encoder with a U-Net decoder) fine-tuned on pre-event Sentinel-2, "
                 "Sentinel-1 and elevation patches, trained on 2022 and tested on 2025 in held-out 10 km blocks, "
                 "against XGBoost (engineered + embedding features) on the same points:")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        po = (((tm.get("summary") or {}).get("event") or {}).get("pooled") or {}).get("gentle") or {}
        txt = []
        if po:
            dp = po["terramind_minus_xgb_both"]["roc_auc"]
            verdict = ("the foundation model transfers between floods worse, not better" if dp["ci95"][1] < 0 else
                       "the foundation model transfers better" if dp["ci95"][0] > 0 else "no clear difference")
            low = [r_["fold"] for r_ in rows if r_["TerraMind ROC-AUC"] < 0.5]
            txt.append(f"Pooled over the folds, TerraMind − XGBoost ROC-AUC is {dp['diff']:+.3f} "
                       f"{fmt_ci(dp['ci95'], signed=True)}: {verdict}"
                       + (f"; on fold{'s' if len(low) > 1 else ''} {', '.join(map(str, low))} it ranks dry places above "
                          f"flooded ones (ROC-AUC below 0.5)." if low else "."))
        sp = [v for k, v in sorted((t1.get("folds") or {}).items()) if k.endswith("_space")]
        if sp:
            txt.append("Held-out places within the same two events (first run): " + "; ".join(
                f"fold {v['setup']['fold']} TerraMind {v['gentle']['terramind']['roc_auc']} vs XGBoost "
                f"{v['gentle']['xgb_both']['roc_auc']}" for v in sp) + ".")
        r0, n0 = (t1.get("folds") or {}).get("f0_event"), tm["folds"].get("f0_event")
        if r0 and n0:
            txt.append(f"Fold 0 was trained twice on the same patches: ROC-AUC {r0['gentle']['terramind']['roc_auc']} and "
                       f"{n0['gentle']['terramind']['roc_auc']}, so training randomness alone moves TerraMind by about that much.")
        st.caption(" ".join(txt))


def ev_hills_news():
    va = load_json("metrics_validation.json") or {}
    if va.get("flash_flood_scars_2025") or va.get("news_agent_points"):
        st.subheader("Independent hill flash-flood locations")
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
                         hide_index=True, width="stretch",
                         column_config={"source_url": st.column_config.LinkColumn("source", display_text="article")})


def ev_exposure():
    ex = load_json("metrics_exposure.json")
    if not ex:
        st.info("Exposure results not available.")
        return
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
    st.dataframe(sc, hide_index=True, width="stretch", column_config={
        "assumed prevalence": st.column_config.NumberColumn(format="percent"),
        "share of pixels p > 0.5": st.column_config.NumberColumn(format="percent"),
        "expected people (WorldPop 2020)": st.column_config.NumberColumn(format="localized"),
        "expected people (scaled to 2023 census)": st.column_config.NumberColumn(format="localized"),
        "expected cropland ha": st.column_config.NumberColumn(format="localized")})
    st.caption(f"Swabi total in the maps: {ex['total_people']:,} people (WorldPop 2020), {ex['total_cropland_ha']:,} ha "
               f"cropland. The 2023 census counts {census:,} people, so WorldPop totals are about "
               f"{ex['total_people'] / census:.0%} of it; the scaled column multiplies by {k:.2f}, which assumes the "
               f"shortfall is spread evenly. Raw model scores above 0.5 cover {ex['raw_share_score_above_0_5']:.0%} "
               f"of pixels.")
    pl = load_json("metrics_population_layers.json") or {}
    if pl.get("layers"):
        names = {"worldpop": "WorldPop 2020", "ghs_pop": "GHS-POP 2020 (R2023A)"}
        prev = [s_["prevalence"] for s_ in ex["scenarios"]]
        st.subheader("A second population layer")
        st.write(f"Exposure depends on where a layer places people, not only on how many it counts. Expected people "
                 f"exposed at {pl['prevalence']:.0%} prevalence:")
        st.dataframe(pd.DataFrame([{
            "layer": names.get(k_, k_), "people in the mapped pixels": v["total_people"],
            "expected people exposed": v["expected_people"],
            "census-scaled": v["expected_people_census_scaled"],
            f"census-scaled, {min(prev):.0%}–{max(prev):.0%} prevalence":
                f"{v['expected_people_range_census_scaled'][0]:,}–{v['expected_people_range_census_scaled'][1]:,}",
            "share of people in pixels with p > 0.5": f"{v['share_in_pixels_p_above_0_5']:.1%}"}
            for k_, v in pl["layers"].items()]), hide_index=True, width="stretch", column_config={
                "people in the mapped pixels": st.column_config.NumberColumn(format="localized"),
                "expected people exposed": st.column_config.NumberColumn(format="localized"),
                "census-scaled": st.column_config.NumberColumn(format="localized")})
        exl = "; ".join(f"{k_.upper()} {why}" for k_, why in (pl.get("excluded_layers") or {}).items())
        st.caption("Both layers are scaled to the 2023 census the same way, so the difference comes from where each "
                   "puts people relative to the flood-prone cells. Report the range across layers, not one number."
                   + (f" Not used: {exl}." if exl else ""))


def ev_water():
    wa = load_json("metrics_water.json") or {}
    if not wa:
        st.info("Water results not available.")
        return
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
    figure("water_forecast", "Water-stress forecast")
    wc = load_json("metrics_wapor_check.json") or {}
    if wc.get("all_cells"):
        ac, ic, rc = wc["all_cells"], wc["irrigated"], wc["rain_fed"]
        st.subheader("Does an independent product see the same signal?")
        st.write(f"WaPOR against MODIS MOD16 evapotranspiration, "
                 f"{wc['period'][0][:4]}–{wc['period'][1][:4]}, {ac['cells']:,} cropland cells: the seasonal cycle "
                 f"agrees moderately (median r {ac['seasonal_r_quartiles'][1]:.2f}), month-to-month anomalies weakly "
                 f"(median r {ac['anomaly_r_quartiles'][1]:.2f}; irrigated {ic['anomaly_r_quartiles'][1]:.2f}, rain-fed "
                 f"{rc['anomaly_r_quartiles'][1]:.2f}). WaPOR is higher by a median {ac['bias_mm_day_median']:.1f} mm/day.")
        st.caption(wc.get("note", "").capitalize() + ". The stress index uses anomalies, so it has little independent "
                   "support, least in irrigated cells. MOD16's low level does not make it the better product.")
        figure("wapor_vs_mod16", "WaPOR v3 vs MODIS MOD16 evapotranspiration over Swabi cropland")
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


def page_evidence():
    kicker("Evidence")
    st.title("What the models show")
    st.caption("Every number here is read from the project's result files. The Limitations page says what each one "
               "means for decisions.")
    tabs = st.tabs([":material/flood: Flood model", ":material/rule: Stress tests", ":material/satellite_alt: Foundation models",
                    ":material/landslide: Hills and news", ":material/groups: Exposure", ":material/water_drop: Water"])
    for tab, fn in zip(tabs, (ev_flood_model, ev_stress_tests, ev_foundation_models, ev_hills_news, ev_exposure, ev_water)):
        with tab:
            fn()


# --------------------------------------------------------------------------- limitations
def water_limitation(wa_, wc_=None):
    txt = "Relative ET (AETI/RET) from FAO WaPOR v3 is a proxy for crop water stress. "
    if wc_ and wc_.get("all_cells"):
        txt += (f"Its month-to-month anomalies agree only weakly with MODIS MOD16 (median correlation "
                f"{wc_['all_cells']['anomaly_r_quartiles'][1]:.2f} per cell; {wc_['irrigated']['anomaly_r_quartiles'][1]:.2f} "
                f"in irrigated cells), so the stress signal has little independent support. ")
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


def labels_item(pm_):
    """Limitation on the flood labels, worded from the Prithvi cross-check."""
    if not pm_.get("events") or not {"2022", "2025"} <= set(pm_["events"]):
        return ("The flood labels are not cross-checked.", "Run src.fm.prithvi_check.")
    ev = pm_["events"]
    iou = {e: ev[e]["pixel_agreement"]["iou"] for e in ("2022", "2025")}
    roc = {e: ev[e]["susceptibility_vs_prithvi"]["roc_auc"] for e in ("2022", "2025")}
    body = (f"Prithvi-EO-2.0 water on a clear Sentinel-2 day overlaps the Sentinel-1 labels with IoU {iou['2022']:.2f} "
            f"in 2022 and {iou['2025']:.2f} in 2025. The susceptibility map ranks Prithvi's water highly in both years "
            f"(ROC-AUC {roc['2022']:.2f} and {roc['2025']:.2f}).")
    if iou["2025"] < 0.5 * iou["2022"]:
        return ("The 2025 flood labels are uncertain.",
                body + " The 2025 labels agree far less: part of them may be ponding or irrigation rather than river flooding.")
    return ("The flood labels agree with an independent water map.", body)


def limitation_items():
    mt_ = load_json("metrics_tabular.json") or {}
    ce_ = load_json("metrics_cross_event.json") or {}
    va_ = load_json("metrics_validation.json") or {}
    ex_ = load_json("metrics_exposure.json") or {}
    au_ = load_json("audit_checks.json") or {}
    wa_ = load_json("metrics_water.json") or {}
    ao_ = load_json("metrics_aoa.json") or {}
    da_ = (load_json("metrics_design_accuracy.json") or {}).get("spatial_cv") or {}
    pl_ = load_json("metrics_population_layers.json") or {}
    wc_ = load_json("metrics_wapor_check.json") or {}
    pm_ = load_json("metrics_prithvi.json") or {}
    tp_ = ((((load_json("metrics_terramind.json") or {}).get("summary") or {}).get("event") or {}).get("pooled") or {}).get("gentle") or {}
    cc_ = mt_.get("conformal_cv") or {}
    g_ = ce_.get("embedding_gain") or {}
    rng_ = cross_event_range()
    roc_rng = f"{rng_[0]:.2f}–{rng_[1]:.2f}" if rng_ else "n/a"
    sc_ = ex_.get("scenarios") or []
    ppl = [s_["expected_people"] for s_ in sc_]
    pop_ = au_.get("population") or {}
    scar = va_.get("flash_flood_scars_2025") or {}
    news = va_.get("news_agent_points") or {}
    return [
        ("The flood model maps the footprint of known events; skill on a new event is unproven.",
         f"Spatial-CV ROC-AUC {mt_.get('random_vs_spatial', {}).get('spatial_cv', {}).get('roc_auc', float('nan')):.3f} "
         f"measures unseen places within the 2022 and 2025 events. Trained on one event and tested on the other "
         f"(new places too), ROC-AUC was {roc_rng}, and the embedding gain did not carry over ("
         + "; ".join(f"{k.replace('->', ' → ')}: {v['pr_auc_gain']:+.3f} {fmt_ci(v['ci95'], signed=True)}" for k, v in g_.items())
         + "). The two label sets differ in where they flooded and how they were built, and the model has no "
           "event-rainfall input."
         + ((" A foundation model does no better: TerraMind trained on 2022 trails XGBoost on 2025"
             if tp_["terramind_minus_xgb_both"]["roc_auc"]["ci95"][1] < 0 else
             " TerraMind trained on 2022 is not clearly better than XGBoost on 2025")
            + f" (pooled ROC-AUC difference {tp_['terramind_minus_xgb_both']['roc_auc']['diff']:+.3f} "
              f"{fmt_ci(tp_['terramind_minus_xgb_both']['roc_auc']['ci95'], signed=True)})." if tp_ else "")),
        ("Precision on the map is lower than on the training sample.",
         (f"Spatial-CV PR-AUC is {da_['unweighted']['pr_auc']:.3f} on the training sample, which holds one flooded point "
          f"for every two dry ones, but {da_['design_weighted']['pr_auc']:.3f} {fmt_ci(da_['design_weighted']['ci95']['pr_auc'])} "
          f"at the valley's true flood share ({da_['design_weighted']['flood_share']:.1%}). At a 0.5 threshold, about "
          f"{da_['design_weighted']['precision_at_0_5']:.0%} of the cells flagged as flooded actually flooded, while "
          f"{da_['design_weighted']['recall_at_0_5']:.0%} of flooded cells were flagged. Use the map to rank cells, not "
          f"to count flooded ones." if da_ else "Not computed (run src.design_accuracy).")),
        ("Hills are outside the flood model's domain.",
         (HILL_NOTE + " ") + (f"Within Swabi, the Gadoon 2025 scar points have a median percentile of "
         f"{scar['median_percentile']:.1f} ({scar['share_in_top20pct']:.0%} in the top 20 %), and the news-reported places "
         f"{news['median_percentile']:.1f} ({news['share_in_top20pct']:.0%} in the top 20 %)." if scar and news else "")),
        ("Where the model extrapolates, its map is less reliable.",
         (f"{ao_['swabi']['share_pixels_outside_aoa']:.1%} of Swabi's pixels ({ao_['swabi']['share_people_outside_aoa']:.1%} "
          f"of its people) have predictors unlike any training point (outside the area of applicability, Meyer & Pebesma "
          f"2021); {ao_['swabi']['share_of_outside_pixels_in_hill_cells']:.0%} of them lie in hill cells. Under spatial CV, "
          f"ROC-AUC falls from {ao_['skill_by_cv_di_quintile'][0]['roc_auc']:.3f} for the training points most like the rest to "
          f"{ao_['skill_by_cv_di_quintile'][-1]['roc_auc']:.3f} for the least alike. Background layer: "
          f"'Where the flood model extrapolates'.") if ao_ else "Not computed (run src.aoa)."),
        ("Probabilities and exposure rest on an assumed flood prevalence.",
         f"Scores are rescaled to {ex_.get('prevalence_used', 0.05):.0%} of pixels flooding in an event like 2022/2025. "
         f"The model is overconfident, so expected people exposed only moves from {min(ppl):,} to {max(ppl):,} across "
         f"1–20 % prevalence. Report a range, not a single number."
         + (f" The population layer matters more: census-scaled, {pl_['census_scaled_expected_people_across_layers'][0]:,} "
            f"people with GHS-POP 2020 against {pl_['census_scaled_expected_people_across_layers'][1]:,} with WorldPop, "
            f"at {pl_['prevalence']:.0%} prevalence." if pl_ else "") if ppl else "See Evidence."),
        ("Population counts are estimates and likely low.",
         f"WorldPop 2020 sums to {pop_.get('pop_total_stack', 0):,} in the district, "
         f"{pop_.get('pop_vs_census_2023', float('nan')):.0%} of the 2023 census ({pop_.get('pop_census_2023', 0):,}). "
         f"A census-scaled column is shown for comparison only."
         + (f" In the mapped pixels GHS-POP 2020 sums to {pl_['layers']['ghs_pop']['total_people']:,} "
            f"({pl_['layers']['ghs_pop']['total_people'] / pl_['census_2023']:.0%} of the census)"
            + (" but places far fewer people in flood-prone cells."
               if pl_["layers"]["ghs_pop"]["share_in_pixels_p_above_0_5"]
               < 0.5 * pl_["layers"]["worldpop"]["share_in_pixels_p_above_0_5"] else ".")
            if pl_.get("layers", {}).get("ghs_pop") and pl_["layers"].get("worldpop") else "")
         if pop_ else "WorldPop 2020 is used for population."),
        ("Uncertainty classes are slightly under-covered.",
         f"Conformal sets target 90 % coverage; under spatial CV they reached {cc_.get('coverage', float('nan')):.1%} "
         f"(dry samples {cc_.get('coverage_dry', float('nan')):.1%}); the guarantee assumes exchangeable data, which "
         f"new places do not provide." if cc_ else "Conformal coverage is nominal."),
        ("The expert AHP overlay is weak on the plains.",
         "ROC-AUC 0.64 on the valley labels. Within the hills it ranks the scars well (AUC 0.96), consistent with its "
         "weight on low HAND and closeness to rivers, but that rests on one storm area."),
        ("Water stress and its forecast are approximate.", water_limitation(wa_, wc_)),
        ("Several evidence sets are small.",
         "Hill scars: 56 pixels in one area from one storm. News agent: 8 places (geocoding checked, flooding not). "
         "Treat both as indications, not validation."),
        labels_item(pm_),
        ("Susceptibility is not a forecast.",
         "The map shows where flooding has been likely, not when. The tool supports, and does not replace, expert "
         "and local judgement."),
    ]


def page_limitations():
    kicker("Limitations")
    st.title("Read these before acting on the ranking")
    st.caption("Numbers come from the files behind the Evidence page.")
    items = limitation_items()
    cols = st.columns(2, gap="medium")
    for i, (head, body) in enumerate(items, 1):
        with cols[(i - 1) % 2].container(border=True):
            st.markdown(f"**{i}. {head}**")
            st.markdown(body)
    au_ = load_json("audit_checks.json") or {}
    if au_.get("slope_coupling"):
        fl = au_["slope_coupling"]["flat_terrain_only"]["both"]
        st.info(f"Checked and not a problem: restricting the evaluation to gentle terrain leaves the headline unchanged "
                f"(ROC-AUC {fl['roc_auc']}, PR-AUC {fl['pr_auc']}), so the slope mask in the labels does not inflate it.",
                icon=":material/check_circle:")


def page_about():
    kicker("About")
    st.title("Swabi Water SDSS")
    left, right = st.columns([3, 2], gap="large")
    with left:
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
* **Checks:** where the flood model extrapolates (area of applicability), accuracy at the valley's true flood share
  (design-based), a second population layer, WaPOR against MODIS evapotranspiration, and two Earth-observation
  foundation models (Prithvi-EO-2.0 and TerraMind) as cross-checks.

Susceptibility shows *where* flooding is likely, not *when*. The tool supports, and does not replace, expert judgement.
""")
    with right:
        with st.container(border=True):
            st.markdown("**Project**")
            st.markdown("Ali Zaib (475550) · Shaheer Hassan (462514)  \nCS-471 Machine Learning (CEP) · Spatial "
                        "Decision Support Systems · Water Resources Management")
            st.link_button("Code and data on GitHub", "https://github.com/zaib28339-stack/swabi-geoai",
                           icon=":material/code:")
        with st.container(border=True):
            st.markdown("**Data and models**")
            st.markdown("Data: Copernicus Sentinel-1/2 and DEM, MERIT Hydro, CHIRPS, FAO WaPOR, ESA WorldCover, WorldPop, "
                        "GHS-POP (JRC), MODIS MOD16, JRC GSW, SoilGrids, Global Flood Database. The AlphaEarth "
                        "Foundations Satellite Embedding dataset is produced by Google and Google DeepMind. Models: "
                        "Prithvi-EO-2.0 (IBM and NASA) and TerraMind (IBM and ESA). Basemaps: © OpenStreetMap "
                        "contributors, Esri.")


# --------------------------------------------------------------------------- navigation
PAGES = {
    "overview": st.Page(page_overview, title="Overview", icon=":material/home:", default=True),
    "priorities": st.Page(page_priorities, title="Priorities", icon=":material/map:", url_path="priorities"),
    "evidence": st.Page(page_evidence, title="Evidence", icon=":material/fact_check:", url_path="evidence"),
    "limitations": st.Page(page_limitations, title="Limitations", icon=":material/warning:", url_path="limitations"),
    "about": st.Page(page_about, title="About", icon=":material/info:", url_path="about"),
}
st.navigation(list(PAGES.values()), position="top").run()
