"""Step 2 patch: correct probabilities for true flood prevalence + expected exposure.
Run from the project root:  python patch_step2.py
Checks every edit location first; if any is missing, nothing is changed.
"""
from pathlib import Path

ROOT = Path(".")

PREVALENCE_PY = '''"""Prior-shift (base-rate) correction of flood probabilities.

The models were trained on a sample with about 1 flooded : 2 dry points and with class
weights that balance the classes, so the model behaves as if half of all pixels flood.
The correction rescales the odds to a chosen true flood prevalence:

    logit(p_true) = logit(p_model) + logit(prevalence) - logit(effective training prior)

It fixes the base rate only. It does not change the ranking of pixels or cells.
"""
import numpy as np
import pandas as pd

import config as C


def training_prior(model):
    """Flood prior that the fitted model effectively learned."""
    pi_s = float(pd.read_csv(C.POINTS_CSV, usecols=["label"])["label"].mean())
    clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    w = clf.get_params().get("scale_pos_weight")
    if w is None:
        cw = clf.get_params().get("class_weight")
        w = (1 - pi_s) / pi_s if cw else 1.0      # 'balanced' = reweight to 1:1
    return float(w * pi_s / (w * pi_s + (1 - pi_s)))


def shift_probs(p, prevalence, pi_eff, eps=1e-6):
    p = np.clip(np.asarray(p, dtype="float64"), eps, 1 - eps)
    z = np.log(p / (1 - p)) + np.log(prevalence / (1 - prevalence)) - np.log(pi_eff / (1 - pi_eff))
    return (1 / (1 + np.exp(-z))).astype("float32")


def scenario_table(prob, pop, crop, px_ha, pi_eff, pi_main, scenarios):
    """Expected flooded area, people and cropland for several assumed prevalences."""
    pop = np.nan_to_num(np.asarray(pop, dtype="float64"))
    crop = np.nan_to_num(np.asarray(crop, dtype="float64"))
    rows = []
    for pi in sorted(set(list(scenarios) + [pi_main])):
        pc = shift_probs(prob, pi, pi_eff)
        rows.append(dict(prevalence=pi, mean_probability=round(float(pc.mean()), 4),
                         expected_flooded_km2=round(float(pc.sum() * px_ha / 100), 1),
                         expected_people=round(float((pop * pc).sum())),
                         expected_cropland_ha=round(float((crop * pc).sum() * px_ha)),
                         share_pixels_p_above_0_5=round(float((pc > 0.5).mean()), 4)))
    return dict(prevalence_used=pi_main, training_effective_prior=round(pi_eff, 4),
                raw_mean_score=round(float(np.mean(prob)), 4),
                raw_share_score_above_0_5=round(float((np.asarray(prob) > 0.5).mean()), 4),
                total_people=round(float(pop.sum())),
                total_cropland_ha=round(float(crop.sum() * px_ha)), scenarios=rows)
'''

# (file, old, new) -- every old string must occur exactly once
EDITS = [
    ("config.py",
     "CONFORMAL_ALPHA = 0.10       # 90 % coverage\n",
     "CONFORMAL_ALPHA = 0.10       # 90 % coverage\n\n"
     "# ---- Probability correction (src/prevalence.py)\n"
     "# Assumed share of Swabi pixels inundated in an event of the size of 2022 / 2025.\n"
     "# ASSUMPTION: replace with a measured value (share of flooded pixels in the Sentinel-1 labels).\n"
     "FLOOD_PREVALENCE = 0.05\n"
     "PREVALENCE_SCENARIOS = [0.01, 0.02, 0.05, 0.10, 0.20]\n"),

    ("src/predict_map.py",
     "from src.train_tabular import conformal_label\n",
     "from src.prevalence import scenario_table, shift_probs, training_prior\n"
     "from src.train_tabular import conformal_label\n"),
    ("src/predict_map.py",
     "    prob[valid] = model.predict_proba(X)[:, 1]\n",
     "    prob[valid] = model.predict_proba(X)[:, 1]\n"
     "    pi_eff = training_prior(model)\n"
     "    prob_cal = np.full(h * w, np.nan, dtype=\"float32\")\n"
     "    prob_cal[valid] = shift_probs(prob[valid], C.FLOOD_PREVALENCE, pi_eff)\n"),
    ("src/predict_map.py",
     "    write(MAPS / \"ahp.tif\", ahp_s.reshape(h, w), prof)\n",
     "    write(MAPS / \"ahp.tif\", ahp_s.reshape(h, w), prof)\n"
     "    write(MAPS / \"susceptibility_cal.tif\", prob_cal.reshape(h, w), prof)\n"),
    ("src/predict_map.py",
     "\"pop\": flat[\"pop\"].values, \"crop\": flat[\"crop\"].values})\n",
     "\"pop\": flat[\"pop\"].values, \"crop\": flat[\"crop\"].values,\n"
     "                      \"pcal\": prob_cal})\n"),
    ("src/predict_map.py",
     "    agg[\"crop_exposed_ha\"] = d.groupby(\"idx\")[\"crop_high\"].sum()\n",
     "    agg[\"crop_exposed_ha\"] = d.groupby(\"idx\")[\"crop_high\"].sum()\n"
     "    d[\"pop_exp\"] = d[\"pop\"].fillna(0) * d[\"pcal\"]\n"
     "    d[\"crop_exp\"] = d[\"crop\"].fillna(0) * d[\"pcal\"] * px_ha\n"
     "    agg[\"flood_prob_cal\"] = d.groupby(\"idx\")[\"pcal\"].mean()\n"
     "    agg[\"pop_expected\"] = d.groupby(\"idx\")[\"pop_exp\"].sum()\n"
     "    agg[\"crop_expected_ha\"] = d.groupby(\"idx\")[\"crop_exp\"].sum()\n"
     "    agg[\"area_expected_ha\"] = d.groupby(\"idx\")[\"pcal\"].sum() * px_ha\n"),
    ("src/predict_map.py",
     "    # ---- validation on independent points\n",
     "    # ---- expected exposure under several assumed flood prevalences (pixels inside the grid)\n"
     "    ins = valid & (cell >= 0)\n"
     "    expo = scenario_table(prob[ins], flat[\"pop\"].values[ins], flat[\"crop\"].values[ins], px_ha,\n"
     "                          pi_eff, C.FLOOD_PREVALENCE, C.PREVALENCE_SCENARIOS)\n"
     "    (C.OUT / \"metrics_exposure.json\").write_text(json.dumps(expo, indent=2))\n"
     "    print(json.dumps(expo, indent=2))\n\n"
     "    # ---- validation on independent points\n"),

    ("app/app.py",
     "DECISIONS = {\n",
     "def _c(new, old):\n"
     "    return new if new in cells else old\n\n\n"
     "DECISIONS = {\n"),
    ("app/app.py",
     "\"susceptibility\": (\"flood_prob\", 1, \"ML flood susceptibility (mean probability)\", 5),",
     "\"susceptibility\": (_c(\"flood_prob_cal\", \"flood_prob\"), 1, \"Calibrated flood probability (mean)\", 5),"),
    ("app/app.py",
     "\"people\": (\"pop_exposed\", 1, \"People living in high-risk pixels\", 4),",
     "\"people\": (_c(\"pop_expected\", \"pop_exposed\"), 1, \"Expected people exposed\", 4),"),
    ("app/app.py",
     "\"cropland\": (\"crop_exposed_ha\", 1, \"Cropland (ha) in high-risk pixels\", 2),",
     "\"cropland\": (_c(\"crop_expected_ha\", \"crop_exposed_ha\"), 1, \"Expected cropland (ha) flooded\", 2),"),
    ("app/app.py",
     "if \"pop_exposed\" in cells:\n    c3.metric(\"People in high-risk pixels (priority cells)\", f\"{top.pop_exposed.sum():,.0f}\")\n",
     "if \"pop_expected\" in cells:\n    c3.metric(\"Expected people exposed (priority cells)\", f\"{top.pop_expected.sum():,.0f}\")\n"
     "elif \"pop_exposed\" in cells:\n    c3.metric(\"People in high-risk pixels (priority cells)\", f\"{top.pop_exposed.sum():,.0f}\")\n"),
    ("app/app.py",
     "for c in (\"pop_exposed\", \"crop_exposed_ha\", \"crop_ha\"):",
     "for c in (\"pop_exposed\", \"crop_exposed_ha\", \"crop_ha\", \"pop_expected\", \"crop_expected_ha\"):"),
    ("app/app.py",
     "(\"Mean flood probability\", \"flood_prob\", \"{:.2f}\"),",
     "(\"Calibrated flood probability (mean)\", \"flood_prob_cal\", \"{:.3f}\"),\n"
     "                              (\"Expected people exposed\", \"pop_expected\", \"{:,.0f}\"),\n"
     "                              (\"Expected cropland flooded (ha)\", \"crop_expected_ha\", \"{:.1f}\"),\n"
     "                              (\"Raw model score (mean, balanced-training scale)\", \"flood_prob\", \"{:.2f}\"),"),
    ("app/app.py",
     "    wa = load_json(\"metrics_water.json\") or {}\n    if mt:\n",
     "    wa = load_json(\"metrics_water.json\") or {}\n"
     "    ex = load_json(\"metrics_exposure.json\")\n"
     "    if ex:\n"
     "        st.subheader(\"Probability correction and expected exposure\")\n"
     "        st.write(f\"The models were trained on about 1 flooded : 2 dry samples with balanced class weights, so raw \"\n"
     "                 f\"scores behave as if {ex['training_effective_prior']:.0%} of pixels flood. Probabilities are \"\n"
     "                 f\"rescaled to an assumed flood prevalence of **{ex['prevalence_used']:.0%}** of pixels in an event \"\n"
     "                 f\"of the size of 2022 / 2025. This is an assumption: the table shows how the totals change with it. \"\n"
     "                 f\"Ranking of cells is not affected by the assumption.\")\n"
     "        st.dataframe(pd.DataFrame(ex[\"scenarios\"]), hide_index=True, width=\"stretch\")\n"
     "        st.caption(f\"Swabi total: {ex['total_people']:,} people, {ex['total_cropland_ha']:,} ha cropland. \"\n"
     "                   f\"Raw model scores above 0.5 cover {ex['raw_share_score_above_0_5']:.0%} of pixels.\")\n"
     "    if mt:\n"),
]


def main():
    texts = {}
    for f, old, new in EDITS:
        texts.setdefault(f, (ROOT / f).read_text(encoding="utf-8"))
    problems = []
    for f, old, new in EDITS:
        n = texts[f].count(old)
        if n != 1:
            problems.append(f"{f}: found {n} times (expected 1): {old.strip()[:70]!r}")
    if (ROOT / "src" / "prevalence.py").exists():
        problems.append("src/prevalence.py already exists (patch already applied?)")
    if problems:
        print("NOTHING CHANGED. Problems:")
        print("\n".join(" - " + p for p in problems))
        raise SystemExit(1)
    for f, old, new in EDITS:
        texts[f] = texts[f].replace(old, new, 1)
    for f, t in texts.items():
        (ROOT / f).write_text(t, encoding="utf-8")
    (ROOT / "src" / "prevalence.py").write_text(PREVALENCE_PY, encoding="utf-8")
    print("Patch applied: config.py, src/predict_map.py, app/app.py edited; src/prevalence.py created.")


if __name__ == "__main__":
    main()