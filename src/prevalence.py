"""Prior-shift (base-rate) correction of flood probabilities.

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
