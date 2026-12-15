"""Expected flood exposure under different gridded population layers (Smith et al. 2019).

Gridded population layers disagree most in rural areas, and coarse or unconstrained layers can spread people
into floodplains, so the choice of layer changes how many people a flood map "exposes". This recomputes the
project's expected exposure (src/prevalence.scenario_table, same pixels and same prior-shift correction as
src/predict_map) with every available layer:

  worldpop   WorldPop 2020 unconstrained 100 m (band "pop" of swabi_stack.tif; the project default)
  ghs_pop    GHS-POP R2023A epoch 2020 (data/raw/swabi_pop_alt.tif, from notebook 04)
  hrsl       Meta High Resolution Settlement Layer, if notebook 04 found it for Swabi

Each layer is reported raw and rescaled to the 2023 census total for Swabi. Rescaling fixes the total, not
where a layer puts people, so the census-scaled spread across layers isolates the effect of distribution.

    python -m src.pop_layers
"""
import json

import numpy as np
import pandas as pd

import config as C
from src.data import read_grid, read_stack
from src.prevalence import scenario_table, shift_probs

ALT_TIF = C.RAW / "swabi_pop_alt.tif"
OUT_JSON = C.OUT / "metrics_population_layers.json"
LAYER_NAMES = {"pop_ghs": "ghs_pop", "pop_hrsl": "hrsl"}
MIN_CENSUS_SHARE = 0.5      # a layer summing to under half the census total is not covering the district


def same_grid(a, b):
    return (a["width"], a["height"]) == (b["width"], b["height"]) and a["crs"] == b["crs"] and \
        all(abs(x - y) < 1e-6 for x, y in zip(a["transform"], b["transform"]))


def layer_summary(prob, pop, crop, px_ha, pi_eff, census):
    """Expected people (raw and census-scaled) for the main prevalence and the scenario range."""
    t = scenario_table(prob, pop, crop, px_ha, pi_eff, C.FLOOD_PREVALENCE, C.PREVALENCE_SCENARIOS)
    total = t["total_people"]
    k = census / total if total > 0 else np.nan
    main = next(r for r in t["scenarios"] if r["prevalence"] == C.FLOOD_PREVALENCE)
    ppl = [r["expected_people"] for r in t["scenarios"]]
    pc = shift_probs(prob, C.FLOOD_PREVALENCE, pi_eff)
    popn = np.nan_to_num(np.asarray(pop, "float64"))
    return dict(total_people=total, census_factor=round(float(k), 4),
                expected_people=main["expected_people"],
                expected_people_census_scaled=round(main["expected_people"] * k),
                expected_people_range=[min(ppl), max(ppl)],
                expected_people_range_census_scaled=[round(min(ppl) * k), round(max(ppl) * k)],
                expected_share_of_population=round(main["expected_people"] / total, 4) if total > 0 else None,
                share_in_pixels_p_above_0_5=round(float(popn[pc > 0.5].sum() / popn.sum()), 4) if total > 0 else None)


def run():
    import rasterio
    from rasterio.features import rasterize
    arr, prof = read_stack(C.SWABI_TIF)
    nb, h, w = arr.shape
    flat = pd.DataFrame(arr.reshape(nb, -1).T, columns=C.SWABI_BANDS)
    valid = flat[C.FEATURES[:3]].notna().all(axis=1).values               # as predict_map
    with rasterio.open(C.OUT / "maps" / "susceptibility.tif") as r:
        assert same_grid(r.profile, prof), "susceptibility.tif is not on the swabi_stack grid"
        prob = r.read(1).astype("float64").ravel()
    grid = read_grid().to_crs(prof["crs"]).reset_index(drop=True)
    cell = rasterize(zip(grid.geometry, grid.index), out_shape=(h, w), transform=prof["transform"],
                     fill=-1, dtype="int32").ravel()
    ins = valid & (cell >= 0)
    assert np.isfinite(prob[ins]).all(), "susceptibility missing for valid pixels"
    px_ha = abs(prof["transform"].a * prof["transform"].e) / 1e4
    expo = json.loads((C.OUT / "metrics_exposure.json").read_text())
    pi_eff = expo["training_effective_prior"]

    layers = {"worldpop": flat["pop"].values}
    if ALT_TIF.exists():
        with rasterio.open(ALT_TIF) as r:
            assert same_grid(r.profile, prof), "swabi_pop_alt.tif is not on the swabi_stack grid"
            alt = r.read().astype("float64")
            names = [d or n for d, n in zip(r.descriptions, LAYER_NAMES)]
            nod = r.nodata
        for band, name in zip(alt, names):
            band[(band == C.NODATA) | ((band == nod) if nod is not None else False)] = np.nan
            layers[LAYER_NAMES.get(name, name)] = band.ravel()
    else:
        print(f"{ALT_TIF} not found: only WorldPop is reported")

    crop = flat["crop"].values[ins]
    res, excluded = {}, {}
    for name, pop in layers.items():
        total = float(np.nansum(pop[ins]))
        if name != "worldpop" and total < MIN_CENSUS_SHARE * C.CENSUS_POP_2023:
            excluded[name] = (f"sums to {total:,.0f} people, {total / C.CENSUS_POP_2023:.0%} of the 2023 census: "
                              f"the layer does not cover Swabi properly, so it is not used")
            print(f"{name} excluded: {excluded[name]}")
            continue
        res[name] = layer_summary(prob[ins], pop[ins], crop, px_ha, pi_eff, C.CENSUS_POP_2023)
    wp = res["worldpop"]
    saved = next(r for r in expo["scenarios"] if r["prevalence"] == C.FLOOD_PREVALENCE)["expected_people"]
    assert wp["expected_people"] == saved, f"WorldPop gives {wp['expected_people']}, saved metrics say {saved}"
    sc = [v["expected_people_census_scaled"] for v in res.values()]
    out = dict(prevalence=C.FLOOD_PREVALENCE, census_2023=C.CENSUS_POP_2023, layers=res, excluded_layers=excluded,
               census_scaled_expected_people_across_layers=[min(sc), max(sc)],
               worldpop_reproduces_saved_exposure=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    for k, v in res.items():
        print(f"{k:9s} total {v['total_people']:>9,}  expected exposed {v['expected_people']:>7,}  "
              f"census-scaled {v['expected_people_census_scaled']:>7,}  share in p>0.5 pixels {v['share_in_pixels_p_above_0_5']}")
    return out


if __name__ == "__main__":
    run()
