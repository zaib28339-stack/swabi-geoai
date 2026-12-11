# Too Much and Too Little Water — a GeoAI Spatial Decision Support System for Swabi, Pakistan

Swabi District (Khyber Pakhtunkhwa) faces floods and water shortage on the same landscape: the Kabul/Indus
floods of 2022, the deadly Gadoon-Amazai cloudburst of August 2025, and rain-fed uplands next to a
canal-irrigated core. This project turns open satellite data into a decision tool that ranks 1 km areas for
**flood protection / early warning** and **agricultural water support**, with evidence, uncertainty and
limitations attached to every recommendation.

| | |
|---|---|
| **Flood susceptibility** | Sentinel-1 flood inventory (2022, 2025) for the whole Peshawar Valley → LogReg, Decision Tree, Random Forest, SVM, XGBoost, MLP, patch CNN; nested **spatial block CV**; AlphaEarth foundation-model embeddings vs engineered factors; SHAP; **conformal prediction**; probabilities rescaled to an assumed flood prevalence and turned into **expected exposure** |
| **Stress tests** | Cross-event test (2022 ↔ 2025); gentle-terrain robustness check; expert AHP overlay; random-vs-spatial CV gap; train-outside-Swabi → test-in-Swabi; independent tests on Sentinel-2 scars of the 2025 Gadoon flash flood and on places named in news reports |
| **Water stress** | FAO WaPOR v3 relative ET (AETI/RET), anomalies, irrigated vs rain-fed mapping, **LSTM** 1–3 dekad forecast vs persistence / climatology / XGBoost, chosen on a validation year with gap-free windows and purged splits |
| **Agentic AI** | LLM agent with tools (fetch report → geocode village → terrain check) turns news reports into flood locations; every location checked by hand |
| **SDSS** | Streamlit app: weights by sliders or **AHP pairwise comparison** (consistency check), ranking, **Monte Carlo weight sensitivity**, SHAP drivers per cell, hill cells flagged as outside the flood model's domain, water time series, decision brief with caveats, **Limitations** tab |

**Live app:** https://sir-shahid-number-dedoplss.streamlit.app/

| Map and ranking | Weight sensitivity | Limitations |
|---|---|---|
| ![Flood priority cells over the ML susceptibility layer, with hill cells outside the flood model's domain outlined](docs/screenshots/map.png) | ![Monte Carlo weight sensitivity: share of draws in which each priority cell stays in the top set](docs/screenshots/sensitivity.png) | ![Limitations tab stating each limitation with its numbers](docs/screenshots/limitations.png) |

## Results

### Flood susceptibility (spatial block CV: 15,000 samples, 95 blocks of 10 km)

| Model | ROC-AUC | PR-AUC | |
|---|---|---|---|
| **XGBoost, engineered + AlphaEarth embeddings** | **0.973** | **0.952** | selected (F1 0.881) |
| same features, gentle terrain only (slope < 5°)¹ | 0.975 | 0.963 | robustness check |
| XGBoost, embeddings only | 0.950 | 0.915 | |
| XGBoost, engineered factors only | 0.903 | 0.846 | |
| Patch CNN | 0.893 | 0.817 | did not beat XGBoost |
| AHP expert overlay | 0.640 | 0.481 | |

¹ Fixed-parameter XGBoost (`src/audit_checks.py`); with the same settings on all points: 0.973 / 0.953.

* **Within an event, embeddings help:** PR-AUC 0.846 → 0.952 when AlphaEarth embeddings are added.
* **Across events, that gain is not shown.** Trained on one flood and tested on the other (in new 10 km blocks),
  ROC-AUC fell to 0.54–0.68 and the PR-AUC gain from embeddings was +0.011 [−0.037, +0.065] (2022 → 2025) and
  −0.126 [−0.175, −0.077] (2025 → 2022), 95 % block-bootstrap intervals. The two label sets differ: 11 % of 2022
  flood samples lie in Swabi against 67 % for 2025, only 37 % of 2025 flood samples lie within 1 km of a 2022 one,
  and 2022 also includes historical MODIS floods. The test therefore cannot separate poor transfer from
  differences in geography and labels. **The headline numbers describe mapping the footprint of the 2022/2025
  events in unseen places, not predicting a new event.**
* **The label slope mask does not inflate the score.** Flood labels exist only below 5° slope; restricting the
  evaluation to that terrain leaves skill unchanged (table above).
* Random CV gave PR-AUC 0.975 against 0.952 under spatial CV. Trained outside Swabi and tested inside: ROC-AUC 0.974.
* Conformal sets reached 88.5 % coverage against a 90 % target under spatial CV (dry samples 87.3 %).

### Exposure (probabilities rescaled to an assumed flood prevalence)

At an assumed 5 % of pixels flooding in an event like 2022/2025: **112,838 people** (WorldPop 2020), 12,988 ha of
cropland and 180.5 km² expected to flood. Across 1–20 % prevalence the people estimate runs from 75,716 to 154,933:
the model is overconfident, so the totals move far less than the assumption. WorldPop 2020 sums to 1.33 million
people in Swabi, 70 % of the 2023 census (1.89 million); scaled evenly to the census, the 5 % estimate is about
160,000. Report these as ranges.

### Flash floods in the hills

* **401 of 1,551 cells (26 %, about 168,000 people by WorldPop) are mostly steep** (at least half their pixels ≥ 5°). The flood
  labels treat such ground as dry, so the model cannot assess these cells; the app outlines them and warns.
* **Two independent checks agree:** the 400 Sentinel-2 scar points of the August 2025 Gadoon cloudburst sit at a
  median percentile of 43 within Swabi (none in the top 20 %), and the 7 news-reported places inside the map at 43
  (none in the top 20 %).
* **No hill model was trained:** the 400 scar points fall on only 68 distinct 90 m pixels (56 in the hills, 2 blocks
  of 5 km), too few and too clustered for spatial validation. Screening each factor against the other hill pixels
  shows the scars sit in valley floors (close to rivers, low HAND and TPI, bare ground); the AHP overlay ranks them
  well within the hills (AUC 0.96). This rests on one storm in one area.

### News-report agent

The agent read 10 reports of the 2025 floods and returned 8 distinct locations (duplicates merged). All 8 were
checked on a map: the pin was at the named village or town in every case (95 % Wilson interval 0.68–1.00). This
checks geocoding, not that flooding occurred at the point. The verified table is `outputs/news_points_verified.csv`.

### Water stress

FAO WaPOR v3 relative ET (AETI/RET) for 1,452 cropland cells, 2018-01 to 2026-11.
Train to 2023, validate on 2024, test once on 2025–26. Forecast windows use only consecutive dekads, and
5,808 windows whose targets crossed a split date were removed.

| Forecaster | Test skill vs climatology | 95 % interval (cell bootstrap) | 2024 validation skill |
|---|---|---|---|
| XGBoost with rainfall lags (selected on 2024) | 0.209 | [0.202, 0.217] | 0.114 |
| XGBoost without rainfall (used today) | 0.151 | [0.143, 0.160] | 0.024 |
| LSTM | 0.160 | [0.151, 0.169] | -0.020 |
| Persistence (last value) | -0.149 | [-0.167, -0.134] | -0.648 |

* Skill falls with lead time: XGBoost with rainfall lags scores 0.39 one dekad ahead, 0.21 two and 0.04 three.
  The app uses the 1-dekad forecast.
* Skill differs between years (0.11 on 2024, 0.21 on 2025–26) by more than the interval shows, because the
  interval covers variation between cells only.
* XGBoost beat our LSTM: test MAE difference −0.0041 to −0.0037 (95 % interval; negative favours XGBoost). The
  LSTM's validation error was lowest after training round 1 of 15 (that checkpoint is evaluated), so read this as
  XGBoost beating our LSTM, not LSTMs in general.
* Rainfall (CHIRPS) was not yet published from 2026-10-01. Those dekads count as missing, not as zero rain:
  2,904 test windows that would use them were left out, and today's forecast uses XGBoost without rainfall
  (test skill 0.15).
* 44 % of cells are classed as irrigated (threshold 0.437 on pre-monsoon relative ET; not field-checked).

## Limitations

* **Skill on a new flood event is unproven** (cross-event test above); the model has no event-rainfall input.
* **Hills are outside the flood model's domain.** A low flood score in a hill cell is not evidence of safety.
* **Probabilities rest on an assumed prevalence** (5 %, range 1–20 %), and the model is overconfident.
* **Population is a WorldPop 2020 estimate**, about 70 % of the 2023 census; exposure counts are likely low.
* **Conformal coverage is 88.5 %**, not the nominal 90 %: the guarantee assumes exchangeable data, which new
  places do not provide.
* **Small evidence sets:** hill scars come from one storm and 56 pixels; the news agent gives 8 places.
* **Water forecast skill is modest and varies:** it falls with lead time and differs between years; rainfall for
  the latest dekads is not yet published, so today's forecast runs without it. The irrigated / rain-fed split is a
  threshold on pre-monsoon relative ET and has not been field-checked.
* **Susceptibility is not a forecast** of when flooding occurs. Prithvi / TerraMind fine-tuning was not done.

The app's **Limitations** tab states each of these with the numbers behind it.

## Repository

```
config.py                 paths, band order (data contract between GEE and Python), label slope limit, census totals
gee/export.py             Earth Engine: flood labels, factors, embeddings, WaPOR, flash scars → Drive
notebooks/01_gee_export.ipynb     Colab: start the Earth Engine exports
notebooks/02_run_pipeline.ipynb   Colab (T4 GPU): full pipeline
src/train_tabular.py      EDA, 6 models × 3 feature sets, nested spatial CV, SHAP, conformal, final model
src/ahp.py                AHP weights, consistency ratio, validation
src/cnn.py                patch CNN (PyTorch) under the same spatial CV
src/cross_event.py        train on one flood event, test on the other; embedding-gain intervals
src/audit_checks.py       population vs census, gentle-terrain robustness, overlap of the two events
src/water.py              WaPOR water stress, LSTM and baselines (gap-free windows, purged splits, CIs)
src/agent/news_agent.py   LLM tool-calling agent for news-based flood locations; --evaluate for precision
src/predict_map.py        Swabi maps, conformal classes, calibrated probabilities, expected exposure, SHAP drivers
src/prevalence.py         prior-shift correction and exposure scenarios
src/flash_screen.py       hill-only screening of factors against the Gadoon scar points
src/build_app_data.py     package results for the app; flags hill cells
src/make_synthetic.py     synthetic data with the same schema (testing only)
app/app.py                the SDSS
```

## Run it

1. **Earth Engine export**: open `notebooks/01_gee_export.ipynb` in Colab, set your Earth Engine project ID,
   run all and wait for the export tasks (20–90 min).
2. **Pipeline**: open `notebooks/02_run_pipeline.ipynb` in Colab with a T4 GPU and run all (about 60–90 min).
   The news agent needs a free Gemini API key and a hand check of its locations before `--evaluate`.
3. **App**: `pip install -r app/requirements.txt && streamlit run app/app.py`. Deployed on Streamlit Community
   Cloud with entry point `app/app.py`.

`requirements.txt` pins scikit-learn 1.6.1, the version that saved `outputs/models/final.joblib`; later versions
cannot load it. Use Python 3.10–3.13 (Colab works). The app itself does not need scikit-learn.

On Windows, if rasterio reports that `proj.db` "comes from another PROJ installation" (PostgreSQL/PostGIS sets
`PROJ_LIB` system-wide), clear it for the session before running:
`Remove-Item Env:PROJ_LIB, Env:PROJ_DATA -ErrorAction SilentlyContinue`.

Test the pipeline without Earth Engine (synthetic data, numbers meaningless):
`python -m src.make_synthetic && python -m src.train_tabular --fast && python -m src.ahp && python -m src.cnn --epochs 2 && python -m src.water --epochs 2 && python -m src.cross_event --fast && python -m src.audit_checks --fast && python -m src.predict_map && python -m src.build_app_data`.
`src.flash_screen` needs real hill terrain and does not run on synthetic data.

## Design choices worth knowing

* **Spatial CV, not random splits.** Neighbouring pixels are near-duplicates; random splits overstate accuracy.
  Both are reported.
* **No leakage from embeddings.** AlphaEarth embeddings come from the year *before* each flood
  (2021 for 2022, 2024 for 2025), so the model cannot see the flood it predicts.
* **Stated model domain.** Cells the flood labels could not cover (steep hills) are flagged, not scored as safe.
* **Calibrated uncertainty.** Mondrian split-conformal prediction with spatially grouped calibration turns
  probabilities into high / low / uncertain classes; coverage is measured under spatial CV, not assumed.
* **Honest time-series evaluation.** Forecast windows never bridge missing dekads, no training target crosses a
  split date, the forecaster is chosen on 2024 and the 2025–26 test is reported once with intervals.
* **Missing is not zero.** CHIRPS rainfall reaches Earth Engine months late; dekads without published rainfall
  are kept as missing (`src/water.py` detects them in existing exports; `gee/export.py` now masks them, a change not
  yet re-run in Earth Engine), never as a
  drought, and the current forecast falls back to a model that needs no rainfall.
* **Baselines first.** Every complex model (CNN, LSTM, foundation-model features) must beat a simple baseline
  under the same evaluation to be used.

## Data

Copernicus Sentinel-1/2 and GLO-30 DEM · MERIT Hydro · CHIRPS · FAO WaPOR v3 · ESA WorldCover · WorldPop ·
JRC Global Surface Water · SoilGrids · Global Flood Database (Tellman et al., 2021) · FAO GAUL · Pakistan Bureau of
Statistics census 2017 and 2023 · OpenStreetMap Nominatim (geocoding).
The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind (CC-BY 4.0).

## Team

Ali Zaib (475550) · Shaheer Hassan (462514) — CS-471 Machine Learning CEP, Spatial Decision Support Systems,
Water Resources Management.
