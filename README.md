# Too Much and Too Little Water — a GeoAI Spatial Decision Support System for Swabi, Pakistan

Swabi District (Khyber Pakhtunkhwa) faces floods and water shortage on the same landscape: the Kabul/Indus
floods of 2022, the deadly Gadoon-Amazai cloudburst of August 2025, and rain-fed uplands next to a
canal-irrigated core. This project turns open satellite data into a decision tool that ranks 1 km areas for
**flood protection / early warning** and **agricultural water support**, with evidence, uncertainty and
limitations attached to every recommendation.

| | |
|---|---|
| **Flood susceptibility** | Sentinel-1 flood inventory (2022, 2025) for the whole Peshawar Valley → LogReg, Decision Tree, Random Forest, SVM, XGBoost, MLP, patch CNN; nested **spatial block CV**; AlphaEarth foundation-model embeddings vs engineered factors; SHAP; **conformal prediction**; probabilities rescaled to an assumed flood prevalence and turned into **expected exposure** |
| **Stress tests** | Cross-event test (2022 ↔ 2025); gentle-terrain robustness check; expert AHP overlay; random-vs-spatial CV gap; train-outside-Swabi → test-in-Swabi; independent tests on Sentinel-2 scars of the 2025 Gadoon flash flood and on places named in news reports; **area of applicability**; **design-based accuracy** at the valley's true flood share; a second population layer; event rainfall |
| **Foundation models** | AlphaEarth embeddings as features; **Prithvi-EO-2.0** water maps as an independent check of the flood labels; **TerraMind** fine-tuned and compared with XGBoost on the same held-out blocks |
| **Water stress** | FAO WaPOR v3 relative ET (AETI/RET), anomalies, irrigated vs rain-fed mapping, **LSTM** 1–3 dekad forecast vs persistence / climatology / XGBoost, chosen on a validation year with gap-free windows and purged splits; agreement with MODIS MOD16 |
| **Agentic AI** | LLM agent with tools (fetch report → geocode village → terrain check) turns news reports into flood locations; every location checked by hand |
| **SDSS** | Streamlit app: weights by sliders or **AHP pairwise comparison** (consistency check), ranking, **Monte Carlo weight sensitivity**, SHAP drivers per cell, hill cells flagged as outside the flood model's domain, water time series, decision brief with caveats; pages for an overview, priorities (map, robustness, cell details), evidence and **limitations** |

**Live app:** https://sir-shahid-number-dedoplss.streamlit.app/

| Overview | Priority map | Limitations |
|---|---|---|
| ![Overview page: the two decisions, headline numbers and the limitations to read first](docs/screenshots/overview.png) | ![Flood priority map: priority score, top cells outlined, hill cells outside the flood model's domain dashed, places from 2025 flood reports](docs/screenshots/map.png) | ![Limitations page stating each limitation with its numbers](docs/screenshots/limitations.png) |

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
  differences in geography and labels. Neither season stood out in CHIRPS rainfall (1 Jul–10 Sep totals over the
  valley rank 10th and 9th of 26 years, the wettest day at any Swabi pixel 18th and 19th). **The headline numbers
  describe mapping the footprint of the 2022/2025 events in unseen places, not predicting a new event.**
* **The label slope mask does not inflate the score.** Flood labels exist only below 5° slope; restricting the
  evaluation to that terrain leaves skill unchanged (table above).
* Random CV gave PR-AUC 0.975 against 0.952 under spatial CV. Trained outside Swabi and tested inside: ROC-AUC 0.974.
* Conformal sets reached 88.5 % coverage against a 90 % target under spatial CV (dry samples 87.3 %).

### Accuracy at the valley's true flood share (design-based)

The training points are a stratified random sample with one flooded point for every two dry ones, but only 2.7 %
of labelled valley cells flooded (4.8 % in 2022, 0.6 % in 2025). Weighting each point by the number of valley
cells it stands for (Wadoux et al. 2021) gives the accuracy a user of the map would see. Fixed-parameter XGBoost
(`src/design_accuracy.py`), 95 % intervals from a stratified bootstrap:

| Validation | ROC-AUC, sample | PR-AUC, sample | ROC-AUC, valley | PR-AUC, valley | Precision at 0.5, valley |
|---|---|---|---|---|---|
| Random CV | 0.986 | 0.974 | 0.986 | 0.778 [0.746, 0.813] | 0.37 |
| Spatial CV (10 km blocks) | 0.972 | 0.950 | 0.969 | 0.668 [0.639, 0.698] | 0.34 |

Ranking is unaffected by how rare floods are; precision is not. At a 0.5 threshold about a third of the cells
flagged as flooded actually flooded, while 85 % of flooded cells were flagged (spatial CV). Use the map to rank cells,
not to count flooded ones.

### Where the model extrapolates (area of applicability)

Each 90 m pixel gets the dissimilarity index of Meyer & Pebesma (2021): its distance to the nearest training point
in the model's standardised input space, weighted by mean |SHAP| importance and divided by the mean distance between
training points. The threshold is the one the CAST package uses, the largest cross-validated training value that is
not an outlier (0.491); the paper's preprint used the 95th percentile instead.

* **1.4 % of Swabi's pixels (0.6 % of its people) are outside the area**, 12 of 1,551 cells mostly so; 80 % of
  those pixels lie in hill cells, which are already outside the model's domain.
* Skill falls as training points become less like the rest: spatial-CV ROC-AUC 0.982 in the most typical fifth,
  0.939 in the least typical; 0.881 for the 306 training points beyond the threshold.
* The app shows the area as a purple layer and warns in the cell details.

### Foundation models

* **Prithvi-EO-2.0** (fine-tuned on Sen1Floods11) mapped water on one clear Sentinel-2 day after each flood.
  It agrees with the Sentinel-1 labels in 2022 (IoU 0.54; 81 % of labelled flood pixels found) but hardly in 2025
  (IoU 0.07; 15 %): the 2025 labels are scattered field-sized patches, while Prithvi sees water along the rivers, so
  part of the 2025 labels may be ponding or irrigation. The susceptibility map ranks Prithvi's water highly in both
  years (ROC-AUC 0.91 and 0.89).
* **TerraMind** (small, frozen encoder with a U-Net decoder) was fine-tuned on pre-event Sentinel-2, Sentinel-1 and
  elevation patches and compared with XGBoost on the same held-out 10 km blocks (gentle terrain, ROC-AUC):

  | Test | TerraMind | XGBoost | Difference [95 % block bootstrap] |
  |---|---|---|---|
  | New places, same events (fold 0) | 0.910 | 0.980 | −0.070 [−0.127, −0.018] |
  | New places, same events (fold 1) | 0.881 | 0.968 | −0.087 [−0.177, −0.033] |
  | Train 2022 → test 2025, new places, 5 folds pooled | 0.512 | 0.651 | −0.139 [−0.251, −0.042] |

  Per fold, train 2022 → test 2025: TerraMind 0.80, 0.45, 0.20, 0.21, 0.48 against XGBoost 0.87, 0.66, 0.54, 0.55,
  0.65. TerraMind is worse on every fold: near chance on folds 1 and 4 and clearly inverted on folds 2 and 3, where
  it ranks dry places above flooded ones. Fold 0 was trained twice on the same patches and
  scored 0.69 and 0.80, so training randomness alone moves it by about 0.1. The first run's files were lost with
  its Colab session; its numbers were rebuilt from the printed output (`src/fm/recover_run.py`), and the XGBoost
  side reproduces every printed value.

### Exposure (probabilities rescaled to an assumed flood prevalence)

At an assumed 5 % of pixels flooding in an event like 2022/2025: **112,838 people** (WorldPop 2020), 12,988 ha of
cropland and 180.5 km² expected to flood. Across 1–20 % prevalence the people estimate runs from 75,716 to 154,933:
the model is overconfident, so the totals move far less than the assumption. WorldPop 2020 sums to 1.33 million
people in Swabi, 70 % of the 2023 census (1.89 million); scaled evenly to the census, the 5 % estimate is about
160,000.

The population layer matters more than the prevalence. GHS-POP 2020 counts more people (1.78 million in the mapped
pixels) but places far fewer of them in flood-prone cells (1.3 % of its people sit in pixels with p > 0.5, against
8.1 % for WorldPop). Census-scaled, expected exposure at 5 % prevalence is **27,750 with GHS-POP and 160,431 with
WorldPop** (17,459–220,281 across both layers and 1–20 % prevalence). Meta's HRSL layer covers only 9 % of the
census in Swabi and was not used. Report these as ranges.

### Flash floods in the hills

* **401 of 1,551 cells (26 %, about 168,000 people by WorldPop) are mostly steep** (at least half their pixels ≥ 5°). The flood
  labels treat such ground as dry, so the model cannot assess these cells; the app outlines them and warns.
* **Two independent checks agree:** the 400 Sentinel-2 scar points of the August 2025 Gadoon cloudburst sit at a
  median percentile of 43.3 within Swabi (none in the top 20 %), and the 7 news-reported places inside the map at
  42.9 (none in the top 20 %).
* **No hill model was trained:** the 400 scar points fall on only 68 distinct 90 m pixels (56 in the hills, 2 blocks
  of 5 km), too few and too clustered for spatial validation. Screening each factor against the other hill pixels
  shows the scars sit in valley floors (close to rivers, low HAND and TPI, bare ground); the AHP overlay ranks them
  well within the hills (AUC 0.96). This rests on one storm in one area.

### News-report agent

The agent read 10 reports of the 2025 floods and returned 8 distinct locations (duplicates merged). All 8 were
checked on a map: the pin was at the named village or town in every case (95 % Wilson interval 0.68–1.00). This
checks geocoding, not that flooding occurred at the point. The verified table is `outputs/news_points_verified.csv`.

### Water stress

FAO WaPOR v3 relative ET (AETI/RET) for 1,452 cropland cells, January 2018 to November 2026.
Train to 2023, validate on 2024, test once on 2025–26. Forecast windows use only consecutive dekads, and
5,808 windows whose targets crossed a split date were removed.

| Forecaster | Test skill vs climatology | 95 % interval (cell bootstrap) | 2024 validation skill |
|---|---|---|---|
| XGBoost with rainfall lags (selected on 2024) | 0.223 | [0.216, 0.230] | 0.089 |
| XGBoost without rainfall (used today) | 0.175 | [0.168, 0.183] | 0.024 |
| LSTM | 0.213 | [0.206, 0.222] | 0.010 |
| Persistence (last value) | -0.076 | [-0.090, -0.062] | -0.648 |

* Skill falls with lead time: XGBoost with rainfall lags scores 0.39 one dekad ahead, 0.23 two and 0.06 three
  (the LSTM 0.39, 0.21 and 0.05). The app uses the 1-dekad forecast.
* Skill differs between years (0.09 on 2024, 0.22 on 2025–26) by more than the interval shows, because the
  interval covers variation between cells only.
* XGBoost edged our LSTM: test MAE difference −0.0010 to −0.0005 (95 % interval; negative favours XGBoost). The
  LSTM's validation error was lowest after training round 7 of 15 (that checkpoint is evaluated), so read this as
  XGBoost beating our LSTM, not LSTMs in general.
* Rainfall is summed over each WaPOR dekad's true length (8–11 days); CHIRPS was not yet published from
  2026-11-01, so today's forecast uses XGBoost without rainfall (test skill 0.18). Dekads without published
  rainfall count as missing, not as zero rain.
* 44 % of cells are classed as irrigated (threshold 0.437 on pre-monsoon relative ET; not field-checked).
* **Agreement with an independent product:** against MODIS MOD16 evapotranspiration (2018–2024, 1,446 cropland
  cells) the seasonal cycle agrees moderately (median r 0.55 per cell) but month-to-month anomalies, which the
  stress index uses, only weakly (median r 0.21; irrigated 0.12, rain-fed 0.32). WaPOR is higher by a median
  1.3 mm/day. This is agreement with another satellite product, not validation against field data.

## Limitations

* **Skill on a new flood event is unproven** (cross-event test above); the model has no event-rainfall input, and
  the TerraMind foundation model transfers between events worse than XGBoost.
* **Precision on the map is lower than on the training sample:** spatial-CV PR-AUC 0.950 on the sample, 0.668 at
  the valley's true flood share.
* **The 2025 flood labels are uncertain:** they overlap Prithvi's water map far less than the 2022 labels do.
* **Hills are outside the flood model's domain.** A low flood score in a hill cell is not evidence of safety.
* **Probabilities rest on an assumed prevalence** (5 %, range 1–20 %), and the model is overconfident.
* **Exposure depends on the population layer:** census-scaled at 5 % prevalence, 27,750 people with GHS-POP and
  160,431 with WorldPop. WorldPop sums to about 70 % of the 2023 census.
* **Conformal coverage is 88.5 %**, not the nominal 90 %: the guarantee assumes exchangeable data, which new
  places do not provide.
* **Small evidence sets:** hill scars come from one storm and 56 pixels; the news agent gives 8 places.
* **Water forecast skill is modest and varies:** it falls with lead time and differs between years; rainfall for
  the latest dekads is not yet published, so today's forecast runs without it. The irrigated / rain-fed split is a
  threshold on pre-monsoon relative ET and has not been field-checked.
* **The water-stress signal has little independent support:** WaPOR's anomalies agree weakly with MODIS (median
  r 0.21), least in irrigated cells (0.12).
* **Susceptibility is not a forecast** of when flooding occurs.

The app's **Limitations** page states each of these with the numbers behind it.

## Related work

**Local flood studies.** Susceptibility maps for the Peshawar Vale, Swat and Khyber Pakhtunkhwa report AUCs near 0.9, but the data-driven ones are checked on held-out points from the same single inventory ([Saeed et al. 2021](https://doi.org/10.3390/su132413953); [Rahman et al. 2023](https://doi.org/10.3389/fenvs.2023.1178540); [Ahmad et al. 2025](https://doi.org/10.1007/s11069-025-07109-2)). None tests a second flood event or held-out regions.

**Validation.** Random splits overstate accuracy when data are spatially correlated ([Roberts et al. 2017](https://doi.org/10.1111/ecog.02881); [Ploton et al. 2020](https://doi.org/10.1038/s41467-020-18321-y); [Kumar et al. 2025](https://doi.org/10.3390/rs17020213)), though spatial blocks can lean pessimistic and a probability sample allows design-based estimates instead ([Wadoux et al. 2021](https://doi.org/10.1016/j.ecolmodel.2021.109692)). Predictions far from the training data in predictor space should be flagged ([Meyer & Pebesma 2021](https://doi.org/10.1111/2041-210X.13650)). Models also lose skill on new flood events ([Pakdehi et al. 2024](https://doi.org/10.5194/nhess-24-3537-2024)). Hence our nested spatial blocks, the 2022 ↔ 2025 test, the design-based estimate and the area of applicability.

**Foundation models.** Prithvi-EO-2.0, TerraMind and AlphaEarth embeddings are strong on benchmarks ([Szwarcman et al. 2024](https://doi.org/10.48550/arXiv.2412.02732); [Jakubik et al. 2025](https://doi.org/10.48550/arXiv.2504.11171); [Brown et al. 2025](https://doi.org/10.48550/arXiv.2507.22291)), but do not consistently beat a supervised U-Net ([Marsocci et al. 2024](https://doi.org/10.48550/arXiv.2412.04204)). We test them on held-out places and events rather than assume a gain.

**Exposure, decisions, water.** Population layers change exposure counts by up to 60% ([Smith et al. 2019](https://doi.org/10.1038/s41467-019-09282-y)), so we compare WorldPop with GHS-POP, scale both to the census and report the range. Few GIS multicriteria studies treat uncertainty ([Malczewski 2006](https://doi.org/10.1080/13658810600661508)), so the AHP weights get Monte Carlo sensitivity. Relative ET is an established drought signal ([Anderson et al. 2011](https://doi.org/10.1175/2010JCLI3812.1), not read in full), and WaPOR ranked among the better evapotranspiration products in African basins ([Weerasinghe et al. 2020](https://doi.org/10.5194/hess-24-1565-2020), not read in full), but it has no local validation, so we compare it with MODIS. LSTMs match conceptual hydrological models but need long input records ([Kratzert et al. 2018](https://doi.org/10.5194/hess-22-6005-2018)).

The full review, with what each paper shows, is in the report (section "Related work").

## Repository

```
config.py                 paths, band order (data contract between GEE and Python), label slope limit, census totals
gee/export.py             Earth Engine: flood labels, factors, embeddings, WaPOR, flash scars → Drive
notebooks/01_gee_export.ipynb     Colab: start the Earth Engine exports
notebooks/02_run_pipeline.ipynb   Colab (T4 GPU): full pipeline
notebooks/03_foundation_models.ipynb   Colab: Prithvi cross-check and TerraMind (results saved to Drive as they finish)
notebooks/04_gap_exports.ipynb    Colab: exports for the checks (label strata, GHS-POP, MODIS ET, CHIRPS seasons)
gee/gaps.py               Earth Engine exports used by notebook 04
data/spatial_folds.csv    the fixed spatial CV folds (block → fold) used by every model
src/train_tabular.py      EDA, 6 models × 3 feature sets, nested spatial CV, SHAP, conformal, final model
src/ahp.py                AHP weights, consistency ratio, validation
src/cnn.py                patch CNN (PyTorch) under the same spatial CV
src/cross_event.py        train on one flood event, test on the other; embedding-gain intervals
src/audit_checks.py       population vs census, gentle-terrain robustness, overlap of the two events
src/aoa.py                area of applicability of the flood model (dissimilarity index, CAST threshold)
src/design_accuracy.py    design-based accuracy at the valley's true flood share (stratified sample weights)
src/pop_layers.py         expected exposure under WorldPop and GHS-POP, census-scaled
src/event_drivers.py      CHIRPS rainfall of the 2022 and 2025 seasons against 2000–2025
src/fm/                   Prithvi-EO-2.0 water cross-check; TerraMind patches, configs and evaluation vs XGBoost;
                          recover_run.py rebuilds the first Colab run's results from its saved notebook
src/water.py              WaPOR water stress, LSTM and baselines (gap-free windows, purged splits, CIs)
src/wapor_check.py        WaPOR vs MODIS MOD16 agreement (seasonal cycle, anomalies, bias)
src/agent/news_agent.py   LLM tool-calling agent for news-based flood locations; --evaluate for precision
src/predict_map.py        Swabi maps, conformal classes, calibrated probabilities, expected exposure, SHAP drivers
src/prevalence.py         prior-shift correction and exposure scenarios
src/flash_screen.py       hill-only screening of factors against the Gadoon scar points
src/build_app_data.py     package results for the app; flags hill cells
src/make_synthetic.py     synthetic data with the same schema (testing only)
app/app.py                the SDSS (pages: Overview, Priorities, Evidence, Limitations, About)
.streamlit/config.toml    the app's theme
```

## Run it

1. **Earth Engine export**: open `notebooks/01_gee_export.ipynb` in Colab, set your Earth Engine project ID,
   run all and wait for the export tasks (20–90 min).
2. **Pipeline**: open `notebooks/02_run_pipeline.ipynb` in Colab with a T4 GPU and run all (about 60–90 min).
   The news agent needs a free Gemini API key and a hand check of its locations before `--evaluate`.
3. **App**: `pip install -r app/requirements.txt && streamlit run app/app.py` from the repository root (Streamlit
   1.68 or later). Deployed on Streamlit Community Cloud with entry point `app/app.py`.

`requirements.txt` pins scikit-learn 1.6.1, the version that saved `outputs/models/final.joblib`; later versions
cannot load it. Use Python 3.10–3.13 (Colab works). The app itself does not need scikit-learn.
The checks added later (`src.aoa`, `src.design_accuracy`, `src.pop_layers`, `src.wapor_check`, `src.event_drivers`,
and the water model re-run) do not load the saved model; they were run on Windows with Python 3.14.7,
scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.2 and NumPy 2.5.5. With the same data and packages on Linux
(Python 3.13), the two XGBoost-based checks differ in the third decimal (PR-AUC up to 0.02 for the rare 2025
class). Notebook 03 (Prithvi, TerraMind) needs a T4 GPU on Colab for training; downloading patches does not.

On Windows, if rasterio reports that `proj.db` "comes from another PROJ installation" (PostgreSQL/PostGIS sets
`PROJ_LIB` system-wide), clear it for the session before running:
`Remove-Item Env:PROJ_LIB, Env:PROJ_DATA -ErrorAction SilentlyContinue`.

Test the pipeline without Earth Engine (synthetic data, numbers meaningless):
`python -m src.make_synthetic && python -m src.train_tabular --fast && python -m src.ahp && python -m src.cnn --epochs 2 && python -m src.water --epochs 2 && python -m src.cross_event --fast && python -m src.audit_checks --fast && python -m src.predict_map && python -m src.build_app_data`.
`src.flash_screen` needs real hill terrain and does not run on synthetic data.

## Design choices worth knowing

* **Spatial CV, not random splits.** Neighbouring pixels are near-duplicates; random splits overstate accuracy.
  Both are reported, and a design-based estimate gives accuracy at the true flood share.
* **Fixed folds.** `GroupKFold` breaks ties between equal-sized blocks differently from scikit-learn 1.9 on, moving
  1,018 of 15,000 points; the split behind the saved results is frozen in `data/spatial_folds.csv`, so every
  model, check and the TerraMind runs use the same folds on any machine.
* **No leakage from embeddings.** AlphaEarth embeddings come from the year *before* each flood
  (2021 for 2022, 2024 for 2025), so the model cannot see the flood it predicts.
* **Stated model domain.** Cells the flood labels could not cover (steep hills) are flagged, not scored as safe.
* **Calibrated uncertainty.** Mondrian split-conformal prediction with spatially grouped calibration turns
  probabilities into high / low / uncertain classes; coverage is measured under spatial CV, not assumed.
* **Honest time-series evaluation.** Forecast windows never bridge missing dekads, no training target crosses a
  split date, the forecaster is chosen on 2024 and the 2025–26 test is reported once with intervals.
* **Missing is not zero.** CHIRPS rainfall reaches Earth Engine months late; `gee/export.py` sums rainfall over
  each dekad's true length and masks dekads it does not fully cover, so they are kept as missing, never as a
  drought, and the current forecast falls back to a model that needs no rainfall.
* **Baselines first.** Every complex model (CNN, LSTM, foundation-model features) must beat a simple baseline
  under the same evaluation to be used.

## Data

Copernicus Sentinel-1/2 and GLO-30 DEM · MERIT Hydro · CHIRPS · FAO WaPOR v3 · MODIS MOD16A2GF · ESA WorldCover ·
WorldPop · GHS-POP R2023A (JRC) · JRC Global Surface Water · SoilGrids · Global Flood Database (Tellman et al., 2021) ·
FAO GAUL and geoBoundaries · Pakistan Bureau of Statistics census 2017 and 2023 · OpenStreetMap Nominatim (geocoding).
The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind (CC-BY 4.0).
Models: Prithvi-EO-2.0 (IBM and NASA) and TerraMind (IBM and ESA), via TerraTorch.

## Team

Ali Zaib (475550) · Shaheer Hassan (462514) — CS-471 Machine Learning CEP, Spatial Decision Support Systems,
Water Resources Management.
