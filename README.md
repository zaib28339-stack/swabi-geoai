# Too Much and Too Little Water — a GeoAI Spatial Decision Support System for Swabi, Pakistan

Swabi District (Khyber Pakhtunkhwa) faces floods and water shortage on the same landscape: the Kabul/Indus
floods of 2022, the deadly Gadoon-Amazai cloudburst of August 2025, and rain-fed uplands next to a
canal-irrigated core. This project turns open satellite data into a decision tool that ranks 1 km areas for
**flood protection / early warning** and **agricultural water support**, with evidence and uncertainty
attached to every recommendation.

| | |
|---|---|
| **Flood susceptibility** | Sentinel-1 flood inventory (2022, 2025) for the whole Peshawar Valley → LogReg, Decision Tree, Random Forest, SVM, XGBoost, MLP, patch CNN; nested **spatial block CV**; AlphaEarth foundation-model embeddings vs engineered factors; SHAP; **conformal prediction** |
| **Benchmarks** | Expert AHP weighted overlay; random-vs-spatial CV gap; train-outside-Swabi → test-in-Swabi; independent test on Sentinel-2 scars of the 2025 Gadoon flash flood |
| **Water stress** | FAO WaPOR v3 relative ET (AETI/RET), anomalies, irrigated vs rain-fed mapping, **LSTM** 1–3 dekad forecast vs persistence / climatology / XGBoost |
| **Agentic AI** | LLM agent with tools (fetch report → geocode village → terrain check) builds flash-flood points from news and PDMA reports |
| **SDSS** | Streamlit app: weights by sliders or **AHP pairwise comparison** (consistency check), ranking, **Monte Carlo weight sensitivity**, SHAP drivers per cell, water time series, decision-brief export |

## Results

| | Spatial block CV | |
|---|---|---|
| **XGBoost, engineered + AlphaEarth embeddings** | ROC-AUC 0.973, PR-AUC 0.952, F1 0.881 | selected model |
| XGBoost, engineered factors only | ROC-AUC 0.903, PR-AUC 0.846 | |
| Patch CNN | ROC-AUC 0.893, PR-AUC 0.817 | did not beat XGBoost |
| AHP expert overlay | ROC-AUC 0.640 | data-driven model wins |

* AlphaEarth foundation-model embeddings raised PR-AUC from 0.846 to 0.952.
* Random CV gave PR-AUC 0.975 vs 0.952 under spatial CV (modest autocorrelation inflation).
* Trained outside Swabi, tested inside Swabi: ROC-AUC 0.974.
* Conformal coverage 88.5% against a 90% target.
* Water forecast: XGBoost with lags (skill 0.22 vs climatology) beat LSTM and baselines.

## Limitations

* Flash floods are not captured: Gadoon 2025 scars sit at median percentile 43 (none in the top 20%).
  The ranking reflects river and plain flooding.
* Probabilities are inflated by the training class ratio (1 flooded : 2 dry); rankings are unaffected.
* Susceptibility is not a forecast of when flooding occurs.
* Prithvi / TerraMind fine-tuning is future work; the news agent is implemented but was not used in the results.

**Live app:** https://sir-shahid-number-dedoplss.streamlit.app/

## Repository

```
config.py               paths, band order (data contract between GEE and Python)
gee/export.py           Earth Engine: flood labels, factors, embeddings, WaPOR, flash scars → Drive
notebooks/01_gee_export.ipynb     run in Colab: start the Earth Engine exports
notebooks/02_run_pipeline.ipynb   run in Colab (T4 GPU): full pipeline
src/train_tabular.py    EDA, 6 models × 3 feature sets, nested spatial CV, SHAP, conformal, final model
src/ahp.py              AHP weights, consistency ratio, validation
src/cnn.py              patch CNN (PyTorch) under the same spatial CV
src/water.py            WaPOR water stress + LSTM forecast and baselines
src/agent/news_agent.py LLM tool-calling agent for news-based flood points
src/predict_map.py      Swabi maps, conformal classes, per-cell criteria and SHAP drivers
src/build_app_data.py   package results for the app
src/make_synthetic.py   synthetic data with the same schema (testing only)
app/app.py              the SDSS
```

## Run it

1. **Earth Engine export** — open `notebooks/01_gee_export.ipynb` in Colab, set your Earth Engine project ID and
   repo URL, run all. Check the flood/scar layers on the map, then wait for the export tasks (20–90 min).
2. **Pipeline** — open `notebooks/02_run_pipeline.ipynb` in Colab with a T4 GPU and run all (≈ 40–70 min).
   Optional: paste a free Gemini API key to run the news agent.
3. **App** — locally: `pip install -r app/requirements.txt && streamlit run app/app.py`.
   Deploy free on Streamlit Community Cloud with entry point `app/app.py`.

Test everything without Earth Engine: `python -m src.make_synthetic && python -m src.train_tabular --fast && python -m src.ahp && python -m src.cnn --epochs 2 && python -m src.water --epochs 2 && python -m src.predict_map && python -m src.build_app_data`.

## Design choices worth knowing

* **Spatial CV, not random splits.** Neighbouring pixels are near-duplicates; random splits overstate accuracy.
  Both are reported.
* **No leakage from embeddings.** AlphaEarth embeddings are taken from the year *before* each flood
  (2021 for 2022, 2024 for 2025), so the model cannot see the flood it predicts.
* **Calibrated uncertainty.** Mondrian split-conformal prediction with spatially grouped calibration turns
  probabilities into high / low / uncertain classes with a 90 % coverage guarantee.
* **Baselines first.** Every complex model (CNN, LSTM, foundation-model features) must beat a simple baseline
  under the same evaluation to be used.
* **Susceptibility ≠ forecast.** Flood maps show where flooding is likely, not when.

## Data

Copernicus Sentinel-1/2 and GLO-30 DEM · MERIT Hydro · CHIRPS · FAO WaPOR v3 · ESA WorldCover · WorldPop ·
JRC Global Surface Water · SoilGrids · Global Flood Database (Tellman et al., 2021) · FAO GAUL.
The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind (CC-BY 4.0).

## Team

Ali Zaib (475550) · Shaheer Hassan (462514) — CS-471 Machine Learning CEP, Spatial Decision Support Systems,
Water Resources Management.
