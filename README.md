# Predicting post-fire vegetation recovery on unseen fires in Türkiye

AID202 Foundations of Machine Learning, Fall 2026, Project 03 · Doğan Ergezen, Samet Köse

We predict the May NDVI of each 1 km cell one, three and five springs after a fire (May 2022, 2024, 2026) from data available 30 days after the fire, for 15 EFFIS fires of the 2021 season in seven provinces of southern Türkiye (2,007 cells). Every score is measured with leave-one-fire-out cross-validation.

| Folder | Content |
|---|---|
| root, `data_collection/`, `data_preprocessing/` | Steps 01–03b: fire selection, Sentinel-2 / ERA5-Land / AlphaEarth download and preprocessing (Google Earth Engine) |
| `data/` | Processed tables and metadata of the 15 fires used in the analysis (raw downloads are not included, see `.gitignore`) |
| `data_analysis/` | Notebooks 04–14, shared `modeling.py` and `common.py`, all outputs and figures, `REPORT.md`, `LEAKAGE_PREVENTION.md` |
| `follow_up_analyses/` | Follow-up analyses after the main results (R², regions, learning curve, fire 51240, land cover and terrain, what the embeddings encode) |
| `next_steps/` | Tests of the next steps (fire-specific recovery fraction, per-cell uncertainty, forest-type and forest-loss layers) |
| `archive/` | Superseded early analysis notebooks |

## Data collection and preprocessing (01–03b)

Extract the entire folder and open the `01_select_and_run.ipynb` file (located in the root directory) in Jupyter. If any packages are missing, run `%pip install -r requirements-wildfire.txt` within this folder and restart the kernel. The full EFFIS burned-area shapefile must be at `data/raw/fires/effis/modis.ba.poly.shp` (or set `source_shp`).

## 01 · Select candidates

The first code cell reads the EFFIS shapefile and lists every record in Türkiye whose `FIREDATE` year is between 2018 and 2021 and whose `AREA_HA` exceeds 1,000, with the reason when a fire is not eligible. A fire is eligible when its province has an Aegean or Mediterranean coastline (`MEDITERRANEAN_PROVINCES` in `selection.py`; EFFIS may write `?` for Turkish letters, which is handled), at least 50 % of its perimeter is natural vegetation (EFFIS land-cover columns `BROADLEA`, `CONIFER`, `MIXED`, `SCLEROPH`, `TRANSIT`, `OTHERNATLC`), and it started on or after 1 May and ended in the same year. The settings `YEARS`, `N_FIRES` (default 15), `MIN_NATURAL_PCT` and `KEEP_IDS` are at the top of the cell. Why 2018–2021: the May +4 y target of a 2021 fire is May 2026, and the embeddings of the year before a 2018 fire are those of 2017, the first available year.

The second cell checks in Earth Engine that each eligible fire has Sentinel-2 L2A scenes in all five observation windows (L2A coverage before December 2018 is incomplete) and drops the others. The third cell orders the eligible fires: the four Muğla 2021 fires (`KEEP_IDS`) first, then the years in turn, largest fire first within a year. The first `N_FIRES` are primary and the rest are reserves. Each fire's polygon is saved to `data/raw/fires/<province>_<year>_<id>.geojson` (an existing file of the same event is reused) and the ordered list to `data/metadata/candidate_fires_2018_2021.csv`; the 2021 files `candidate_fires.csv` and `batch_status.csv` are not changed.

In the final cell, verify your Earth Engine project name and execute the cell. Steps 02 and 03 run as separate Python processes for each fire, in rank order. Fires whose tables already exist are reused, not rerun. The run stops once `N_FIRES` fires have at least 5 analysis cells with all three May targets, so a failed fire is replaced by the next reserve; rerunning the cell resumes the run. You can locate the results in directories labeled with the respective `fire_id`.

## 02 · Collect data for each fire

Use the EFFIS start and end dates. Retrieve detections from the NASA FIRMS VIIRS-SNPP Turkey archive that fall within the specified date range and polygon, and save them to `data/raw/firms/<fire_id>_viirs_snpp.csv`. A yearly file that is not in `reference/` is downloaded once from the FIRMS country archive and saved there as `viirs-snpp_<year>_Turkey.csv.gz`; if the download fails, put that file there yourself. A detection count of zero is a valid result. Download Sentinel-2 scenes for five time periods. Retrieve daily temperature and precipitation data from ERA5-Land. Raw satellite data is stored under `data/raw/sentinel2/<fire_id>`, while daily climate data is kept under `data/raw/climate`.

## 03 · Process each fire individually

Calculate the SCL mask, 20 m alignment, NDVI/NBR, daily and period-based composites, dNBR, climate data cleaning, and 1 km grid cell summaries. The file `data/processed/tables/<fire_id>/predictors.csv` contains the input features; `may_targets.csv` includes the target data for the first full month of May, as well as for the Mays occurring two and four years later. For grid cells and time periods lacking cloud-free observations, consult the quality report.

The status of the 2018–2021 batch is tracked in `data/metadata/batch_status_2018_2021.csv` (column `usable_cells`: cells with all three May targets), with `collection.log` and `preprocessing.log` files stored under `data/metadata/<fire_id>`. If a fire results in an error, the process moves on to the next one. For large-scale events, the downloading and processing stages are time-consuming.

## 03b · Earth embeddings

`03b_earth_embeddings_download_preprocessing.ipynb` takes the fires that the 2018–2021 batch finished with usable targets (from `batch_status_2018_2021.csv`; without that file, the four fires of `candidate_fires.csv`). For each fire it downloads the annual Google AlphaEarth embeddings (64 bands, A00-A63) of the year before the fire (2017–2020), averages them over each 1 km analysis cell (`data/metadata/<fire_id>/analysis_cells.geojson`) and saves them to `data/processed/earth_embeddings/<EFFIS id>/embeddings.csv`. A fire that already has this file is reused. The combined table is `all_embeddings_2018_2021.csv`; the 2021 `all_embeddings.csv` is not changed.

## 04-14 · Analysis, baselines and machine-learning models (`data_analysis/`)

Run these notebooks in order, after 01-03b. They **only read** from `data/` and write everything to `data_analysis/outputs/<stage>/` and `data_analysis/figures/<stage>/`. The shared helper `data_analysis/common.py` refuses to write inside `data/`; `data_analysis/modeling.py` holds the nested cross-validation used by 08-14. Extra packages are listed in `data_analysis/requirements-analysis.txt`. The fire list is not typed in the notebooks: every folder of `data/processed/tables/` with both tables is analysed (`common.discover_fires`). The saved outputs are for the 15 fires of 2021 in `data/`.

| Notebook | Purpose | Key outputs |
|---|---|---|
| `04_dataset_preparation.ipynb` | Integrity checks, merge of predictors + May targets + geometry, missing/duplicate reports, exclusions, LOFO folds and spatial-block folds (6 km) | `master_dataset.csv`, `dataset_summary.csv`, `missing_values_report.csv`, `duplicate_records_report.csv`, `cv_partitions.csv` |
| `05_exploratory_data_analysis.ipynb` | Distributions, per-fire statistics, pooled vs within-fire correlations, recovery trajectories, covariate shift between fires | `descriptive_statistics.csv`, `fire_level_statistics.csv`, `correlation_matrix.csv`, 12 figures |
| `06_feature_selection.ipynb` | Redundancy, VIF and fold-wise climate selection; Earth-embedding checks; PCA fitted on training fires only | `selected_features.json`, `feature_correlation_report.csv`, `dataset_without_embeddings.csv`, `dataset_with_embeddings.csv`, PCA tables and plots |
| `07_baseline_estimation.ipynb` | `DummyRegressor(mean)` and `LinearRegression` for each horizon; experiments A (selected predictors), B (+ 64 embeddings) and C (+ PCA, *k* by inner CV); LOFO (primary) and spatial-block CV (secondary) | `baseline_results.csv`, `baseline_summary.csv`, `baseline_predictions.csv`, 9 figures |
| `08_random_forest.ipynb` | Random Forest with fixed default hyper-parameters on A, B and C; same LOFO and spatial-block folds | `rf_results.csv`, `rf_summary.csv`, `rf_predictions.csv` |
| `09_xgboost.ipynb` | XGBoost with fixed default hyper-parameters on A, B and C; boosting-rounds diagnostic | `xgb_results.csv`, `xgb_summary.csv`, `xgb_predictions.csv` |
| `10_hyperparameter_tuning.ipynb` | Nested randomised search (inner CV on training fires/blocks only) for RF and XGBoost on A, B and C | `selected_hyperparameters.csv`, `tuned_results.csv`, `tuned_summary.csv`, `tuning_inner_scores.csv` |
| `11_embedding_ablation.ipynb` | Nine feature sets (with/without embeddings, climate, PCA, shuffled-embedding controls) for LR, RF and XGBoost under LOFO | `ablation_summary.csv`, `ablation_contrasts.csv` |
| `12_model_comparison.ipynb` | Leaderboards, per-fire errors, validation-based model choice with a nested estimate, block-bootstrap intervals | `leaderboard_lofo.csv`, `leaderboard_spatial.csv`, `final_model_selection.csv`, `bootstrap_rmse_differences.csv` |
| `13_feature_importance_shap.ipynb` | Out-of-fold SHAP values (held-out fires) for tuned RF/XGBoost and grouped permutation importance | `shap_importance.csv`, `shap_importance_by_fold.csv`, `permutation_importance.csv` |
| `14_spatial_generalization.ipynb` | Error vs validation strictness, learning curve over training fires, bias/variance split, area of applicability, residual Moran's I | `rmse_by_block_size.csv`, `rmse_by_number_of_training_fires.csv`, `error_decomposition_lofo.csv`, `area_of_applicability.csv`, `residual_morans_i.csv` |

The findings and limitations are summarised in `data_analysis/REPORT.md`, and the leakage rules in `data_analysis/LEAKAGE_PREVENTION.md`.

Earlier analysis notebooks (the old 04, `correlation/`, `earth_embeddings_correlation/`, `pca_analysis/`, `model_preparation/`) were moved unchanged to `archive/superseded_analysis/`. Its README explains why they were replaced: among other reasons, a PCA fitted on all fires leaked information into the test folds.

## Follow-up analyses (`follow_up_analyses/`) and next steps (`next_steps/`)

Both folders were added after the main results. None of their results was used to train or select a model. Each has a Markdown summary (`FOLLOW_UP_ANALYSES.md`, `EMBEDDING_COLUMNS.md`, `NEXT_STEPS_RESULTS.md`), its scripts (`code/`) and result tables (`tables/`). The scripts read `data/` and `data_analysis/` of this repository; intermediate files of the follow-up scripts go to `follow_up_analyses/work/`. External layers (ESA WorldCover 2020, Copernicus DEM, Hansen Global Forest Change, Copernicus Global Land Cover 100 m) are read over the network and are not stored here.

**Note on the fire lists.** `data/metadata/candidate_fires.csv` and `batch_status.csv` record only the last batch run (fire 51931). The 15 fires used in the analysis are the folders of `data/processed/tables/` (found automatically by `common.discover_fires`).
