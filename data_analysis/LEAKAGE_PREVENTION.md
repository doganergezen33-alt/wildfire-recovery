# Leakage prevention in notebooks 04-14

Data leakage means that information which would not be available when a new fire is predicted reaches the model during training, preprocessing or model selection. Leakage makes reported scores look better than they really are. This file lists every rule used in this analysis and where it is enforced.

## 1. Temporal leakage: no future information among the predictors

| Rule | Where it is enforced |
|---|---|
| Predictors must be observable by the **prediction cutoff** (fire end + 30 days). Pre-fire composites, post-fire composites up to the cutoff, and climate windows ending at the cutoff are allowed. | 04: `temporal_windows.csv` checks every window against the cutoff of each fire |
| The three May targets (2022, 2024, 2026) and their quality columns (`*_valid_px`, `*_coverage`) are **never** predictors | 04: `column_dictionary.csv` gives every column a role; 06: an assertion rejects any non-predictor role in an experiment; 07: an assertion that no target is a feature |
| The Earth embeddings are from **2020**, the year before the 2021 fires (all 15 fires burned in 2021) | 06: `embedding_quality_report.csv`, check "embedding year is the year BEFORE the fire" |
| Target-derived quantities (e.g. recovery = May +2y − May 0) are not used as predictors or as extra targets | 06: `selected_features.json` lists the three targets exactly as defined in notebook 03 |

## 2. Partition leakage: test data never shapes the model

| Rule | Where it is enforced |
|---|---|
| **Primary scheme: Leave-One-Fire-Out**, with 15 fixed folds in the order of `common.FIRE_ORDER` (fold 1 = 51935, 2 = 51941, 3 = 51942, 4 = 52429, 5 = 50667, 6 = 51232, 7 = 51240, 8 = 51485, 9 = 51503, 10 = 51509, 11 = 51519, 12 = 51797, 13 = 51931, 14 = 51979, 15 = 52221). No cell of the test fire is in training. | 04: `lofo_folds.csv`, `cv_partitions.csv`; 07: assertion "LOFO: the test fire is absent from training" (45 ×) |
| **Secondary scheme: 6 km spatial blocks**, 5 folds. A block is never split between training and test. Results are reported separately from LOFO and never averaged with them. | 04: block size from the correlogram, fixed seed 42; 07: assertion "no 6 km block in both train and test" (15 ×) |
| Partitions are stored as **columns of the dataset** (`lofo_fold`, `spatial_fold`, `spatial_block_id`), not as row positions, so filtering or re-ordering rows cannot break them | 04, 06 |
| Both baselines and all experiments use **identical partitions** and identical rows per horizon | 07: assertion "every model is tested on identical cells in every fold" |

## 3. Preprocessing leakage: everything is fitted on training rows

| Rule | Where it is enforced |
|---|---|
| `StandardScaler` and `PCA` live inside scikit-learn `Pipeline`s / `ColumnTransformer`s, so `fit` sees only the training rows of the current fold | 07: `make_model()` |
| The same holds for Random Forest and XGBoost (08-14): scaler, PCA and model are one `Pipeline`, refitted from scratch for every inner and outer fold | `modeling.py`: `make_model()`, `_fit_and_score()` |
| The fitted scaler mean equals the training mean, and the PCA was fitted on exactly the training rows | 07: assertions in `check_fitted_on_training_rows()` (105 × per check) |
| The DummyRegressor predicts the **training** target mean | 07: assertion (105 ×) |
| The recovery-fraction baseline (predicted NDVI = post-fire NDVI + *f* × (pre-fire NDVI − post-fire NDVI)) estimates its single parameter *f* by least squares on the **training** rows of the fold only; the *f* = 1 variant has no fitted parameter | 07: assertions "recovery fraction f estimated from the training rows only" and "f = 1 baseline has no fitted parameter" (105 × each); `recovery_fraction_f.csv` |
| **No PCA-transformed dataset is saved.** A PCA table fitted on all fires would include each test fire. | 06: section D; the archived `pca_20_scores.csv` is an example of this mistake |
| Missing values are **not imputed** across fires (that would use other fires' data). Cells with missing climate data are excluded and documented. | 04: `excluded_observations.csv` |

## 4. Selection leakage: no decision uses test data

| Rule | Where it is enforced |
|---|---|
| Feature exclusions are either **definitional** (exact linear identities) or come from a **fixed rule applied to the training data of each fold** (climate subset). A climate variable is kept only if the rule selects it in **every** one of the 20 training folds (15 LOFO + 5 spatial); `rain_mm_before_30d` was selected in 19 of 20 and is therefore not kept. | 06: sections A1, A4 |
| Correlation with the target is **reported** on training fires only and never used to drop features | 06: section A6, `feature_relevance_report.csv` |
| The number of PCA components *k* is chosen by **inner cross-validation inside the outer training set**: in notebook 07 inner leave-one-fire-out over the 14 training fires (or leave-one-spatial-fold-out over the 4 training folds); in notebooks 08-14 the training fires are dealt as whole fires into 5 inner folds (`modeling.inner_groups`) | 07: `inner_validation()`, `pca_k_selection.csv`; 08-14: `modeling.nested_cv()` |
| Fixed-*k* test scores are computed only **after** the evaluation, as a labelled diagnostic, and are never used to pick *k* | 07: section 4, `pca_fixed_k_diagnostic.csv` |
| The spatial block size (6 km) was chosen from the within-fire correlogram of the **predictors and targets** in notebook 04, before any model was fitted | 04 |
| **Hyper-parameters of RF and XGBoost** are chosen by a **nested** randomised search: for every outer fold, each of the 12 sampled configurations is scored by inner CV on the training fires (or training blocks) only, and the one with the lowest mean inner RMSE is refitted on the outer training set. The held-out fire is touched once, to score that single model. | 10: `modeling.nested_cv()`, `tuning_inner_scores.csv`, `selected_hyperparameters.csv` |
| The configurations are sampled **once** with a fixed seed (42) and reused for every feature set, fold and horizon, so the search space was not adapted to test results | 10: `tuning_search_space.json` |
| An **oracle diagnostic** scores every configuration on the held-out fire. It uses the test fold and is therefore stored separately and **never** used to select anything; it only measures how good the inner-CV choice was | 10: `tuning_oracle_diagnostic.csv` |
| Default hyper-parameters (08, 09) were fixed in `modeling.py` before any results were seen and are the same for every fold | `RF_DEFAULT`, `XGB_DEFAULT` |
| The **final model** of notebook 12 is chosen by **validation** RMSE. Its honest error is estimated with a nested choice (one choice per outer fold, scored on that fold's held-out fire). The model with the lowest *test* RMSE is shown only for contrast. | 12: `final_model_selection.csv` |
| Ablation controls (`B_shuffled`, `B_shuffled_within_fire`) permute whole embedding vectors with a fixed seed and use no target information | 11, `modeling.load_modeling_data()` |

## 5. Interpretation (notebook 13)

| Rule | Where it is enforced |
|---|---|
| SHAP values are computed **out-of-fold**: the model of fold *f* (trained without fire *f*, with the hyper-parameters selected for that fold in notebook 10) explains only the cells of fire *f* | 13: `shap_values_*.csv` carry the fold of every row; additivity is asserted |
| Permutation importance is measured on the **held-out fire**, with the model of that fold | 13: `permutation_importance.csv` |
| Importance is used to **interpret** models only, never to select features after the fact | 13 |

## 6. Reporting

* Training (in-sample), validation (inner CV) and test (held-out fire / held-out blocks) metrics are stored separately in `baseline_results.csv` (column `split`).
* LOFO and spatial-block results carry different `scheme` labels and are summarised separately.
* All leakage assertions that ran are listed with counts in `outputs/07_baseline_estimation/leakage_checks.csv`.
* Notebooks 08-11 store the same assertions in `rf_leakage_checks.csv`, `xgb_leakage_checks.csv`, `tuned_leakage_checks.csv` and `ablation_leakage_checks.csv`: train/test rows and cells disjoint, test fire absent from training (LOFO), no 6 km block in both train and test (spatial), every cell predicted exactly once.

## 7. Remaining, unavoidable risks

* **Spatial autocorrelation inside a held-out fire** does not leak between training and test under LOFO. It does, however, make the 19-689 test cells of one fire less independent than their number suggests.
* **Neighbouring fires.** Fires 50667/51232 and 51503/51519 touch each other and share 14 border grid squares (each fire keeps only its own part of a square). When one of them is held out, its neighbour is in the training set, so that test fire is geographically closer to the training data than the others.
* **Selection of the fires themselves.** The 15 fires (four Muğla fires and eleven further 2021 EFFIS events > 1000 ha in south and south-west Turkey) were chosen before this analysis. Design decisions made after looking at the EDA (for example the climate priority order, which was carried over from the four-fire analysis, or the stability rule for the climate subset, which was added when the folds disagreed) can still be shaped by these specific fires, even though none of them used test-fold results.
* **One fire year.** All fires burned in 2021, so every target of a horizon falls in the same May. Weather of that particular spring is shared by all fires and cannot be separated from the horizon effect.
* **Many models, 15 fires.** Notebooks 08-12 compare dozens of model × feature-set combinations on the same 15 held-out fires. Even without any leakage, the lowest test RMSE among many models is optimistically biased. This is why the final choice in notebook 12 uses validation error, and why its nested estimate is reported.
