# Vegetation recovery after 15 wildfires of the 2021 season in Turkey: data, baselines and machine-learning models

*Project 03 (AID202, Fall 2026): predicting vegetation recovery after Mediterranean wildfires from satellite imagery, climate data and Earth-observation embeddings, using machine learning. This report covers stages 04-14: dataset preparation, exploratory analysis, feature selection with PCA, baseline estimation, Random Forest and XGBoost, nested hyper-parameter tuning, an embedding ablation study, model comparison, SHAP interpretation and spatial generalisation.*

*Changes after the progress-report feedback: (1) a simple **recovery-fraction baseline** was added (predicted NDVI = post-fire NDVI + f × (pre-fire NDVI − post-fire NDVI), with f fitted on the training fires of each fold; f = 1 is reported as a parameter-free reference), and it is compared with every model; (2) errors are now reported **separately for each held-out fire** (section 8, `lofo_errors_per_fire.csv`, `per_fire_errors.csv` and the per-fire figures of notebooks 07 and 12). All notebooks 04-14 were re-run.*

*This version uses 15 fires. An earlier version of the analysis used only the four Muğla fires; several conclusions of that version (for example that PCA-compressed embeddings with a linear model were best) do not hold with 15 fires, and are corrected here.*

## 1. Question and data

**Question.** Can information available about one month after a fire (pre- and post-fire Sentinel-2 indices, burn severity, ERA5-Land climate and 2020 AlphaEarth embeddings) predict the **May NDVI** of each 1 km cell:

* in the first spring after the fire (`target_ndvi_may_0`, May 2022);
* two years later (`target_ndvi_may_plus_2y`, May 2024, the third growing season);
* four years later (`target_ndvi_may_plus_4y`, May 2026, the fifth growing season)?

**Data.** All inputs are read without modification from the outputs of notebooks 01, 02, 03 and 03b:

* `data/processed/tables/<fire>/predictors.csv`
* `data/processed/tables/<fire>/may_targets.csv`
* `data/metadata/<fire>/` (windows, fire inventory, cell geometries, climate quality)
* `data/processed/climate/<fire>_era5_daily_clean.csv`
* `data/processed/earth_embeddings/` (per-fire `embeddings.csv` and the combined tables; a cell that appears in two files must have identical values)

The fire list is not typed in the notebooks: every folder of `data/processed/tables/` with both tables is analysed (`common.discover_fires`).

The data cover 15 EFFIS fires of July-August 2021 (> 1,000 ha each) in Muğla, Antalya, Mersin, Adana, Osmaniye, Isparta and Denizli:

| Fire | Area (ha) | 1 km cells | Cells in the modelling sample |
|---|---|---|---|
| 51935 (Muğla) | 15 322 | 206 | 206 |
| 51941 (Muğla) | 16 157 | 220 | 199 |
| 51942 (Muğla) | 11 548 | 172 | 151 |
| 52429 (Muğla) | 10 366 | 145 | 145 |
| 50667 | 2 410 | 46 | 45 |
| 51232 | 7 795 | 111 | 84 |
| 51240 | 3 992 | 74 | 73 |
| 51485 | 3 302 | 58 | 58 |
| 51503 | 1 567 | 33 | 33 |
| 51509 | 1 423 | 32 | 31 |
| 51519 | 2 037 | 39 | 39 |
| 51797 | 15 860 | 208 | 208 |
| 51931 | 54 769 | 691 | 689 |
| 51979 | 1 220 | 28 | 27 |
| 52221 | 1 002 | 21 | 19 |
| **Total** | 148 770 | **2 084** | **2 007** |

**Cells left out of the modelling sample (documented, not imputed).** 68 coastal cells (fires 51941, 51942, 51232) have no ERA5-Land climate data, because ERA5-Land is a land-only product. Nine cells have no 20 m pixel inside the fire perimeter (and therefore no satellite values and no embedding). One further cell has no valid May 2022 target, so it is excluded from that horizon only. All are listed in `outputs/04_dataset_preparation/excluded_observations.csv`.

**Two features of this sample matter for every result below.**
* **Unequal fire sizes.** Fire 51931 contributes 34 % of the modelling cells, while five fires contribute fewer than 40 cells each. All LOFO summaries therefore average over folds (every fire counts once) and report per-fire results; per-fire R² of the small fires is noisy.
* **Neighbouring fires.** Fires 50667/51232 and 51503/51519 touch each other and share 14 border grid squares (each fire keeps only its own part). When one of them is held out its neighbour is in training, so its LOFO score may be slightly optimistic.

## 2. What the data show (notebook 05)

* **Recovery is clear but incomplete in most fires.** Median NDVI per fire was 0.36-0.67 before the fire (summer composite) and 0.14-0.36 just after it. It was 0.19-0.37 in May 2022, 0.29-0.61 in May 2024 and 0.36-0.67 in May 2026, and it increased between consecutive May seasons in every fire.
* **Burn severity mainly affects the first spring.**
  * dNBR vs May 2022 NDVI: negative in all 15 fires (within-fire Spearman −0.77 to −0.03).
  * By May 2026 the within-fire correlation lies between −0.31 and +0.55.
  * Pre-fire greenness is the most consistent predictor of later recovery (within-fire Spearman positive in all 15 fires: 0.12-0.72 at +2y, 0.28-0.73 at +4y).
* **Fires differ more as time passes.** The share of target variance lying between fires grows from 18 % (May 0) to 36 % (+2y) and 37 % (+4y). This matters most for predicting a fire the model has not seen. Fire 51240 is much greener than all others at +2y and +4y (2.0 and 1.6 training SDs above the training mean); 51485 and 51232 are much less green.
* **Climate is nearly a fire-level label.** 55-96 % of its variance lies between fires; each fire has only 5-137 distinct climate vectors. For some held-out fires (51942, 51509, 51503, 51240) most climate values fall outside the range of the training fires.
* **Pooled and within-fire correlations can differ.** This is a Simpson's-paradox risk, so relationships were checked inside each fire as well as pooled.

## 3. Feature selection (notebook 06)

* **Exact redundancies removed, with no information lost:**
  * `ndvi_drop` (= pre-fire NDVI − post-fire NDVI);
  * `postfire_early_nbr` (= pre-fire NBR − dNBR);
  * `area_inside_ha` (= 100 × `fraction_inside`);
  * `aoi_pixels` (the same area counted in pixels).
* **Climate:** a fixed rule (physical priority order plus |r| < 0.8 on the training data of the fold) was applied in all 20 training folds (15 LOFO + 5 spatial), and only variables selected in **every** fold were kept: `rain_mm_before_90d`, `temp_C_before_90d` and `rain_mm_after_30d`. (`rain_mm_before_30d` was selected in 19 of 20 folds and is therefore not kept.)
* **Correlation was not used as an automatic drop rule.** The four spectral predictors are kept despite VIF 9-18, because they span all six spectral columns. Individual linear coefficients are therefore not interpreted one by one.
* **Experiment A** has 8 predictors: `fraction_inside`, `prefire_ndvi`, `prefire_nbr`, `postfire_early_ndvi`, `dnbr`, `rain_mm_before_90d`, `temp_C_before_90d`, `rain_mm_after_30d`. A satellite-only sensitivity variant without the three climate variables is also run.
* **Experiment B** = A + 64 embedding dimensions.
* **Experiment C** = A + *k* principal components of the embeddings. The PCA is refitted inside each training fold.
* **Embeddings:**
  * from 2020 (the year before the fires), matched on EFFIS id + cell id for all 2,007 modelling cells;
  * they largely re-encode the pre-fire landscape (in-sample R² = 0.95 for pre-fire NDVI and NBR) and also identify the region (R² 0.76-0.83 for the climate variables);
  * 13 principal components hold 90 % of their variance, and the first eight components are stable across folds.

## 4. Baseline results (notebook 07)

Three kinds of baseline are compared, with one model per horizon:

* `DummyRegressor(strategy="mean")`: the training-fire mean.
* **Recovery-fraction baseline** (added after the progress-report feedback): prediction = post-fire NDVI + *f* × (pre-fire NDVI − post-fire NDVI), i.e. recovery is a fixed fraction *f* of the greenness lost in the fire. *f* is fitted by least squares on the training fires of every fold and horizon (`Recovery fraction (fitted f)`). As a parameter-free reference, *f* = 1 ("back to the pre-fire level") is also reported (`Pre-fire level (f = 1)`).
* `LinearRegression` on feature sets A_no_climate, A, B and C. All scaling, PCA and the choice of *k* (inner CV) were done on training rows only.

**Primary validation: Leave-One-Fire-Out (15 folds). Held-out-fire RMSE, mean ± SD over folds; median within-fire R² in brackets.**

| Model | May 0 | May +2y | May +4y |
|---|---|---|---|
| Dummy (mean) | 0.089 ± 0.024 (−0.17) | 0.108 ± 0.037 (−0.28) | 0.107 ± 0.033 (−0.37) |
| Pre-fire level (*f* = 1) | 0.255 ± 0.071 (−10.67) | 0.141 ± 0.041 (−2.32) | 0.113 ± 0.038 (−0.83) |
| Recovery fraction (fitted *f*) | 0.098 ± 0.048 (−0.47) | 0.106 ± 0.060 (−0.16) | 0.115 ± 0.047 (−0.35) |
| LR, A without climate | 0.080 ± 0.029 (0.19) | 0.095 ± 0.047 (0.03) | 0.096 ± 0.031 (−0.38) |
| LR, A | 0.076 ± 0.024 (0.22) | 0.080 ± 0.025 (−0.01) | 0.088 ± 0.020 (−0.25) |
| LR, B (A + 64 embeddings) | **0.052 ± 0.017** (0.68) | **0.075 ± 0.027** (0.10) | **0.064 ± 0.021** (0.42) |
| LR, C (A + *k* PCs) | 0.054 ± 0.018 (0.65) | 0.076 ± 0.025 (−0.02) | 0.070 ± 0.017 (0.18) |

R² is computed inside each held-out fire. A negative value means the model is worse than knowing that fire's mean NDVI. The mean R² is dominated by small, homogeneous fires (for example 52221 with 19 cells), so the median is reported.

**Secondary validation: spatial blocks, 6 km, 5 folds. Reported separately, never averaged with LOFO.**

| Model | RMSE May 0 | RMSE +2y | RMSE +4y |
|---|---|---|---|
| Dummy | 0.086 | 0.099 | 0.103 |
| Pre-fire level (*f* = 1) | 0.287 | 0.157 | 0.118 |
| Recovery fraction (fitted *f*) | 0.085 | 0.100 | 0.113 |
| LR, A | 0.063 | 0.077 | 0.078 |
| LR, B | 0.041 | 0.059 | 0.053 |
| LR, C | 0.042 | 0.059 | 0.055 |

### Main findings

1. **A fixed recovery fraction does not predict recovery on a new fire.** The fitted *f* is stable across folds (mean 0.055 / 0.583 / 0.868, fold range ≤ 0.1), i.e. on average the burned cells regain little of the lost NDVI by the first May, about 58 % after two years and 87 % after four. But its held-out RMSE (0.098 / 0.106 / 0.115) is no better than the training mean (0.089 / 0.108 / 0.107), and it beats the Dummy on only 8, 7 and 7 of 15 held-out fires. *f* = 1 is clearly worse for May 0 and +2y. The reason is that fires recover at very different fractions: computed inside each fire, the regained fraction ranges from about 0.3 to 1.3 at May +2y (51240, 51503, 51519 and 52221 recover faster; 52429 and 51797 slower). One *f* cannot represent this spread.
2. **The linear baseline (A) beats the mean predictor on most held-out fires** (11-12 of 15) and the fitted recovery fraction on 10-12 of 15, but its skill on a new fire is low after the first spring.
3. **The Earth embeddings carry information that transfers to unseen fires.** Adding them lowers held-out RMSE by 32 % (May 0), 6 % (May +2y) and 27 % (May +4y); the gain holds on 15, 9 and 13 of 15 held-out fires.
4. **PCA does not help with 15 fires.** C is not better than B. Inner CV mostly chose the largest *k* of the grid (30). (With four fires PCA had acted as useful regularisation; with 14 training fires it is no longer needed.)
5. **Climate adds little and inconsistently** (A better than A without climate on 7-10 of 15 held-out fires). The climate effect is estimated from 14 fire-level values per fold and cannot be separated from other differences between fires.
6. **Validation scheme matters.** Spatial-block CV is up to 29 % more optimistic in RMSE than LOFO. Block size (1-10 km) changes RMSE by at most 0.006; the optimism comes from sharing fires between training and test data.
7. **Remaining errors have a fire-level component.** LR | A under-predicts the very green fire 51240 (+0.08 to +0.14 NDVI) and over-predicts 51485 and 51232. The embeddings remove most of these biases except for 51240.
8. **The inner validation is reliable.** With 14 training fires (dealt into 5 inner folds), inner-CV RMSE and held-out RMSE agree closely for every model, unlike the four-fire analysis.

## 5. Tree-based models with default hyper-parameters (notebooks 08 and 09)

Random Forest and XGBoost use the same rows, feature sets, partitions and leakage checks as the baselines. Their default hyper-parameters were fixed in `modeling.py` before any result was seen.

**LOFO, held-out-fire RMSE (mean over 15 folds)**

| Model | May 0 | May +2y | May +4y |
|---|---|---|---|
| LR \| B (best baseline) | **0.052** | 0.075 | 0.064 |
| RF \| A | 0.076 | 0.084 | 0.088 |
| RF \| B | 0.060 | 0.072 | 0.066 |
| RF \| C | 0.063 | 0.069 | 0.066 |
| XGB \| A | 0.078 | 0.084 | 0.089 |
| XGB \| B | 0.054 | 0.066 | 0.060 |
| XGB \| C | 0.056 | **0.066** | **0.059** |

* **XGBoost with embeddings is the best model at May +2y and +4y,** where it beats LR | B on 11 and 9 of 15 held-out fires. At May 0 the linear model on the post-fire state remains slightly better (XGB | B wins on only 4 of 15 fires).
* **All tree models with embeddings beat the recovery-fraction baseline on most held-out fires:** XGB | B on 14, 14 and 13 of 15, RF | B on 12, 13 and 13 of 15 (May 0 / +2y / +4y).
* **The Random Forest is between the two:** better than LR | B at +2y, worse at May 0.
* **The embeddings help the trees too** (B 14-33 % better than A). **PCA neither helps nor hurts the trees much.**
* **Without embeddings the trees are no better than the linear model** (XGB | A ≈ RF | A ≈ LR | A).
* **Tree predictions are compressed** (the predicted spread on a held-out fire is about half to two thirds of the observed spread), and fire 51240, whose NDVI exceeds all training fires, is under-predicted by every model.
* **The inner validation is reliable for trees** (inner RMSE close to held-out RMSE), while the training RMSE is far lower (XGB | B 0.012-0.015).
* **Spatial-block CV is again optimistic:** 17-24 % (RF | B) and 21-29 % (XGB | B) lower RMSE than LOFO.

## 6. Hyper-parameter tuning with nested cross-validation (notebook 10)

Random Forest and XGBoost were tuned on feature sets A, B and C by randomised search (12 configurations per family, seed 42, the same 12 for every feature set; for C the number of principal components *k* ∈ {5, 10, 20, 30} is drawn with each configuration). The search runs **inside each outer training set**: under LOFO the 14 training fires are dealt into 5 inner folds of whole fires; under spatial blocks the 4 training folds are the inner folds. The chosen configuration is refitted on the whole outer training set and scored once on the held-out fire.

**LOFO, held-out-fire RMSE (mean over 15 folds), default → tuned**

| Model | May 0 | May +2y | May +4y | Tuned better than default (of 45) |
|---|---|---|---|---|
| RF \| A | 0.076 → 0.078 | 0.084 → 0.085 | 0.088 → 0.088 | 19 |
| RF \| B | 0.060 → 0.059 | 0.072 → 0.070 | 0.066 → 0.066 | 28 |
| RF \| C | 0.063 → 0.064 | 0.069 → 0.071 | 0.066 → 0.066 | 19 |
| XGB \| A | 0.078 → 0.078 | 0.084 → 0.084 | 0.089 → 0.093 | 21 |
| XGB \| B | 0.054 → **0.053** | 0.066 → 0.066 | 0.060 → **0.058** | 28 |
| XGB \| C | 0.056 → 0.060 | 0.066 → **0.062** | 0.059 → 0.060 | 20 |
| *LR \| B (no hyper-parameters)* | *0.052* | *0.075* | *0.064* | |

* **Tuning brings little.** The mean change is −0.0007 to +0.0012 RMSE. For B it helps slightly (28 of 45 cases better); for A and C it is slightly harmful on average, and single folds get worse by up to 0.028. The inner CV on the training fires cannot reliably find a configuration that transfers better to a new fire than the defaults fixed before any result was seen.
* **For B the choice is stable** (RF candidate 3 in 41 of 45 cases, XGBoost candidate 9 in 32 of 45); for A and C it changes from fold to fold.
* **Oracle diagnostic (never used for selection):** the inner-CV choice ranks 2.5-3.0 of 12 on the held-out fire for RF and 3.6-4.8 for XGBoost. The best candidate on the test fire would be only 1-4 % (RF) and 4-9 % (XGBoost) better.
* **Ranking against the baselines is unchanged.** Tuned XGB | B beats LR | B on 7, 11 and 10 of 15 held-out fires (May 0 / +2y / +4y), and the recovery-fraction baseline on 14, 14 and 13.
* **Spatial blocks:** tuning changes RMSE by at most 0.002 and improves it in only 7 of 18 cases.

## 7. Embedding ablation (notebook 11)

Nine feature sets were compared under LOFO with LinearRegression and the **default** Random Forest and XGBoost (fixed models, so that only the inputs change). Relative RMSE change on the held-out fire, paired by fire:

| Contrast | LR (May 0 / +2y / +4y) | RF | XGB |
|---|---|---|---|
| B − A (embeddings added) | −32 / −6 / −27 % | −22 / −14 / −26 % | −31 / −22 / −33 % |
| B − B_shuffled (real vs shuffled embeddings) | −33 / −8 / −29 % | −22 / −16 / −27 % | −31 / −21 / −33 % |
| B − B_shuffled_within_fire (cell-level information) | −27 / −9 / −30 % | −21 / −13 / −25 % | −31 / −19 / −33 % |
| B − B_no_climate (climate added, with embeddings) | −3 / +2 / +2 % | 0 / −6 / −6 % | −2 / −8 / −8 % |
| E − A (embeddings *instead of* the original predictors) | −3 / 0 / −28 % | +3 / +4 / −16 % | −3 / −1 / −24 % |
| C − B (PCA compression) | +4 / 0 / +8 % | +6 / −3 / 0 % | +4 / 0 / −1 % |

* **The embeddings carry real, transferable, cell-level information.** Adding them helps in 121 of 135 fire × model × horizon cases. 64 shuffled columns give no gain, and shuffling the vectors *within* each fire (which keeps the regional signal) loses most of the gain.
* **Climate adds little once the embeddings are present** (neutral for LR, −6 to −8 % for the trees at the later horizons).
* **The embeddings alone are as good as the original predictors in the first two springs and clearly better at May +4y**; together (B) they are best for the trees at every horizon.
* **PCA does not help** when the original predictors are present.

## 8. Model comparison and errors for each held-out fire (notebook 12)

**LOFO leaderboard, held-out-fire RMSE (mean over 15 fires; best three per horizon in bold):**

| Model | May 0 | May +2y | May +4y |
|---|---|---|---|
| Pre-fire level (*f* = 1) | 0.255 | 0.141 | 0.113 |
| Recovery fraction (fitted *f*) | 0.098 | 0.106 | 0.115 |
| Dummy (mean) | 0.089 | 0.108 | 0.107 |
| LR \| A | 0.076 | 0.080 | 0.088 |
| LR \| B | **0.052** | 0.075 | 0.064 |
| LR \| C | **0.054** | 0.076 | 0.070 |
| RF \| B (tuned) | 0.059 | 0.070 | 0.066 |
| XGB \| B (default) | 0.054 | 0.066 | **0.059** |
| XGB \| B (tuned) | **0.053** | **0.066** | **0.058** |
| XGB \| C (default) | 0.056 | **0.066** | **0.059** |
| XGB \| C (tuned) | 0.060 | **0.062** | 0.060 |

### Errors for each held-out fire

RMSE on each held-out fire (LOFO) for the two simple references (Dummy and the fitted recovery fraction), the best linear baseline (LR | B) and the tuned XGBoost | B. The lowest of the four per fire and horizon is in bold; *n* = number of cells. The complete table for all 18 main models (RMSE, MAE, R², mean residual, *n*) is `outputs/12_model_comparison/per_fire_errors.csv`, and `figures/12_model_comparison/per_fire_rmse_heatmap.png` shows it as a heatmap.

| Fire | n | May 0: Dummy | May 0: Rec. *f* | May 0: LR B | May 0: XGB B | +2y: Dummy | +2y: Rec. *f* | +2y: LR B | +2y: XGB B | +4y: Dummy | +4y: Rec. *f* | +4y: LR B | +4y: XGB B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 51935 | 206 | 0.127 | 0.064 | **0.048** | 0.051 | 0.117 | 0.093 | 0.085 | **0.069** | 0.132 | 0.129 | 0.065 | **0.061** |
| 51941 | 199 | 0.072 | 0.069 | 0.039 | **0.035** | 0.084 | 0.075 | 0.099 | **0.066** | 0.076 | 0.081 | 0.052 | **0.049** |
| 51942 | 151 | 0.088 | 0.046 | **0.042** | 0.045 | 0.083 | 0.074 | 0.091 | **0.049** | 0.086 | 0.085 | 0.057 | **0.049** |
| 52429 | 145 | 0.073 | 0.091 | 0.040 | **0.039** | 0.084 | 0.098 | **0.062** | 0.067 | 0.116 | 0.112 | 0.067 | **0.061** |
| 50667 | 45 | 0.109 | 0.066 | 0.053 | **0.050** | 0.081 | 0.067 | 0.045 | **0.042** | 0.064 | 0.055 | 0.062 | **0.035** |
| 51232 | 84 | 0.086 | 0.048 | 0.035 | **0.034** | 0.132 | 0.061 | 0.063 | **0.057** | 0.143 | 0.071 | **0.070** | 0.071 |
| 51240 | 73 | 0.140 | 0.176 | **0.094** | 0.096 | 0.202 | 0.233 | 0.155 | **0.140** | 0.169 | 0.206 | 0.108 | **0.090** |
| 51485 | 58 | 0.104 | 0.048 | **0.045** | 0.055 | 0.151 | **0.039** | 0.044 | 0.065 | 0.169 | 0.061 | **0.045** | 0.068 |
| 51503 | 33 | 0.098 | 0.183 | 0.058 | **0.053** | 0.145 | 0.248 | 0.088 | **0.076** | 0.091 | 0.186 | 0.115 | **0.061** |
| 51509 | 31 | **0.070** | 0.139 | 0.087 | 0.098 | 0.085 | 0.074 | **0.064** | 0.067 | 0.074 | 0.070 | 0.062 | **0.054** |
| 51519 | 39 | 0.060 | 0.114 | **0.046** | 0.048 | 0.120 | 0.148 | 0.057 | **0.034** | 0.118 | 0.128 | **0.045** | 0.049 |
| 51797 | 208 | 0.092 | 0.091 | **0.040** | 0.045 | 0.088 | 0.111 | 0.063 | **0.056** | 0.105 | 0.137 | 0.050 | **0.048** |
| 51931 | 689 | 0.063 | 0.076 | **0.042** | 0.044 | 0.080 | 0.085 | 0.074 | **0.069** | 0.090 | 0.117 | 0.057 | **0.053** |
| 51979 | 27 | 0.098 | 0.094 | 0.048 | **0.040** | 0.092 | 0.108 | **0.064** | 0.069 | 0.096 | 0.106 | **0.064** | 0.068 |
| 52221 | 19 | 0.061 | 0.169 | 0.060 | **0.058** | 0.072 | 0.077 | 0.074 | **0.057** | 0.083 | 0.184 | **0.046** | 0.059 |
| **Mean of 15 fires** | | 0.089 | 0.098 | 0.052 | 0.053 | 0.108 | 0.106 | 0.075 | 0.066 | 0.107 | 0.115 | 0.064 | 0.058 |

* **The recovery-fraction baseline fails on a new fire.** It is no better than the Dummy on average and very poor on fires that recover faster than the training fires (51240, 51503, 51519, 52221 at May +4y: 0.13-0.21). It is competitive on a few fires (51485, 51232) and is the best of all models on 51485 at May +2y (0.039).
* **Learned models with embeddings beat both simple references on almost every fire.** Tuned XGB | B is better than the fitted recovery fraction on 14, 14 and 13 of 15 fires, and better than LR | B on 7, 11 and 10 of 15 fires (May 0 / +2y / +4y).
* **Fire 51240 is the hardest fire at every horizon** (RMSE 0.09-0.16 for the best models): it is greener than every training fire and is under-predicted by all models. 51509 (all of its cells lie outside the area of applicability, section 10) and 51503 are also difficult.
* **Choice of a final model by validation error only:** tuned XGB | B (May 0), tuned XGB | C (May +2y) and default XGB | C (May +4y). The nested estimate of this selection procedure on a new fire is **0.054 / 0.065 / 0.060** NDVI, within 0.003 of the lowest test RMSE of any model, so selection is not inflating the result much.
* **Bootstrap (6 km blocks, pooled out-of-fold RMSE):** every model is better than the fitted recovery fraction by 0.022-0.061 (all intervals exclude zero). Against LR | B, tuned XGB | B is better at May +2y (−0.012 [−0.015, −0.008]) and +4y (−0.005 [−0.008, −0.002]) and slightly worse at May 0 (+0.002 [0.000, 0.004]). These intervals cover cell-level sampling only, not the variation between fires.
* **Spatial blocks (secondary):** 20-25 % lower RMSE than LOFO for every learned model except LR | A; the ranking is similar (Spearman 0.93).

## 9. What the models use (notebook 13)

SHAP values and grouped permutation importance were computed **out of fold** (every cell explained by a model that never saw its fire).

* **Set A:** the post-fire state dominates the first spring (`postfire_early_ndvi` 31-32 % of mean |SHAP|, dNBR 10-15 %); the pre-fire state dominates later (`prefire_ndvi` 17-20 %, `prefire_nbr` 10-14 %). The climate variables take 39-55 %, but their SHAP values form one cluster per fire: they act as a fire-level offset learned from 14 fire-level values, not as a measured climate effect.
* **Set B:** the 64 embeddings together take 34-38 % (May 0, +2y) and 50-54 % (+4y) of mean |SHAP|, and climate falls to 11-27 %. Shuffling the embeddings within the held-out fire raises RMSE by 0.018-0.029 for LR | B and XGB | B, more than any other group at May +2y and +4y; shuffling the post-fire group matters most at May 0 (+0.035 to +0.052).
* The importance ranking is fairly stable across held-out fires for set B (mean Spearman 0.76-0.88) and unstable for set A (0.56-0.65).

## 10. Spatial generalisation (notebook 14)

* **Validation strictness.** RMSE grows from 1 km blocks (≈ random CV) to LOFO by a factor of 1.35-1.38 for LR | C, 1.33-1.40 for RF | B and 1.41-1.52 for XGB | B. Random or small-block CV would overstate the advantage of the trees on new fires.
* **Number of training fires.** Median RMSE of XGB | B on a new fire falls from 0.085 / 0.096 / 0.093 (1 training fire) to 0.047 / 0.064 / 0.058 (14 fires). Between 8 and 14 fires it still falls by 0.005 at May 0 but only by 0.001-0.002 at the later horizons. Linear models with climate break down when trained on a single fire.
* **Error decomposition.** The fire-level bias is 25-37 % of the MSE for XGB | B, 34-40 % for RF | B and 39-48 % for LR | C (60-65 % for the recovery fraction). Inside a new fire the models with embeddings rank cells reasonably well (Spearman 0.62-0.74).
* **Area of applicability.** 63 of 2,007 held-out cells (3 %) lie outside it, including all 31 cells of fire 51509. Error grows with dissimilarity even inside it (most vs least dissimilar sixth: 1.1-1.7 × MAE).
* **Residual spatial autocorrelation** remains in most fires (Moran's *I* typically 0.1-0.5, p < 0.05 in 73-93 % of cases), so neighbouring cells share errors.

## Answers to the research question

* **Information available about one month after the fire predicts May NDVI on an unseen fire clearly better than simple references**, but with substantial error: about 0.05 NDVI in the first spring and 0.06-0.065 two and four years later (nested estimate of the final selection), against 0.09-0.11 for the training mean and 0.10-0.12 for a fixed recovery fraction.
* **A fixed fraction of the lost greenness is not a good model of recovery.** Fires regain very different fractions (about 0.3-1.3 of the lost NDVI two years later), so one fraction fitted on other fires does not transfer.
* **The Earth embeddings are the most useful addition**, through cell-level landscape information. With them, a linear model is as good as the trees in the first spring, and XGBoost is better at May +2y and +4y.
* **Part of the remaining error is a whole-fire offset**, which a model trained on 14 fires of one season cannot fully remove. For XGBoost | B the fire-level bias is on average 25-37 % of the MSE on a held-out fire (notebook 14); most of the error is scatter from cell to cell within a fire.

## 11. Limitations

* **15 fires from one fire season in one country.** All fires burned in July-August 2021 in southern and south-western Turkey. LOFO has 15 folds, but the folds are not independent draws from "Mediterranean wildfires": they share one year, one set of post-fire springs (2022, 2024, 2026) and one regional climate. **No claim is made that the results generalise to other Mediterranean wildfires, regions or fire years.**
* **Unequal fire sizes.** Fire 51931 provides 34 % of the cells and five fires provide fewer than 40 each. Fold means weight every fire equally, so the small fires (whose per-fire R² is noisy) carry as much weight as the large ones. Pooled-cell metrics would be dominated by 51931.
* **Neighbouring fires.** 50667/51232 and 51503/51519 touch each other. When one of them is held out its neighbour is in training, so their LOFO scores may be slightly optimistic.
* **Climate effects** are confounded with every other fire-level difference (vegetation type, soils, management, the weather of each May). Climate varies mostly between fires, and for four held-out fires most climate values lie outside the training range.
* **Mismatch between input and target seasons.** Post-fire predictors are summer composites, while the targets are single May composites. The weather of one particular spring can shift the target of a whole fire.
* **Excluded cells.** 68 coastal cells without ERA5-Land data and 9 cells without any 20 m pixel were excluded, so coastal conditions are under-represented.
* **Correlated cells.** Neighbouring 1 km cells are spatially correlated, so the effective sample size is much smaller than 2 007.
* **Embeddings.** The 2020 embeddings partly identify the region of each fire. Some of their benefit may come from landscape similarity between fires of the same region (for example the four Muğla fires).
* **Many comparisons on the same folds.** Dozens of model × feature-set combinations were scored on the same 15 held-out fires. The final model was chosen by validation error only, and a nested estimate is reported. Differences of a few thousandths of NDVI between models are within the fold-to-fold variation.
* **The recovery-fraction baseline uses one f for all fires.** A fire-specific f cannot be known for an unseen fire without further predictors; the baseline is therefore deliberately simple. Its pre-fire value is a summer composite and its target a May composite, so f also absorbs the seasonal difference.
* **Post-fire management is not observed.** Post-fire interventions are not in the data. For fire 51240 (Kazmaca village, Kadirli, Osmaniye; fire of 28 July 2021) Anadolu Ajansı reported in 2025 that 2.5 million seedlings were planted on the 3,042 ha of damaged forest ("Osmaniye'de 4 yıl önce yanan alanlar, dikilen fidanlarla yeniden yeşerdi", https://www.aa.com.tr/tr/yasam/osmaniyede-4-yil-once-yanan-alanlar-dikilen-fidanlarla-yeniden-yeserdi/3652741). This afforestation, and the site preparation that comes with it, may contribute to the unusually fast greening of this fire and to its systematic under-prediction. It was noted after the results were known and was not used in any model.
* **Small hyper-parameter search.** Only 12 sampled configurations per family were tried.
* **Interpretation.** SHAP and permutation importance describe the fitted models, not causal effects. Correlated inputs share credit, and the climate effects are confounded with fire identity.

## 12. Where to find things

| Stage | Notebook | Main outputs (`data_analysis/outputs/<stage>/`) | Figures (`data_analysis/figures/<stage>/`) |
|---|---|---|---|
| 04 | `04_dataset_preparation.ipynb` | `master_dataset.csv`, `dataset_summary.csv`, `missing_values_report.csv`, `duplicate_records_report.csv`, `cv_partitions.csv`, `excluded_observations.csv`, `column_dictionary.csv` | missing values, spatial correlogram, spatial folds |
| 05 | `05_exploratory_data_analysis.ipynb` | `descriptive_statistics.csv`, `fire_level_statistics.csv`, `correlation_matrix.csv`, `within_vs_pooled_correlations.csv`, `lofo_covariate_shift.csv` | distributions, recovery curves, correlations, covariate shift |
| 06 | `06_feature_selection.ipynb` | `selected_features.json`, `feature_correlation_report.csv`, `dataset_without_embeddings.csv`, `dataset_with_embeddings.csv`, `pca_explained_variance.csv`, `pca_component_summary.csv` | relevance, PCA variance, held-out projection |
| 07 | `07_baseline_estimation.ipynb` | `baseline_results.csv`, `baseline_summary.csv`, `baseline_predictions.csv`, `recovery_fraction_f.csv`, `lofo_errors_per_fire.csv`, `pca_k_selection.csv`, `spatial_block_size_sensitivity.csv`, `linear_regression_coefficients.csv`, `leakage_checks.csv` | baseline comparison, RMSE per held-out fire, train/validation/test, PCA k, LOFO vs spatial, block-size sensitivity, residual maps, coefficients |
| 08 | `08_random_forest.ipynb` | `rf_results.csv`, `rf_summary.csv`, `rf_predictions.csv`, `rf_pca_k_selection.csv`, `rf_leakage_checks.csv` | RMSE vs linear, train/validation/test, predicted vs observed |
| 09 | `09_xgboost.ipynb` | `xgb_results.csv`, `xgb_summary.csv`, `xgb_predictions.csv`, `xgb_pca_k_selection.csv`, `xgb_boosting_rounds_diagnostic.csv`, `xgb_leakage_checks.csv` | as 08, plus boosting-rounds diagnostic |
| 10 | `10_hyperparameter_tuning.ipynb` | `tuning_search_space.json`, `tuning_inner_scores.csv`, `selected_hyperparameters.csv`, `tuned_results.csv`, `tuned_summary.csv`, `tuned_predictions.csv`, `tuning_oracle_diagnostic.csv`, `tuned_leakage_checks.csv` | inner-CV candidate heatmap, tuned vs default |
| 11 | `11_embedding_ablation.ipynb` | `ablation_results.csv`, `ablation_summary.csv`, `ablation_predictions.csv`, `ablation_contrasts.csv`, `ablation_leakage_checks.csv` | ablation RMSE, contrast heatmap |
| 12 | `12_model_comparison.ipynb` | `all_fold_results.csv`, `leaderboard_lofo.csv`, `leaderboard_spatial.csv`, `per_fire_rmse.csv`, `per_fire_errors.csv`, `final_model_selection.csv`, `bootstrap_rmse_differences.csv` | leaderboard, per-fire heatmap, validation vs test, LOFO vs spatial |
| 13 | `13_feature_importance_shap.ipynb` | `shap_values_{RF,XGB}_{A,B}.csv`, `shap_importance.csv`, `shap_importance_by_fold.csv`, `permutation_importance.csv` | global importance, beeswarm, dependence, per-fold importance, permutation importance |
| 14 | `14_spatial_generalization.ipynb` | `rmse_by_block_size.csv`, `rmse_by_number_of_training_fires.csv`, `error_decomposition_lofo.csv`, `area_of_applicability.csv`, `residual_morans_i.csv`, `spatial_cv_error_by_distance.csv` | strictness curve, learning curve, error decomposition, error vs dissimilarity, residual maps |

How data leakage was prevented is documented in [`LEAKAGE_PREVENTION.md`](LEAKAGE_PREVENTION.md).

Notebooks 08-14 share `modeling.py` (feature sets, pipelines, nested CV and leakage assertions) and `common.py` (paths, fire discovery, chosen spatial block size). Run them in order: each reads the outputs of the previous ones. Approximate runtimes on 4 CPU cores: 04-06 under 1 minute together, 07 about 6 minutes, 08 about 20 minutes, 09 about 8 minutes, **10 about 2 hours** (nested search, ≈ 21,600 fits), 11 about 35 minutes, 12 under 1 minute, 13 about 7 minutes and 14 about 35-40 minutes.
