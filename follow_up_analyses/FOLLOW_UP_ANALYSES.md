# AID202 Project 03: Follow-up analyses after the main results

**Doğan Ergezen, Samet Köse** · 17 December 2026

This document collects the additional, exploratory analyses that were made after the main results (`data_analysis/REPORT.md`).

- **Nothing in the project changed.** The notebooks, `REPORT.md` and the `data/` folder are unchanged; the md5 check of `data/` is clean.
- **Evaluation scheme:** All tests use the primary scheme, leave-one-fire-out (LOFO): 15 folds, one fire held out in each. Spatial-block results are not used here.
- **Hyper-parameters:** Models retrained for this document use the default settings (RF: 300 trees; XGB: 400 rounds, learning rate 0.05, depth 4). Results taken from the project's own outputs (e.g. tuned models) are marked as such.
- **Horizons:** May 0 = May 2022, +2y = May 2024, +4y = May 2026.
- **Embeddings:** What the embedding columns mean is discussed in a separate document, `EMBEDDING_COLUMNS.md`.

---

## Summary

1. **R² looks low, but the model works.** R² is computed inside each fire. NDVI differences inside a fire are very small (SD 0.05–0.10), so even a small offset of the whole fire pushes R² below zero. The pooled R² of the same predictions is 0.5–0.7 (tuned XGB | B: 0.67 / 0.52 / 0.70).
2. **West good, east weak.** 81 % of the training cells come from Muğla and Antalya, and the model works best on these fires. In Adana–Osmaniye the RMSE is clearly higher. In Mersin the RMSE is good and only R² is low.
3. **More fires give diminishing returns.** Going from 10 to 14 training fires lowers RMSE by about 0.003. A rough extrapolation gives a gain of only about 0.005 even with 50 fires.
4. **51240 is the hardest fire.** This is the Kazmaca–Karatepe fire in Osmaniye. The model under-predicts all of its cells (by about +0.13 at +2y), and no feature set tested fixes this. 17 % of the burned area is cropland and the site is very low and flat, but pure forest cells get the same error. The exact cause was not found.
5. **51240 in training:** For LR | B it causes a small over-prediction of the other fires. For the tree models it helps, most of all for 51503.
6. **Land cover and terrain** clearly improve the model without embeddings but add nothing to the model with embeddings: the embeddings already carry this information.
7. **More data:** Vegetation, forest (leaf) type, soil and terrain layers are available in Google Earth Engine (section 6). Not tested here, but the most promising variable is forest/leaf type.

---

## 1. R²: per fire and on average

### 1.1 How it is computed

In LOFO one fire is held out in each fold. R² is computed on that fire's cells, against that fire's own mean:

> R² = 1 − MSE / (variance inside the fire)

A negative R² means that the model predicts worse than knowing the mean NDVI of that fire. These values were already in the project (`R2` column):
- `data_analysis/outputs/07_baseline_estimation/lofo_errors_per_fire.csv`
- `data_analysis/outputs/12_model_comparison/per_fire_errors.csv`

### 1.2 Mean and median (15 fires, from the project outputs)

| Model | Mean R² (May 0 / +2y / +4y) | Median R² | Mean RMSE |
|---|---|---|---|
| Dummy (mean) | −0.82 / −1.89 / −1.36 | −0.17 / −0.28 / −0.37 | 0.089 / 0.108 / 0.107 |
| Recovery fraction (fitted f) | −2.08 / −1.70 / −2.00 | −0.47 / −0.16 / −0.35 | 0.098 / 0.106 / 0.115 |
| LR \| B | 0.31 / −0.21 / 0.18 | 0.68 / 0.10 / 0.42 | 0.052 / 0.075 / 0.064 |
| RF \| B (tuned) | −0.01 / −0.11 / 0.08 | 0.49 / 0.38 / 0.44 | 0.059 / 0.070 / 0.066 |
| XGB \| B (tuned) | 0.24 / 0.05 / 0.33 | 0.70 / 0.23 / 0.46 | 0.053 / 0.066 / 0.058 |
| XGB \| C (tuned) | −0.08 / 0.16 / 0.27 | 0.48 / 0.38 / 0.53 | 0.060 / 0.062 / 0.060 |

The median is reported because a few extreme fires pull the mean down: 51240 (+2y R² −3.73 for LR | B) and 52221, which has only 19 cells.

### 1.3 R² per fire

| Fire | Region | LR \| B May 0 | XGB \| B May 0 | LR \| B +2y | XGB \| B +2y | LR \| B +4y | XGB \| B +4y |
|---|---|---|---|---|---|---|---|
| 51935 | Muğla | 0.84 | 0.81 | 0.38 | 0.59 | 0.67 | 0.71 |
| 51941 | Muğla | 0.70 | 0.76 | −0.78 | 0.22 | 0.44 | 0.51 |
| 51942 | Muğla | 0.77 | 0.73 | −0.42 | 0.59 | 0.39 | 0.55 |
| 52429 | Muğla | 0.70 | 0.71 | 0.29 | 0.20 | 0.42 | 0.53 |
| 50667 | Mersin | 0.76 | 0.79 | 0.60 | 0.65 | −0.04 | 0.66 |
| 51232 | Mersin | 0.70 | 0.70 | −0.20 | 0.03 | 0.01 | −0.01 |
| **51240** | **Osmaniye** | −0.31 | −0.38 | **−3.73** | **−2.83** | −1.34 | −0.63 |
| 51485 | Mersin | −0.33 | −1.04 | 0.10 | −0.96 | 0.50 | −0.17 |
| 51503 | Adana | 0.24 | 0.36 | −0.13 | 0.15 | −1.05 | 0.43 |
| 51509 | Adana | −0.74 | −1.21 | 0.31 | 0.23 | 0.26 | 0.42 |
| 51519 | Adana | 0.30 | 0.25 | −0.02 | 0.64 | 0.51 | 0.43 |
| 51797 | Antalya | 0.77 | 0.71 | 0.46 | 0.57 | 0.74 | 0.76 |
| 51931 | Antalya | 0.55 | 0.49 | 0.12 | 0.24 | 0.49 | 0.56 |
| 51979 | Antalya | 0.68 | 0.77 | 0.49 | 0.42 | 0.53 | 0.46 |
| 52221 | Inner Aegean | −0.98 | −0.89 | −0.63 | 0.02 | 0.21 | −0.31 |

XGB | B here is the tuned model. Regions were assigned approximately from the fire centre coordinates; only Muğla and Osmaniye are exact (51979 is in Isparta and 52221 in Denizli). All models: `tables/r2_per_fire.csv`.

### 1.4 Why R² is low: the offset error

The error of each fire was split into two parts:
- **Offset error:** the model shifts the whole fire up or down.
- **Cell-to-cell error:** the rest.

Some examples for LR | B, +2y:

| Fire | Mean error (observed − predicted) | Share of the error from the offset | SD inside the fire | R² |
|---|---|---|---|---|
| 51240 | +0.137 (under-predicted) | 77 % | 0.071 | −3.73 |
| 51942 | −0.080 | 77 % | 0.077 | −0.42 |
| 52221 | −0.064 | 75 % | 0.058 | −0.63 |
| 51941 | +0.084 | 72 % | 0.074 | −0.78 |
| 51509 | +0.008 | 1 % | 0.077 | 0.31 |

- Fires with a negative R² have one thing in common: the overall level of the fire is missed.
- For the median fire the offset is only 22 % of the error.
- All fires: `tables/error_decomposition_per_fire.csv`.

**Where the offset comes from.** Under LOFO the model never sees the test fire. It has to estimate the overall level of the fire, i.e. how green it will become, from the other 14 fires.

### 1.5 The same predictions, three kinds of R²

Computed from the saved LOFO predictions (`baseline_predictions.csv`, `tuned_predictions.csv`). There is no leakage: every fire was predicted by a model that never saw it.

| Model | Per fire (median) | All cells pooled | Means of the 15 fires |
|---|---|---|---|
| Dummy | −0.17 / −0.28 / −0.37 | −0.02 / −0.03 / −0.07 | −0.10 / −0.08 / −0.10 |
| Recovery fraction (fitted f) | −0.47 / −0.16 / −0.35 | −0.01 / −0.06 / −0.31 | −2.16 / −0.42 / −0.55 |
| LR \| B | 0.68 / 0.10 / 0.42 | 0.70 / 0.34 / 0.64 | 0.60 / 0.53 / 0.72 |
| RF \| B (tuned) | 0.49 / 0.38 / 0.44 | 0.60 / 0.43 / 0.61 | 0.38 / 0.66 / 0.74 |
| XGB \| B (tuned) | 0.70 / 0.23 / 0.46 | 0.67 / 0.52 / 0.70 | 0.53 / 0.73 / 0.85 |
| XGB \| C (tuned) | 0.48 / 0.38 / 0.53 | 0.62 / 0.58 / 0.68 | 0.28 / 0.78 / 0.81 |

Each cell: May 0 / +2y / +4y.

- **Per-fire R²** asks whether the model explains the differences inside one fire. This is the strictest measure.
- **Pooled R²** shows how well the NDVI of cells of a new fire is predicted overall.
- **R² of the fire means** asks "which fire will be greener?". It rests on only 15 points and should be read with care.

**Important:** RMSE stays the main metric. Per-fire R² should not be replaced by a measure that looks better; pooled R² can be given as complementary information only, with a clear statement of what it measures.

---

## 2. Error by region

Tuned XGB | B, from the project outputs:

| Region | Fires | Cells | RMSE (May 0 / +2y / +4y) | Median R² | Dummy RMSE |
|---|---|---|---|---|---|
| Muğla | 4 | 701 | 0.043 / 0.063 / 0.055 | 0.75 / 0.40 / 0.54 | 0.090 / 0.092 / 0.102 |
| Antalya (incl. 51979, Isparta) | 3 | 924 | 0.043 / 0.065 / 0.056 | 0.71 / 0.42 / 0.56 | 0.084 / 0.087 / 0.097 |
| Mersin | 3 | 187 | 0.047 / 0.055 / 0.058 | 0.70 / 0.03 / −0.01 | 0.099 / 0.121 / 0.125 |
| Adana–Osmaniye | 4 | 176 | 0.074 / 0.079 / 0.064 | −0.07 / 0.19 / 0.43 | 0.092 / 0.138 / 0.113 |
| Inner Aegean (52221, Denizli) | 1 | 19 | 0.058 / 0.057 / 0.059 | −0.89 / 0.02 / −0.31 | 0.061 / 0.072 / 0.083 |

**Interpretation:**
- **The split is west vs. east, not Aegean vs. Mediterranean.** Antalya is also on the Mediterranean but is predicted as well as Muğla.
- **The training data are concentrated in the west.** 1,625 of the 2,007 cells (81 %) come from Muğla and Antalya. When a Muğla fire is tested, the other three Muğla fires stay in training.
- **The eastern fires are not like the "average fire".** The Dummy error shows this:
  - Three fires of Adana–Osmaniye (51503, 51519, 51240) become much greener than average: +2y NDVI 0.53–0.61, against 0.39–0.46 in the west. The fourth fire, 51509 (0.46), resembles the west.
  - Mersin becomes less green than average.
- **Mersin has a low R² but a good RMSE.** NDVI varies very little inside its fires, so R² comes out low (section 1.4).

Details: `tables/region_summary.csv`.

---

## 3. Does the model improve with more fires? (learning curve)

**Method:**
- For each test fire the model was retrained on random subsets of 3, 5, 7, 10 and 14 of the remaining 14 fires.
- For every size below 14, 10 different random draws were made.
- Default hyper-parameters; 5,535 models in total.

Mean RMSE per fire:

| Model | Horizon | 3 fires | 5 | 7 | 10 | 14 |
|---|---|---|---|---|---|---|
| XGB \| B | May 0 | 0.073 | 0.064 | 0.059 | 0.056 | 0.054 |
| XGB \| B | +2y | 0.093 | 0.081 | 0.074 | 0.069 | 0.066 |
| XGB \| B | +4y | 0.088 | 0.076 | 0.067 | 0.062 | 0.059 |
| LR \| B | +2y | 0.151 | 0.090 | 0.082 | 0.076 | 0.075 |
| Dummy | +2y | 0.117 | 0.112 | 0.109 | 0.108 | 0.108 |

- **Pooled R²**, XGB | B +2y: 0.04 with 3 fires, 0.40 with 7, 0.51 with 14.
- **The gain comes from the offset error.** For XGB | B +2y the mean absolute offset is 0.058 with 3 fires and 0.031 with 14.
- **Rough extrapolation** (RMSE ≈ a + b/n), XGB | B:

| Horizon | 14 fires | 50 fires (estimate) | Infinite fires (floor) |
|---|---|---|---|
| May 0 | 0.054 | ≈ 0.050 | ≈ 0.049 |
| +2y | 0.066 | ≈ 0.061 | ≈ 0.059 |
| +4y | 0.059 | ≈ 0.054 | ≈ 0.051 |

**Caution:**
- This test subsamples the existing fires. New fires from other regions or forest types could give more (or less) gain.
- Fitting a curve to five points is rough.

**Conclusion:** Most of the remaining error comes from information the model does not see: management (planting, logging), the weather of the years after the fire, forest type. The main benefit of more fires is a more reliable evaluation.

Details: `tables/learning_curve.csv`; code: `code/learning_curve.py`.

---

## 4. Fire 51240

### 4.1 Which fire

**From our data:**
- EFFIS record: 28–30 July 2021, 3,992 ha.
- Centre point: 37.23 N, 36.22 E.
- 73 modelled cells.

**From the news:** Search-result summaries were used; the full texts of the news sites could not be opened because of network restrictions.
- **Start and spread:** The fire started on 28 July 2021 at Tülüce in Kazmaca village (Osmaniye Merkez) and spread with the wind to Karatepe village of Kadirli. It was put out in 4 days. 4 houses, 12 barns and 3,042 ha of forest were damaged (AA, 2025).
- **National park:** The movable artefacts of the Karatepe-Aslantaş Open-Air Museum were moved to another museum as a precaution.
- **Area figures disagree:** 1,500 ha (Türkiye Gazetesi, 2021), 3,042 ha of forest (AA), 4,063 ha (Research Square preprint), 3,992 ha (EFFIS).
- **Vegetation:** According to the preprint the main species is Turkish red pine. Where the pine is gone, shrubs such as kermes oak (*Quercus coccifera*) and strawberry tree (*Arbutus*) cover the area. A floristic study of Karatepe-Aslantaş describes the area as conifer forest plus maquis elements; part of the park lies beside a dam lake.
- **First months:** Türkiye Gazetesi (2021): greening started within two months; sprouts from the roots of burned trees were over 1 m. Seedlings planted shortly before the fire also burned but resprouted from their roots.
- **Planting:** The Adana Regional Directorate of Forestry prepared 4 million seedlings for the burned areas in Adana and Osmaniye. Species: Turkish red pine, stone pine; black pine and cedar at higher elevations. 2.5 million seedlings were planted in Osmaniye; after 4 years they are at most 70 cm tall.
- **Previous year:** In March 2021, stone pine and laurel were planted on an area in Kadirli that had burned the year before (TRT/AA). Small fires occurred in Kadirli in 2020 (e.g. Yukarı Çiyanlı, about 20 ha). One report also mentions a fire that started between Karatepe and Bozkuyu and spread into the national park, but its date is not clear.

### 4.2 What the error looks like

| | LR \| B (May 0 / +2y / +4y) | Tuned XGB \| B (May 0 / +2y / +4y) |
|---|---|---|
| Observed mean NDVI | 0.394 / 0.610 / 0.663 | 0.394 / 0.610 / 0.663 |
| Predicted mean | 0.319 / 0.474 / 0.569 | 0.313 / 0.483 / 0.588 |
| Mean error | +0.076 / +0.137 / +0.094 | +0.081 / +0.127 / +0.076 |
| SD inside the fire | 0.082 / 0.071 / 0.071 | same |
| R² | −0.31 / −3.73 / −1.34 | −0.38 / −2.83 / −0.63 |
| R² after removing the mean error | 0.55 / −0.07 / 0.43 | 0.59 / 0.32 / 0.52 |

- **The error is mostly a whole-fire offset.** Once the offset is removed, R² rises to 0.4–0.6 at May 0 and +4y; the model ranks the greener cells largely correctly.
- **At +2y the pattern inside the fire is also disturbed.** For LR | B the correlation between observed and predicted is only 0.38.
- **The share of the lost greenness that came back** is 134 % at +2y. This is above the pre-fire level and the highest +2y NDVI of the 15 fires.

### 4.3 Tests

**a) The error is spread over the whole fire.** Mean error of tuned XGB | B by the share of the cell inside the perimeter:

| Share inside the perimeter | Cells | May 0 | +2y | +4y |
|---|---|---|---|---|
| < 0.5 | 37 | +0.080 | +0.128 | +0.072 |
| 0.5–0.9 | 11 | +0.084 | +0.114 | +0.076 |
| ≥ 0.9 | 25 | +0.081 | +0.130 | +0.081 |

The error is also almost unrelated to dNBR, pre-fire NDVI and temperature (|r| ≤ 0.23).

**b) A sign of early recovery.** Share of the lost greenness regained by May 2022 (9 months after the fire):
- Fast group: 51503 74 %, 52221 60 %, 51240 58 %, 51519 32 %.
- The 10 fires of Muğla, Antalya and Mersin: −29 % to +13 %.
- In the west, NDVI mostly keeps falling after August. This is typical of red-pine fires: the needles of the dead trees drop over time.

**c) No feature set fixes it.** All 27 combinations of project notebook 11 (LR / RF / XGB × 9 feature sets) under-predict 51240 at +2y by +0.11 to +0.21. The embeddings do not help on this fire: B and shuffled B give the same result.

**d) Climate is not the cause; it partly corrects it.**
- In the model without embeddings (A), removing the climate variables raises the +2y error from about +0.13–0.15 to +0.20. In the model with embeddings (B) the difference is small: LR +0.137 → +0.132, RF unchanged, XGB +0.130 → +0.148.
- SHAP (XGB | A, +2y, trained on the 14 fires without 51240): the climate variables push the prediction up by +0.07 in total; the vegetation variables have an effect of about zero (−0.01).
- The observed value is +0.19 above the training mean. About two thirds of this difference is explained by no variable.

**e) Temperature outside the training range.** 63 % of the cells are warmer than the training range. Tree models cannot predict beyond the warmest training fire.

**f) Pre-fire land cover and terrain** (ESA WorldCover 2020 and Copernicus DEM, section 5):
- The burned area of 51240: 71 % trees, 17 % cropland, 7 % bare/sparse, 2 % shrubs, 2 % grassland. This agrees with the AA figure: about 76 % of the EFFIS area is forest.
- Mean elevation 235 m, slope 12°. Together with 51503 and 51519, the three lowest and flattest sites of the 15 fires.

Comparison of cropland and forest cells:

| Cells of 51240 | July 2021 (before) | May 2022 | May 2024 | Error May 0 | Error +2y |
|---|---|---|---|---|---|
| Forest (≥ 80 % trees, 29 cells) | 0.608 | 0.368 | 0.647 | +0.068 | +0.132 |
| Cropland (≥ 30 % cropland, 11 cells) | 0.353 | 0.462 | 0.557 | +0.121 | +0.139 |

- **Cropland cells** have a low NDVI in July and a high one in May. This comes from the farming calendar, not from forest recovery, and explains part of the May 0 error.
- **But at +2y pure forest cells are under-predicted by the same amount.** The forest of 51240 passed its pre-fire July level by May 2024 (0.608 → 0.647).

**g) Adding land cover and terrain does not fix it.** In the test of section 5, the +2y error of 51240 stays between +0.13 and +0.14 despite the added variables.

### 4.4 Status of the hypotheses

| Hypothesis | Status | Evidence |
|---|---|---|
| Cropland inside the burned area (17 %) | Partly valid | Contributes to the May 0 error (cropland cells +0.121, forest +0.068); does not explain the +2y error. |
| Low, warm, flat site (edge of the Çukurova plain) | Possible | The three fast-recovering fires (51240, 51503, 51519) are the lowest (224–235 m) and flattest (12–15°) sites. But adding elevation and slope did not fix 51240. |
| Forest type: resprouting oak/maquis, share of broadleaf | Open, not tested | Supported by the preprint and the "root sprouts 1 m in 2 months" report. WorldCover shows little shrub (1.7 %), but WorldCover cannot separate pine from tall oak/maquis. |
| Previously burned or young stand | Weak, not confirmed | There are reports that seedlings planted before the fire burned and of a 2020 fire at Karatepe; whether the areas overlap is not known. |
| Planting (2.5 million seedlings) | Weak | The error is already there in May 2022, when the seedlings could have no effect. The seedlings are at most 70 cm after 4 years. Seedlings were also prepared for the burned areas in Adana; not specific to 51240. |
| Unburned area mixed into edge cells | Rejected | The error does not depend on the share of the cell inside the perimeter. |
| Temperature pulling the prediction down | Rejected | Climate pushes the prediction up; removing it makes the error larger. |

**How it can be written in a report:** "51240 recovered faster than all training fires because of a factor the model cannot see. The negative R² comes mostly from a systematic under-prediction of the whole fire. The cropland share of the burned area explains part of the early difference; the reason for the fast recovery of its forest part (forest type, site, management) cannot be determined with the available data."

### 4.5 The other 14 fires when 51240 is in training

Two runs with the default models: with and without 51240 in the training data. In both, each of the other 14 fires was tested. Values are the mean RMSE of the 14 fires:

| Model | May 0 (with → without) | +2y (with → without) | +4y (with → without) |
|---|---|---|---|
| LR \| B | 0.049 → 0.047 | 0.070 → 0.064 | 0.061 → 0.059 |
| RF \| B | 0.056 → 0.058 | 0.065 → 0.069 | 0.063 → 0.065 |
| XGB \| B | 0.051 → 0.051 | 0.060 → 0.064 | 0.057 → 0.058 |
| Recovery fraction (fitted f) | 0.093 → 0.093 | 0.097 → 0.097 | 0.109 → 0.109 |

- **LR | B:** With 51240 in training it slightly over-predicts the other fires (mean error −0.012 at +2y; −0.001 without 51240). The linear model shifts the overall level up while fitting this extreme fire.
- **RF and XGB:** They do worse without 51240. The largest difference is for 51503 (+2y RMSE: XGB +0.044, RF +0.060). The two fast-recovering eastern fires are each other's best "teacher".

Details: `tables/fire_51240_training_effect*.csv`.

### 4.6 Means without 51240 (sensitivity only)

| Model | 15 fires (May 0 / +2y / +4y) | 14 fires without 51240 |
|---|---|---|
| Dummy | 0.089 / 0.108 / 0.107 | 0.086 / 0.101 / 0.103 |
| Recovery fraction (fitted f) | 0.098 / 0.106 / 0.115 | 0.093 / 0.097 / 0.109 |
| LR \| B | 0.052 / 0.075 / 0.064 | 0.049 / 0.070 / 0.061 |
| RF \| B (tuned) | 0.059 / 0.070 / 0.066 | 0.056 / 0.063 / 0.063 |
| XGB \| B (tuned) | 0.053 / 0.066 / 0.058 | 0.050 / 0.060 / 0.056 |
| XGB \| C (tuned) | 0.060 / 0.062 / 0.060 | 0.056 / 0.058 / 0.057 |

The ranking of the models does not change. Removing a fire after looking at the results is not a valid evaluation step; this table is sensitivity information only, and the main result stays with 15 fires.

---

## 5. Land cover and terrain

### 5.1 Data

- **ESA WorldCover 2020 (v100, 10 m):** Land cover of the year before the fire. Classes: tree, shrub, grassland, cropland, built-up, bare/sparse (incl. rock), water, wetland.
- **Copernicus DEM GLO-30 (30 m):** Elevation, slope, aspect (northness, cos(aspect)).

Both are open data and were read from AWS. Values were computed inside the **burned part** of each cell (polygons of `analysis_cells.geojson`). Both are pre-fire or static information, so there is no leakage. Code: `code/worldcover.py`, `code/terrain.py`.

### 5.2 Pre-fire land cover of the fires

| Fire | Region | Tree % | Shrub % | Grass % | Crop % | Bare/rock % | Elevation (m) | Slope (°) | Regained share, May 0 | Regained share, +2y |
|---|---|---|---|---|---|---|---|---|---|---|
| 51935 | Muğla | 89.6 | 2.1 | 6.2 | 0.5 | 1.5 | 1,235 | 17 | −0.06 | 0.43 |
| 51941 | Muğla | 74.0 | 17.6 | 6.9 | 0.6 | 0.7 | 383 | 16 | 0.13 | 0.68 |
| 51942 | Muğla | 88.3 | 8.0 | 2.4 | 0.1 | 0.9 | 327 | 22 | 0.04 | 0.47 |
| 52429 | Muğla | 87.3 | 3.7 | 6.7 | 0.1 | 2.2 | 972 | 27 | −0.29 | 0.24 |
| 51797 | Antalya | 88.9 | 5.0 | 4.0 | 0.1 | 1.9 | 816 | 26 | −0.17 | 0.40 |
| 51931 | Antalya | 74.3 | 8.7 | 10.6 | 1.9 | 3.8 | 397 | 17 | 0.07 | 0.60 |
| 51979 | Antalya | 84.6 | 3.8 | 6.2 | 1.0 | 3.8 | 531 | 23 | −0.06 | 0.45 |
| 50667 | Mersin | 77.4 | 14.2 | 6.7 | 0.0 | 1.6 | 570 | 24 | −0.18 | 0.40 |
| 51232 | Mersin | 53.8 | 37.8 | 7.1 | 0.0 | 1.2 | 624 | 20 | −0.10 | 0.43 |
| 51485 | Mersin | 58.6 | 25.7 | 8.7 | 0.6 | 5.4 | 372 | 18 | −0.16 | 0.54 |
| 51503 | Adana | 62.0 | 0.1 | 1.5 | 31.4 | 4.6 | 227 | 13 | 0.74 | 1.52 |
| 51509 | Adana | 86.3 | 0.5 | 3.2 | 0.5 | 9.0 | 707 | 25 | −0.50 | 0.52 |
| 51519 | Adana | 83.5 | 0.5 | 1.1 | 9.9 | 4.5 | 224 | 15 | 0.32 | 0.95 |
| **51240** | **Osmaniye** | **71.4** | **1.7** | **2.2** | **17.1** | **7.1** | **235** | **12** | **0.58** | **1.34** |
| 52221 | Inner Aegean | 65.0 | 2.6 | 18.5 | 5.9 | 7.9 | 698 | 15 | 0.60 | 0.80 |

The regained share here is a ratio of fire means, so it differs slightly from the least-squares share of the next-step analyses (`next_steps/`).

- **Water:** No fire has more than 0.3 % water in its burned area. Lakes or dam reservoirs are not inside the burned cells.
- **Fast-recovering fires have a high cropland share.** Across the 15 fires the rank correlation between cropland share and regained share is +0.79 at May 0 and +0.89 at +2y. With only 15 points this should be read with care.
- **Cropland share does not explain the model error.** Across fires, the correlation between cropland share and the +2y error of tuned XGB | B is only +0.14.
- **The shrub share is highest in Mersin** (14–38 %). In the Adana and Osmaniye fires it is below 2 %.
- **Limit of WorldCover:** Every woody plant taller than 5 m counts as "tree". Pine cannot be separated from tall oak/maquis; forest type cannot be read from this map.

Values are over the 2,007 modelled cells only. All cells: `tables/cell_worldcover_2020.csv`, `tables/cell_terrain.csv`.

### 5.3 What happens when they are added to the model

**Added variables** (pre-fire or static):
- **Land cover (LC):** Shrub, grass, cropland and bare/rock share of the burned part. The tree share is left out as the reference.
- **Terrain (T):** Mean elevation, slope and northness.

**Setup:** LOFO, 15 folds, default hyper-parameters. The base sets (A, B) reproduce the project's LOFO results exactly, e.g. LR | B 0.052 / 0.075 / 0.064.

| Model | Mean RMSE (May 0 / +2y / +4y) | Fires (of 15) better than the base set |
|---|---|---|
| XGB \| A | 0.078 / 0.084 / 0.089 | — |
| XGB \| A + LC | 0.068 / 0.077 / 0.080 | 13 / 11 / 13 |
| XGB \| A + T | 0.071 / 0.074 / 0.070 | 13 / 14 / 14 |
| XGB \| A + LC + T | **0.065 / 0.071 / 0.068** | 15 / 13 / 15 |
| LR \| A | 0.076 / 0.080 / 0.088 | — |
| LR \| A + LC + T | 0.067 / 0.074 / 0.080 | 12 / 11 / 11 |
| XGB \| B | 0.054 / 0.066 / 0.059 | — |
| XGB \| B + LC | 0.053 / 0.065 / 0.059 | 8 / 9 / 9 |
| XGB \| B + LC + T | 0.054 / 0.067 / 0.060 | 8 / 8 / 6 |
| LR \| B | 0.052 / 0.075 / 0.064 | — |
| LR \| B + LC + T | 0.052 / 0.071 / 0.061 | 3 / 10 / 11 |

**Interpretation:**
1. **Large gain in the model without embeddings (A).** For XGB the RMSE drops by 0.013–0.022, with an improvement on 13–15 of the 15 fires.
2. **No gain in the model with embeddings (B).** For XGB the difference is close to zero; better on half of the fires, worse on the other half, i.e. a coin toss. For LR there is a very small gain at +2y and +4y (−0.003 to −0.004), none at May 0.
3. **Reason:** The AlphaEarth embeddings already carry this information. As shown in detail in the embedding document, the 64 columns together contain slope, elevation and aspect almost completely, and pre-fire NDVI and tree/cropland share to a large extent. An important part of the gain from A to B comes from this information.
4. **51240 is not fixed.** Its +2y error stays between +0.13 and +0.14 in every combination.
5. **Soil data** were not tested (SoilGrids could not be reached from this environment). Since SoilGrids maps are themselves largely predicted from similar satellite and terrain data, a large contribution is unlikely.

**What could help:** information the embeddings do not carry:
- Forest and leaf type, stand structure.
- Post-fire management (planting, logging).
- The weather of the years after the fire. This would break the 30-day prediction cut-off of the project, but could be used in a differently framed question.

Details: `tables/landcover_lofo_summary.csv`, `tables/landcover_lofo_per_fire.csv`; code: `code/lofo_landcover.py`.

---

## 6. Vegetation, tree type, soil: where to get the data

All of these are available as ready-made data sets, and most of them are in Google Earth Engine, which the project already uses. Dividing land into classes such as "forest, cropland, rock, lake" is called land-cover mapping.

| What | Data set (GEE id) | Resolution | Provides |
|---|---|---|---|
| Land cover | `ESA/WorldCover/v100` (2020) | 10 m | tree, shrub, grassland, cropland, built-up, bare/rock, water, wetland (used in this document) |
| **Forest (leaf) type** | `COPERNICUS/Landcover/100m/Proba-V-C3/Global` (2019), band `forest_type` | 100 m | needleleaf / broadleaf / mixed; also tree, shrub, grass, cropland percentages |
| Forest type and maquis | `COPERNICUS/CORINE/V20/100m/2018` | 100 m | 311 broadleaf, 312 coniferous, 313 mixed forest, 323 sclerophyllous vegetation (maquis), 324 transitional woodland-shrub, 332 bare rock, 333 sparse vegetation, 5xx water |
| Pre-fire dynamic cover | `GOOGLE/DYNAMICWORLD/V1` | 10 m | probability of each class; use only pre-fire dates |
| Terrain | `COPERNICUS/DEM/GLO30` (+ `ee.Terrain.products`) | 30 m | elevation, slope, aspect |
| Soil | `projects/soilgrids-isric/...` (clay, sand, organic carbon, pH) | 250 m | soil properties |
| Past disturbance | `UMD/hansen/global_forest_change_2023_v1_11` | 30 m | tree cover in 2000 and year of forest loss; shows earlier fires |
| Water | `JRC/GSW1_4/GlobalSurfaceWater` | 30 m | water occurrence |
| Most detailed | Stand maps of the General Directorate of Forestry (OGM, forest management plans) | stand | species, crown closure, development stage; not open, may need to be requested from OGM |

The EFFIS shapefile (`modis.ba.poly`) also contains the CONIFER, BROADLEA, SCLEROPH (maquis), TRANSIT and AGRIAREAS percentages of every fire. In the project copy used here this information was only available for 51931.

The Hansen and Copernicus forest-type layers were tested later; see `next_steps/NEXT_STEPS_RESULTS.md`.

**Leakage rules:**
- Use only pre-fire or static layers.
- In Dynamic World, use only dates before the fire start.
- In Hansen, `lossyear` must be at most 20 (2020). Loss in 2021 is the fire itself.
- The climate of the years after the fire breaks the 30-day prediction cut-off.

**Example code.** Extracts forest type, land cover, terrain and soil values for every cell. It could not be run here (no GEE access), so a small fix may be needed at the first try.

```python
import ee, json
import geopandas as gpd
import pandas as pd

ee.Initialize(project="YOUR_GEE_PROJECT")

def static_features(fire_id):
    cells = gpd.read_file(f"data/metadata/{fire_id}/analysis_cells.geojson")[["fire_id", "cell_id", "geometry"]]
    fc = ee.FeatureCollection(json.loads(cells.to_json()))
    lc = ee.Image("COPERNICUS/Landcover/100m/Proba-V-C3/Global/2019")          # pre-fire
    ft = lc.select("forest_type").unmask(0)   # 1 evergreen needleleaf, 2 evergreen broadleaf, 4 deciduous broadleaf, 5 mixed
    clc = ee.Image("COPERNICUS/CORINE/V20/100m/2018").select("landcover")     # empty if the region is not covered
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 30)
    terrain = ee.Terrain.products(dem)

    def soil(name):
        return ee.Image(f"projects/soilgrids-isric/{name}_mean").select(f"{name}_0-5cm_mean").rename(name)

    stack = ee.Image.cat([
        ft.eq(1).rename("needleleaf"), ft.eq(2).Or(ft.eq(4)).rename("broadleaf"), ft.eq(5).rename("mixed_forest"),
        lc.select(["tree-coverfraction", "shrub-coverfraction", "grass-coverfraction",
                   "crops-coverfraction", "bare-coverfraction"]),
        clc.eq(312).rename("clc_conifer"), clc.eq(311).rename("clc_broadleaf"), clc.eq(313).rename("clc_mixed"),
        clc.eq(323).rename("clc_maquis"), clc.eq(324).rename("clc_transitional"),
        clc.eq(332).Or(clc.eq(333)).rename("clc_rock_sparse"),
        terrain.select("DEM").rename("elevation"), terrain.select("slope"),
        terrain.select("aspect").multiply(3.141592653589793 / 180).cos().rename("northness"),
        soil("clay"), soil("sand"), soil("soc"), soil("phh2o"),
    ]).toFloat()
    out = stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=30)
    df = ee.data.computeFeatures({"expression": out, "fileFormat": "PANDAS_DATAFRAME"})
    return df.drop(columns="geo", errors="ignore")

FIRES = ["mugla_2021_51935", "mugla_2021_51941", "mugla_2021_51942", "mugla_2021_52429",
         "turkey_2021_50667", "turkey_2021_51232", "turkey_2021_51240", "turkey_2021_51485",
         "turkey_2021_51503", "turkey_2021_51509", "turkey_2021_51519", "turkey_2021_51797",
         "turkey_2021_51931", "turkey_2021_51979", "turkey_2021_52221"]
pd.concat([static_features(f) for f in FIRES]).to_csv("static_features.csv", index=False)
```

---

## 7. Method notes and files

- **Exploratory:** All follow-up analyses are exploratory. The main results and the model selection of the project did not change.
- **No test data used:** In no analysis was the test fire used for training, preprocessing or feature selection.
- **External data are not stored:** WorldCover and the DEM were read from outside for this document and are not part of the repository.
- **News:** Taken from search-engine summaries; the full texts should be checked.
- **Re-running the code:** The scripts read `data/` and `data_analysis/` of this repository and write their intermediate files to `follow_up_analyses/work/`. Run `worldcover.py` and `terrain.py` first, then `lofo_landcover.py` and `embedding_meaning.py`. WorldCover and the DEM are read over the network.

| File | Content |
|---|---|
| `tables/r2_per_fire.csv` | R² per fire for the main models |
| `tables/r2_and_rmse_summary.csv` | mean/median R², mean RMSE, RMSE without 51240 |
| `tables/r2_three_kinds.csv` | per-fire, pooled and fire-mean R² |
| `tables/error_decomposition_per_fire.csv` | share of the offset error, SD inside the fire (LR \| B, tuned XGB \| B) |
| `tables/region_summary.csv` | RMSE and R² by region |
| `tables/learning_curve.csv` | RMSE, offset error and pooled R² by number of training fires |
| `tables/fire_51240_training_effect.csv` (and `_per_fire.csv`) | the other 14 fires with and without 51240 in training |
| `tables/fire_landcover_terrain.csv` | WorldCover shares, elevation, slope, regained share per fire |
| `tables/cell_worldcover_2020.csv`, `tables/cell_terrain.csv` | land cover and terrain per cell |
| `tables/landcover_lofo_summary.csv`, `tables/landcover_lofo_per_fire.csv` | test of adding land cover and terrain |
| `code/learning_curve.py` | learning curve |
| `code/fire_51240_training_effect.py` | effect of 51240 in training |
| `code/worldcover.py`, `code/terrain.py` | cell values from WorldCover and the DEM |
| `code/lofo_landcover.py` | LOFO test of land cover and terrain |

---

## Sources

**News and studies:**
- [AA (2025): Osmaniye'de 4 yıl önce yanan alanlar dikilen fidanlarla yeniden yeşerdi](https://www.aa.com.tr/tr/yasam/osmaniyede-4-yil-once-yanan-alanlar-dikilen-fidanlarla-yeniden-yeserdi/3652741)
- [Daily Sabah (2025): Türkiye's Osmaniye sees forest renewal 4 years after wildfire](https://www.dailysabah.com/turkiye/turkiyes-osmaniye-sees-forest-renewal-4-years-after-wildfire/news)
- [Türkiye Gazetesi (2021): Doğa yaralarını sarıyor, iki ayda siyahtan yeşile dönüş](https://www.turkiyegazetesi.com.tr/yasam/doga-yaralarini-sariyor-iki-ayda-siyahtan-yesile-donus-804522)
- [Türkiye Gazetesi: seedling and species plan for Adana and Osmaniye](https://www.turkiyegazetesi.com.tr/yasam/807145.aspx)
- [Daily Sabah (2021): Turkey to plant 4 million trees in burnt forests of Adana, Osmaniye](https://www.dailysabah.com/turkey/turkey-to-plant-4-million-trees-in-burnt-forests-of-adana-osmaniye/news)
- [Research Square preprint: Fires in Adana and Osmaniye](https://www.researchsquare.com/article/rs-4132633/v1)
- [TRT Haber (March 2021): stone pine and laurel planted on a burned forest area in Osmaniye](https://www.trthaber.com/haber/guncel/osmaniyede-yanan-ormanlik-alana-fistik-cami-ve-defne-fidani-dikildi-569185.html)
- [NTV: forest fire in Osmaniye brought under control](https://www.ntv.com.tr/turkiye/osmaniyede-orman-yangini,wDipZAtET0221kqcPFwvLQ)
- [TGRT Haber (2020): Kadirli Yukarı Çiyanlı fire](https://www.tgrthaber.com/gundem/yanginda-evleri-yanan-aile-canimizi-zor-kurtardik-2746892)
- [Floristic study of Karatepe-Aslantaş National Park](https://core.ac.uk/download/401582342.pdf)

**Data sets:**
- [ESA WorldCover 2020 v100 (AWS open data)](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/ESA_WorldCover_10m_2020_v100_N36E036_Map.tif)
- [Copernicus DEM GLO-30 (AWS open data)](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N37_00_E036_00_DEM/Copernicus_DSM_COG_10_N37_00_E036_00_DEM.tif)
