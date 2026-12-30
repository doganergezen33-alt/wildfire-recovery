# AID202 Project 03: Tests of the next steps

**Doğan Ergezen, Samet Köse** · December 2026 · additional tests after the final report

The "next steps" of the presentation and the final report:

| # | Step | Status |
|---|---|---|
| 1 | Forest-type and management data | **Done, with two sources:** Hansen forest cover and loss (section 3), Copernicus 100 m forest type (section 3b). CORINE needs an account (section 4). |
| 2 | More fire seasons | **Not done.** The satellite, climate and embedding data of new fires have to be collected first (section 4). |
| 3 | Uncertainty for each cell | **Done** (section 2). |
| 4 | Fire-specific recovery fraction | **Done** (section 1). |

**Rules, the same as in the project:**
- Evaluation with LOFO: 15 folds, the test fire never enters any fit.
- Every choice (ridge penalty, calibration) is made on the training fires only.
- The project's `data/` folder and outputs were not changed.

**Set-up check:** The reference models of these tests reproduce the project's numbers exactly:
- Recovery fraction with a common f: 0.098 / 0.106 / 0.115
- XGB | B default: 0.054 / 0.066 / 0.059
- LR | A: 0.076 / 0.080 / 0.088

Horizons: May 2022 / 2024 / 2026.

---

## 1. Fire-specific recovery fraction

**Question:** Can the recovery-fraction baseline be improved by predicting f from the inputs instead of giving all fires one f?

**Variants tested:**

| Variant | How |
|---|---|
| `RF_common` | The project baseline: one common f |
| `RF_fire` | The own f of every training fire is computed. A ridge regression learns f from the fire means of the 8 set-A predictors of the 14 fires and gives the test fire its predicted f. The penalty is chosen by an inner leave-one-fire-out. |
| `RF_cell_A` | f differs by cell: f_i = w · [1, z_i], with z the standardised set-A predictors. Same formula (post-fire + f_i × loss). The penalty is chosen by inner cross-validation. |
| `RF_cell_B` | `RF_cell_A` + the 64 embeddings |

**Results:** mean RMSE and the number of fires on which the variant is better.

| Variant | RMSE (2022 / 2024 / 2026) | Better than common f (of 15 fires) | Better than tuned XGB \| B |
|---|---|---|---|
| RF_common (baseline) | 0.098 / 0.106 / 0.115 | – | 1 / 1 / 2 |
| RF_fire | 0.102 / **0.095** / **0.097** | 10 / 11 / 10 | 0 / 2 / 1 |
| RF_cell_A | 0.079 / 0.087 / 0.089 | 12 / 10 / 10 | 1 / 2 / 1 |
| RF_cell_B | **0.055** / **0.073** / **0.072** | 15 / 13 / 14 | 7 / 7 / 4 |
| *For comparison: tuned XGB \| B* | *0.053 / 0.066 / 0.058* | | |
| *For comparison: LR \| B* | *0.052 / 0.075 / 0.064* | | |

**How well can f be predicted at fire level?** Correlation between the f predicted by `RF_fire` and the true f of the fire:

| | May 2022 | May 2024 | May 2026 |
|---|---|---|---|
| Correlation | 0.41 | 0.70 | 0.79 |
| Range of the predicted f | −0.22 – 0.65 | 0.37 – 1.35 | 0.65 – 1.34 |

**Example fires** (May 2024, RMSE):

| Fire | True f | Predicted f | Common f | RF_fire | RF_cell_B |
|---|---|---|---|---|---|
| 51240 Osmaniye | 1.24 | 0.79 | 0.233 | 0.171 | 0.156 |
| 51503 Adana | 1.33 | 0.98 | 0.248 | 0.178 | 0.134 |
| 51519 Adana | 0.90 | 1.35 | 0.148 | 0.185 | 0.085 |
| 51485 Mersin | 0.50 | 0.72 | **0.039** | 0.049 | **0.037** |
| 52429 Muğla | 0.29 | 0.50 | 0.098 | 0.081 | 0.048 |

**Interpretation:**
1. **f can partly be predicted from the inputs of a fire.** In 2024 and 2026 the correlation is 0.70–0.79. The predicted f clearly lowers the baseline error (0.106 → 0.095, 0.115 → 0.097) and is better on 10–11 fires. But since it is learned from only 14 fire-level points, f stays too low for fast fires (51240: 0.79 instead of 1.24).
2. **A cell-level f is better.** With the embeddings (`RF_cell_B`) the baseline becomes almost as good as LR | B and beats the common f on 13–15 fires. It is in fact "a linear model in recovery-fraction form".
3. **It does not beat XGBoost.** Tuned XGB | B is still clearly better in 2024 and 2026.
4. **Mersin (51485) is the exception here too:** the common f already fits this fire, so the predicted f is worse (0.72 instead of 0.50).

**Conclusion:** The finding "one f does not fit all fires" is confirmed. Predicting f from the inputs improves the baseline, but predicting f on a new fire is in fact the same problem as predicting NDVI, so it cannot beat the ML models.

Files:
- `tables/fire_specific_recovery_per_fire.csv`
- `tables/summary_recovery_variants.csv`
- `tables/summary_fire_f_predicted_vs_true.csv`
- Code: `code/fire_specific_recovery.py`

---

## 2. Uncertainty for each cell (prediction intervals)

**Method:** Fire-grouped conformal calibration, XGB | B (default).
1. **Calibration residuals:** In each LOFO fold another, inner leave-one-fire-out is run over the 14 training fires. So the error of every training cell comes from a model that never saw that cell's fire, as in real use.
2. **Constant interval:** prediction ± (80 % or 90 % quantile of the absolute errors).
3. **Adaptive interval:** A small XGBoost model predicts the expected error (σ) of each cell from its inputs. Interval = prediction ± q × σ, with q the quantile of |error| / σ on the training cells; σ is cross-fitted for the calibration cells.
4. **Test fire:** used only to measure coverage (share of cells whose observed NDVI lies inside the interval) and width.

675 XGB | B models were trained in total.

**Results:**

| Target level | Method | Mean coverage over 15 fires (2022 / 2024 / 2026) | Median coverage | Mean width (NDVI) |
|---|---|---|---|---|
| 80 % | constant | 0.76 / 0.83 / 0.79 | 0.80 / 0.86 / 0.85 | 0.12 / 0.17 / 0.15 |
| 80 % | adaptive | 0.80 / 0.86 / 0.82 | 0.89 / 0.86 / 0.88 | 0.14 / 0.21 / 0.17 |
| 90 % | constant | 0.86 / 0.90 / 0.89 | 0.91 / 0.93 / 0.92 | 0.16 / 0.22 / 0.19 |
| 90 % | adaptive | **0.88 / 0.93 / 0.93** | 0.95 / 0.94 / 0.95 | 0.19 / 0.28 / 0.23 |

All cells together, 90 % adaptive: coverage 0.92 / 0.93 / 0.94.

**Coverage of the 90 % adaptive interval per fire:**

| Fire | 2022 | 2024 | 2026 |
|---|---|---|---|
| 51240 Osmaniye | **0.45** | **0.62** | **0.68** |
| 51509 Adana | 0.74 | 0.94 | 0.87 |
| 52221 Denizli | 0.68 | 1.00 | 1.00 |
| 51935 Muğla | 0.82 | 0.94 | 0.95 |
| other 11 fires | 0.89–0.99 | 0.89–1.00 | 0.81–1.00 |

**Does the adaptive interval separate easy and hard cells?** Rank correlation between the predicted σ and the true absolute error:
- All cells: 0.21 / 0.13 / 0.01
- Median within a fire: 0.28 / 0.08 / 0.11

**Interpretation:**
1. **On average the intervals work.** For the 90 % target the coverage is 0.88–0.93, so there is a usable "± how much" right away. In May 2024 a typical interval is about ±0.14 NDVI.
2. **They fail on the extreme fire.** On 51240 the 90 % interval covers only 45–68 % of the cells. 51509 (all of its cells are outside the area of applicability) and 52221 are also low in May 2022. The intervals are reliable for fires that resemble the training fires, not for fires outside the training range. This agrees with the 51240 finding.
3. **The adaptive interval separates cells only weakly** (correlation 0–0.28). It raises coverage a little by widening the interval but does not know well which cell is hard. Most of the error comes from the fire-level offset, which cannot be predicted from the cell inputs.

**Conclusion:** A per-cell uncertainty can be added and is well calibrated on average, but this coverage holds only for fires that resemble the training fires. The next improvement should be a fire-level uncertainty term, for example wider intervals for fires outside the area of applicability.

Files:
- `tables/uncertainty_coverage_per_fire.csv`
- `tables/uncertainty_intervals_per_cell.csv` (prediction, σ and interval half-widths for each cell)
- `tables/summary_uncertainty*.csv`
- Code: `code/uncertainty_conformal.py`

---

## 3. Forest data: Hansen Global Forest Change

**Data:** Hansen GFC v1.11, 30 m (read from Google Cloud Storage). Inside the burned part of each cell:
- `treecover2000`: mean tree cover in 2000 (%).
- `loss_2001_2020`: share of pixels with forest loss between 2001 and 2020. This shows earlier fires or logging.

Loss in 2021 is the fire itself and was not used; later years are after the prediction cut-off and were not used either.

**Fire means:**

| Fire | Tree cover 2000 (%) | Loss 2001–2020 |
|---|---|---|
| 51942 Muğla | 47 | 0.03 |
| 50667 Mersin | 39 | 0.09 |
| 51935 Muğla | 38 | 0.05 |
| 51941 Muğla | 37 | **0.16** |
| 51797 Antalya | 33 | 0.06 |
| 52429 Muğla | 32 | 0.06 |
| 51979 Isparta | 32 | 0.09 |
| 51509 Adana | 30 | 0.09 |
| 51240 Osmaniye | 19 | 0.04 |
| 51931 Antalya | 19 | 0.05 |
| 51232 Mersin | 14 | 0.09 |
| 51519 Adana | 13 | 0.05 |
| 52221 Denizli | 11 | 0.02 |
| 51485 Mersin | 7 | 0.06 |
| 51503 Adana | 6 | 0.01 |

**LOFO results** (default models, mean RMSE; in brackets the number of fires on which the extended set is better):

| Model | Base set | + Hansen |
|---|---|---|
| LR \| A | 0.076 / 0.080 / 0.088 | 0.078 / 0.081 / 0.087 (5 / 7 / 9) |
| XGB \| A | 0.078 / 0.084 / 0.089 | 0.076 / 0.081 / 0.087 (9 / 9 / 10) |
| LR \| B | 0.052 / 0.075 / 0.064 | 0.051 / 0.073 / 0.064 (9 / 11 / 10) |
| XGB \| B | 0.054 / 0.066 / 0.059 | 0.054 / 0.066 / 0.060 (7 / 8 / 8) |

- **51240:** still under-predicted with Hansen. The mean May 2024 error of XGB | B rises from +0.130 to +0.137.

**Interpretation:**
- Hansen improves XGB | A slightly (0.002–0.003).
- It adds almost nothing to the models with embeddings: for XGB | B it is better on half of the fires and worse on the other half.
- The three fast-greening eastern fires (51240, 51503, 51519) have low tree cover (6–19 %). Hansen measures cover of trees taller than 5 m; it does not show short, resprouting species such as oak and maquis well. So **Hansen cannot answer the forest-type question.** A real test needs a forest-type layer (section 3b).
- Fire 51941 in Muğla has a high loss in 2001–2020 (16 %), i.e. areas that burned or were logged before. But this does not explain the model's error on this fire.

Files:
- `tables/hansen_cells.csv`
- `tables/hansen_lofo_per_fire.csv`
- `tables/summary_hansen.csv`
- Code: `code/hansen.py`, `code/hansen_lofo.py`

---

## 3b. Forest type: Copernicus Global Land Cover 100 m (2019)

**Data:** Copernicus Global Land Service, Land Cover 100 m, collection 3, epoch 2019 (Zenodo record 3939050). The map of the year before the fire. Inside the burned part of each cell:
- **From the forest-type layer:** share of evergreen needleleaf, evergreen broadleaf, deciduous broadleaf and mixed forest.
- **From the classification map:** share of closed forest, open forest, shrubs, herbaceous and cropland.

**Fire means (%):**

| Fire | Needleleaf | Broadleaf | Mixed | Closed forest | Open forest | Shrubs | Cropland |
|---|---|---|---|---|---|---|---|
| 50667 Mersin | 94 | 0 | 0 | 88 | 11 | 0 | 0 |
| 51935 Muğla | 92 | 0 | 0 | 80 | 18 | 2 | 0 |
| 52429 Muğla | 90 | 0 | 0 | 78 | 18 | 1 | 0 |
| 51942 Muğla | 87 | 0 | 3 | 91 | 7 | 1 | 0 |
| 51509 Adana | 87 | 0 | 0 | 77 | 19 | 0 | 0 |
| 51797 Antalya | 85 | 0 | 1 | 88 | 11 | 1 | 0 |
| 51979 Isparta | 76 | 0 | 0 | 75 | 16 | 1 | 1 |
| 51232 Mersin | 75 | 0 | 0 | 50 | 34 | 14 | 0 |
| 51519 Adana | 66 | 0 | 0 | 69 | 10 | 1 | 12 |
| 51931 Antalya | 66 | 0 | 0 | 62 | 18 | 14 | 5 |
| 51485 Mersin | 66 | 0 | 0 | 33 | 46 | 12 | 2 |
| 51941 Muğla | 64 | 0 | 1 | 64 | 14 | 10 | 5 |
| **51240 Osmaniye** | **49** | **0** | **1** | 53 | 18 | 8 | **18** |
| 52221 Denizli | 37 | 0 | 0 | 32 | 37 | 21 | 1 |
| 51503 Adana | 17 | 0 | 0 | 25 | 15 | 4 | **51** |

**LOFO results** (default models; in brackets the number of fires on which the extended set is better):

| Model | Base set | + forest type and classes |
|---|---|---|
| LR \| A | 0.076 / 0.080 / 0.088 | **0.065 / 0.077 / 0.086** (13 / 9 / 11) |
| XGB \| A | 0.078 / 0.084 / 0.089 | **0.067 / 0.077 / 0.085** (10 / 12 / 10) |
| LR \| B | 0.052 / 0.075 / 0.064 | 0.052 / 0.076 / 0.064 (8 / 7 / 8) |
| XGB \| B | 0.054 / 0.066 / 0.059 | 0.054 / 0.066 / 0.059 (4 / 7 / 8) |

- **51240:** The mean May 2024 error of XGB | B changes from +0.130 to +0.131, i.e. it is not fixed.

**Interpretation:**
1. **The result is the same as with WorldCover.** Forest and land-cover classes clearly improve the model without embeddings (May 2022: 0.078 → 0.067) but add nothing to the model with embeddings: the embeddings already carry this information.
2. **This global map cannot test the oak and maquis hypothesis.** None of the 15 fires shows any broadleaf forest (0 %). In this map the Mediterranean mix of red pine, oak and maquis is classified either as needleleaf forest or as shrubs. For 51240 the only visible difference is "less needleleaf, more cropland" (49 % and 18 %).
3. **The fast-greening eastern fires have a high cropland share:** 51 % in 51503, 18 % in 51240, 12 % in 51519. This confirms the WorldCover finding but does not explain the model error on 51240.

**Conclusion:** The 100 m global map is not sufficient for the forest-type question. A map made for the Mediterranean is needed:
- CORINE: classes 311 broadleaf forest and 323 sclerophyllous vegetation (maquis).
- Or the stand maps of the General Directorate of Forestry (OGM).

Files:
- `tables/forest_type_cells.csv`
- `tables/forest_type_lofo_per_fire.csv`
- Code: `code/forest_type.py`, `code/extra_features_lofo.py`

---

## 4. Not done yet

### 4.1 CORINE Land Cover 2018
- The Copernicus 100 m map was tested (section 3b) but cannot separate broadleaf forest and maquis.
- CORINE separates these classes and also covers Türkiye, but downloading it from land.copernicus.eu needs a Copernicus account and an API key.
- With the CORINE 2018 raster (100 m), the same test can be run directly with `extra_features_lofo.py`.

### 4.2 More fire seasons
New fires need the whole data pipeline of the project (notebooks 01–03b) to be run again:
- EFFIS perimeters
- Sentinel-2
- ERA5-Land
- AlphaEarth embeddings
- May targets

The project runs these steps with Google Earth Engine (GEE). The plan is to run notebooks 01–03b with GEE for fires of other years; the project already supports a 2018–2021 candidate pool.

**Constraint on the May targets:** The +4 y target needs May data four years later. For fires from 2022 onwards the "+4y" target lies after 2026 or does not exist yet, so new seasons can only be fires of 2018–2020 (or use the short horizons only).

---

## 5. Files

| Folder | Content |
|---|---|
| `code/` | `ns_common.py` (shared loading and LOFO), `fire_specific_recovery.py`, `uncertainty_conformal.py`, `hansen.py`, `hansen_lofo.py`, `forest_type.py`, `extra_features_lofo.py`, `summarise.py` |
| `tables/` | All result CSV files |

**Running the code:** The scripts read `data_analysis/` of this repository by default (another location can be given with the `DATA_ANALYSIS` environment variable). For example:

```bash
python3 next_steps/code/fire_specific_recovery.py next_steps/code next_steps/tables
```

`hansen.py` and `forest_type.py` take the path of `data/metadata` as first argument.

**Limits:** All tests were made after the main results. None of them was used for model selection. They hold for the 15 fires and are exploratory.
