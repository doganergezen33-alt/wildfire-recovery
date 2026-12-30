# What do the Earth embedding columns (A00–A63) represent?

**Doğan Ergezen, Samet Köse** · 17 December 2026 · continuation of `FOLLOW_UP_ANALYSES.md`

## Short answer

- **There is no official definition.** According to Google's documentation, individual columns have no independent physical meaning. Each column is one axis of a 64-dimensional "fingerprint" space, and the columns should be used together.
- **Relations can be read from the data.** In our 2,007 cells most columns are strongly related to a known property:

  | Theme | Number of columns |
  |---|---|
  | Terrain | 30 |
  | Vegetation | 13 |
  | Climate / region | 6 |
  | Unclear (\|ρ\| < 0.5 with every variable) | 15 |

- **The 64 columns together** carry slope, elevation and aspect almost completely (R² 0.97–0.98). They also carry pre-fire NDVI/NBR (0.91–0.93) and the tree and cropland share (0.79 / 0.72) to a large extent. They carry seasonal climate (0.42–0.43) and the bare-ground share (0.36) only weakly.
- **The columns the model uses most:**
  - A42 and A61 relate to elevation.
  - A15 and A24 are unclear, i.e. not strongly related to anything we measured.
  - A38 relates to tree share and NDVI.

These relations are **correlations, not definitions**, and they were derived from 15 Turkish fires only (section 7).

---

## 1. Official information

- **Data set:** `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, the AlphaEarth Foundations model of Google DeepMind. The catalogue gives the version that produced the embeddings as v2.1, which differs partly from the version in the paper.
- **Structure:** 64 bands (A00–A63), 10 m resolution, annual. Every pixel is a 64-dimensional unit-length vector, i.e. a point on a 64-dimensional sphere. The catalogue states that values lie between −1 and 1.
- **Use:** The documentation states that single bands have no independent meaning and that the 64 bands should be used together.
- **What it was learned from:**
  - Certain: Sentinel-2, Landsat 8/9 and Sentinel-1.
  - Data such as ALOS PALSAR-2, GEDI, ERA5-Land, GRACE and Copernicus DEM were also used in training the model, but secondary sources disagree on whether they are inputs or learning targets; we could not confirm this from the full text of the paper.
- **In our project:**
  - The 2020 embeddings were used, i.e. the year before the fires.
  - The value of each cell is the mean of the valid 10 m pixels in the cell (notebooks 03b/06).
  - Because of the averaging, vector lengths are not exactly 1: 0.76–1.00, median 0.89. Column values range from −0.38 to 0.40.

## 2. Method

Three things were done:

1. **What do the 64 columns know together?** Every known variable was predicted from the 64 columns with ridge regression, evaluated with leave-one-fire-out. A high R² means that the information is inside the embeddings.
2. **What is each column related to?** The correlation of every column with 14 known variables:
   - **Pooled:** Spearman ρ, all cells together.
   - **Within fire:** Pearson r after removing each fire's mean. This removes regional effects such as "eastern fires are different".
   - The "theme" of a column is set by its strongest relation. If |ρ| < 0.5 for every variable, it is called "unclear".
3. **Which columns does the model use?** The importance share of each column from the SHAP values of notebook 13 (XGB | B and RF | B), averaged over the three horizons.

**Known variables:**
- From the project: pre-fire NDVI and NBR, temperature and rainfall of the 90 days before the fire.
- From Copernicus DEM: elevation, slope, northness.
- From ESA WorldCover 2020: tree, shrub, grassland, cropland and bare/rock share.
- From the cell centre: latitude and longitude.

## 3. What the 64 columns know together

| Variable | R² (leave-one-fire-out) |
|---|---|
| Slope | 0.98 |
| Elevation | 0.97 |
| Northness | 0.97 |
| Pre-fire NBR | 0.93 |
| Pre-fire NDVI | 0.91 |
| Tree share | 0.79 |
| Cropland share | 0.72 |
| Longitude | 0.68 |
| Latitude | 0.65 |
| Grassland share | 0.52 |
| Shrub share | 0.49 |
| Temperature (90 days before the fire) | 0.43 |
| Rainfall (90 days before the fire) | 0.42 |
| Bare/rock share | 0.36 |

**What this table explains:**
- **Adding land cover and terrain did not help the model with embeddings** (`FOLLOW_UP_ANALYSES.md`, section 5.3). Terrain and pre-fire greenness are already inside the embeddings.
- **The climate variables carry separate information.** The temperature and rainfall of a particular season are poorly represented in an annual embedding (R² 0.42–0.43). This agrees with the ablation of the project, where removing climate hurt.

## 4. The three strongest columns for each variable

Pooled ρ and within-fire r in brackets:

| Variable | Strongest columns |
|---|---|
| Elevation | A50 (+0.85; +0.74), A42 (−0.82; −0.78), A49 (−0.71; −0.67) |
| Slope | A05 (−0.76; −0.67), A27 (−0.74; −0.65), A51 (−0.71; −0.65) |
| Northness | A10 (−0.78; −0.82), A21 (+0.74; +0.83), A41 (+0.62; +0.67) |
| Pre-fire NDVI | A06 (−0.66; −0.67), A07 (+0.64; +0.70), A51 (−0.64; −0.66) |
| Pre-fire NBR | A06 (−0.71; −0.70), A51 (−0.67; −0.67), A07 (+0.64; +0.68) |
| Tree share | A51 (−0.75; −0.72), A06 (−0.72; −0.75), A53 (+0.68; +0.62) |
| Cropland share | A51 (+0.61; +0.43), A31 (−0.58; −0.36), A61 (−0.54; −0.27) |
| Shrub share | A13 (−0.54; −0.51), A53 (−0.53; −0.43), A21 (+0.53; +0.42) |
| Grassland share | A06 (+0.53; +0.58), A11 (−0.52; −0.53), A07 (−0.49; −0.60) |
| Bare/rock share | A51 (+0.49; +0.46), A61 (−0.44; −0.27), A33 (−0.42; −0.45) |
| Temperature (90 days) | A55 (−0.68; −0.49), A50 (−0.67; −0.44), A40 (+0.63; +0.39) |
| Rainfall (90 days) | A56 (−0.57; −0.34), A26 (−0.56; −0.24), A50 (+0.53; +0.35) |
| Longitude | A08 (−0.51; −0.23), A43 (−0.42; −0.20), A46 (+0.38; +0.12) |
| Latitude | A09 (+0.38; +0.10), A22 (+0.36; −0.01), A12 (+0.33; +0.26) |

**Highlights:**
- **Aspect:** A10 and A21 are very strong also within fires (|r| = 0.82–0.83). These columns carry most clearly whether a slope faces north or south.
- **Greenness and forest cover:** A06, A07 and A51 carry it together. A06 and A51 are negatively, A07 positively related.
- **Climate and location:** These relations weaken within fires. This is expected: temperature and location vary mostly from fire to fire, not much inside one fire.

## 5. The columns the model uses most

| Column | XGB \| B importance rank (share) | RF \| B importance rank (share) | Strongest relation | Second relation |
|---|---|---|---|---|
| A42 | 1 (3.6 %) | 1 (6.4 %) | elevation (−0.82) | temperature (+0.60) |
| A61 | 2 (3.5 %) | 2 (4.2 %) | elevation (+0.65) | cropland share (−0.54) |
| A15 | 3 (3.3 %) | 4 (3.1 %) | **unclear**: slope (−0.30) | longitude (−0.28) |
| A17 | 4 (2.7 %) | 10 (1.8 %) | **unclear**: slope (+0.41) | cropland share (−0.39) |
| A24 | 5 (2.7 %) | 6 (2.3 %) | **unclear**: northness (−0.46) | longitude (+0.37) |
| A38 | 6 (2.3 %) | 19 (1.1 %) | tree share (+0.63) | pre-fire NDVI (+0.61) |
| A08 | 7 (2.1 %) | 11 (1.8 %) | longitude (−0.51) | pre-fire NDVI (+0.43) |
| A20 | 8 (2.0 %) | 3 (3.2 %) | elevation (+0.54) | temperature (−0.40) |
| A06 | 9 (1.6 %) | 14 (1.2 %) | tree share (−0.72) | pre-fire NBR (−0.71) |
| A14 | 10 (1.6 %) | 5 (2.7 %) | **unclear**: pre-fire NDVI (+0.39) | grassland share (−0.32) |

**SHAP share by theme** (within the total importance of all variables, mean of the three horizons):

| Theme | XGB \| B | RF \| B |
|---|---|---|
| Terrain | 33 % | 32 % |
| Unclear | 18 % | 16 % |
| Vegetation | 11 % | 9 % |
| Climate / region | 7 % | 5 % |
| All embeddings | 69 % | 62 % |

The model relies most on the columns related to terrain, which agrees with elevation and aspect affecting recovery. About one sixth of the importance comes from columns we cannot name (A15, A17, A24, A14 …). They may carry information we did not measure, such as soil, moisture, stand structure or radar texture; we cannot confirm this.

## 6. All columns

ρ: pooled Spearman. r: within-fire Pearson. Importance rank 1–64, 1 = most important.

| Column | Theme | Strongest relation (ρ) | Within-fire r | Second relation (ρ) | XGB rank | RF rank |
|---|---|---|---|---|---|---|
| A00 | vegetation | tree share (+0.60) | +0.58 | elevation (+0.60) | 57 | 33 |
| A01 | terrain | elevation (+0.58) | +0.53 | slope (+0.47) | 20 | 7 |
| A02 | vegetation | tree share (−0.55) | −0.56 | NBR (−0.52) | 32 | 42 |
| A03 | climate / region | temperature (+0.52) | +0.38 | rainfall (−0.49) | 36 | 37 |
| A04 | unclear | rainfall (+0.40) | +0.15 | longitude (+0.26) | 59 | 56 |
| A05 | terrain | slope (−0.76) | −0.67 | temperature (+0.62) | 58 | 62 |
| A06 | vegetation | tree share (−0.72) | −0.75 | NBR (−0.71) | 9 | 14 |
| A07 | vegetation | NBR (+0.64) | +0.68 | NDVI (+0.64) | 64 | 43 |
| A08 | climate / region | longitude (−0.51) | −0.23 | NDVI (+0.43) | 7 | 11 |
| A09 | unclear | shrub share (−0.41) | −0.35 | latitude (+0.38) | 43 | 47 |
| A10 | terrain | northness (−0.78) | −0.82 | shrub share (−0.20) | 17 | 52 |
| A11 | vegetation | tree share (+0.60) | +0.62 | NBR (+0.59) | 34 | 20 |
| A12 | terrain | elevation (+0.64) | +0.51 | temperature (−0.51) | 11 | 13 |
| A13 | vegetation | tree share (+0.57) | +0.52 | shrub share (−0.54) | 26 | 16 |
| A14 | unclear | NDVI (+0.39) | +0.41 | grassland share (−0.32) | 10 | 5 |
| A15 | unclear | slope (−0.30) | −0.26 | longitude (−0.28) | 3 | 4 |
| A16 | terrain | northness (−0.56) | −0.63 | slope (+0.46) | 48 | 64 |
| A17 | unclear | slope (+0.41) | +0.34 | cropland share (−0.39) | 4 | 10 |
| A18 | terrain | elevation (+0.63) | +0.48 | tree share (+0.48) | 32 | 25 |
| A19 | unclear | elevation (−0.48) | −0.42 | rainfall (−0.45) | 51 | 56 |
| A20 | terrain | elevation (+0.54) | +0.56 | temperature (−0.40) | 8 | 3 |
| A21 | terrain | northness (+0.74) | +0.83 | shrub share (+0.53) | 37 | 61 |
| A22 | terrain | slope (−0.51) | −0.56 | latitude (+0.36) | 30 | 30 |
| A23 | vegetation | tree share (−0.60) | −0.67 | NBR (−0.44) | 38 | 35 |
| A24 | unclear | northness (−0.46) | −0.51 | longitude (+0.37) | 5 | 6 |
| A25 | terrain | slope (−0.51) | −0.46 | temperature (+0.48) | 35 | 45 |
| A26 | climate / region | rainfall (−0.56) | −0.24 | elevation (−0.54) | 15 | 25 |
| A27 | terrain | slope (−0.74) | −0.65 | temperature (+0.59) | 51 | 59 |
| A28 | terrain | slope (−0.69) | −0.70 | elevation (−0.52) | 41 | 39 |
| A29 | unclear | northness (−0.47) | −0.52 | slope (−0.18) | 24 | 36 |
| A30 | terrain | northness (+0.57) | +0.61 | tree share (−0.46) | 18 | 12 |
| A31 | terrain | elevation (+0.61) | +0.54 | cropland share (−0.58) | 14 | 9 |
| A32 | unclear | tree share (−0.49) | −0.51 | NBR (−0.49) | 40 | 31 |
| A33 | terrain | elevation (+0.51) | +0.48 | cropland share (−0.51) | 21 | 47 |
| A34 | terrain | elevation (+0.66) | +0.55 | tree share (+0.57) | 41 | 23 |
| A35 | unclear | temperature (+0.49) | +0.19 | elevation (−0.39) | 29 | 33 |
| A36 | unclear | elevation (−0.49) | −0.41 | shrub share (+0.42) | 27 | 24 |
| A37 | climate / region | temperature (−0.62) | −0.40 | slope (+0.56) | 61 | 63 |
| A38 | vegetation | tree share (+0.63) | +0.69 | NDVI (+0.61) | 6 | 19 |
| A39 | terrain | slope (−0.56) | −0.47 | elevation (−0.52) | 13 | 32 |
| A40 | terrain | slope (−0.69) | −0.64 | elevation (−0.68) | 15 | 17 |
| A41 | terrain | northness (+0.62) | +0.67 | cropland share (−0.36) | 23 | 52 |
| A42 | terrain | elevation (−0.82) | −0.78 | temperature (+0.60) | 1 | 1 |
| A43 | unclear | longitude (−0.42) | −0.20 | NDVI (+0.39) | 27 | 21 |
| A44 | terrain | elevation (−0.58) | −0.43 | tree share (−0.40) | 47 | 56 |
| A45 | terrain | slope (+0.60) | +0.51 | temperature (−0.50) | 53 | 60 |
| A46 | vegetation | NBR (−0.64) | −0.66 | tree share (−0.62) | 63 | 56 |
| A47 | terrain | slope (+0.67) | +0.65 | tree share (+0.33) | 56 | 49 |
| A48 | terrain | northness (−0.51) | −0.56 | elevation (−0.43) | 12 | 8 |
| A49 | terrain | elevation (−0.70) | −0.67 | rainfall (−0.46) | 55 | 28 |
| A50 | terrain | elevation (+0.85) | +0.74 | temperature (−0.67) | 48 | 38 |
| A51 | vegetation | tree share (−0.75) | −0.72 | slope (−0.71) | 61 | 46 |
| A52 | unclear | elevation (+0.44) | +0.42 | temperature (−0.34) | 44 | 18 |
| A53 | vegetation | tree share (+0.68) | +0.62 | northness (−0.57) | 60 | 41 |
| A54 | terrain | northness (−0.59) | −0.72 | shrub share (−0.46) | 44 | 49 |
| A55 | climate / region | temperature (−0.68) | −0.49 | slope (+0.57) | 31 | 27 |
| A56 | climate / region | rainfall (−0.57) | −0.34 | shrub share (+0.48) | 19 | 22 |
| A57 | vegetation | NBR (+0.58) | +0.62 | tree share (+0.53) | 39 | 40 |
| A58 | unclear | NBR (−0.44) | −0.34 | NDVI (−0.41) | 46 | 43 |
| A59 | terrain | elevation (−0.66) | −0.41 | temperature (+0.41) | 21 | 29 |
| A60 | vegetation | tree share (+0.51) | +0.56 | NBR (+0.48) | 24 | 14 |
| A61 | terrain | elevation (+0.65) | +0.62 | cropland share (−0.54) | 2 | 2 |
| A62 | unclear | northness (−0.47) | −0.48 | shrub share (−0.29) | 51 | 52 |
| A63 | terrain | northness (−0.59) | −0.61 | shrub share (−0.34) | 54 | 56 |

NDVI and NBR are pre-fire values. Temperature and rainfall are means of the 90 days before the fire. Equal importance shares repeat the same rank number.

## 7. How to read this

- **Correlation, not definition.** Saying "A42 = elevation" would be wrong. A42 is strongly related to elevation in these 15 fires, but also to temperature (+0.60). Elevation and temperature are themselves related (ρ = −0.69).
- **Columns carry mixed information.** Many columns relate to more than one property. For example A51: tree share −0.75, slope −0.71, NDVI −0.64, cropland share +0.61. The theme label shows only the strongest relation.
- **Only these data.** The results come from 2,007 cells and 15 Turkish fires. The same relations may not hold in other regions and years.
- **"Unclear" does not mean meaningless.** Those columns may carry information outside the 14 variables we measured.
- **Similar study:** A study with 26 environmental variables in the USA (arXiv 2602.10354) also reports that single dimensions match specific surface properties and that the 64 dimensions together carry temperature and elevation with very high accuracy (R² ≈ 0.97). Our results agree with this.

**How it can be written in a report:** "The AlphaEarth embedding columns have no official physical meaning. In this study the 64 columns together carry terrain (R² 0.97–0.98) and pre-fire vegetation (NDVI/NBR R² 0.91–0.93) to a large extent. The columns the model uses most are related to elevation. These relations are correlational and hold for the 15 fires only."

## Files

| File | Content |
|---|---|
| `tables/embedding_column_summary.csv` | theme of the 64 columns, their two strongest relations, within-fire r, SHAP share and rank |
| `tables/embedding_joint_r2.csv` | how much of each variable the 64 columns carry together (R²) |
| `tables/embedding_corr_pooled_spearman.csv` | 64 × 14 pooled Spearman correlations |
| `tables/embedding_corr_within_fire.csv` | 64 × 14 within-fire correlations |
| `code/embedding_meaning.py` | analysis code |

## Sources

- [Google Earth Engine catalogue: Satellite Embedding V1 Annual](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL)
- [Earth Engine tutorial: Introduction to the Satellite Embedding Dataset](https://developers.google.com/earth-engine/tutorials/community/satellite-embedding-01-introduction?hl=en)
- [Brown et al. (2025), AlphaEarth Foundations, arXiv 2507.22291](https://arxiv.org/abs/2507.22291)
- [Rahman (2026), Physically Interpretable AlphaEarth Foundation Model Embeddings, arXiv 2602.10354](https://arxiv.org/abs/2602.10354)
- [Google DeepMind blog: AlphaEarth Foundations](https://deepmind.google/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/)
