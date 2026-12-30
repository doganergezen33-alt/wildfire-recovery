# Superseded analysis notebooks (kept for reference, not used)

These notebooks and outputs come from an earlier analysis stage of the project. They were moved here unchanged when `data_analysis/04_dataset_preparation.ipynb` to `07_baseline_estimation.ipynb` replaced them. They are **not used** by the current pipeline, and nothing in `data_analysis/` reads from this folder.

| Archived item | Original location | Why it was superseded |
|---|---|---|
| `04_dataset_preparation.ipynb` (+ checkpoint) | repository root | It wrote `master_dataset.csv` into `data/processed/modeling/`, but `data/` must stay read-only after notebooks 01-03b. It also did not record partitions, exclusions or column roles. Replaced by `data_analysis/04_dataset_preparation.ipynb`, which writes only to `data_analysis/outputs/`. |
| `correlation/05_eda_correlation_pca.ipynb`, `key findings.TXT` | `correlation/` | Pooled correlations only (no per-fire analysis); no fold-aware treatment. Replaced by `data_analysis/05_exploratory_data_analysis.ipynb`. |
| `earth_embeddings_correlation/06_embedding_analysis.ipynb`, `key takeaways.TXT` | `earth_embeddings_correlation/` | Descriptive statistics of the embeddings; now part of `data_analysis/06_feature_selection.ipynb` (section B). |
| `pca_analysis/07_pca_analysis.ipynb`, `outputs/pca_20_model.pkl`, `outputs/pca_20_scores.csv` | `pca_analysis/` | **Leakage:** the scaler and PCA were fitted on the embeddings of **all 743 cells of all four fires**, so every LOFO test fire influenced the components. The saved scores cannot be used for validation. PCA is now refitted inside each training fold (06, section C; 07, experiment C). |
| `model_preparation/08_model_preparation.ipynb` and its `outputs/` | `model_preparation/` | Problems listed below the table. |

**Problems in `model_preparation/08_model_preparation.ipynb`:**

1. It **redefined the targets** as recovery differences (`ndvi_recovery_2y` = May +2y − May 0, `ndvi_recovery_4y` = May +4y − May 0), while the project targets are NDVI levels at May 0, +2y and +4y.
2. It stored the LOFO folds as **positional row indices** (`train_idx`, `test_idx`) of its own 741-row table, so any change in row filtering or order silently breaks them.
3. It copied the **leaky `pca_20_scores.csv`** into its outputs as a model input.
4. Its modelling table kept the 41 cells without climate data, without a documented rule for them.

The replacement stores partitions as columns (`lofo_fold`, `spatial_fold`) in `data_analysis/outputs/06_feature_selection/dataset_*_embeddings.csv`.

The original folder names and file contents were preserved, including the `.TXT` notes written during that stage.
