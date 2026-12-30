"""Shared paths, constants, plot style and small helpers for notebooks 04-14.

The data_analysis notebooks import this module so that file locations,
target names, fire colours and the evaluation metrics are defined only once.
Keep it small: anything that is part of the scientific reasoning belongs in
the notebooks themselves, where it is visible and documented.

Nothing in this module writes to the project's ``data/`` directory.
``save_csv`` and ``save_figure`` refuse to do so.
"""

import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def find_project_root(start=None):
    """Walk up from ``start`` until the folder that holds wildfire_project.py.

    This is the same rule the preprocessing notebook (03) uses, so every
    notebook resolves the same project root wherever Jupyter was started.
    """
    start = Path(start or Path.cwd()).resolve()
    for folder in (start, *start.parents):
        if (folder / "wildfire_project.py").is_file():
            return folder
    raise FileNotFoundError("Could not find the project root (wildfire_project.py).")


ROOT = find_project_root()
# Read-only: produced by notebooks 01-03 and 03b. WILDFIRE_DATA can point to another data folder.
DATA = Path(os.environ.get("WILDFIRE_DATA", ROOT / "data"))
ANALYSIS = ROOT / "data_analysis"
OUTPUTS = ANALYSIS / "outputs"
FIGURES = ANALYSIS / "figures"

# Composite identifier of one observation: a 1 km analysis cell inside one fire.
KEYS = ["fire_id", "cell_id"]

# Prediction targets: mean NDVI of the cell in three May windows (see notebook 04).
TARGETS = ["target_ndvi_may_0", "target_ndvi_may_plus_2y", "target_ndvi_may_plus_4y"]
TARGET_LABELS = {
    "target_ndvi_may_0": "May 0 (May 2022)",
    "target_ndvi_may_plus_2y": "May +2y (May 2024)",
    "target_ndvi_may_plus_4y": "May +4y (May 2026)",
}
TARGET_SHORT = {
    "target_ndvi_may_0": "May 0",
    "target_ndvi_may_plus_2y": "May +2y",
    "target_ndvi_may_plus_4y": "May +4y",
}

# AlphaEarth annual embedding bands (64 dimensions, year before the fire).
EMBEDDING_COLUMNS = [f"A{i:02d}" for i in range(64)]



def chosen_block_km():
    """Block size (km) of the secondary spatial CV, as chosen in notebook 04 (None before notebook 04 has run)."""
    path = OUTPUTS / "04_dataset_preparation" / "cv_partitions.csv"
    if not path.exists():
        return None
    cv = pd.read_csv(path)
    for column in cv.columns:
        match = re.fullmatch(r"spatial_fold_(\d+)km", column)
        if match and (cv[column] == cv["spatial_fold"]).all():
            return int(match.group(1))
    return None


def discover_fires():
    """Every fire folder in data/processed/tables that holds both handoff tables of notebook 03
    (e.g. mugla_2021_<EFFIS id>, turkey_2021_<EFFIS id>), sorted by name."""
    folder = DATA / "processed/tables"
    fires = sorted(p.name for p in folder.iterdir()
                   if (p / "predictors.csv").is_file() and (p / "may_targets.csv").is_file())
    if not fires:
        raise FileNotFoundError(f"No fire tables found in {folder}")
    return fires


# Fires in the fixed order used for the Leave-One-Fire-Out folds (fold 1 = first fire).
FIRE_ORDER = discover_fires()
FIRE_LABELS = {fire: fire.split("_")[-1] for fire in FIRE_ORDER}
N_FIRES = len(FIRE_ORDER)
BLOCK_KM = chosen_block_km()
SPATIAL_SCHEME = f"SpatialBlock_{BLOCK_KM}km"
BLOCK_SIZES_KM = sorted({1, 2, BLOCK_KM or 5, 10})

# ----------------------------------------------------------------------------
# Plot style. Colours are a validated categorical palette (colour-blind checked);
# each fire keeps the same colour in every figure. Scatter plots with all four
# fires also use a marker shape per fire, so identity never relies on colour alone.
# ----------------------------------------------------------------------------
# With more than five fires each fire gets a unique (colour, marker) pair: five hues x five markers.
_FIRE_HUES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
_FIRE_SHAPES = ["o", "s", "^", "D", "v"]
FIRE_COLORS = {f: _FIRE_HUES[i % 5] for i, f in enumerate(FIRE_ORDER)}
FIRE_MARKERS = {f: _FIRE_SHAPES[(i + i // 5) % 5] for i, f in enumerate(FIRE_ORDER)}

# Target horizons are ordered in time, so they use one hue from light to dark.
TARGET_COLORS = dict(zip(TARGETS, ["#84b9f3", "#2370cd", "#0e3d7e"]))

# Baseline configurations (notebook 07). The Dummy reference is neutral grey; the
# satellite-only sensitivity variant of Experiment A is a lighter step of A's purple.
# The four hues pass the all-pairs colour-vision and normal-vision checks.
# The two recovery-fraction baselines (added after the progress-report feedback) use two steps of one
# brown hue: "f = 1" (no parameter) is the lighter step, "fitted f" the darker one.
RECOVERY_F1 = "Pre-fire level (f = 1)"
RECOVERY_FITTED = "Recovery fraction (fitted f)"
MODEL_ORDER = ["Dummy (mean)", RECOVERY_F1, RECOVERY_FITTED, "LR | A_no_climate", "LR | A", "LR | B", "LR | C"]
MODEL_COLORS = {
    "Dummy (mean)": "#8c8c8c",
    RECOVERY_F1: "#d4b06a",
    RECOVERY_FITTED: "#8a5a14",
    "LR | A_no_climate": "#9a86f0",
    "LR | A": "#6a4ce2",
    "LR | B": "#008a17",
    "LR | C": "#ee7fac",
}

# Model families (notebooks 08-14). Validated as an all-pairs categorical set (+ grey for the Dummy);
# figures also use one marker per family, so identity never relies on colour alone.
FAMILY_ORDER = ["Dummy", "Recovery", "LR", "RF", "XGB"]
FAMILY_LABELS = {"Dummy": "Dummy (mean)", "Recovery": "Recovery fraction", "LR": "LinearRegression", "RF": "Random Forest", "XGB": "XGBoost"}
FAMILY_COLORS = {"Dummy": "#8c8c8c", "Recovery": "#8a5a14", "LR": "#6a4ce2", "RF": "#00a087", "XGB": "#e0681f"}
FAMILY_MARKERS = {"Dummy": "X", "Recovery": "P", "LR": "o", "RF": "s", "XGB": "^"}

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Diverging map (blue = negative, grey = 0, red = positive) and a one-hue sequential map.
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b8282a"]
)
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "blue_sequential", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)


def apply_plot_style():
    """Thin marks, hairline grid, recessive axes and readable default sizes."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "font.size": 9.5,
    })


def _check_not_in_data(path):
    """Stop immediately if a notebook tries to write inside data/ (read-only stage outputs)."""
    path = Path(path).resolve()
    if path.is_relative_to(DATA.resolve()):
        raise PermissionError(f"Refusing to write into the read-only data folder: {path}")
    return path


def stage_dirs(stage):
    """Return (output_dir, figure_dir) for one notebook stage and create them."""
    out_dir = _check_not_in_data(OUTPUTS / stage)
    fig_dir = _check_not_in_data(FIGURES / stage)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    return out_dir, fig_dir


def save_csv(frame, path, index=False):
    """Write a CSV outside data/ and report its size."""
    path = _check_not_in_data(path)
    frame.to_csv(path, index=index)
    print(f"Saved {path.relative_to(ROOT)}  ({len(frame)} rows x {frame.shape[1]} columns)")


def save_figure(fig, path):
    """Save a figure as PNG outside data/."""
    path = _check_not_in_data(path)
    fig.savefig(path)
    print(f"Saved {path.relative_to(ROOT)}")


def regression_metrics(y_true, y_pred):
    """MAE, RMSE and R2 for one set of predictions (R2 relative to the mean of y_true)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan,
    }


def cell_centre_coordinates(cell_ids):
    """Cell centre (x, y) in metres from cell_id = '<EPSG>_<xmin>_<ymin>' of a 1 km cell.

    Notebook 04 verifies this convention against analysis_cells.geojson.
    """
    parts = pd.Series(cell_ids).str.split("_", expand=True).astype(int)
    return parts[1].to_numpy() + 500, parts[2].to_numpy() + 500


def fire_grid(n_panels=None, ncols=5, panel_size=(3.0, 3.0), **kwargs):
    """Figure with one small panel per fire (unused panels hidden). Returns fig and a flat axes list."""
    n = n_panels or N_FIRES
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             squeeze=False, **kwargs)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, list(axes[:n])


def load_embeddings():
    """AlphaEarth embeddings of every fire, one row per (effis_id, cell_id).

    Reads every CSV in data/processed/earth_embeddings (e.g. all_embeddings.csv of 03b or a combined
    Earth Engine export) and every <EFFIS id>/embeddings.csv. ``fire_id`` may be the EFFIS id
    (03b) or the fire name (turkey_2021_<id>); both are reduced to the EFFIS id. Extra export
    columns (system:index, .geo) are dropped. The same cell in two files must have the same values.
    """
    folder = DATA / "processed/earth_embeddings"
    paths = sorted(folder.glob("*.csv")) + sorted(folder.glob("*/embeddings.csv"))
    frames = []
    for path in paths:
        frame = pd.read_csv(path, dtype={"cell_id": str, "fire_id": str})
        if not {"fire_id", "cell_id", *EMBEDDING_COLUMNS}.issubset(frame.columns):
            continue
        optional = [c for c in ["embedding_year", "coverage", "valid_pixels", "total_pixels"] if c in frame]
        frame = frame[["fire_id", "cell_id", *EMBEDDING_COLUMNS, *optional]].copy()
        frame.insert(0, "effis_id", frame.pop("fire_id").str.split("_").str[-1].astype(int))
        frame["source_file"] = str(path.relative_to(DATA))
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No embedding table in {folder}")
    allrows = pd.concat(frames, ignore_index=True)
    keys = ["effis_id", "cell_id"]
    distinct = allrows.drop(columns="source_file").round(9).drop_duplicates()
    conflicts = distinct[distinct.duplicated(keys, keep=False)]
    if len(conflicts):
        raise ValueError(f"Different embedding values for the same cell in two files: {conflicts[keys].head().values.tolist()}")
    allrows = allrows.drop_duplicates(keys).reset_index(drop=True)
    for column in ["embedding_year", "coverage", "valid_pixels", "total_pixels"]:
        if column not in allrows:
            allrows[column] = np.nan  # not recorded in a plain Earth Engine export
    return allrows
