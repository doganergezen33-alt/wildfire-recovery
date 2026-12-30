"""Shared helpers for the next-step analyses. Reads the project outputs read-only; writes only to OUT."""
import os, sys
import numpy as np, pandas as pd
DA = os.environ.get("DATA_ANALYSIS", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "data_analysis"))
sys.path.insert(0, DA)
_cwd = os.getcwd(); os.chdir(DA)
import modeling as M  # noqa: E402
os.chdir(_cwd)
TARGETS = ["target_ndvi_may_0", "target_ndvi_may_plus_2y", "target_ndvi_may_plus_4y"]
H = {"target_ndvi_may_0": "May 2022", "target_ndvi_may_plus_2y": "May 2024", "target_ndvi_may_plus_4y": "May 2026"}
SEED = 42

def load():
    os.chdir(DA)
    data, selected = M.load_modeling_data()
    os.chdir(_cwd)
    sets = M.feature_sets(selected)
    return data, sets

def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))

def lofo_folds(data):
    for fold in sorted(data["lofo_fold"].unique()):
        tr = data[data["lofo_fold"] != fold]; te = data[data["lofo_fold"] == fold]
        assert set(tr["fire_id"]).isdisjoint(set(te["fire_id"])) and te["fire_id"].nunique() == 1
        yield fold, tr, te

def inner_folds(train):
    """Whole training fires dealt into 5 inner folds, as in modeling.inner_groups."""
    m = M.inner_groups(train["lofo_fold"]); return train["lofo_fold"].map(m)
