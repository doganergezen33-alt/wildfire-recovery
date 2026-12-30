"""Shared model definitions and nested cross-validation for notebooks 08-14.

Notebooks 08-14 compare several model families (Dummy, LinearRegression,
RandomForest, XGBoost) on several feature sets with the same validation
protocol. That protocol is written once here, so every notebook applies
exactly the same rules:

* Partitions come from columns of the dataset (``lofo_fold``, ``spatial_fold``,
  ``spatial_fold_<km>km``), created in notebook 04.
* Every scaler, PCA and model is fitted inside a scikit-learn ``Pipeline`` on
  the training rows of the current fold only.
* Hyper-parameters (and the number of PCA components) are chosen by *inner*
  cross-validation inside the outer training set: the remaining fires for
  LOFO, the remaining spatial folds for spatial-block CV. The outer test fold
  is only used to score the final model of that fold.

The scientific reasoning, the results and their interpretation stay in the
notebooks.
"""

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from common import BLOCK_KM, BLOCK_SIZES_KM, SPATIAL_SCHEME, EMBEDDING_COLUMNS, RECOVERY_F1, RECOVERY_FITTED, FIRE_LABELS, FIRE_ORDER, OUTPUTS, TARGETS, regression_metrics

SEED = 42

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
SHUFFLED_GLOBAL = [f"S{i:02d}" for i in range(64)]       # embeddings permuted across all cells
SHUFFLED_WITHIN_FIRE = [f"W{i:02d}" for i in range(64)]  # embeddings permuted inside each fire


def load_modeling_data():
    """Modelling sample of notebook 06 plus two shuffled copies of the embeddings (ablation controls).

    The shuffled copies permute whole embedding vectors between cells with a fixed seed. They use no
    target information. Global shuffling destroys every link between a cell and its embedding.
    Shuffling within a fire keeps each fire's embedding distribution, so it keeps the fire-level
    (regional) information but destroys the cell-level information.
    """
    data = pd.read_csv(OUTPUTS / "06_feature_selection/dataset_with_embeddings.csv", dtype={"cell_id": str})
    with open(OUTPUTS / "06_feature_selection/selected_features.json") as f:
        selected = json.load(f)
    rng = np.random.default_rng(SEED)
    embeddings = data[EMBEDDING_COLUMNS].to_numpy()
    shuffled = embeddings[rng.permutation(len(data))]
    within = np.empty_like(embeddings)
    for _, index in data.groupby("fire_id").indices.items():
        within[index] = embeddings[rng.permutation(index)]
    controls = pd.concat([pd.DataFrame(shuffled, columns=SHUFFLED_GLOBAL, index=data.index),
                          pd.DataFrame(within, columns=SHUFFLED_WITHIN_FIRE, index=data.index)], axis=1)
    return pd.concat([data, controls], axis=1), selected


# ----------------------------------------------------------------------------
# Recovery-fraction baseline (notebook 07)
# ----------------------------------------------------------------------------
RECOVERY_COLUMNS = ["prefire_ndvi", "postfire_early_ndvi"]


class RecoveryFraction(BaseEstimator, RegressorMixin):
    """Naive recovery baseline: the cell regains a fixed fraction f of the NDVI it lost in the fire.

        predicted NDVI = post-fire NDVI + f * (pre-fire NDVI - post-fire NDVI)

    fit_fraction=True:  f is one number per training set, the least-squares solution on the training rows
                        (closed form: f = sum(lost * regained) / sum(lost^2)).
    fit_fraction=False: f = 1, i.e. every cell returns to its pre-fire NDVI (no parameter is learned).
    The pre-fire value is a summer composite while the targets are May composites, so the fitted f also
    absorbs the seasonal difference between July and May.
    """

    def __init__(self, fit_fraction=True):
        self.fit_fraction = fit_fraction

    def fit(self, X, y):
        pre, post = X[RECOVERY_COLUMNS[0]].to_numpy(float), X[RECOVERY_COLUMNS[1]].to_numpy(float)
        lost, regained = pre - post, np.asarray(y, float) - post
        self.fraction_ = float((lost * regained).sum() / (lost ** 2).sum()) if self.fit_fraction else 1.0
        self.n_train_ = len(X)
        return self

    def predict(self, X):
        pre, post = X[RECOVERY_COLUMNS[0]].to_numpy(float), X[RECOVERY_COLUMNS[1]].to_numpy(float)
        return post + self.fraction_ * (pre - post)


def feature_sets(selected):
    """Feature sets: original predictors, embedding columns, and whether the embeddings enter through PCA."""
    a = selected["experiments"]["A"]["features"]
    a_no_climate = selected["experiments"]["A_no_climate"]["features"]
    return {
        "A_no_climate": {"original": a_no_climate, "embeddings": [], "pca": False,
                         "description": "satellite + geometry predictors (no climate, no embeddings)"},
        "A": {"original": a, "embeddings": [], "pca": False, "description": "7 selected original predictors"},
        "B": {"original": a, "embeddings": EMBEDDING_COLUMNS, "pca": False, "description": "A + 64 embedding dimensions"},
        "C": {"original": a, "embeddings": EMBEDDING_COLUMNS, "pca": True, "description": "A + k embedding principal components"},
        "E": {"original": [], "embeddings": EMBEDDING_COLUMNS, "pca": False, "description": "64 embedding dimensions only"},
        "E_pca": {"original": [], "embeddings": EMBEDDING_COLUMNS, "pca": True, "description": "k embedding principal components only"},
        "B_no_climate": {"original": a_no_climate, "embeddings": EMBEDDING_COLUMNS, "pca": False,
                         "description": "A without climate + 64 embedding dimensions"},
        "B_shuffled": {"original": a, "embeddings": SHUFFLED_GLOBAL, "pca": False,
                       "description": "control: A + embeddings shuffled across all cells"},
        "B_shuffled_within_fire": {"original": a, "embeddings": SHUFFLED_WITHIN_FIRE, "pca": False,
                                   "description": "control: A + embeddings shuffled inside each fire"},
    }


def columns_of(feature_set_spec):
    return feature_set_spec["original"] + feature_set_spec["embeddings"]


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
# Default hyper-parameters (notebooks 08 and 09): common, conservative settings, not tuned on this data.
RF_DEFAULT = {"n_estimators": 300, "max_features": 0.33, "min_samples_leaf": 3}
XGB_DEFAULT = {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 1,
               "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0}

# Search spaces for the randomised search (notebook 10).
RF_SPACE = {"n_estimators": [300], "max_features": [0.1, 0.2, 0.33, 0.5, 0.8],
            "min_samples_leaf": [1, 2, 5, 10, 20], "max_depth": [None, 8, 16], "max_samples": [0.5, 0.8, None]}
XGB_SPACE = {"n_estimators": [150, 300, 600], "learning_rate": [0.02, 0.05, 0.1], "max_depth": [2, 3, 4, 6],
             "min_child_weight": [1, 5, 10], "subsample": [0.6, 0.8, 1.0], "colsample_bytree": [0.3, 0.6, 0.9],
             "reg_lambda": [1.0, 5.0, 20.0]}
N_SEARCH = 12                       # random configurations per model (identical for every feature set)
SEARCH_K = [5, 10, 20, 30]          # PCA components searched together with the hyper-parameters


def make_model(family, params, spec, n_components=None):
    """Pipeline: standardisation (and PCA for the embeddings if requested), then the estimator.

    Standardisation does not change tree models (it is monotonic), but it keeps one preprocessing path
    for all families and is required before PCA.
    """
    if family == "Dummy":
        return DummyRegressor(strategy="mean")
    parts = []
    if spec["original"]:
        parts.append(("original", StandardScaler(), spec["original"]))
    if spec["embeddings"]:
        if spec["pca"]:
            parts.append(("embedding_pca", Pipeline([("scale", StandardScaler()),
                                                     ("pca", PCA(n_components=n_components, svd_solver="full"))]),
                          spec["embeddings"]))
        else:
            parts.append(("embeddings", StandardScaler(), spec["embeddings"]))
    if family == "LR":
        estimator = LinearRegression()
    elif family == "RF":
        estimator = RandomForestRegressor(random_state=SEED, n_jobs=1, **params)
    elif family == "XGB":
        estimator = XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist", **params)
    else:
        raise ValueError(family)
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", estimator)])


def candidates(family, spec, mode, pca_grid=None):
    """Candidate configurations: list of {"candidate", "params", "n_components"}.

    mode "default": the default parameters (and, for PCA sets, every k of pca_grid).
    mode "tuned":   N_SEARCH random configurations from the search space, drawn with a fixed seed, so every
                    feature set gets the same configurations; for PCA sets k is drawn from SEARCH_K.
    """
    if family in ("Dummy", "LR") or mode == "default":
        base = [{"Dummy": {}, "LR": {}, "RF": RF_DEFAULT, "XGB": XGB_DEFAULT}[family]]
        ks = (pca_grid or [None]) if spec["pca"] else [None]
        configs = [(p, k) for p in base for k in ks]
    else:
        space = {"RF": RF_SPACE, "XGB": XGB_SPACE}[family]
        sampled = list(ParameterSampler(space, n_iter=N_SEARCH, random_state=SEED))
        ks = np.random.default_rng(SEED).choice(SEARCH_K, size=N_SEARCH) if spec["pca"] else [None] * N_SEARCH
        configs = [(p, None if k is None else int(k)) for p, k in zip(sampled, ks)]
    return [{"candidate": i, "params": p, "n_components": k} for i, (p, k) in enumerate(configs)]


# ----------------------------------------------------------------------------
# Nested cross-validation
# ----------------------------------------------------------------------------
SCHEME_NAMES = {"lofo_fold": "LOFO", "spatial_fold": SPATIAL_SCHEME,
                **{f"spatial_fold_{km}km": f"SpatialBlock_{km}km" for km in BLOCK_SIZES_KM}}


def _fit_and_score(family, spec, candidate, train, evaluate_sets, target):
    model = make_model(family, candidate["params"], spec, candidate["n_components"]).fit(train[columns_of(spec)], train[target])
    return [model.predict(frame[columns_of(spec)]) for frame in evaluate_sets]


def check_partition(train, test, fold_column):
    """Assertions that the outer test fold shares nothing with the training rows. Returns the checks run."""
    assert not set(train.index) & set(test.index), "train/test rows overlap"
    assert not set(train["fire_cell_id"]) & set(test["fire_cell_id"]), "a cell is in train and test"
    checks = ["train and test rows disjoint", "no cell in both train and test"]
    if fold_column == "lofo_fold":
        assert not set(train["fire_id"]) & set(test["fire_id"]), "LOFO: test fire in training"
        checks.append("LOFO: test fire absent from training")
    if fold_column == "spatial_fold":
        assert not set(train["spatial_block_id"]) & set(test["spatial_block_id"]), "block split between train and test"
        checks.append(f"spatial: no {BLOCK_KM} km block in train and test")
    return checks


MAX_INNER_FOLDS = 5  # inner CV: one group per fold up to 5 groups, otherwise groups dealt into 5 folds


def inner_groups(groups):
    """Map each training group (fire or spatial fold) to an inner-CV fold.

    Up to MAX_INNER_FOLDS groups each group is its own inner fold (inner leave-one-group-out, as with
    four fires). With more groups (e.g. 15 fires) whole groups are dealt in order into MAX_INNER_FOLDS
    folds, so a fire is never split between inner training and validation and the cost stays bounded.
    """
    ordered = sorted(pd.unique(groups))
    if len(ordered) <= MAX_INNER_FOLDS:
        return {g: g for g in ordered}
    return {g: i % MAX_INNER_FOLDS + 1 for i, g in enumerate(ordered)}


def nested_cv(data, family, feature_set, spec, candidate_list, fold_column="lofo_fold", config="default",
              targets=TARGETS, n_jobs=-1):
    """Outer CV over the groups of ``fold_column``; candidate chosen by inner CV over the remaining groups.

    Returns a dict of DataFrames:
      results    one row per target x outer fold x split (train / validation / test) with MAE, RMSE, R2
      predictions  out-of-fold test predictions
      search     mean inner-CV metrics of every candidate in every outer fold (selected flag)
      checks     leakage assertions that ran
    """
    scheme = SCHEME_NAMES[fold_column]
    needed = list(dict.fromkeys(["fire_id", "cell_id", "fire_cell_id", "spatial_block_id", fold_column]
                                + columns_of(spec) + list(targets)))
    frame = data[needed]
    checks, outer_splits, inner_jobs, inner_keys = [], {}, [], []

    for target in targets:
        rows = frame[frame[target].notna()]
        for outer in sorted(rows[fold_column].unique()):
            train, test = rows[rows[fold_column] != outer], rows[rows[fold_column] == outer]
            checks += check_partition(train, test, fold_column)
            outer_splits[(target, outer)] = (train, test)
            inner_fold = train[fold_column].map(inner_groups(train[fold_column]))
            for inner in sorted(inner_fold.unique()):
                inner_train, inner_valid = train[inner_fold != inner], train[inner_fold == inner]
                for cand in candidate_list:
                    inner_keys.append((target, outer, inner, cand["candidate"], inner_valid[target].to_numpy()))
                    inner_jobs.append(delayed(_fit_and_score)(family, spec, cand, inner_train, [inner_valid], target))

    inner_predictions = Parallel(n_jobs=n_jobs)(inner_jobs)
    inner_rows = [{"target": t, "outer_fold": o, "inner_fold": i, "candidate": c, **regression_metrics(y, p[0])}
                  for (t, o, i, c, y), p in zip(inner_keys, inner_predictions)]
    search = (pd.DataFrame(inner_rows).groupby(["target", "outer_fold", "candidate"])[["MAE", "RMSE", "R2"]]
              .mean().reset_index())
    search["rank"] = search.groupby(["target", "outer_fold"])["RMSE"].rank(method="first")
    search["selected"] = search["rank"] == 1
    by_id = {c["candidate"]: c for c in candidate_list}
    search["params"] = search["candidate"].map(lambda c: json.dumps(by_id[c]["params"]))
    search["n_components"] = search["candidate"].map(lambda c: by_id[c]["n_components"])

    chosen = search[search["selected"]].set_index(["target", "outer_fold"])
    final_jobs, final_keys = [], []
    for (target, outer), (train, test) in outer_splits.items():
        cand = by_id[int(chosen.loc[(target, outer), "candidate"])]
        final_keys.append((target, outer, cand))
        final_jobs.append(delayed(_fit_and_score)(family, spec, cand, train, [train, test], target))
    final_predictions = Parallel(n_jobs=n_jobs)(final_jobs)

    results, predictions = [], []
    for (target, outer, cand), (train_pred, test_pred) in zip(final_keys, final_predictions):
        train, test = outer_splits[(target, outer)]
        validation = chosen.loc[(target, outer), ["MAE", "RMSE", "R2"]].to_dict()
        test_fires = ", ".join(FIRE_LABELS[f] for f in FIRE_ORDER if f in set(test["fire_id"]))
        common = {"scheme": scheme, "target": target, "family": family, "feature_set": feature_set, "config": config,
                  "fold": outer, "test_fires": test_fires, "n_train": len(train), "candidate": cand["candidate"],
                  "n_components": cand["n_components"], "params": json.dumps(cand["params"])}
        results.append({**common, "split": "train", "n_evaluated": len(train), **regression_metrics(train[target], train_pred)})
        results.append({**common, "split": "validation", "n_evaluated": len(train), **validation})
        results.append({**common, "split": "test", "n_evaluated": len(test), **regression_metrics(test[target], test_pred)})
        predictions.append(pd.DataFrame({"scheme": scheme, "target": target, "family": family, "feature_set": feature_set,
                                         "config": config, "fold": outer, "fire_id": test["fire_id"].to_numpy(),
                                         "cell_id": test["cell_id"].to_numpy(), "observed": test[target].to_numpy(),
                                         "predicted": test_pred}))
    predictions = pd.concat(predictions, ignore_index=True)
    predictions["residual"] = predictions["observed"] - predictions["predicted"]
    assert not predictions.duplicated(["target", "fire_id", "cell_id"]).any(), "a cell was predicted twice"
    checks.append("each cell predicted exactly once per target")
    search.insert(0, "scheme", scheme)
    search.insert(1, "family", family)
    search.insert(2, "feature_set", feature_set)
    search.insert(3, "config", config)
    return {"results": pd.DataFrame(results), "predictions": predictions, "search": search,
            "checks": pd.Series(checks).value_counts().rename_axis("check").reset_index(name="times_passed")}


def run_many(data, sets, jobs, fold_column="lofo_fold", n_jobs=-1, verbose=True):
    """Run nested_cv for a list of (family, feature_set, config, candidate_list) and concatenate the outputs."""
    outputs = {"results": [], "predictions": [], "search": [], "checks": []}
    for family, feature_set, config, candidate_list in jobs:
        out = nested_cv(data, family, feature_set, sets[feature_set], candidate_list, fold_column, config, n_jobs=n_jobs)
        for key in outputs:
            outputs[key].append(out[key])
        if verbose:
            test = out["results"].query("split == 'test'").groupby("target")["RMSE"].mean()
            print(f"  {SCHEME_NAMES[fold_column]:17s} {family:5s} {feature_set:24s} {config:8s} "
                  f"{len(candidate_list):2d} candidates | test RMSE " + "  ".join(f"{v:.3f}" for v in test[list(TARGETS)]))
    combined = {key: pd.concat(value, ignore_index=True) for key, value in outputs.items()}
    combined["checks"] = combined["checks"].groupby("check")["times_passed"].sum().reset_index()
    return combined


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------
RECOVERY_LABELS = {"f_1": RECOVERY_F1, "fitted_f": RECOVERY_FITTED}


def model_label(family, feature_set, config=None):
    if family == "Recovery":
        return RECOVERY_LABELS[feature_set]
    label = "Dummy (mean)" if family == "Dummy" else f"{family} | {feature_set}"
    return label if config in (None, "default", "baseline") else f"{label} ({config})"


def summarise(results, predictions):
    """Mean and SD over folds for every split, plus pooled out-of-fold test metrics."""
    keys = ["scheme", "target", "family", "feature_set", "config"]
    fold_level = results.groupby(keys + ["split"], sort=False).agg(
        n_folds=("fold", "nunique"), MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), R2_mean=("R2", "mean"), R2_std=("R2", "std"),
    ).reset_index()
    pooled = [{**dict(zip(keys, k)), "split": "test", **{f"{m}_pooled": v for m, v in regression_metrics(g["observed"], g["predicted"]).items()}}
              for k, g in predictions.groupby(keys, sort=False)]
    return fold_level.merge(pd.DataFrame(pooled), on=keys + ["split"], how="left")


def load_baselines():
    """Dummy, recovery-fraction and LinearRegression results of notebook 07 in the column layout of this module."""
    folder = OUTPUTS / "07_baseline_estimation"
    results = pd.read_csv(folder / "baseline_results.csv")
    predictions = pd.read_csv(folder / "baseline_predictions.csv", dtype={"cell_id": str})
    recovery_sets = {RECOVERY_F1: "f_1", RECOVERY_FITTED: "fitted_f"}
    for frame in (results, predictions):
        is_recovery = frame["model"].isin(list(recovery_sets))
        frame["family"] = np.select([frame["model"].str.startswith("Dummy"), is_recovery], ["Dummy", "Recovery"], "LR")
        frame["feature_set"] = np.select([frame["family"] == "Dummy", is_recovery],
                                         ["none", frame["model"].map(recovery_sets)],
                                         frame["model"].str.replace("LR | ", "", regex=False))
        frame["config"] = "baseline"
    return results.drop(columns="model"), predictions.drop(columns="model")
