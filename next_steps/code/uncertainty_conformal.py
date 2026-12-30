"""Next step (iii): an uncertainty estimate for each cell (prediction intervals for XGB | B, default).

Fire-grouped conformal calibration, all inside the 14 training fires of each LOFO fold:
  1. Out-of-fire residuals of the training cells: an inner leave-one-fire-out over the 14 training fires,
     so every training residual comes from a model that never saw that cell's fire (like the real use).
  2. 'constant'  interval: prediction +/- the (1-alpha) quantile of |residual|.
  3. 'adaptive'  interval: prediction +/- q * sigma(x), where sigma(x) is a small XGBoost model of |residual|
     (cross-fitted over 5 inner folds of whole fires for the calibration cells), and q is the (1-alpha)
     quantile of |residual| / sigma on the training cells.
The held-out fire is used only to measure coverage (share of cells whose observed NDVI is inside the
interval) and width.
"""
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from xgboost import XGBRegressor
sys.path.insert(0, sys.argv[1]); import ns_common as C
OUT = sys.argv[2]
data, sets = C.load()
spec = sets["B"]; cols = C.M.columns_of(spec)
LEVELS = [0.8, 0.9]

def fit_predict(tr, te, target):
    m = C.M.make_model("XGB", C.M.XGB_DEFAULT, spec); m.fit(tr[cols], tr[target]); return m.predict(te[cols])

def sigma_model():
    return XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                        random_state=C.SEED, n_jobs=1, tree_method="hist")

def one_fold(target, fold):
    d = data.dropna(subset=[target]); tr = d[d.lofo_fold != fold]; te = d[d.lofo_fold == fold]
    assert set(tr.fire_id).isdisjoint(te.fire_id)
    res = pd.Series(np.nan, index=tr.index)
    for f in sorted(tr.lofo_fold.unique()):                       # inner leave-one-fire-out
        itr, iva = tr[tr.lofo_fold != f], tr[tr.lofo_fold == f]
        res.loc[iva.index] = iva[target].to_numpy() - fit_predict(itr, iva, target)
    a = res.abs().to_numpy()
    # cross-fitted sigma for calibration cells (5 inner folds of whole fires)
    inner = C.inner_folds(tr).to_numpy(); sig_cal = np.empty(len(tr))
    for k in np.unique(inner):
        s = sigma_model().fit(tr[cols][inner != k], a[inner != k]); sig_cal[inner == k] = s.predict(tr[cols][inner == k])
    floor = np.quantile(a, 0.05); sig_cal = np.maximum(sig_cal, floor)
    s_all = sigma_model().fit(tr[cols], a); sig_te = np.maximum(s_all.predict(te[cols]), floor)
    p = fit_predict(tr, te, target); y = te[target].to_numpy(); n = len(a)
    rows, cells = [], pd.DataFrame({"target": target, "fire_id": te.fire_id.values, "cell_id": te.cell_id.values,
                                     "observed": y, "predicted": p, "sigma": sig_te})
    for lev in LEVELS:
        qlev = min(1.0, np.ceil((n + 1) * lev) / n)
        q_c = np.quantile(a, qlev); q_a = np.quantile(a / sig_cal, qlev)
        for method, half in [("constant", np.full(len(y), q_c)), ("adaptive", q_a * sig_te)]:
            cov = np.abs(y - p) <= half
            rows.append({"target": target, "fold": fold, "fire_id": te.fire_id.iloc[0], "n": len(y), "level": lev,
                         "method": method, "coverage": cov.mean(), "mean_width": float(np.mean(2 * half))})
            cells[f"half_{method}_{int(lev*100)}"] = half
    return rows, cells

jobs = [(t, f) for t in C.TARGETS for f in sorted(data.lofo_fold.unique())]
out = Parallel(n_jobs=-1, verbose=0)(delayed(one_fold)(t, f) for t, f in jobs)
res = pd.DataFrame([r for rows, _ in out for r in rows]); cells = pd.concat([c for _, c in out])
res.to_csv(f"{OUT}/uncertainty_coverage_per_fire.csv", index=False)
cells.to_csv(f"{OUT}/uncertainty_intervals_per_cell.csv", index=False)
s = res.groupby(["level", "method", "target"]).agg(coverage_mean_over_fires=("coverage", "mean"),
                                                    coverage_min=("coverage", "min"), width=("mean_width", "mean")).round(3)
print(s.to_string())
