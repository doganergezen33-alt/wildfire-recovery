"""Next step (iv): a fire- or cell-specific recovery fraction instead of one common f.

Baseline (project):  pred = post + f * (pre - post), one f fitted on the training fires.
Variants tested here, all under LOFO with everything fitted on the 14 training fires:
  RF_common   one f (reproduces the project baseline)
  RF_fire     f of each training fire computed from its own cells; a ridge model maps fire-level means
              of the 8 basic predictors to f; the held-out fire gets the predicted f
  RF_cell_A   f varies by cell: f_i = w . [1, z_i] with z = standardised set-A predictors
              (least squares of regained ~ loss * [1, z], ridge penalty chosen by inner CV over fires)
  RF_cell_B   as RF_cell_A with the 64 embeddings added to z
The targets of the held-out fire are used only to score it.
"""
import sys, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, sys.argv[1]); import ns_common as C
OUT = sys.argv[2]
data, sets = C.load()
A = sets["A"]["original"]; E = sets["B"]["embeddings"]
ALPHAS = [0.01, 0.1, 1, 10, 100, 1000]

def ridge_noint(X, y, alpha):
    p = X.shape[1]; pen = np.eye(p) * alpha; pen[0, 0] = 0.0  # do not shrink the common part of f
    return np.linalg.solve(X.T @ X + pen, X.T @ y)

def design(df, cols, scaler):
    loss = (df.prefire_ndvi - df.postfire_early_ndvi).to_numpy()
    z = scaler.transform(df[cols]) if cols else np.zeros((len(df), 0))
    Z = np.column_stack([np.ones(len(df)), z])
    return Z * loss[:, None], loss

def fit_cell(train, target, cols, alpha):
    sc = StandardScaler().fit(train[cols]) if cols else None
    X, _ = design(train, cols, sc); r = (train[target] - train.postfire_early_ndvi).to_numpy()
    return sc, ridge_noint(X, r, alpha)

def pred_cell(df, cols, sc, w):
    X, _ = design(df, cols, sc); return df.postfire_early_ndvi.to_numpy() + X @ w

def own_f(df, target):
    l = (df.prefire_ndvi - df.postfire_early_ndvi).to_numpy(); r = (df[target] - df.postfire_early_ndvi).to_numpy()
    return float((l * r).sum() / (l * l).sum())

rows, preds, chosen = [], [], []
for target in C.TARGETS:
    d = data.dropna(subset=[target])
    for fold, tr, te in C.lofo_folds(d):
        fire = te.fire_id.iloc[0]; y = te[target].to_numpy()
        out = {}
        # common f
        sc0, w0 = fit_cell(tr, target, [], 0.0); out["RF_common"] = pred_cell(te, [], sc0, w0); f_common = w0[0]
        # cell-specific f (A and B), penalty chosen by inner CV over whole training fires
        inner = C.inner_folds(tr)
        for name, cols in [("RF_cell_A", A), ("RF_cell_B", A + E)]:
            scores = {}
            for a in ALPHAS:
                err = []
                for k in sorted(inner.unique()):
                    itr, iva = tr[inner != k], tr[inner == k]
                    sc, w = fit_cell(itr, target, cols, a); err.append(C.rmse(iva[target], pred_cell(iva, cols, sc, w)))
                scores[a] = np.mean(err)
            a = min(scores, key=scores.get); chosen.append({"target": target, "fold": fold, "variant": name, "alpha": a})
            sc, w = fit_cell(tr, target, cols, a); out[name] = pred_cell(te, cols, sc, w)
        # fire-level f from fire-level means (14 training points), ridge alpha by inner leave-one-fire-out
        g = tr.groupby("fire_id"); F = g[A].mean(); fy = g.apply(lambda x: own_f(x, target))
        best = None
        for a in ALPHAS:
            err = []
            for f_out in F.index:
                Ftr, ytr = F.drop(f_out), fy.drop(f_out)
                sc = StandardScaler().fit(Ftr); X = np.column_stack([np.ones(len(Ftr)), sc.transform(Ftr)])
                w = ridge_noint(X, ytr.to_numpy(), a)
                fhat = np.r_[1, sc.transform(F.loc[[f_out]])[0]] @ w
                cells = tr[tr.fire_id == f_out]
                err.append(C.rmse(cells[target], cells.postfire_early_ndvi + fhat * (cells.prefire_ndvi - cells.postfire_early_ndvi)))
            if best is None or np.mean(err) < best[0]: best = (np.mean(err), a)
        a = best[1]; chosen.append({"target": target, "fold": fold, "variant": "RF_fire", "alpha": a})
        sc = StandardScaler().fit(F); X = np.column_stack([np.ones(len(F)), sc.transform(F)]); w = ridge_noint(X, fy.to_numpy(), a)
        f_hat = float(np.r_[1, sc.transform(te[A].mean().to_frame().T)[0]] @ w)
        out["RF_fire"] = te.postfire_early_ndvi.to_numpy() + f_hat * (te.prefire_ndvi - te.postfire_early_ndvi).to_numpy()
        for name, p in out.items():
            rows.append({"target": target, "fold": fold, "fire_id": fire, "variant": name, "n": len(te),
                         "RMSE": C.rmse(y, p), "mean_residual": float(np.mean(y - p)),
                         "f_common": f_common, "f_fire_pred": f_hat if name == "RF_fire" else np.nan,
                         "f_fire_true": own_f(te, target)})
            preds.append(pd.DataFrame({"target": target, "fire_id": fire, "cell_id": te.cell_id.values,
                                       "variant": name, "observed": y, "predicted": p}))
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/fire_specific_recovery_per_fire.csv", index=False)
pd.concat(preds).to_csv(f"{OUT}/fire_specific_recovery_predictions.csv", index=False)
pd.DataFrame(chosen).to_csv(f"{OUT}/fire_specific_recovery_chosen_alpha.csv", index=False)
summ = res.groupby(["variant", "target"]).RMSE.mean().unstack()[C.TARGETS].round(4)
print(summ.to_string())
