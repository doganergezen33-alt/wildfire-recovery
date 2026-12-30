"""Next step (i), part available now: does pre-fire forest information from Hansen GFC (tree cover 2000,
forest loss 2001-2020) improve the models? Same LOFO folds, default models, nothing fitted on the test fire.
Loss in 2021 (the fire itself) and later is not used."""
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, sys.argv[1]); import ns_common as C
OUT = sys.argv[2]; HANSEN = sys.argv[3]
data, sets = C.load()
h = pd.read_csv(HANSEN, dtype={"cell_id": str})[["fire_id", "cell_id", "treecover2000", "loss_2001_2020"]]
n0 = len(data); data = data.merge(h, on=["fire_id", "cell_id"], how="left"); assert len(data) == n0
HCOLS = ["treecover2000", "loss_2001_2020"]
print("modelling cells without Hansen value:", int(data[HCOLS].isna().any(axis=1).sum()))
A, E = sets["A"]["original"], sets["B"]["embeddings"]
SETS = {"A": (A, []), "A+H": (A + HCOLS, []), "B": (A, E), "B+H": (A + HCOLS, E)}
def run(family, name, target, fold):
    orig, emb = SETS[name]; spec = {"original": orig, "embeddings": emb, "pca": False}
    d = data.dropna(subset=[target]); tr, te = d[d.lofo_fold != fold], d[d.lofo_fold == fold]
    params = C.M.XGB_DEFAULT if family == "XGB" else (C.M.RF_DEFAULT if family == "RF" else {})
    trf = tr.copy(); tef = te.copy()
    for c in HCOLS:  # fill the few missing values with the training median (no test information)
        med = tr[c].median(); trf[c] = trf[c].fillna(med); tef[c] = tef[c].fillna(med)
    m = C.M.make_model(family, params, spec); m.fit(trf[orig + emb], trf[target]); p = m.predict(tef[orig + emb])
    y = te[target].to_numpy()
    return {"family": family, "set": name, "target": target, "fold": fold, "fire_id": te.fire_id.iloc[0],
            "RMSE": C.rmse(y, p), "mean_residual": float(np.mean(y - p))}
jobs = [(f, s, t, k) for f in ["LR", "XGB"] for s in SETS for t in C.TARGETS for k in sorted(data.lofo_fold.unique())]
res = pd.DataFrame(Parallel(n_jobs=-1)(delayed(run)(*j) for j in jobs))
res.to_csv(f"{OUT}/hansen_lofo_per_fire.csv", index=False)
print(res.groupby(["family", "set", "target"]).RMSE.mean().unstack()[C.TARGETS].round(4).to_string())
