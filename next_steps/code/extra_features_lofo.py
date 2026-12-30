"""LOFO test of extra pre-fire cell features (same folds and default models as the project).
Usage: extra_features_lofo.py CODE_DIR OUT_CSV FEATURE_CSV col1,col2,...  (missing values: training median)."""
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, sys.argv[1]); import ns_common as C
OUT, FEAT, XCOLS = sys.argv[2], sys.argv[3], sys.argv[4].split(",")
data, sets = C.load()
x = pd.read_csv(FEAT, dtype={"cell_id": str})[["fire_id", "cell_id"] + XCOLS]
n0 = len(data); data = data.merge(x, on=["fire_id", "cell_id"], how="left"); assert len(data) == n0
print("modelling cells without value:", int(data[XCOLS].isna().any(axis=1).sum()))
A, E = sets["A"]["original"], sets["B"]["embeddings"]
SETS = {"A": (A, []), "A+X": (A + XCOLS, []), "B": (A, E), "B+X": (A + XCOLS, E)}
def run(family, name, target, fold):
    orig, emb = SETS[name]; spec = {"original": orig, "embeddings": emb, "pca": False}
    d = data.dropna(subset=[target]); tr, te = d[d.lofo_fold != fold].copy(), d[d.lofo_fold == fold].copy()
    for c in XCOLS:
        med = tr[c].median(); tr[c] = tr[c].fillna(med); te[c] = te[c].fillna(med)
    params = C.M.XGB_DEFAULT if family == "XGB" else {}
    m = C.M.make_model(family, params, spec); m.fit(tr[orig + emb], tr[target]); p = m.predict(te[orig + emb]); y = te[target].to_numpy()
    return {"family": family, "set": name, "target": target, "fold": fold, "fire_id": te.fire_id.iloc[0],
            "RMSE": C.rmse(y, p), "mean_residual": float(np.mean(y - p))}
jobs = [(f, s, t, k) for f in ["LR", "XGB"] for s in SETS for t in C.TARGETS for k in sorted(data.lofo_fold.unique())]
res = pd.DataFrame(Parallel(n_jobs=-1)(delayed(run)(*j) for j in jobs)); res.to_csv(OUT, index=False)
s = res.groupby(["family", "set", "target"]).RMSE.mean().unstack()[C.TARGETS].round(4); print(s.to_string())
for fam in ["LR", "XGB"]:
    for b, e in [("A", "A+X"), ("B", "B+X")]:
        w = [int((res[(res.family == fam) & (res.set == e) & (res.target == t)].set_index("fire_id").RMSE <
                  res[(res.family == fam) & (res.set == b) & (res.target == t)].set_index("fire_id").RMSE).sum()) for t in C.TARGETS]
        print(fam, e, "better than", b, "on fires:", w)
print("51240 mean residual:\n", res[res.fire_id.str.endswith("51240")].pivot_table(index=["family", "set"], columns="target", values="mean_residual")[C.TARGETS].round(3).to_string())
