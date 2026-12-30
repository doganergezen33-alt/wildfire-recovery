from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]          # repository root
WORK = ROOT / "follow_up_analyses" / "work"; WORK.mkdir(exist_ok=True)  # intermediate files
# Exploratory LOFO test: does pre-fire land cover (WorldCover 2020) and terrain (Copernicus DEM) help?
import sys; sys.path.insert(0, str(ROOT / "data_analysis"))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import modeling as M
S = str(WORK) + "/"
data, selected = M.load_modeling_data()
lc = pd.read_csv(S + "worldcover_cells.csv"); tr = pd.read_csv(S + "terrain_cells.csv")
data = data.merge(lc, on=["fire_id", "cell_id"], how="left").merge(tr, on=["fire_id", "cell_id"], how="left")
LC = ["shrub", "grass", "crop", "bare"]          # shares of the burned part of the cell; tree is the reference
T = ["elev_m", "slope_deg", "northness"]
assert data[LC + T].notna().all().all()
base = M.feature_sets(selected)
def spec(name, extra):
    s = dict(base[name]); s["original"] = s["original"] + extra; return s
SETS = {"A": base["A"], "A+LC": spec("A", LC), "A+T": spec("A", T), "A+LC+T": spec("A", LC + T),
        "B": base["B"], "B+LC": spec("B", LC), "B+LC+T": spec("B", LC + T)}
TARGETS = ["target_ndvi_may_0", "target_ndvi_may_plus_2y", "target_ndvi_may_plus_4y"]
def job(fam, fs, t, fold):
    rows = data[data[t].notna()]
    train, test = rows[rows.lofo_fold != fold], rows[rows.lofo_fold == fold]
    s = SETS[fs]; model = M.make_model(fam, M.XGB_DEFAULT if fam == "XGB" else {}, s)
    cols = M.columns_of(s); model.fit(train[cols], train[t]); r = test[t].to_numpy() - model.predict(test[cols])
    return {"family": fam, "feature_set": fs, "target": t, "fold": fold, "test_fire": test.fire_id.iloc[0][-5:],
            "RMSE": float(np.sqrt((r ** 2).mean())), "bias": float(r.mean())}
jobs = [(f, s, t, k) for f in ("LR", "XGB") for s in SETS for t in TARGETS for k in sorted(data.lofo_fold.unique())]
res = pd.DataFrame(Parallel(n_jobs=-1)(delayed(job)(*j) for j in jobs))
res.to_csv(S + "lofo_landcover_results.csv", index=False); print(len(res), "fits")
