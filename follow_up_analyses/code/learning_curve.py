# Learning curve: retrain on random subsets of the training fires (3-14) under LOFO.
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]          # repository root
WORK = ROOT / "follow_up_analyses" / "work"; WORK.mkdir(exist_ok=True)  # intermediate files
import sys; sys.path.insert(0, str(ROOT / "data_analysis"))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import modeling as M
data, selected = M.load_modeling_data()
SETS = M.feature_sets(selected)
data["fid"] = data["fire_id"].str.split("_").str[-1]
TARGETS = ["target_ndvi_may_0", "target_ndvi_may_plus_2y", "target_ndvi_may_plus_4y"]
MODELS = [("Dummy", "A"), ("LR", "B"), ("XGB", "B")]
FIRES = sorted(data.fid.unique())
def build(fam, fs):
    params = {"XGB": M.XGB_DEFAULT}.get(fam, {})
    spec = SETS[fs]; return M.make_model(fam, params, spec), M.columns_of(spec)
def job(fam, fs, t, test_fire, n, rep):
    rows = data[data[t].notna()]
    others = [f for f in FIRES if f != test_fire]
    rng = np.random.default_rng(1000*rep + FIRES.index(test_fire))
    tr = others if n >= len(others) else list(rng.choice(others, n, replace=False))
    test = rows[rows.fid == test_fire]; train = rows[rows.fid.isin(tr)]
    model, cols = build(fam, fs); model.fit(train[cols], train[t])
    p = model.predict(test[cols]); y = test[t].to_numpy(); r = y - p
    return {"model": f"{fam} | {fs}" if fam != "Dummy" else "Dummy", "target": t, "test_fire": test_fire,
            "n_train": n, "rep": rep, "RMSE": float(np.sqrt((r**2).mean())), "bias": float(r.mean()),
            "ss_res": float((r**2).sum()), "y": y.tolist(), "p": p.tolist()}
jobs = [(m, s, t, f, n, rep) for m, s in MODELS for t in TARGETS for f in FIRES
        for n in (3, 5, 7, 10, 14) for rep in (range(10) if n < 14 else [0])]
res = pd.DataFrame(Parallel(n_jobs=-1)(delayed(job)(*j) for j in jobs))
res.to_pickle(str(WORK) + "/results.pkl")
print(len(res))
