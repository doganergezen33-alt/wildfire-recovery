# Effect of fire 51240 in training on the other 14 fires (default models, LOFO).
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
MODELS = [("Dummy", "A"), ("Recovery", None), ("LR", "A"), ("LR", "B"), ("RF", "B"), ("XGB", "B")]
def build(fam, fs):
    if fam == "Recovery": return M.RecoveryFraction(True), M.RECOVERY_COLUMNS
    params = {"RF": M.RF_DEFAULT, "XGB": M.XGB_DEFAULT}.get(fam, {})
    spec = SETS[fs]; return M.make_model(fam, params, spec), M.columns_of(spec)
def job(fam, fs, t, test_fire, drop):
    rows = data[data[t].notna()]
    test = rows[rows.fid == test_fire]
    train = rows[(rows.fid != test_fire) & ~((rows.fid == "51240") & drop)]
    model, cols = build(fam, fs)
    model.fit(train[cols], train[t]); r = test[t].to_numpy() - model.predict(test[cols])
    name = "Recovery fraction (fitted f)" if fam == "Recovery" else ("Dummy" if fam == "Dummy" else f"{fam} | {fs}")
    return {"model": name, "target": t, "test_fire": test_fire, "without_51240_in_training": drop,
            "RMSE": float(np.sqrt((r**2).mean())), "bias": float(r.mean()),
            "f": getattr(model, "fraction_", np.nan)}
fires = [f for f in data.fid.unique() if f != "51240"]
res = pd.DataFrame(Parallel(n_jobs=-1)(delayed(job)(m, s, t, f, d) for m, s in MODELS for t in TARGETS for f in fires for d in (False, True)))
res.to_csv(str(WORK) + "/results.csv", index=False)
