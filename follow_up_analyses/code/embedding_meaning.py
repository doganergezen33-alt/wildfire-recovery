from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[2]          # repository root
WORK = ROOT / "follow_up_analyses" / "work"; WORK.mkdir(exist_ok=True)  # intermediate files
# What do the AlphaEarth 2020 embedding columns (A00-A63) correlate with? Correlational, not a definition.
import sys, glob; sys.path.insert(0, str(ROOT / "data_analysis"))
import numpy as np, pandas as pd, geopandas as gpd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
import modeling as M
S = str(WORK) + "/"
META = str(ROOT / "data" / "metadata")
d, sel = M.load_modeling_data()
d = d.merge(pd.read_csv(S + "worldcover_cells.csv"), on=["fire_id", "cell_id"]).merge(pd.read_csv(S + "terrain_cells.csv"), on=["fire_id", "cell_id"])
cent = pd.concat([gpd.read_file(p) for p in glob.glob(f"{META}/*/analysis_cells.geojson")])
cent = cent.assign(lon=cent.geometry.representative_point().x, lat=cent.geometry.representative_point().y)[["fire_id", "cell_id", "lon", "lat"]]
d = d.merge(cent, on=["fire_id", "cell_id"])
E_ = [f"A{i:02d}" for i in range(64)]
V = {"prefire_ndvi": "pre-fire NDVI", "prefire_nbr": "pre-fire NBR", "temp_C_before_90d": "temperature (90 days)",
     "rain_mm_before_90d": "rainfall (90 days)", "elev_m": "elevation", "slope_deg": "slope", "northness": "northness",
     "tree": "tree share", "shrub": "shrub share", "grass": "grassland share", "crop": "cropland share", "bare": "bare/rock share",
     "lat": "latitude", "lon": "longitude"}
# 1) how much of each variable the 64 columns carry together: ridge, leave-one-fire-out
logo = LeaveOneGroupOut(); rec = []
for v in V:
    y = d[v].to_numpy(); p = cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))), d[E_], y, groups=d.fire_id, cv=logo)
    rec.append({"variable": v, "label": V[v], "R2_leave_one_fire_out": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()})
rec = pd.DataFrame(rec); rec.to_csv(S + "embedding_reconstruction_r2.csv", index=False)
# 2) per-column correlations: pooled Spearman and within-fire Pearson (fire means removed)
dm = d[E_ + list(V)] - d.groupby("fire_id")[E_ + list(V)].transform("mean")
pooled = pd.DataFrame({v: [spearmanr(d[e], d[v])[0] for e in E_] for v in V}, index=E_)
within = pd.DataFrame({v: [np.corrcoef(dm[e], dm[v])[0, 1] for e in E_] for v in V}, index=E_)
pooled.round(3).to_csv(S + "embedding_corr_pooled_spearman.csv"); within.round(3).to_csv(S + "embedding_corr_within_fire.csv")
# 3) model importance of each column (notebook 13 SHAP, XGB | B and RF | B, mean over the three targets)
sh = pd.read_csv(ROOT / "data_analysis/outputs/13_feature_importance_shap/shap_importance.csv")
imp = sh[sh.feature.isin(E_) & (sh.feature_set == "B")].groupby(["family", "feature"]).share_pct.mean().unstack(0)
top = pooled.abs().idxmax(axis=1); summ = pd.DataFrame({
    "strongest_relation": top.map(V), "rho_pooled": [pooled.loc[e, top[e]] for e in E_],
    "r_within_fire": [within.loc[e, top[e]] for e in E_],
    "second_relation": pooled.abs().apply(lambda r: r.sort_values().index[-2], axis=1).map(V),
    "rho_second": [pooled.loc[e, pooled.abs().loc[e].sort_values().index[-2]] for e in E_],
    "XGB_B_SHAP_share_%": imp.get("XGB"), "RF_B_SHAP_share_%": imp.get("RF")}, index=E_)
summ.round(3).to_csv(S + "embedding_column_summary.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(rec.round(2).to_string(index=False))
print(summ.sort_values("XGB_B_SHAP_share_%", ascending=False).round(2).head(15).to_string())
print("\nstrongest 3 columns per variable (pooled |rho|):")
for v in V:
    o = pooled[v].abs().sort_values(ascending=False).index[:3]
    print(f"  {V[v]:18s} " + ", ".join(f"{e} ({pooled.loc[e, v]:+.2f}; within fire {within.loc[e, v]:+.2f})" for e in o))
print("\ncolumns whose strongest |rho| is below 0.5:", int((pooled.abs().max(axis=1) < 0.5).sum()))
