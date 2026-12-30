"""Summary tables of the three next-step tests (reads only the CSV files written by the test scripts)."""
import sys, numpy as np, pandas as pd
OUT = sys.argv[1]; PROJ = sys.argv[2]
T = ["target_ndvi_may_0", "target_ndvi_may_plus_2y", "target_ndvi_may_plus_4y"]
lab = lambda f: str(f).split("_")[-1]
pf = pd.read_csv(f"{PROJ}/12_model_comparison/per_fire_errors.csv")
xgb = pf[pf.model == "XGB | B (tuned)"].assign(fire=lambda x: x.test_fires.astype(str)).set_index(["target", "fire"]).RMSE
lrb = pf[pf.model == "LR | B"].assign(fire=lambda x: x.test_fires.astype(str)).set_index(["target", "fire"]).RMSE
# --- recovery fraction variants
r = pd.read_csv(f"{OUT}/fire_specific_recovery_per_fire.csv"); r["fire"] = r.fire_id.map(lab)
common = r[r.variant == "RF_common"].set_index(["target", "fire"]).RMSE
rows = []
for v in ["RF_common", "RF_fire", "RF_cell_A", "RF_cell_B"]:
    s = r[r.variant == v].set_index(["target", "fire"]).RMSE
    row = {"variant": v}
    for t in T:
        row[f"RMSE {t}"] = round(s.loc[t].mean(), 3)
        row[f"beats common f {t}"] = int((s.loc[t] < common.loc[t]).sum()) if v != "RF_common" else None
        row[f"beats XGB|B tuned {t}"] = int((s.loc[t] < xgb.loc[t].reindex(s.loc[t].index)).sum())
    rows.append(row)
pd.DataFrame(rows).to_csv(f"{OUT}/summary_recovery_variants.csv", index=False); print(pd.DataFrame(rows).T.to_string())
fr = r[r.variant == "RF_fire"]
for t in T:
    x = fr[fr.target == t]; print(t, "corr(pred f, true f) =", round(np.corrcoef(x.f_fire_pred, x.f_fire_true)[0, 1], 2),
                                  "| pred f range", round(x.f_fire_pred.min(), 2), round(x.f_fire_pred.max(), 2))
sel = r[r.fire.isin(["51240", "51503", "51519", "51485", "52429"]) & (r.target == "target_ndvi_may_plus_2y")]
print(sel.pivot(index="fire", columns="variant", values="RMSE").round(3).assign(f_true=sel.groupby("fire").f_fire_true.first().round(2),
      f_pred=sel[sel.variant == "RF_fire"].set_index("fire").f_fire_pred.round(2)).to_string())
fr[["target", "fire", "f_common", "f_fire_pred", "f_fire_true"]].round(3).to_csv(f"{OUT}/summary_fire_f_predicted_vs_true.csv", index=False)
# --- uncertainty
u = pd.read_csv(f"{OUT}/uncertainty_coverage_per_fire.csv"); u["fire"] = u.fire_id.map(lab)
c = pd.read_csv(f"{OUT}/uncertainty_intervals_per_cell.csv")
print("outer XGB|B default RMSE check:", [round(c[c.target == t].groupby("fire_id").apply(lambda g: np.sqrt(((g.observed-g.predicted)**2).mean())).mean(), 4) for t in T])
us = u.groupby(["level", "method", "target"]).agg(coverage_mean=("coverage", "mean"), coverage_median=("coverage", "median"),
     fires_below_level_minus_10pt=("coverage", lambda s: int((s < s.name[0] - 0.10).sum()) if False else 0),
     width=("mean_width", "mean")).reset_index()
us["fires_undercovered_by_10pt"] = [int((u[(u.level == a) & (u.method == b) & (u.target == t)].coverage < a - 0.10).sum()) for a, b, t in zip(us.level, us.method, us.target)]
us = us.drop(columns="fires_below_level_minus_10pt"); us.round(3).to_csv(f"{OUT}/summary_uncertainty.csv", index=False); print(us.round(3).to_string())
pooled = c.assign(inside=lambda d: (d.observed - d.predicted).abs() <= d.half_adaptive_90).groupby("target").inside.mean().round(3)
print("pooled cell coverage, adaptive 90%:", pooled.to_dict())
pfu = u[(u.level == 0.9) & (u.method == "adaptive")].pivot(index="fire", columns="target", values="coverage")[T].round(2)
pfu.to_csv(f"{OUT}/summary_uncertainty_coverage90_adaptive_per_fire.csv"); print(pfu.to_string())
# spread of sigma inside fires: does the adaptive width separate easy and hard cells?
c["abs_err"] = (c.observed - c.predicted).abs()
sp = c.groupby("target").apply(lambda g: pd.Series({"spearman_sigma_abs_error": round(g[["sigma", "abs_err"]].corr("spearman").iloc[0, 1], 2),
                                                     "within_fire_spearman_median": round(g.groupby("fire_id").apply(lambda x: x[["sigma", "abs_err"]].corr("spearman").iloc[0, 1]).median(), 2)}))
sp.to_csv(f"{OUT}/summary_uncertainty_sigma_vs_error.csv"); print(sp.to_string())
# --- Hansen
h = pd.read_csv(f"{OUT}/hansen_lofo_per_fire.csv"); h["fire"] = h.fire_id.map(lab)
rows = []
for fam in ["LR", "XGB"]:
    for base, ext in [("A", "A+H"), ("B", "B+H")]:
        row = {"model": f"{fam} | {ext} vs {base}"}
        for t in T:
            b = h[(h.family == fam) & (h.set == base) & (h.target == t)].set_index("fire").RMSE
            e = h[(h.family == fam) & (h.set == ext) & (h.target == t)].set_index("fire").RMSE
            row[f"{base} {t}"] = round(b.mean(), 3); row[f"{ext} {t}"] = round(e.mean(), 3); row[f"fires better {t}"] = int((e < b).sum())
        rows.append(row)
hs = pd.DataFrame(rows); hs.to_csv(f"{OUT}/summary_hansen.csv", index=False); print(hs.T.to_string())
x = h[(h.fire == "51240")].pivot_table(index=["family", "set"], columns="target", values="mean_residual")[T].round(3); print("51240 mean residual\n", x.to_string())
