"""After the confirmation pass: numbers for the paper (paper/tables/numbers_v3.tex, macros \\nY...).
Saved outputs and validation files only; nothing here scores a model or chooses a setting.
- confirmation pass (results/confirm_results.json): table, primary/secondary tests, exposure, same-machine cost
- run-2 test outputs: where EASE-all gains and loses hits against LR-KG (shared pattern), and the
  pre-specified slices with Bonferroni-corrected paired CIs (8 slices)
- visitor rule: share of live-eligible first-trip users that the whole-timeline rule keeps
- validation sweeps behind the pool size and the near radius (results/val_sensitivity.json)
"""
import pickle
import numpy as np
import pandas as pd
from common import CFG, RAW, PROC, RES, TAB, load_json, save_json
from kg import KG, Behaviour

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
CF = load_json(RES / "confirm_results.json"); R2 = load_json(RES / "test_results_v2.json")
VS = load_json(RES / "val_sensitivity.json")
MAIN, OLD = "EASE-all (ours)", "LR-KG (ours)"
M = {}  # macro name -> text
f4 = lambda x: f"{x:.4f}"; s4 = lambda x: f"{x:+.4f}"
pct = lambda x, d=1: f"{100 * x:.{d}f}\\%"

# ---------------- confirmation pass ----------------
T = CF["table"]
ABBR = {"MostPop": "Pop", "ItemKNN": "Knn", "ALS-MF": "Als", "LR-noKG": "NoKG", OLD: "Kg", "EASE-visitor": "EVis",
        MAIN: "EAll", "LR-noKG+EASE": "NoKGE", "LR-KG+EASE": "KgE"}
for m, a in ABBR.items():
    M[f"nY{a}Ndcg"] = f4(T[m]["NDCG@10"]["mean"]); M[f"nY{a}Rec"] = f4(T[m]["Recall@10"]["mean"])
    M[f"nY{a}Cov"] = pct(T[m]["Coverage@10"]["mean"]); M[f"nY{a}Ms"] = f"{T[m]['ms_per_trip']['mean']:.2f}"
    M[f"nY{a}Fit"] = f"{T[m]['fit_s']:.1f}"
    if T[m]["runs"] > 1: M[f"nY{a}Sd"] = f4(T[m]["NDCG@10"]["std"])
M["nYN"] = f"{CF['n']:,}"; M["nYPool"] = f"{CF['pool_size']:,}"; M["nYCpu"] = CF["cpu"].replace(" 16-Core Processor", "")
p = CF["primary"]
M["nYPrimDiff"], M["nYPrimLo"], M["nYPrimHi"] = s4(p["diff"]), s4(p["ci"][0]), s4(p["ci"][1])
M["nYPrimNinetyLo"], M["nYPrimNinetyHi"] = s4(p["ci90"][0]), s4(p["ci90"][1])
M["nYPrimEquiv"] = "equivalent" if p["equivalent_within_0.005"] else "not shown equivalent"
SEC = {"EASE-all (ours) vs EASE-visitor": "Scope", "EASE-all (ours) vs ItemKNN": "Knn",
       "LR-KG+EASE vs LR-noKG+EASE": "KgOnE", "LR-noKG+EASE vs EASE-all (ours)": "RerankOnE",
       "LR-KG (ours) vs LR-noKG": "KgOnLR", "exposure<=200: EASE-all - LR-KG": "Tail",
       "mid-tail hit rate: EASE-all - LR-KG": "Mid"}
for k, a in SEC.items():
    v = CF["secondary"][k]
    if a in ("Tail", "Mid"):
        M[f"nYs{a}Diff"] = f"{100 * v['diff']:+.1f}"; M[f"nYs{a}Lo"] = f"{100 * v['ci'][0]:+.1f}"
        M[f"nYs{a}Hi"] = f"{100 * v['ci'][1]:+.1f}"
    else:
        M[f"nYs{a}Diff"], M[f"nYs{a}Lo"], M[f"nYs{a}Hi"] = s4(v["diff"]), s4(v["ci"][0]), s4(v["ci"][1])
    M[f"nYs{a}P"] = "<0.001" if v["p_holm"] < 0.001 else f"{v['p_holm']:.3f}"
mid = CF["secondary"]["mid-tail hit rate: EASE-all - LR-KG"]
M["nYMidEAll"], M["nYMidKg"], M["nYMidN"] = f"{mid['rates'][MAIN]:.3f}", f"{mid['rates'][OLD]:.3f}", f"{mid['n_targets']:,}"
E = CF["exposure"]
small = lambda m: E[m]["<20"] + E[m]["20-200"]
M["nYxDemand"], M["nYxKg"], M["nYxEAll"] = pct(small("liked targets"), 0), pct(small(OLD)), pct(small(MAIN))
M["nYxKgHalf"], M["nYxEAllHalf"] = str(E[OLD]["half"]), str(E[MAIN]["half"])
SL = CF["slices"]; excl = [s for s, v in SL.items() if v["ci_bonf"][0] > 0 or v["ci_bonf"][1] < 0]
M["nYSliceExcl"] = str(len(excl))
save = dict(slices_excluding_zero_confirm=excl)

# ---------------- run 2: Bonferroni slice CIs, gains and losses ----------------
P = pickle.load(open(RES / "test_per_trip_v2.pkl", "rb")); per = P["per"]
mean = lambda m: np.mean([r["ndcg10"] for r in per[m]], 0)
rng = np.random.default_rng(CFG["seed"]); a = 2.5 / 8
bonf = {}
for s, mask in P["slices"].items():
    d = (mean(MAIN) - mean(OLD))[np.asarray(mask, bool)]
    bs = d[rng.integers(0, len(d), (CFG["n_boot"], len(d)))].mean(1)
    bonf[s] = [float(np.percentile(bs, a)), float(np.percentile(bs, 100 - a))]
M["nbLowLo"], M["nbLowHi"] = s4(bonf["query_pop=low"][0]), s4(bonf["query_pop=low"][1])
M["nbNbrLo"], M["nbNbrHi"] = s4(bonf["island=neighbor"][0]), s4(bonf["island=neighbor"][1])
M["nbExcl"] = str(sum(v[0] > 0 or v[1] < 0 for v in bonf.values()))
save["run2_slices_bonferroni"] = bonf
M["nYNoKGESdExact"] = f"{R2['table']['LR-noKG+EASE']['NDCG@10']['std']:.5f}"

items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
te = trips[trips.split == "test"].reset_index(drop=True)
kg = KG(items); beh = Behaviour(kg, hist, trips, ms(CFG["hist_end"]))
rk = {m: per[m][0]["ranks"] for m in (MAIN, OLD)}
rows = []
for i, (Q, Tg) in enumerate(zip(te["query"], te["target"])):
    for j, t in enumerate(Tg):
        a_, b_ = rk[MAIN][i][j], rk[OLD][i][j]
        rows.append(dict(e=a_, k=b_, pop=beh.pop_all[t], grp=kg.group[t] in set(kg.group[Q])))
D = pd.DataFrame(rows)
gain, loss = D[(D.e <= 10) & (D.k > 10)], D[(D.k <= 10) & (D.e > 10)]
M["nlGainPop"], M["nlLossPop"] = f"{gain['pop'].median():,.0f}", f"{loss['pop'].median():,.0f}"
M["nlGainGrp"], M["nlLossGrp"] = pct(gain.grp.mean(), 0), pct(loss.grp.mean(), 0)
big = D[D["pop"] > 1000]
M["nlBigN"] = f"{len(big):,}"; M["nlBigE"], M["nlBigK"] = pct((big.e > 1000).mean()), pct((big.k > 1000).mean())
case = next(c for c in load_json(RES / "analysis_v2.json")["cases"]["hurts"]["top"] if c["trip"] == 4751)
M["nlPhPop"] = f"{case['target_pop']:,}"; M["nlPhKg"] = str(case["ranks"][OLD])
M["nlPhE"] = ("$\\geq$5000" if case["ranks"][MAIN] >= 5000 else str(case["ranks"][MAIN]))
M["nlPhKgE"] = str(case["ranks"]["LR-KG+EASE"])
save["gain_loss"] = dict(gain_n=len(gain), loss_n=len(loss), big_targets=len(big))

# ---------------- visitor rule: live-eligible first trips kept by the whole-timeline rule ----------------
r = pd.read_csv(RAW / "rating-Hawaii.csv.gz"); r.columns = ["gmap_id", "user", "rating", "ts"]
r = r[r.gmap_id.isin(set(items.gmap_id))].sort_values("ts").drop_duplicates(["user", "gmap_id"], keep="first")
first = r.groupby("user").ts.transform("min")
w = r[r.ts <= first + CFG["max_span_days"] * 864e5].groupby("user").agg(start=("ts", "min"), n14=("ts", "size"))
u = w.join(r.groupby("user").agg(n=("ts", "size"), last=("ts", "max")))
e = u[(u.start >= ms(CFG["val_end"])) & (u.start < ms(CFG["test_end"]))
      & u.n14.between(CFG["min_reviews"], CFG["max_reviews"])]
kept = (e.n == e.n14) & ((e["last"] - e.start) <= CFG["max_span_days"] * 864e5)
M["nvrKept"], M["nvrDropped"] = pct(kept.mean(), 0), f"{int((~kept).sum()):,}"
save["visitor_rule"] = dict(eligible=len(e), kept=float(kept.mean()))

# ---------------- validation sweeps (post-run-1, validation only) ----------------
near = {r_["near_km"]: r_["KG_ndcg10"] for r_ in VS["near"]}
near[2.0] = next(r_["KG_ndcg10"] for r_ in VS["pool"] if r_["n_cf"] == 300 and r_["n_pop"] == 100)
M["nsNearMin"], M["nsNearMax"] = f4(min(near.values())), f4(max(near.values()))
M["nsNearTwo"] = f4(near[2.0])

DR = load_json(RES / "dataset_report.json")
M["nrFourShare"] = pct(DR["rating_share"]["4"], 0)

save_json(save, RES / "confirm_analysis.json")
assert all(k.isalpha() for k in M), [k for k in M if not k.isalpha()]
old = set()
for f in ("numbers.tex", "numbers_v2.tex"):
    old |= {l.split("}")[0].split("\\")[-1] for l in (TAB / f).read_text().splitlines() if l.startswith("\\newcommand")}
assert not old & set(M), old & set(M)
(TAB / "numbers_v3.tex").write_text("% generated by src/09_confirm_analysis.py\n" +
                                    "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
print(len(M), "macros"); print("\n".join(f"{k} = {v}" for k, v in M.items()))
