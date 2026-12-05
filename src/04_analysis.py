"""Step 6: analysis on the frozen test run (no new model selection).
- Figure 2: NDCG@10 by pre-specified slice
- error analysis: where the main method's missed targets go (outside the stage-1 pool vs. ranked low)
- case candidates: KG helps / KG hurts / KG vs ItemKNN differ, with per-feature reasons
- cost table numbers
- paper/tables/numbers.tex: every number quoted in the paper, generated from result files (consistency)
"""
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import CFG, PROC, RES, FIG, TAB, load_json, save_json
from kg import KG, Behaviour
from models import Featurizer, cf_pool, NAMES

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
R = load_json(RES / "test_results.json"); sel = load_json(RES / "selected.json"); D = load_json(RES / "dataset_report.json")
V = load_json(RES / "val_grid.json")
P = pickle.load(open(RES / "test_per_trip.pkl", "rb"))
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
te = trips[trips.split == "test"].reset_index(drop=True)
kg = KG(items); beh = Behaviour(kg, hist, trips, ms(CFG["hist_end"])); fz = Featurizer(kg, beh, CFG["near_km"])
names = items.name.fillna("?").to_numpy()
MAIN = "LR-KG (ours)"
per = P["per"]
rank0 = {m: per[m][0]["ranks"] for m in per}

# ---------- Figure 2: slices ----------
order = ["query_pop=low", "query_pop=mid", "query_pop=high", "query_len=2", "query_len=3-4", "query_len>=5", "island=Oahu", "island=neighbor"]
lab = ["off-path\nquery", "mid", "popular\nquery", "2 query\nplaces", "3-4", "5+", "Oahu", "neighbor\nislands"]
meth = [("ItemKNN", "#2a78d6"), ("LR-noKG", "#eb6834"), (MAIN, "#1baf7a")]
fig, ax = plt.subplots(figsize=(6.6, 2.3))
x = np.arange(len(order)); w = 0.26
masks = {k: np.array(v) for k, v in P["slices"].items()}
brng = np.random.default_rng(CFG["seed"])
hi_ci = {}
for k, (m, c) in enumerate(meth):
    tm = np.mean([d["ndcg10"] for d in per[m]], 0)
    vals = [R["slices"][s][m] for s in order]
    lo_hi = []
    for s in order:
        v = tm[masks[s]]; bs = v[brng.integers(0, len(v), (CFG["n_boot"], len(v)))].mean(1)
        lo_hi.append(np.percentile(bs, [2.5, 97.5])); hi_ci[s] = max(hi_ci.get(s, 0), lo_hi[-1][1])
    lo_hi = np.array(lo_hi)
    ax.bar(x + (k - 1) * w, vals, w - 0.03, color=c, label=m.replace(" (ours)", " (ours)"), zorder=2,
           yerr=[np.array(vals) - lo_hi[:, 0], lo_hi[:, 1] - np.array(vals)], error_kw=dict(lw=0.7, capsize=1.5, ecolor="#3d3d3a"))
for i, s in enumerate(order):
    ax.text(x[i], hi_ci[s] + 0.004, f"n={R['slices'][s]['n']}", ha="center", fontsize=6.5, color="#52514e")
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7.5)
ax.set_ylabel("NDCG@10 (test)", fontsize=8); ax.tick_params(axis="y", labelsize=7.5)
for sp_ in ("top", "right"): ax.spines[sp_].set_visible(False)
ax.grid(axis="y", color="#e5e4e0", zorder=0)
for b in (2.5, 5.5): ax.axvline(b, color="#bbbab5", lw=0.8)
ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.18))
plt.tight_layout(); plt.savefig(FIG / "slices.pdf"); plt.close()

# ---------- error analysis of the main method (seed 0) ----------
rows = []
for i, (Q, T) in enumerate(zip(te["query"], te["target"])):
    pool = set(cf_pool(beh, Q)[0].tolist())
    for j, t in enumerate(T):
        r = rank0[MAIN][i][j]
        rows.append(dict(trip=i, t=t, rank=r, hit=r <= 10, in_pool=t in pool, group=kg.group[t],
                         same_island=kg.island[t] in set(kg.island[Q]), pop=beh.pop_all[t], seen=beh.pop_all[t] > 0))
E = pd.DataFrame(rows)
miss = E[~E.hit]
err = dict(n_targets=len(E), hit_rate=float(E.hit.mean()), miss_outside_pool=float((~miss.in_pool).mean()),
           miss_in_pool_rank_gt10=float(miss.in_pool.mean()),
           targets_unseen_in_history=float((~E.seen).mean()),
           miss_other_island=float((~miss.same_island).mean()),
           hit_by_group=E.groupby("group").hit.agg(["mean", "size"]).sort_values("size", ascending=False).head(8).round(3).to_dict("index"))
print(err)

# ---------- cases ----------
def describe(i):
    Q, T = te["query"][i], te["target"][i]
    return dict(trip=i, query=[f"{names[q]} [{kg.group[q]}; {kg.island[q]}; {kg.town[q]}]" for q in Q],
                target=[f"{names[t]} [{kg.group[t]}; {kg.island[t]}; {kg.town[t]}]" for t in T],
                ranks={m: rank0[m][i] for m in ("ItemKNN", "ALS-MF", "LR-noKG", MAIN)},
                top3_KG=[names[j] for j in per[MAIN][0]["top"][i][:3]],
                top3_noKG=[names[j] for j in per["LR-noKG"][0]["top"][i][:3]])
m_kg = pickle.load(open(RES / "ranker_kg_seed0.pkl", "rb")).bind(fz)
cands = {"helps": [], "hurts": [], "differs": []}
for i in range(len(te)):
    for j, t in enumerate(te["target"][i]):
        a, b, c = rank0[MAIN][i][j], rank0["LR-noKG"][i][j], rank0["ItemKNN"][i][j]
        if a <= 10 < b: cands["helps"].append((b - a, i, j))
        if b <= 10 < a: cands["hurts"].append((a - b, i, j))
        if a <= 10 and c > 50: cands["differs"].append((c - a, i, j))
case_out = {}
for k, L in cands.items():
    L.sort(reverse=True)
    case_out[k] = dict(count=len(L), top=[])
    for d, i, j in L[:6]:
        dd = describe(i); dd["target_idx"] = j
        dd["kg_contrib"] = m_kg.contributions(te["query"][i], te["target"][i][j])
        case_out[k]["top"].append(dd)
save_json(dict(errors=err, cases=case_out), RES / "analysis.json")

# ---------- R3: how popular are the recommended places? (existing seed-0 top-10 lists, no re-scoring) ----------
rec_pop = {}
for m in ["ItemKNN", "ALS-MF", "LR-noKG", MAIN]:
    recs = np.array([j for t in per[m][0]["top"] for j in t])
    pa = beh.pop_all[recs]
    maj = np.repeat([pd.Series(kg.island[q]).mode()[0] for q in te["query"]], 10)
    rec_pop[m] = dict(median_pop=float(np.median(pa)), mid_share=float(((pa >= 20) & (pa <= 200)).mean()),
                      same_island=float((kg.island[recs] == maj).mean()))
print("rec popularity", rec_pop)

# ---------- reasons: templates filled from the model's own top positive contributions (src/reasons.py) ----------
from reasons import Reasoner, KGF, clean
reason = Reasoner(kg, beh, fz, m_kg, names).reason
stats = dict(n=0, kg_in_reason=0, no_reason=0, skipped=0)
for i in range(1000):
    Q = te["query"][i]
    for j in per[MAIN][0]["top"][i]:
        r, sk = reason(Q, j); stats["n"] += 1; stats["skipped"] += sk
        stats["kg_in_reason"] += any(f in KGF for f, _ in r); stats["no_reason"] += not r
ex_trip = 1539; ex_j = te["target"][ex_trip][0]
ex_reason, _ = reason(te["query"][ex_trip], ex_j)
print("reason stats", stats, "example", names[ex_j], ex_reason)
save_json(dict(rec_pop=rec_pop, reason_stats=stats, example=dict(place=names[ex_j], reason=ex_reason)), RES / "analysis_extra.json")

# ---------- numbers.tex ----------
T = R["table"]; S = R["slices"]; tests = R["tests"]
def f(x, d=3): return f"{x:.{d}f}"
def pct(x, d=1): return f"{100 * x:.{d}f}\\%"
N = {}
def put(k, v): N[k] = v
put("nPlaces", f"{D['places']:,}"); put("nReviews", f"{D['reviews_dedup']:,}"); put("nUsers", f"{D['users']:,}")
put("nVisitors", f"{D['visitor_users']:,}"); put("visitorShare", pct(D["visitor_share_of_ge3"], 0))
put("nTrain", f"{D['split_sizes']['train']:,}"); put("nVal", f"{D['split_sizes']['val']:,}"); put("nTest", f"{D['split_sizes']['test']:,}")
put("histReviews", f"{D['hist_reviews']:,}"); put("histSparsity", pct(D["hist_sparsity"], 2))
put("topFivePctShare", pct(D["top5pct_places_share_of_hist_reviews"], 0)); put("zeroHist", pct(D["places_zero_hist_reviews"], 0))
put("gapMedianMin", f"{D['median_gap_minutes_visitors']:.1f}"); put("gapUnderTen", pct(D["share_gaps_under_10min"], 0))
put("tripLen", f"{D['eval_trip_len_median']:.0f}"); put("queryLen", f"{D['eval_query_len_mean']:.1f}"); put("nTargets", f"{D['eval_targets_mean']:.1f}")
put("crossDropped", f"{D['trips_crossing_boundary_dropped']:,}"); put("fiveStar", pct(D["rating_share"]["5"], 0))
put("likeShare", pct(D["rating_share"]["4"] + D["rating_share"]["5"], 0))
put("poolRecall", pct(sel["val_pool_recall"], 0)); put("trainRows", f"{sel['train_rows'] / 1e6:.2f}M"); put("C", f"{sel['C']:g}")
put("alsCfg", sel["als"].replace("ALS ", "").replace("reg", "$\\lambda$"))
for m, key in [("MostPop", "Pop"), ("ItemKNN", "Knn"), ("ALS-MF", "Als"), ("LR-noKG", "NoKG"), (MAIN, "Kg"),
               ("KG -geo", "NoGeo"), ("KG -category", "NoCat"), ("KG -attr", "NoAttr")]:
    for metric, mk in [("NDCG@10", "Ndcg"), ("Recall@10", "Rec"), ("HR@10", "Hr"), ("Coverage@10", "Cov"), ("NDCG@20", "NdcgT"), ("Recall@20", "RecT")]:
        mu, sd = T[m][metric]["mean"], T[m][metric]["std"]
        d = 4 if metric.startswith("NDCG") else 3
        put(f"{key}{mk}", pct(mu, 1) if metric.startswith("Cov") else f(mu, d))
        put(f"{key}{mk}Sd", f(sd, d))
    put(f"{key}Ms", f"{T[m]['ms_per_trip']['mean']:.1f}"); put(f"{key}Train", f"{T[m]['train_s']:.0f}")
for b, key in [("ItemKNN", "Knn"), ("ALS-MF", "Als"), ("LR-noKG", "NoKG"), ("MostPop", "Pop"), ("KG -geo", "NoGeo"), ("KG -category", "NoCat"), ("KG -attr", "NoAttr")]:
    t = tests[f"{MAIN} vs {b}"]
    for metric, mk in [("ndcg10", "Ndcg"), ("recall10", "Rec")]:
        put(f"vs{key}{mk}Diff", f(t[metric]["diff"], 4)); put(f"vs{key}{mk}Rel", pct(t[metric]["rel"], 1))
        put(f"vs{key}{mk}Lo", f(t[metric]["ci"][0], 4)); put(f"vs{key}{mk}Hi", f(t[metric]["ci"][1], 4))
for s, key in [("query_pop=low", "QLow"), ("query_pop=high", "QHigh"), ("query_pop=mid", "QMid"), ("query_len=2", "LTwo"), ("query_len>=5", "LFive"),
               ("island=Oahu", "Oahu"), ("island=neighbor", "Nbr"), ("query_len=3-4", "LThree")]:
    for m, mk in [("ItemKNN", "Knn"), ("LR-noKG", "NoKG"), (MAIN, "Kg")]:
        put(f"s{key}{mk}", f(S[s][m], 4))
    put(f"s{key}N", f"{S[s]['n']:,}"); put(f"s{key}Lo", f(S[s]["kg_minus_nokg_ci"][0], 4)); put(f"s{key}Hi", f(S[s]["kg_minus_nokg_ci"][1], 4))
for r in R["target_slices"]:
    key = {"<20": "TRare", "20-200": "TMid", ">200": "TPop"}[r["bucket"]]
    put(f"{key}N", f"{r['n']:,}")
    for m, mk in [("ItemKNN", "Knn"), ("LR-noKG", "NoKG"), (MAIN, "Kg")]:
        put(f"{key}{mk}", f(r[m]))
put("errMissOutPool", pct(err["miss_outside_pool"], 0)); put("errHit", pct(err["hit_rate"], 1))
put("errUnseen", pct(err["targets_unseen_in_history"], 1)); put("errOtherIsland", pct(err["miss_other_island"], 0))
put("valKnn", f(V["ItemKNN"]["NDCG@10"])); put("valNoKG", f(V[f"LR-noKG C={sel['C']}"]["NDCG@10"])); put("valKg", f(V[f"LR-KG C={sel['C']}"]["NDCG@10"]))
put("valLgbKg", f(V["LGB-KG l=7 n=150"]["NDCG@10"])); put("valLgbNoKG", f(V["LGB-noKG l=7 n=150"]["NDCG@10"]))
put("valAls", f(V[sel["als"]]["NDCG@10"]))
put("buildKg", f"{sel['build_secs']['kg']:.1f}"); put("buildBeh", f"{sel['build_secs']['behaviour']:.1f}")
put("nCats", f"{kg.C.shape[1]:,}"); put("nAttrs", f"{kg.A.shape[1]:,}"); put("nTowns", f"{len(set(kg.town)):,}")
evtr = trips[trips.split.isin(["val", "test"])]
put("multiIsland", pct(float((evtr["all"].map(lambda a: len(set(kg.island[a]))) > 1).mean()), 0))
VD = load_json(RES / "val_diagnostics.json")
put("vdSampledKg", f(VD["sampled-KG"])); put("vdSampledNoKG", f(VD["sampled-noKG"])); put("vdSampledGeo", f(VD["sampled-noKG+geo"]))
put("vdRho", f(VD["spearman_cov_vs_logdist_in_pool"], 2)); put("vdSameIsl", pct(VD["itemknn_top10_share_on_query_majority_island"], 0))
for m, key in [("ItemKNN", "Knn"), ("ALS-MF", "Als"), ("LR-noKG", "NoKG"), (MAIN, "Kg")]:
    put(f"rp{key}Med", f"{rec_pop[m]['median_pop']:,.0f}"); put(f"rp{key}Mid", pct(rec_pop[m]["mid_share"], 1))
    put(f"rp{key}Isl", pct(rec_pop[m]["same_island"], 0))
put("reasonKgShare", pct(stats["kg_in_reason"] / stats["n"], 0)); put("reasonNone", pct(stats["no_reason"] / stats["n"], 1))
put("reasonN", f"{stats['n']:,}")
put("reasonExample", "; ".join(clean(p) for _, p in ex_reason))
if "geopool-KG" in VD:
    put("vdGeoPoolKg", f(VD["geopool-KG"])); put("vdGeoPoolNoKG", f(VD["geopool-noKG"]))
    put("vdGeoPoolRecall", pct(VD["geo_pool_recall_val"], 0)); put("vdCfPoolRecall", pct(VD["cf_pool_recall_val"], 0))
# post-test, validation-only sensitivity (src/02c_val_sensitivity.py) and reason audit (src/05_audit.py)
VS = load_json(RES / "val_sensitivity.json"); AU = load_json(RES / "audit.json")
for r in VS["pool"]:
    k = f"{r['n_cf']}x{r['n_pop']}".replace("100x", "A").replace("200x", "B").replace("300x", "C").replace("500x", "D").replace("800x", "E")
    k = k.replace("x", "").replace("0", "Z").replace("1ZZ", "H").replace("2ZZ", "T")
    put(f"ps{k}Rec", pct(r["pool_recall"], 0)); put(f"ps{k}Kg", f(r["KG_ndcg10"], 4)); put(f"ps{k}NoKG", f(r["noKG_ndcg10"], 4))
    put(f"ps{k}Size", f"{r['pool_size']:.0f}"); put(f"ps{k}Gap", f"{r['KG_ndcg10'] - r['noKG_ndcg10']:+.4f}")
gaps = [r["KG_ndcg10"] - r["noKG_ndcg10"] for r in VS["pool"]]
put("psGapMin", f"{min(gaps):+.4f}"); put("psGapMax", f"{max(gaps):+.4f}")
near = {r["near_km"]: r["KG_ndcg10"] for r in VS["near"]}; near[2.0] = [r for r in VS["pool"] if r["n_cf"] == 300 and r["n_pop"] == 100][0]["KG_ndcg10"]
put("nearMin", f(min(near.values()), 4)); put("nearMax", f(max(near.values()), 4))
A = AU["audit"]; put("auN", str(A["n_recs"])); put("auFacts", str(A["n_facts"]))
put("auFactTrue", str(A["fact_status"].get("true", 0))); put("auRecTrue", pct(A["rec_all_true"], 1))
put("auTopTwo", pct(A["rec_states_top2"], 0)); gl = A["by_feat"].get("group_lift", {})
put("auLiftFalse", str(gl.get("false", 0))); put("auLiftN", str(gl.get("false", 0) + gl.get("true", 0)))
put("auFalse", str(A["fact_status"].get("false", 0)))
PT = AU["pattern"]
for k, key in [("in", "In"), ("out", "Out")]:
    put(f"pat{key}N", str(PT[k]["n"])); put(f"pat{key}Isl", pct(PT[k]["on_majority_island"], 0))
    put(f"pat{key}Pop", f"{PT[k]['median_pop']:,.0f}"); put(f"pat{key}Multi", pct(PT[k]["multi_island_query"], 0))
put("rThree", str(AU["r3_count"])); put("patInCovZero", pct(PT["in"]["zero_covisit"], 1))
co = R["coefs_seed_mean"]; cs = R["coefs_seed_std"]
for k in co: put("w" + k.replace("_", "").replace("log", "Log").title().replace(" ", ""), f"{co[k]:+.2f}")
with open(TAB / "numbers.tex", "w") as fh:
    for k, v in N.items():
        fh.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
print(f"wrote {len(N)} macros")
print(pd.Series(co).round(3).sort_values())
