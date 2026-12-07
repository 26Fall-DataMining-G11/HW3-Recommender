"""Analysis of test run 2 on saved outputs (no re-scoring, no model selection).
- exposure by popularity tier / island vs. the liked targets (same method as 06_exposure.py)
- cases: EASE-all vs. LR-KG (run-1 main) and vs. EASE-visitor, with EASE reasons ("because you visited q")
- reason audit: each EASE reason claims "people who reviewed q also reviewed j"; checked against the raw
  review data before 2019-01-01 (co-review count), on 200 sampled top-10 recommendations
- paper/tables/numbers_v2.tex: every run-2 number quoted in the paper
"""
import pickle, re, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import CFG, PROC, RES, FIG, TAB, load_json, save_json
from kg import KG, Behaviour
from ease import user_matrix, EASE

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
R = load_json(RES / "test_results_v2.json"); sel = load_json(RES / "selected_v2.json")
VC = load_json(RES / "val_explore_ci.json"); VE = load_json(RES / "val_explore.json")
P = pickle.load(open(RES / "test_per_trip_v2.pkl", "rb")); per = P["per"]
MAIN, OLD, VIS, KGE, NOE = "EASE-all (ours)", "LR-KG (ours)", "EASE-visitor", "LR-KG+EASE", "LR-noKG+EASE"

# ---------------- pre-specified slices, saved predictions only ----------------
def slice_figure():
    order = ["query_pop=low", "query_pop=mid", "query_pop=high", "query_len=2",
             "query_len=3-4", "query_len>=5", "island=Oahu", "island=neighbor"]
    labels = ["off-path", "mid", "popular", "2", "3–4", "5+", "Oahu", "neighbor islands"]
    methods = [("ItemKNN", "#2a78d6", "ItemKNN"), (OLD, "#eb6834", "LR-KG"),
               (MAIN, "#1baf7a", "EASE-all"), (KGE, "#8a5bb7", "LR-KG+EASE")]
    means = np.array([np.mean([run["ndcg10"] for run in per[m]], axis=0) for m, _, _ in methods])
    masks = {s: np.asarray(P["slices"][s], dtype=bool) for s in order}
    brng = np.random.default_rng(CFG["seed"])
    vals, intervals = [], []
    for s in order:
        v = means[:, masks[s]]
        # Average seeds per trip first; paired indices across methods within a slice.
        idx = brng.integers(0, v.shape[1], (CFG["n_boot"], v.shape[1]))
        vals.append(v.mean(axis=1))
        intervals.append([np.percentile(row[idx].mean(axis=1), [2.5, 97.5]) for row in v])
        assert all(np.isclose(vals[-1][k], R["slices"][s][m], atol=1e-12, rtol=0)
                   for k, (m, _, _) in enumerate(methods))
    vals, intervals = np.array(vals), np.array(intervals)
    fig, axes = plt.subplots(3, 1, figsize=(3.4, 4.2), sharey=True)
    width = 0.2
    for ax, group, xlabel in zip(axes, [range(3), range(3, 6), range(6, 8)],
                                ["Query popularity (tertiles)", "Query length (places)", "Main query island"]):
        group = list(group); x = np.arange(len(group))
        for k, (_, color, label) in enumerate(methods):
            y, ci = vals[group, k], intervals[group, k]
            ax.bar(x + (k - 1.5) * width, y, width - 0.025, color=color, label=label, zorder=2,
                   yerr=[y - ci[:, 0], ci[:, 1] - y],
                   error_kw=dict(lw=0.7, capsize=1.4, ecolor="#3d3d3a"))
        for j, i in enumerate(group):
            ax.text(x[j], intervals[i, :, 1].max() + 0.005, f"n={masks[order[i]].sum()}",
                    ha="center", fontsize=6.5, color="#52514e")
        ax.set_xticks(x); ax.set_xticklabels([labels[i] for i in group], fontsize=7)
        ax.set_xlabel(xlabel, fontsize=7, labelpad=2)
        ax.set_ylim(0, 0.155); ax.set_yticks([0, 0.05, 0.1, 0.15])
        ax.tick_params(axis="y", labelsize=6.5); ax.tick_params(axis="x", length=0)
        for spine in ("top", "right"): ax.spines[spine].set_visible(False)
        ax.grid(axis="y", color="#e5e4e0", zorder=0)
    axes[0].legend(fontsize=7, frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.03),
                   borderaxespad=0, columnspacing=1.2, handlelength=1.6)
    fig.supylabel("Test NDCG@10 (unitless)", fontsize=8, x=0.015)
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.075, top=0.87, hspace=0.68)
    fig.savefig(FIG / "slices_v2.pdf"); plt.close(fig)
    print("slices_v2: saved-trip means, seed-averaged; 95% percentile CIs over trips",
          {s: int(masks[s].sum()) for s in order})

slice_figure()
if "--slices-only" in sys.argv:
    sys.exit(0)

items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
te = trips[trips.split == "test"].reset_index(drop=True)
kg = KG(items); CUT = ms(CFG["hist_end"]); beh = Behaviour(kg, hist, trips, CUT)
names = items.name.fillna("?").to_numpy(); n, N = kg.n, len(te)
# EASE-all as scored in run 2. The pickle (1.3 GB) is not in git; EASE is deterministic (closed form), so it is
# rebuilt from the same data, cutoff and lambda when the pickle is absent.
if (RES / "ease_all.pkl").exists():
    e_all = pickle.load(open(RES / "ease_all.pkl", "rb"))
else:
    e_all = EASE(user_matrix(hist, CUT, n), sel["lam_all"], "EASE-all (ours)", beh.pop_vis)

# ---------------- exposure (06_exposure.py method) ----------------
TIERS = ["<20", "20-200", ">200"]
tier = np.array(pd.cut(beh.pop_all, [-1, 19.5, 200.5, 1e12], labels=TIERS).astype(str))
pos_w = 1 / np.log2(np.arange(2, 12))
tg = np.array([t for T in te["target"] for t in T])
dem = {t: float((tier[tg] == t).mean()) for t in TIERS}
def exposure(m):
    e, et = np.zeros(n), np.zeros((N, 3))
    for run in per[m]:
        top = np.array(run["top"]); np.add.at(e, top.ravel(), np.tile(pos_w, N))
        for k, t in enumerate(TIERS): et[:, k] += ((tier[top] == t) * pos_w).sum(1)
    e /= len(per[m]); et /= len(per[m]); srt = np.sort(e)[::-1]
    return dict(by_tier={t: float(e[tier == t].sum() / e.sum()) for t in TIERS},
                half=int(np.searchsorted(np.cumsum(srt) / e.sum(), 0.5) + 1)), et[:, :2].sum(1) / et.sum(1)
EXP, tail = {}, {}
for m in ["ItemKNN", "LR-noKG", OLD, VIS, MAIN, KGE]:
    EXP[m], tail[m] = exposure(m)
rng = np.random.default_rng(CFG["seed"]); bi = rng.integers(0, N, (CFG["n_boot"], N))
d = tail[MAIN] - tail[OLD]; bs = d[bi].mean(1)
tail_ci = dict(diff=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
print("exposure", {m: (round(v["by_tier"]["<20"] + v["by_tier"]["20-200"], 3), v["half"]) for m, v in EXP.items()}, tail_ci)

fig, ax = plt.subplots(figsize=(3.2, 1.9)); x = np.arange(3); w = 0.2
ax.bar(x - 1.5 * w, [dem[t] for t in TIERS], w - 0.03, facecolor="white", edgecolor="#6b6a66", hatch="////", lw=0.8,
       label="liked targets", zorder=2)
for k, (m, c, lab) in enumerate([("ItemKNN", "#2a78d6", "ItemKNN"), (OLD, "#eb6834", "LR-KG (run 1)"),
                                 (MAIN, "#1baf7a", "EASE-all")]):
    ax.bar(x + (k - 0.5) * w, [EXP[m]["by_tier"][t] for t in TIERS], w - 0.03, color=c, label=lab, zorder=2)
for i, t in enumerate(TIERS):
    v = EXP[MAIN]["by_tier"][t]
    label = f"{100 * v:.2f}%" if v < 0.001 else f"{100 * v:.0f}%"
    ax.text(x[i] + 1.5 * w, v + 0.015, label, ha="center", fontsize=6.5, color="#3d3d3a")
    ax.text(x[i] - 1.5 * w, dem[t] + 0.015, f"{100 * dem[t]:.0f}%", ha="center", fontsize=6.5, color="#3d3d3a")
ax.set_xticks(x); ax.set_xticklabels(["<20", "20–200", ">200"], fontsize=7.5)
ax.set_xlabel("place's reviews before 2019", fontsize=7.5); ax.set_ylabel("share of top-10 exposure (%)", fontsize=7.5)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); ax.tick_params(axis="y", labelsize=7)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e5e4e0", zorder=0)
ax.legend(fontsize=6.3, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.32))
plt.tight_layout(); plt.savefig(FIG / "exposure_v2.pdf"); plt.close()

# ---------------- EASE reasons and their audit against raw reviews ----------------
Xu = user_matrix(hist, CUT, n).tocsc()
def reason(Q, j):
    c = e_all.contributions(Q, j); q = max(c, key=c.get)
    return (q, c[q]) if c[q] > 0 else (None, 0.0)
def coreviews(q, j):
    a, b = Xu[:, q].indices, Xu[:, j].indices
    return len(np.intersect1d(a, b, assume_unique=True))
pairs = [(i, j) for i in range(1000) for j in per[MAIN][0]["top"][i]]
samp = [pairs[k] for k in np.random.default_rng(CFG["seed"]).choice(len(pairs), 200, replace=False)]
aud = []
for i, j in samp:
    q, w_ = reason(te["query"][i], j)
    aud.append(dict(has_reason=q is not None, coreview=coreviews(q, j) if q is not None else 0))
A = pd.DataFrame(aud)
audit = dict(n=len(A), has_reason=float(A.has_reason.mean()), true=float((A.coreview > 0)[A.has_reason].mean()),
             median_coreviews=float(A.coreview[A.has_reason].median()))
print("reason audit", audit)

# ---------------- cases (seed 0 for rerankers; EASE is deterministic) ----------------
rk = {m: per[m][0]["ranks"] for m in ("ItemKNN", "LR-noKG", OLD, VIS, MAIN, NOE, KGE)}
def desc(i, j):
    Q, t = te["query"][i], te["target"][i][j]; q, w_ = reason(Q, t)
    return dict(trip=i, query=[f"{names[x]} [{kg.group[x]}; {kg.island[x]}; pop {beh.pop_all[x]:.0f}]" for x in Q],
                target=f"{names[t]} [{kg.group[t]}; {kg.island[t]}; pop {beh.pop_all[t]:.0f}]",
                ranks={m: rk[m][i][j] for m in rk}, ease_reason=(names[q] if q is not None else None),
                ease_w=round(w_, 4), coreviews=(coreviews(q, t) if q is not None else 0),
                target_pop=int(beh.pop_all[t]), query_pop=[int(beh.pop_all[x]) for x in Q],
                coreviews_visitor_trips=float(beh.cov[q, t]) if q is not None else 0.0)
C = {"helps": [], "hurts": [], "scope": []}
for i, T in enumerate(te["target"]):
    for j, t in enumerate(T):
        a, b, v = rk[MAIN][i][j], rk[OLD][i][j], rk[VIS][i][j]
        if a <= 10 < b: C["helps"].append((b - a, i, j))
        if b <= 10 < a: C["hurts"].append((a - b, i, j))
        if a <= 10 < v: C["scope"].append((v - a, i, j))
cases = {k: dict(count=len(L), top=[desc(i, j) for _, i, j in sorted(L, reverse=True)[:6]]) for k, L in C.items()}
# Illustrative cases chosen from saved ranks, not for model selection: an ordinary
# hit/miss threshold crossing, sparse query history, and a mid-tail scope example.
paper_cases = {"ROne": desc(971, 1), "RTwo": desc(4566, 0), "RThree": desc(3998, 0)}
save_json(dict(exposure=EXP, tail_ci=tail_ci, demand=dem, audit=audit, cases=cases,
               paper_cases=paper_cases), RES / "analysis_v2.json")
for k, v in cases.items(): print(k, v["count"], v["top"][:2])

# ---------------- numbers_v2.tex ----------------
T, S, TS = R["table"], R["slices"], R["tests"]
f = lambda x, d=4: f"{x:.{d}f}"; pct = lambda x, d=1: f"{100 * x:.{d}f}\\%"
NN = {}
KEY = {"MostPop": "Pop", "ItemKNN": "Knn", "ALS-MF": "Als", "LR-noKG": "NoKG", OLD: "Kg", VIS: "EVis", MAIN: "EAll",
       NOE: "NoKGE", KGE: "KgE"}
for m, k in KEY.items():
    for met, mk in [("NDCG@10", "Ndcg"), ("Recall@10", "Rec"), ("HR@10", "Hr"), ("Coverage@10", "Cov")]:
        mu, sd = T[m][met]["mean"], T[m][met]["std"]
        NN[f"v{k}{mk}"] = pct(mu) if met.startswith("Cov") else f(mu, 4 if met.startswith("NDCG") else 3)
        NN[f"v{k}{mk}Sd"] = f(sd, 4 if met.startswith("NDCG") else 3)
    if "fit_s" in T[m]: NN[f"v{k}Fit"] = f"{T[m]['fit_s']:.0f}"
    NN[f"v{k}Ms"] = f(T[m]["ms_per_trip"]["mean"], 2)
    if m in (VIS, MAIN):
        # 03b's deterministic-method timer surrounds construction AND evaluation.
        NN[f"v{k}Build"] = f(T[m]["fit_s"] - N * T[m]["ms_per_trip"]["mean"] / 1000, 1)
for (a, b), tag in zip(sel["preregistered_comparisons"], ["Old", "Scope", "Knn", "KgOnE", "RerankOnE"]):
    t = TS[f"{a} vs {b}"]
    for met, mk in [("ndcg10", "Ndcg"), ("recall10", "Rec")]:
        NN[f"t{tag}{mk}Diff"] = f"{t[met]['diff']:+.4f}"; NN[f"t{tag}{mk}Rel"] = pct(t[met]["rel"])
        NN[f"t{tag}{mk}Lo"] = f"{t[met]['ci'][0]:+.4f}"; NN[f"t{tag}{mk}Hi"] = f"{t[met]['ci'][1]:+.4f}"
for s, k in [("query_pop=low", "QLow"), ("query_pop=mid", "QMid"), ("query_pop=high", "QHigh"), ("query_len=2", "LTwo"),
             ("query_len=3-4", "LThree"), ("query_len>=5", "LFive"), ("island=Oahu", "Oahu"), ("island=neighbor", "Nbr")]:
    for m in (OLD, MAIN, VIS): NN[f"s{k}{KEY[m]}V"] = f(S[s][m])
    NN[f"s{k}VLo"] = f"{S[s]['ease_minus_lrkg_ci'][0]:+.4f}"; NN[f"s{k}VHi"] = f"{S[s]['ease_minus_lrkg_ci'][1]:+.4f}"
for r in R["target_slices"]:
    k = {"<20": "TRare", "20-200": "TMid", ">200": "TPop"}[r["bucket"]]
    for m in (OLD, MAIN, VIS): NN[f"{k}{KEY[m]}V"] = f(r[m], 3)
for m in EXP:
    NN[f"x{KEY[m]}Small"] = pct(EXP[m]["by_tier"]["<20"] + EXP[m]["by_tier"]["20-200"])
    NN[f"x{KEY[m]}Half"] = f"{EXP[m]['half']:,}"
NN["xDemandSmall"] = pct(dem["<20"] + dem["20-200"], 0)
NN["xTailDiff"] = f"{100 * tail_ci['diff']:+.1f}"; NN["xTailLo"] = f"{100 * tail_ci['ci'][0]:+.1f}"; NN["xTailHi"] = f"{100 * tail_ci['ci'][1]:+.1f}"
NN["auEaseN"] = str(audit["n"]); NN["auReason"] = pct(audit["has_reason"]); NN["auTrue"] = pct(audit["true"])
NN["auMedCo"] = f"{audit['median_coreviews']:.0f}"
NN["lamAll"] = str(sel["lam_all"]); NN["lamVis"] = str(sel["lam_visitor"])
Xt_rows = int((trips.end < CUT).sum()); NN["nVisTrips"] = f"{Xt_rows:,}"; NN["nAllRev"] = f"{(hist.ts < CUT).sum():,}"
NN["nAllUsers"] = f"{hist[hist.ts < CUT].user.nunique():,}"
NN["nActiveAll"] = f"{len(e_all.act):,}"
VK = {"EASE users l=%d - LR-KG (run 1)" % sel["lam_all"]: "Old", "EASE users l=%d - EASE trips l=%d" % (sel["lam_all"], sel["lam_visitor"]): "Scope",
      "LR-KG+EASE pool=ease - LR-noKG+EASE pool=ease": "KgOnE", "LR-noKG+EASE pool=ease - EASE users l=%d" % sel["lam_all"]: "RerankOnE"}
for k, tag in VK.items():
    NN[f"val{tag}Diff"] = f"{VC[k]['diff']:+.4f}"; NN[f"val{tag}Lo"] = f"{VC[k]['ci'][0]:+.4f}"; NN[f"val{tag}Hi"] = f"{VC[k]['ci'][1]:+.4f}"
VR = VE["results"]
for k, tag in [("ItemKNN", "Knn"), ("SKNN trips k=2000", "Sknn"), ("RP3 users a=1.0 b=0.3", "Rp"), (f"EASE trips l={sel['lam_visitor']}", "EVis"),
               (f"EASE users l={sel['lam_all']}", "EAll"), ("LR-noKG+EASE pool=ease", "NoKGE"), ("LR-KG+EASE pool=ease", "KgE")]:
    NN["vTwoValKnn" if tag == "Knn" else f"val{tag}"] = f(VR[k]["NDCG@10"])
NN["valKgV"] = f(load_json(RES / "val_grid.json")[f"LR-KG C={sel['C']}"]["NDCG@10"])
for tag, c in paper_cases.items():
    for m, rank in c["ranks"].items():
        NN[f"c{tag}{KEY[m]}Rank"] = r"$\geq 5{,}000$" if rank >= 5000 else str(rank)
    NN[f"c{tag}Co"] = str(c["coreviews"])
    NN[f"c{tag}Pop"] = f"{c['target_pop']:,}"
    for qi, pop in enumerate(c["query_pop"]):
        NN[f"c{tag}Q{['One', 'Two', 'Three'][qi]}Pop"] = str(pop)
for kind, label in [("helps", "Helps"), ("hurts", "Hurts"), ("scope", "Scope")]:
    NN[f"case{label}N"] = str(cases[kind]["count"])
original_macros = set(re.findall(r"newcommand\{\\(n\w+)\}", (TAB / "numbers.tex").read_text()))
assert not original_macros.intersection(f"n{k}" for k in NN), "duplicate numeric macros"
# ---------------- processed-data example for S4: one EASE-all weight row (provenance for the paper's example) ----------
EX_NAME = "Sea Life Park Hawaii"
ex_i = int(np.flatnonzero(names == EX_NAME)[0])
row = e_all.B[e_all.pos[ex_i]]
top3 = np.argsort(-row)[:3]
ex = dict(place=EX_NAME, iid=ex_i, top=[dict(place=str(names[e_all.act[k]]), iid=int(e_all.act[k]), weight=float(row[k])) for k in top3])
save_json(ex, RES / "ease_example.json")
for tag, t in zip(("One", "Two", "Three"), ex["top"]):
    NN[f"exW{tag}"] = f"{t['weight']:.5f}"
print("EASE example", ex)
with open(TAB / "numbers_v2.tex", "w") as fh:
    for k, v in NN.items(): fh.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
print(f"wrote {len(NN)} macros to numbers_v2.tex")
