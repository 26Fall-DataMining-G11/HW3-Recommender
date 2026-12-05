"""Step 5: score the frozen design on the test trips ONCE.

Settings come from results/selected.json (chosen on validation). A lock file prevents a second run.
Variance: ALS over 5 initialisation seeds; rerankers over 5 seeds, each trained on a seeded 80% subsample
of the training trips. Paired bootstrap over test trips for main-vs-baseline gaps.
Slices are fixed before this run (see SLICES below).
"""
import sys, time, pickle
import numpy as np
import pandas as pd
from common import CFG, PROC, RES, load_json, save_json
from kg import KG, Behaviour
from models import Featurizer, MostPop, ItemKNN, ALS, Ranker, GROUP_IDX, NAMES, build_train, evaluate, summary

LOCK = RES / "final_test.lock"
if LOCK.exists() and "--force" not in sys.argv:
    sys.exit(f"{LOCK} exists: the test set was already scored. Refusing to rerun.")

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
sel = load_json(RES / "selected.json")
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
kg = KG(items)
beh_tr, beh = Behaviour(kg, hist, trips, ms(CFG["feat_end"])), Behaviour(kg, hist, trips, ms(CFG["hist_end"]))
fz_tr, fz = Featurizer(kg, beh_tr, CFG["near_km"]), Featurizer(kg, beh, CFG["near_km"])
tr, te = trips[trips.split == "train"], trips[trips.split == "test"].reset_index(drop=True)
n, C = kg.n, sel["C"]
f_als, reg_als = sel["als"].split()[1].split("=")[1], sel["als"].split()[2].split("=")[1]
B, GEO, CAT, ATTR = (GROUP_IDX[g] for g in ("behaviour", "geo", "category", "attr"))
VARIANTS = {"LR-noKG": B, "LR-KG (ours)": B + GEO + CAT + ATTR,
            "KG -geo": B + CAT + ATTR, "KG -category": B + GEO + ATTR, "KG -attr": B + GEO + CAT}
LOCK.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))

per, summ, cost = {}, {}, {}
def record(name, seed, ev, secs_train=0.0):
    per.setdefault(name, []).append(dict(ndcg10=np.array(ev["ndcg"][10]), recall10=np.array(ev["recall"][10]),
                                         ranks=ev["ranks"], top=ev["top"]))
    summ.setdefault(name, []).append(summary(ev, n))
    cost.setdefault(name, []).append(dict(train_s=secs_train, ms_per_trip=summ[name][-1]["ms_per_trip"]))
    print(f"{name:16s} seed={seed} NDCG@10={summ[name][-1]['NDCG@10']:.4f} R@10={summ[name][-1]['Recall@10']:.4f}", flush=True)

record("MostPop", 0, evaluate(MostPop(fz), te))
record("ItemKNN", 0, evaluate(ItemKNN(fz), te))
for s in CFG["seeds"]:
    t0 = time.perf_counter(); m = ALS(hist, ms(CFG["hist_end"]), n, factors=int(f_als), reg=float(reg_als), seed=s)
    record("ALS-MF", s, evaluate(m, te), time.perf_counter() - t0)
coefs = {}
for s in CFG["seeds"]:
    sub = tr.sample(frac=0.8, random_state=s)
    t0 = time.perf_counter(); cache = build_train(fz_tr, sub); t_feat = time.perf_counter() - t0
    for name, idx in VARIANTS.items():
        t0 = time.perf_counter(); m = Ranker(name, idx, C).fit(fz_tr, sub, cache=cache).bind(fz)
        record(name, s, evaluate(m, te), t_feat + time.perf_counter() - t0)
        if name == "LR-KG (ours)":
            coefs[s] = dict(zip([NAMES[i] for i in idx], m.lr.coef_.ravel().tolist()))
            if s == CFG["seeds"][0]:
                pickle.dump(m, open(RES / "ranker_kg_seed0.pkl", "wb"))
        if name == "LR-noKG" and s == CFG["seeds"][0]:
            pickle.dump(m, open(RES / "ranker_nokg_seed0.pkl", "wb"))

# ---------- aggregate ----------
table = {}
for name, L in summ.items():
    table[name] = {k: dict(mean=float(np.mean([d[k] for d in L])), std=float(np.std([d[k] for d in L])))
                   for k in L[0]}
    table[name]["runs"] = len(L)
    table[name]["train_s"] = float(np.mean([c["train_s"] for c in cost[name]]))

def trip_mean(name, key): return np.mean([p[key] for p in per[name]], 0)

rng = np.random.default_rng(CFG["seed"])
boot_idx = rng.integers(0, len(te), size=(CFG["n_boot"], len(te)))
def paired(a, b, key):
    d = trip_mean(a, key) - trip_mean(b, key)
    bs = d[boot_idx].mean(1)
    return dict(diff=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                p_le0=float((bs <= 0).mean()), rel=float(d.mean() / trip_mean(b, key).mean()))
main = "LR-KG (ours)"
tests = {f"{main} vs {b}": {k: paired(main, b, k) for k in ("ndcg10", "recall10")}
         for b in ["MostPop", "ItemKNN", "ALS-MF", "LR-noKG", "KG -geo", "KG -category", "KG -attr"]}

# ---------- pre-specified slices ----------
qpop = np.array([np.mean(np.log1p(beh.pop_vis[q])) for q in te["query"]])
isl = np.array([pd.Series(kg.island[q]).mode()[0] for q in te["query"]])
qlen = te["query"].map(len).to_numpy()
slices = {
    "query_len=2": qlen == 2, "query_len=3-4": (qlen >= 3) & (qlen <= 4), "query_len>=5": qlen >= 5,
    "island=Oahu": isl == "Oahu", "island=neighbor": isl != "Oahu",
}
t1, t2 = np.quantile(qpop, [1 / 3, 2 / 3])
slices.update({"query_pop=low": qpop <= t1, "query_pop=mid": (qpop > t1) & (qpop <= t2), "query_pop=high": qpop > t2})
slice_res = {}
for sname, mask in slices.items():
    slice_res[sname] = dict(n=int(mask.sum()), **{m: float(trip_mean(m, "ndcg10")[mask].mean())
                                                  for m in ["MostPop", "ItemKNN", "ALS-MF", "LR-noKG", main]})
    d = trip_mean(main, "ndcg10")[mask] - trip_mean("LR-noKG", "ndcg10")[mask]
    bi = rng.integers(0, len(d), size=(CFG["n_boot"], len(d)))
    slice_res[sname]["kg_minus_nokg_ci"] = [float(np.percentile(d[bi].mean(1), q)) for q in (2.5, 97.5)]
# target-level: hit@10 by the target's history popularity
tp = []
for i, T in enumerate(te["target"]):
    for j, t in enumerate(T):
        row = dict(pop=beh.pop_all[t])
        for m in ["ItemKNN", "LR-noKG", main]:
            row[m] = np.mean([p["ranks"][i][j] <= 10 for p in per[m]])
        tp.append(row)
tp = pd.DataFrame(tp)
tp["bucket"] = pd.cut(tp["pop"], [-1, 20, 200, 1e9], labels=["<20", "20-200", ">200"])
target_slices = tp.groupby("bucket", observed=True).agg(n=("pop", "size"), **{m: (m, "mean") for m in ["ItemKNN", "LR-noKG", main]})

out = dict(table=table, tests=tests, slices=slice_res, target_slices=target_slices.reset_index().to_dict("records"),
           coefs_seed_mean={k: float(np.mean([c[k] for c in coefs.values()])) for k in coefs[0]},
           coefs_seed_std={k: float(np.std([c[k] for c in coefs.values()])) for k in coefs[0]},
           n_test=len(te), selected=sel)
save_json(out, RES / "test_results.json")
pickle.dump(dict(per=per, slices={k: v.tolist() for k, v in slices.items()}, isl=isl.tolist(), qpop=qpop.tolist()),
            open(RES / "test_per_trip.pkl", "wb"))
print(pd.DataFrame({k: {m: v[m]["mean"] for m in ("NDCG@10", "Recall@10", "HR@10", "Coverage@10")} for k, v in table.items()}).T.round(4))
print(pd.DataFrame(slice_res).T.round(4)); print(target_slices.round(4))
for k, v in tests.items(): print(k, v)
