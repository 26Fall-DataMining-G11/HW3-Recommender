"""Test run 2: score the run-2 design (results/selected_v2.json, frozen on validation by 07_val_explore.py) ONCE.

Run 1 (03_test.py, locked 2026-12-03) is not re-scored: its methods' per-trip outputs are reused from
results/test_per_trip.pkl (same 5,000 test trips, same metrics). Run 2 adds only the methods in selected_v2.json.
Same protocol as run 1: rerankers over 5 seeds (seeded 80% subsamples of the training trips); EASE is deterministic.
Paired bootstrap over test trips uses the same resampling indices as run 1 (seed CFG['seed']).
"""
import sys, time, pickle
import numpy as np
import pandas as pd
from common import CFG, PROC, RES, load_json, save_json
from kg import KG, Behaviour
from models import Featurizer, GROUP_IDX, evaluate, summary
from ease import trip_matrix, user_matrix, EASE, FzE, RankerE, train_cache

LOCK1, LOCK2 = RES / "final_test.lock", RES / "final_test_v2.lock"
if not LOCK1.exists():
    sys.exit("run 1 has not been scored; run 03_test.py first")
if LOCK2.exists() and "--force" not in sys.argv:
    sys.exit(f"{LOCK2} exists: test run 2 was already scored. Refusing to rerun.")

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
sel = load_json(RES / "selected_v2.json")
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
kg = KG(items); n = kg.n
CUT, CUT_TR = ms(CFG["hist_end"]), ms(CFG["feat_end"])
beh, beh_tr = Behaviour(kg, hist, trips, CUT), Behaviour(kg, hist, trips, CUT_TR)
fz, fz_tr = Featurizer(kg, beh, CFG["near_km"]), Featurizer(kg, beh_tr, CFG["near_km"])
tr, te = trips[trips.split == "train"], trips[trips.split == "test"].reset_index(drop=True)
B, GEO, CAT, ATTR = (GROUP_IDX[g] for g in ("behaviour", "geo", "category", "attr"))
KGI, E = GEO + CAT + ATTR, [17, 18]
P1 = pickle.load(open(RES / "test_per_trip.pkl", "rb"))
# Identity guard (review #6): the saved run-1 outputs must belong to these exact trips in this order.
# Rebuild every trip's NDCG@10 from the saved top-10 lists and the current targets; it must match the saved value.
_disc = 1 / np.log2(np.arange(2, 12))
for _m in sel["reused_from_run1"]:
    for _run in P1["per"][_m]:
        assert len(_run["top"]) == len(te), _m
        _nd = np.array([(np.isin(top, T) * _disc).sum() / _disc[: min(10, len(T))].sum()
                        for top, T in zip(_run["top"], te["target"])])
        assert np.allclose(_nd, _run["ndcg10"]), f"run-1 outputs of {_m} do not match the current test trips"
        assert not any(set(top) & set(Q) for top, Q in zip(_run["top"], te["query"])), _m
LOCK2.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))

per, summ, cost = {}, {}, {}
def record(name, ev, secs_fit=0.0):
    per.setdefault(name, []).append(dict(ndcg10=np.array(ev["ndcg"][10]), recall10=np.array(ev["recall"][10]),
                                         ranks=ev["ranks"], top=ev["top"]))
    summ.setdefault(name, []).append(summary(ev, n)); cost.setdefault(name, []).append(secs_fit)
    s = summ[name][-1]; print(f"{name:18s} NDCG@10={s['NDCG@10']:.4f} R@10={s['Recall@10']:.4f} cov={s['Coverage@10']:.3f}", flush=True)

t0 = time.perf_counter(); m = EASE(trip_matrix(trips, CUT, n), sel["lam_visitor"], "EASE-visitor", beh.pop_vis)
record("EASE-visitor", evaluate(m, te), time.perf_counter() - t0)
t0 = time.perf_counter(); e_all = EASE(user_matrix(hist, CUT, n), sel["lam_all"], "EASE-all (ours)", beh.pop_vis)
record("EASE-all (ours)", evaluate(e_all, te), time.perf_counter() - t0)
pickle.dump(e_all, open(RES / "ease_all.pkl", "wb"))

e_tr = EASE(user_matrix(hist, CUT_TR, n), sel["lam_all"], "e_tr", beh_tr.pop_vis)
fzE_tr, fzE = FzE(fz_tr, e_tr), FzE(fz, e_all)
coefs = {}
for s in CFG["seeds"]:
    sub = tr.sample(frac=0.8, random_state=s)
    t0 = time.perf_counter(); cache = train_cache(fzE_tr, sub, sel["pool"]); t_feat = time.perf_counter() - t0
    for name, idx in [("LR-noKG+EASE", B + E), ("LR-KG+EASE", B + KGI + E)]:
        t0 = time.perf_counter(); m = RankerE(name, idx, sel["pool"], sel["C"]).fit(cache, seed=s).bind(fzE)
        record(name, evaluate(m, te), t_feat + time.perf_counter() - t0)
        if name == "LR-KG+EASE": coefs[s] = m.lr.coef_.ravel().tolist()

# ---------- merge run-1 per-trip outputs (not re-scored) ----------
for m in sel["reused_from_run1"]:
    per[m] = P1["per"][m]
R1 = load_json(RES / "test_results.json")

table = {}
for name, L in summ.items():
    table[name] = {k: dict(mean=float(np.mean([d[k] for d in L])), std=float(np.std([d[k] for d in L]))) for k in L[0]}
    table[name]["runs"] = len(L); table[name]["fit_s"] = float(np.mean(cost[name]))
for m in sel["reused_from_run1"]:
    table[m] = R1["table"][m]

def trip_mean(name, key): return np.mean([p[key] for p in per[name]], 0)
rng = np.random.default_rng(CFG["seed"])
boot_idx = rng.integers(0, len(te), size=(CFG["n_boot"], len(te)))
def paired(a, b, key):
    d = trip_mean(a, key) - trip_mean(b, key); bs = d[boot_idx].mean(1)
    return dict(diff=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                p_le0=float((bs <= 0).mean()), rel=float(d.mean() / trip_mean(b, key).mean()))
tests = {f"{a} vs {b}": {k: paired(a, b, k) for k in ("ndcg10", "recall10")} for a, b in sel["preregistered_comparisons"]}

# ---------- same pre-specified slices as run 1 ----------
masks = {k: np.array(v) for k, v in P1["slices"].items()}
SL = ["ItemKNN", "LR-KG (ours)", "EASE-visitor", "EASE-all (ours)", "LR-KG+EASE"]
slices = {}
for sname, mask in masks.items():
    slices[sname] = dict(n=int(mask.sum()), **{m: float(trip_mean(m, "ndcg10")[mask].mean()) for m in SL})
    d = trip_mean("EASE-all (ours)", "ndcg10")[mask] - trip_mean("LR-KG (ours)", "ndcg10")[mask]
    bi = rng.integers(0, len(d), size=(CFG["n_boot"], len(d)))
    slices[sname]["ease_minus_lrkg_ci"] = [float(np.percentile(d[bi].mean(1), q)) for q in (2.5, 97.5)]
tp = []
for i, T in enumerate(te["target"]):
    for j, t in enumerate(T):
        # hit@10 = the target is in the returned top-10 list (review #3: tied ranks can say <= 10 for a place not shown)
        tp.append(dict(pop=beh.pop_all[t], **{m: np.mean([t in p["top"][i] for p in per[m]]) for m in SL}))
tp = pd.DataFrame(tp)
# review #4: buckets are exactly <20, 20-200, >200 prior reviews (run 1 put 20 into "<20")
tp["bucket"] = pd.cut(tp["pop"], [-1, 19.5, 200.5, 1e12], labels=["<20", "20-200", ">200"])
target_slices = tp.groupby("bucket", observed=True).agg(n=("pop", "size"), **{m: (m, "mean") for m in SL})

save_json(dict(table=table, tests=tests, slices=slices, target_slices=target_slices.reset_index().to_dict("records"),
               coefs_seed_mean=np.mean(list(coefs.values()), 0).tolist(), n_test=len(te), selected=sel),
          RES / "test_results_v2.json")
pickle.dump(dict(per=per, slices=P1["slices"], isl=P1["isl"], qpop=P1["qpop"]), open(RES / "test_per_trip_v2.pkl", "wb"))
print(pd.DataFrame({k: {m: v[m]["mean"] for m in ("NDCG@10", "Recall@10", "HR@10", "Coverage@10")} for k, v in table.items()}).T.round(4))
for k, v in tests.items(): print(k, {kk: (round(vv["diff"], 4), [round(c, 4) for c in vv["ci"]]) for kk, vv in v.items()})
print(pd.DataFrame(slices).T.round(4)); print(target_slices.round(4))
