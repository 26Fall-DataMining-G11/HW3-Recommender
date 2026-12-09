"""Confirmation pass: score the frozen run-1 and run-2 methods ONCE on 5,000 never-scored Jul-Dec 2019 trips.

The plan is fixed in results/confirm_prereg.json (committed before this script ran). Runs 1 and 2 used the same
5,000 test trips; this pass draws 5,000 different trips from the same period that no step has scored.
Settings: results/selected.json and results/selected_v2.json, unchanged. Same history cutoff, training trips, seeds.
Every method is fitted and scored in this one process, so the costs are measured on one machine.
"""
import sys, time, pickle, platform, subprocess
import numpy as np
import pandas as pd
from common import CFG, PROC, RES, load_json, save_json
from kg import KG, Behaviour
from models import Featurizer, MostPop, ItemKNN, ALS, Ranker, GROUP_IDX, build_train, evaluate, summary
from ease import trip_matrix, user_matrix, EASE, FzE, RankerE, train_cache

LOCK = RES / "final_confirm.lock"
if not (RES / "final_test.lock").exists() or not (RES / "final_test_v2.lock").exists():
    sys.exit("runs 1 and 2 must be scored first")
if LOCK.exists():
    sys.exit(f"{LOCK} exists: the confirmation sample was already scored. Refusing to rerun.")

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
PRE = load_json(RES / "confirm_prereg.json")
sel1, sel2 = load_json(RES / "selected.json"), load_json(RES / "selected_v2.json")
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))

# ---------- the confirmation sample (rule in confirm_prereg.json) ----------
pool = np.sort(trips.index[(trips.period == "test") & trips.has_target & (trips.split == "")].to_numpy())
pick = np.random.default_rng(20261209).choice(pool, size=PRE["sample"]["size"], replace=False)
cf = trips.loc[np.sort(pick)].reset_index(drop=True)
old = trips[trips.split == "test"]
assert not set(cf.user) & set(old.user), "user overlap with the run-1/2 test trips"
assert not set(np.sort(pick)) & set(old.index), "trip overlap with the run-1/2 test trips"
assert len(cf) == 5000 and cf.user.is_unique
DRY = "--dry" in sys.argv  # code check on 50 validation trips (already used); no lock, nothing saved
if DRY:
    cf = trips[trips.split == "val"].head(50).reset_index(drop=True); CFG["seeds"] = [0]
else:
    LOCK.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))

kg = KG(items); n = kg.n
CUT, CUT_TR = ms(CFG["hist_end"]), ms(CFG["feat_end"])
beh, beh_tr = Behaviour(kg, hist, trips, CUT), Behaviour(kg, hist, trips, CUT_TR)
fz, fz_tr = Featurizer(kg, beh, CFG["near_km"]), Featurizer(kg, beh_tr, CFG["near_km"])
tr = trips[trips.split == "train"]
B, GEO, CAT, ATTR = (GROUP_IDX[g] for g in ("behaviour", "geo", "category", "attr"))
KGI, E = GEO + CAT + ATTR, [17, 18]

per, summ, cost = {}, {}, {}
def record(name, ev, fit_s=0.0):
    per.setdefault(name, []).append(dict(ndcg10=np.array(ev["ndcg"][10]), recall10=np.array(ev["recall"][10]),
                                         ranks=ev["ranks"], top=ev["top"]))
    summ.setdefault(name, []).append(summary(ev, n)); cost.setdefault(name, []).append(fit_s)
    s = summ[name][-1]
    print(f"{name:18s} NDCG@10={s['NDCG@10']:.4f} R@10={s['Recall@10']:.4f} cov={s['Coverage@10']:.3f} "
          f"fit={fit_s:.1f}s {s['ms_per_trip']:.2f}ms/trip", flush=True)

# ---------- run-1 methods (03_test.py settings) ----------
t0 = time.perf_counter(); m = MostPop(fz); record("MostPop", evaluate(m, cf), time.perf_counter() - t0)
t0 = time.perf_counter(); m = ItemKNN(fz); record("ItemKNN", evaluate(m, cf), time.perf_counter() - t0)
f_als, reg_als = sel1["als"].split()[1].split("=")[1], sel1["als"].split()[2].split("=")[1]
for s in CFG["seeds"]:
    t0 = time.perf_counter(); m = ALS(hist, CUT, n, factors=int(f_als), reg=float(reg_als), seed=s)
    record("ALS-MF", evaluate(m, cf), time.perf_counter() - t0)
for s in CFG["seeds"]:
    sub = tr.sample(frac=0.8, random_state=s)
    t0 = time.perf_counter(); cache = build_train(fz_tr, sub); t_feat = time.perf_counter() - t0
    for name, idx in [("LR-noKG", B), ("LR-KG (ours)", B + GEO + CAT + ATTR)]:
        t0 = time.perf_counter(); m = Ranker(name, idx, sel1["C"]).fit(fz_tr, sub, cache=cache).bind(fz)
        record(name, evaluate(m, cf), t_feat + time.perf_counter() - t0)

# ---------- run-2 methods (03b_test_v2.py settings) ----------
t0 = time.perf_counter(); m = EASE(trip_matrix(trips, CUT, n), sel2["lam_visitor"], "EASE-visitor", beh.pop_vis)
record("EASE-visitor", evaluate(m, cf), time.perf_counter() - t0); del m
t0 = time.perf_counter(); e_all = EASE(user_matrix(hist, CUT, n), sel2["lam_all"], "EASE-all (ours)", beh.pop_vis)
record("EASE-all (ours)", evaluate(e_all, cf), time.perf_counter() - t0)
t0 = time.perf_counter(); e_tr = EASE(user_matrix(hist, CUT_TR, n), sel2["lam_all"], "e_tr", beh_tr.pop_vis)
t_etr = time.perf_counter() - t0
fzE_tr, fzE = FzE(fz_tr, e_tr), FzE(fz, e_all)
for s in CFG["seeds"]:
    sub = tr.sample(frac=0.8, random_state=s)
    t0 = time.perf_counter(); cache = train_cache(fzE_tr, sub, sel2["pool"]); t_feat = time.perf_counter() - t0
    for name, idx in [("LR-noKG+EASE", B + E), ("LR-KG+EASE", B + KGI + E)]:
        t0 = time.perf_counter(); m = RankerE(name, idx, sel2["pool"], sel2["C"]).fit(cache, seed=s).bind(fzE)
        # fit cost includes the training-time EASE and the EASE-all build that the pool needs
        record(name, evaluate(m, cf), t_etr + cost["EASE-all (ours)"][0] + t_feat + time.perf_counter() - t0)

# ---------- aggregate ----------
table = {}
for name, L in summ.items():
    table[name] = {k: dict(mean=float(np.mean([d[k] for d in L])), std=float(np.std([d[k] for d in L]))) for k in L[0]}
    table[name]["runs"] = len(L); table[name]["fit_s"] = float(np.mean(cost[name]))

N = len(cf)
def trip_mean(name, key): return np.mean([p[key] for p in per[name]], 0)
rng = np.random.default_rng(CFG["seed"])
boot_idx = rng.integers(0, N, size=(CFG["n_boot"], N))
def boot(d, level=95):
    bs = d[boot_idx].mean(1); a = (100 - level) / 2
    return dict(diff=float(d.mean()), ci=[float(np.percentile(bs, a)), float(np.percentile(bs, 100 - a))],
                ci90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
                p=float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))
def paired(a, b, key="ndcg10"):
    return boot(trip_mean(a, key) - trip_mean(b, key))

MAIN, OLD = "EASE-all (ours)", "LR-KG (ours)"
primary = paired(MAIN, OLD)
primary["equivalent_within_0.005"] = bool(-0.005 < primary["ci90"][0] and primary["ci90"][1] < 0.005)
primary["recall10"] = paired(MAIN, OLD, "recall10")

# exposure share to places with <=200 prior reviews, per trip (06_exposure.py method)
tier = np.array(pd.cut(beh.pop_all, [-1, 19.5, 200.5, 1e12], labels=["<20", "20-200", ">200"]).astype(str))
pos_w = 1 / np.log2(np.arange(2, 12))
def tail_share(m):
    et = np.zeros((N, 2))
    for run in per[m]:
        top = np.array(run["top"])
        et[:, 0] += ((tier[top] != ">200") * pos_w).sum(1); et[:, 1] += pos_w.sum()
    return et[:, 0] / et[:, 1]
def by_tier(m):
    e = np.zeros(n)
    for run in per[m]:
        np.add.at(e, np.array(run["top"]).ravel(), np.tile(pos_w, N))
    srt = np.sort(e)[::-1]
    return dict({t: float(e[tier == t].sum() / e.sum()) for t in ("<20", "20-200", ">200")},
                half=int(np.searchsorted(np.cumsum(srt) / e.sum(), 0.5) + 1))
exposure = {m: by_tier(m) for m in ["ItemKNN", "LR-noKG", OLD, "EASE-visitor", MAIN, "LR-KG+EASE"]}
tg = [t for T in cf["target"] for t in T]
exposure["liked targets"] = {t: float((tier[tg] == t).mean()) for t in ("<20", "20-200", ">200")}

# hit rate on liked targets with 20-200 prior reviews: ratio of sums, bootstrapped over trips
def mid_hits(m):
    h, c = np.zeros(N), np.zeros(N)
    for i, T in enumerate(cf["target"]):
        for t in T:
            if tier[t] == "20-200":
                c[i] += 1; h[i] += np.mean([t in p["top"][i] for p in per[m]])
    return h, c
mid = {m: mid_hits(m) for m in ["ItemKNN", OLD, "EASE-visitor", MAIN]}
def mid_rate(m): h, c = mid[m]; return float(h.sum() / c.sum())
hm, ho, c = mid[MAIN][0], mid[OLD][0], mid[MAIN][1]
bs = (hm[boot_idx].sum(1) - ho[boot_idx].sum(1)) / c[boot_idx].sum(1)
d0 = (hm.sum() - ho.sum()) / c.sum()
mid_test = dict(diff=float(d0), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                p=float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))),
                rates={m: mid_rate(m) for m in mid}, n_targets=int(c.sum()))

secondary = {f"{a} vs {b}": paired(a, b) for a, b in PRE["secondary_family_holm"][:5]}
secondary["exposure<=200: EASE-all - LR-KG"] = boot(tail_share(MAIN) - tail_share(OLD))
secondary["mid-tail hit rate: EASE-all - LR-KG"] = mid_test
# Holm step-down over the seven secondary tests
keys = sorted(secondary, key=lambda k: secondary[k]["p"]); k_tot, running = len(keys), 0.0
for r, k in enumerate(keys):
    running = max(running, min(1.0, (k_tot - r) * secondary[k]["p"]))
    secondary[k]["p_holm"] = running

# pre-specified slices, Bonferroni 99.375% CIs (descriptive)
qpop = np.array([np.mean(np.log1p(beh.pop_vis[q])) for q in cf["query"]])
isl = np.array([pd.Series(kg.island[q]).mode()[0] for q in cf["query"]])
qlen = cf["query"].map(len).to_numpy()
t1, t2 = np.quantile(qpop, [1 / 3, 2 / 3])
masks = {"query_len=2": qlen == 2, "query_len=3-4": (qlen >= 3) & (qlen <= 4), "query_len>=5": qlen >= 5,
         "island=Oahu": isl == "Oahu", "island=neighbor": isl != "Oahu",
         "query_pop=low": qpop <= t1, "query_pop=mid": (qpop > t1) & (qpop <= t2), "query_pop=high": qpop > t2}
level = 100 - 5 / len(masks)
slices = {}
for sname, mask in masks.items():
    d = trip_mean(MAIN, "ndcg10")[mask] - trip_mean(OLD, "ndcg10")[mask]
    bi = rng.integers(0, len(d), size=(CFG["n_boot"], len(d)))
    a = (100 - level) / 2
    slices[sname] = dict(n=int(mask.sum()), **{m: float(trip_mean(m, "ndcg10")[mask].mean()) for m in [OLD, MAIN]},
                         diff=float(d.mean()), ci_bonf=[float(np.percentile(d[bi].mean(1), q)) for q in (a, 100 - a)])

cpu = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
cpu = next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("Model name")), platform.processor())
if DRY:
    print(primary, secondary, slices, exposure, sep="\n"); sys.exit("dry run: nothing saved")
save_json(dict(table=table, primary=primary, secondary=secondary, slices=slices, exposure=exposure,
               n=N, cpu=cpu, pool_size=int(len(pool)), prereg=PRE), RES / "confirm_results.json")
pickle.dump(dict(per=per, trip_index=np.sort(pick).tolist(), masks={k: v.tolist() for k, v in masks.items()}),
            open(RES / "confirm_per_trip.pkl", "wb"))
print(pd.DataFrame({k: {m: v[m]["mean"] for m in ("NDCG@10", "Recall@10", "HR@10", "Coverage@10", "ms_per_trip")}
                    | {"fit_s": v["fit_s"]} for k, v in table.items()}).T.round(4))
print("primary", primary)
for k, v in secondary.items(): print(k, {kk: v[kk] for kk in ("diff", "ci", "p", "p_holm")})
print(pd.DataFrame(slices).T)
