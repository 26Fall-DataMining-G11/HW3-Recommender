"""Run-2 design, chosen on VALIDATION ONLY (the test set is not scored here).

Run 1 (03_test.py, 2026-12-03) found the place KG's gain not significant. After run 1, we asked a new question on
validation: does the *scope of behaviour data* matter more than place knowledge? Steps:
  A  stronger neighbourhood models than cosine ItemKNN, on visitor trips vs. all users' reviews:
     SKNN (Ludewig & Jannach 2018), RP3beta (Paudel et al. 2017), EASE (Steck 2019)
  B  EASE inside the two-stage reranker (pool x features), with and without the KG features
  CI paired bootstrap on validation for the comparisons pre-registered for run 2. These CIs are EXPLORATORY:
     the same validation trips chose the EASE lambdas, so they are optimistic; and the question itself was
     motivated by the run-1 test result, so run 2 is a second, disclosed pass on a reused test set.
Writes results/val_explore.json, results/val_explore_ci.json and the frozen run-2 design results/selected_v2.json.
"""
import time
import numpy as np
import pandas as pd
from common import CFG, PROC, RES, load_json, save_json
from kg import KG, Behaviour
from models import Featurizer, ItemKNN, Ranker, GROUP_IDX, build_train, evaluate, summary
from ease import trip_matrix, user_matrix, EASE, FzE, RankerE, pool_of, train_cache
import scipy.sparse as sp

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
kg = KG(items); n = kg.n
CUT, CUT_TR = ms(CFG["hist_end"]), ms(CFG["feat_end"])
beh = Behaviour(kg, hist, trips, CUT); fz = Featurizer(kg, beh, CFG["near_km"])
beh_tr = Behaviour(kg, hist, trips, CUT_TR); fz_tr = Featurizer(kg, beh_tr, CFG["near_km"])
va, tr = trips[trips.split == "val"], trips[trips.split == "train"]
B, GEO, CAT, ATTR = (GROUP_IDX[g] for g in ("behaviour", "geo", "category", "attr"))
KGI, E = GEO + CAT + ATTR, [17, 18]
tie = beh.pop_vis


class Wrap:
    def __init__(self, name, f): self.name, self.score = name, f


class RP3:
    def __init__(self, X, alpha, beta, name):
        self.name = name
        Pui = sp.diags(1 / np.maximum(np.asarray(X.sum(1)).ravel(), 1)) @ X
        Piu = sp.diags(1 / np.maximum(np.asarray(X.sum(0)).ravel(), 1)) @ X.T.tocsr()
        Pui.data **= alpha; Piu.data **= alpha
        W = (Piu @ Pui).tocsr(); W.setdiag(0); W.eliminate_zeros()
        self.W = (W @ sp.diags(np.power(np.maximum(np.asarray(X.sum(0)).ravel(), 1), -beta))).tocsr()
    def score(self, Q): return np.asarray(self.W[Q].sum(0)).ravel() + 1e-6 * np.log1p(tie)


class SKNN:
    def __init__(self, X, k, name):
        self.name, self.X, self.k, self.XT = name, X.tocsr(), k, X.T.tocsr()
        self.len = np.asarray(X.sum(1)).ravel()
    def score(self, Q):
        sim = np.asarray(self.XT[Q].sum(0)).ravel(); nz = np.flatnonzero(sim)
        if len(nz) == 0: return 1e-6 * np.log1p(tie)
        s = sim[nz] / np.sqrt(self.len[nz] * len(Q))
        if len(nz) > self.k:
            keep = np.argpartition(-s, self.k)[: self.k]; nz, s = nz[keep], s[keep]
        return np.asarray(self.X[nz].T @ s).ravel() + 1e-6 * np.log1p(tie)


res, per = {}, {}
def run(m):
    t0 = time.perf_counter(); ev = evaluate(m, va); r = summary(ev, n); r["eval_s"] = time.perf_counter() - t0
    res[m.name], per[m.name] = r, np.array(ev["ndcg"][10])
    print(f"{m.name:34s} NDCG@10={r['NDCG@10']:.4f} R@10={r['Recall@10']:.4f} cov={r['Coverage@10']:.3f}", flush=True)


# ---------------- A: neighbourhood models x data scope ----------------
Xt, Xu = trip_matrix(trips, CUT, n), user_matrix(hist, CUT, n)
print("visitor-trip matrix", Xt.shape, Xt.nnz, "| all-review matrix", Xu.shape, Xu.nnz, flush=True)
run(Wrap("ItemKNN", ItemKNN(fz).score))
for k in (100, 500, 2000):
    run(SKNN(Xt, k, f"SKNN trips k={k}"))
for a, b in ((1.0, 0.0), (1.0, 0.3), (1.0, 0.5), (0.8, 0.5), (1.0, 0.7)):
    run(RP3(Xt, a, b, f"RP3 trips a={a} b={b}"))
for a, b in ((1.0, 0.3), (1.0, 0.5)):
    run(RP3(Xu, a, b, f"RP3 users a={a} b={b}"))
ease_t = {lam: EASE(Xt, lam, f"EASE trips l={lam}", tie) for lam in (50, 200, 1000)}
for m in ease_t.values(): run(m)
ease_u = {lam: EASE(Xu, lam, f"EASE users l={lam}", tie) for lam in (200, 1000, 5000)}
for m in ease_u.values(): run(m)
lam_t = max(ease_t, key=lambda l: res[ease_t[l].name]["NDCG@10"])
lam_u = max(ease_u, key=lambda l: res[ease_u[l].name]["NDCG@10"])
print("selected lambda: trips", lam_t, "users", lam_u, flush=True)

# ---------------- B: EASE inside the reranker (training features use data < FEAT_END) ----------------
e_tr = EASE(user_matrix(hist, CUT_TR, n), lam_u, "e_tr", beh_tr.pop_vis)
fzE_tr, fzE_va = FzE(fz_tr, e_tr), FzE(fz, ease_u[lam_u])
sel1 = load_json(RES / "selected.json"); C = sel1["C"]
pool_recall = {}
for pool in ("cf", "ease"):
    pool_recall[pool] = float(np.mean([np.isin(T, pool_of(pool, fzE_va, Q, fzE_va.e.raw(Q))[0]).mean()
                                       for Q, T in zip(va["query"], va["target"])]))
    cache = train_cache(fzE_tr, tr, pool)
    print(f"pool={pool} val pool recall={pool_recall[pool]:.3f} train rows={cache[0].shape}", flush=True)
    for name, idx in [("noKG", B), ("KG", B + KGI), ("noKG+EASE", B + E), ("KG+EASE", B + KGI + E)]:
        run(RankerE(f"LR-{name} pool={pool}", idx, pool, C).fit(cache).bind(fzE_va))
save_json(dict(results=res, pool_recall=pool_recall), RES / "val_explore.json")

# ---------------- CI: paired bootstrap for the comparisons pre-registered for run 2 ----------------
cache1 = build_train(fz_tr, tr)
run(Wrap("LR-KG (run 1)", Ranker("KG", B + KGI, C).fit(fz_tr, tr, cache=cache1).bind(fz).score))
run(Wrap("LR-noKG (run 1)", Ranker("noKG", B, C).fit(fz_tr, tr, cache=cache1).bind(fz).score))
MAIN, VIS = ease_u[lam_u].name, ease_t[lam_t].name
COMP = [(MAIN, "LR-KG (run 1)"), (MAIN, VIS), (MAIN, "ItemKNN"), ("LR-KG (run 1)", "LR-noKG (run 1)"),
        ("LR-KG+EASE pool=ease", "LR-noKG+EASE pool=ease"), ("LR-noKG+EASE pool=ease", MAIN)]
rng = np.random.default_rng(CFG["seed"]); bi = rng.integers(0, len(va), (CFG["n_boot"], len(va)))
ci = {}
for a, b in COMP:
    d = per[a] - per[b]; bs = d[bi].mean(1)
    ci[f"{a} - {b}"] = dict(diff=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    print(f"{a:26s} - {b:26s} {d.mean():+.4f} CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]", flush=True)
save_json(ci, RES / "val_explore_ci.json")

# ---------------- frozen run-2 design (written BEFORE run 2; 03b_test_v2.py reads only this) ----------------
save_json(dict(
    frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    main="EASE-all", lam_all=lam_u, lam_visitor=lam_t, C=C, pool="ease",
    methods={"EASE-visitor": "EASE on visitor trips < 2019-01-01 (same data as run-1 co-visitation)",
             "EASE-all (ours)": "EASE on all users' reviews < 2019-01-01 (residents included)",
             "LR-noKG+EASE": "two-stage, EASE pool (300 EASE + 100 popular), 5 behaviour + 2 EASE features",
             "LR-KG+EASE": "same + 12 KG features"},
    reused_from_run1=["MostPop", "ItemKNN", "ALS-MF", "LR-noKG", "LR-KG (ours)"],
    preregistered_comparisons=[["EASE-all (ours)", "LR-KG (ours)"], ["EASE-all (ours)", "EASE-visitor"],
                               ["EASE-all (ours)", "ItemKNN"], ["LR-KG+EASE", "LR-noKG+EASE"],
                               ["LR-noKG+EASE", "EASE-all (ours)"]],
    val_ndcg10={k: res[k]["NDCG@10"] for k in (MAIN, VIS, "LR-KG (run 1)", "LR-noKG+EASE pool=ease", "LR-KG+EASE pool=ease")},
), RES / "selected_v2.json")
print("wrote results/selected_v2.json")
