"""Step 4: choose every setting on the validation trips only (test trips are never scored here).

Grid: ALS factors x regularisation; reranker C; reranker family (LR vs LightGBM LambdaRank).
Selection metric: NDCG@10. Writes results/val_grid.json, results/selected.json.
"""
import sys, time
import numpy as np
import pandas as pd
from common import CFG, PROC, RES, save_json
from kg import KG, Behaviour
from models import Featurizer, MostPop, ItemKNN, ALS, Ranker, GROUP_IDX, build_train, cf_pool, evaluate, summary

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
quick = "--quick" in sys.argv

t0 = time.perf_counter(); kg = KG(items); t_kg = time.perf_counter() - t0
t0 = time.perf_counter(); beh_tr = Behaviour(kg, hist, trips, ms(CFG["feat_end"])); t_beh = time.perf_counter() - t0
beh = Behaviour(kg, hist, trips, ms(CFG["hist_end"]))
fz_tr, fz = Featurizer(kg, beh_tr, CFG["near_km"]), Featurizer(kg, beh, CFG["near_km"])
tr, va = trips[trips.split == "train"], trips[trips.split == "val"]
if quick:
    tr, va = tr.head(800), va.head(300)
n = kg.n
t0 = time.perf_counter(); cache = build_train(fz_tr, tr); t_feat = time.perf_counter() - t0
pool_recall = float(np.mean([np.isin(T, cf_pool(beh, Q)[0]).mean() for Q, T in zip(va["query"], va["target"])]))
print(f"train rows {cache[0].shape}, positive rate {cache[1].mean():.4f}, val pool recall {pool_recall:.3f}")

B, GEO, CAT, ATTR = (GROUP_IDX[g] for g in ("behaviour", "geo", "category", "attr"))
res = {}

def run(key, model):
    res[key] = summary(evaluate(model, va), n)
    print(f"{key:34s} NDCG@10={res[key]['NDCG@10']:.4f} R@10={res[key]['Recall@10']:.4f} cov={res[key]['Coverage@10']:.3f}", flush=True)

run("MostPop", MostPop(fz))
run("ItemKNN", ItemKNN(fz))
for f in ([32] if quick else [32, 64, 128]):
    for reg in ([0.01] if quick else [0.01, 0.1]):
        run(f"ALS f={f} reg={reg}", ALS(hist, ms(CFG["hist_end"]), n, factors=f, reg=reg, seed=0))
for C in ([0.1] if quick else [0.01, 0.1, 1.0]):
    run(f"LR-noKG C={C}", Ranker("noKG", B, C).fit(fz_tr, tr, cache=cache).bind(fz))
    run(f"LR-KG C={C}", Ranker("KG", B + GEO + CAT + ATTR, C).fit(fz_tr, tr, cache=cache).bind(fz))

best = lambda p: max([k for k in res if k.startswith(p)], key=lambda k: res[k]["NDCG@10"])
C = float(best("LR-KG ").split("C=")[1])
for name, idx in [("-geo", B + CAT + ATTR), ("-category", B + GEO + ATTR), ("-attr", B + GEO + CAT)]:
    run(f"Ablation KG{name} C={C}", Ranker(name, idx, C).fit(fz_tr, tr, cache=cache).bind(fz))

# Reranker family check: a more flexible LambdaRank model on the same pool and features.
import lightgbm as lgb
class LGBRanker(Ranker):
    def fit(self, fz_train, train_trips, cache=None, leaves=7, n_est=150):
        groups = []
        for Q, T in zip(train_trips["query"], train_trips["target"]):
            P, _ = cf_pool(fz_train.b, Q)
            if np.isin(P, T).any(): groups.append(len(P))
        self.m = lgb.LGBMRanker(objective="lambdarank", n_estimators=n_est, learning_rate=0.05, num_leaves=leaves,
                                min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                random_state=0, verbose=-1).fit(cache[0][:, self.idx], cache[1], group=groups)
        return self
    def score(self, Q):
        P, cs = cf_pool(self.fz.b, Q); out = cs - 1e6
        out[P] = self.m.predict(self.fz(Q, P)[:, self.idx]); return out
for leaves, n_est in ([(7, 150)] if quick else [(7, 150), (15, 300)]):
    run(f"LGB-noKG l={leaves} n={n_est}", LGBRanker("lgb", B).fit(fz_tr, tr, cache=cache, leaves=leaves, n_est=n_est).bind(fz))
    run(f"LGB-KG l={leaves} n={n_est}", LGBRanker("lgb", B + GEO + CAT + ATTR).fit(fz_tr, tr, cache=cache, leaves=leaves, n_est=n_est).bind(fz))

sel = dict(als=best("ALS"), C=C, reranker="LR",
           val_pool_recall=pool_recall, train_rows=int(cache[0].shape[0]), train_pos_rate=float(cache[1].mean()),
           build_secs=dict(kg=t_kg, behaviour=t_beh, train_features=t_feat))
print(sel)
if not quick:
    save_json(res, RES / "val_grid.json"); save_json(sel, RES / "selected.json")
