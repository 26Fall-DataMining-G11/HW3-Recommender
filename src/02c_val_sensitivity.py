"""Post-test sensitivity checks on the VALIDATION trips only (the test set is never touched here).

S-a  Stage-1 pool size: n_cf co-visited + n_pop popular places. Both rerankers are retrained on each pool
     (the training pool must match the inference pool) and scored on validation.
S-b  The 'near' radius used by n_near (number of query places within r km of the candidate).
Writes results/val_sensitivity.json.
"""
import time
import numpy as np
import pandas as pd
import models
from common import CFG, PROC, RES, load_json, save_json
from kg import KG, Behaviour
from models import Featurizer, Ranker, GROUP_IDX, evaluate, summary

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
sel = load_json(RES / "selected.json"); C = sel["C"]
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
kg = KG(items)
beh_tr, beh = Behaviour(kg, hist, trips, ms(CFG["feat_end"])), Behaviour(kg, hist, trips, ms(CFG["hist_end"]))
tr, va = trips[trips.split == "train"], trips[trips.split == "val"]
B = GROUP_IDX["behaviour"]; ALL = sum(GROUP_IDX.values(), [])
orig_pool = models.cf_pool


def run(n_cf, n_pop, near_km=CFG["near_km"], variants=(("noKG", B), ("KG", ALL))):
    models.cf_pool = lambda b, Q, n_cf=n_cf, n_pop=n_pop: orig_pool(b, Q, n_cf, n_pop)
    fz_tr, fz = Featurizer(kg, beh_tr, near_km), Featurizer(kg, beh, near_km)
    cache = models.build_train(fz_tr, tr)
    P = [models.cf_pool(beh, Q)[0] for Q in va["query"]]
    r = dict(n_cf=n_cf, n_pop=n_pop, near_km=near_km,
             pool_recall=float(np.mean([np.isin(T, p).mean() for T, p in zip(va["target"], P)])),
             pool_size=float(np.mean([len(p) for p in P])))
    for name, idx in variants:
        m = Ranker(name, idx, C).fit(fz_tr, tr, cache=cache).bind(fz)
        s = summary(evaluate(m, va), kg.n)
        r[f"{name}_ndcg10"], r[f"{name}_ms"] = s["NDCG@10"], s["ms_per_trip"]
    print(r, flush=True)
    return r


out = dict(pool=[], near=[])
for n_cf, n_pop in [(100, 100), (200, 100), (300, 100), (500, 100), (800, 100), (300, 0), (300, 200)]:
    out["pool"].append(run(n_cf, n_pop))
    save_json(out, RES / "val_sensitivity.json")
for r in (0.5, 1.0, 5.0):
    out["near"].append(run(300, 100, r, variants=(("KG", ALL),)))
    save_json(out, RES / "val_sensitivity.json")
models.cf_pool = orig_pool
print("done")
