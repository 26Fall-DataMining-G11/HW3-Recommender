"""Validation-only diagnostics behind two design decisions (no test data).

D-a  Training the reranker on sampled negatives vs. on the full stage-1 pool.
     Sampled negatives = 30 from the top-200 co-visited places, 30 from the 200 nearest places, 30 by popularity
     (a common "hard negative" recipe). Ranking is then done over the full candidate set.
D-b  Redundancy between co-visitation and geography: inside the stage-1 pool, how strongly does the co-visitation
     score already track distance and island?
Writes results/val_diagnostics.json.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import CFG, PROC, RES, save_json
from kg import KG, Behaviour
from models import Featurizer, GROUP_IDX, cf_pool, evaluate, summary, ItemKNN

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
kg = KG(items)
fz_tr = Featurizer(kg, Behaviour(kg, hist, trips, ms(CFG["feat_end"])), CFG["near_km"])
fz = Featurizer(kg, Behaviour(kg, hist, trips, ms(CFG["hist_end"])), CFG["near_km"])
tr, va = trips[trips.split == "train"], trips[trips.split == "val"]
B = GROUP_IDX["behaviour"]; ALL = sum(GROUP_IDX.values(), [])
rng = np.random.default_rng(CFG["seed"])
p = fz_tr.b.pop_vis + 1; p = p / p.sum()
Xs, ys = [], []
for Q, T in zip(tr["query"], tr["target"]):
    ex = set(Q) | set(T)
    cs = np.asarray(fz_tr.b.cov[Q].sum(0)).ravel()
    near = np.argsort(np.min([kg.dist_km(q) for q in Q], 0))[:200]
    neg = np.concatenate([rng.choice(np.argsort(-cs)[:200], 30), rng.choice(near, 30), rng.choice(kg.n, 30, p=p)])
    neg = [j for j in set(neg.tolist()) if j not in ex]
    Xs.append(fz_tr(Q, list(T) + neg)); ys += [1] * len(T) + [0] * len(neg)
X, y = np.vstack(Xs), np.array(ys)

class Sampled:
    def __init__(self, idx):
        self.idx = idx; self.sc = StandardScaler().fit(X[:, idx])
        self.lr = LogisticRegression(C=CFG.get("C", 1.0), max_iter=3000).fit(self.sc.transform(X[:, idx]), y)
    def score(self, Q):  # same two-stage scoring as the main method, only the training data differ
        P, cs = cf_pool(fz.b, Q); out = cs - 1e6
        out[P] = self.lr.decision_function(self.sc.transform(fz(Q, P)[:, self.idx])); return out

out = {}
for name, idx in [("sampled-noKG", B), ("sampled-KG", ALL), ("sampled-noKG+geo", B + GROUP_IDX["geo"])]:
    m = Sampled(idx); out[name] = summary(evaluate(m, va), kg.n)["NDCG@10"]
    if name == "sampled-KG":
        out["sampled-KG_coef_log_min_km"] = float(m.lr.coef_.ravel()[idx.index(5)])
    print(name, out[name], flush=True)

# D-b redundancy
rho, same_isl_top = [], []
for Q in va["query"].head(1000):
    P, cs = cf_pool(fz.b, Q)
    F = fz(Q, P)
    rho.append(spearmanr(F[:, 3], F[:, 5]).statistic)
    top = P[np.argsort(-cs[P])[:10]]
    maj = pd.Series(kg.island[Q]).mode()[0]
    same_isl_top.append(np.mean(kg.island[top] == maj))
out["spearman_cov_vs_logdist_in_pool"] = float(np.nanmean(rho))
out["itemknn_top10_share_on_query_majority_island"] = float(np.mean(same_isl_top))
print(out)
save_json(out, RES / "val_diagnostics.json")

# D-c  Does the comparison handicap the KG by keeping it out of retrieval?
#      Add KG-based retrieval to stage 1 (the 100 most popular places within 5 km of any query place),
#      shared by both rerankers, and re-run both on validation.
from models import Ranker

def geo_pool(beh, Q):
    P, cs = cf_pool(beh, Q)
    D = np.min([kg.dist_km(q) for q in Q], 0)
    s = np.where(D < 5, np.log1p(beh.pop_vis), -1.0); s[Q] = -1
    extra = np.argpartition(-s, 100)[:100]
    return np.array(sorted(set(P.tolist()) | set(int(j) for j in extra if s[j] >= 0))), cs

class GeoPoolRanker(Ranker):
    def score(self, Q):
        P, cs = geo_pool(self.fz.b, Q); out = cs - 1e6
        out[P] = self.lr.decision_function(self.sc.transform(self.fz(Q, P)[:, self.idx])); return out

Xg, yg = [], []
for Q, T in zip(tr["query"], tr["target"]):
    P, _ = geo_pool(fz_tr.b, Q); lab = np.isin(P, T).astype(int)
    if lab.sum(): Xg.append(fz_tr(Q, P)); yg.append(lab)
cache_g = (np.vstack(Xg), np.concatenate(yg))
out["geo_pool_recall_val"] = float(np.mean([np.isin(T, geo_pool(fz.b, Q)[0]).mean() for Q, T in zip(va["query"], va["target"])]))
out["cf_pool_recall_val"] = float(np.mean([np.isin(T, cf_pool(fz.b, Q)[0]).mean() for Q, T in zip(va["query"], va["target"])]))
for name, idx in [("geopool-noKG", B), ("geopool-KG", ALL)]:
    m = GeoPoolRanker(name, idx, 1.0).fit(fz_tr, tr, cache=cache_g).bind(fz)
    out[name] = summary(evaluate(m, va), kg.n)["NDCG@10"]; print(name, out[name], flush=True)
print(out)
save_json(out, RES / "val_diagnostics.json")
