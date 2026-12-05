"""Step 3: features, recommenders, metrics. Every method ranks the same full candidate set
(all places, minus the places already in the query) and is scored with the same metrics."""
import time
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

FEATS = [
    # behaviour (history interactions only; available to every method)
    ("log_pop_vis", "behaviour"), ("log_pop_all", "behaviour"), ("log_vis_share", "behaviour"),
    ("cov_sum", "behaviour"), ("cov_max", "behaviour"),
    # KG: geography
    ("log_min_km", "geo"), ("same_island", "geo"), ("same_town", "geo"), ("n_near", "geo"),
    # KG: categories
    ("cat_jacc_max", "category"), ("group_lift", "category"), ("cat_cov", "category"), ("same_group", "category"),
    # KG: attributes
    ("attr_jacc", "attr"), ("price_known", "attr"), ("price_absdiff", "attr"),
    # KG geo x behaviour interaction: popular AND close (added after linear-model diagnostics on validation)
    ("near_pop", "geo"),
]
NAMES = [f for f, _ in FEATS]
GROUP_IDX = {g: [i for i, (_, gg) in enumerate(FEATS) if gg == g] for g in ("behaviour", "geo", "category", "attr")}


class Featurizer:
    def __init__(self, kg, beh, near_km=2.0):
        self.kg, self.b, self.near = kg, beh, near_km
        isl = {k: i for i, k in enumerate(sorted(set(kg.island)))}
        self.isl = np.array([isl[x] for x in kg.island])
        tw = {k: i for i, k in enumerate(sorted(set(kg.town)))}
        self.tw = np.array([tw[x] for x in kg.town])
        gv = kg.group_vocab
        self.gi = np.array([gv[x] for x in kg.group])
        self.Lg = np.log(beh.g_lift + 0.05)
        self.base = np.stack([np.log1p(beh.pop_vis), np.log1p(beh.pop_all), np.log(beh.vis_share)], 1).astype(np.float32)

    def __call__(self, Q, cand=None):
        """Feature matrix for query places Q against all places (or the subset cand)."""
        kg, b = self.kg, self.b
        idx = np.arange(kg.n) if cand is None else np.asarray(cand)
        Q = np.asarray(Q)
        F = np.zeros((len(idx), len(FEATS)), np.float32)
        F[:, 0:3] = self.base[idx]
        cv = b.cov[Q][:, idx]
        F[:, 3] = np.asarray(cv.sum(0)).ravel()
        F[:, 4] = cv.max(0).toarray().ravel() if cv.nnz else 0
        D = np.stack([kg.dist_km(q, idx) for q in Q])
        F[:, 5] = np.log1p(D.min(0))
        F[:, 6] = (self.isl[idx][None] == self.isl[Q][:, None]).mean(0)
        F[:, 7] = (self.tw[idx][None] == self.tw[Q][:, None]).mean(0)
        F[:, 8] = (D < self.near).sum(0)
        Ci = kg.C[idx]
        inter = (Ci @ kg.C[Q].T).toarray()
        den = kg.c_size[idx][:, None] + kg.c_size[Q][None] - inter
        F[:, 9] = np.where(den > 0, inter / np.maximum(den, 1e-9), 0).max(1)
        F[:, 10] = self.Lg[self.gi[Q]][:, self.gi[idx]].mean(0)
        v = np.asarray(kg.C[Q].sum(0)).ravel()
        w = b.c_cos @ v
        F[:, 11] = (Ci @ w) / np.maximum(kg.c_size[idx], 1)
        F[:, 12] = (self.gi[idx][None] == self.gi[Q][:, None]).mean(0)
        u = (np.asarray(kg.A[Q].sum(0)).ravel() > 0).astype(np.float32)
        ia = kg.A[idx] @ u
        F[:, 13] = ia / (kg.a_size[idx] + u.sum() - ia + 1e-6)
        qp = kg.price[Q][kg.price[Q] > 0]
        known = (kg.price[idx] > 0) & (len(qp) > 0)
        F[:, 14] = known
        F[:, 15] = np.where(known, np.abs(kg.price[idx] - (qp.mean() if len(qp) else 0)), 0)
        # heavy-tailed counts -> log scale for a linear model
        F[:, 3] = np.log1p(100 * F[:, 3]); F[:, 4] = np.log1p(100 * F[:, 4]); F[:, 8] = np.log1p(F[:, 8])
        F[:, 16] = F[:, 1] * np.exp(-np.expm1(F[:, 5]) / 2.0)
        return F


# ---------------- recommenders ----------------
class MostPop:
    name = "MostPop"
    def __init__(self, fz): self.s = fz.b.pop_vis.astype(np.float64)
    def score(self, Q): return self.s.copy()


class ItemKNN:
    """Trip co-visitation CF (cosine), ties broken by visitor popularity."""
    name = "ItemKNN"
    def __init__(self, fz): self.fz = fz
    def score(self, Q):
        b = self.fz.b
        return np.asarray(b.cov[Q].sum(0)).ravel() + 1e-6 * np.log1p(b.pop_vis)


class ALS:
    """Implicit-feedback MF on all history reviews; the trip's query is folded in as a new user."""
    name = "ALS-MF"
    def __init__(self, hist, cutoff_ms, n_items, factors=64, reg=0.05, alpha=1.0, seed=0):
        from implicit.als import AlternatingLeastSquares
        h = hist[hist.ts < cutoff_ms]
        uid = {u: i for i, u in enumerate(h.user.unique())}
        X = sp.csr_matrix((np.full(len(h), alpha, np.float32), (h.user.map(uid).to_numpy(), h.iid.to_numpy())),
                          shape=(len(uid), n_items))
        self.m = AlternatingLeastSquares(factors=factors, regularization=reg, iterations=15, random_state=seed,
                                         calculate_training_loss=False)
        self.m.fit(X, show_progress=False)
        self.n, self.alpha = n_items, alpha
        self.V = np.asarray(self.m.item_factors)
    def score(self, Q):
        row = sp.csr_matrix((np.full(len(Q), self.alpha, np.float32), (np.zeros(len(Q), int), Q)), shape=(1, self.n))
        u = self.m.recalculate_user(0, row)
        return self.V @ np.asarray(u).ravel()


def cf_pool(beh, Q, n_cf=300, n_pop=100):
    """Stage 1 (shared by every reranker; behaviour only, no KG): top co-visited + top popular places.
    Returns the pool and the ItemKNN score used to order everything outside the pool."""
    cs = np.asarray(beh.cov[Q].sum(0)).ravel() + 1e-6 * np.log1p(beh.pop_vis)
    cs[Q] = -1
    P = set(np.argpartition(-cs, n_cf)[:n_cf].tolist()) | set(np.argpartition(-beh.pop_vis, n_pop)[:n_pop].tolist())
    P -= set(int(q) for q in Q)
    return np.array(sorted(P)), cs


class Ranker:
    """Stage 2: logistic-regression reranker over a chosen subset of features.
    Trained on *every* pool candidate of each training trip (no negative sampling), so the training
    distribution matches inference. Places outside the pool keep their ItemKNN order below the pool."""
    def __init__(self, name, feat_idx, C=0.1):
        self.name, self.idx, self.C = name, list(feat_idx), C

    def fit(self, fz_train, train_trips, n_items=None, seed=0, cache=None):
        if cache is None:
            cache = build_train(fz_train, train_trips)
        X, y = cache
        X = X[:, self.idx]
        self.sc = StandardScaler().fit(X)
        self.lr = LogisticRegression(C=self.C, max_iter=3000, random_state=seed).fit(self.sc.transform(X), y)
        return self

    def bind(self, fz):
        self.fz = fz
        return self

    def score(self, Q):
        P, cs = cf_pool(self.fz.b, Q)
        out = cs - 1e6
        out[P] = self.lr.decision_function(self.sc.transform(self.fz(Q, P)[:, self.idx]))
        return out

    def contributions(self, Q, j):
        """Per-feature contribution (standardised value x weight) for place j: the recommendation reason."""
        x = self.fz(Q, [j])[0, self.idx]
        return dict(zip([NAMES[i] for i in self.idx], (self.sc.transform(x[None])[0] * self.lr.coef_.ravel()).round(3)))


def build_train(fz_train, train_trips):
    Xs, ys = [], []
    for Q, T in zip(train_trips["query"], train_trips["target"]):
        P, _ = cf_pool(fz_train.b, Q)
        y = np.isin(P, T).astype(int)
        if y.sum() == 0:
            continue
        Xs.append(fz_train(Q, P)); ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


# ---------------- evaluation ----------------
def evaluate(model, trips, Kmax=20, rank_cap=5000):
    """Returns per-trip metrics, top-K lists and the rank of every target (1-based, capped)."""
    out = dict(recall={k: [] for k in (5, 10, 20)}, ndcg={k: [] for k in (5, 10, 20)}, hr10=[], top=[], ranks=[], secs=0.0)
    disc = 1 / np.log2(np.arange(2, Kmax + 2))
    t0 = time.perf_counter()
    for Q, T in zip(trips["query"], trips["target"]):
        s = model.score(Q).astype(np.float64)
        s[Q] = -np.inf
        top = np.argpartition(-s, Kmax)[:Kmax]
        top = top[np.argsort(-s[top], kind="stable")]
        Ts = set(T)
        hit = np.array([t in Ts for t in top])
        for k in (5, 10, 20):
            out["recall"][k].append(hit[:k].sum() / len(Ts))
            ideal = disc[: min(k, len(Ts))].sum()
            out["ndcg"][k].append((hit[:k] * disc[:k]).sum() / ideal)
        out["hr10"].append(float(hit[:10].any()))
        st = s[T]
        out["ranks"].append([int(min((s > v).sum() + 1, rank_cap)) for v in st])
        out["top"].append(top[:10].tolist())
    out["secs"] = time.perf_counter() - t0
    return out


def summary(ev, n_items):
    r = {f"Recall@{k}": float(np.mean(v)) for k, v in ev["recall"].items()}
    r.update({f"NDCG@{k}": float(np.mean(v)) for k, v in ev["ndcg"].items()})
    r["HR@10"] = float(np.mean(ev["hr10"]))
    rec = [i for t in ev["top"] for i in t]
    r["Coverage@10"] = len(set(rec)) / n_items
    r["ms_per_trip"] = 1000 * ev["secs"] / len(ev["top"])
    return r
