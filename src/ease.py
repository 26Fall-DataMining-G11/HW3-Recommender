"""EASE (Steck 2019) and the EASE-based two-stage reranker, shared by validation (07) and test run 2 (03b).

Data scope is the variable studied in run 2:
  visitor trips  : the co-visitation data the run-1 methods use (trips that ended before the cutoff)
  all reviews    : every user's reviews before the cutoff, residents included (one row per user)
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from models import cf_pool


def trip_matrix(trips, cutoff, n):
    tr = trips[trips.end < cutoff]
    rows = np.repeat(np.arange(len(tr)), tr["all"].map(len)); cols = np.concatenate(tr["all"].to_numpy())
    X = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(tr), n)); X.data[:] = 1
    return X


def user_matrix(hist, cutoff, n):
    h = hist[hist.ts < cutoff]
    u = pd.factorize(h.user)[0]
    X = sp.csr_matrix((np.ones(len(h), np.float32), (u, h.iid.to_numpy())), shape=(u.max() + 1, n)); X.data[:] = 1
    return X


class EASE:
    """Closed form: P = (X'X + lam I)^-1, B = -P / diag(P), diag(B) = 0; fit on places with >= 1 interaction.
    Ties (e.g. places outside the active set) are broken by visitor popularity, as for ItemKNN."""
    def __init__(self, X, lam, name, tie_pop):
        self.name, self.n = name, X.shape[1]
        act = np.flatnonzero(np.asarray(X.sum(0)).ravel() > 0)
        Xa = X[:, act]
        G = (Xa.T @ Xa).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += lam
        P = np.linalg.inv(G)
        B = -P / np.diag(P)[None]; B[np.diag_indices_from(B)] = 0
        self.B, self.act = B.astype(np.float32), act
        self.pos = np.full(self.n, -1); self.pos[act] = np.arange(len(act))
        self.tie = 1e-6 * np.log1p(tie_pop)

    def raw(self, Q):
        out = np.zeros(self.n); p = self.pos[np.asarray(Q)]; p = p[p >= 0]
        if len(p): out[self.act] = self.B[p].sum(0)
        return out

    def score(self, Q): return self.raw(Q) + self.tie

    def contributions(self, Q, j):
        """Per-query-place weight B[q, j]: 'because you visited q' (the EASE recommendation reason)."""
        pj = self.pos[j]
        return {int(q): (float(self.B[self.pos[q], pj]) if self.pos[q] >= 0 and pj >= 0 else 0.0) for q in Q}


class FzE:
    """Run-1 features (17) + EASE score (raw, and log rank within the pool) = 19 columns."""
    def __init__(self, fz, ease):
        self.fz, self.e, self.b = fz, ease, fz.b

    def __call__(self, Q, P, es=None):
        es = self.e.raw(Q) if es is None else es
        x = es[P]
        r = (-(x + self.e.tie[P])).argsort(kind="stable").argsort()     # same tie order as EASE scoring
        return np.hstack([self.fz(Q, P), x[:, None], np.log1p(r)[:, None]]).astype(np.float32)


def pool_of(kind, fzE, Q, es, n_cf=300, n_pop=100, n_e=300):
    """Stage 1. 'cf': run-1 pool (300 co-visited + 100 popular). 'ease': 300 top EASE + 100 popular.
    Places outside the pool keep the stage-1 score's order below the pool."""
    Q = np.asarray(Q)
    if kind == "cf":
        return cf_pool(fzE.b, Q, n_cf, n_pop)
    e = es + fzE.e.tie; e[Q] = -np.inf                                 # EASE score with its popularity tie-break
    Pe = np.argpartition(-e, n_e)[:n_e]
    Pp = np.argpartition(-fzE.b.pop_vis, n_pop)[:n_pop]
    P = np.array(sorted((set(Pe.tolist()) | set(Pp.tolist())) - set(map(int, Q))))
    base = e.copy(); base[~np.isfinite(base)] = -1
    return P, base


class RankerE:
    def __init__(self, name, idx, pool, C=1.0):
        self.name, self.idx, self.pool, self.C = name, list(idx), pool, C

    def fit(self, cache, seed=0):
        X, y = cache
        self.sc = StandardScaler().fit(X[:, self.idx])
        self.lr = LogisticRegression(C=self.C, max_iter=3000, random_state=seed).fit(self.sc.transform(X[:, self.idx]), y)
        return self

    def bind(self, fzE): self.fzE = fzE; return self

    def score(self, Q):
        Q = np.asarray(Q); es = self.fzE.e.raw(Q)
        P, base = pool_of(self.pool, self.fzE, Q, es)
        out = base - 1e6
        out[P] = self.lr.decision_function(self.sc.transform(self.fzE(Q, P, es)[:, self.idx]))
        return out


def train_cache(fzE, tr, pool):
    Xs, ys = [], []
    for Q, T in zip(tr["query"], tr["target"]):
        Q = np.asarray(Q); es = fzE.e.raw(Q)
        P, _ = pool_of(pool, fzE, Q, es)
        y = np.isin(P, T).astype(int)
        if y.sum():
            Xs.append(fzE(Q, P, es)); ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)
