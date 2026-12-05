"""Step 2: build the place knowledge graph from static metadata, and history-only behaviour statistics.

KG triples (all from metadata; no review counts / ratings scraped in 2021):
  (place, located_on, island)   from coordinates
  (place, in_town, town)        from the address string
  (place, has_category, cat)    Google categories (lower-cased)
  (cat, subtype_of, group)      13 coarse groups by keyword rules (food, beach, hike, ...)
  (place, has_attr, key:value)  MISC attributes, e.g. "Crowd:Tourists", "Offerings:Quick bite"
  (place, price, $..$$$$)
  (place, near, place)          haversine distance < near_km (computed on the fly)
"""
import re
from collections import Counter
import numpy as np
import pandas as pd
import scipy.sparse as sp

ISLANDS = {  # (lat_min, lat_max, lon_min, lon_max)
    "Kauai": (21.7, 22.4, -160.0, -159.2), "Niihau": (21.7, 22.1, -160.3, -160.0),
    "Oahu": (21.2, 21.8, -158.4, -157.6), "Molokai": (21.0, 21.3, -157.35, -156.7),
    "Lanai": (20.7, 20.95, -157.1, -156.8), "Maui": (20.55, 21.05, -156.72, -155.95),
    "Hawaii (Big Island)": (18.8, 20.35, -156.1, -154.7),
}
GROUPS = [  # first matching rule wins
    ("lodging", r"hotel|resort|motel|hostel|lodging|vacation|condominium|inn\b|bed & breakfast|campground"),
    ("beach", r"beach|surf|snorkel|diving|scuba|boat|cruise|kayak|marina"),
    ("nature", r"park|hiking|trail|garden|nature|lookout|scenic|waterfall|volcano|state park|national park"),
    ("attraction", r"tourist attraction|museum|historical|memorial|landmark|aquarium|zoo|monument|tour|amusement|farm|art gallery|church|temple"),
    ("cafe_dessert", r"cafe|coffee|bakery|dessert|ice cream|shave ice|juice|donut|tea"),
    ("bar_night", r"\bbar\b|pub|brewery|night club|lounge|winery|wine"),
    ("food", r"restaurant|food|grill|pizza|sushi|ramen|poke|bbq|barbecue|diner|deli|sandwich|burger|taco|noodle|steak|seafood|buffet|eatery"),
    ("shopping", r"store|shop|mall|market|boutique|outlet|supermarket|grocery"),
    ("fitness_spa", r"gym|fitness|spa|yoga|massage|golf"),
    ("transport", r"airport|car rental|gas station|parking|bus|ferry|transit"),
    ("health", r"doctor|dentist|clinic|hospital|pharmacy|medical|physician|veterinar"),
    ("service", r"repair|salon|bank|insurance|real estate|contractor|school|office|service|agency|attorney|church"),
]


def island_of(lat, lon):
    for k, (a, b, c, d) in ISLANDS.items():
        if a <= lat <= b and c <= lon <= d:
            return k
    return "other"


def town_of(addr):
    m = re.search(r",\s*([^,]+),\s*HI\s*\d{5}", addr if isinstance(addr, str) else "")
    return m.group(1).strip() if m else "unknown"


def group_of(cats):
    s = " ".join(cats).lower()
    for g, pat in GROUPS:
        if re.search(pat, s):
            return g
    return "other"


def onehot(lists, n_rows, min_count=1):
    cnt = Counter(v for l in lists for v in l)
    vocab = {v: j for j, v in enumerate(sorted(k for k, c in cnt.items() if c >= min_count))}
    rows, cols = [], []
    for i, l in enumerate(lists):
        for v in set(l):
            if v in vocab:
                rows.append(i); cols.append(vocab[v])
    M = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_rows, len(vocab)))
    return M, vocab


class KG:
    """Static place graph. Nothing here depends on time."""

    def __init__(self, items: pd.DataFrame):
        self.n = len(items)
        self.lat = np.radians(items.latitude.to_numpy())
        self.lon = np.radians(items.longitude.to_numpy())
        self.island = np.array([island_of(a, b) for a, b in zip(items.latitude, items.longitude)])
        self.town = np.array([town_of(a) for a in items.address])
        cats = [[c.lower() for c in (x or [])] for x in items.category]
        self.group = np.array([group_of(c) for c in cats])
        self.C, self.cat_vocab = onehot(cats, self.n, min_count=3)
        attrs = []
        for m in items.MISC:
            a = []
            if isinstance(m, dict):
                for k, vs in m.items():
                    a += [f"{k}:{v}" for v in vs]
            attrs.append(a)
        self.A, self.attr_vocab = onehot(attrs, self.n, min_count=10)
        pr = items.price.fillna("").astype(str).str.len().to_numpy()  # "$$" -> 2, "" -> 0
        self.price = pr
        self.G, self.group_vocab = onehot([[g] for g in self.group], self.n)
        self.c_size = np.asarray(self.C.sum(1)).ravel()
        self.a_size = np.asarray(self.A.sum(1)).ravel()

    def dist_km(self, i, js=None):
        """Haversine distance from place i to all places (or js)."""
        lat2, lon2 = (self.lat, self.lon) if js is None else (self.lat[js], self.lon[js])
        dlat, dlon = lat2 - self.lat[i], lon2 - self.lon[i]
        h = np.sin(dlat / 2) ** 2 + np.cos(self.lat[i]) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        return 2 * 6371 * np.arcsin(np.sqrt(h))

    def triples(self, i, names):
        """Human-readable triples of one place (for the paper's processed example)."""
        inv_c = {j: v for v, j in self.cat_vocab.items()}
        inv_a = {j: v for v, j in self.attr_vocab.items()}
        out = [(names[i], "located_on", self.island[i]), (names[i], "in_town", self.town[i])]
        out += [(names[i], "has_category", inv_c[j]) for j in self.C[i].indices]
        out += [(inv_c[j], "subtype_of", self.group[i]) for j in self.C[i].indices[:1]]
        out += [(names[i], "has_attr", inv_a[j]) for j in self.A[i].indices]
        if self.price[i]:
            out.append((names[i], "price", "$" * self.price[i]))
        d = self.dist_km(i)
        nn = [j for j in np.argsort(d)[1:4] if d[j] < 2.0]
        out += [(names[i], "near", f"{names[j]} ({d[j]:.1f} km)") for j in nn]
        return out


class Behaviour:
    """History statistics computed only from reviews with ts < cutoff and trips that ended before it."""

    def __init__(self, kg: KG, hist: pd.DataFrame, trips: pd.DataFrame, cutoff_ms: int):
        n = kg.n
        h = hist[hist.ts < cutoff_ms]
        self.pop_all = np.bincount(h.iid, minlength=n).astype(np.float32)
        tr = trips[(trips.end < cutoff_ms)]
        rows, cols = [], []
        for k, its in enumerate(tr["all"]):
            rows += [k] * len(its); cols += its
        X = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(tr), n))
        X.data[:] = 1
        self.pop_vis = np.asarray(X.sum(0)).ravel()
        # visitor share: how much of a place's history audience are visitors (behaviour, not KG)
        self.vis_share = (self.pop_vis + 1) / (self.pop_all + 10)
        # item-item co-visitation within trips (cosine)
        co = (X.T @ X).tocsr(); co.setdiag(0); co.eliminate_zeros()
        norm = np.sqrt(self.pop_vis + 1)
        self.cov = sp.diags(1 / norm) @ co @ sp.diags(1 / norm)
        self.cov = self.cov.tocsr()
        # KG-lifted co-visitation: transitions between coarse groups and between categories.
        # These generalise to places with few or no co-visits (long tail), because they live on KG nodes.
        Xg = X @ kg.G
        Xg.data[:] = 1
        gg = (Xg.T @ Xg).toarray(); gp = np.diag(gg).copy()
        self.g_lift = gg / (np.outer(gp, gp) / max(len(tr), 1) + 1e-9)  # lift between groups
        Xc = X @ kg.C
        Xc.data[:] = 1
        cc = (Xc.T @ Xc).tocsr().astype(np.float32); cp = np.asarray(Xc.sum(0)).ravel()
        cn = np.sqrt(cp + 1)
        self.c_cos = (sp.diags(1 / cn) @ cc @ sp.diags(1 / cn)).tocsr()
        self.c_cos.setdiag(0)
        self.n_trips = len(tr)
