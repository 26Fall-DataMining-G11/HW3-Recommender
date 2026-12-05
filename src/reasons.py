"""Recommendation reasons: templates filled from the model's own top positive contributions.
A relation is stated only if the fact holds in the KG / history; otherwise the next feature is tried."""
import unicodedata
import numpy as np

KGF = {"log_min_km", "same_island", "same_town", "n_near", "near_pop", "cat_jacc_max", "group_lift", "cat_cov", "same_group", "attr_jacc"}
GNAME = lambda g: g.replace("cafe_dessert", "cafe").replace("bar_night", "bar").replace("_", " ")


def clean(s):
    s = unicodedata.normalize("NFKD", str(s).replace("’", "'").replace("ʻ", "'")).encode("ascii", "ignore").decode()
    for a, b in [("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", " ")]: s = s.replace(a, b)
    return s


class Reasoner:
    def __init__(self, kg, beh, fz, model, names):
        self.kg, self.beh, self.fz, self.m, self.names = kg, beh, fz, model, names

    def phrase(self, f, Q, j):
        kg, beh, fz, names = self.kg, self.beh, self.fz, self.names
        Q = list(Q)
        if f == "same_island":
            n_ = sum(kg.island[q] == kg.island[j] for q in Q)
            return f"on {kg.island[j]}, like {n_} of your {len(Q)} places" if n_ else None
        if f == "same_town":
            n_ = sum(kg.town[q] == kg.town[j] for q in Q)
            return f"in {kg.town[j]}, like {n_} of your places" if n_ and kg.town[j] != "unknown" else None
        if f in ("log_min_km", "n_near", "near_pop"):
            d = np.array([kg.dist_km(q, [j])[0] for q in Q]); q = Q[int(d.argmin())]
            return f"{d.min():.1f} km from {names[q]}" if d.min() < 5 else None
        if f == "group_lift":
            q = max(Q, key=lambda q: fz.Lg[fz.gi[q], fz.gi[j]])
            return f"trips with {GNAME(kg.group[q])} places often add {GNAME(kg.group[j])} places"
        if f in ("cat_jacc_max", "same_group", "cat_cov"):
            same = [q for q in Q if kg.group[q] == kg.group[j]]
            return f"same type ({GNAME(kg.group[j])}) as {names[same[0]]}" if same else None
        if f in ("cov_sum", "cov_max"):
            c = [beh.cov[q, j] for q in Q]
            return f"visitors to {names[Q[int(np.argmax(c))]]} also went here" if max(c) > 0 else None
        if f in ("log_pop_all", "log_pop_vis", "log_vis_share"):
            return f"popular with visitors ({int(beh.pop_vis[j])} trips before 2019)"
        if f == "attr_jacc":
            shared = set(kg.A[j].indices) & set(np.concatenate([kg.A[q].indices for q in Q]))
            inv = {v: k for k, v in kg.attr_vocab.items()}
            return f"shares '{inv[min(shared)].split(':')[1]}' with your places" if shared else None
        return None

    def reason(self, Q, j, k=2):
        c = self.m.contributions(Q, j)
        out, skipped = [], 0
        for f, v in sorted(c.items(), key=lambda x: -x[1]):
            if v <= 0 or len(out) == k: break
            p = self.phrase(f, Q, j)
            if p is None: skipped += 1; continue
            if p not in [x[1] for x in out]: out.append((f, p))
        return out, skipped
