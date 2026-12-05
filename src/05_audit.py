"""Post-test analysis on saved outputs (no re-scoring of the test set, no model selection).

A-a  Reason audit: sample 200 (trip, recommended place) pairs from the top-10 lists of the frozen main model and
     check every stated fact against the RAW data (addresses / ZIP codes, raw coordinates, raw categories, raw MISC,
     the trips table), not against the KG object that generated it.
A-b  Shared pattern of KG wins vs. losses over all test targets (seed 0).
A-c  A case for R3: a mid-tail target that ItemKNN finds and both rerankers push off the screen.
Writes results/audit.json.
"""
import pickle, re
import numpy as np
import pandas as pd
from common import CFG, PROC, RES, save_json
from kg import KG, Behaviour, group_of
from models import Featurizer
from reasons import Reasoner, KGF

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
te = trips[trips.split == "test"].reset_index(drop=True)
kg = KG(items); beh = Behaviour(kg, hist, trips, ms(CFG["hist_end"])); fz = Featurizer(kg, beh, CFG["near_km"])
names = items.name.fillna("?").to_numpy()
per = pickle.load(open(RES / "test_per_trip.pkl", "rb"))["per"]
MAIN = "LR-KG (ours)"
m_kg = pickle.load(open(RES / "ranker_kg_seed0.pkl", "rb")).bind(fz)
R = Reasoner(kg, beh, fz, m_kg, names)

# ---------------- independent sources ----------------
ZIP = {}  # USPS ZIP -> island (independent of the coordinate boxes used by the KG)
for isl, zs in {
    "Oahu": "96701 96706 96707 96709 96712 96717 96730 96731 96734 96744 96759 96762 96782 96786 96789 96791 96792 96795 96797",
    "Hawaii (Big Island)": "96704 96710 96718 96719 96720 96721 96725 96726 96727 96728 96737 96738 96739 96740 96743 96745 "
                           "96749 96750 96755 96760 96764 96771 96772 96773 96774 96776 96777 96778 96780 96781 96783 96785",
    "Maui": "96708 96713 96732 96733 96753 96761 96767 96768 96779 96784 96788 96790 96793",
    "Kauai": "96703 96705 96714 96715 96716 96722 96741 96746 96747 96751 96752 96754 96756 96765 96766 96769 96796",
    "Molokai": "96729 96742 96748 96757 96770", "Lanai": "96763",
}.items():
    for z in zs.split(): ZIP[z] = isl
def zip_island(i):
    a = items.address.iloc[i]
    m = re.search(r"HI\s*(\d{5})", a if isinstance(a, str) else "")
    if not m: return None
    z = m.group(1)
    return "Oahu" if z.startswith("968") else ZIP.get(z)
lat, lon = items.latitude.to_numpy(), items.longitude.to_numpy()
def hav(i, j):
    p1, p2 = np.radians(lat[i]), np.radians(lat[j]); dl = np.radians(lon[j] - lon[i])
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))
pre = trips[trips.end < ms(CFG["hist_end"])]
pre_sets = [set(a) for a in pre["all"]]
raw_group = np.array([group_of(c if isinstance(c, list) else []) for c in items.category])
trip_groups = [set(raw_group[list(s)]) for s in pre_sets]
GN = lambda g: g.replace("cafe_dessert", "cafe").replace("bar_night", "bar").replace("_", " ")
inv_g = {}
for g in set(raw_group): inv_g[GN(g)] = g
def misc_vals(i):
    m = items.MISC.iloc[i]
    return {v for vs in m.values() for v in vs} if isinstance(m, dict) else set()


def check(f, p, Q, j):
    """Returns 'true', 'false' or 'unverifiable' for one stated fact."""
    Qn = {names[q]: q for q in Q}
    if f == "same_island":
        mm = re.match(r"on (.+), like (\d+) of your (\d+) places", p)
        zj = zip_island(j); zq = [zip_island(q) for q in Q]
        if zj is None or any(z is None for z in zq): return "unverifiable"
        return "true" if zj == mm.group(1) and sum(z == zj for z in zq) == int(mm.group(2)) else "false"
    if f == "same_town":
        mm = re.match(r"in (.+), like (\d+) of your places", p); t = mm.group(1)
        has = lambda i: isinstance(items.address.iloc[i], str) and f", {t}, HI" in items.address.iloc[i]
        return "true" if has(j) and sum(has(q) for q in Q) == int(mm.group(2)) else "false"
    if f in ("log_min_km", "n_near", "near_pop"):
        mm = re.match(r"([\d.]+) km from (.+)$", p); q = Qn[mm.group(2)]
        return "true" if abs(hav(q, j) - float(mm.group(1))) <= 0.051 and hav(q, j) == min(hav(x, j) for x in Q) or \
            abs(min(hav(x, j) for x in Q) - float(mm.group(1))) <= 0.051 else "false"
    if f == "group_lift":
        mm = re.match(r"trips with (.+) places often add (.+) places", p)
        g, h = inv_g[mm.group(1)], inv_g[mm.group(2)]
        ng = sum(g in s for s in trip_groups); nh = sum(h in s for s in trip_groups)
        ngh = sum(g in s and h in s for s in trip_groups) if g != h else sum(g in s and (raw_group[list(t)] == g).sum() >= 2
                                                                         for s, t in zip(trip_groups, pre_sets))
        lift = ngh / (ng * nh / len(trip_groups)) if g != h else ngh / max(ng, 1) / (nh / len(trip_groups))
        return "true" if lift > 1 else "false"
    if f in ("cat_jacc_max", "same_group", "cat_cov"):
        mm = re.match(r"same type \((.+)\) as (.+)$", p); q = Qn[mm.group(2)]
        return "true" if raw_group[q] == raw_group[j] == inv_g[mm.group(1)] else "false"
    if f in ("cov_sum", "cov_max"):
        mm = re.match(r"visitors to (.+) also went here", p); q = Qn[mm.group(1)]
        return "true" if any(q in s and j in s for s in pre_sets) else "false"
    if f in ("log_pop_all", "log_pop_vis", "log_vis_share"):
        n_ = int(re.search(r"\((\d+) trips", p).group(1))
        return "true" if sum(j in s for s in pre_sets) == n_ else "false"
    if f == "attr_jacc":
        a = re.match(r"shares '(.+)' with your places", p).group(1)
        return "true" if a in misc_vals(j) and any(a in misc_vals(q) for q in Q) else "false"
    return "unverifiable"


rng = np.random.default_rng(CFG["seed"])
pairs = [(i, j) for i in range(1000) for j in per[MAIN][0]["top"][i]]
sample = [pairs[k] for k in rng.choice(len(pairs), 200, replace=False)]
facts, recs, examples = [], [], []
for i, j in sample:
    Q = list(te["query"][i]); out, skipped = R.reason(Q, j)
    c = m_kg.contributions(Q, j); top2 = [f for f, v in sorted(c.items(), key=lambda x: -x[1]) if v > 0][:2]
    res = [(f, p, check(f, p, Q, j)) for f, p in out]
    facts += res
    recs.append(dict(all_true=all(r[2] == "true" for r in res), any_false=any(r[2] == "false" for r in res),
                     states_top2=[f for f, _ in out] == top2, has_kg=any(f in KGF for f, _ in out)))
    if len(examples) < 12: examples.append(dict(trip=i, place=names[j], reason=res))
F = pd.DataFrame(facts, columns=["feat", "phrase", "status"])
Rr = pd.DataFrame(recs)
audit = dict(n_recs=len(Rr), n_facts=len(F), fact_status=F.status.value_counts().to_dict(),
             rec_all_true=float(Rr.all_true.mean()), rec_any_false=float(Rr.any_false.mean()),
             rec_states_top2=float(Rr.states_top2.mean()), rec_has_kg=float(Rr.has_kg.mean()),
             by_feat=F.groupby("feat").status.value_counts().unstack(fill_value=0).to_dict("index"),
             false_examples=F[F.status != "true"].head(15).values.tolist(), examples=examples)
print({k: v for k, v in audit.items() if k not in ("examples",)})

# ---------------- shared pattern of KG wins / losses (seed 0, all targets) ----------------
rk = {m: per[m][0]["ranks"] for m in ("ItemKNN", "LR-noKG", MAIN)}
rows = []
for i, (Q, T) in enumerate(zip(te["query"], te["target"])):
    maj = pd.Series(kg.island[Q]).mode()[0]
    cov = np.asarray(beh.cov[Q][:, T].sum(0)).ravel()
    for k, t in enumerate(T):
        a, b = rk[MAIN][i][k], rk["LR-noKG"][i][k]
        kind = "in" if a <= 10 < b else "out" if b <= 10 < a else None
        if kind: rows.append(dict(kind=kind, maj_island=kg.island[t] == maj, cov0=cov[k] == 0, pop=beh.pop_all[t],
                                  q_islands=len(set(kg.island[Q]))))
W = pd.DataFrame(rows)
pattern = {k: dict(n=int(len(g)), on_majority_island=float(g.maj_island.mean()), zero_covisit=float(g.cov0.mean()),
                   multi_island_query=float((g.q_islands > 1).mean()), median_pop=float(g["pop"].median()))
           for k, g in W.groupby("kind")}
print(pattern)

# ---------------- R3 case: mid-tail target ItemKNN finds, both rerankers miss ----------------
cand = []
for i, T in enumerate(te["target"]):
    for k, t in enumerate(T):
        a, b, c = rk[MAIN][i][k], rk["LR-noKG"][i][k], rk["ItemKNN"][i][k]
        if c <= 10 and a > 10 and b > 10 and 20 <= beh.pop_all[t] <= 200:
            cand.append((min(a, b) - c, i, k))
cand.sort(reverse=True)
r3 = []
for d, i, k in cand[:5]:
    Q, t = te["query"][i], te["target"][i][k]
    r3.append(dict(trip=i, query=[f"{names[q]} [{kg.group[q]}; {kg.island[q]}; {kg.town[q]}]" for q in Q],
                   target=f"{names[t]} [{kg.group[t]}; {kg.island[t]}; {kg.town[t]}; pop_all={beh.pop_all[t]:.0f}]",
                   ranks={m: per[m][0]["ranks"][i][k] for m in ("ItemKNN", "ALS-MF", "LR-noKG", MAIN)},
                   top3_KG=[f"{names[j]} (pop {beh.pop_all[j]:.0f})" for j in per[MAIN][0]["top"][i][:3]],
                   kg_contrib=m_kg.contributions(Q, t)))
print(len(cand), r3[:2])
save_json(dict(audit=audit, pattern=pattern, r3_count=len(cand), r3=r3), RES / "audit.json")
