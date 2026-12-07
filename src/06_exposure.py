"""Post-test exposure analysis on saved outputs (no re-scoring of the test set, no model selection).

Which places do the recommenders give screen time to, compared with the places test visitors liked?
- Exposure of a place at rank k of a top-10 list: 1/log2(k+1) (the position model behind NDCG@10),
  summed over the 5,000 test trips and averaged over the saved seeds of each method.
- Reference ("demand"): the held-out targets of the same trips (rating >= 4), one unit per target.
- Ratio = exposure share / target share per popularity tier and per island (> 1: over-exposed).
- Concentration: Gini of exposure over all places, and how many places receive half of all exposure.
- Paired bootstrap over trips for LR-KG minus LR-noKG in the share of exposure given to places with
  <= 200 pre-2019 reviews.
Writes results/exposure.json and paper/figures/exposure.pdf.
"""
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import CFG, PROC, RES, FIG, save_json
from kg import KG, Behaviour

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
items, hist, trips = (pd.read_pickle(PROC / f) for f in ("items.pkl", "hist.pkl", "trips.pkl"))
te = trips[trips.split == "test"].reset_index(drop=True)
kg = KG(items); beh = Behaviour(kg, hist, trips, ms(CFG["hist_end"]))
per = pickle.load(open(RES / "test_per_trip.pkl", "rb"))["per"]
MAIN = "LR-KG (ours)"
METHODS = ["MostPop", "ALS-MF", "ItemKNN", "LR-noKG", MAIN]
n, N = kg.n, len(te)
assert all(len(per[m][0]["top"]) == N for m in METHODS)
assert all(len(r) == len(T) for r, T in zip(per[MAIN][0]["ranks"], te["target"]))

TIERS = ["<20", "20-200", ">200"]                       # same buckets as the paper's target slices
tier = np.array(pd.cut(beh.pop_all, [-1, 19.5, 200.5, 1e12], labels=TIERS).astype(str))
ISL = ["Oahu", "Maui", "Hawaii (Big Island)", "Kauai", "Molokai", "Lanai"]
pos_w = 1 / np.log2(np.arange(2, 12))                   # ranks 1..10


def item_exposure(m):
    """Exposure per place (summed over trips, mean over seeds) and per trip x tier (mean over seeds)."""
    e_item, e_trip = np.zeros(n), np.zeros((N, len(TIERS)))
    for run in per[m]:
        top = np.array(run["top"])                       # N x 10
        np.add.at(e_item, top.ravel(), np.tile(pos_w, N))
        for k, t in enumerate(TIERS):
            e_trip[:, k] += ((tier[top] == t) * pos_w).sum(1)
    R = len(per[m])
    return e_item / R, e_trip / R


def gini(x):
    x = np.sort(x); c = np.cumsum(x)
    return float((len(x) + 1 - 2 * (c / c[-1]).sum()) / len(x))


tg = np.array([t for T in te["target"] for t in T])
demand_tier = {t: float((tier[tg] == t).mean()) for t in TIERS}
demand_isl = {i: float((kg.island[tg] == i).mean()) for i in ISL}
demand_item = np.bincount(tg, minlength=n).astype(float)

out, trip_tail = {}, {}
for m in METHODS:
    e, et = item_exposure(m)
    tot = e.sum()
    by_tier = {t: float(e[tier == t].sum() / tot) for t in TIERS}
    by_isl = {i: float(e[kg.island == i].sum() / tot) for i in ISL}
    srt = np.sort(e)[::-1]
    out[m] = dict(
        runs=len(per[m]), by_tier=by_tier, ratio_tier={t: by_tier[t] / demand_tier[t] for t in TIERS},
        by_island=by_isl, ratio_island={i: by_isl[i] / demand_isl[i] for i in ISL if demand_isl[i] > 0},
        gini=gini(e), places_exposed=int((e > 0).sum()),
        places_half_exposure=int(np.searchsorted(np.cumsum(srt) / tot, 0.5) + 1),
        top1pct_share=float(srt[: n // 100].sum() / tot))
    trip_tail[m] = et[:, :2].sum(1) / et.sum(1)          # per trip: share of exposure on places with <= 200 reviews
srt = np.sort(demand_item)[::-1]
ref = dict(by_tier=demand_tier, by_island=demand_isl, n_targets=int(len(tg)), gini=gini(demand_item),
           places=int((demand_item > 0).sum()),
           places_half=int(np.searchsorted(np.cumsum(srt) / srt.sum(), 0.5) + 1))

rng = np.random.default_rng(CFG["seed"])
bi = rng.integers(0, N, size=(CFG["n_boot"], N))
tests = {}
for b in ["LR-noKG", "ItemKNN"]:
    d = trip_tail[MAIN] - trip_tail[b]; bs = d[bi].mean(1)
    tests[f"{MAIN} vs {b}"] = dict(diff=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])

save_json(dict(position_weight="1/log2(rank+1), ranks 1-10", reference=ref, methods=out, tail_mid_share_tests=tests),
          RES / "exposure.json")
print(pd.DataFrame({m: {**{f"exp {t}": v["by_tier"][t] for t in TIERS}, **{f"ratio {t}": v["ratio_tier"][t] for t in TIERS},
                        "gini": v["gini"], "half": v["places_half_exposure"]} for m, v in out.items()}).T.round(3))
print("reference", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ref.items() if k != "by_island"})
print(pd.DataFrame({m: out[m]["ratio_island"] for m in METHODS}).round(2))
print(tests)

# ---------- figure: exposure share by popularity tier vs. the targets' share ----------
SER = [("ItemKNN", "#2a78d6"), ("LR-noKG", "#eb6834"), (MAIN, "#1baf7a")]
fig, ax = plt.subplots(figsize=(3.2, 2.0))
x = np.arange(len(TIERS)); w = 0.2
ax.bar(x - 1.5 * w, [demand_tier[t] for t in TIERS], w - 0.03, facecolor="white", edgecolor="#6b6a66",
       hatch="////", lw=0.8, label="liked targets", zorder=2)
for k, (m, c) in enumerate(SER):
    ax.bar(x + (k - 0.5) * w, [out[m]["by_tier"][t] for t in TIERS], w - 0.03, color=c, label=m, zorder=2)
for i, t in enumerate(TIERS):
    v = out[MAIN]["by_tier"][t]
    ax.text(x[i] + 1.5 * w, v + 0.015, f"{100 * v:.0f}%", ha="center", fontsize=6.5, color="#3d3d3a")
    ax.text(x[i] - 1.5 * w, demand_tier[t] + 0.015, f"{100 * demand_tier[t]:.0f}%", ha="center", fontsize=6.5, color="#3d3d3a")
ax.set_xticks(x); ax.set_xticklabels(["<20", "20–200", ">200"], fontsize=7.5)
ax.set_xlabel("place's reviews before 2019", fontsize=7.5)
ax.set_ylabel("share of top-10 exposure (%)", fontsize=7.5)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.tick_params(axis="y", labelsize=7)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e5e4e0", zorder=0)
ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.3))
plt.tight_layout(); plt.savefig(FIG / "exposure.pdf"); plt.close()
