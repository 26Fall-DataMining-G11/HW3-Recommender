"""Slide figure: gaps between a visitor's consecutive reviews (all visitor trips, as in results/dataset_report.json).
Descriptive data characteristic only; no model or test result is used. Writes slides/charts/15_review_gaps.png."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import CFG, RAW, ROOT
r = pd.read_csv(RAW / "rating-Hawaii.csv.gz"); r.columns = ["gmap_id", "user", "rating", "ts"]
import gzip, json
keep = {m["gmap_id"] for m in map(json.loads, gzip.open(RAW / "meta-Hawaii.json.gz")) if 18.5 <= m["latitude"] <= 22.5 and -160.6 <= m["longitude"] <= -154.5}
r = r[r.gmap_id.isin(keep)]
r = r.sort_values("ts").drop_duplicates(["user", "gmap_id"], keep="first")
g = r.groupby("user").ts.agg(["min", "max", "count"]); g["span_d"] = (g["max"] - g["min"]) / 864e5
vis = g[g["count"].between(CFG["min_reviews"], CFG["max_reviews"]) & (g.span_d <= CFG["max_span_days"])].index
rv = r[r.user.isin(vis)].sort_values(["user", "ts"])
gap = (rv.groupby("user").ts.diff().dropna() / 6e4).to_numpy()   # minutes
med, u10 = np.median(gap), (gap < 10).mean()
print(f"gaps={len(gap):,} median={med:.2f} min  <10min={u10:.4f}")
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Carlito", "DejaVu Sans"], "font.size": 16})
fig, ax = plt.subplots(figsize=(10, 4.3))
bins = np.logspace(np.log10(0.05), np.log10(14 * 1440), 60)
h, e = np.histogram(np.clip(gap, 0.05, None), bins)
c = ["#c4362c" if x < 10 else "#9c9b96" for x in e[:-1]]
ax.bar(e[:-1], h / len(gap) * 100, width=np.diff(e), align="edge", color=c, edgecolor="white", lw=0.4)
ax.set_xscale("log"); ax.set_xlabel("Gap between a visitor's consecutive reviews (log scale)"); ax.set_ylabel("Share of gaps (%)")
ticks = [0.1, 1, 10, 60, 1440, 7 * 1440]; ax.set_xticks(ticks, ["6 s", "1 min", "10 min", "1 h", "1 day", "1 week"])
ax.axvline(med, color="#262624", ls="--", lw=1.5); ax.text(med * 1.15, ax.get_ylim()[1] * 0.92, f"median {med:.1f} min", fontsize=15)
ax.text(1440 * 1.1, ax.get_ylim()[1] * 0.97, "next day", fontsize=13, color="#6b6a66")
ax.text(14, ax.get_ylim()[1] * 0.62, f"{u10:.0%} of gaps\nunder 10 min", color="#c4362c", fontsize=17, weight="bold")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.text(0.01, 0.01, f"{len(gap):,} gaps from {len(vis):,} visitor trips (3–50 reviews within 14 days), Google Local Hawaii.", fontsize=11, color="#6b6a66")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(ROOT / "slides/charts/15_review_gaps.png", dpi=200, facecolor="white")
