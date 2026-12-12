"""Slide figure: all 21,328 catalogue places from the public metadata (no reviews), coloured by island,
with the places of the four case-study trips. Writes slides/charts/14_place_map.png."""
import gzip, json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from common import RAW, ROOT
from kg import island_of
m = pd.DataFrame([json.loads(l) for l in gzip.open(RAW / "meta-Hawaii.json.gz")]).drop_duplicates("gmap_id")
m = m[m.latitude.between(18.5, 22.5) & m.longitude.between(-160.6, -154.5)].reset_index(drop=True)
m["island"] = [island_of(a, b) for a, b in zip(m.latitude, m.longitude)]
COL = {"Oahu": "#2a78d6", "Maui": "#eb6834", "Hawaii (Big Island)": "#1baf7a", "Kauai": "#8e6bbf", "Molokai": "#c4362c", "Lanai": "#d98a00"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Carlito", "DejaVu Sans"], "font.size": 15})
fig, ax = plt.subplots(figsize=(11, 7.6))
for isl, g in m.groupby("island"):
    ax.scatter(g.longitude, g.latitude, s=2, color=COL.get(isl, "#9c9b96"), alpha=0.5, lw=0)
LAB = {"Kauai": (-159.45, 22.33, "Kauai"), "Oahu": (-158.75, 21.78, "Oahu"), "Molokai": (-157.45, 20.93, "Molokai"),
       "Lanai": (-157.45, 20.62, "Lanai"), "Maui": (-155.95, 21.08, "Maui"), "Hawaii (Big Island)": (-155.0, 20.42, "Big Island")}
for isl, g in m.groupby("island"):
    if isl in LAB:
        x, y, n = LAB[isl]; ax.text(x, y, f"{n} ({len(g):,} places)", ha="center", fontsize=13, weight="bold", color=COL[isl])
def pt(name):
    r = m[m.name == name].iloc[0]; return r.longitude, r.latitude
cases = [("#1 answer: Kahalu’u Beach Park", "Kahalu’u Beach Park", (-155.45, 19.05)),
         ("#2 answer: Molokai Pizza Cafe", "Molokai Pizza Cafe", (-156.55, 21.62)),
         ("#3 answer: Kailua Beach Park", "Kailua Beach Park", (-157.45, 22.0)),
         ("#4 answer: Dolphins and You", "Dolphins and You: Swim with Dolphins in Oahu", (-160.3, 20.95))]
for lab, n, (tx, ty) in cases:
    x, y = pt(n); ax.scatter(x, y, s=160, marker="*", color="#262624", zorder=5, edgecolor="white", lw=1)
    ax.annotate(lab, (x, y), (tx, ty), fontsize=12.5, arrowprops=dict(arrowstyle="-", color="#262624", lw=1), zorder=6,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#262624", lw=0.8))
for n in ["Kanaloa Octopus Farm", "Ocean Rider Inc"]:
    x, y = pt(n); ax.scatter(x, y, s=70, marker="o", facecolor="white", edgecolor="#262624", lw=1.6, zorder=5)
ax.text(-156.05, 19.83, "#1 query:\nOctopus Farm,\nOcean Rider", fontsize=11, ha="right", va="bottom")
x1, y1 = pt("Papohaku Beach Park"); ax.annotate("", (x1, y1), (-157.85, 21.33), arrowprops=dict(arrowstyle="->", color="#c4362c", lw=2, ls="--"))
ax.text(-157.6, 21.27, "#2: Oahu → Molokai", color="#c4362c", fontsize=12)
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)"); ax.set_aspect(1 / np.cos(np.radians(20.5)))
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_xlim(-160.4, -154.7); ax.set_ylim(18.85, 22.35)
fig.text(0.01, 0.01, "Each dot is a catalogue place (public metadata, Li et al. 2022). Stars: hidden answers of the case-study trips.", fontsize=11, color="#6b6a66")
fig.tight_layout(); fig.savefig(ROOT / "slides/charts/14_place_map.png", dpi=200, facecolor="white")
print(m.island.value_counts().to_dict())
