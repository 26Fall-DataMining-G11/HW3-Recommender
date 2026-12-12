"""Slide charts for the HW3 presentation. Reads saved result files only (no retraining, test not rescored).
Output: slides/charts/*.png (16:9-friendly, large fonts, one consistent palette)."""
import json, pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"; OUT = ROOT / "slides" / "charts"
OUT.mkdir(parents=True, exist_ok=True)
J = lambda n: json.load(open(RES / f"{n}.json"))
D, R, VD, VS, AX, A = J("dataset_report"), J("test_results"), J("val_diagnostics"), J("val_sensitivity"), J("analysis_extra"), J("audit")["audit"]
MAIN = "LR-KG (ours)"
COL = {"MostPop": "#9c9b96", "ALS-MF": "#8e6bbf", "ItemKNN": "#2a78d6", "LR-noKG": "#eb6834", MAIN: "#1baf7a"}
INK, MUTE, GRID, RED = "#262624", "#6b6a66", "#e5e4e0", "#c4362c"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Calibri", "Carlito", "DejaVu Sans"],
                     "font.size": 17, "axes.edgecolor": "#8a8984", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white"); plt.close(fig); print(name)


# 01 rating share -> positive threshold
rs = D["rating_share"]; fig, ax = plt.subplots(figsize=(6.4, 4))
cols = [MUTE, MUTE, MUTE, "#1baf7a", "#1baf7a"]
b = ax.bar([str(k) for k in rs], [100 * v for v in rs.values()], color=cols, zorder=2)
for r, v in zip(b, rs.values()): ax.text(r.get_x() + r.get_width() / 2, 100 * v + 1, f"{100 * v:.0f}%", ha="center")
ax.set_ylabel("Share of all reviews (%)"); ax.set_xlabel("Rating (stars)"); ax.set_ylim(0, 75); ax.grid(axis="y", color=GRID, zorder=0)
ax.annotate("85% are 4–5 stars → 'visited' alone barely differs;\nwe count rating ≥ 4 as a positive", xy=(3.5, 45), xytext=(-0.4, 55), fontsize=12.5, color=INK)
save(fig, "01_rating_share")

# 02 data funnel
steps = [("Raw reviews", D["raw_reviews"]), ("After de-duplication", D["reviews_dedup"]), ("Users with ≥3 reviews", D["users_ge3"]),
         ("Visitor trips (≤14 days, 3–50)", D["visitor_users"]), ("Evaluated trips (6k / 2k / 5k)", 13000)]
fig, ax = plt.subplots(figsize=(9, 4))
y = np.arange(len(steps))[::-1]; v = np.log10([s[1] for s in steps])
ax.barh(y, v, color=["#c9d8ef", "#a7c1e6", "#7fa5db", "#4f86d0", "#2a78d6"], zorder=2)
for yi, (n, c), vi in zip(y, steps, v): ax.text(vi + 0.05, yi, f"{c:,}", va="center", fontsize=13)
ax.set_yticks(y, [s[0] for s in steps]); ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.set_xlim(0, 7.8)
ax.set_title("Unit: count (log-length bars). Reviews → users → trips", fontsize=12, color=MUTE, loc="left")
save(fig, "02_data_funnel")

# 03 long tail
fig, ax = plt.subplots(figsize=(7.2, 3.3))
items = [("Top 5% of places get", D["top5pct_places_share_of_hist_reviews"], "of pre-2019 reviews"),
         ("Places with < 5 reviews", D["places_lt5_hist_reviews"], "of the catalogue"),
         ("Places with no review", D["places_zero_hist_reviews"], "of the catalogue")]
for i, (a, s, b_) in enumerate(items):
    ax.barh(i, 100, color=GRID); ax.barh(i, 100 * s, color=["#2a78d6", "#eb6834", RED][i])
    ax.text(103, i, f"{100 * s:.0f}%\n{b_}", va="center", fontsize=13, linespacing=1.0)
ax.set_yticks(range(3), [x[0] for x in items]); ax.invert_yaxis(); ax.set_xlim(0, 175); ax.set_xticks([0, 50, 100]); ax.set_xlabel("% of places / reviews")
save(fig, "03_long_tail")

# 04 sampled negatives vs full pool (validation) — a discovery
lab = ["behaviour\nonly", "+ geo\nonly", "+ all KG"]
samp = [VD["sampled-noKG"], VD["sampled-noKG+geo"], VD["sampled-KG"]]
full = [0.0896, None, 0.0921]
fig, ax = plt.subplots(figsize=(7.4, 4.2)); x = np.arange(3); w = 0.36
ax.bar(x - w / 2, samp, w, color="#e2a3a0", label="trained on sampled 'hard' negatives", zorder=2)
ax.bar([0 + w / 2, 2 + w / 2], [full[0], full[2]], w, color="#1baf7a", label="trained on the whole pool (used)", zorder=2)
for xi, s in zip(x, samp): ax.text(xi - w / 2, s + 0.002, f"{s:.3f}", ha="center", fontsize=12)
for xi, s in [(0, full[0]), (2, full[2])]: ax.text(xi + w / 2, s + 0.002, f"{s:.4f}", ha="center", fontsize=12)
ax.set_xticks(x, lab); ax.set_ylabel("NDCG@10 (validation)"); ax.set_ylim(0, 0.135); ax.grid(axis="y", color=GRID, zorder=0)
ax.legend(frameon=False, fontsize=11.5, loc="upper center", ncol=1)
ax.text(1.0, 0.052, "geo features *hurt*\nwhen negatives over-\nrepresent nearby places", ha="center", fontsize=11, color=RED)
save(fig, "04_sampled_vs_full")

# 05 pool sweep: recall up, NDCG flat
P = sorted([p for p in VS["pool"] if p["n_pop"] == 100], key=lambda p: p["pool_recall"])
fig, ax = plt.subplots(figsize=(7.4, 4.2))
rx = [100 * p["pool_recall"] for p in P]
ax.plot(rx, [p["KG_ndcg10"] for p in P], "-o", color=COL[MAIN], lw=2.5, label="LR-KG (ours)")
ax.plot(rx, [p["noKG_ndcg10"] for p in P], "-o", color=COL["LR-noKG"], lw=2.5, label="LR-noKG")
for p, xx in zip(P, rx): ax.text(xx, 0.0935, f"{p['n_cf']}+100", ha="center", fontsize=10.5, color=MUTE)
ax.set_xlabel("Stage-1 pool recall of targets (%)"); ax.set_ylabel("NDCG@10 (validation)"); ax.set_ylim(0.080, 0.096)
ax.grid(color=GRID); ax.legend(frameon=False, fontsize=12, loc="center right", bbox_to_anchor=(1, 0.42))
ax.text(rx[0], 0.0815, "pool recall 42% → 73%, NDCG@10 flat: the popularity prior,\nnot retrieval, keeps targets off the screen (post-test sweep)", fontsize=11, color=INK)
save(fig, "05_pool_sweep")

# 06 forest plot: gap of ours vs each baseline (test, paired bootstrap)
names = ["MostPop", "ALS-MF", "ItemKNN", "LR-noKG", "KG -geo", "KG -category", "KG -attr"]
lab = ["vs MostPop", "vs ALS-MF", "vs ItemKNN", "vs LR-noKG  (only the KG differs)", "vs −geo", "vs −category", "vs −attr"]
fig, ax = plt.subplots(figsize=(9, 4.4))
for i, n in enumerate(names):
    t = R["tests"][f"{MAIN} vs {n}"]["ndcg10"]; lo, hi = t["ci"]; sig = lo > 0 or hi < 0
    c = COL[MAIN] if sig else MUTE
    ax.plot([lo, hi], [i, i], color=c, lw=3); ax.plot(t["diff"], i, "o", color=c, ms=9)
    ax.text(max(hi, 0.004) + 0.0015, i, f"{t['diff']:+.4f}  [{lo:+.4f}, {hi:+.4f}]", va="center", fontsize=11.5, color=c)
ax.axvline(0, color=INK, lw=1, ls="--"); ax.set_yticks(range(len(names)), lab); ax.invert_yaxis()
ax.set_xlabel("NDCG@10 gain of ours (test; 95% paired bootstrap CI)"); ax.set_xlim(-0.006, 0.115)
ax.axhspan(2.5, 3.5, color="#fff3c4", zorder=0)
save(fig, "06_gap_forest")

# 07 decision value: per 1,000 visitors, how many see >=1 place they later visit
T = R["table"]; ms = ["MostPop", "ALS-MF", "ItemKNN", "LR-noKG", MAIN]
hr = [1000 * T[m]["HR@10"]["mean"] for m in ms]
fig, ax = plt.subplots(figsize=(8, 4))
b = ax.barh(range(5), hr, color=[COL[m] for m in ms], zorder=2)
for i, h in enumerate(hr): ax.text(h + 5, i, f"{h:.0f}", va="center", fontsize=13)
ax.set_yticks(range(5), ms); ax.set_xlabel("Per 1,000 visitors: top-10 holds ≥1 place they visit & rate ≥4")
ax.set_xlim(0, 360); ax.grid(axis="x", color=GRID, zorder=0)
save(fig, "07_decision_value")

# 08 popularity prior (R3)
rp = AX["rec_pop"]; ms = ["ItemKNN", "LR-noKG", MAIN]
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
v = [rp[m]["median_pop"] for m in ms]; axs[0].bar(range(3), v, color=[COL[m] for m in ms], zorder=2)
for i, x_ in enumerate(v): axs[0].text(i, x_ + 40, f"{x_:,.0f}", ha="center", fontsize=12.5)
axs[0].set_title("Median prior reviews of a\nrecommended place", fontsize=13); axs[0].set_ylim(0, 2400); axs[0].set_xticks(range(3), ["ItemKNN", "noKG", "KG"])
v = [100 * rp[m]["mid_share"] for m in ms]; axs[1].bar(range(3), v, color=[COL[m] for m in ms], zorder=2)
for i, x_ in enumerate(v): axs[1].text(i, x_ + 0.5, f"{x_:.1f}%", ha="center", fontsize=12.5)
axs[1].set_title("Share of recommendations that are\nmid-tail places (20–200 reviews)", fontsize=13); axs[1].set_ylim(0, 27); axs[1].set_xticks(range(3), ["ItemKNN", "noKG", "KG"])
for a in axs: a.grid(axis="y", color=GRID, zorder=0)
save(fig, "08_popularity_prior")

# 09 case dumbbell: rank of the hidden answer (log scale)
cases = [("#1 helps\nKahalu'u Beach", [139, 11, 40, 4]), ("#2 hurts\nMolokai Pizza", [8, 2893, 9, 69]),
         ("#3 differs\nKailua Beach", [398, 1, 34, 5]), ("#4 KNN wins\nDolphin tour", [6, 3155, 110, 136])]
ms4 = ["ItemKNN", "ALS-MF", "LR-noKG", MAIN]
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.axvspan(0.8, 10.5, color="#dff3ea", zorder=0); ax.text(3, -0.45, "top-10 = hit", color="#137a55", fontsize=11, ha="center")
for i, (n, rk) in enumerate(cases):
    ax.plot([rk[2], rk[3]], [i, i], color=INK, lw=1.5, zorder=1)
    for m, r_ in zip(ms4, rk):
        ax.scatter(r_, i, s=150 if m in ("LR-noKG", MAIN) else 80, color=COL[m], zorder=3, edgecolor="white",
                   marker="o" if m != "ALS-MF" else "s")
    ax.annotate("", xy=(rk[3], i - 0.22), xytext=(rk[2], i - 0.22), arrowprops=dict(arrowstyle="->", color=COL[MAIN], lw=1.6))
ax.set_xscale("log"); ax.set_xlim(0.8, 5000); ax.set_ylim(3.5, -0.7); ax.set_yticks(range(4), [c[0] for c in cases])
ax.set_xlabel("Rank of the hidden answer (log scale; lower is better)")
for m in ms4: ax.scatter([], [], color=COL[m], label=m, s=70, marker="o" if m != "ALS-MF" else "s")
ax.legend(frameon=False, ncol=4, fontsize=11, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.text(1.0, 1.0, "arrow: LR-noKG → LR-KG", transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color=COL[MAIN])
save(fig, "09_case_dumbbell")

# 10 reason audit by feature
bf = A["by_feat"]; order = sorted(bf, key=lambda k: -(bf[k]["true"] + bf[k]["false"]))
nice = {"cov_sum": "co-visited with X", "log_pop_all": "popular (reviews)", "log_min_km": "distance", "group_lift": "same-group lift",
        "log_pop_vis": "popular (visitors)", "same_island": "same island", "attr_jacc": "shared attribute"}
fig, ax = plt.subplots(figsize=(8.4, 4))
for i, k in enumerate(order):
    ax.barh(i, bf[k]["true"], color="#1baf7a", zorder=2); ax.barh(i, bf[k]["false"], left=bf[k]["true"], color=RED, zorder=2)
    ax.text(bf[k]["true"] + bf[k]["false"] + 2, i, f"{bf[k]['true']}/{bf[k]['true'] + bf[k]['false']}", va="center", fontsize=12)
ax.set_yticks(range(len(order)), [nice.get(k, k) for k in order]); ax.invert_yaxis(); ax.set_xlim(0, 165)
ax.set_xlabel("Stated facts checked against raw data (green = holds, red = false)"); ax.grid(axis="x", color=GRID, zorder=0)
ax.text(60, 3.0, "all 13 false facts: same-group lift\n(diagonal = 1/P(group): rarity, not repeat visits)", fontsize=11.5, color=RED, va="center")
save(fig, "10_audit_by_feature")

# 11 feature weights (seed mean)
cw = R["coefs_seed_mean"]; ks = sorted(cw, key=lambda k: cw[k])
kgset = {"log_min_km", "same_island", "same_town", "n_near", "near_pop", "cat_jacc_max", "group_lift", "cat_cov", "same_group", "attr_jacc", "price_known", "price_absdiff"}
fig, ax = plt.subplots(figsize=(7.6, 5.4))
ax.barh(range(len(ks)), [cw[k] for k in ks], color=[COL[MAIN] if k in kgset else COL["LR-noKG"] for k in ks], zorder=2)
ax.set_yticks(range(len(ks)), ks, fontsize=11); ax.axvline(0, color=INK, lw=1); ax.grid(axis="x", color=GRID, zorder=0)
ax.set_xlabel("Logistic weight on standardised feature (mean of 5 seeds)")
ax.scatter([], [], color=COL["LR-noKG"], label="behaviour", marker="s"); ax.scatter([], [], color=COL[MAIN], label="KG", marker="s")
ax.legend(frameon=False, loc="lower right")
save(fig, "11_feature_weights")

# 12 win/loss movement (seed 0)
fig, ax = plt.subplots(figsize=(8.6, 3.9))
rows = [("moved INTO top-10 by KG", 326, "96% main island · median 1,456 reviews · 13% multi-island"),
        ("moved OUT of top-10 by KG", 314, "91% main island · median 1,853 reviews · 15% multi-island")]
for i, (n, v, d) in enumerate(rows):
    ax.barh(i, v, height=0.5, color=[COL[MAIN], RED][i], zorder=2); ax.text(v + 6, i, f"{v}", va="center", fontsize=15, weight="bold")
    ax.text(0, i + 0.42, d, fontsize=11, color=INK, va="center")
ax.set_yticks([0, 1], [r[0] for r in rows]); ax.set_ylim(1.7, -0.4); ax.set_xlim(0, 420); ax.set_xlabel("Test targets (seed 0)")
save(fig, "12_win_loss")
