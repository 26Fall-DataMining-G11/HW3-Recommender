"""Step 8 (post-test, 2026-12-12): presentation fixes after LLM TA Judge feedback. Reads saved result files only;
no model is retrained and the test set is not rescored (results/final_test.lock untouched).
- Figure 2 redrawn at column size with legible fonts (same data and bootstrap as src/04_analysis.py)
- Wilson 95% intervals for the reason-audit rates and the per-target hit rates by target popularity
- paper/tables/numbers_extra.tex
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import CFG, RES, FIG, TAB, load_json

R = load_json(RES / "test_results.json"); A = load_json(RES / "audit.json")["audit"]
P = pickle.load(open(RES / "test_per_trip.pkl", "rb")); per = P["per"]
MAIN = "LR-KG (ours)"
N = {}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pct(x, d=1): return f"{100 * x:.{d}f}\\%"


# ---------- reason audit: recommendation level vs. fact level ----------
n_rec, n_fact = A["n_recs"], A["n_facts"]
k_rec = round(A["rec_all_true"] * n_rec); k_fact = A["fact_status"]["true"]
assert n_rec - k_rec == A["fact_status"]["false"], "each false fact is in a different recommendation"
lo, hi = wilson(k_rec, n_rec)
N.update(auRecK=str(k_rec), auRecLo=pct(lo), auRecHi=pct(hi))
lo, hi = wilson(k_fact, n_fact)
N.update(auFactPct=pct(k_fact / n_fact), auFactLo=pct(lo), auFactHi=pct(hi))

# ---------- hit rate of targets by target popularity (Wilson, targets treated as independent) ----------
for r in R["target_slices"]:
    if r["bucket"] != "20-200":
        continue
    n = r["n"]
    for m, mk in [("ItemKNN", "Knn"), ("LR-noKG", "NoKG"), (MAIN, "Kg")]:
        k = round(r[m] * n); lo, hi = wilson(k, n)
        N[f"TMid{mk}Lo"] = f"{lo:.3f}"; N[f"TMid{mk}Hi"] = f"{hi:.3f}"

(TAB / "numbers_extra.tex").write_text("".join(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in N.items()))
print(N)

# ---------- Figure 2 at column width ----------
order = ["query_pop=low", "query_pop=mid", "query_pop=high", "query_len=2", "query_len=3-4", "query_len>=5", "island=Oahu", "island=neighbor"]
lab = ["off-\npath", "mid", "popu-\nlar", "2", "3–4", "5+", "Oahu", "neigh-\nbor"]
meth = [("ItemKNN", "#2a78d6"), ("LR-noKG", "#eb6834"), (MAIN, "#1baf7a")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif", "Times New Roman", "DejaVu Serif"]})
fig, ax = plt.subplots(figsize=(3.35, 2.45))
x = np.arange(len(order)); w = 0.27
masks = {k: np.array(v) for k, v in P["slices"].items()}
brng = np.random.default_rng(CFG["seed"])
for k, (m, c) in enumerate(meth):
    tm = np.mean([d["ndcg10"] for d in per[m]], 0)
    vals = np.array([R["slices"][s][m] for s in order])
    ci = []
    for s in order:
        v = tm[masks[s]]; bs = v[brng.integers(0, len(v), (CFG["n_boot"], len(v)))].mean(1)
        ci.append(np.percentile(bs, [2.5, 97.5]))
    ci = np.array(ci)
    ax.bar(x + (k - 1) * w, vals, w - 0.02, color=c, label=m, zorder=2,
           yerr=[vals - ci[:, 0], ci[:, 1] - vals], error_kw=dict(lw=0.6, capsize=1.2, ecolor="#3d3d3a"))
ax.set_xticks(x)
ax.set_xticklabels([f"{l}\n{R['slices'][s]['n']:,}" for l, s in zip(lab, order)], fontsize=6.6, linespacing=0.95)
ax.set_ylabel("NDCG@10 on test trips (0–1)", fontsize=7.5); ax.tick_params(axis="y", labelsize=7); ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 0.14)
for sp_ in ("top", "right"): ax.spines[sp_].set_visible(False)
ax.grid(axis="y", color="#e5e4e0", zorder=0)
for b in (2.5, 5.5): ax.axvline(b, color="#9c9b96", lw=0.7)
for xc, t in [(1, "query popularity"), (4, "# query places"), (6.5, "main island")]:
    ax.text(xc, 0.134, t, ha="center", fontsize=6.8, style="italic", color="#3d3d3a")
ax.legend(fontsize=7, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.0)
plt.tight_layout(pad=0.2); plt.savefig(FIG / "slices.pdf"); plt.savefig(FIG / "slices_preview.png", dpi=200); plt.close()
