"""Step 1: clean ratings, define visitor trips, split by time, write processed tables + dataset stats.

Output
  data/processed/items.pkl        item table from metadata (no 2021-scraped popularity fields)
  data/processed/hist.pkl         all reviews with t < HIST_END (the only data processing may use)
  data/processed/trips.pkl        visitor trips with period, query items, target items
  results/dataset_report.json     statistics for §3
"""
import gzip, json
import numpy as np
import pandas as pd
from common import CFG, RAW, PROC, RES, save_json

ms = lambda s: int(pd.Timestamp(s).value // 10**6)
FEAT_END, HIST_END, VAL_END, TEST_END = (ms(CFG[k]) for k in ("feat_end", "hist_end", "val_end", "test_end"))

# ---------- metadata ----------
meta = [json.loads(l) for l in gzip.open(RAW / "meta-Hawaii.json.gz")]
items = pd.DataFrame(meta).drop_duplicates("gmap_id").reset_index(drop=True)
n_meta_raw = len(meta)
# Drop fields scraped in 2021 that summarise test-period behaviour (leakage).
leaky = ["avg_rating", "num_of_reviews", "relative_results", "state"]
items = items.drop(columns=[c for c in leaky if c in items.columns])
items = items[items.latitude.between(18.5, 22.5) & items.longitude.between(-160.6, -154.5)].reset_index(drop=True)
items["iid"] = np.arange(len(items))
iid_of = dict(zip(items.gmap_id, items.iid))

# ---------- ratings ----------
r = pd.read_csv(RAW / "rating-Hawaii.csv.gz")
r.columns = ["gmap_id", "user", "rating", "ts"]
n_raw = len(r)
r = r[r.gmap_id.isin(iid_of)]
n_in_meta = len(r)
r = r.sort_values("ts").drop_duplicates(["user", "gmap_id"], keep="first")  # one review per user-place
n_dedup = len(r)
r["iid"] = r.gmap_id.map(iid_of).astype(int)
r = r[["user", "iid", "rating", "ts"]].reset_index(drop=True)

hist = r[r.ts < HIST_END].reset_index(drop=True)

# ---------- visitor trips ----------
g = r.groupby("user").ts.agg(["min", "max", "count"])
g["span_d"] = (g["max"] - g["min"]) / 864e5
vis = g[(g["count"].between(CFG["min_reviews"], CFG["max_reviews"])) & (g.span_d <= CFG["max_span_days"])]

def period(t):
    if t < FEAT_END: return "feat"
    if t < HIST_END: return "train"
    if t < VAL_END: return "val"
    if t < TEST_END: return "test"
    return "after"

rv = r[r.user.isin(vis.index)].sort_values(["user", "ts", "iid"])
rows = []
for u, d in rv.groupby("user", sort=False):
    its, rat, ts = d.iid.to_numpy(), d.rating.to_numpy(), d.ts.to_numpy()
    n = len(its); nq = int(np.ceil(n / 2))
    q = its[:nq].tolist()
    tgt = [int(i) for i, s in zip(its[nq:], rat[nq:]) if s >= CFG["like_threshold"]]
    rows.append(dict(user=u, start=int(ts[0]), end=int(ts[-1]), n=n, period=period(ts[0]),
                     query=q, query_ts=int(ts[nq - 1]), target=tgt, all=its.tolist(), ratings=rat.tolist()))
trips = pd.DataFrame(rows)
# A trip that starts in one period but ends in the next would leak across the boundary: drop it.
bound = {"feat": FEAT_END, "train": HIST_END, "val": VAL_END, "test": TEST_END}
trips["crosses"] = [e >= bound.get(p, 1 << 62) for e, p in zip(trips.end, trips.period)]
n_cross = int(trips.crosses.sum())
trips = trips[~trips.crosses].drop(columns="crosses")
trips["has_target"] = trips.target.map(len) > 0

# Fixed evaluation samples (seeded); validation and test never overlap in users or time.
rng = np.random.default_rng(CFG["seed"])
def sample(p, n):
    idx = trips.index[(trips.period == p) & trips.has_target]
    return set(rng.choice(idx, size=min(n, len(idx)), replace=False).tolist())
s_tr, s_va, s_te = sample("train", CFG["n_train_trips"]), sample("val", CFG["n_val"]), sample("test", CFG["n_test"])
trips["split"] = ["train" if i in s_tr else "val" if i in s_va else "test" if i in s_te else "" for i in trips.index]

items.to_pickle(PROC / "items.pkl"); hist.to_pickle(PROC / "hist.pkl"); trips.to_pickle(PROC / "trips.pkl")

# ---------- stats for §3 ----------
ic = hist.groupby("iid").size().reindex(items.iid, fill_value=0)
srt = np.sort(ic.to_numpy())[::-1]
ev = trips[trips.split.isin(["val", "test"])]
tg = pd.Series([i for t in ev.target for i in t])
rep = dict(
    raw_reviews=n_raw, reviews_in_meta=n_in_meta, reviews_dedup=n_dedup,
    meta_places_raw=n_meta_raw, places=len(items),
    users=int(r.user.nunique()), hist_reviews=len(hist), hist_users=int(hist.user.nunique()),
    hist_sparsity=1 - len(hist) / (hist.user.nunique() * len(items)),
    rating_share=r.rating.value_counts(normalize=True).sort_index().round(4).to_dict(),
    users_ge3=int((g["count"] >= 3).sum()), visitor_users=len(vis),
    visitor_share_of_ge3=len(vis) / int((g["count"] >= 3).sum()),
    trips_crossing_boundary_dropped=n_cross,
    trips_by_period=trips.period.value_counts().to_dict(),
    split_sizes=trips.split.value_counts().to_dict(),
    eval_trip_len_median=float(ev.n.median()), eval_query_len_mean=float(ev["query"].map(len).mean()),
    eval_targets_mean=float(ev.target.map(len).mean()),
    top5pct_places_share_of_hist_reviews=float(srt[: int(0.05 * len(srt))].sum() / srt.sum()),
    places_lt5_hist_reviews=float((ic < 5).mean()),
    places_zero_hist_reviews=float((ic == 0).mean()),
    eval_targets_lt20_hist_reviews=float((ic.reindex(tg).to_numpy() < 20).mean()),
    median_gap_minutes_visitors=float(rv.groupby("user").ts.diff().median() / 6e4),
    share_gaps_under_10min=float((rv.groupby("user").ts.diff().dropna() < 6e5).mean()),
)
save_json(rep, RES / "dataset_report.json")
print(json.dumps(rep, indent=1))
