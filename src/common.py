"""Shared config and helpers. All settings live here so every script uses the same split."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"
for p in (PROC, RES, FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

CFG = dict(
    seed=42,
    seeds=[0, 1, 2, 3, 4],
    # A "visitor trip": every review of the user falls within MAX_SPAN_DAYS, with MIN..MAX reviews.
    max_span_days=14,
    min_reviews=3,
    max_reviews=50,
    like_threshold=4,          # target positive = rating >= 4
    # Time split (by trip start). All processed data (KG stats, CF, popularity) use only t < HIST_END.
    feat_end="2018-07-01",     # ranker-training features use t < FEAT_END ...
    hist_end="2019-01-01",     # ... ranker-training trips start in [FEAT_END, HIST_END)
    val_end="2019-07-01",      # validation trips: [HIST_END, VAL_END)
    test_end="2020-01-01",     # test trips: [VAL_END, TEST_END)
    n_val=2000,
    n_test=5000,
    n_train_trips=6000,
    K=[5, 10, 20],
    near_km=2.0,
    n_boot=1000,
)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def load_json(path):
    return json.loads(Path(path).read_text())
