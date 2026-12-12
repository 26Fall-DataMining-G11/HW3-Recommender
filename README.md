# HW3: Finishing the trip — does a place knowledge graph help complete Hawaii visitors' trips beyond co-visitation?

Data Mining HW3 (recommender systems). Team G11

**Task.** A visitor trip is a user whose Hawaii reviews all fall within 14 days (3–50 reviews). A method
sees the first ⌈n/2⌉ places the visitor reviewed (*query*) and ranks all 21,328 Hawaii places so that the
held-out places of the same trip rated ≥ 4 (*targets*) come first. Visitors review in batches (65% of
gaps < 10 min), so review order is not visit order: the held-out half is a proxy for the rest of the trip,
not a record of later visits. Data: Google Local Reviews, Hawaii subset (Li et al., ACL 2022; Yan et al.,
SIGIR 2023), <https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/>.

**Methods and test results** (5,000 test trips, Jul–Dec 2019; full ranking, same candidates and metrics):

| Method | Uses | NDCG@10 | Recall@10 | Coverage@10 |
|---|---|---|---|---|
| MostPop | visitor popularity before 2019 | 0.0390 | 0.061 | 0.1% |
| ALS-MF | implicit MF on all pre-2019 reviews, query folded in | 0.0657 | 0.092 | 1.2% |
| ItemKNN | trip co-visitation (cosine) | 0.0757 | 0.104 | 34.2% |
| LR-noKG | two-stage: co-visitation pool → logistic reranker on 5 behaviour features | 0.0993 | 0.138 | 7.7% |
| **LR-KG (ours)** | same pool and model + 12 KG features (geo, category, attributes) | **0.1010** | **0.141** | 5.0% |

Rerankers: mean over 5 seeds (std ≤ 0.0002). The KG's gain over LR-noKG is +0.0017 NDCG@10, 95% paired
bootstrap CI [−0.0009, 0.0042], i.e. not significant. Full results, slices, cases, the pool sweep and the
reason audit are in `paper/main.tex` (`paper/main.pdf`).

## Setup

Python 3.13, CPU only (Apple M3, about 15 min end to end). Pinned versions are in `requirements.txt`.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

The two raw files are in `data/raw/` (`meta-Hawaii.json.gz`, 4.8 MB; `rating-Hawaii.csv.gz`, 59 MB), so no
download is needed. They are the unmodified files from
<https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/> (Hawaii subset).

## Reproduce

Run from `src/`, in this order. All settings (split dates, seeds, thresholds) live in `src/common.py`.

```bash
cd src
../.venv/bin/python 01_build_data.py        # 1. cleaning, visitor trips, time split, data statistics
../.venv/bin/python 02_validate.py          # 2. every design choice on validation trips only
../.venv/bin/python 02b_val_diagnostics.py  # 3. validation diagnostics behind design decisions (a) and R2
../.venv/bin/python 03_test.py              # 4. frozen design, test scored ONCE (writes results/final_test.lock)
../.venv/bin/python 02c_val_sensitivity.py  # 5. post-test, validation only: pool-size and near-radius sweep
../.venv/bin/python 05_audit.py             # 6. post-test, saved outputs only: reason audit vs raw data, win/loss pattern, R3 case
../.venv/bin/python 04_analysis.py          # 7. slices with CIs, errors, cases, paper/tables/numbers.tex
cd ../paper && tectonic main.tex
```

Slide figures (read saved results or the raw data only; no model is retrained and the test set is not rescored):

```bash
cd src
../.venv/bin/python 06_post_fixes.py   # Wilson CIs for the audit and mid-tail hit rates; Figure 2 at column width
../.venv/bin/python 07_slide_charts.py # charts in slides/charts/
../.venv/bin/python 08_place_map.py    # map of all catalogue places (metadata only)
../.venv/bin/python 09_gap_hist.py     # gaps between a visitor's consecutive reviews (raw ratings)
cd ../slides && python render_assets.py  # tables and diagrams in slides/assets/ and slides/deck_assets/
```

The test set was scored once on 2026-12-03. `03_test.py` refuses to run while `results/final_test.lock`
exists, and its outputs (`results/test_results.json`, `results/test_per_trip.pkl`, the seed-0 rankers
`results/ranker_*_seed0.pkl`) are committed, so steps 5–7 run without re-scoring the test set.
Every step needs `data/processed/`, which step 1 builds from the raw files in about 30 s; re-running step 1 on
2026-12-12 reproduced `results/dataset_report.json` exactly.

## Leakage controls

- Time split by trip start: ranker-training trips Jul–Dec 2018, validation Jan–Jun 2019, test Jul–Dec 2019.
  Trips that cross a boundary are dropped.
- KG statistics, co-visitation, popularity and ALS use only reviews before 2019-01-01; the reranker's
  training features use only data before 2018-07-01, so its training trips are unseen by its own features.
- Metadata fields scraped in 2021 that summarise later behaviour (`avg_rating`, `num_of_reviews`,
  `relative_results`, `state`) are removed before anything else.
- All tuning uses validation trips only. Changes after the test run (pool sweep, reason audit) are
  validation-only or read saved outputs, and are reported as post-test in the paper.

## Repository layout

| Path | Content |
|---|---|
| `src/common.py` | all settings (split dates, seeds, thresholds, paths) |
| `src/kg.py` | place KG (islands, towns, categories, coarse groups, MISC attributes, price, distance) and behaviour statistics |
| `src/models.py` | 17 features, recommenders (MostPop, ItemKNN, ALS, two-stage LR reranker), metrics |
| `src/reasons.py` | recommendation reasons from the reranker's per-feature contributions |
| `src/01_*.py` … `src/05_*.py` | one script per step (see Reproduce); `06_*` … `09_*` presentation fixes and slide figures |
| `results/*.json` | every number reported in the paper |
| `results/*.pkl` | frozen test outputs and seed-0 rankers, used by the analysis scripts |
| `data/raw/` | the two raw Google Local Hawaii files |
| `slides/` | slide charts, tables and diagrams; `ASSET_INDEX.md` maps them to slides |
| `paper/` | ACL-format report (`main.tex`, `references.bib`, `figures/`); `tables/numbers.tex` is generated by `04_analysis.py`, never typed by hand |
| `VERIFY.md` | checklist the team completes before submission |

## Data and license

The Google Local Reviews dataset (Li et al., 2022; Yan et al., 2023) is provided by the McAuley lab (UCSD)
for academic research. We include the unmodified Hawaii files in `data/raw/` so that the course staff can
reproduce every number; please cite the original papers and use the data for research only. The ratings file
holds the numeric user IDs as released by the dataset, place IDs, ratings and timestamps; no names or
review text. The committed results contain place
indices, ranks and aggregate statistics only.

## Known issue

The reason audit (`src/05_audit.py`) found that the same-group entry of the group-lift feature equals
1/P(group), a measure of how rare a group is rather than of repeat visits. The frozen test run is reported
as is; correcting it is the first next step listed in the paper.
