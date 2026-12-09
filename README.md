# HW3: Finishing the trip — place knowledge or wider behaviour data for completing Hawaii visitors' trips?

Data Mining HW3 (recommender systems). Team G11

**Task.** A visitor trip is a user whose Hawaii reviews all fall within 14 days (3–50 reviews). A method
sees the first ⌈n/2⌉ places the visitor reviewed (*query*) and ranks all 21,328 Hawaii places so that the
held-out places of the same trip rated ≥ 4 (*targets*) come first. Visitors review in batches (65% of
gaps < 10 min), so review order is not visit order: the held-out half is a proxy for the rest of the trip,
not a record of later visits. Data: Google Local Reviews, Hawaii subset (Li et al., ACL 2022; Yan et al.,
SIGIR 2023), <https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/>.

**Question.** Over visitor co-visitation, which helps more: structuring place metadata into a knowledge
graph (KG), or widening the behaviour data from visitor trips to all users' reviews (residents included),
in accuracy and in which places get exposure?

**Test results** (5,000 test trips, Jul–Dec 2019; full ranking, same candidates and metrics). Runs 1 and 2
are two passes over the same test set (see *Two test passes* below).

| Method | Run | Uses | NDCG@10 | Coverage@10 |
|---|---|---|---|---|
| MostPop | 1 | visitor popularity before 2019 | 0.0390 | 0.1% |
| ALS-MF | 1 | implicit MF on all pre-2019 reviews | 0.0657 | 1.2% |
| ItemKNN | 1 | visitor co-visitation (cosine) | 0.0757 | 34.2% |
| LR-noKG | 1 | co-visitation pool → logistic reranker, 5 behaviour features | 0.0993 | 7.7% |
| LR-KG | 1 | same + 12 KG features (geo, category, attributes) | 0.1010 | 5.0% |
| EASE-visitor | 2 | EASE (Steck 2019) on visitor trips | 0.0967 | 7.8% |
| EASE-all | 2 | EASE on all users' reviews, residents included | 0.0995 | 10.1% |
| LR-noKG+EASE | 2 | EASE pool → reranker, behaviour + EASE features | 0.1013 | 9.2% |
| LR-KG+EASE | 2 | same + 12 KG features | 0.1021 | 7.3% |

Accuracy saturates near 0.10: neither the KG (+0.0017 over LR-noKG, 95% CI [−0.0009, 0.0042]) nor wider data
(EASE-all vs EASE-visitor +0.0027, CI [−0.0004, 0.0058]; vs LR-KG −0.0016, CI [−0.0051, 0.0018]) is a
significant gain. Wider data changes who is recommended: EASE-all gives 3.1% of exposure to places with
≤ 200 prior reviews versus 0.8% for LR-KG (+2.3 points, CI [2.1, 2.5]) and doubles coverage. Details in
`paper/main.tex` (`paper/main.pdf`).

## Setup

Python 3.13, CPU only (Apple M3, about 15 min end to end). Pinned versions are in `requirements.txt`.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data/raw && cd data/raw
curl -O https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/meta-Hawaii.json.gz
curl -O https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/rating-Hawaii.csv.gz
cd ../..
```

## Reproduce

Run from `src/`, in this order. All settings (split dates, seeds, thresholds) live in `src/common.py`.

```bash
cd src
../.venv/bin/python 01_build_data.py        # 1. cleaning, visitor trips, time split, data statistics
../.venv/bin/python 02_validate.py          # 2. run-1 design choices on validation trips only
../.venv/bin/python 02b_val_diagnostics.py  # 3. validation diagnostics behind run-1 design decisions
../.venv/bin/python 03_test.py              # 4. run 1: frozen KG design, test scored ONCE (results/final_test.lock)
../.venv/bin/python 02c_val_sensitivity.py  # 5. post-test, validation only: pool-size and near-radius sweep
../.venv/bin/python 05_audit.py             # 6. post-test, saved outputs only: KG reason audit, win/loss pattern
../.venv/bin/python 04_analysis.py          # 7. run-1 slices, errors, cases, paper/tables/numbers.tex
../.venv/bin/python 06_exposure.py          # 8. post-test, saved outputs only: exposure of run-1 methods
../.venv/bin/python 07_val_explore.py       # 9. run-2 design on validation only -> results/selected_v2.json
../.venv/bin/python 03b_test_v2.py          # 10. run 2: frozen data-scope design, test scored ONCE (final_test_v2.lock)
../.venv/bin/python 08_analysis_v2.py       # 11. run-2 exposure, cases, EASE reason audit, paper/tables/numbers_v2.tex
../.venv/bin/python 03c_confirm.py          # 12. confirmation: 5,000 never-scored trips, scored ONCE (final_confirm.lock)
../.venv/bin/python 09_confirm_analysis.py  # 13. confirmation numbers, loss pattern, visitor-rule check -> numbers_v3.tex
cd ../paper && tectonic main.tex
```

**Two test passes.** Run 1 was scored once on 2026-12-03. Its result (the KG gain is not significant)
motivated a new question, so run 2 is a disclosed second, exploratory pass on a reused test set: its design
was chosen on validation only and frozen, with its comparisons pre-registered, in `results/selected_v2.json`
before the test was scored on 2026-12-07; run-1 per-trip outputs were reused, not rescored (an identity check
in `03b_test_v2.py` rebuilds them from the saved lists). Both test scripts refuse to run while their lock file
exists, and their outputs are committed, so the analysis steps run without re-scoring the test set.
**Confirmation pass.** Because run 2 reused the test trips, we committed a plan (`results/confirm_prereg.json`,
commit e78be8a) before scoring all nine frozen methods once on 5,000 Jul–Dec 2019 trips that no earlier step had
sampled (no shared trip or user). This pass decides the paper's claims: EASE-all is equivalent to LR-KG within
±0.005 NDCG@10, wider data improves EASE (+0.0045, Holm p=0.016), and KG features add no significant gain.
`03c_confirm.py --dry` checks the code on 50 validation trips without touching the sample.

Every step needs `data/processed/`, which step 1 builds from the raw files (see Setup).

## Leakage controls

- Time split by trip start: ranker-training trips Jul–Dec 2018, validation Jan–Jun 2019, test Jul–Dec 2019.
  Trips that cross a boundary are dropped.
- KG statistics, co-visitation, popularity and ALS use only reviews before 2019-01-01; the reranker's
  training features use only data before 2018-07-01, so its training trips are unseen by its own features.
- Metadata fields scraped in 2021 that summarise later behaviour (`avg_rating`, `num_of_reviews`,
  `relative_results`, `state`) are removed before anything else.
- All tuning uses validation trips only. Changes after run 1 (pool sweep, reason audit, exposure, the run-2
  design) are validation-only or read saved outputs, and are reported as post-test in the paper.
- EASE-all's all-review matrix contains no review by a train, validation or test user (none has a review
  before its cutoff). Visitor eligibility is decided from a user's whole timeline (a retrospective cohort).

## Repository layout

| Path | Content |
|---|---|
| `src/common.py` | all settings (split dates, seeds, thresholds, paths) |
| `src/kg.py` | place KG (islands, towns, categories, coarse groups, MISC attributes, price, distance) and behaviour statistics |
| `src/models.py` | 17 features, recommenders (MostPop, ItemKNN, ALS, two-stage LR reranker), metrics |
| `src/reasons.py` | recommendation reasons from the reranker's per-feature contributions |
| `src/ease.py` | EASE, the all-review / visitor-trip matrices and the EASE-based reranker (run 2) |
| `src/01_*.py` … `src/08_*.py` | one script per step (see Reproduce) |
| `results/*.json` | every number reported in the paper |
| `results/*.pkl` | frozen test outputs and seed-0 rankers, used by the analysis scripts |
| `paper/` | ACL-format report (`main.tex` + `sections/*.tex`, `references.bib`, `figures/`); `tables/numbers.tex` and `tables/numbers_v2.tex` are generated by `04_analysis.py` and `08_analysis_v2.py`, never typed by hand |
| `slides/` | 8-minute talk: `HW3_G11_presentation.html` (deck), `.pdf` (export), `speaker_notes.md` |
| `VERIFY.md` | checklist the team completes before submission |

## Data and license

The Google Local Reviews dataset is provided by the McAuley lab (UCSD) for academic research. This
repository ships the download commands and the code, not the raw or processed reviews: `data/` is
git-ignored. The committed results contain place indices, ranks and aggregate statistics only, no user
IDs or review text.

## Known issue

The reason audit (`src/05_audit.py`) found that the same-group entry of the group-lift feature equals
1/P(group), a measure of how rare a group is rather than of repeat visits. The frozen test run is reported
as is; correcting it is the first next step listed in the paper.
