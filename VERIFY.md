# Before submitting: what the team must verify or fill in

Deadline: E3 upload Mon 2026-12-14 23:59 (no late files). Talk: Tue 2026-12-15, strictly 8 minutes.

## 1. Placeholders (the report gets 0 without a working GitHub link)
- [x] GitHub repo exists and is public: `https://github.com/26Fall-DataMining-G11/HW3-Recommender` (= `\repourl`).
- [ ] Push the final commit so the repo contains the run-2 code, results and paper.
- [x] E3 version (done 2026-12-08, 7 members): in `paper/main.tex` switch `\usepackage[review]{acl}` to `[preprint]` and put every member's
      name and student ID in `\author{...}` under the title. LLM Judge drafts: keep `[review]` and the Team ID only.
- [ ] `paper/sections/10_contrib.tex`: one concrete bullet per member (work done, sections/figures owned).
- [ ] AI Usage Statement (same file): confirm it is accurate (Claude Code + OpenAI Codex agents, see the text).
- [x] Slides, last slide: member names and IDs filled in (2026-12-08). To edit later: (open the HTML, press E, edit, Ctrl+S; then re-export
      the PDF, see section 6).
- [ ] E3 file names exactly: `HW3_G11.zip` containing `HW3_G11_report.pdf` and `HW3_G11_presentation.pdf`
      (−5 if wrong). Build them with the commands in section 6.

## 2. Protocol facts (do not break)
- Run 1: test scored once on 2026-12-03 (`results/final_test.lock`, `src/03_test.py`).
- Run 2: data-scope design chosen on validation only (`src/07_val_explore.py` → `results/selected_v2.json`), reviewed
  for leakage by an independent agent, then the test scored once more on 2026-12-07 (`results/final_test_v2.lock`,
  `src/03b_test_v2.py`). The paper discloses it as an exploratory second pass on a reused test set.
- Confirmation (2026-12-09): plan committed first (`results/confirm_prereg.json`), then all nine methods scored once
  on 5,000 never-scored test-period trips (`results/final_confirm.lock`, `src/03c_confirm.py`). It decides the claims.
- Never remove a lock file and never rerun any test script. Any further change is validation-only or reads
  saved outputs, and is labelled post-test.
- Known defect reported in the paper: the same-group lift (diagonal of `g_lift` in `src/kg.py`) equals 1/P(group).
  Do NOT fix it and rerun the test.
- Every number in the paper comes from `paper/tables/numbers.tex` (`src/04_analysis.py`, run 1) or
  `paper/tables/numbers_v2.tex` (`src/08_analysis_v2.py`, run 2) or `paper/tables/numbers_v3.tex`
  (`src/09_confirm_analysis.py`, confirmation). Never type a number by hand.

## 3. Citations
- [x] 16 entries in `paper/references.bib`; the 13 original ones checked 2026-12-03, the 3 new ones (Steck 2019,
      Sánchez & Dietz 2022, Ding et al. 2019) checked on Crossref 2026-12-07.
- [ ] Re-read the claims made about each cited paper (Related Work) if you edit them.

## 4. Integrity screen for the Judge (a flag sets the bonus to 0)
- [x] No sentence addressed to graders/reviewers/AI; no restatement of grading criteria (scanned 2026-12-07:
      only technical uses of "reviewer"/"score").
- [ ] Re-scan after every edit: `pdftotext paper/main.pdf - | grep -niE '\b(score|grade|reviewer|evaluator|rubric|criteria|judge)'`.

## 5. Page limit
- [x] Named preprint build (2026-12-09): body, Contributions and AI statement end on page 6; references are on page 7
      (the limit is 6 pages excluding references; the Judge reads pages 1-6).
      Chinese names use xeCJK; body fonts are set to TeX Gyre Termes/Heros + Inconsolata to keep the ACL Times look.
- [ ] Re-check after any edit: `pdftotext -f 7 -l 7 -layout paper/main.pdf - | head -3` must start with References.

## 6. Build commands
```bash
# paper (tectonic: see README; this machine uses /tmp/hw3-pipeline-tex/bin/tectonic)
cd paper && tectonic main.tex
# slides PDF (vector, 12 pages, 16:9) from the HTML deck
cd slides && chrome-headless-shell --no-sandbox --virtual-time-budget=8000 --no-pdf-header-footer \
    --print-to-pdf=HW3_G11_presentation.pdf "file://$PWD/HW3_G11_presentation.html?static"
# E3 zip
mkdir -p /tmp/e3 && cp paper/main.pdf /tmp/e3/HW3_G11_report.pdf && cp slides/HW3_G11_presentation.pdf /tmp/e3/ \
    && (cd /tmp/e3 && zip -j HW3_G11.zip HW3_G11_report.pdf HW3_G11_presentation.pdf)
```
