# HW3 G11 talk: speaker notes (8 minutes, 12 slides)

Open `HW3_G11_presentation.html` in a browser (arrow keys / space; `#5` opens slide 5) or present the PDF
`HW3_G11_presentation.pdf`. Target: ~40 s per slide; the cumulative time is the latest moment to leave each slide.

| # | Slide | Say (key points only) | Leave by |
|---|---|---|---|
| 1 | Title | We ask which extra information helps complete a Hawaii visitor's trip: knowledge about places, or behaviour from more people. Three numbers to remember: 21,328 places, accuracy stuck near 0.10, and small-place exposure from 0.8% to 3.1%. | 0:30 |
| 2 | Motivation | A visitor halfway through a trip; the app has seen 3.5 places on average and nothing else. A wrong pick costs a drive or a ferry. One phone screen: a good list is accurate, not only famous places, and explainable. | 1:10 |
| 3 | Task & data | Input: the first half of the places a visitor reviewed; positives: held-out places rated 4+. Reviews come in batches (65% of gaps under 10 minutes), so this is a proxy for the rest of the trip. Time split by trip start; statistics only use data before 2019. | 1:55 |
| 4 | Related work | Item–item CF including EASE; travellers vs locals; place-knowledge recommenders. Our difference: a controlled comparison where only one thing changes at a time. | 2:25 |
| 5 | Data processing | Option A: metadata into a knowledge graph (show the Kahalu'u triples) → 12 features. Option B: the same reviews, but who counts: 44k visitor trips vs 1.39M reviews from 438k users, residents included. Example: Sea Life Park → Honolulu Zoo. | 3:15 |
| 6 | Method | Main: EASE, one closed-form linear model, one matrix inverse, 21 s on a CPU. Score = sum of the weight rows of the places already visited; reason = the visited place with the largest weight. Variants: the same two-stage reranker with and without the 12 KG features. | 3:55 |
| 7 | Setup | Baselines and what each isolates. Disclosure, said plainly: run 1 tested the KG once; its null result led us to the data-scope question; run 2 was chosen on validation only, frozen, and scored once more. It is an exploratory second pass on a reused test set. | 4:40 |
| 8 | Results 1 | Every strong method lands between 0.0967 and 0.1021 NDCG@10, 28–35% above ItemKNN. Accuracy saturates. | 5:10 |
| 9 | Results 2 | Grey = validation, red = test. On validation EASE-all looked better than LR-KG; on test the gap is −0.0016 and the interval crosses zero. Data scope: positive but not significant. KG: never significant. Only adding a reranker on top of EASE is a small significant gain. Lesson: validation was optimistic. | 6:00 |
| 10 | Analysis 1 | The real difference is who gets shown. 31% of liked places are small (≤200 reviews); LR-KG gives them 0.8% of the screen, EASE-all 3.1%, interval [+2.1, +2.5]. Half of LR-KG's exposure goes to 27 places, EASE-all's to 74. Coverage doubles. | 6:45 |
| 11 | Analysis 2 | R1: residents' co-reviews link The Gazebo to Leoda's (rank 4 vs 24). R2: no co-reviews at all, only place knowledge finds the Hilton (KG rank 2). R3: rerankers push a mid-tail bottle shop off the screen; EASE-all ranks it 5. Slices agree: KG for off-path and island-hopping trips. | 7:30 |
| 12 | Conclusion | Neither option adds accuracy; wider data changes who is seen. Advice: prototype EASE-all, keep KG signals for sparse trips. Limits: two test passes, proxy task, exposure is not proof of fairness. Roles. Thank you. | 8:00 |

Likely questions
- *Is running the test twice cheating?* Run 2's design was fixed on validation and frozen with its comparisons before
  scoring; we report it as exploratory and do not claim a win. The run-1 numbers are unchanged.
- *Why EASE, not a neural model?* Simple item–item models are strong on short sessions (Dacrema et al., 2019); EASE
  isolates the data question with one hyper-parameter and builds in 21 s.
- *Residents are not travellers; why should their reviews help?* They link places co-reviewed by the same person;
  case R1 shows such a link (44 shared reviewers) that visitor trips alone barely contain.
- *Is more exposure for small places better?* Not by itself: it is an allocation measure. It matters because 31% of
  the places visitors actually liked are small, and accuracy does not drop.
