# HW3 G11 簡報素材索引

每頁對應的素材，檔名直接對應 `charts/`（圖表）和 `assets/`（表格、示意圖）裡的 PNG。

| 頁 | 主圖 / 表 | 輔助素材 |
|---|---|---|
| S1 標題 | — | （需要：夏威夷地圖） |
| S2 動機 | `assets/D08_phone_mock.png` | （需要：夏威夷地圖） |
| S3 資料 | `charts/02_data_funnel.png` | `assets/T02_cleaning_why.png`、`charts/01_rating_share.png`、`assets/T01_task_card.png`（備用） |
| S4 Finding #1 批次評論 | `assets/D01_review_batching.png` | `assets/D02_big_numbers.png`、`charts/03_long_tail.png` |
| S5 Related work | `assets/T04_gap_matrix.png` | `assets/T03_related_how_we_use.png` |
| S6 KG ＋ Finding #2 leakage | `assets/D04_kg_graph.png` | `assets/D03_kg_triples.png`、`assets/D07_leakage_card.png` |
| S7 Finding #3 負樣本 | `charts/04_sampled_vs_full.png` | — |
| S8 方法 | `assets/D05_pipeline.png` | `assets/T05_features_why.png`、`charts/11_feature_weights.png`（備用） |
| S9 評估協定 | `assets/D06_split_timeline.png` | `assets/T06_metrics.png` |
| S10 主結果 | `charts/06_gap_forest.png` | `assets/T07_main_results.png`、`assets/T08_val_vs_test.png` |
| S11 決策價值 | `charts/07_decision_value.png` | — |
| S12 Slices ＋ R1–R3 | `charts/13_slices_fig2.png` | `assets/T09_reasons_R1R3.png`、`charts/08_popularity_prior.png`、`charts/12_win_loss.png` |
| S13 案例 | `charts/09_case_dumbbell.png` | `assets/T10_cases.png` |
| S14 Finding #4 audit | `charts/10_audit_by_feature.png` | `assets/T14_audit_numbers.png`、`assets/D09_grouplift_bug.png`、`assets/T11_cost.png` |
| S15 結論 | `assets/T13_answer_rq.png` | `assets/T12_challenges.png` |
| Backup | `charts/05_pool_sweep.png`、`charts/11_feature_weights.png` | — |

**來源**：所有數字都來自 `results/*.json` 和 `paper/tables/numbers*.tex`。圖表由 `src/07_slide_charts.py` 產生；表格和示意圖的原始檔是 `slides/assets.html`，要改字直接改 HTML 再截圖。
