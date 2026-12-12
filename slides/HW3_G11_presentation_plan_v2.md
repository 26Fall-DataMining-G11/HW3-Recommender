# HW3 G11 簡報規劃 v2：Finishing the Trip（8 分鐘）

這一版參考了 HW1 那組報得好的投影片，用他們的 7 個做法重新設計。所有圖都已經用 repo 的結果檔畫好，在 `charts/` 資料夾，檔名對應下面寫的 `📊 0X_...png`。這次沒有重新訓練，也沒有重新評分 test。

---

## 0. 從範例學到的 7 件事，以及在這份簡報的對應

| 範例組的做法 | 我們在哪一頁做 |
|---|---|
| 1. 每個主張旁邊放「Why / supporting evidence」欄 | S8 特徵表、S7 設計決策 |
| 2. EDA 圖直接推出方法（「圖 → 所以我們…」） | S3、S4：每張資料圖下面都有一條 **→ so we…** |
| 3. 評估協定寫清楚：切分、指標公式、每個符號的定義 | S9 |
| 4. 公平比較：同一組特徵、簡單 baseline、平均 ± SD | S9、S10 |
| 5. 評估決策價值，不只看準確度 | S11：「每 1,000 位遊客，有幾位的手機畫面上出現他真的會去的地方」 |
| 6. 誠實面對失敗：啞鈴圖、「Not resolved」表 | S13 案例啞鈴圖、S15 挑戰表 |
| 7. Related work 有「How we use it」欄，再加 ✓/— 缺口表 | S5 |

**額外加的一條主線：我們是怎麼發現問題的。** 這份研究最強的地方是一路踩到 5 個坑，而且每個坑都有一張圖證明。範例組只有一張 Challenges 表，我們把每個發現都放在它發生的那一頁，配圖講，最後再用一張表收尾（S15）。

**通用規則**
- 標題寫一句結論，不寫主題。
- 每頁一張主圖，其他文字不超過 3 行。
- 方法的顏色固定：ItemKNN 藍 `#2a78d6`、LR-noKG 橘 `#eb6834`、LR-KG 綠 `#1baf7a`、ALS 紫、MostPop 灰。圖檔已經用這組顏色。
- 每頁頁尾寫數字來源，例如「Table 4, 5 seeds」或「validation only」。
- 發現問題的頁面，右上角貼一個紅色小標籤 **🔍 Finding #n**，讓觀眾看出這是一條連續的偵查線。

---

## S1｜標題（0:00–0:15）

**畫面**
- 標題：*Finishing the Trip: Does a Place Knowledge Graph Help Complete Hawaii Visitors' Trips Beyond Co-Visitation?*
- Team G11、7 位成員姓名和學號、GitHub 連結（或 QR code）。
- 底部一行答案預告：**"Reranking beats co-visitation by 33%. The KG adds 1.7%, not significant. Here's why, and what it is good for."**

**講稿**
> 「我們的問題是：玩到一半的遊客下一站去哪？把地點知識做成 KG，到底能不能幫上忙？先講答案：幫不太上，但我們知道為什麼。」

---

## S2｜動機：使用者、決策、什麼是好推薦（0:15–0:55）

**標題**：*A visitor halfway through a trip has ~3 places of history and a few days left — a wrong pick costs a drive or a ferry*

**畫面（左右排）**
- 左：手繪風格的夏威夷群島示意圖（手畫或用 OSM，標註來源）。Kona 標上兩個已去地點（Kanaloa Octopus Farm、Ocean Rider），旁邊畫一支手機，顯示 Top-10。用虛線箭頭畫出 Oahu 到 Molokai 的跳島路線，**標註「18% of trips cover >1 island」**。
- 右：三張卡片
  - **User**：短期遊客，平均只有 **3.5** 個已去地點，沒有其他歷史紀錄（冷啟動）。
  - **Decision**：剩下幾天要加哪些地點。
  - **Good recommendation**：① 他之後真的去、而且評分 ≥4；② 排越前面越好，因為一個手機畫面只放 10 個；③ 推薦理由要能被驗證。

**RQ 放在底部橫條**：*Same candidates, same model: does a KG improve trip completion — for which travellers, at what cost?*

**講稿**
> 「這不是一般的電影推薦。遊客幾乎沒有歷史紀錄，平均只去過三個半地方，而且將近五分之一的旅程跨島，推錯就是多開一段車或多搭一趟船。」

---

## S3｜資料：從 307 萬則評論到 1.3 萬趟旅程（0:55–1:30）

**標題**：*From 3.07M Google reviews to 13,000 visitor trips — each filter has a reason*

**圖**：📊 `02_data_funnel.png`（漏斗圖）

**右側寫成「Why」欄**（範例做法 1）

| 步驟 | Why |
|---|---|
| 去重：每個使用者對每個地點只留最早一則 | 重複評論不代表又去了一次 |
| 使用者至少有 3 則評論 | 才能同時有 query 地點和 held-out 地點 |
| 所有評論落在 14 天內、最多 50 則 | 一般假期長度，用來排除當地居民和大量評論帳號 |
| 刪掉 1,460 趟跨越切分邊界的旅程 | 不讓同一趟旅程同時出現在 train 和 test |

**小圖**：📊 `01_rating_share.png`（評分分布）
- **→ so we…** 85% 的評論是 4–5 星，所以「有去過」幾乎分不出好壞，我們把 positive 定義成評分 ≥ 4。

---

## S4｜🔍 Finding #1：評論是一批一批寫的，所以任務要改（1:30–2:10）

**標題**：*Visitors write reviews in batches — review order is not visit order, so we predict a set, not "the next place"*

**畫面**
- 左邊放大的數字卡：**median gap 2.0 min · 65% of gaps < 10 min**。
- 中間畫一位遊客的時間軸示意圖：上排是實際造訪順序（D1 海灘 → D2 農場 → D4 餐廳），下排是評論時間，**全部擠在 D6 晚上 21:03–21:09**，再用紅色叉叉連到「next-place 任務在評分雜訊」。
- 右邊是長尾圖：📊 `03_long_tail.png`。前 5% 的地點拿到 55% 的評論，14% 的地點一則評論也沒有。

**→ so we…**（範例做法 2）
1. 不預測下一站，而是預測 held-out 的**整組地點**，用 Recall、NDCG 這類集合指標。
2. 明說 held-out 的一半只是代理指標，代表「剩下的行程」，不是真實的造訪順序。
3. 長尾 → 這正是 KG 理論上應該有幫助的地方，因為 CF 看不到冷門地點。

**講稿**
> 「我們一開始想做 next-place，但一看時間戳記就發現：遊客是回家後一口氣寫評論，中位數間隔兩分鐘。所以評論順序根本不是造訪順序，做 next-place 等於在評分雜訊。這是第一個發現，它直接改變了我們的任務定義。」

**手繪圖需求**：時間軸示意圖要自己畫。數字就是上面這兩個，不要編造某位真實使用者的時間。

---

## S5｜Related work：別人做了什麼，我們拿來怎麼用（2:10–2:35）✂ 可以縮短

**標題**：*Prior work changes knowledge and model together; we isolate the KG*

**表 1：How we use it**（範例做法 7）

| Work | What it does | How we use it |
|---|---|---|
| ItemKNN (Sarwar et al., 2001); session kNN (Ludewig & Jannach, 2018) | 用共現推薦；在短 session 上仍有競爭力 | 當作強 baseline，也是 stage-1 的檢索方法 |
| ALS (Hu et al., 2008) | implicit feedback 的矩陣分解 | baseline：latent factor 能不能贏過局部共現？ |
| KGAT (Wang et al., 2019); RippleNet (Wang et al., 2018) | 在 item KG 上傳遞使用者偏好 | 反面參考：它們同時換了知識和模型，我們只換知識 |
| Geo-influence POI (Ye et al., 2011) | 地理距離是很強的 POI 訊號 | 直接做成我們的 geo feature |
| YouTube two-stage (Covington et al., 2016) | 先檢索再排序 | 我們的 pipeline 架構 |
| Krichene & Rendle (2020) | sampled metrics 可能讓方法排名反轉 | 所以我們對全部 21,328 個地點排名 |

**表 2：✓/— 缺口表**（自己這一列標綠）

| | 短期遊客、只有一趟旅程 | item 知識 / 地理 | 同一個模型下隔離知識的效果 | 全 catalogue 排名 | 推薦理由對照原始資料檢查 |
|---|---|---|---|---|---|
| ItemKNN / session kNN | — | — | — | — | — |
| KGAT / RippleNet | — | ✓ | — | — | — |
| Geo POI (Ye 2011) | — | ✓ | — | — | — |
| **Ours** | ✓ | ✓ | ✓ | ✓ | ✓ |

> ⚠️ 打「—」的意思是「那篇論文沒有研究這一點」，不是「做錯了」。上台口頭也要這樣說，避免被問倒。

---

## S6｜資料處理：Place KG 長什麼樣子（2:35–3:05）

**標題**：*Static metadata → 227k-triple place KG in 0.3 s, no LLM*

**畫面**
- 左：Kahalu'u Beach Park 處理後的 6 條 triple（直接用報告 §4.1 那一塊，等寬字體）。這個地點同時是 Case #1 的答案，後面會再出現，記得預告「remember this beach」。
- 右：小型 KG 圖。中心是 Kahalu'u，往外連到 Big Island、Kahaluu-Keauhou、tourist attraction → *attraction*、Good for kids、Kona Surf Co.（0.0 km）。
- 底部 Why（為什麼用 KG，而不是直接用原始 metadata）：
  - 1.4k 個 category 字串太稀疏，`subtype_of` 把它們歸到 13 個 group（public beach 和 beach pavillion 都是 *beach*）。
  - 把共現拉到節點層級（group lift、category cosine），沒被一起造訪過的地點也有訊號。

**🔍 Finding #2（小紅框）：Leakage**
- 原始 metadata 裡的 `avg_rating`、`num_of_reviews`、`relative_results` 是 2021 年才爬的，等於把 test 期間的行為寫進了特徵。**我們在任何處理之前就刪掉。**

---

## S7｜🔍 Finding #3：負樣本抽法讓地理特徵「反向」（3:05–3:40）

**標題**：*Sampling "hard" negatives made geo features hurt — training on the whole pool fixed it*

**圖**：📊 `04_sampled_vs_full.png`（validation）

| 訓練方式 | behaviour only | + geo only | + all KG |
|---|---|---|---|
| sampled hard negatives（30 共現 + 30 最近 + 30 熱門） | 0.059 | **0.039 ↓** | 0.039 |
| 全部候選池（採用） | 0.0896 | — | **0.0921** |

**→ so we…**
- 抽樣出來的負樣本裡，近距離地點比例太高，模型學到「近 = 負」。改成用 test 時真正要排序的整個候選池訓練之後，訓練和推論的分布一致，geo 特徵就不再有害。
- 同一頁右下角再放兩個設計決策（Why 欄）：
  - **LR 而不是 LightGBM**：val 0.092 vs 0.087，而且 LR 每個特徵只有一個權重，才能生成推薦理由。
  - **兩階段**：在幾百個候選上訓練的模型，直接拿去排 21k 個地點會外插。

**講稿**
> 「第三個坑：我們照常見做法抽 hard negatives，結果加了地理特徵反而掉分。原因是抽出來的負樣本過度集中在附近地點。改用整個候選池訓練之後就修好了。這些全部是在 validation 上決定的。」

---

## S8｜方法：Pipeline 與 17 個特徵（3:40–4:15）

**標題**：*Co-visitation retrieves ~366 candidates; a logistic reranker scores 17 features — the KG enters only here*

**上半**：報告 Figure 1 的 pipeline 放大。KG 進來的步驟（orange）用綠框強調「the only difference vs LR-noKG」。

**下半：特徵表，加「Why / evidence」欄**（範例做法 1）

| Group | Features | Why we include it | Evidence (test / weights) |
|---|---|---|---|
| Behaviour (5) | co-visitation, popularity, visitor share | 遊客會跟著別人的路線走 | cov_sum 權重 **+0.64**、popularity **+0.50**，是最大的兩個 |
| KG geo | distance, same island/town, # near | 跳島、開車都很花成本 | log-distance **−0.54**、same island **+0.33**；拿掉 geo，NDCG −0.0014，CI 含 0 |
| KG category | category Jaccard, same group, group lift | 喜歡海灘的人會去下一個海灘 | 拿掉 category，Recall@10 −0.0031，**CI 不含 0** |
| KG attribute | MISC attributes, price | Good for kids 這類屬性 | 權重接近 0；拿掉 attr，**沒有可測到的差異** |

**可選小圖**：📊 `11_feature_weights.png`（放在 backup 也可以）

---

## S9｜評估協定：為什麼我們的數字可以相信（4:15–4:40）

**標題**：*Time split, validation-only tuning, one test run, full-catalogue ranking*

**左：時間軸**（手畫）
```
features <2018-07 | train trips Jul–Dec 2018 (6,000) | val 2019 H1 (2,000) | test 2019 H2 (5,000)
KG stats · co-visitation · popularity · ALS: only reviews < 2019-01-01
all tuning on val  →  test scored ONCE (lock file)
```

**右：指標公式**（範例做法 3，每個符號都定義）
- 對一趟旅程 *u*：*T_u* = held-out 且評分 ≥4 的地點，*L_u* = 我們的 top-10。
- **Recall@10** = |T_u ∩ L_u| / |T_u|
- **NDCG@10** = Σ_{k≤10} 1[L_u(k) ∈ T_u] / log₂(k+1)，除以理想排序的值
- **HR@10** = 1[T_u ∩ L_u ≠ ∅]
- **Coverage@10** = 所有 top-10 聯集的大小 / 21,328
- **顯著性**：每個 reranker 用 5 個 seed；gap 用 paired bootstrap，1,000 次，以旅程為單位重抽。

---

## S10｜主結果：先看正確的比較（4:40–5:25）★

**標題**：*The reranker beats co-visitation by 33% — but the KG itself adds +1.7%, and its CI includes zero*

**圖**：📊 `06_gap_forest.png`（森林圖，是這份簡報最重要的一張圖）
- 每一列是「ours 減某個方法」的 NDCG@10 差距，加上 95% CI。
- 綠色 = CI 不含 0，灰色 = 含 0。
- 黃色底那一列 **vs LR-noKG（only the KG differs）**：+0.0017 [−0.0009, +0.0042]。

**左下放小表**（Table 4 的主要四欄，最佳值粗體）

| Method | NDCG@10 | Recall@10 | HR@10 | Cov. |
|---|---|---|---|---|
| MostPop | 0.0390 | 0.061 | 0.141 | 0.1% |
| ALS-MF | 0.0657 ± 0.0006 | 0.092 | 0.209 | 1.2% |
| ItemKNN | 0.0757 | 0.104 | 0.229 | **34.2%** |
| LR-noKG | 0.0993 ± 0.0001 | 0.138 | 0.289 | 7.7% |
| **LR-KG (ours)** | **0.1010 ± 0.0002** | **0.141** | **0.293** | 5.0% |

**講稿**
> 「一般的報告會說『我們最好』。我們要強調的是要比較**對的對象**：贏 ItemKNN 三成是真的，但幾乎全是 reranker 的功勞。只換 KG 的那一列，信賴區間包含 0。所以我們的答案是：KG **沒有**顯著提升準確度。」

---

## S11｜決策價值：換成遊客的語言（5:25–5:45）

**標題**：*Per 1,000 visitors, 293 see a place they will actually visit — 64 more than co-visitation, 4 more than without the KG*

**圖**：📊 `07_decision_value.png`（範例做法 5：把 HR@10 換成「每 1,000 位遊客」）

| 方法 | 每 1,000 位遊客中，top-10 至少有一個之後會去、而且評 ≥4 的地點 |
|---|---|
| MostPop | 141 |
| ALS-MF | 209 |
| ItemKNN | 229 |
| LR-noKG | 289 |
| **LR-KG** | **293** |

**講稿**
> 「換成 app 的語言：每一千位遊客，reranker 多幫了六十幾位；KG 再多幫 4 位，而且這 4 位在統計上分不出是不是運氣。」

---

## S12｜在哪裡贏、在哪裡輸，以及原因 R1–R3（5:45–6:30）

**標題**：*The KG helps off-the-beaten-path trips (R1), adds little because co-visitation already knows geography (R2), and a popularity prior hides the mid-tail (R3)*

**左：Slice 圖**：報告的 Figure 2（新版欄寬圖 `paper/figures/slices.pdf`）
- 標出 off-path 那一組：0.0835 vs 0.0793，gap CI [0.0002, 0.0086]。
- 灰字註明：*8 slices tested → read as a direction, not a finding.*

**右：三個理由卡片，每張配一個證據數字**

| | 理由 | 證據 |
|---|---|---|
| **R1** | KG 透過 island、town、distance 在 co-visit 很少時傳遞證據 | off-path slice 的 gap 最大 |
| **R2** | Co-visitation 本身已經編碼地理；island feature 會懲罰跳島遊客 | 候選池內 co-visit 分數和距離的 Spearman ρ = **−0.46**；ItemKNN 的 top-10 有 **93%** 在主島 |
| **R3** | Reranker 學到很強的熱門度偏好 | 📊 `08_popularity_prior.png`：推薦地點的中位數評論數 **1,955** vs ItemKNN **613**；mid-tail 佔比 **23.1% → 1.0%**；mid-tail 目標命中率 ItemKNN **0.017** [0.013, 0.022] vs KG **0.003** [0.002, 0.006] |

**底部一行（Shared pattern）**：📊 `12_win_loss.png`
- KG 讓 **326** 個目標進入 top-10，也讓 **314** 個掉出去，兩組的特徵幾乎一樣。KG 主要只是把 co-visitation 已經找到的地點重新排序。

---

## S13｜案例：幫忙、搞砸、意見不同、輸給 baseline（6:30–7:10）★

**標題**：*Four cases, each tied to a reason — including one where our win had the wrong cause*

**圖**：📊 `09_case_dumbbell.png`（範例做法 6：啞鈴圖）
- 每一列是一個案例，x 軸是答案的排名（log scale），綠色區塊代表 top-10 = 命中。
- 箭頭從 LR-noKG 指向 LR-KG，一眼就能看出 KG 讓排名變好還是變差。

**每列右邊寫一句原因**

| # | 情境 | noKG → KG | 原因 |
|---|---|---|---|
| 1 helps | Kona 的章魚農場和 Ocean Rider → Kahalu'u Beach（S6 的那個海灘！） | 40 → **4** | **R1** 同島同鎮。但最大的貢獻來自有缺陷的 same-group lift，所以**這個勝利有一部分原因是錯的** |
| 2 hurts | Oahu 兩家餐廳 + Molokai 海灘 → Molokai Pizza Cafe | 9 → **69** | **R2** KG 相信多數地點所在的 Oahu，懲罰了跳島 |
| 3 differs | Kailua 可麗餅店 + Maui + Honolulu → Kailua Beach | 34 → **5**（ItemKNN 398） | **R1 + R3**：距離近又熱門，雖然從沒被一起造訪過 |
| 4 KNN wins | Sea Life Park、Wai'anae 港 → Dolphins and You tour（68 則評論） | 110 → 136（ItemKNN **6**） | **R3** 熱門度偏好把 Dole Plantation 這類景點排到前面；另外還有 **43** 個 mid-tail 目標也是一樣的狀況 |

**講稿重點**
- Case 1 回扣 S6 的海灘，觀眾會有「原來如此」的感覺。
- 主動說出「這個勝利有一部分原因是錯的」，接到下一頁的 audit。

---

## S14｜🔍 Finding #4：Reason audit 抓到自己的 bug（7:10–7:35）★

**標題**：*We checked 400 stated facts against raw data: 96.8% hold — and all 13 errors come from one defective feature*

**圖**：📊 `10_audit_by_feature.png`
- 每一類理由裡，事實成立是綠色、不成立是紅色。只有 same-group lift 出現紅色：21 條裡 13 條錯。

**右側**
- 事實層級：**387/400 = 96.8%**（95% CI [94.5%, 98.1%]）
- 推薦層級：**187/200 = 93.5%** 完全有根據（CI [89.2%, 96.2%]）
- **原因**：對角線上的 group-lift 等於 1/P(group)，量到的是「這個類別有多稀有」，不是「會不會重複造訪同一類」。
- **我們的處理**：照實回報，沒有修完 bug 再重跑 test（test 只跑一次）。修正列為下一個實驗，要在 validation 上做。

**成本放在角落小字**：KG 建置 0.3 s，不需要 LLM；推論每趟 1.3 ms，和 noKG 一樣。

**講稿**
> 「KG 的真正價值是推薦理由可以被驗證。我們真的拿原始資料去檢查，96.8% 的事實成立，而且剩下的錯誤全部來自同一個 feature。這個檢查抓到了我們自己的 bug。」

---

## S15｜結論、挑戰表、給使用者的建議（7:35–8:00）

**標題**：*Deploy the reranker; keep the KG for checkable reasons — the real headroom is the popularity prior*

**左：Answer to RQ（三行）**
1. **有沒有幫助？** NDCG@10 0.0993 → 0.1010（+1.7%），CI [−0.0009, 0.0042]，**不顯著**。
2. **對誰有幫助？** 可能是 off-path 的旅程（只是方向）；對跳島遊客反而有害。
3. **代價？** 建置 0.3 s，推論成本一樣；coverage 從 7.7% 降到 5.0%。

**右：挑戰表**（範例做法 6，最後一欄老實寫）

| 🔍 我們發現的問題 | 怎麼發現的 | 處理方式 | 狀態 |
|---|---|---|---|
| 評論是一批一批寫的 | 間隔中位數 2 分鐘 | 改成預測整組地點 | ✅ Resolved |
| 2021 年的欄位洩漏 test 資訊 | 檢查 metadata 的爬取時間 | 刪除 3 個欄位 | ✅ Resolved |
| Sampled negatives 讓 geo 特徵有害 | val 0.039 vs 0.092 | 改用整個候選池訓練 | ✅ Resolved |
| Same-group lift 有缺陷 | Reason audit：13/21 錯 | 照實回報 | ⚠️ Not resolved |
| 熱門度偏好擋住 mid-tail | Pool 召回 42% → 73%，NDCG 不變（📊 `05_pool_sweep.png`） | 下一步：popularity-debiased objective | ⚠️ Not resolved |
| 懲罰跳島遊客 | Case #2 | 下一步：改用「任一 query 所在的島」 | ⚠️ Not resolved |

**底部一行建議**：*For a travel app: ship the two-stage reranker now; add the KG for explanations after fixing the lift; spend the next sprint on de-biasing popularity.*

**頁尾**：成員分工一行；AI 使用聲明一行。

---

## Backup（Q&A 時才用）

| # | 內容 | 圖 |
|---|---|---|
| B1 | Pool sweep：檢索更多候選沒有用 | 📊 `05_pool_sweep.png` |
| B2 | 特徵權重（5 個 seed 平均） | 📊 `11_feature_weights.png` |
| B3 | 完整 Table 4，包含三個 ablation | — |
| B4 | Leakage 檢查清單，含時間切分的完整日期 | — |
| B5 | 推薦理由範例：*Kualoa Ranch — "popular with visitors (1,131 trips before 2019); visitors to Paradise Cove Luau also went here"*，兩個事實都成立 | — |

**Q&A 預備答案**

| 問題 | 回答 |
|---|---|
| 為什麼不用 LLM？ | 我們要在同一個模型下隔離 KG 的效果；LLM 會同時改變知識和模型，還有預訓練記憶的問題。 |
| Held-out 那一半不是真正的「之後」 | 對，因為評論是批次寫的（S4）。所以用集合指標，明說它是代理任務；所有方法用同一個代理任務，時間上也沒有洩漏。 |
| 為什麼不修 bug 再重跑？ | 那樣就違反「test 只跑一次」。修正會在 validation 上做。 |
| 為什麼沒有 LightGCN？ | kNN 在短 session 上和神經網路模型一樣有競爭力；我們的問題是 KG 有沒有用，關鍵的對照組是 LR-noKG。 |
| Off-path 的結果算發現嗎？ | 不算。8 個 slice 裡有 1 個 CI 不含 0，可能是運氣，所以我們只當作方向。 |

---

## 時間分配

| 頁 | 時長 | 累計 |
|---|---|---|
| S1 | 0:15 | 0:15 |
| S2 | 0:40 | 0:55 |
| S3 | 0:35 | 1:30 |
| S4 🔍 | 0:40 | 2:10 |
| S5 ✂ | 0:25 | 2:35 |
| S6 🔍 | 0:30 | 3:05 |
| S7 🔍 | 0:35 | 3:40 |
| S8 | 0:35 | 4:15 |
| S9 | 0:25 | 4:40 |
| S10 ★ | 0:45 | 5:25 |
| S11 | 0:20 | 5:45 |
| S12 | 0:45 | 6:30 |
| S13 ★ | 0:40 | 7:10 |
| S14 ★🔍 | 0:25 | 7:35 |
| S15 | 0:25 | 8:00 |

**超時的時候**：先把 S5 縮成只剩 ✓/— 表（−15 s），再把 S9 的公式移到 backup（−10 s）。S10、S13、S14 不能刪。

## 還要自己做的圖（repo 沒有，也沒有原始資料可以畫）
1. S2 夏威夷地圖和手機示意圖（用 OSM 的話要標註來源）。
2. S4 遊客評論時間軸示意圖。這是示意圖，不能做成某位真實使用者的資料。
3. S6 小型 KG 節點圖。
4. S8 pipeline：直接用報告的 Figure 1。
5. S9 時間軸。
