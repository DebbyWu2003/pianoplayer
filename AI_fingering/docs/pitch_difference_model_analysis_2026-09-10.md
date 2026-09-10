# Pitch-difference 模型為什麼準確度最高？—— 機制分析報告（2026-09-10）

## 執行摘要（TL;DR）

`advisor_tasks_report_2026-08-28.md` 任務 5 的對照表裡，**pitch-difference
fingering matching 模型（Guan & Zhao 2022，EURASIP JASMP / arXiv:2108.09058）是
唯一突破 70% 的模型**，其餘所有架構（本專案 BiLSTM、TCN、文獻 CRF、文獻 HMM）
全部擠在 64–66% 的 2pt 帶狀區。本報告拆解它的做法，回答「為什麼它能到那麼高、
跟我們的模型差在哪」。

**結論：高分不是來自更強的模型——它的骨幹就是一個 3 層 BiLSTM，比本專案的
`bilstm_new.py` 還小還簡單。差距來自三個本專案模型沒做的設計，加上一部分是
評測協定較寬鬆。**

| # | 差異點 | 論文自報的貢獻 | 本專案現況 |
|---|---|---:|---|
| 1 | 輸入改用**相對音高差（pitch-difference）**，不是絕對音高／10 維特徵 | `Mgen` **+11~13pt**（最大單一因素） | 用 10 維特徵（`bilstm_new.py`）或原始音高（`lstm.py`） |
| 2 | 網路**內部**就有方向相依的**可學習手指轉移層** `WT`（上行、下行各一個矩陣） | `Mgen` **約 +5pt** | 逐音獨立 softmax；手指相容度事後才在 Viterbi 解碼疊規則（消融證明中性偏負） |
| 3 | 預測時套 Table 1 prior rule（＝本專案 IFR 規則）＋ 規則式資料擴增 | prior rule 主要把 IFR→0，對 `Mgen` 影響小；擴增集 `Mgen` +1.23pt | IFR 規則已重建並驗證（08-12 報告 +1.5pt）；無資料擴增 |
| 4 | 主消融用 **35-fold 交叉驗證**，非固定 held-out 測試集 | —（協定差異，非模型貢獻） | 本專案全部用 Nakamura 的固定切分 train 31–150 / test 1–30 |

**公平比對（同一個固定測試集）**：論文 §4.3.6 用跟 Nakamura 相同的測試集時，
對最強的 3rd-order HMM 的增益是 **`Mgen` +3pt / `Mhigh` +1.6pt**（不加擴增集則是
+2.1pt / +0.1pt）。所以 like-for-like 的真實優勢約 **2–3pt**，不是對照表看起來的
5–6pt——表裡那個落差有一部分是交叉驗證協定灌出來的。

---

## 1. 這個模型的結構（論文 Fig. 1）

三層：

1. **音符 → pitch-difference 轉換層**：不是神經網路，是特徵前處理。
2. **BiLSTM**：前向 + 後向兩層 LSTM，再一層全連接把 `2·hidden` 映射到 5 維指法
   機率 `λ(t)`。**這一層跟本專案的 BiLSTM 幾乎一模一樣。**
3. **finger-transferring layer**：一個方向相依的手指轉移矩陣 `WT`，自迴歸地
   接在 BiLSTM 輸出之後。

預測階段再額外套 Table 1 的 prior rule（決策函數 `T`）修剪不可能的指法路徑。

論文關鍵詞自己就寫「BI-LSTM; pitch-difference」——**模型容量不是賣點，輸入表示
法和輸出約束才是**。

---

## 2. 差異點 1：相對音高差輸入（最大的槓桿）

### 本專案的做法

- `bilstm_new.py`：10 維特徵（音高、音程、IOI、黑鍵旗標、手…）。
- `lstm.py`：1 維原始 MIDI 音高。
- `bilstm.py`：4 維（音高、音程、IOI、黑鍵）。

### Pitch-difference 的做法（論文公式 1）

把整條音符流轉成一串 `d(t)`：

```
d(t) = n·100                                  t = 1（序列開頭補位）
d(t) = x(t) − x(t−1) + n·100                  |x(t) − x(t−1)| < 12（一個八度內）
d(t) = 80·sgn(x(t) − x(t−1))                  |x(t) − x(t−1)| ≥ 12（跳進，只留方向）
```

其中 `n` = 同起音音符數（單音時 `n = 0`），`x(t)` 是 MIDI 音高，和弦內部由低到高
排序。整數 `d(t)` 最後編碼成向量 `e(t)` 才進網路。

### 為什麼這是決定性的

論文 §4.3.1 直接給數字：

- 右手 **555** 種單音＋和弦組合 → 壓成 **108** 種 pitch-difference token
- 左手 **564** → **101**
- 約 **5 倍的輸入空間縮減**

在只有 120–150 首曲的資料量下，把輸入詞彙砍這麼狠帶來三個好處：

1. **移調不變性**：C 大調音階和 D 大調音階變成同一條輸入序列，模型不必浪費容量
   學「這兩者要用相同指法」。
2. **符合人類標指法的方式**：論文明講「人在標指法時，主要注意的是相鄰音高的
   *變化*，而不是每個具體音高」。
3. **論文消融**：光換這個輸入表示法（LSTM／BiLSTM 骨幹不變），`Mgen` 分別
   **+12.76pt / +11.33pt**，`Mhigh` **+12.98pt / +12.46pt**，IFR 降 4.03pt / 2.54pt。
   這是所有因素裡最大的一個。

### 與本專案既有結論一致

`model_comparison_2026-07-31.md`：本專案 10 維 vs 1 維特徵差 2.3pt，比
LSTM→BiLSTM→Transformer 換架構的差距還大。`advisor_tasks_report_2026-08-28.md`
任務 5 結論：「換架構不是槓桿」。pitch-difference 模型是這句話最強的正面例證
——**它換的就是輸入表示法，不是模型**。

---

## 3. 差異點 2：網路內部的方向相依手指轉移層

### 論文的做法（公式 10–18）

一個**學出來的**手指轉移機率矩陣 `WT`，而且**上行、下行各一個**（`WT↑`、`WT↓`），
依當下的 `sgn(d(t))` 選用，然後自迴歸地套在前一步的指法分布上：

```
ỹ(t) = WT · y(t−1) + λ(t)          （訓練，公式 11）
ỹ(t) = (T · WT)ᵀ · y(t−1) + λ(t)   （預測，加上 prior rule 的路徑修剪 T，公式 17）
ŷ(t) = softmax(ỹ(t))
```

也就是模型自己的輸出會被一個「在這個旋律方向下，哪根手指可以接哪根手指」的
可學習表格約束住，而且這個約束是**訓練時就在網路裡**、跟 BiLSTM 一起學。

論文消融：加上這層（learned transfer regulation），`Mgen` **約 +5pt**
（experiment B→E）。

### 本專案的做法

BiLSTM 吐**逐音獨立的 softmax**；手指之間的相容度是**事後**在 Viterbi hybrid
解碼才用 PianoPlayer / IFR 規則疊上去。而本專案三份消融報告
（`rule_ablation_report_2026-08-23.md`、`ifr_experiment_report_2026-08-12.md`、
`advisor_tasks_report_2026-08-28.md`）一致顯示這層事後規則對本專案的 BiLSTM
是**中性偏負**——`anchor_ifr` 已是最佳，任何再加 PianoPlayer 單音規則的動作都在
扣分。

### 為什麼論文的 WT 比 CRF 好（跟本專案 `other_models.py` 的 BiLSTM-CRF 直接相關）

論文 §4.3.3 也試了 BiLSTM-CRF，結果**比不加還差**。論文的解釋：

- CRF 的轉移矩陣**不分方向**（direction-agnostic），只學指法標籤之間的統計相容度。
- 但手指轉移的合法性會**隨音階上行 / 下行翻轉**（Table 1 的鏡射對稱）。
- 所以「一個方向拆分的轉移矩陣」在理論上就優於 CRF，實驗也證實。

本專案 `other_models.py` 的 `BiLSTMCRF`（自寫線性鏈 CRF）尚未跑完，但這個
文獻結果預告了它大概率不會贏——**要贏得靠方向拆分，不是單純的可學習轉移**。

---

## 4. 差異點 3：Prior rule（＝本專案 IFR）＋ 資料擴增

### Table 1 prior rule

這條就是本專案 `ifr_rules.py` 重建的規則（`f(t−1)→f(t)` 在基準方向下若
`f(t) > f(t−1)` 且非拇指下穿則不可能，另一方向鏡射，左手 5→1 八度內換手例外）。

- 論文 §4.3.5：加上 prior rule 後 **IFR → 0**，但對 `Mgen` 只有小幅影響——它的
  作用是**保證可彈性**，不是衝 match rate。
- 本專案 08-12 報告把 hybrid 解碼的 PianoPlayer 物理規則換成這條 IFR 規則，
  拿到 **+1.5pt**（66.4→68.0），HARD 違規 3905→0。**這一塊我們已經吃到了。**

### 規則式資料擴增

論文用 PIG 的指法規則分布合成一批訓練樣本（音階、琶音、訓練集沒出現過的和弦
組合），加進訓練集：`Mgen` **+1.23pt**、`Mhigh` **+0.9pt**（experiment B→D）。

本專案完全沒有資料擴增（只訓練 PIG piece 31–150）。這正是
`advisor_tasks_report_2026-08-28.md` 任務 5 建議清單第 2 項（混入 APFD /
Beringer 音階琶音 rudiments）。

---

## 5. 差異點 4：評測協定

| | 本專案對照表 | Guan 論文主消融（§4.3.1–4.3.5） |
|---|---|---|
| 切分 | 固定 held-out：train 31–150、test 1–30（Bach 1–10 / Mozart 11–20 / Chopin 21–30） | **35-fold 交叉驗證**：150 首曲切 35 個不重疊子集，同一首曲的多版指法在同一子集 |
| 有效訓練資料 | 固定 120 首 | 每折 ~34/35 的資料，且每首曲都輪流進訓練 |
| 測試曲來源 | 3 個特定作曲家 | 同一個 150 首曲池 |

35-fold CV 明顯比固定 held-out 容易。**論文 §4.3.6 有做公平對照**：用跟
Nakamura [9] 相同的測試集時，對最強的 3rd-order HMM 的增益是：

- 加擴增集：`Mgen` **+3pt** / `Mhigh` **+1.6pt**
- 不加擴增集：`Mgen` **+2.1pt** / `Mhigh` **+0.1pt**

`advisor_tasks_report_2026-08-28.md` 引用的 **70.56%** 對應的是完整模型
（PdF 輸入 + learned transfer + prior rule + 擴增集）；HMM 在固定測試集約
64.5%（Nakamura 2020）。兩者相減看起來 ~6pt，但論文自報的**同測試集**增益只有
+3pt——差額來自 `Mgen` 多版 ground truth 平均方式、以及部分數字取自 CV 設定。

**like-for-like 的真實優勢：約 2–3pt over HMM，不是 5–6pt。**

---

## 6. 對本專案的意義

### 已經吃到的部分

- Table 1 prior rule（IFR）：08-12 報告 +1.5pt，已驗證。

### 沒吃到、且論文證明有效的部分（依投入報酬排序）

1. **把輸入改成 pitch-difference 表示法**（論文 +11~13pt 的來源）。成本低——
   只改特徵前處理，BiLSTM 骨幹、train/val/test 切分、評估指標都不用動。這是
   最值得做的單一實驗。
2. **加一個方向拆分的可學習手指轉移層**（`WT↑` / `WT↓`）接在 BiLSTM 輸出後，
   訓練時一起學（論文 +5pt）。比本專案 `other_models.py` 的 CRF 更值得做，
   因為論文已證實 CRF 這條路輸給方向拆分。
3. **規則式資料擴增**（論文 +1.2pt），與任務 5 建議清單第 2 項合併規劃。

### 與既有結論的一致性

pitch-difference 模型不是「換架構」的反例，而是
`advisor_tasks_report_2026-08-28.md` 任務 5 結論的最強正面例證：
**特徵表示法 + 輸出約束的設計 > 模型容量**。它用一個比本專案更小的 BiLSTM，
靠「怎麼餵資料、怎麼約束輸出」贏 2–3pt。

---

## 附：一句話給指導教授

> pitch-difference 模型贏，不是因為模型更大（它就是個 3 層 BiLSTM，比我們的還
> 小），而是因為 (1) 把輸入改成相對音高差、輸入空間縮 5 倍、自帶移調不變性
> ——這是最大單一因素（論文 +11~13pt），(2) 在網路內部放了一個方向相依的
> 可學習手指轉移層，取代我們事後才套的解碼規則（+5pt）。Prior rule（＝我們的
> IFR，已重現 +1.5pt）和資料擴增是次要的。而且它主消融用 35-fold 交叉驗證，
> 比我們的固定測試集寬鬆；在同一個測試集上公平比，對 HMM 的優勢是 2–3pt。
> 對我們專案唯一真正值得試的：把輸入重新編碼成 pitch-difference + 加一個方向
> 拆分的可學習轉移層。

---

## Sources

- [Estimation of playable piano fingering by pitch-difference fingering match model (Guan & Zhao, EURASIP JASMP 2022)](https://asmp-eurasipjournals.springeropen.com/articles/10.1186/s13636-022-00237-8) — arXiv:2108.09058
- [Statistical Learning and Estimation of Piano Fingering (Nakamura et al., Information Sciences 517, 2020)](https://www.sciencedirect.com/science/article/abs/pii/S0020025519310394) — PIG dataset、3rd-order HMM、固定測試集切分
- [Modeling Piano Fingering Decisions with Conditional Random Fields (Randolph et al., SMC 2023)](https://nlp.lab.uic.edu/wp-content/uploads/sites/314/2023/06/Randolph_CRF2.pdf)
- 本專案內部報告：`model_comparison_2026-07-31.md`、`ifr_experiment_report_2026-08-12.md`、`rule_ablation_report_2026-08-23.md`、`advisor_tasks_report_2026-08-28.md`
- `AI_fingering/ifr_rules.py` — Table 1 / IFR 規則的獨立重建
