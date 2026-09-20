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

> **2026-09-12 更新：差異點 1、2 已在本專案重現（`pitch_difference.py`），
> 結果與論文自報的增益不符——單獨做在本專案已調過的 baseline 上是打平，不是
> 提升。細節見 §7。**

| # | 差異點 | 論文自報的貢獻 | 本專案現況 |
|---|---|---:|---|
| 1 | 輸入改用**相對音高差（pitch-difference）**，不是絕對音高／10 維特徵 | `Mgen` **+11~13pt**（最大單一因素） | **已重現（09-12）**：raw 64.08% / +IFR hybrid 65.30%，未超過 baseline 65.6–66.4% |
| 2 | 網路**內部**就有方向相依的**可學習手指轉移層** `WT`（上行、下行各一個矩陣） | `Mgen` **約 +5pt** | **已重現（09-12）**：dir-CRF 66.14% / +IFR HARD 65.99%，與 baseline 打平 |
| 3 | 預測時套 Table 1 prior rule（＝本專案 IFR 規則）＋ 規則式資料擴增 | prior rule 主要把 IFR→0，對 `Mgen` 影響小；擴增集 `Mgen` +1.23pt | IFR 規則已重建並驗證（08-12 報告 +1.5pt）；**資料擴增仍未做，是唯一還沒測過的槓桿** |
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

## 6. 重現實驗結果（2026-09-12）

用 `AI_fingering/pitch_difference.py` 把差異點 1、2 實作進本專案既有的全曲
BiLSTM pipeline（train/val/test 切分、10 類別權重、PieceBatchGenerator、
「驗證集比較 raw vs hybrid、明顯贏才採用」的方法學都與 `bilstm_new.py` 完全
一致，唯一變數是輸入表示法與輸出端的轉移層）。兩個變體都成功跑出結果：

| 變體 | 解碼 | 加權平均 GM | HARD 違規 |
|---|---|---:|---:|
| baseline（本專案 10 維特徵） | raw（`bilstm_new.py`） | 66.44% | — |
| baseline（本專案 10 維特徵） | 強制 hybrid（`bilstm_hybrid_only.py`） | 65.62% | — |
| PdF（差異點 1：pitch-difference 輸入） | raw | 64.08% | 363 |
| PdF（差異點 1：pitch-difference 輸入） | +IFR hybrid | 65.30% | 0 |
| PdF_WT（差異點 1+2：+ 方向拆分轉移層） | dir-CRF raw | 66.14% | 366 |
| PdF_WT（差異點 1+2：+ 方向拆分轉移層） | dir-CRF +IFR HARD | 65.99% | 0 |

（樣本數 n=50,014，兩手三位作曲家合計；完整明細見
`outputs_pitch_difference/pitch_difference_results.csv`。）

**兩個變體都沒有超過 baseline**——PdF 單獨低於 baseline 約 1–2pt，PdF_WT
（輸入表示法 + 轉移層一起上）追平但沒超過。跟論文自報的 +11~13pt / +5pt
差距很大。

### 過程中抓到並修好一個真的 bug

PdF_WT 第一次跑出來只有 27–30% GM，幾乎等於隨機猜（5 類）。追下去發現：
`PdfBiLSTMDirCRF` 的自訂 `train_step`/`test_step` 在 Keras 3 下沒有透過
`self.metrics` 正確曝露 loss——梯度其實有在正常更新（`optimizer.iterations`
持續增加、transition/unary 權重持續改變），但 `model.fit()` 回報給
`EarlyStopping(monitor="val_loss")` 的 loss 永遠顯示常數 0，導致它在第 1
epoch 就誤判「已是最佳」，`restore_best_weights` 把後面十幾個 epoch 真正學到
的東西全部丟掉。改用 `keras.metrics.Mean` tracker 曝露 loss 後重跑，數字才
變得合理（上表已是修正後的結果；修法見 commit
`2c892fe Fix PdF_WT loss tracking so EarlyStopping sees real values`）。

### 為什麼沒重現論文的增益？

最可能的原因，正好呼應 §5 強調的重點：論文的增益是相對它自己內部消融的
**較弱 baseline**（原始音高、逐音獨立 softmax）量出來的；本專案的 baseline
早就疊了 10 維特徵 + IFR hybrid 解碼，起點本來就比較高，所以差異點 1、2
單獨做上去能擠出的空間已經被 baseline 吃掉大半。另外這次重現**沒有做規則式
資料擴增**（差異點 3，論文 +1.2pt）、也是**固定 held-out 而非 35-fold CV**
（差異點 4，論文證實對分數有貢獻）——這兩者都還沒測。

---

## 7. 對本專案的意義

### 已經吃到的部分

- Table 1 prior rule（IFR）：08-12 報告 +1.5pt，已驗證。
- pitch-difference 輸入（差異點 1）：09-12 已重現，**在本專案 baseline 上打平
  （64.08–65.30%，未超過 66.44%）**。
- 方向拆分的可學習手指轉移層（差異點 2）：09-12 已重現，**打平
  （65.99–66.14%，與 66.44% 相當但未超過）**。

### 兩者都已在 09-14 測過，結果見 §8

1. **規則式資料擴增**（論文 +1.2pt）：09-14 已測，**負面結果**——PdF_WT
   dir-CRF 從 66.14% 掉到 64.84%（-1.3pt），其餘組合也持平或略降。
2. **改用 5-fold CV 協定重新量測**（差異點 4 的低成本代理實驗）：09-14 已測，
   **正面但幅度不大**——同一 baseline 架構從固定切分 66.44% 升到 5-fold
   67.19%（+0.75pt）。

### 與既有結論的一致性

pitch-difference 模型的重現結果不是「換架構沒用」的反例，反而是
`advisor_tasks_report_2026-08-28.md` 任務 5 結論的再次印證：
**特徵表示法 + 輸出約束的設計 > 模型容量**——只是本專案已經透過 10 維特徵
＋ IFR hybrid 解碼吃到了大部分這類好處，所以論文剩下的兩項設計（差異點 1、2）
單獨疊上去邊際效益已經很小；真正還沒被吃掉的槓桿是資料擴增與評測協定。

---

## 8. 第二輪重現實驗（2026-09-14）：資料擴增與 5-fold CV 協定

### 8.1 規則式資料擴增——負面結果

論文差異點 3 的擴增集部分（`Mgen` +1.23pt）用的是「PIG 指法規則分佈」合成
訓練樣本，本專案沒有那份分佈，改用專案既有、`bilstm_pp_aux.py` 也用過的
PianoPlayer 規則引擎（`pianoplayer.hand.Hand.generate()`）幫合成的音階／琶音／
和弦練習曲標指法（實作見 `AI_fingering/augment_data.py`：12 個調的大調/自然
小調音階、大調/小調琶音，各 2 個八度上行+下行；外加 12 個調 ×
{大三、小三、屬七、減七} × 所有轉位的 block 和弦練習——這批和弦刻意覆蓋
訓練集裡調性分布較少見的組合）。每手合成 59 首，混入 ~102 首真實訓練曲目
（只加訓練集，val/test 仍是純真實資料），用
`python pitch_difference.py aug` 重跑：

| 變體 | 解碼 | 無擴增（09-12） | 加擴增（09-14） | Δ |
|---|---|---:|---:|---:|
| PdF | raw | 64.08% | 63.70% | -0.38pt |
| PdF | +IFR adaptive | 65.30% | 65.41% | +0.11pt |
| PdF_WT | dir-CRF | 66.14% | 64.84% | **-1.30pt** |
| PdF_WT | +IFR HARD | 65.99% | 65.62% | -0.37pt |

**沒有任何一個組合變好**，PdF_WT 的 dir-CRF 掉最多。最可能的原因：
PianoPlayer 自己對真實 PIG 資料的指法準確率只有 ~44%（見
`model_comparison_2026-07-31.md`），拿它標的合成資料去訓練，等於把一批
「physically plausible 但不一定像人類彈法」的雜訊標籤（佔訓練集三分之一以上）
混進去。PdF_WT 的方向相依轉移層是專門學「人類怎麼換指」的統計模式，最容易被
這種雜訊稀釋，這解釋了它掉最多。**結論：規則式資料擴增本身沒問題，但標籤來源
很關鍵——用物理規則引擎（PianoPlayer）取代論文的「PIG 指法規則分佈」不是等價
替代，這條路在本專案目前不值得繼續投入，除非能換一個更貼近人類標註分布的
標籤來源。**

### 8.2 5-fold CV 協定——正面但幅度不大

差異點 4：論文主消融用 35-fold CV（150 首曲池，每折輪流當測試集），比本專案
固定 held-out（train 31-150 / test 1-30）寬鬆。完整 35-fold 在本機純 CPU
單一模型要 17-35 小時，不可行，改用 **5-fold 當低成本代理實驗**（實作見
`AI_fingering/baseline_kfold.py`）：150 首曲子固定種子打散切 5 折，每折 30
首當測試集、其餘 120 首當 train pool（再切 15% val），模型/特徵/解碼策略
完全比照 `bilstm_new.py`，5 折測試預測拼起來等於 150 首曲子全部各測一次：

| 協定 | 加權平均 GM | n |
|---|---:|---:|
| 固定切分（train 31-150 / test 1-30，`model_comparison_2026-07-31.md`） | 66.44% | — |
| 5-fold CV（同架構、同解碼邏輯，`baseline_kfold.py`） | **67.19%** | 100,040 |

**5-fold 比固定切分高 0.75pt**，方向與論文的假設一致（pooled CV 比固定
held-out 寬鬆），但幅度遠小於論文 §4.3.6 自報的、35-fold 對 HMM 的 2-3pt
增益——這符合預期：5-fold 只是 35-fold 的粗代理，且量的是不同模型
（本專案 baseline vs 論文的 HMM）。**結論：評測協定確實會墊高分數，但對本專案
這個 baseline 架構而言，效應只有不到 1pt，不是本專案沒重現論文級增益的主要
原因**——差異點 1、2 在本專案 baseline 上打平，主因還是本專案 baseline 已經
疊了 10 維特徵 + IFR hybrid，起點本來就比論文內部消融的弱 baseline 高，而不是
評測協定的寬鬆度。

折與折之間也能看出真實的曲目難度變異：5 折的單折 raw 測試 GM，RH 落在
64.90%~67.93%、LH 落在 66.15%~69.67%（見
`outputs_baseline_kfold/baseline_kfold_results.csv`），單一折的曲目組合就能讓
分數擺動 3pt 左右，固定切分只挑一種切法（Bach/Mozart/Chopin），數字本來就會
比取多種切法平均的 CV 結果更容易落在偏難或偏易的一端。

---

## 附：一句話給指導教授

> pitch-difference 模型論文自報贏 HMM 5–6pt，主要來自 (1) 把輸入改成相對音高
> 差（論文 +11~13pt）、(2) 網路內部的方向相依可學習轉移層（論文 +5pt）、
> (3) 規則式資料擴增（論文 +1.2pt）；另外它主消融用 35-fold CV，比固定
> held-out 寬鬆。我們把論文四個差異點全部在本專案重現過一輪：(1)(2) 單獨做在
> 本專案已調過的 baseline（10 維特徵 + IFR hybrid，66.44%）上打平，不是提升
> （PdF 64.1–65.3%、PdF_WT 66.0–66.1%）；(3) 用本專案既有的 PianoPlayer 規則
> 引擎幫合成音階/琶音/和弦標籤，結果是**負面**的（PdF_WT 掉 1.3pt）——標籤
> 品質（PianoPlayer 對真實資料只有 ~44% 準確率）比擴增本身更關鍵；(4) 改用
> 5-fold CV（35-fold 的低成本代理）重測 baseline，比固定切分**高 0.75pt**，
> 方向與論文假設一致，但幅度遠小於論文對 HMM 自報的 2–3pt，代表評測協定的
> 寬鬆度不是本專案沒重現論文級增益的主因。**四個差異點加總起來，本專案能吃到
> 的實測增益只有 IFR prior rule 的 +1.5pt 和協定效應的 +0.75pt，論文自報最大
> 的兩項（輸入表示法、可學習轉移層）在我們已經做過特徵工程的 baseline 上都不
> 成立。** 這進一步支持一個結論：本專案 baseline 早就透過 10 維特徵 + IFR
> hybrid 解碼吃到了這類設計能給的大部分好處，pitch-difference 論文的做法不是
> 萬能鑰匙，是跟我們現有做法高度重疊的另一條路徑。

---

## Sources

- [Estimation of playable piano fingering by pitch-difference fingering match model (Guan & Zhao, EURASIP JASMP 2022)](https://asmp-eurasipjournals.springeropen.com/articles/10.1186/s13636-022-00237-8) — arXiv:2108.09058
- [Statistical Learning and Estimation of Piano Fingering (Nakamura et al., Information Sciences 517, 2020)](https://www.sciencedirect.com/science/article/abs/pii/S0020025519310394) — PIG dataset、3rd-order HMM、固定測試集切分
- [Modeling Piano Fingering Decisions with Conditional Random Fields (Randolph et al., SMC 2023)](https://nlp.lab.uic.edu/wp-content/uploads/sites/314/2023/06/Randolph_CRF2.pdf)
- 本專案內部報告：`model_comparison_2026-07-31.md`、`ifr_experiment_report_2026-08-12.md`、`rule_ablation_report_2026-08-23.md`、`advisor_tasks_report_2026-08-28.md`
- `AI_fingering/ifr_rules.py` — Table 1 / IFR 規則的獨立重建
