# IFR 規則實驗報告（2026-08-12）

依教授指定的三個任務，把論文 Guan & Zhao, *Estimation of Playable Piano Fingering
by Pitch-difference Fingering Matching Model*（EURASIP J. Audio Speech Music
Process., 2022 / arXiv:2108.09058）的 IFR（incapable-performing fingering rate）
規則獨立拉出來做了兩組對照實驗，完全不影響現有 `bilstm_new.py` / `bilstm_hybrid_only.py`
/ `pig_pipeline.py` / `bilstm_common.py` 等既有實作（新規則全部寫在獨立的
`ifr_rules.py`，新實驗各自是獨立腳本）。第三項文獻整理另見
`video_fingering_literature_review_2026-08-12.md`。

## 論文 Table 1 規則的重建

PDF 抽字後表格符號本身無法直接複製，但用文字說明比對表格符號分佈，能唯一還原
出規則：以「左手上行音階／右手下行音階、無換手、|半音差|<12」為基準方向，
`f(t-1)→f(t)` 不可能，若且唯若 `f(t) > f(t-1)` 且非「拇指(1)過渡到 2/3/4」；
另一方向（右手上行／左手下行）是這條規則的鏡射。論文額外指出左手真實標註中有
合理的「5指→1指、一個八度內換手」，此規則對此組合放行。完整推導與程式碼見
`ifr_rules.py` 檔頭註解，並用單元測試核對過與論文原文例句一致（"transition from
finger 2, 3, or 4 to finger 1 is possible, and from finger 2 to finger 3 is
impossible"）。

Baseline 數字取自 `model_comparison_2026-07-31.md`：`bilstm_new.py`（10 維特徵、
全曲 BiLSTM、未清洗、PianoPlayer 物理規則 hybrid 解碼）加權平均 GM **66.44%**。

---

## Task 1：用 IFR 規則清洗 PIG 訓練資料，重新訓練 BiLSTM

**方法**（`bilstm_ifr_clean.py`）：訓練集裡每個相鄰單音音對，用論文 Table 1 規則
判斷 PIG 標註的指法轉移是否「不可能」；被判定不可能的音符位置，訓練時
sample_weight 直接歸零（視為不可信標籤，不計入 loss，但仍留在序列裡供 BiLSTM
看上下文，不刪除音符以免破壞樂句時間鄰接關係）。只清洗訓練集，驗證/測試集完全
比照原始 PIG 標註評估。除了「訓練資料是否清洗」，其餘（架構、10 維特徵、
train/val/test 切分、PianoPlayer 物理規則 hybrid 解碼）都跟 baseline 完全相同。

### 清洗規模

| 手 | 訓練音符數 | 被清洗（sample_weight=0）音符數 | 比例 | PIG 標註本身的 IFR |
|---|---:|---:|---:|---:|
| RH | 21,776 | 48 | 0.22% | 0.42%（48/11,486 個轉移） |
| LH | 16,401 | 46 | 0.28% | 0.56%（46/8,286 個轉移） |

PIG 人工標註本身的 IFR 就已經很低（0.4~0.6%），代表專業標註者的指法選擇絕大多數
本來就符合這條物理規則，可清洗的「噪音」量非常有限。

### 測試集 GM（依樣本數加權平均）

| 手 | 作曲家 | Baseline（未清洗） | IFR 清洗後 | Δ |
|---|---|---:|---:|---:|
| RH | Bach | 61.14% | 60.74% | -0.40 |
| RH | Mozart | 57.08% | 56.34% | -0.74 |
| RH | Chopin | 71.53% | 71.38% | -0.15 |
| LH | Bach | 57.66% | 56.85% | -0.81 |
| LH | Mozart | 71.40% | 66.99% | **-4.41** |
| LH | Chopin | 75.02% | 74.47% | -0.55 |
| **整體加權平均** | | **66.44%** | **65.37%** | **-1.07** |

兩手在驗證集上都選擇 raw 解碼（不套用 hybrid），跟 baseline 的策略選擇邏輯一致，
確保這裡的 GM 差異純粹來自訓練資料是否清洗，不是解碼策略不同造成的。

### 結論：假說不成立，資料清洗小幅拉低了準確度

跟 Task 1 原本「清洗後準確度會不會比較高」的假說相反，加權平均 GM 從 66.44%
降到 65.37%（-1.07pt），LH Mozart 甚至掉了 4.41pt。可能原因：

1. **清洗規模太小，訊噪比不利**：只清洗了 0.2~0.3% 的音符，這麼小的資料變動
   本身就不太可能帶來有意義的正面效果；而 sample_weight 歸零會讓模型少學到這些
   位置的上下文資訊，即使數量很少，也可能剛好去除了一些對特定作曲家（如
   LH Mozart）有幫助的訓練訊號。
2. **PIG 標註本身已經很乾淨**：如上表，PIG 人工標註的 IFR 只有 0.4~0.6%，
   遠低於「資料本身有大量不可彈奏噪音」的假設情境；這條清洗規則能發揮作用的
   前提（訓練資料裡有大量不合理標籤）在這個資料集上並不成立。
3. **訓練隨機性**：sample_weight 的調整會改變 loss 曲面與梯度路徑，即使固定
   隨機種子，也可能收斂到跟 baseline 不同的局部最佳解，−1.07pt 的整體差距中
   有一部分可能是優化路徑差異而非清洗本身的系統性效果，但 LH Mozart −4.41pt
   的量級已經超出單純訓練雜訊的合理範圍，值得後續用多組隨機種子重跑確認穩健性。

---

## Task 2：把 hybrid Viterbi 解碼的 PianoPlayer 物理規則換成論文 IFR 規則

**方法**（`bilstm_ifr_hybrid.py`）：直接載入 `bilstm_new.py` 已訓練好的
`checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras`（同一個已訓練模型，不重新
訓練，把「換了哪一種解碼規則」這個變數完全隔離出來，不受訓練隨機性干擾），
只重做「驗證集搜尋解碼參數 → 測試集評估」，分別用 (a) 原始 PianoPlayer 規則
（`pig_pipeline.py`，重現 baseline 數字）與 (b) 論文 IFR 規則（`ifr_rules.py`）
兩套 hybrid Viterbi 解碼。

### 測試集 GM（依樣本數加權平均）

| 解碼規則 | 加權平均 GM | 總 HARD 違規數 |
|---|---:|---:|
| raw（無 hybrid） | 66.44% | 3,905 |
| PianoPlayer 物理規則 hybrid（baseline） | 66.44%（兩手驗證集都判定 hybrid 沒有明顯優勢，退回 raw） | 3,905 |
| **論文 IFR 規則 hybrid** | **67.97%** | **0** |

### 各作曲家細節（GM，raw → IFR 規則 hybrid）

| 手 | 作曲家 | raw | IFR 規則 hybrid | Δ |
|---|---|---:|---:|---:|
| RH | Bach | 61.14% | 63.83% | +2.69 |
| RH | Mozart | 57.08% | 57.42% | +0.34 |
| RH | Chopin | 71.53% | 71.70% | +0.18 |
| LH | Bach | 57.66% | 60.30% | +2.65 |
| LH | Mozart | 71.40% | 73.53% | +2.13 |
| LH | Chopin | 75.02% | 76.81% | +1.78 |

六個「手×作曲家」組合全部正向或持平，沒有任何一組因為換規則而變差，完整數字見
`outputs_bilstm_ifr_hybrid/test_results_pianoplayer_vs_ifr.csv`（加權平均
66.44%→67.97% 即根據該 CSV 全部樣本數精確計算的結果）。

### 論文自己的 IFR 指標（不可彈奏比例）

| 手 | 作曲家 | PIG 標註 GT | raw 預測 | PianoPlayer hybrid | **IFR 規則 hybrid** |
|---|---|---:|---:|---:|---:|
| RH | Bach | 0.54% | 0.30% | 0.30% | **0.00%** |
| RH | Mozart | 0.46% | 0.65% | 0.65% | **0.00%** |
| RH | Chopin | 0.44% | 0.00% | 0.00% | **0.00%** |
| LH | Bach | 0.63% | 0.36% | 0.36% | **0.00%** |
| LH | Mozart | 0.50% | 0.33% | 0.33% | **0.00%** |
| LH | Chopin | 1.34% | 2.17% | 2.17% | **0.00%** |

### 結論：假說成立，且結果重現了論文的核心主張

用論文的 IFR 規則取代 PianoPlayer 的物理規則後：

1. **GM 提升 1.53pt**（66.44%→67.97%），且不是靠犧牲可彈奏性換來的——是在
   **同時**把 HARD 違規從 3,905 降到 0、IFR 指標在所有作曲家都壓到 0% 的情況下
   達成的。這跟論文 4.3.5 節的主張（"addition of prior knowledge reduces IFR
   to 0"）方向一致，且在本專案的資料切分/模型上重現出了同樣的效果。
2. PianoPlayer 物理規則版 hybrid 在兩手驗證集上都被判定沒有明顯優勢而退回 raw
   （跟 `model_comparison_2026-07-31.md` 原本的結論一致），代表 PianoPlayer 的
   crossing 規則對這個 BiLSTM 而言效果中性偏負；而 IFR 規則版本則穩定勝出，
   顯示問題出在原本的物理規則覆蓋範圍不夠精確（例如未區分拇指到小指的跨度
   限制），而不是「規則式約束」這個做法本身沒用。
3. **建議**：可以考慮把 `bilstm_new.py` / `bilstm_hybrid_only.py` 的
   hybrid 解碼規則來源，從 PianoPlayer 換成這裡驗證過的 IFR 規則（若要正式採用，
   需要另外評估並更新既有腳本，本次任務範疇只做獨立驗證，未動既有實作）。

---

## 檔案清單

| 檔案 | 內容 |
|---|---|
| `ifr_rules.py` | IFR/Table 1 規則、IFR 指標、Viterbi 混合解碼的獨立實作 |
| `bilstm_ifr_clean.py` | Task 1：IFR 清洗訓練資料 + 重新訓練 |
| `bilstm_ifr_hybrid.py` | Task 2：IFR 規則替換 PianoPlayer 規則的 hybrid 解碼 |
| `outputs_bilstm_ifr_clean/` | Task 1 的解碼掃描、清洗統計、混淆矩陣 |
| `outputs_bilstm_ifr_hybrid/` | Task 2 的解碼掃描、GM/IFR 比較表、混淆矩陣 |
| `checkpoints_bilstm_ifr_clean/` | Task 1 重新訓練出的模型權重 |
| `checkpoints_bilstm_ifr_hybrid/` | Task 2 兩套解碼策略參數（JSON） |
| `video_fingering_literature_review_2026-08-12.md` | 教授指定第三項任務：鋼琴影片鍵盤/指法偵測文獻整理 |

以上實驗未修改 `pig_pipeline.py`、`bilstm_common.py`、`bilstm_new.py`、
`bilstm_hybrid_only.py` 等任何既有檔案，`checkpoints_*` / `outputs_*` 目錄已在
`.gitignore` 中排除，不影響現有實作與版本控制狀態。
