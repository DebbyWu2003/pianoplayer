# AI_fingering 模型全面重跑比較報告（2026-07-31）

本次把 `AI_fingering/` 中所有「有進行模型訓練」的 `.py` 檔全部重跑一次（純 CPU，本機無可用 GPU），逐一收集架構、特徵、超參數與準確度（GM, general match rate），整理出這份總覽。`bilstm_expressive_decode.py` 不在此列——它只載入既有 checkpoint 做解碼實驗，本身不訓練模型。

## 重跑過程中修正的問題（讓腳本能在本機正確執行）

- `bilstm.py`：內部寫死一個舊電腦的路徑（`C:\Users\debby\OneDrive\桌面\...`），在本機不存在，已改成跟其他腳本一致的 `C:\pianoplayer\PianoFingeringDataset_v1.2\PianoFingeringDataset_v1.2\FingeringFiles`。
- `lstm.py`：少了其他腳本都有的 `sys.stdout.reconfigure(encoding="utf-8")`，印出 emoji（🎹）時在 Windows 主控台編碼下直接 `UnicodeEncodeError` 崩潰，已補上同樣的修正。

以上都是「讓腳本能跑」的必要修正，沒有改動任何訓練邏輯、特徵或超參數。所有訓練都用 `MPLBACKEND=Agg` 執行，避免 `bilstm.py` 的 `plt.show()` 卡住背景程序；完整 log 存在 `AI_fingering/training_logs/`。

## ⚠️ 最重要的前提：不是所有腳本用同一份測試集

五支腳本（`lstm.py`、`bilstm_new.py`、`bilstm_hybrid_only.py`、`bilstm_pp_aux.py`、`bilstm_to_transformer.py`）都用同一套切分：訓練用 PIG piece 31–150（120 首雜項作曲家曲目，再切 15% 當驗證集），測試用 **piece 1–10 (Bach) / 11–20 (Mozart) / 21–30 (Chopin)**，三個作曲家獨立算 GM。

`bilstm.py` 用的是完全不同的切分：訓練 piece 1–120、測試 piece **121–150**。我查了 `PianoFingeringDataset_v1.2/List.csv`，121–150 其實是 Beethoven / Dvořák / Mendelssohn / Fauré / Tchaikovsky / Ravel / Scarlatti / Saint-Saëns / Satie / Scriabin / Schubert / Bartók / Albéniz / Chopin 的混合曲目，不是 Bach/Mozart/Chopin。**`bilstm.py` 的準確率數字因此不能跟其他 5 支直接比大小**，下面會分開列。

## 各模型架構與設定總覽

| 腳本 | 模型架構 | 特徵維度 | 序列處理方式 | 訓練/測試切分 | Epoch 上限 / 早停 | Batch |
|---|---|---|---|---|---|---|
| `lstm.py` | 單向 LSTM ×3 層（32 units） | 1（僅原始 MIDI 音高） | 固定窗口（半徑 5，共 11 音） | 訓練 31–150／測試 Bach·Mozart·Chopin | 60 / patience 8（val_accuracy） | 3 |
| `bilstm.py` | Bidirectional LSTM（128→64）+ BatchNorm + Dropout | 4（音高、音程、IOI、黑鍵） | 固定窗口（半徑 7，共 15 音） | **訓練 1–120／測試 121–150（混合作曲家，非 Bach/Mozart/Chopin）** | 80 / patience 12（val_loss） | 64 |
| `bilstm_new.py` | Bidirectional LSTM（128→64）+ LayerNorm，全曲可變長度＋Masking | 10 | 全曲序列（非窗口） | 訓練 31–150／測試 Bach·Mozart·Chopin | 80 / patience 12（val_loss） | 8 首曲子/批 |
| `bilstm_hybrid_only.py` | 同上（與 `bilstm_new.py` 共用同一個模型定義／訓練流程） | 10 | 全曲序列 | 同上 | 同上 | 同上 |
| `bilstm_pp_aux.py` | 同上 | 16（10 基礎 + PianoPlayer 建議指法 one-hot(5) + 成本(1)） | 全曲序列 | 同上 | 同上 | 同上 |
| `bilstm_to_transformer.py` | 2 層 Transformer Encoder（d_model=64, 4 heads, ff=128）+ 可學習位置嵌入，取窗口中心音分類 | 10 | 固定窗口（半徑 7，共 15 音） | 同上 | 80 / patience 12（val_loss） | 64 |

**解碼策略差異**（訓練完模型後，是否用 Viterbi hybrid 解碼把 PianoPlayer 的可彈性規則疊加上去）：

- `bilstm_new.py`：在驗證集上比較 raw vs hybrid 的 GM，**只有 hybrid 明顯贏過 raw（門檻 0.2%）才採用**，否則用 raw。本次重跑兩隻手都沒有贏過門檻，所以最終等於 raw。
- `bilstm_hybrid_only.py`：**固定套用 hybrid**（用驗證集找最佳懲罰參數），不論是否贏過 raw。
- `bilstm_pp_aux.py`：跟 `bilstm_new.py` 一樣是自動比較後選用（本次 RH 選 hybrid、LH 選 raw）。
- `bilstm_to_transformer.py`：per (手, 作曲家) 各自套用寫死的策略表，缺項則用驗證集自動調的懲罰值。

值得注意：`bilstm_new.py` 和 `bilstm_hybrid_only.py` 用的是**完全相同的模型定義、特徵、隨機種子**，兩次獨立訓練跑出來的 raw GM 逐位小數點全部一致（見下表），代表這套 pipeline 是可重現的，兩支腳本的差異純粹在解碼策略，不是模型本身不同。

## 準確度總表（GM，依樣本數加權平均，%）

### 與 Bach/Mozart/Chopin 測試集可直接比較的 5 個模型

| 模型 | RH Bach | RH Mozart | RH Chopin | LH Bach | LH Mozart | LH Chopin | **加權平均 GM** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lstm.py`（1 特徵） | 55.64 | 51.45 | 69.23 | 59.05 | 69.40 | 75.64 | **64.15%** |
| `bilstm_new.py`／`bilstm_hybrid_only.py` raw（10 特徵，底層模型） | 61.14 | 57.08 | 71.53 | 57.66 | 71.40 | 75.02 | **66.44%** |
| `bilstm_new.py` 實際輸出（本次自動選用結果） | 61.14 | 57.08 | 71.53 | 57.66 | 71.40 | 75.02 | **66.44%** |
| `bilstm_hybrid_only.py` 實際輸出（強制 hybrid） | 60.82 | 55.47 | 69.76 | 51.07 | 72.20 | 77.67 | **65.62%** |
| `bilstm_pp_aux.py` raw（16 特徵） | 58.91 | 55.02 | 69.63 | 55.93 | 67.58 | 74.33 | **64.44%** |
| `bilstm_pp_aux.py` 實際輸出（RH hybrid／LH raw） | 58.52 | 55.33 | 68.69 | 55.93 | 67.58 | 74.33 | **64.23%** |
| `bilstm_to_transformer.py` raw（10 特徵） | 59.75 | 54.63 | 71.13 | 59.45 | 67.92 | 76.28 | **65.75%** |
| `bilstm_to_transformer.py` 實際輸出（per 手/作曲家策略） | 58.04 | 53.52 | 68.72 | 59.45 | 66.83 | 76.99 | **64.76%** |

### `bilstm.py`（不同測試集，僅供參考，不可跟上表比較）

| 手 | 測試集組成 | 準確率 |
|---|---|---:|
| RH | piece 121–150（Beethoven/Dvořák/Mendelssohn/… 混合） | 70.80% |
| LH | 同上 | 71.62% |

### 補充：pitch-difference 重現實驗（2026-09-12，同一套切分，可直接比較）

`pitch_difference.py` 把 Guan & Zhao (2022) 的兩項關鍵設計搬進本專案 pipeline
（切分、10 類別權重、PieceBatchGenerator、hybrid 選用方法學都與上表一致，唯一
變數是輸入表示法 / 輸出轉移層）。詳細機制與逐步結果見
`pitch_difference_model_analysis_2026-09-10.md` §6。

| 模型 | 解碼 | 加權平均 GM |
|---|---|---:|
| `pitch_difference.py` PdF（pitch-difference 輸入） | raw | 64.08% |
| `pitch_difference.py` PdF | +IFR hybrid | 65.30% |
| `pitch_difference.py` PdF_WT（+ 方向拆分可學習轉移層） | dir-CRF raw | 66.14% |
| `pitch_difference.py` PdF_WT | dir-CRF +IFR HARD | 65.99% |

加進上面「可直接比較」的排名：PdF_WT dir-CRF raw（66.14%）僅次於
`bilstm_new.py`（66.44%），排名第 2，但仍未超過本專案既有 baseline；PdF 的兩種
解碼都低於 baseline。也就是說，論文自報的 pitch-difference 輸入 +11~13pt、
可學習轉移層 +5pt 的增益，在本專案已經疊了 10 維特徵 + IFR hybrid 的 baseline
上沒有重現——打平，不是提升。

### 補充二：規則式資料擴增（2026-09-14，負面結果）

用本專案既有的 PianoPlayer 規則引擎（`Hand.generate()`）幫合成的音階/琶音/
和弦練習曲標指法，混入訓練集重跑 `pitch_difference.py aug`（實作見
`augment_data.py`，細節見 `pitch_difference_model_analysis_2026-09-10.md`
§8.1）：

| 模型 | 解碼 | 無擴增 | 加擴增 | Δ |
|---|---|---:|---:|---:|
| PdF | raw | 64.08% | 63.70% | -0.38pt |
| PdF | +IFR adaptive | 65.30% | 65.41% | +0.11pt |
| PdF_WT | dir-CRF | 66.14% | 64.84% | -1.30pt |
| PdF_WT | +IFR HARD | 65.99% | 65.62% | -0.37pt |

沒有一個組合變好，PdF_WT 掉最多。原因：PianoPlayer 自己對真實 PIG 資料的
指法準確率只有 ~44%（見本文件結論一節），拿它標的合成資料訓練，等於混入
一批跟人類標註方式不一致的雜訊標籤。**這條路目前不建議繼續投入。**

### 補充三：baseline 的 5-fold CV 協定實驗（2026-09-14，正面但幅度小）

論文主消融用 35-fold CV（150 首曲池輪流當測試集），比本文件的固定切分寬鬆。
完整 35-fold 在純 CPU 環境要 17–35 小時，改用 5-fold 當低成本代理（實作見
`baseline_kfold.py`，細節見 `pitch_difference_model_analysis_2026-09-10.md`
§8.2）：`bilstm_new.py` 同一套架構/解碼邏輯，5 折測試預測拼起來（等於 150
首曲子全部各測一次）加權平均 GM **67.19%**，比本文件固定切分的 **66.44%**
高 **0.75pt**。方向支持「評測協定較寬鬆」的假設，但幅度遠小於論文對 HMM
自報的 2–3pt——代表評測協定不是本專案沒重現論文級增益的主因。

## 結論：目前表現最好的是哪個？

**`bilstm_new.py` 的底層 10 特徵全曲 BiLSTM（未套用 hybrid 解碼）目前表現最好，加權平均 GM 約 66.4%**，這剛好落在你印象中「66~68%」的範圍，證實這是目前這批模型的真實水準、不是記錯。具體排名（可比較的 5 個模型，依實際跑出來會輸出的數字）：

1. **`bilstm_new.py`（66.44%）**——10 維特徵、全曲序列 BiLSTM，本次驗證集判定 hybrid 解碼沒有明顯優勢，兩手都自動退回 raw。
2. **`bilstm_hybrid_only.py`（65.62%）**——同一個底層模型，但強制套用 hybrid 解碼，整體反而比不套用略差（RH 三個作曲家全部下滑，LH Bach 大幅下滑 6.6pt，只有 LH Mozart/Chopin 有小幅提升）。
3. **`bilstm_to_transformer.py`（64.76%）**——Transformer 架構本身（raw 65.75%）其實跟 BiLSTM 相當接近，只是它是「窗口取中心音分類」而非全曲序列，看不到整首曲子的長距依賴；套用 per 手/作曲家的 hybrid 策略後反而略降到 64.76%。
4. **`bilstm_pp_aux.py`（64.23%）**——16 維特徵（多了 PianoPlayer 建議指法）全面不如 10 維特徵版本，跟 `experiment_report.md` 先前的結論一致：PianoPlayer 自己的指法準確率只有 ~44%，當成輔助特徵是雜訊大於幫助。
5. **`lstm.py`（64.15%）**——只用 1 維原始音高特徵的陽春單向 LSTM，敬陪末座，但沒有差距很誇張，顯示光靠架構升級（LSTM→BiLSTM→Transformer）帶來的提升有限，**特徵工程（10 維 vs 1 維）的影響比模型架構更大**。

### 幾個值得記錄的觀察

- **Hybrid 解碼是把雙面刃**：所有套用 hybrid 的情況都大幅降低了物理限制違規數（例如 RH Bach 違規從 1663→542），但對 GM 準確率的影響時好時壞，沒有一致方向。這代表「彈得更合理（可彈性高）」跟「跟人類標註者選的指法一樣」是兩個不完全重疊的目標，`bilstm_new.py` 用驗證集門檻決定是否採用 hybrid 的保守做法，這次証明是對的（兩手都正確判斷不採用）。
- **`bilstm_pp_aux.py` 的失敗再次驗證**：這是第二次重跑，結果跟 `experiment_report.md` 完全一致（bit-for-bit 對得上），確認這條路線的負面結論穩定、不是雜訊。
- **`bilstm.py` 的 70.8%/71.6% 看起來比較高，但那是因為測試集不同**，不能拿來說「這個模型比較好」——它的測試曲目本身可能剛好比較規律／跟訓練分布更接近，等於一個資訊外洩程度不同的比較基準。
- 目前最好的 66.44% 跟你之前 `experiment_report.md` 建立的天花板分析（人類標註者一致率 72.0%，模型達 89.3%）是同一個模型家族、同一個資料切分，數字對得上，可以放心把 66.44% 當作這次重跑後的正式基準數字寫進論文。

## 檔案與 log 位置

- 完整訓練 log：`AI_fingering/training_logs/{lstm,bilstm_window,bilstm_new,bilstm_hybrid_only,bilstm_pp_aux,transformer}.log`
- 各模型的原始結果 CSV／混淆矩陣圖：`AI_fingering/outputs_lstm_all/`、`outputs_bilstm_hybrid/`（`bilstm_new.py`）、`outputs_bilstm_hybrid_only/`、`outputs_bilstm_pp_aux/`、`outputs_transformer_hybrid/`（`bilstm_to_transformer.py`）
- 訓練好的權重／模型檔：對應的 `checkpoints_*` 資料夾
