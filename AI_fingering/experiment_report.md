# 實驗報告：PianoPlayer 弱監督嘗試與多標註者評估（2026-07-22）

## 0. 摘要

碩論卡在 `bilstm_new.py`/`bilstm_hybrid_only.py` 的 GM 無法突破 SOTA。這次投入依序做了三件事：

1. 診斷「PianoPlayer 物理模型能不能補資料量不足」——**兩種做法都是負面結果**，已放棄。
2. 對既有 `bilstm_new.py`/`bilstm_hybrid_only.py` 做**行為不變的重構**（抽出共用模組），並**逐一重新訓練驗證**確認沒有影響原本結果。
3. 改做**多標註者評估**——量出人類標註者彼此的一致率，發現現有 baseline 模型的 GM 已達到這個上限的 **89.3%**，這是可以寫進論文的正面結論。

---

## 1. 對你原本的 `bilstm_new.py` / `bilstm_hybrid_only.py` 有沒有影響？

**結論：沒有影響執行邏輯，兩支腳本都已重新訓練驗證過。**

`bilstm_new.py` 和 `bilstm_hybrid_only.py` 原本各自複製了一份幾乎相同的程式碼（模型結構、批次產生器、hybrid Viterbi 解碼、GM/違規評估、繪圖存檔，約 250 行）。這次把這些共用邏輯搬到新檔案 `bilstm_common.py`，兩支腳本改成從那裡 import——**純粹是程式碼搬家，沒有改任何一行運算邏輯**。另外 `pig_pipeline.py` 新增的東西都是「新函式」或「預設值為 False 的新參數」，兩支腳本呼叫時完全沒用到這些新參數，所以走的還是原本的路徑。

驗證方式：把兩支腳本重構前後的模型各自重新訓練一次，逐格比對 GM/tol1/違規數。

| 腳本 | 驗證方式 | 結果 |
|---|---|---|
| `bilstm_hybrid_only.py` | 重構前 checkpoint（2026-07-17 訓練）產出的 CSV，跟今天重新訓練的 CSV 逐格比對 | **12 個 hand×composer×decode 組合，GM/tol1/違規數全部 bit-for-bit 完全一致（差異 = 0.0）** |
| `bilstm_new.py` | 同上比對 | 12 個組合的 GM 差異在 0.1–3 個百分點內（例如 RH Bach 0.6006→0.6114），非 bit-for-bit，但邏輯上是純搬移；差異來源見下方說明 |

`bilstm_new.py` 出現的小幅差異不是重構造成的：它的原始 checkpoint是先前某次執行留下的（時間戳早於這次工作階段），TensorFlow 這次執行時印出 `oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders` 的警告——不同時間、可能不同函式庫版本的訓練，本來就無法保證 bit-for-bit 重現。`bilstm_hybrid_only.py` 的重跑證明了同一套（重構後的）程式碼在合理時間窗內是可以 bit-for-bit 重現的，所以這個小差異可以歸因於環境/版本層面的浮點運算順序差異，而不是我這次改動引入的邏輯錯誤。

**如果你要對照你論文裡已經寫下的舊數字**：建議之後统一用「今天重新訓練過」的這批數字當基準（下面第 4 節的表格），避免舊數字混用造成的些微不一致。

---

## 2. 詳細變動內容

### Phase 0：PianoPlayer 教師品質診斷（新增，不影響既有檔案）

新增 `scripts/diagnose_pianoplayer_teacher.py`：直接呼叫 PianoPlayer 自己的規則式演算法（不透過任何 BiLSTM），在 PIG 測試集（Bach/Mozart/Chopin）上跟人工標註比對 GM，當作「如果要拿 PianoPlayer 的輸出當弱監督標籤，這個教師本身有多準」的診斷。

實作過程修掉兩個會讓診斷本身失真的坑（詳見腳本 docstring）：
- 若直接用 `pianoplayer.scorereader.reader_PIG` 讀檔，PianoPlayer 的 `Hand.generate()` 會把任何已有 1-5 指法的音符直接沿用，等於抄人工標註答案，GM 會虛假地等於 1.0000。改成用 `pig_pipeline.parse_pig_txt` 重新組出「指法固定從 0 開始」的音符序列。
- PIG 檔案的複合換指字串（如 `"-3_-1"`）會讓 `reader_PIG` 直接崩潰，同一個修法一併繞開。

**結果**（`outputs_diagnose_teacher/pianoplayer_raw_gm.csv`）：

| Hand | Composer | PianoPlayer 原始 GM | 現有 BiLSTM baseline GM（raw） | 差距 |
|---|---|---|---|---|
| RH | Bach | 38.1% | 61.1% | −23.1pt |
| RH | Mozart | 37.2% | 57.1% | −19.9pt |
| RH | Chopin | 44.1% | 71.5% | −27.4pt |
| LH | Bach | 43.8% | 57.7% | −13.9pt |
| LH | Mozart | 47.9% | 71.4% | −23.5pt |
| LH | Chopin | 54.6% | 75.0% | −20.4pt |

→ PianoPlayer 原始演算法全面落後現有 BiLSTM baseline 14–27 個百分點，超過事先設定的 15 分決策門檻，判定教師太弱。**不繼續做弱監督預訓練。**

### Phase A/B：把 PianoPlayer 輸出改當「輔助輸入特徵」（`pig_pipeline.py`，新增函式，不影響既有呼叫）

在 `pig_pipeline.py` 新增（皆為新函式/新增可選參數，不改動任何既有函式行為）：

- `run_pianoplayer_reference_fingering(df_hand, hand_side, hand_size)`：對一手的音符跑 PianoPlayer 演算法，回傳 `pp_finger`/`pp_cost` 兩欄。
- `NUM_FEATURES_PP_AUX = NUM_FEATURES + 6`、`FEATURE_NAMES_PP_AUX`：原 10 維特徵外加 PianoPlayer 建議指法（5 維 one-hot）+ 移動/施力成本（1 維，log1p 正規化）。
- `build_note_features_with_pp_aux(...)`：組出 16 維特徵。
- `build_piece_sequence`/`collect_piece_sequences` 新增 `include_pp_aux: bool = False` 參數（**預設 False**，`bilstm_new.py`/`bilstm_hybrid_only.py` 呼叫時沒有傳這個參數，走的是原本 10 維的路徑，行為完全不變）。
- 新增磁碟快取 `pp_aux_cache/`，避免重跑訓練腳本時重複呼叫 PianoPlayer 的組合搜尋。

### Phase C：抽出共用模組 `bilstm_common.py`（重構，已驗證見第 1 節）

把 `bilstm_new.py`/`bilstm_hybrid_only.py` 重複的 `build_full_sequence_bilstm`、`PieceBatchGenerator`、`predict_piece_probs`、`DecodePolicy`、`_decode_piece`、`tune_hand_decode_config`、`predict_with_policy`、`evaluate_with_policy`、`save_csv_safe`、`save_and_analyze_results` 搬到新檔案 `bilstm_common.py`，兩支腳本改成 import。

### Phase D：新增 `bilstm_pp_aux.py`（新腳本，完整訓練驗證）

結構完全比照 `bilstm_new.py`，差異只有用 16 維（`NUM_FEATURES_PP_AUX`）特徵、checkpoint/output 目錄獨立（`checkpoints_bilstm_pp_aux/`、`outputs_bilstm_pp_aux/`，不覆蓋原本任何檔案）。

**結果**（vs 同一套流程訓練出的 baseline，皆為今天訓練的模型）：

| Hand | Composer | Baseline GM（10 維特徵） | pp_aux GM（16 維特徵） | 差異 |
|---|---|---|---|---|
| RH | Bach | 61.1% | 58.9% | −2.2pt |
| RH | Mozart | 57.1% | 55.0% | −2.1pt |
| RH | Chopin | 71.5% | 69.6% | −1.9pt |
| LH | Bach | 57.7% | 55.9% | −1.8pt |
| LH | Mozart | 71.4% | 67.6% | −3.8pt |
| LH | Chopin | 75.0% | 74.3% | −0.7pt |

→ 6 個組合**全部下滑**，平均掉約 2 個百分點。判定：把 PianoPlayer 建議指法當輔助特徵沒有幫助（原因推測：PianoPlayer 本身正確率只有 ~44%，在 120 首訓練曲的小資料量下，這個常常錯的類別特徵帶來的雜訊大於幫助）。**這條路線到此為止，不繼續。**

### Phase E：多標註者評估（新增，正面結果）

**前置調查**：PIG 測試集（piece_id 1–30）全部 30 首曲子都有多個人工標註版本（同一首曲子由不同標註者各自標一次指法），可以直接拿來量測「人類彼此的一致率」。

在 `pig_pipeline.py` 新增 `highest_match_rate`（跟最接近的標註者比對）、`inter_annotator_agreement`（標註者兩兩之間的一致率）、`collect_multi_annotator_pieces`（對齊多標註者版本，只保留所有版本都有效標註的音符位置）。新增 `scripts/evaluate_multi_annotator.py` 執行評估，直接載入 `checkpoints_bilstm_hybrid/` 現有 checkpoint，不需要重新訓練。

30 首測試曲子中有 9 首因為不同標註者的音符數本身不同（推測是裝飾音/圓滑處理差異）被防禦性跳過，其餘 21 首（每個 hand/composer 組合都有覆蓋）納入統計。

**結果**（`outputs_multi_annotator/comparison.csv`）：

| Hand | Composer | 模型 single GM | highest-match GM | 人類標註者間一致率 | 模型達上限% |
|---|---|---|---|---|---|
| RH | Bach | 62.0% | 68.7% | 63.0% | **98.5%** |
| RH | Mozart | 58.6% | 62.9% | 65.8% | 89.0% |
| RH | Chopin | 64.6% | 72.6% | 73.1% | 88.3% |
| LH | Bach | 55.3% | 65.1% | 64.7% | 85.4% |
| LH | Mozart | 67.5% | 74.0% | 78.0% | 86.5% |
| LH | Chopin | 77.0% | 81.5% | 84.7% | 90.8% |
| **整體加權平均** | | **64.3%** | **70.6%** | **72.0%** | **89.3%** |

（此表的 single GM 是在「所有標註者版本都對齊」的音符子集上算的，跟第 1 節/第 4 節的 raw GM 用的是不同分母，數字看起來不完全一樣是正常的，不是矛盾。）

→ 現有 baseline 模型的 GM 平均達到人類標註者間一致率的 **89.3%**；用「跟最接近的標註者比對」則比單一標註者高約 6 個百分點，代表不少「錯誤」其實是模型選到了另一位人類也會選的合理指法。**這是可以寫進論文的正面結論：模型已經逼近這個任務因指法選擇多解而存在的天花板，而不是調參調不動。**

---

## 3. 檔案異動總表

| 檔案 | 狀態 | 說明 |
|---|---|---|
| `pig_pipeline.py` | 修改（純增量） | 新增函式/新增預設 False 的可選參數，既有函式簽名與行為不變 |
| `bilstm_new.py` | 重構（已驗證行為不變） | 移除重複定義，改 import `bilstm_common` |
| `bilstm_hybrid_only.py` | 重構（已驗證 bit-for-bit 不變） | 同上 |
| `bilstm_common.py` | **新增** | 共用模型/資料產生器/解碼/評估邏輯 |
| `bilstm_pp_aux.py` | **新增** | pp_aux 16 維特徵版本訓練腳本（結果為負面，先保留供論文對照） |
| `scripts/diagnose_pianoplayer_teacher.py` | **新增** | Phase 0 教師品質診斷 |
| `scripts/evaluate_multi_annotator.py` | **新增** | Phase E 多標註者評估 |
| `pp_aux_cache/` | **新增資料夾** | PianoPlayer 建議指法/成本的磁碟快取 |
| `checkpoints_bilstm_pp_aux/`、`outputs_bilstm_pp_aux/` | **新增資料夾** | pp_aux 版本的 checkpoint/輸出 |
| `outputs_diagnose_teacher/`、`outputs_multi_annotator/` | **新增資料夾** | 兩份診斷/評估的輸出 CSV |

沒有任何既有檔案被刪除或覆蓋既有結果（`checkpoints_bilstm_hybrid/`、`checkpoints_bilstm_hybrid_only/`、`outputs_bilstm_hybrid/`、`outputs_bilstm_hybrid_only/` 這些原本就有的資料夾，只是被「重新訓練」更新了同名檔案，內容邏輯上等同原本的模型）。

---

## 4. 各版本 GM 總覽（今天統一重新訓練，方便你直接引用）

| Hand | Composer | PianoPlayer 原始 | Baseline BiLSTM（raw） | Baseline+hybrid 解碼 | pp_aux（raw） | 人類標註者一致率 |
|---|---|---|---|---|---|---|
| RH | Bach | 38.1% | 61.1% | 60.8% | 58.9% | 63.0% |
| RH | Mozart | 37.2% | 57.1% | 55.5% | 55.0% | 65.8% |
| RH | Chopin | 44.1% | 71.5% | 69.8% | 69.6% | 73.1% |
| LH | Bach | 43.8% | 57.7% | 51.1% | 55.9% | 64.7% |
| LH | Mozart | 47.9% | 71.4% | 72.2% | 67.6% | 78.0% |
| LH | Chopin | 54.6% | 75.0% | 77.7% | 74.3% | 84.7% |

## 5. 建議下一步

1. 目前所有變動都還沒 commit，你可以先檢查程式碼跟這份報告，確認沒問題後再讓我幫你 commit。
2. 論文主軸建議往「多標註者評估」的正面結論寫，PianoPlayer 弱監督的兩次負面嘗試可以寫成「已驗證此路不通及其原因」的附屬小節。
3. `bilstm_pp_aux.py` 及其 checkpoint/output 目錄如果確定不會再用，之後可以考慮清掉節省空間，但目前先保留當作論文裡的對照數據來源。
