# 設計文件：表情感知指法解碼與研究敘事整合

日期：2026-07-28
狀態：待使用者確認

## 0. 背景與動機

碩論目前有三條並行的研究線，各自卡在不同地方：

1. **BiLSTM + PianoPlayer 混合解碼指法**（`bilstm_hybrid_only.py`）：GM 無法突破 SOTA。但 `AI_fingering/experiment_report.md`（2026-07-22）已用「多標註者一致率」分析證明，現有 baseline 模型的 GM 已達到人類標註者彼此一致率上限的 89.3%——這是可以直接寫進論文的正面結論，只是尚未整合進最終敘事。
2. **樂譜表情分析**（`expression_analysis.py`）：規則式 valence/arousal 估計，卡在「沒有客觀指標證明可信度」。經查，`vgmidi_benchmark.py`（尚未 commit）已用 VGMIDI 200 首曲子的人類標註驗證過：**arousal 有真實但偏弱的正相關**（平均 r=+0.198，74% 曲子方向正確），**valence 幾乎無相關**（平均 r=−0.038），且即使限定「已知調性」的 141 首子集，valence 相關係數仍是負的（−0.051）——證明「大調=正向/小調=負向」的核心假設在此語料上不成立，不是資料缺失造成的假象。
3. **PianoPlayer 核心演算法工程改進**（`pianoplayer/hand.py`，尚未 commit）：把 `optimize_seq` 的 DFS 搜尋在 `preserve_posture_memory=False` 時改寫成 O(depth×25) 的 Viterbi DP，並修掉尾端音符用「重複最後一音」湊滿 9 音窗口的正確性問題。`tests/test_hand_regression.py` 新增的 `test_viterbi_matches_dfs_without_posture_memory` 已證明 DFS 與 DP 輸出在誤差 1e-9 內完全一致——這是一個已驗證行為不變的效能/正確性工程貢獻，目前未被納入任何論文敘事。

使用者決定：不追求「打敗 SOTA」這個單一指標，而是把第 1、2、3 點整合成一個連貫的研究敘事——「一個混合神經符號指法系統，用扎實的演算法工程使其可用，用人類一致率誠實評估效能天花板，並嘗試把已驗證有效的表情訊號（arousal）接入解碼決策，同時誠實報告表情訊號中無效的部分（valence）」。

## 1. 目標與非目標

**目標**
- 讓表情分析（目前只用於「事後驗證」）真正影響指法解碼決策，把兩條原本各自打折的研究線接成一個整合貢獻。
- 把 Viterbi DP 工程改進正式寫進研究敘事，附上已存在的等價性測試證據。
- 產出一份整合報告，誠實呈現 arousal 有效、valence 無效的驗證結果與其對系統設計的影響。
- **完全不修改任何現有檔案**：所有新行為都放在新檔案裡，現有訓練結果、checkpoint、報告不受影響。

**非目標**
- 不重新訓練 BiLSTM 模型本身（本設計只改解碼階段邏輯，沿用現有 checkpoint）。
- 不嘗試「修好」valence 公式（已在前一輪討論中決定：valence 驗證失敗直接誠實報告，不投入工程時間搶救）。
- 不修改 `pianoplayer/hand.py` 或 `pig_pipeline.py` 既有函式的行為。

## 2. 架構原則：只新增，不修改

三個新檔案，全部只 import 既有模組的公開函式/類別，不修改既有檔案任何一行：

```
AI_fingering/
  expressive_pipeline.py        # 新增：逐音局部 arousal 代理 + 表情感知 Viterbi 解碼
  bilstm_expressive_decode.py   # 新增：載入既有 checkpoint，評估 baseline vs expressive 解碼
  expressive_decode_report.md   # 新增：整合三條線的研究敘事報告
```

## 3. 元件設計

### 3.1 `expressive_pipeline.py`

**`compute_local_arousal(df_hand: pd.DataFrame) -> np.ndarray`**

輸入：`pig_pipeline.parse_pig_txt` 產出、已經 `_annotate_chords` 過的單手 DataFrame（欄位含 `onset_time`、`offset_time`、`onset_vel`、`temp_midi`，這些在 PIG 資料裡本來就有，不需要額外資料源）。

輸出：長度等於音符數的 `(N,)` 陣列，每個音一個 arousal 值（範圍 [-1, 1]，正值＝激動/高能量）。

沿用 `expression_analysis.py` 裡已用 VGMIDI 驗證過方向性的四個 arousal 成分，但把「逐小節」改成「逐音局部窗口」估計（PIG 資料沒有小節編號，也沒有調性/速度標記）：

| 成分 | PIG 資料來源 | 對應 expression_analysis.py 原始成分 |
|---|---|---|
| 局部速度 | 相鄰音 onset 間隔（IOI）倒數，與 `pig_pipeline.build_note_features` 的 `ioi_log` 同源 | tempo_signal |
| 力度 | `onset_vel` 正規化，與 `onset_vel_norm` 同源 | dynamics_signal |
| 音程跳進 | 相鄰音音高差，與 `interval` 同源 | interval_signal |
| 圓滑/斷奏 | 發聲時長（offset−onset）／到下一音起奏間隔的比值 | staccato_ratio |

**明確排除**：原公式裡的「調性（mode）」與「小節密度」不納入——前者已被 VGMIDI 驗證證明無效（即使排除資料缺失干擾），後者在無小節結構的 PIG 資料上不適用。這個代理值**只使用已驗證有效的 arousal，完全不觸碰驗證無效的 valence**。

具體權重與局部窗口大小（例如取前後幾個音的滾動窗口）留給實作階段依驗證集微調，設計上比照現有 `recommend_decode_config` 的網格搜尋方法論。

**`viterbi_hybrid_decode_expressive(emission_probs, events, local_arousal, ...) -> np.ndarray`**

複製 `pig_pipeline.viterbi_hybrid_decode` 的 Viterbi 動態規劃邏輯，額外吃一個逐音 `local_arousal` 陣列，讓每個時間步的 `soft_log_penalty` / `transition_weight` 依該音的局部 arousal 值動態縮放（例如高 arousal 時放寬 SOFT 規則懲罰），而非整首曲子固定一組參數。HARD 規則（生理不可能的指法）不受 arousal 影響，永遠禁止——這點與現有 `tiered` 模式的設計原則一致，只改 SOFT 規則的懲罰強度。

只 import `pig_pipeline` 現有的 `transition_rule_severity`、`hand_size_factor`、`direction_bucket`、`NEG_INF` 等既有公開函式，不修改該檔案。

### 3.2 `bilstm_expressive_decode.py`

流程：
1. 載入既有 `checkpoints_bilstm_hybrid_only/{rh,lh}_bilstm_full.keras`（**不重新訓練**，因為本實驗只改解碼階段策略）。
2. 對驗證集每個音符計算 `compute_local_arousal`，在驗證集上網格搜尋 arousal 敏感度超參數（沿用 `recommend_decode_config` 的方法論，只多一維參數）。
3. 在測試集（Bach/Mozart/Chopin）上並排比較：現有 `viterbi_hybrid_decode`（baseline hybrid）vs 新的 `viterbi_hybrid_decode_expressive`，輸出 GM／tol1／違規數比較表（CSV），存到獨立的 `outputs_bilstm_expressive/` 目錄，不覆蓋任何既有輸出。

**評估原則**：無論結果是變好、變壞、或持平，都直接寫進報告——這本身就是「表情訊號能否有效影響指法決策」這個研究問題的誠實答案，不預設一定要有正面結果。

### 3.3 `expressive_decode_report.md`

整合三段敘事（繁中，格式比照現有 `experiment_report.md`）：

1. **Viterbi DP 工程貢獻**：引用 `test_viterbi_matches_dfs_without_posture_memory` 證明行為等價；說明複雜度從指數降到 O(depth×25)；說明尾端 padding 修正解決的正確性問題。
2. **Arousal-conditioned 解碼實驗**：說明局部 arousal 代理的設計動機與 PIG 資料的限制（無小節/調性/速度標記，故只能做逐音代理、只用 arousal 不用 valence）；列出 baseline vs expressive 解碼的 GM/違規比較表；誠實討論結果。
3. **VGMIDI 驗證與限制討論**：arousal 相關係數（整體/有調性/無調性三種切法）；valence 為何無效（含「已知調性仍無相關」證據）；對照 MER 文獻說明 valence 比 arousal 難預測是已知問題；明確定位此段為「指法研究外的加分探索」。

## 4. 收尾：commit 既有未追蹤的驗證基礎設施

`vgmidi_benchmark.py`、`midi_expression_features.py`、`vgmidi_data/`、`vgmidi_benchmark_results.csv` 目前未 commit。這次連同三個新檔案一起 commit，讓「arousal 有效、valence 無效」這個發現可重現、有版本記錄。**不涉及任何既有已追蹤檔案的異動**（`pianoplayer/hand.py`、`tests/test_hand_regression.py` 這兩個既有檔案的異動是否要一併 commit，由使用者另外決定，不在本次 spec 範圍內）。

## 5. 風險與已知限制

- 局部 arousal 代理是新設計、未經獨立驗證，只是沿用 VGMIDI 驗證過「方向性」的四個成分中的三個（tempo/dynamics/interval/articulation 代理），套用到逐音粒度是一個新假設，需要在報告裡明確標註為「方法論延伸嘗試」，不宣稱等同於 VGMIDI 驗證的效度。
- Arousal-conditioned 解碼實驗結果不保證優於 baseline hybrid；本設計已將「持平或變差也是有效發現」納入評估原則，避免必須做出漂亮數字的壓力。
- VGMIDI（電玩配樂）與目標曲目（Bach/Mozart/Chopin，共通練習曲）的風格落差，是解讀所有 VGMIDI 驗證數字時都要重申的限制（`vgmidi_benchmark.py` docstring 本身已載明此點）。
