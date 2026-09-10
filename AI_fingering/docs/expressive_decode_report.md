# 表情感知指法解碼：研究敘事整合報告

## 1. Viterbi DP 工程貢獻

`pianoplayer/hand.py` 的 `Hand.optimize_seq()` 在 `preserve_posture_memory=False`
時，把原本指數複雜度的 DFS backtracking（`_optimize_seq_dfs`，帶 branch-and-bound
剪枝）改寫成 O(depth×25) 的 Viterbi 動態規劃（`_optimize_seq_viterbi`）：因為關閉
posture memory 後，每一步的轉移成本只依賴「上一個音的指法 → 這一個音的指法」這一組
pair（5×5＝25 種組合），不再需要整條路徑的姿勢歷史，所以可以用逐層 DP 取代逐路徑
枚舉，數學上等價但複雜度從指數降到線性（乘上常數 25）。

同時修正了尾端音符不足 9 音時「重複最後一音」湊滿 lookahead 窗口的正確性問題：新增
`_fill_lookahead_window(i)`，直接回傳 `noteseq[i : min(i+9, n)]` 這段真實音符切片，
曲子收尾時窗口會自然縮短（而不是用重複的最後一個音填充成假的 9 音窗口，那樣會扭曲
尾端幾個音的 transition cost 估計）。`tests/test_hand_regression.py` 的
`test_lookahead_window_no_tail_padding` 直接驗證了這個行為（7 個音、從索引 5 開始
取窗口時，回傳長度為 2 而非補齊到 9）。

`tests/test_hand_regression.py` 的 `test_viterbi_matches_dfs_without_posture_memory`
在 `scores/test_scales.xml` 的前 40 個音上，對前 20 個位置、3 種起始指法
（`istart ∈ {0, 2, 4}`）分別跑 `_optimize_seq_dfs` 與 `_optimize_seq_viterbi`，斷言
兩者輸出的指法路徑逐一相同（`dfs_out[:depth] == vit_out[:depth]`）且代價誤差
小於 `1e-9`（`abs(dfs_vel - vit_vel) < 1e-9`）。這證明 Viterbi 版本是一個行為不變的
效能／正確性改進，而不是近似算法。

（註：`pianoplayer/hand.py` 與 `tests/test_hand_regression.py` 目前在此 worktree
中是**未 commit**的異動，本報告只讀取並引用其內容，不在本任務的 commit 範圍內；
是否 commit 由使用者另行決定。）

## 2. Arousal-conditioned 解碼實驗

### 2.1 動機與方法

`expression_analysis.py` 的 valence/arousal 公式是為「有小節/調性/速度標記的
MusicXML」設計的，但 PIG 指法資料集（訓練/測試 BiLSTM 用的 Bach/Mozart/Chopin
曲目）只有逐音的 onset/offset/velocity/音高，沒有這些標記。`expressive_pipeline.py`
的 `compute_local_arousal` 改成從這些逐音原始資料直接估計局部 arousal（速度、力度、
音程跳進、圓滑/斷奏比例四個成分，方向性沿用 VGMIDI 驗證過的權重），刻意不含
valence（見第 3 節，已證明無效）與小節密度（PIG 無小節結構）。

`viterbi_hybrid_decode_expressive` 讓每個音的 SOFT 規則懲罰強度依該音的局部
arousal 動態縮放，HARD 規則不受影響。不重新訓練模型，只在既有
`checkpoints_bilstm_hybrid_only/` checkpoint 上比較解碼策略。

### 2.2 結果

驗證集網格搜尋出的最佳 arousal_sensitivity（掃描範圍 0.0–4.0，0.0 為完全不做
arousal 縮放的真基準，已納入候選以避免「網格結構上不可能選出無效果」的問題）：

| Hand | 最佳 arousal_sensitivity | 驗證集 GM |
|---|---|---|
| RH | 0.5 | 0.6852 |
| LH | 0.0 | 0.6667 |

RH 在驗證集上的 GM 隨 sensitivity 呈現先升後降的形狀：0.0→0.6838、
0.5→0.6852（峰值）、1.0→0.6829、1.5/2.0→0.6806、3.0→0.6772、4.0→0.6761，
對應違規數則單調上升（540→598→651→724→811→913→930）。真基準 0.0 的 GM
明顯低於 0.5，代表網格搜尋在把「完全不用 arousal 訊號」也納入候選之後，
仍然選出 0.5——0.5 不是因為它是掃描範圍裡最小的候選值才被選中，而是一個
真正的內部峰值。LH 在整個掃描範圍內（含新加入的 0.0）GM 與違規數完全不變
（GM 恆為 0.6667，違規恆為 1163），因此「最佳值」在數值上是平的；因為 0.0
現在是掃描到的第一個值且與其他候選完全同分，tie-break 規則選中的是 0.0，
但這只是把真基準也算進平局的機械性結果，不代表 LH 的解碼行為有任何改變
（見下方討論）。

測試集 baseline vs expressive 解碼比較：

| Hand | Composer | Baseline GM | Expressive GM | Δ | Baseline 違規 | Expressive 違規 |
|---|---|---|---|---|---|---|
| RH | Bach | 0.6082 | 0.6095 | +0.0013 | 542 | 598 |
| RH | Mozart | 0.5547 | 0.5568 | +0.0021 | 365 | 407 |
| RH | Chopin | 0.6976 | 0.7006 | +0.0030 | 1408 | 1451 |
| LH | Bach | 0.5107 | 0.5107 | 0.0000 | 1081 | 1081 |
| LH | Mozart | 0.7220 | 0.7220 | 0.0000 | 667 | 667 |
| LH | Chopin | 0.7767 | 0.7767 | 0.0000 | 1422 | 1422 |

三個作曲家的 HARD 違規數在 baseline 與 expressive 兩種解碼下都是 0（見
`expressive_vs_baseline.csv` 的 `*_hard_violations` 欄位），也就是說上表列出的
「違規」全部是 SOFT 規則違規；arousal 縮放依設計只作用在 SOFT 懲罰項，從未觸碰
HARD 規則。

### 2.3 討論

**RH：小而一致的 GM 提升，代價是更多 SOFT 違規。** 在 Bach/Mozart/Chopin 三個
作曲家上，arousal-conditioned 解碼都讓測試集 GM 提升（+0.0013 / +0.0021 /
+0.0030），方向一致但幅度很小（約 0.1–0.3 個百分點）。同時 SOFT 違規數在三個
作曲家上也都增加（542→598、365→407、1408→1451），說明這個提升不是「免費午餐」：
讓 SOFT 懲罰依局部 arousal 動態縮放，會讓解碼在某些音符上做出跟 baseline 不同的
選擇，整體而言對 GM（跟人類標註者的一致率）有淨正面效果，但也讓另一部分決策偏離了
固定強度 SOFT 規則所偏好的指法。驗證集掃描（範圍 0.0–4.0，含完全不做 arousal
縮放的真基準 0.0）進一步顯示這個效果有一個真正的「甜蜜點」：GM 從 0.0 的 0.6838
先升到 0.5 的 0.6852（峰值），才開始隨 sensitivity 繼續增加而單調下降
（1.0→0.6829、1.5/2.0→0.6806、3.0→0.6772、4.0→0.6761），違規數則從 0.0 開始
就單調上升（540→598→651→724→811→913→930）。因為曲線在 0.0→0.5 是上升、
0.5→4.0 是下降，0.5 是掃描範圍內夾在兩側之間的內部峰值，不是「掃描到的最小候選值
剛好排在最前面」這種邊界假象——把真基準 0.0 也納入比較後，網格搜尋依然選出 0.5，
這讓「局部 arousal 訊號對解碼決策確實有幫助，但只在溫和強度下」的假設得到更強的
證據支持。

**LH：在所有測試的 sensitivity 下完全持平（Δ=0）。** 這不是 arousal 訊號本身
在左手無效，而是可歸因於一個具體、可驗證的設定差異：LH 目前調校好的解碼策略
（`checkpoints_bilstm_hybrid_only/lh_decode_policy.json`）本身就是
`"apply_soft_rules": false, "soft_log_penalty": 0.0`，即 LH baseline 解碼從一開始
就沒有在套用 SOFT 規則懲罰（懲罰強度恆為 0）。相對地，RH 的解碼策略
（`rh_decode_policy.json`）是 `"apply_soft_rules": true, "soft_log_penalty": -1.0`。
`viterbi_hybrid_decode_expressive` 讓 arousal 縮放的對象正是這個 SOFT 懲罰值——
0 乘上任何 arousal_sensitivity 仍然是 0，所以 LH 的解碼路徑、GM、違規數在整個
0.0–4.0 掃描範圍內（含真基準 0.0）逐位小數點完全相同（`lh_arousal_sweep.csv`
每一列數字都一樣）。網格搜尋的「最佳值」因此在 0.0 與其餘候選之間完全同分，
tie-break 選中最先掃到的 0.0，但這只是把真基準也算進平局的機械性結果——
測試集上 baseline 與 expressive 解碼（sensitivity=0.0）給出逐位小數點相同的
GM／違規數，這正好直接驗證了「LH 的 arousal 縮放天生是恆等變換」這個解釋本身，
而不只是理論推導。這是一個合理、可解釋的邊界情況，不是 bug：它同時也說明了
RH／LH 兩隻手先前各自
獨立調校出的解碼策略本身就存在非對稱性（LH 完全不依賴 SOFT 規則、RH 依賴），
arousal-conditioned 解碼的效果因此天然只會出現在仍然使用 SOFT 規則的那一側。
若未來想在 LH 上也觀察到 arousal 效果，前提是先讓 LH 的 baseline 策略重新啟用
`apply_soft_rules`，而不是調整 arousal 公式本身。

## 3. VGMIDI 驗證與限制討論

用 VGMIDI（200 首遊戲配樂、每首約 30 位受試者標註逐小節 valence/arousal）驗證
`expression_analysis.py` 規則式輸出的可信度：

| 切法 | n | valence r（平均／中位數） | arousal r（平均／中位數） |
|---|---|---|---|
| 全體 | 200 | −0.038 / −0.049 | +0.198 / +0.183 |
| 已知調性標記 | 141 | −0.051 / −0.068 | +0.211 / +0.200 |
| 無調性標記（退回大調預設） | 59 | −0.009 / −0.015 | +0.169 / +0.137 |

**arousal 有真實但偏弱的正相關**（200 首中 147 首方向為正，即 73.5% ≈ 74% 曲子
方向正確），符合音樂心理學文獻裡「arousal 較容易從速度/力度等外顯特徵預測」的
一般結論。

**valence 幾乎無相關**，且即使限定「已知調性」的子集，相關係數依然是負的——
證明「大調=正向/小調=負向」這個核心假設在 VGMIDI 語料上不成立，不是資料缺失
造成的假象。這與 MER（音樂情緒辨識）文獻裡「valence 比 arousal 更難從樂理特徵
預測」的已知問題一致，不代表方法論設計特別失敗。

**限制**：VGMIDI 是電玩配樂，跟目標曲目（Bach/Mozart/Chopin）風格不同，這些
相關係數只能當作「規則式方法論在其設計語境下大致可行」的佐證，不是系統在目標
曲目上有效的直接證據。第 2 節裡 PIG 資料集上的局部 arousal 代理（`compute_local_arousal`）
用的是逐音層級估計，跟這裡驗證的逐小節層級估計在粒度上不同，本節的相關係數不能
直接當作第 2 節 arousal 訊號品質的保證——這也是第 2.3 節裡「RH 效果小、LH 完全
無效」需要分別從解碼策略設定去解釋、而不能簡單歸因於「arousal 訊號整體不可信」的
原因之一。

**定位**：本節與第 2 節的表情分析工作，是指法研究之外的加分探索，不是論文的
核心貢獻——核心貢獻仍是 `AI_fingering/experiment_report.md` 記錄的多標註者一致率
分析（現有 baseline 模型 GM 達到人類標註者一致率上限的 89.3%）。
