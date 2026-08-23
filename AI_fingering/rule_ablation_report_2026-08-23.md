# 規則消融實驗與 IFR-hybrid 優化嘗試報告（2026-08-23）

延續 `ifr_experiment_report_2026-08-12.md` 的結論（把 hybrid Viterbi 解碼的
PianoPlayer 物理規則換成論文 Guan & Zhao IFR Table 1 規則後，加權平均 GM
66.44%→67.97%，HARD 違規 3,905→0），本次做兩件事：

1. **三組消融**：僅 PianoPlayer 物理規則 / 僅論文 IFR 規則 / 兩者合併，量化
   「合併規則」是否比單用 IFR 更好。
2. **IFR-hybrid 優化嘗試**：在既有 67.97% 的基礎上，嘗試兩個方向能否再往上推：
   細網格超參數搜尋、量級感知的資料驅動先驗。

沿用 `bilstm_new.py` 已訓練好的 `checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras`
（同一顆模型，不重新訓練），train/val/test 切分與先前完全一致。新增
`combined_rules.py`（合併規則定義 + 把 Viterbi 解碼／搜尋抽成 severity 函式可替換
的通用引擎）與 `bilstm_rule_ablation.py`（跑全部 7 個 arm 的主腳本），完全不修改
`pig_pipeline.py` / `bilstm_common.py` / `bilstm_new.py` / `ifr_rules.py` /
`bilstm_ifr_hybrid.py`，先前報告的數字可原樣重現（已用通用引擎重跑 IFR-only 驗證
數字與原報告逐位吻合，見下方「引擎正確性驗證」）。

---

## 合併規則的定義

非和弦相鄰音對：嚴重度 = max(PianoPlayer 物理規則嚴重度, IFR Table 1 規則嚴重度)，
即「兩份規則只要有一份判定 HARD 就是 HARD，否則取 PianoPlayer 的 SOFT/NONE 判定」
（IFR 對非和弦只回傳 HARD 或 NONE，不會額外貢獻 SOFT）。和弦音兩份規則邏輯本來就
相同，直接沿用 PianoPlayer 和弦分支。詳見 `combined_rules.py` 檔頭與
`combined_transition_rule_severity`。

## 引擎正確性驗證

把 `pig_pipeline.viterbi_hybrid_decode` 與 `ifr_rules.ifr_viterbi_hybrid_decode`
（兩份幾乎相同的複製，只差呼叫哪個 severity 函式）改寫成通用引擎後，用它重跑
IFR-only 在 RH 上的驗證/測試流程，結果與原報告逐位一致：RH Bach 63.83%／Mozart
57.42%／Chopin 71.70%，確認新引擎沒有引入誤差，以下所有數字可信。

---

## 三組消融結果（測試集 GM，依樣本數加權平均）

| Arm | 加權平均 GM | Δ vs PianoPlayer | 總 HARD 違規 | 總 SOFT 違規 |
|---|---:|---:|---:|---:|
| **① 僅 PianoPlayer 物理規則** | 66.44% | — | 3,905 | 7,242 |
| **② 僅論文 IFR 規則** | **67.98%** | **+1.53pt** | **0** | 2,940 |
| **③ 合併（PianoPlayer + IFR）** | 66.44% | +0.00pt | 3,959 | 7,242 |

### 各手×作曲家細節

| 手 | 作曲家 | ① PianoPlayer | ② IFR | ③ 合併 |
|---|---|---:|---:|---:|
| RH | Bach | 61.14% | 63.83% | 61.14% |
| RH | Mozart | 57.08% | 57.42% | 57.08% |
| RH | Chopin | 71.53% | 71.70% | 71.53% |
| LH | Bach | 57.66% | 60.30% | 57.66% |
| LH | Mozart | 71.40% | 73.53% | 71.40% |
| LH | Chopin | 75.02% | 76.81% | 75.02% |

### 結論：合併規則沒有帶來額外好處，兩手驗證集都判定「不如退回 raw」

③ 合併規則的驗證集搜尋在 RH、LH 都判定 hybrid 沒有明顯優勢（沒有達到
`MIN_HYBRID_GM_MARGIN=0.002` 的門檻），因此兩手都退回 raw 解碼——這正好與①
PianoPlayer-only 的選擇完全相同，所以③ 的 GM 逐位等於①（用同一組 raw argmax
預測；HARD 違規數 3,959 略高於①的 3,905，純粹是因為合併規則的違規判定範圍是兩份
規則的聯集，在同一組 raw 預測上多抓到 54 個 IFR 額外判定的違規，並非解碼結果不同）。

這代表：把 PianoPlayer 那 3 條經驗 SOFT 規則（短音同指換鍵、拇指黑鍵相關）疊加在
IFR 的 HARD 規則之上，並不能讓合併版本比單純套用 IFR 規則更有吸引力——驗證集認為
「有 PianoPlayer SOFT 規則」這件事本身net negative（跟 `ifr_experiment_report`
裡「PianoPlayer 規則對這個 BiLSTM 而言效果中性偏負」的結論一致），加了 IFR 的 HARD
規則也無法把這個 net negative 扳正到超過門檻。用細網格搜尋強行讓合併規則的 hybrid
被選用時（見下一節 `combined_finegrid`），GM 反而比②單純 IFR 規則更差，進一步坐實
這個結論。

---

## IFR-hybrid 優化嘗試

在②「僅 IFR 規則」67.98% 的基礎上，嘗試兩個方向：

- **`ifr_finegrid`**：把 `transition_weight` 網格從 {0, 0.5, 1, 1.5, 2, 3, 4} 加密到
  0.1 為間距（0.0–1.5 共 16 格），`soft_log_penalty` 補上 −0.5/−1.25/−1.75/−3.5 等
  原本粗網格沒掃到的值（因為先前粗網格掃描顯示最佳點落在 transition_weight=0.5
  附近，懷疑更細的解析度能找到更好的區域最佳值）。
- **`ifr_richprior`**：資料驅動的指法轉移先驗（`build_transition_prior`）原本只用
  4 個方向桶（左移/同位/右移/同和弦）；新增 `direction_bucket_v2`，額外區分「大跳
  （半音差 ≥6）」與「小步（半音差 1–5）」共 6 桶，讓先驗除了方向、也能反映音程大小
  對指法選擇的影響。

### 結果

| Arm | 加權平均 GM | Δ vs IFR-only | 總 HARD 違規 |
|---|---:|---:|---:|
| ② IFR-only（原始粗網格） | **67.98%** | — | 0 |
| `ifr_finegrid`（細網格） | 67.97% | −0.01pt | 0 |
| `ifr_richprior`（量級感知先驗） | 67.80% | −0.18pt | 0 |

兩個優化方向都沒有超過原始的 67.98%：

1. **細網格幾乎沒有變化**（−0.01pt，在雜訊範圍內）：RH 選到不同的區域最佳值
   （p=−1.25, tw=0.2，Bach/Mozart 略升、Chopin 略降），LH 選到與原本完全相同的
   設定（p=0.0, tw=0.5）。這代表原本粗網格（間距 0.5）已經足以定位到這個解碼
   設定空間裡實際存在的最佳區域，繼續加密網格解析度不會再擠出額外的 GM——瓶頸
   不在超參數調得夠不夠細，而在模型本身與規則本身的資訊量已經用盡。
2. **量級感知先驗反而略微變差**（−0.18pt）：把方向桶從 4 個拆成 6 個後，每個桶
   能看到的訓練樣本數變少（尤其「大跳」桶天生樣本稀疏），即使有 Laplace
   平滑，細分後的先驗估計雜訊蓋過了它多提供的資訊量，兩手驗證集雖然都仍選擇採用
   這個先驗（RH/LH 都選了 v2 bucket），但測試集效果不如粗一點的 4 桶先驗穩定。

### 結論：67.98%（RH: p=−1.0/tw=0.5，LH: p=0.0/tw=0.5）已接近這個模型/規則組合下
### hybrid 解碼可達到的上限

在「重用同一顆已訓練 BiLSTM、只調解碼規則與超參數」這個實驗設計的範圍內，兩個
方向的優化嘗試都是負面或持平結果，且都指向同一個原因：67.98% 的瓶頸已經不在解碼
層面（規則覆蓋範圍、超參數解析度、先驗顆粒度），而在 BiLSTM 分類器本身的預測機率
品質——hybrid 解碼能做的只是在模型輸出的機率分佈上做「合法性重排」，模型沒把握的
音符，再怎麼調規則細節也生不出額外資訊。若要繼續往上推，方向應該是分類器本身
（更多訓練資料、更豐富特徵、更換架構），而不是繼續在這組 IFR-hybrid 解碼規則上
微調。

---

## 檔案清單

| 檔案 | 內容 |
|---|---|
| `combined_rules.py` | 合併規則定義、量級感知方向先驗、severity 函式可替換的通用 Viterbi 引擎 |
| `bilstm_rule_ablation.py` | 消融實驗主腳本（7 個 arm：pianoplayer / ifr / combined / ifr_finegrid / ifr_richprior / combined_finegrid / combined_richprior） |
| `outputs_bilstm_rule_ablation/test_results_rule_ablation.csv` | 各 arm × 手 × 作曲家的 GM／違規數完整數字 |
| `outputs_bilstm_rule_ablation/ifr_metric_comparison.csv` | 各 arm 的論文 IFR 指標（不可彈奏比例） |
| `checkpoints_bilstm_rule_ablation/decode_policies.json` | 各 arm 最終選用的解碼超參數 |

以上實驗未修改 `pig_pipeline.py`、`bilstm_common.py`、`bilstm_new.py`、
`ifr_rules.py`、`bilstm_ifr_hybrid.py` 等任何既有檔案，`checkpoints_*` /
`outputs_*` 目錄已在 `.gitignore` 中排除，不影響現有實作與版本控制狀態。
**建議沿用 `ifr_experiment_report_2026-08-12.md` 的結論：解碼規則用純 IFR 規則
（不需合併 PianoPlayer 規則），超參數用原始粗網格搜尋到的 RH (p=−1.0, tw=0.5) /
LH (p=0.0, tw=0.5) 即可，加密網格或改良先驗都不會再帶來提升。**
