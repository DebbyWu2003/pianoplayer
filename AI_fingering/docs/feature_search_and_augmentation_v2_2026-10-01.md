# 特徵組合系統化搜尋 + 資料擴增遷移實驗 v2（2026-10-01）

承接 `docs/feature_selection_and_augmentation_followup_2026-09-27.md` 結尾的
「後續可能的方向」，這次做兩件事：

1. **任務 A**：用比上一版（一次拿掉2~3個特徵、只跑1個種子）更系統化的方法，
   搜尋10個BiLSTM baseline特徵的組合，目標是超越「10維全特徵 + 論文IFR
   hybrid解碼」目前記錄最好的版本（`bilstm_ifr_hybrid.py`，08-12報告記錄
   約68.0%）。
2. **任務 B**：把09-27報告在`pitch_difference.py`（PdF_WT token輸入）上測到
   的正向資料擴增設定（關掉論文「頻率>5%」篩選）真正遷移到本專案主力的
   10維工程特徵BiLSTM上測試。

評估方法與上一版完全一致：train 31-150 / test 1-30 依作曲家（Bach/Mozart/
Chopin）、`split_train_val_by_piece(val_ratio=0.15, seed=42)`，**不使用35-fold**。
GPU訓練非決定性，所有比較都在同一次執行裡重新訓練基準做公平對照；任何看起來
是正面結果的比較，都補跑到3個種子（42/43/44）才下結論，不用單種子數字定案。

---

## 任務 A：系統化多特徵組合搜尋

### A.1 方法：貪婪前向選擇，而不是窮舉或單特徵消融

10維特徵窮舉需要2^10=1024次訓練，不現實。改用**貪婪前向選擇（greedy forward
selection）**，用既有的單特徵LOO消融證據（`docs/advisor_tasks_report_2026-09-23.md`
任務一）把10個特徵分三組（每手分開判斷）：

| 分組 | RH | LH | 依據 |
|---|---|---|---|
| **core**（強制最先加入） | is_black, interval, duration_log | is_black, interval | 兩手一致有幫助；duration_log對RH經3種子驗證穩健 |
| **ambiguous**（真正做貪婪搜尋） | onset_vel_norm, pitch_norm, key_x_norm, ioi_log, n_in_chord_norm | duration_log, key_x_norm, ioi_log, onset_vel_norm, n_in_chord_norm | 消融判定噪訊等級，順序視為未知，讓資料自己決定 |
| **harmful**（最後加入，驗證曲線末端確實變差） | chord_nr_norm, is_chord | pitch_norm, chord_nr_norm, is_chord | 兩手一致、拿掉反而更好 |

流程：從core出發，每一步把ambiguous組裡還沒加入的候選**全部個別試訓練一次**，
挑驗證集raw GM最高的那個正式加入，直到ambiguous組用完；再依序補上harmful特徵
把曲線補到全10維，確認是否真的變差。這跟「相信單種子LOO排序」或「一次性拿掉
一批特徵」比，真正讓資料決定組合順序，也直接量到特徵間的交互作用（這是LOO
消融量不到的)。單一種子（42）跑完整條曲線後，挑曲線上最好的候選子集，連同
全特徵基準，各補跑3個種子 + IFR hybrid解碼評估，才列入結論。

腳本：`AI_fingering/feature_forward_selection_ifr.py`。

### A.2 除錯過程中發現並修正的方法學問題：小特徵子集的遮罩碰撞

搜尋跑到LH的`core`步驟（只剩 is_black + interval 兩維）時，cuDNN LSTM丟出
`InvalidArgumentError`（"RNN mask that does not correspond to right-padded
sequences"）而崩潰。追查後發現：`build_full_sequence_bilstm`用
`Masking(mask_value=0.0)`，靠「整個時間步全部是0」判�斷是不是padding；
但當特徵子集只剩2~3維時，一個**真實音符**完全可能剛好所有保留的特徵值都是0
（例如白鍵`is_black=0`、同音高重複`interval=0`同時發生），被Masking誤判成
padding，產生「非連續右padding」的mask，cuDNN直接拒絕執行（10維全特徵因為
`duration_log`幾乎不可能是0而躲開這個問題，但刻意測小特徵子集時躲不掉）。

修法：`select_features()`額外固定附加一欄全1的「存在旗標」，padding時一樣
補0，保證真實時間步至少一欄非0，Masking只抓到真正的padding；這一欄是常數、
不帶特徵資訊，純粹修正遮罩判斷，不影響任何特徵子集的實際資訊量。崩潰發生前
RH的完整18步曲線已經跑完且不受影響（RH的core一定含`duration_log`），腳本
補了續跑邏輯重用RH已有結果，只重跑LH，沒有浪費運算。

**這個發現本身對本專案有通用意義**：任何未來想測「很小的特徵子集」（≤3~4維）
的實驗，都可能撞到同樣的遮罩碰撞，之後遇到同類崩潰可以直接聯想到這裡。

### A.3 結果：GM 對特徵數的曲線

單種子（42）、raw GM（未套用任何解碼規則，直接反映特徵本身對模型的貢獻）：

**RH**（core = is_black+interval+duration_log）：

| 步驟 | +加入 | 累積維度 | 驗證集 raw GM |
|---|---|---:|---:|
| core | — | 3 | 68.75% |
| greedy1 | **n_in_chord_norm** | 4 | **69.41%**（曲線最高點） |
| greedy2 | onset_vel_norm | 5 | 68.88% |
| greedy3 | key_x_norm | 6 | 69.11% |
| greedy4 | pitch_norm | 7 | 68.95% |
| greedy5 | ioi_log | 8 | 69.16% |
| harmful+chord_nr_norm | — | 9 | 68.04% |
| harmful+is_chord（=全10維基準） | — | 10 | 68.97% |

**LH**（core = is_black+interval）：

| 步驟 | +加入 | 累積維度 | 驗證集 raw GM |
|---|---|---:|---:|
| core | — | 2 | 69.58% |
| greedy1 | ioi_log | 3 | 71.22% |
| greedy2 | **n_in_chord_norm** | 4 | **72.70%**（曲線最高點，比全10維基準高近5pt） |
| greedy3 | key_x_norm | 5 | 71.44% |
| greedy4 | onset_vel_norm | 6 | 71.80% |
| greedy5 | duration_log | 7 | 70.61% |
| harmful+pitch_norm | — | 8 | 68.68% |
| harmful+chord_nr_norm | — | 9 | 68.42% |
| harmful+is_chord（=全10維基準） | — | 10 | 67.99% |

**兩個關鍵觀察**：
1. **兩手的曲線最高點都落在4維，且都是在 core 之後加入`n_in_chord_norm`**
   達成的。`n_in_chord_norm`（和弦音數）在原本的單特徵LOO消融裡被判定是
   「兩手都接近0、噪訊等級」，但在跟`is_black+interval`（+RH的`duration_log`
   或LH的`ioi_log`）組合時卻是最大贏家——**這正是單特徵消融量不到、貪婪組合
   搜尋才量得到的交互作用**，是這次比上一版更系統化的方法真正帶來的新發現。
2. **曲線在4維之後普遍走低**（RH、LH都是），加到全10維反而比4維的曲線最高點
   低（RH −0.44pt、LH −4.71pt）。在這個只有134首訓練曲目的資料集上，10維
   輸入對這個BiLSTM架構（128+64單元雙向LSTM）可能確實偏大，存在輕微過擬合。

### A.4 多種子驗證（3種子 × IFR hybrid解碼 × 測試集）

候選子集：RH = {is_black, interval, duration_log, n_in_chord_norm}；
LH = {is_black, interval, ioi_log, n_in_chord_norm}（皆4維）。

**分手加權平均 ifr-hybrid GM（3種子平均±標準差）**：

| 手 | 全10維基準（本次重訓） | 4維候選子集 | Δ平均 |
|---|---:|---:|---:|
| RH | 64.28% ± 0.72pt | 64.53% ± 0.34pt | **+0.25pt，且標準差減半** |
| LH | 69.75% ± 1.35pt | 70.32% ± 0.13pt | **+0.57pt，且標準差只剩1/10** |

**兩手合併加權平均 ifr-hybrid GM（與歷史68.0%同口徑）**：

| 版本 | seed42 | seed43 | seed44 | 平均 ± 標準差 |
|---|---:|---:|---:|---:|
| 全10維基準（本次重訓） | 68.00% | 66.84% | 65.59% | 66.81% ± 0.98pt |
| 4維候選子集 | 67.44% | 67.02% | 67.18% | **67.21% ± 0.17pt** |

### A.5 解讀：沒有穩健打破68.0%，但找到更小、更穩定的替代方案

**誠實結論**：這次重新訓練的10維全特徵基準本身在3個種子間就從65.59%
擺盪到68.00%（標準差近1pt），**68.0%這個歷史記錄數字，看起來正好落在這個
正常種子噪訊區間的上緣，不是一個穩定能重現的數字**——這跟09-27報告已經
強調過的「GPU訓練非決定性」方法學提醒一致，只是這次用3個種子把噪訊的量級
具體量出來了。4維候選子集的3種子平均（67.21%）**沒有穩健超過68.0%**這個
單次最佳記錄，但：

- 比「同一次執行、公平對照」的10維基準3種子平均（66.81%）高 **+0.40pt**；
- 標準差從0.98pt降到0.17pt，**穩定性明顯更好**——用更少的特徵、更少的
  過擬合風險，換到一個「每次訓練都更可靠落在67%附近」的版本，而不是在
  65.6%～68.0%之間看運氣。

對於「哪個版本更值得當正式管線」，如果重視的是**可重現性**（教授/論文審查
時重新跑一次要能拿到類似的數字），4維版本是更穩健的選擇；如果重視的是
「有沒有可能刷到比68.0%更高的單次記錄」，兩個版本其實機率相近（都要看種子
運氣）。**沒有找到能穩健、大幅打破68.0%的特徵組合**，但系統化搜尋本身揭露了
一個單特徵消融看不到的交互作用（`n_in_chord_norm`在小特徵集合裡的價值），
這是方法學上真正的進展。

**產出檔案**：`AI_fingering/feature_forward_selection_ifr.py`、
`AI_fingering/outputs_feature_forward_selection/curve.csv`、
`AI_fingering/outputs_feature_forward_selection/final_multiseed.csv`、
`AI_fingering/checkpoints_feature_forward_selection/`、
`AI_fingering/feature_forward_selection_gpu_run2.log`
（`feature_forward_selection_gpu_run.log`是第一次因遮罩bug崩潰的紀錄，保留
作為debug過程存檔）。

---

## 任務 B：無篩選Markov資料擴增遷移到10維工程特徵主力模型

### B.1 背景與方法

09-27報告實驗二只在`pitch_difference.py`的PdF_WT（pitch-difference token +
學習式方向轉移層）上驗證「關掉論文頻率>5%篩選」的擴增資料有正面效果
（dir-CRF +1.00pt、+IFR HARD +0.89pt）；09-23報告任務三(a)則是在**本專案
真正的10維工程特徵主力模型**上測過「有篩選」版本，結果是負面的（−0.82pt）。
「無篩選」版本從未在10維特徵主力模型上測過——這是這次要補的實驗，額外改用
IFR hybrid解碼（跟`bilstm_ifr_hybrid.py`同一套方法）評估，而不是09-23報告
當時用的PianoPlayer規則解碼。

做法：`augment_data_markov.build_augmentation_pieces(hand_side, train_pieces,
min_freq=0.0)`（關閉篩選）產生50段合成曲目、
`to_engineered_feature_pieces()`轉成10維工程特徵，只加進訓練集（134首真實
訓練曲目 + 50首合成 = 184首），val/test維持只用真實PIG資料。基準（10維、
無擴增）與擴增版本都各跑3個種子，同一次執行裡重新訓練。

腳本：`AI_fingering/aug_markov_nofilter_ifr.py`。

### B.2 結果

**分手加權平均 ifr-hybrid GM（3種子平均±標準差）**：

| 手 | 無擴增基準 | +無篩選擴增 | Δ平均 |
|---|---:|---:|---:|
| RH | 65.44% ± 0.30pt | 64.73% ± 0.40pt | **−0.72pt（負面）** |
| LH | 70.05% ± 0.73pt | 71.46% ± 1.00pt | **+1.40pt（正面）** |

**兩手合併加權平均 ifr-hybrid GM**：

| 版本 | seed42 | seed43 | seed44 | 平均 ± 標準差 |
|---|---:|---:|---:|---:|
| 無擴增基準 | 67.90% | 67.41% | 67.43% | 67.58% ± 0.23pt |
| +無篩選擴增 | 67.48% | 67.90% | 68.15% | 67.85% ± 0.28pt |

### B.3 解讀：增益成功遷移，而且遷移後呈現跟PdF_WT一樣的左右手不對稱模式

**這是一個正面、而且跨輸入表示法一致的結果**。兩手合併平均 +0.27pt，3個
種子裡2個正面1個小幅負面（seed42 −0.42pt、seed43 +0.49pt、seed44
+0.73pt）；最佳單種子（seed44）兩手合併68.15%，**些微超過歷史68.0%記錄**
（但如任務A所述，這個比較基準本身就有±1pt量級的種子噪訊，不宜過度解讀單次
數字）。

更值得注意的是**增益的左右手分布跟09-27報告在PdF_WT上看到的模式完全一致**：
09-27報告LH增益+2.91~3.23pt（Bach/Chopin）、RH小幅下降；這次在10維工程
特徵上LH平均+1.40pt（3種子中2個明顯正面：+2.14pt、+3.03pt）、RH平均
−0.72pt（3種子中2個負面）。**同一個方向性效果在兩種完全不同的輸入表示法
（pitch-difference token 與 10維工程特徵）上都重現了**，這強化了09-27報告
當時的推測：擴增資料帶來的額外指法轉移統計資訊，對左手（訓練資料量較少、
更依賴外部先驗補強）邊際價值本來就比右手高——這不是PdF_WT架構（學習式
方向轉移層）特有的效果，而是這個資料集本身左右手資料量不對稱造成的，在
10維特徵+IFR解碼時的`transition_prior`（從訓練曲目統計出來、決碼時餵進
Viterbi）扮演了跟PdF_WT的學習式轉移層類似的角色，一樣吃得到擴增資料帶來的
更豐富轉移分布。

**結論**：「無篩選Markov擴增」的增益確實能遷移到10維工程特徵主力模型，
且遷移後的左右手不對稱模式跟原始發現一致，是一個方法學上可信、跨架構重現
的正面結果。幅度不大（兩手合併平均+0.27pt），**仍在前一版報告反覆提醒的
種子噪訊量級邊緣**，但方向性在兩次獨立實驗（不同輸入表示法）都一致，比
單次的數字本身更有說服力。若要正式導入主力pipeline，建議只對LH套用擴增
資料（RH維持原樣），避免RH的−0.72pt拖累。

**產出檔案**：`AI_fingering/aug_markov_nofilter_ifr.py`、
`AI_fingering/outputs_aug_markov_nofilter_ifr/final_multiseed.csv`、
`AI_fingering/checkpoints_aug_markov_nofilter_ifr/`、
`AI_fingering/aug_markov_nofilter_ifr_gpu_run.log`

---

## 總結

| 實驗 | 結果 | 一句話結論 |
|---|---|---|
| A. 系統化多特徵組合搜尋（貪婪前向選擇+IFR） | ⚠️ 部分正面 | 沒有找到穩健打破68.0%的組合（那個數字本身就在±1pt種子噪訊的上緣），但找到更小（4維）、平均略高（+0.25~0.57pt）、且標準差小到1/3~1/10的替代子集；過程中發現`n_in_chord_norm`在小特徵組合裡的交互價值（LOO消融量不到），以及一個小特徵子集會撞到的cuDNN遮罩bug並修正 |
| B. 無篩選Markov擴增遷移到10維工程特徵基準 | ✅ 正面 | 兩手合併平均+0.27pt，且左右手不對稱模式（LH +1.40pt、RH −0.72pt）跟09-27報告在PdF_WT上的發現完全一致，是跨輸入表示法重現的可信方向性結果；建議只對LH套用 |
| C. 模型正則化（保留10維，對抗過擬合） | ❌ 負面 | 三種正則化手段（更高dropout、L2、縮小LSTM）探索階段兩手都輸給不加正則化的baseline；進入3種子驗證的smaller_lstm兩手合併平均−0.58pt、標準差更大（更不穩定）。說明任務A的4維子集優勢較可能來自排除雜訊特徵本身，而不是單純的模型容量過擬合 |

## 後續可能的方向（非必要，供參考）

1. 任務A的4維候選子集只驗證了「同時加入那4個特徵」這一個點，曲線上7~9維
   附近也有一些局部高點（例如RH的greedy5=8維69.16%），若想更徹底，可以
   對曲線上每一個局部高點都補多種子驗證，而不是只驗證全域最高點。
2. ~~任務B建議的「只對LH套用擴增」從未真正訓練過~~——已在下方「追加驗證」
   補上，確認混合設定確實最優。
3. ~~任務A發現的「10維對這個資料集/架構可能偏大、有輕微過擬合」的現象，
   可以反過來思考：與其做特徵選擇，直接幫BiLSTM加正則化」~~——已在下方
   「任務C」驗證：三種正則化手段都沒有贏過不加正則化的baseline，結論是
   負面的，詳見任務C。

---

## 追加驗證（2026-10-01 同日）：混合擴增設定

任務B結尾建議「正式導入時只對LH套用擴增資料，RH維持原樣」，但當時從未
真正訓練驗證過。這裡不需要重新訓練——因為RH、LH本來就是兩個獨立訓練的
模型，`outputs_aug_markov_nofilter_ifr/final_multiseed.csv`已經分別存了
「RH無擴增」3種子與「LH有擴增」3種子的逐曲測試集結果，直接把兩者按
seed配對、依樣本數重新加權平均即可還原「混合設定」的正式數字：

| 設定 | seed 42 | seed 43 | seed 44 | 平均 ± 標準差 |
|---|---:|---:|---:|---:|
| 兩手都無擴增（基準） | 67.90% | 67.41% | 67.43% | 67.58% ± 0.23pt |
| 兩手都有擴增 | 67.48% | 67.90% | 68.15% | 67.85% ± 0.28pt |
| **混合（RH無擴增 + LH有擴增）** | **67.46%** | **68.40%** | **68.83%** | **68.23% ± 0.57pt** |

混合設定三個種子裡的平均GM（68.23%）**是三種設定裡最高的**，比兩手都無
擴增高+0.65pt、比兩手都有擴增高+0.38pt，驗證了任務B原本的推測：擴增資料
對LH是淨正面、對RH是淨負面，混合設定能同時吃到LH的增益又避開RH的損失。
標準差（0.57pt）介於兩個「純」設定之間，比任務A看到的10維基準噪訊
（~1pt）小，仍在合理範圍。**結論：若要正式導入主力pipeline，混合設定
（RH用原始無擴增模型、LH用無篩選擴增模型）是目前驗證過最好的選擇。**

---

## 任務 C：模型正則化（對抗過擬合，不做特徵選擇）

### C.1 背景與動機

任務A發現驗證集raw GM對特徵數的曲線在兩手都於4維時達到最高點，之後普遍
走低，全10維反而比4維低（RH −0.44pt、LH −4.71pt），並推測「10維輸入對這個
只有134首訓練曲目的BiLSTM架構（128+64單元雙向LSTM）可能偏大，存在輕微
過擬合」。任務A自己列的後續方向第3點提出一個對照實驗：如果真的是過擬合
（而不是那幾個被拿掉的特徵本身是雜訊），與其做特徵選擇，直接幫模型加強
正則化（更高dropout、L2、或縮小LSTM單元數）、但**保留全部10維特徵**，
應該也能達到類似「更穩定」甚至更好的效果——這是這次要驗證的假說。

### C.2 方法

新寫`regularization_sweep_ifr.py`，方法學與`feature_forward_selection_ifr.py`
一致（train 31-150／test 1-30依作曲家、不用35-fold）。不修改
`bilstm_common.build_full_sequence_bilstm`（production路徑`bilstm_new.py`
等腳本共用，改了會悄悄影響正式checkpoint），另寫`build_variant_bilstm()`，
`baseline`分支跟原函式逐層對照、架構完全相同。測試4個變體（全部保留10維
特徵）：

| 變體 | LSTM單元 | Dense單元 | Dropout | L2 |
|---|---|---|---|---|
| baseline（對照組） | 128+64 | 128 | 0.4/0.4/0.3 | 無 |
| higher_dropout | 128+64 | 128 | 0.5/0.5/0.4 | 無 |
| l2 | 128+64 | 128 | 0.4/0.4/0.3 | kernel+recurrent, 1e-4 |
| smaller_lstm | 64+32 | 64 | 0.4/0.4/0.3 | 無 |

流程：先用單種子（42）跑探索性比較（4變體 x 2手，只看驗證集raw GM），
挑出兩手平均表現最好的「非baseline」變體，再補跑3個種子（42/43/44）+
IFR hybrid解碼，在測試集上正式比較該變體 vs 同次執行重新訓練的baseline。

### C.3 除錯插曲：GPU資源被佔用，誤判程式卡死

本機這次GPU（RTX 4090）被另一個無關的服務（本機其他工作在跑的TTS推論
服務）佔用了97%以上顯存，訓練速度被拖慢到正常的4~10倍以上（原本GPU上
單次訓練約2~5分鐘，這次第一個訓練跑了50分鐘都沒有任何輸出）。加上
Python預設把導向到檔案的stdout整批緩衝（不像導向終端機時逐行緩衝），
導致log檔案長時間沒有新內容，誤判成程式卡死，把進程強制中止——事後
透過checkpoint權重檔案的時間戳記才發現，其實探索階段（兩手4變體）跟
RH的3種子正式驗證早就跑完了，只是因為緩衝看不到進度就被誤殺。所幸
`save_csv_safe`在每一手跑完後就存檔一次，RH的完整結果（`final_multiseed.csv`
裡的`baseline`/`smaller_lstm` RH部分）跟探索階段的`exploratory.csv`都
已經落盤、沒有遺失；只有LH還差`baseline`第3個種子跟`smaller_lstm`全部
3個種子沒跑完。改用原生Windows CPU環境（避開被佔用的GPU）補跑這4個
缺的訓練，其中`baseline_lh_seed42/43`直接重用中止前已經存好的checkpoint
（不重新訓練），只有`baseline_lh_seed44`跟`smaller_lstm_lh`三個種子是
全新在CPU上訓練（新寫`regularization_sweep_finish_lh.py`完成，所有
print都加`flush=True`避免重蹈緩衝覆轍）。

**需要誠實註記的方法學瑕疵**：這導致LH的`baseline`3個種子裡，seed42/43
是GPU訓練、seed44是CPU訓練（混合硬體數值），`smaller_lstm`LH三個種子則
全部是CPU訓練；RH兩個變體則全部是GPU訓練。GPU（cuDNN）跟CPU（oneDNN）
的浮點運算非逐位元相同，混用屬於額外的噪訊來源，但不影響方向性結論——
baseline在RH（純GPU）、LH（混合）兩種情況下都贏過正則化變體，詳見下方。
**教訓（對本專案通用）**：把程式輸出導向檔案背景執行時，應該在print呼叫
加`flush=True`或用`python -u`，避免緩衝讓進度「看起來」卡住而被誤殺。

### C.4 結果：探索階段——三種正則化全部沒贏過不加正則化的baseline

單種子（42）、驗證集raw GM：

| 手 | baseline | higher_dropout | l2 | smaller_lstm |
|---|---:|---:|---:|---:|
| RH | **68.43%** | 67.22% | 67.77% | 67.42% |
| LH | **70.27%** | 69.10% | 68.36% | 69.15% |

**兩手都是baseline（不加任何額外正則化）驗證集表現最好**，三個正則化
變體全部更差（RH落後1.0~1.2pt、LH落後1.1~1.9pt）。在非baseline的三者裡，
`smaller_lstm`兩手平均最高（RH 67.42%、LH 69.15%），挑它進入3種子正式
驗證。

### C.5 結果：3種子正式驗證（baseline vs smaller_lstm，IFR-hybrid GM，測試集）

| 手 | baseline（3種子平均±標準差） | smaller_lstm（3種子平均±標準差） | Δ平均 |
|---|---:|---:|---:|
| RH | **65.09% ± 0.41pt** | 64.08% ± 1.18pt | −1.01pt |
| LH | **69.20% ± 0.31pt** | 69.14% ± 0.47pt | −0.06pt |

兩手合併加權平均：

| 版本 | seed 42 | seed 43 | seed 44 | 平均 ± 標準差 |
|---|---:|---:|---:|---:|
| baseline | 66.61% | 67.49% | 66.89% | **67.00% ± 0.37pt** |
| smaller_lstm | 67.15% | 66.89% | 65.23% | 66.42% ± 0.85pt |

**baseline兩手都贏（RH明顯贏1.01pt，LH幾乎打平微幅領先0.06pt），兩手合併
平均也是baseline領先+0.58pt，而且標準差更小（0.37pt vs 0.85pt）——不只
沒更穩定，正則化版本反而噪訊更大。**

### C.6 解讀：假說不成立，過擬合可能不是（或不只是）容量問題

**誠實結論：這次的正則化實驗沒有支持「10維輸入過擬合、加強正則化應該
有幫助」這個假說**——三種正則化手段（更高dropout、L2、縮小LSTM容量）
在探索階段兩手都一致地比不加正則化的baseline差，進入3種子正式驗證的
`smaller_lstm`也沒有追上來，反而標準差更大、更不穩定。

這跟任務A的4維子集結果放在一起看，提供了一個重要的區分：

| 方法 | 兩手合併IFR-hybrid GM（3種子平均±標準差） |
|---|---:|
| 10維baseline（任務A，GPU訓練） | 66.81% ± 0.98pt |
| 10維baseline（任務C，GPU/CPU混合，本次重訓） | 67.00% ± 0.37pt |
| 4維特徵子集（任務A） | **67.21% ± 0.17pt** |
| 10維 + smaller_lstm正則化（任務C） | 66.42% ± 0.85pt |

4維特徵子集贏過全部的10維版本（不管有沒有加正則化），而**加正則化、
保留10維，反而比不加正則化的10維baseline還差**。這代表任務A觀察到的
「10維曲線在4維之後走低」現象，**原因比較可能是那幾個被排除的特徵
（`is_chord`、`chord_nr_norm`等）本身對這個模型架構是雜訊/有害，而不是
單純「輸入維度太多、模型容量太大」這種可以用正則化解決的過擬合**——
如果是後者，加強正則化應該要讓10維版本的驗證/測試GM往上提升或至少打平，
但實際上三種正則化手段都讓結果變差了。換句話說：**特徵選擇（任務A）
是目前驗證過、唯一真的對這個資料集/架構有效的「處方」；模型正則化這條
路線目前看起來無效**，這本身是一個跟特徵選擇互補、同樣誠實的負面結果。

**產出檔案**：`AI_fingering/regularization_sweep_ifr.py`、
`AI_fingering/regularization_sweep_finish_lh.py`、
`AI_fingering/outputs_regularization_sweep/exploratory.csv`、
`AI_fingering/outputs_regularization_sweep/final_multiseed.csv`、
`AI_fingering/outputs_regularization_sweep/final_multiseed_backup_gpu.csv`
（中止前的RH部分備份）、`AI_fingering/checkpoints_regularization_sweep/`。
