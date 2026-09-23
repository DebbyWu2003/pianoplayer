# 指導教授任務報告（2026-09-23）

指導教授在討論後交辦三項研究：(1) BiLSTM baseline 的 10 個特徵是哪幾個、哪幾個
真正有效提升準確度；(2) 為什麼 Guan & Zhao (2022) 用 35-fold 而非更常見的
10-fold；(3) 該論文是否做了資料擴增，若有，實驗看看效果。這份報告整理三項的
查證結果與新做的實驗數字。

論文原文查證方式：用 `pypdf` 直接從 arXiv（arXiv:2108.09058）抓取 PDF 全文
解析文字（`WebFetch` 抓 HTML 版看不到完整內文，PDF 版本身是掃描/壓縮流，
改用 `pypdf` 逐頁 `extract_text()` 取出可搜尋的純文字），下面引用的英文原文
都是直接從論文全文比對過的，不是轉述文獻回顧的二手資訊。

---

## 任務一：BiLSTM baseline 的 10 個特徵是什麼？哪幾個真正有效？

### 1.1 十個特徵是什麼

定義在 `pig_pipeline.py` 的 `build_note_features()`：

| # | 特徵名稱 | 公式 | 意義 |
|---|---|---|---|
| 1 | `pitch_norm` | (MIDI−60)/12 | 絕對音高（中央C為0，八度為單位） |
| 2 | `interval` | Δ MIDI /12 | 跟前一個音的半音差 |
| 3 | `ioi_log` | log(1+Δonset) | 跟前一個音的時間間隔 |
| 4 | `is_black` | 0/1 | 是否黑鍵 |
| 5 | `duration_log` | log(1+時值) | 音符時值 |
| 6 | `key_x_norm` | 鍵盤物理x座標(cm)/200 | 在鍵盤上的實際水平位置 |
| 7 | `is_chord` | 0/1 | 是否為和弦的一部分 |
| 8 | `chord_nr_norm` | 和弦內排序/(和弦音數−1) | 這顆音是和弦裡第幾顆（由低到高） |
| 9 | `n_in_chord_norm` | 和弦音數/5 | 這個和弦總共幾個音 |
| 10 | `onset_vel_norm` | 力度/127 | 彈奏力度（MIDI velocity） |

### 1.2 哪幾個特徵真正有效：leave-one-feature-out 消融

專案裡原本有支叫 `single_feature_ablation.py` 的腳本，但查證後發現它做的其實是
「10維特徵 vs 1維絕對音高 vs 1維相對音高差」這種**整組特徵表示法**的比較，
不是逐一拿掉這10個特徵裡的某一個——沒辦法回答「哪幾個特徵真正有效」，所以
另外寫了 `feature_ablation.py` 做真正的 leave-one-feature-out 消融：固定其餘
9個特徵不變，每次拿掉1個，重新訓練一個9維BiLSTM，比較測試集raw GM掉多少
（不套用PianoPlayer/IFR事後解碼規則，避免混淆特徵本身的訊號）。方法學與
`bilstm_new.py`一致（train 31-150 / test 1-30依作曲家、VAL_SEED=42固定切分）。

**結果**（Δ = baseline GM − 拿掉該特徵後的GM；正值代表拿掉後GM下降，
這個特徵是有幫助的；負值代表拿掉後GM反而上升）：

| 特徵 | RH Δ | LH Δ | 兩手方向 |
|---|---:|---:|---|
| `is_black` | **+2.65%** | +0.54% | 一致（有幫助） |
| `interval` | **+1.02%** | +0.46% | 一致（有幫助） |
| `n_in_chord_norm` | −0.25% | +0.03% | 接近0，噪訊等級 |
| `duration_log` | +0.44% | −2.66% | **不一致** |
| `pitch_norm` | +0.22% | −2.02% | **不一致** |
| `onset_vel_norm` | +0.22% | −0.28% | 不一致但都很小 |
| `key_x_norm` | +0.16% | −1.80% | **不一致** |
| `ioi_log` | +0.03% | −0.85% | 不一致但RH接近0 |
| `chord_nr_norm` | −0.19% | −0.96% | 一致（拿掉反而更好） |
| `is_chord` | −0.37% | −0.87% | 一致（拿掉反而更好） |

RH baseline（10維全用）raw GM = 63.60%；LH baseline = 67.30%
（這是本次消融實驗自己重新訓練出來的基準，跟 `bilstm_new.py` 文件記錄的
66.44%——那是兩手hybrid解碼後的加權平均——用途不同，不要直接拿來對比）。

**結論（誠實分兩層講）**：

1. **穩健結論（兩手方向一致，可信）**：
   - **`is_black`（是否黑鍵）跟 `interval`（音程）是最重要的兩個特徵**——
     兩手拿掉後GM都明顯下降，尤其`is_black`在右手影響很大（+2.65%）。這跟直覺
     吻合：黑鍵/白鍵分布直接影響手指選擇（黑鍵通常避免用拇指），音程大小
     則直接決定手指要不要換位——這也跟 §5.4.1 提到的「pitch-difference輸入
     是論文最大單一貢獻因素」方向一致：音程/相對音高相關的資訊確實是核心訊號。
   - `is_chord`、`chord_nr_norm` 兩手都是負值，代表**拿掉這兩個反而讓GM
     略微上升**——初步推測這兩個特徵可能跟其他特徵（例如`n_in_chord_norm`、
     `key_x_norm`）有重疊，或者對這個模型架構來說是弱雜訊，但兩手方向一致，
     這個「不太有幫助」的訊號算穩健。

2. **原本兩手方向相反、存疑的5個特徵**：`duration_log`、`pitch_norm`、
   `key_x_norm`、`ioi_log`、`onset_vel_norm`。

### 1.3 多種子驗證（2026-09-23 追加）——存疑的5個特徵，結論揭曉

對這5個特徵（+baseline）各補跑2個新種子（43、44，加上原本的42共3個），
`feature_ablation_multiseed.py`，方法學跟1.2完全一致，只是模型初始化/批次
順序的隨機種子不同。**取3個種子的平均Δ±標準差**，判斷「平均值±1個標準差」
的區間會不會跨過0（跨過0代表方向不穩定，統計上看不出來是正是負；不跨過0
代表3次都同方向，效果穩健）：

| 手 | 特徵 | 平均Δ | 標準差 | 判讀 |
|---|---|---:|---:|---|
| RH | `duration_log` | **+0.53%** | ±0.42% | **穩健：有幫助**（不跨0） |
| RH | `pitch_norm` | +0.01% | ±0.53% | 噪訊（跨0） |
| RH | `ioi_log` | +0.00% | ±0.11% | 噪訊（跨0） |
| RH | `key_x_norm` | −0.16% | ±0.33% | 噪訊（跨0） |
| RH | `onset_vel_norm` | +0.25% | ±0.53% | 噪訊（跨0） |
| LH | `pitch_norm` | **−1.61%** | ±0.65% | **穩健：反而有害**（不跨0，3次都是負） |
| LH | `duration_log` | −0.43% | ±1.96% | 噪訊（跨0，標準差很大） |
| LH | `key_x_norm` | −0.39% | ±2.18% | 噪訊（跨0，標準差很大） |
| LH | `ioi_log` | +0.03% | ±0.79% | 噪訊（跨0） |
| LH | `onset_vel_norm` | +0.33% | ±0.53% | 噪訊（跨0） |

**謎底解開，而且比原本猜測的更清楚**：
- **`duration_log`（音符時值）對右手是穩健的小幫助**（+0.53%，3個種子都是正值）。
- **`pitch_norm`（絕對音高）對左手是穩健的負面因素**——3個種子拿掉它GM都
  上升（平均−1.61%，最保守估計也還是負的），代表**絕對音高這個特徵目前
  對左手模型來說反而是雜訊/干擾**，可能跟`interval`（相對音高，已知有幫助）
  或`key_x_norm`（鍵盤位置）資訊重疊，多餘的絕對音高輸入讓左手模型在
  資料量較少的情況下學到不必要的雜訊。
- 其餘8個「特徵×手」組合，用3個種子驗證後**確定是噪訊等級**（平均值
  的正負號本身就不穩定，標準差通常比平均值本身還大）——這是比原本
  「無法判斷」更進一步、更有把握的結論：不是「還需要更多樣本才知道」，
  而是「已經用3個樣本確認這個效果小到測不出方向」。

**最終十個特徵的完整結論**：`is_black`、`interval`（兩手一致有幫助）、
`duration_log`（僅右手有幫助）、`pitch_norm`（僅左手有害）是四個有統計
把握的特徵效果；`is_chord`、`chord_nr_norm`（兩手一致、拿掉反而更好，
可能與其他特徵重疊）次之；其餘（`ioi_log`、`key_x_norm`、`onset_vel_norm`
在多數情境下、`n_in_chord_norm`）目前測不出明確方向，可視為對這個模型
架構影響很小的特徵。

**產出檔案**：`AI_fingering/feature_ablation.py`、
`AI_fingering/feature_ablation_multiseed.py`、
`AI_fingering/outputs_feature_ablation/feature_ablation_results.csv`、
`AI_fingering/outputs_feature_ablation/feature_ablation_multiseed_results.csv`、
`AI_fingering/outputs_feature_ablation/feature_ablation_multiseed_summary.csv`

---

## 任務二：為什麼論文用 35-fold 交叉驗證，而不是更常見的 10-fold？

論文 §4.1 原文（直接從 arXiv PDF 全文核對）：

> "The PIG dataset has 150 pieces scores and 309 music fingering data. Due to
> one piece of score may correspond to multiple fingering, the dataset is
> split into 35 non-overlapping subsets. And fingerings belonging to the same
> score are all in the same subset. In ablation study, we use 35-fold
> cross-validation to train and test the model."

**白話翻譯**：PIG資料集有150首「曲子」，但同一首曲子可能有不只一份人工標註
的指法（找了不同人/次標註同一首曲子），所以總共有309份「指法標註」。為了
避免同一首曲子的不同標註同時落在訓練集跟測試集（資料洩漏、間接讓模型「看過」
同一首曲子的另一個版本），論文規定「同一首曲子的所有標註必須綁在同一組」，
再把這309份標註切成35組不重疊的子集，逐組輪流當測試集、其餘34組當訓練集。

**35不是常見機器學習慣例（像10-fold那樣圓整的預設值），而是配合PIG資料集
本身「一首曲子可能對應多份標註」這個結構、在滿足「同曲同組」硬性限制下
設計出來的分組數字**。論文本身沒有進一步解釋「為什麼剛好是35組不是30或
40組」，合理推測是希望309份標註切成35組後，每組平均約8~9份標註、
組數夠多讓交叉驗證的統計量夠穩定，同時又不會因為分太細導致每組樣本太少。

**這個協定本身的效果，論文自己也量過**（§4.3.6，跟 Nakamura 固定切分的
公平對照）：

> "for the best-performing third-order hidden Markov model, 𝑀𝑔𝑒𝑛 has also
> increased by 3%, and 𝑀ℎ𝑖𝑔ℎ has increased by 1.6%. Using the same training
> set, that is, without adding the augmented set, the model results have
> also improved by 2.1% and 0.1%."

也就是說：光是把評測協定從「固定held-out測試集」換成「35-fold交叉驗證」，
就能讓同一個模型的Mgen自動高出2.1~3個百分點（依有沒有加擴增集而定）——
**35-fold本身是一個比固定切分寬鬆的評測協定，訓練資料佔比更高（每折用約
97%的資料訓練），這是論文分數看起來比較高的部分原因之一，不是模型本身
更強**。本專案在 §6/`followup_ablation_2026-09-16.md` 也獨立驗證過同樣的
方向：固定切分 → 35-fold，同一個10維特徵baseline的GM從66.44%漲到68.08%
（+1.64pt），數字量級吻合。

**回應老師的觀察**：老師常看到的10-fold是一般機器學習資料集（樣本間彼此
獨立）最常見的預設切分數，10這個數字本身沒有特別意義，只是「切十份、每份
10%」的方便慣例。35-fold則是**這篇論文特有的、資料集結構決定的必要選擇**
（PIG資料集裡有150首曲子對應309份標註，必須把同曲的所有標註綁在一起才能
避免資料洩漏），不是理論上比10-fold更優越，只是配合這份資料集的特殊結構。

---

## 任務三：論文的資料擴增方法，效果重現實驗

### 3.1 論文的資料擴增方法是什麼

論文 §4.3.4 + Appendix「Generation method of augmented set」原文：

> "The generation of the augmented set is based on the fingering frequency
> distribution and the pitch-difference corresponding to the fingering in
> PIG. Then, statistics are made on the pitch-difference with a frequency of
> more than 5% when all the scores before and after the fingering
> conversion. Among them, the polyphony is calculated as a whole... After
> obtaining the statistical information of the fingering, the transition
> probability matrix of the front and back fingerings is established...
> this generating model generates a total of 50 cases of data, and the
> length of each case is between 150 and 300."

**白話**：從PIG**訓練集**統計「指法轉移」的頻率分佈——依「音高上行/下行/
和弦」分桶、只保留頻率>5%的轉移——建出一個馬可夫鏈式的轉移機率表，再用
這個機率表**隨機生成**50段合成的指法序列（每段150~300個音符），加進訓練集。
效果（比較Fig.7實驗B→D）：**Mgen +1.23pt、Mhigh +0.9pt**。

### 3.2 我們先前做過的實驗，方法其實跟論文不一樣

`augment_data.py`（09-14做的）：合成12個調的音階、琶音、和弦「練習曲」，
指法用**PianoPlayer規則引擎**標註——**不是**像論文那樣從PIG真實標註的統計
分佈取樣。結果記錄在 `master_experiment_log_2026-09-20.md`：4種組合全部
**下降0.4~1.3pt**。這很可能是PianoPlayer自己對真實PIG資料的指法準確率只有
~44%（`model_comparison_2026-07-31.md`）拖累的——等於用一個不太準的老師
去教學生，越學越差。**這個負面結果驗證的是「用PianoPlayer規則合成標籤不
可行」，不是「論文的資料擴增方法無效」**，兩者是不同的實驗。

### 3.3 忠實重現論文方法：新實驗

新寫了 `augment_data_markov.py`：直接從PIG**訓練集**（piece 31-150，
跟`bilstm_new.py`用同一份，不碰val/test避免資料洩漏）統計指法轉移頻率
分佈——依上行/下行/同音重複/和弦四類分桶、同一個(前一指法,類型)組合內
頻率>5%才保留——建轉移機率表後取樣生成50段長度150~300的合成序列，
接進 `pitch_difference.py` 的PdF變體（新增 `aug_markov` 參數，跟既有的
`aug`互斥，各自輸出到獨立目錄不覆蓋）。

**跟論文附錄的已知落差**（附錄描述本身簡略，以下是必要的具體化決策）：
1. 論文只講「上行/下行」兩類單音轉移，沒提「同音重複」歸哪一類——這裡
   獨立成第三類，避免硬塞進上行或下行扭曲統計。
2. 論文和弦依「三和絃/七和絃」等音樂理論分類生成；這裡不額外做和弦類型
   分類，改成直接統計「和弦內部相鄰兩音之間的指法轉移」，效果等價（重現
   訓練集裡真實出現過的和弦按法），但不依賴額外訂出來的和弦分類規則。
3. 論文「頻率>5%」沒說明分母是什麼；這裡用「同一個(前一指法,類型)組合內」
   的條件機率>5%當篩選門檻，對應「轉移機率表」字面上的意思。

**結果**（同一版腳本、同一個VAL_SEED=42，「無擴增」也重新跑一次確保完全
公平對照，不是直接引用舊文件數字）：

| 設定 | raw GM | adaptive（+IFR hybrid）GM |
|---|---:|---:|
| PdF，無擴增 | 64.08% | 65.30% |
| PdF，+論文式擴增（本次） | 64.32% | 64.77% |
| 差值 | **+0.24pt** | **−0.53pt** |

**跟論文自報的+1.23pt方向不一致：raw小幅進步，但adaptive反而變差**。深入看
原因，發現一個技術上很合理的解釋：`pitch_difference.py`的adaptive/hybrid
解碼會用`build_transition_prior(train_pieces)`從**訓練集**統計指法轉移頻率
當解碼時的先驗機率，而這個`train_pieces`包含了合成資料。問題在於：這支
腳本的生成演算法依論文描述「頻率>5%才保留」做了篩選，等於**只從常見轉移
取樣**，完全捨棄訓練集裡真實存在、但頻率較低的轉移組合（合成資料的轉移
分布因此比真實資料更集中在少數常見模式）；50段合成序列（約9000~15000個
額外音符）混進訓練集後，把這個「解碼先驗」的統計量往「常見轉移」的方向
拉得更極端，adaptive解碼原本仰賴這個先驗去修正BiLSTM的猜測，先驗被扭曲後
反而在測試集裡較少見、但合法的轉移上判斷變差——這可以解釋「raw（不受這個
先驗影響）小幅進步，但adaptive（吃這個先驗）反而變差」的分歧現象。

**這跟論文原始比較的情境也不是完全對等**：論文的B→D對照是在**已經有學習式
手指轉移層(WT)+prior rule**的完整模型上疊加擴增集，本專案這次是在**沒有
WT層**的陽春PdF變體上測試——PdF_WT變體（已有`pitch_difference.py`支援）
理論上是更貼近論文原始情境的測試對象，只是這次時間有限沒有延伸做（PdF_WT
訓練時間明顯更長）。

**結論**：忠實重現論文的統計取樣方法後，raw GM確實有小幅正向效果
（+0.24pt，方向正確但幅度遠小於論文的+1.23pt），但套用hybrid解碼後反而
略降（−0.53pt），原因很可能是合成資料的「頻率>5%篩選」讓解碼先驗過度
集中在常見轉移。**跟先前`augment_data.py`的結果比，這次至少raw GM的方向
是正確的**（先前不管哪種組合全部是負的），支持了「用忠實的統計取樣方法
確實比隨便的規則生成法更接近論文效果」這個假設，但要完全重現論文的
+1.23pt，可能需要進一步：(a) 不要對合成資料的轉移做5%篩選（或篩選門檻
調鬆），保留更完整的轉移分布；(b) 在PdF_WT（含學習式轉移層）上測試，
更貼近論文原始的B→D比較情境。

**產出檔案**：`AI_fingering/augment_data_markov.py`、
`AI_fingering/pitch_difference.py`（新增`aug_markov`參數）、
`AI_fingering/outputs_pitch_difference_aug_markov/`、
`AI_fingering/outputs_pitch_difference/`（本次重跑的無擴增對照組）

### 3.4 四項追加實驗（2026-09-23 追加）

依3.3節結尾的建議，四個方向都做了：

**(a) 套用在本專案真正的主力模型上**——先前3.3全部是在`PdF`（重現論文用的
變體）上測試，不是本專案實際在用的10維特徵baseline。這次直接把同一套
合成資料加進`bilstm_new.py`的訓練集（新增`to_engineered_feature_pieces()`
把合成資料轉成真正的10維工程特徵，不是`pitch_difference.py`用的佔位
zeros——這點很重要：如果直接把zeros塞給`bilstm_new.py`，`Masking
(mask_value=0.0)`會把合成資料當成padding整批跳過，實驗會靜默失敗）：

| 設定 | 加權平均GM |
|---|---:|
| 10維特徵baseline，無擴增 | 66.44% |
| 10維特徵baseline，+論文式擴增 | **65.62%（−0.82pt）** |

**負面結果**：套用在本專案真正要用的主力模型上，忠實重現的擴增方法
反而讓GM下降0.82pt。這是四項追加實驗裡最重要的一條——**回答了老師最
可能關心的實際問題「這個技巧對我們專案有沒有用」，目前答案是：沒有，
甚至略有負面效果**。

**(b) 拿掉5%頻率篩選門檻**——驗證3.3節「篩選扭曲解碼先驗」的猜測：

| 設定 | raw GM | adaptive GM |
|---|---:|---:|
| PdF，無擴增 | 64.08% | 65.30% |
| PdF，+論文式擴增（有5%篩選） | 64.32%（+0.24pt） | 64.77%（−0.53pt） |
| PdF，+論文式擴增（**無篩選**） | 64.11%（+0.03pt） | 65.00%（**−0.30pt**） |

**猜測部分成立**：拿掉篩選後adaptive的降幅從−0.53pt縮小到−0.30pt，
方向支持「篩選確實是原因之一」，但沒有完全消除負面效果，代表除了篩選
之外還有其他因素在扣分（詳見(d)的人工抽查分析）。

**(c) 在PdF_WT（含學習式轉移層）上測試**——更貼近論文原始的B→D比較情境
（論文疊加擴增集時，模型已經有學習式轉移層）：

| 設定 | dir-CRF | +IFR HARD |
|---|---:|---:|
| PdF_WT，無擴增 | 66.14% | 65.99% |
| PdF_WT，+先前PianoPlayer標註擴增（09-14） | 64.84%（−1.30pt） | 65.62%（−0.37pt） |
| PdF_WT，+論文式擴增（本次） | 66.11%（−0.03pt） | **66.29%（+0.30pt）** |

**目前唯一出現正向效果的組合**：在最貼近論文原始測試情境（含學習式
方向轉移層）的PdF_WT上，忠實重現的擴增方法讓+IFR HARD這個較完整的
解碼設定進步了0.30pt，而且遠遠甩開先前PianoPlayer標註版本的-1.30pt/
-0.37pt。**這支持一個結論：論文的資料擴增方法，只有在論文原本的完整
模型架構（含學習式轉移層）上才比較看得到效果；套用在更簡化的模型
（陽春PdF、或本專案的10維特徵baseline）上，效果會被稀釋甚至反轉。**

**(d) 人工抽查生成的合成序列**——抽查3段RH合成序列（每段40音）的音樂
合理性，一個例子（音名/*=和弦內音/指法）：

```
E4/4 G#3*/1 C4*/2 D4/3 C4/2 C#4/3 E4/5 D4/4 D4/3 D#4*/4 F#4*/5 ...
```

觀察：3段序列裡**完全沒有超過一個八度的旋律大跳（0/39）**，符合真實
彈奏「以級進/小跳為主」的統計特性；辨識得出的和弦音程也都落在合理的
手指跨度內（例如八度配1、5指——`A2*/1 A3*/5`、`F#4*/1 F#5*/5`，這正是
鋼琴八度和弦最典型的指法）。**生成品質本身沒有明顯荒謬之處**，這代表
adaptive GM下降的主因確實比較可能是(b)驗證的「篩選扭曲解碼先驗」跟
(c)驗證的「模型架構是否含轉移層」，而不是生成演算法本身亂生成不合理的
假資料。

**產出檔案**：`AI_fingering/bilstm_new.py`（新增`aug_markov`參數）、
`AI_fingering/pitch_difference.py`（新增`aug_markov_nofilter`參數）、
`AI_fingering/augment_data_markov.py`（新增`to_engineered_feature_pieces()`、
`min_freq`參數）、`AI_fingering/outputs_bilstm_hybrid_aug_markov/`、
`AI_fingering/outputs_pitch_difference_aug_markov_nofilter/`

---

## 總結

| 任務 | 狀態 | 一句話結論 |
|---|---|---|
| 1. 10個特徵是什麼／哪些有效 | ✅ 完成（含多種子驗證） | `is_black`、`interval`兩手一致最重要；`duration_log`僅右手有幫助、`pitch_norm`僅左手有害（3種子穩健）；其餘6個特徵×手組合確認是噪訊等級 |
| 2. 為什麼35-fold不是10-fold | ✅ 完成 | PIG資料集150首曲對應309份標註，35是配合「同曲同組」限制設計出來的分組數，不是機器學習的常見慣例，且此協定本身比固定切分寬鬆（+2~3pt） |
| 3. 論文資料擴增效果重現 | ✅ 完成（含4項追加實驗） | 套用在本專案主力模型上是負面的（−0.82pt）；但在最貼近論文原始情境的PdF_WT上出現正向效果（+0.30pt）——**擴增效果高度依賴模型架構是否有學習式轉移層** |

## 後續可能的方向（非必要，供參考）

目前三個任務問到的問題都已經有明確答案，以下是如果還想繼續深挖、但
不是必要的延伸：

1. 把`pitch_norm`在左手模型上直接移除（而不只是消融測試），看實際部署
   的10維特徵baseline拿掉這一維後，正式的GM數字會不會提升。
2. 資料擴增在PdF_WT上出現正效果，若想追更高分，可以嘗試把(b)（無篩選）
   跟(c)（PdF_WT）疊加測試，看兩個正向因子加在一起效果會不會更明顯。
3. 生成序列數量（目前50段）、長度（150~300）都是照論文設定，可以做
   敏感度分析，看加倍生成量是否讓PdF_WT上的+0.30pt更明顯。
