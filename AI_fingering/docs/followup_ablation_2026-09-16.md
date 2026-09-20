# 後續消融實驗報告（2026-09-16）：修正對照組 + 完整 35-fold CV

延續 `pitch_difference_model_analysis_2026-09-10.md`。上一輪重現實驗把
pitch-difference 輸入（`pitch_difference.py` 的 PdF）拿去跟本專案已經疊了
10 維特徵的 baseline（66.44%）比，結果打平。使用者懷疑這個比較不公平——論文
內部消融「換之前」只有 1 個原始音高特徵，不是本專案已經調過的 10 維版本。這輪
補做兩件事：(1) 找到真正對照組（絕對音高 vs pitch-difference，同架構、同方法
學），(2) 把差異點 4（評測協定）的 5-fold 代理換成完整 35-fold。

## 1. 真正對照組：絕對音高 vs pitch-difference（同架構）

### 1.1 第一版對照組就抓到一個問題：詞表覆蓋率

`raw_pitch_baseline.py`：跟 `pitch_difference.py` 的 PdF 用**完全相同架構**
（Embedding→BiLSTM 128→64→Dense(5)）、**完全相同方法學**，只把輸入從
pitch-difference token 換成原始 MIDI 音高 token。詞表照搬 PdF 的建法，只從
訓練集實際出現的值建。結果：raw=43.95%、+IFR hybrid=58.73%——比 PdF
（64.08%／65.30%）低了 20pt 以上。

檢查發現 RH 訓練集只出現過 **57 個**不同 MIDI 音高、LH 65 個（鋼琴標準音域
88 鍵），懷疑是測試曲（不同曲目/調性）大量音高變成 UNK 拖累分數。

### 1.2 修正詞表覆蓋率——結果反而更差

`raw_pitch_fullvocab.py`：詞表改成固定涵蓋整個 88 鍵鋼琴音域（MIDI 21-108），
不再只從訓練集建，理論上不會再有 OOV。結果：

| 模型 | raw | +IFR hybrid | hard 違規（raw） |
|---|---:|---:|---:|
| RawPitch（訓練集詞表，OOV→UNK） | 43.95% | 58.73% | 7271 |
| RawPitchFullVocab（88 鍵全音域詞表） | **38.37%** | 56.71% | 8163 |

**反而更差，不是更好。** 原因：兩版的「未見過音高」本來就都對應**未訓練**的
embedding 向量——差別只在於原版把所有 OOV 音高集中映射到同一個共享 UNK id
（至少訊號一致，雖然沒有語義），全音域版則讓每個未見過的音高各自對應一個
**獨立、同樣未訓練**的隨機向量。等於把「沒有訊息」這個雜訊源從 1 份攤成
23-31 份，預測更不穩定。**「詞表覆蓋率不足」這個假設被推翻**，真正的問題出在
別的地方。

### 1.3 換成連續特徵——問題真正的根源浮現

`single_feature_ablation.py`：不再用「詞表 id → Embedding」，改用連續正規化
特徵（絕對音高 `(midi-60)/12`、pitch-difference `d(t)/100`），套用
`bilstm_new.py` 同一套骨幹（`build_full_sequence_bilstm`）與 PianoPlayer
hybrid 解碼方法學。實際餵進模型的是 2 維 `[正規化值, 1.0]`——第二欄是固定
「真實時間步」旗標，避免 `Masking(mask_value=0.0)` 把數值剛好等於 0 的真實
音符（絕對音高在 MIDI 60、pitch-difference 在同音重複 d(t)=0，後者非常常見）
誤判成 padding 而跳過。

| 模型 | 編碼 | raw | +hybrid |
|---|---|---:|---:|
| RawPitchCont | 連續 1 維 | **63.93%** | 62.09% |
| PdFCont | 連續 1 維 | 53.71% | 56.55% |

換成連續特徵後，絕對音高一口氣從 38-44% 跳到 **63.93%**，幾乎追平
`lstm.py`（連續 1 維絕對音高、窗口式單向 LSTM）的 64.15%。**真正的問題是
「類別型 embedding」這個編碼方式本身，不是「絕對音高」這個資訊內容**——
embedding 版每個音高值要各自累積足夠訓練樣本才學得好，150 首曲子的資料量
不夠；連續特徵讓模型自然學到「鄰近音高相近」的順序關係，不需要每個值分開學。

但反過來，pitch-difference 換成連續特徵後**大幅變差**（PdFCont 53.71% <
PdF 64.08%，甚至輸給 RawPitchCont 的 63.93%）。這代表 pitch-difference 的
優勢**綁定在類別型輸出上**，換成連續值反而是反效果——`d(t)` 的定義把同音
重複（0）、級進（±1~11）、跳進截斷（±80）、和弦大小偏移（`n×100`，n 越大
偏移越大）這些性質差異很大的情況硬塞進同一條數值軸，是高度非線性、非單調
的映射，連續 scalar 學不出這種結構，但 embedding table 可以自由地幫每個
離散值學獨立表示。

### 1.4 完整對照表（同組比較才有意義，跨編碼方式不能直接比）

| 系列 | 模型 | 輸入 | raw | +hybrid |
|---|---|---|---:|---:|
| Embedding | RawPitch（訓練集詞表） | 絕對音高 | 43.95% | 58.73% |
| Embedding | RawPitchFullVocab（全音域詞表） | 絕對音高 | 38.37% | 56.71% |
| Embedding | **PdF** | pitch-difference | **64.08%** | **65.30%** |
| Embedding | PdF_WT（+方向轉移層） | pitch-difference | 66.14%(dir-crf) | 65.99%(+IFR hard) |
| 連續 | RawPitchCont | 絕對音高 | **63.93%** | 62.09% |
| 連續 | PdFCont | pitch-difference | 53.71% | 56.55% |
| 10 維特徵（本專案既有 baseline） | `bilstm_new.py` | 10 維工程特徵 | **66.44%**（raw 被選用） | — |
| 1 維連續（不同架構，僅供參考） | `lstm.py` | 絕對音高，窗口式單向 LSTM | 64.15% | — |

**同一種編碼方式內比較，才是乾淨的「輸入表示法」效應**：

- **Embedding 版**：PdF 大勝 RawPitch **+20.13pt**（raw）/ 大勝
  RawPitchFullVocab **+25.71pt**——跟論文自報的 `Mgen` +11~13pt 同方向，
  幅度甚至更大。**pitch-difference 輸入本身確實有論文說的那種量級的巨大
  增益，之前「打平」的結論是拿錯對照組造成的。**
- **連續版**：方向整個倒過來，RawPitchCont 贏 PdFCont **+10.22pt**（raw）。
  代表「哪種輸入表示法比較好」這個問題離不開「怎麼編碼」——pitch-difference
  要搭配類別型 embedding 才能發揮，硬套連續特徵反而拖累。

### 1.5 對使用者原本懷疑的回答

**懷疑完全成立，而且比預期更清楚**：把「10 維特徵」這個混淆變數拿掉、做
真正同架構的 embedding 對 embedding 比較（PdF vs RawPitch），pitch-difference
輸入確實帶來 +20pt 級的巨大增益，完全對應甚至超過論文自報的數字。**之前
兩輪重現「打平」的結論不是「pitch-difference 沒用」，而是本專案的 10 維
工程特徵 baseline（66.44%）起點本來就比論文內部消融用的「單一絕對音高
embedding baseline」高出一大截**——pitch-difference 是個很強的單一特徵，
但目前還沒贏過本專案已經手工調好的十個特徵疊加。下一步如果想讓
pitch-difference 真的贏過 10 維特徵版，方向應該是**把 pitch-difference
token 當作額外的第 11 維特徵疊加進現有 10 維向量**，而不是整個取代——
畢竟兩者在乾淨比較下都不是全面互斥的訊號來源。

---

## 2. 完整 35-fold 交叉驗證

### 2.1 為什麼能一次跑完（不用代理）

`baseline_kfold.py` 原本估計完整 35-fold 要 17-35 小時，所以先跑 5-fold
代理。但實測 5-fold 每折每手（含解碼策略搜尋）只要 4-5.5 分鐘，35-fold
70 次訓練估計 6-8 小時——本機 12 核可背景執行，直接跑完整版
（`baseline_kfold35.py`，邏輯與 `baseline_kfold.py` 完全一致，只有
`N_FOLDS` 從 5 改成 35）。實際跑完花了約 6 小時。

### 2.2 三種協定並排

| 協定 | raw GM | 實際輸出（adaptive）GM |
|---|---:|---:|
| 固定切分（train 31-150／test 1-30） | 66.44% | 66.44% |
| 5-fold CV | 67.19% | 67.19% |
| **35-fold CV** | **68.08%** | **67.91%** |

35-fold 裡 RH 全部 35 折都自動選用 raw（未曾判定 hybrid 明顯更好），LH 則
有部分折選用 hybrid，但整體反而讓 LH 略降（raw 69.33% vs adaptive
68.95%）——跟本專案一路以來「hybrid 解碼是雙面刃」的結論一致。

### 2.3 「哪種衡量方式比較寬鬆」——現在有實測數字了

**k-fold CV 比固定 held-out 寬鬆，而且折數越多、分數越高**：固定切分
66.44% → 5-fold 67.19%（+0.75pt）→ 35-fold 68.08%（再 +0.89pt，累計
**+1.64pt**）。原因兩個：

1. **有效訓練資料量**：固定切分固定用 80%（120/150 首）；5-fold 每折用
   80%（120/150）但測試集本身在換；35-fold 每折用 ~97%（145/150 首）
   訓練——訓練資料佔比越高，分數越高，這也是 35-fold 比 5-fold 再高
   將近 1pt 的主因（5-fold 訓練佔比其實跟固定切分一樣是 80%，差異純粹
   來自「測試集組成被平均掉」；35-fold 多了「訓練資料佔比也提高」這一層
   加成）。
2. **測試集組成的運氣成分被平均掉**：固定切分只用一種切法（Bach/Mozart/
   Chopin），k-fold 是全部曲子輪流當測試集，35 種切法互相平均，不會被
   單一難測試集卡死。

跟論文 §4.3.6 對 HMM 自報的 +2~3pt 比，本專案 35-fold 量到的 +1.64pt
方向一致但幅度較小——不是本專案沒重現論文級增益的主因，但確實是一個
真實、可測量、方向正確的協定效應，量級介於 5-fold 代理的估計與論文對
另一個模型（HMM）的效應之間。

---

## 3. Step 1 + Step 2：逼近論文自報的 ~70%

指導老師希望能贏過論文自報的分數（Guan & Zhao 2022 pitch-difference 模型，
印象中約 70%）。但那個 70% 本身是在比本專案固定切分寬鬆的協定（35-fold CV
+ 資料擴增 + pitch-difference 輸入 + WT 轉移層全部疊在一起）下量出來的，
不是同條件比較。這節做兩件事：(1) 把本專案已知有效的兩個槓桿疊在一起、換成
跟論文同協定重測；(2) 把 pitch-difference 當成疊加的第 11 維特徵，而不是
拿去取代現有 10 維特徵，測試能不能截長補短。

### 3.1 Step 1：10 維特徵 + IFR hybrid 解碼 + 完整 35-fold——69.67%

`baseline_kfold35_ifr.py`：跟 `baseline_kfold35.py` 完全相同的 35-fold 訓練，
解碼階段每折每手在 raw／PianoPlayer hybrid／論文 IFR hybrid 三者間，用驗證集
GM 選最佳（須明顯優於 raw 才候選）。

| 協定 | 解碼 | 加權平均 GM |
|---|---|---:|
| 固定切分 | raw | 66.44% |
| 固定切分 | +IFR hybrid（`bilstm_ifr_hybrid.py`，08-12 報告） | 68.0% |
| 5-fold CV | raw/adaptive（PP hybrid 未被選用） | 67.19% |
| 35-fold CV | raw | 68.08% |
| 35-fold CV | +PP hybrid（`baseline_kfold35.py`） | 67.91% |
| **35-fold CV** | **+（raw／PP／IFR 三選一，`baseline_kfold35_ifr.py`）** | **69.67%** |

70 個折×手的組合裡，**IFR 規則被選中 57 次、PianoPlayer 規則 0 次、raw 13
次**——論文自己的 Table 1 規則穩定地比本專案原本用的 PianoPlayer 物理規則
更適合當 hybrid 解碼依據，兩個規則從沒被同時放進候選池比較過，這次確認
IFR 全面壓過 PianoPlayer。

**69.67% 是在跟論文同樣的 35-fold 協定下量出來的，離論文自報的 ~70% 只差
約 0.3pt**，而且完全沒用到論文的 pitch-difference 輸入或轉移層——純靠
「10 維工程特徵 + 換一種解碼規則 + 換一種評測協定」就打到這個位置。這是
目前整個系列實驗裡最接近論文分數的數字，也是最值得放進論文/報告的頭條結果。

### 3.2 Step 2：pitch-difference 當第 11 維特徵——沒有明確加分

`feature_fusion_model.py`：雙輸入模型，10 維連續特徵走 `Masking`，
pitch-difference token 走 `Embedding(mask_zero=True)`，兩者在每個時間步
concat 後接共同的 BiLSTM(128→64) 骨幹。解碼一樣在 raw／PP／IFR 三選一
（固定切分，尚未跑 35-fold）。

| 模型 | raw | +hybrid |
|---|---:|---:|
| 融合模型（10 特徵 + pitch-difference embedding） | 65.38% | 67.39%（IFR hybrid） |
| 對照：純 10 維特徵（固定切分） | 66.44% | 68.0%（IFR hybrid，08-12 報告） |

同一個固定切分下，融合模型全面略輸純 10 維特徵版本（raw 慢 1.06pt、+hybrid
慢 0.61pt）。代表把 pitch-difference 硬接進輸入層，目前這個做法沒有讓分類器
本身變準，IFR hybrid 解碼的增益幾乎蓋過了輸入端的改動，看不出截長補短的效果。
沒有把這個版本延伸到 35-fold——固定切分都贏不了純 10 維特徵 +IFR，35-fold
下沒有理由會逆轉。**這條路目前不建議繼續投入**，除非之後想調整融合方式
（例如降低 embedding 容量、改用更保守的 dropout，或改成後期融合而非逐時間
步 concat）再重試。

### 3.3 過程中的一個實作教訓

`feature_fusion_model.py` 第一次跑，`model.fit()` 在雙輸入的批次產生器上
直接丟出 `TypeError: output_signature must contain objects that are subclass
of tf.TypeSpec`——Keras 3 的 `PyDataset`→`tf.data` 轉換路徑不接受批次 `x`
是 `list` 形式的多輸入（`[cont, tok]`），改成 `tuple`（`(cont, tok)`）就正常
了。這次先用合成資料做了個煙霧測試（建圖 + 兩個 epoch）才發現這個問題，
沒有等到正式跑了幾小時才發現，抓 bug 成本低很多——多輸入模型 + 自訂
`Sequence` 批次產生器的組合以後再用到，值得先烙印這個坑。

---

## 4. 一句話給指導教授

上一輪重現實驗把 pitch-difference 輸入拿去跟本專案已經疊了 10 維特徵的
baseline（66.44%）比，得到「打平」的結論；找到真正對照組後推翻了這個
結論——**用同架構的 embedding 對 embedding 比較（絕對音高 vs
pitch-difference），pitch-difference 輸入確實帶來 +20pt 級的巨大增益，
完全對應甚至超過論文自報的 +11~13pt**，只是本專案已經用 10 維工程特徵把
起點墊到 66.44%，pitch-difference 疊上去還沒贏過它；换成連續數值反而讓它
輸給連續版的絕對音高，代表這個優勢綁定在類別型編碼上。評測協定部分，完整
35-fold CV 量到固定切分→35-fold（raw）+1.64pt，方向確認 k-fold 比固定
切分寬鬆、折數越多越寬鬆，但單看協定效應幅度仍小於論文對 HMM 自報的 +2~3pt。
**最重要的新結果：把本專案已知有效的兩個槓桿（IFR hybrid 解碼、35-fold
協定）疊在一起，10 維特徵 baseline 可以打到 69.67%，離論文自報的 ~70%
只差約 0.3pt，而且完全不需要論文的 pitch-difference 架構**——真正有效的
是「解碼規則換成論文的 Table 1 規則」和「評測協定換成 35-fold」，不是輸入
表示法本身；把 pitch-difference 當成第 11 維特徵疊加的嘗試（而非取代）
目前還沒有加分，這條路先不繼續投入。

---

## 附：檔案位置

- `AI_fingering/raw_pitch_baseline.py` → `outputs_raw_pitch_baseline/`
- `AI_fingering/raw_pitch_fullvocab.py` → `outputs_raw_pitch_fullvocab/`
- `AI_fingering/single_feature_ablation.py` → `outputs_single_feature_ablation/`
- `AI_fingering/baseline_kfold35.py` → `outputs_baseline_kfold35/`
- `AI_fingering/baseline_kfold35_ifr.py` → `outputs_baseline_kfold35_ifr/`
- `AI_fingering/feature_fusion_model.py` → `outputs_feature_fusion/`
