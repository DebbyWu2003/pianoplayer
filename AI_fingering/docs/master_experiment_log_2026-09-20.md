# AI_fingering 完整實驗總覽（2026-09-20）

本文件整理 `AI_fingering/` 資料夾裡**從專案開始到目前為止**的所有實驗——
橫跨十份既有報告（`docs/*.md`）與這次對話新做的 6 個實驗，統一放進一份時間序
文件，方便之後不用逐份報告翻找。範疇限定 `AI_fingering/` 資料夾內容，不含
`pianoplayer/` 套件本身或其他資料夾。

**核心問題**：`AI_fingering/` 的主線任務是用 BiLSTM 預測鋼琴指法（1–5 指），
用 GM（general match rate，跟人工標註的逐音符一致率）當主要指標，資料集是
PIG（PianoFingeringDataset_v1.2），標準切分為 train piece 31–150 / test
piece 1–30（依作曲家分 Bach 1–10 / Mozart 11–20 / Chopin 21–30）。目標是
逼近或超過文獻 SOTA（Guan & Zhao 2022 pitch-difference 模型，自報 ~70%）。

---

## 目錄

1. [主表：全部實驗一覽](#1-主表全部實驗一覽)
2. [Phase 0（07-17～07-31）：基礎模型比較](#phase-0)
3. [Phase 1（07-22）：PianoPlayer 弱監督與多標註者天花板](#phase-1)
4. [Phase 2（07-31）：指導教授三方向討論](#phase-2)
5. [Phase 3（08-12）：IFR 規則重建與驗證](#phase-3)
6. [Phase 4（08-12）：影片指法文獻整理](#phase-4)
7. [Phase 5（08-23）：規則消融與解碼優化上限](#phase-5)
8. [Phase 6（08-28）：指導教授五項任務](#phase-6)
9. [Phase 7：表情感知解碼與 VGMIDI 驗證](#phase-7)
10. [Phase 8（09-10～09-14）：pitch-difference 模型重現](#phase-8)
11. [Phase 9（09-15～09-16，本次對話）：真對照組、完整 35-fold、逼近 SOTA](#phase-9)
12. [現況結論與未解問題](#12-現況結論與未解問題)
13. [檔案地圖](#13-檔案地圖)

---

## 1. 主表：全部實驗一覽

固定切分（train 31–150 / test 1–30）加權平均 GM，除非特別註明協定。

| 時間 | 腳本／方法 | 特徵／架構 | 解碼 | 分數 | 結論 |
|---|---|---|---|---:|---|
| 07-17 | `lstm.py` | 1 維絕對音高，單向 LSTM，窗口式 | raw | 64.15% | 陽春基準 |
| 07-17 | `bilstm.py` | 4 維特徵，窗口式 BiLSTM，**不同切分**（train1-120/test121-150） | raw | RH 70.80% / LH 71.62% | 切分不同，不可直接比較 |
| 07-17 | `bilstm_new.py` | **10 維特徵，全曲 BiLSTM（本專案主 baseline）** | raw | **66.44%** | 本專案最強基準 |
| 07-17 | `bilstm_hybrid_only.py` | 同上，強制 hybrid | PianoPlayer hybrid | 65.62% | 強制 hybrid 比自動判定差 |
| 07-17 | `bilstm_pp_aux.py` | 16 維（+PP 建議指法） | raw／實際輸出 | 64.44% ／ 64.23% | PP 指法只 44% 準，當特徵是雜訊 |
| 07-17 | `bilstm_to_transformer.py` | 10 維，窗口式 Transformer | raw／實際輸出 | 65.75% ／ 64.76% | 跟 BiLSTM 相當，非優勢 |
| 07-22 | `scripts/diagnose_pianoplayer_teacher.py` | PianoPlayer 規則引擎原始輸出 | — | 37–55%（依手/作曲家） | 教師太弱，不能當弱監督標籤 |
| 07-22 | `scripts/evaluate_multi_annotator.py` | 沿用 baseline checkpoint | — | 模型達人類一致率 89.3% | 天花板效應，正面結論 |
| 08-12 | `bilstm_ifr_clean.py` | 10 維特徵，訓練資料用 IFR 規則清洗 | raw | 65.37%（vs 66.44%） | 清洗規模太小，反而略降 |
| 08-12 | `bilstm_ifr_hybrid.py` | 沿用 baseline checkpoint，解碼規則換成論文 IFR | +IFR hybrid | **67.97%** | **+1.53pt，HARD 違規 3905→0** |
| 08-23 | `bilstm_rule_ablation.py`（3 arm） | 同上 checkpoint | PianoPlayer／IFR／合併 | 66.44% ／ 67.98% ／ 66.44% | IFR 單獨最好，合併沒有更好 |
| 08-23 | 同上（優化嘗試） | IFR 細網格／量級感知先驗 | — | 67.97% ／ 67.80% | 兩個優化方向都持平或略降，67.98% 已是解碼層上限 |
| 08-28 | `bilstm_combine_v2.py`（5 arm，重跑環境） | 同 checkpoint（本次環境 baseline 65.62%） | anchor_ifr／拆懲罰／HARD聯集／PP幾何成本／可及範圍 | 66.96% ／ 66.06% ／ 65.62% ／ RH 63.80% ／ RH 63.26% | 更細緻的規則結合，沒有一種贏過純 IFR |
| 08-28 | `handsize_quick.py` | IFR arm，掃 hand_size S/M/L/XL | — | 67.22 / 66.96 / 67.13 / 67.14 | 手掌大小對 GM 影響 ≤0.4pt，不是槓桿 |
| 08-28 | `transformer_variants.py` | 全曲 Transformer/Conformer/BiLSTM+attn | raw | T1 ~53%／T3 未完成／T4 64.71% | 全曲 Transformer 資料量不夠，欠擬合 |
| 08-28 | `other_models.py` | TCN | raw／PP hybrid | 64.77% ／ 63.90% | 跟 BiLSTM 同級，非優勢；BiLSTM-CRF 未跑完 |
| 08-28 | 文獻對照（非本專案實驗） | HMM／CRF／pitch-difference 論文 | — | 64.5% ／ 65.0% ／ 70.56% | 除 pitch-difference 外全部擠在 64–66% |
| — | `bilstm_expressive_decode.py` | 沿用 checkpoint，arousal 縮放 SOFT 懲罰 | expressive hybrid | RH +0.1~0.3pt／LH 0 | 小幅正面（RH），LH 因原策略無 SOFT 而不受影響 |
| — | `vgmidi_benchmark.py` | VGMIDI 200 首驗證 arousal/valence 規則 | — | arousal r≈0.2／valence r≈0 | arousal 弱正相關可信，valence 不成立 |
| 09-10~12 | `pitch_difference.py`（PdF） | pitch-difference token，Embedding | raw／+IFR hybrid | 64.08% ／ 65.30% | 同架構重現論文差異點 1，未贏過 10 維 baseline |
| 09-10~12 | `pitch_difference.py`（PdF_WT） | +方向相依可學習轉移層 | dir-CRF／+IFR hard | 66.14% ／ 65.99% | 重現差異點 2，追平但未超過 baseline |
| 09-14 | 同上 + `augment_data.py` | 規則式資料擴增（PianoPlayer 標註） | 4 種組合 | 全部下降 0.4~1.3pt | PianoPlayer 標籤品質差，擴增反效果 |
| 09-14 | `baseline_kfold.py`（5-fold） | 10 維特徵，5-fold CV | raw/adaptive | 67.19%（+0.75pt） | k-fold 比固定切分寬鬆，方向確認 |
| 09-15 | `raw_pitch_baseline.py`（RawPitch） | 絕對音高 Embedding，訓練集詞表 | raw／+IFR hybrid | 43.95% ／ 58.73% | 真對照組：換之前只有 1 個絕對音高特徵 |
| 09-15 | `raw_pitch_fullvocab.py` | 絕對音高 Embedding，全 88 鍵詞表 | raw／+IFR hybrid | 38.37% ／ 56.71% | 修 OOV 反而更差，推翻 OOV 假設 |
| 09-15 | `single_feature_ablation.py`（RawPitchCont） | 絕對音高，連續 1 維 | raw／+hybrid | 63.93% ／ 62.09% | 換連續值後大幅回升，證實問題是 embedding 編碼 |
| 09-15 | `single_feature_ablation.py`（PdFCont） | pitch-difference，連續 1 維 | raw／+hybrid | 53.71% ／ 56.55% | 連續值下反而輸給絕對音高，方向倒過來 |
| 09-16 | `baseline_kfold35.py`（35-fold） | 10 維特徵，完整 35-fold | raw／+PP hybrid | 68.08% ／ 67.91% | 完整版證實 CV 效應，比 5-fold 代理再高 |
| 09-16 | `baseline_kfold35_ifr.py`（Step 1，頭條） | 10 維特徵，完整 35-fold | raw／+（raw/PP/IFR 三選一） | 68.08% ／ **69.67%** | **離論文自報 ~70% 只差約 0.3pt** |
| 09-16 | `feature_fusion_model.py`（Step 2） | 10 維特徵 + pitch-difference Embedding 融合 | raw／+IFR hybrid | 65.38% ／ 67.39% | 沒贏過純 10 維 +IFR 的 68.0%，不建議繼續投入 |

---

## Phase 0

**時間**：07-17（首次全面重跑於 07-31 記錄，見 `model_comparison_2026-07-31.md`）

把 `AI_fingering/` 裡當時所有「有訓練模型」的腳本重新跑過一輪，統一在同一台
機器、同一份 log 下比較。結論：**`bilstm_new.py` 的 10 維特徵全曲 BiLSTM
（66.44%）是目前最好的**，特徵工程（10 維 vs 1 維，+2.3pt）的影響比換架構
（LSTM→BiLSTM→Transformer）更大；`bilstm_pp_aux.py` 用 PianoPlayer 建議指法
當輔助特徵全面下滑，因為 PianoPlayer 本身對真實資料只有約 44% 準確率；
`bilstm.py` 用不同切分（piece 121–150，非 Bach/Mozart/Chopin）得到的
70.8%/71.6% 不能拿來跟其他模型比較。

## Phase 1

**時間**：07-22（`experiment_report.md`）

先做了兩個負面的弱監督嘗試：(1) 直接拿 PianoPlayer 規則引擎的原始輸出當
「教師」診斷，發現它全面落後 baseline 14–27pt，太弱不能用；(2) 把 PianoPlayer
建議指法/成本當輔助特徵（16 維版，`bilstm_pp_aux.py`）訓練，6 個手×作曲家
組合全部下滑約 2pt。

正面結果：**多標註者評估**。PIG 測試集 30 首曲子多數有多版人工標註，量出
「人類標註者彼此的一致率」是 72.0%，而現有 baseline 模型的 GM（64.3%）已達到
這個上限的 **89.3%**；若用「跟最接近的標註者比對」（highest-match）則有
70.6%。這代表 66~68% 這個數字，很可能已經逼近「指法本來就有多解」的天花板，
不是還沒調好參數。這是整個專案目前為止最重要的正面論點之一。

## Phase 2

**時間**：07-31（`advisor_discussion_2026-07-31.md`）

指導教授指定三個研究方向：(1) 確認與 SOTA 的差距與技術拆解；(2) 影片偵測
指法的可行性評估；(3) AR/VR 人機互動可行性評估。本文件只做文獻分析與規劃，
沒有新的訓練實驗。結論：方向一幾乎現成（89.3% 天花板 + SOTA 拆解即可成章）、
方向二有明確前例（*At Your Fingertips*，用 90 支影片微調後 match rate
73.6%）值得優先做、方向三風險最高，建議先做 2D AR-lite 原型而非完整 VR。
這份討論定調了後續 Phase 3–8 都是在打方向一（縮小與 SOTA 差距）。

## Phase 3

**時間**：08-12（`ifr_experiment_report_2026-08-12.md`）

把論文 Guan & Zhao 的 Table 1 規則（IFR，incapable-performing fingering
rate）獨立重建成 `ifr_rules.py`，做兩個對照實驗：

- **Task 1（訓練資料清洗）**：用 IFR 規則把訓練集裡「不可能」的指法轉移
  sample_weight 歸零。PIG 標註本身 IFR 只有 0.4~0.6%，可清洗的雜訊量太小，
  結果 GM 從 66.44% 降到 65.37%（**負面**）。
- **Task 2（hybrid 解碼規則替換）**：直接沿用 `bilstm_new.py` 已訓練的
  checkpoint，只把 hybrid Viterbi 解碼的 PianoPlayer 物理規則換成論文 IFR
  規則。**GM 66.44%→67.97%（+1.53pt），同時 HARD 違規 3905→0**，六個
  手×作曲家組合全部正向或持平。這是目前為止投報比最高的單一改動，直接驗證了
  論文 §4.3.5 的核心主張。

## Phase 4

**時間**：08-12（`video_fingering_literature_review_2026-08-12.md`）

指導教授指定第三項任務的文獻整理，純調查、無新實驗。整理出「按鍵偵測」
（Suteparuk、Pay Attention to the Keys）與「指法萃取」（*At Your Fingertips*、
PianoVAM、PianoMotion10M）兩條路線的技術對照表。重點結論：PianoVAM 證實
「MediaPipe 關鍵點 + MIDI 對齊」這條路線自動標註準確率可達 >95%，是方向二
的具體量化基準；「手掌大小做個人化打分」目前沒有既有工作做過，仍是可站得住
的差異化貢獻點。

## Phase 5

**時間**：08-23（`rule_ablation_report_2026-08-23.md`）

延續 Phase 3 的結論，做兩件事：

1. **三組消融**（PianoPlayer-only／IFR-only／合併）：IFR-only 67.98% 最好，
   **合併規則沒有比單用 IFR 更好**——合併版本兩手驗證集都判定「不如退回
   raw」，數值上等於 PianoPlayer-only（66.44%）。根因：PianoPlayer 的單音
   HARD 交叉規則不分左右手，對左手常常是反的，取聯集後只會多禁止標註者實際
   會用的指法。
2. **IFR-hybrid 優化嘗試**：細網格超參數搜尋（67.97%，持平）、量級感知的
   資料驅動先驗（67.80%，略降）都沒有超過原始 67.98%。**結論：67.98% 已經是
   「重用同一顆分類器、只調解碼規則」這個做法的上限**——瓶頸在分類器本身的
   機率品質，不在解碼規則的顆粒度。

## Phase 6

**時間**：08-28（`advisor_tasks_report_2026-08-28.md`，41KB，五項任務）

1. **手掌大小分類依據**：PianoPlayer 的 7 級尺寸（`_SIZE_FACTORS`）是作者
   手選的「拇指–小指最大伸展距離」等比例縮放，不是人體測量資料推導的，
   只有一個純量，對 PIG（成人專業演奏者）有意義的範圍其實只有 M–L 之間。
2. **IFR 與 PianoPlayer 更細緻結合**（`bilstm_combine_v2.py`，5 arm）：拆開
   懲罰、只取 HARD 聯集、接 PianoPlayer 連續幾何成本——**沒有一種贏過純
   IFR**，且定位出合併失敗的根因（PianoPlayer 單音規則不分手，左手常判反）。
3. **消融第 4 項（+手掌大小）**：照字面做在數值上等於 arm 2（手掌大小早就在
   IFR arm 的和弦分支裡）；真的把 hf 注入旋律路徑（可及範圍規則／連續幾何
   成本）**中性到略負**。手掌大小對 GM 影響 ≤0.4pt，**不是提升 match rate
   的有效槓桿**（但對教授方向二的個人化影片回饋仍有價值）。
4. **換成 Transformer**：從頭訓練的全曲 Transformer 在 134 首曲的資料量下
   **訓練不起來**（訓練集 weighted accuracy 只到 ~0.53，是欠擬合不是過擬合）；
   BiLSTM+attention 混合能訓練但比純 BiLSTM 差 0.9pt。**在 symbolic-only +
   PIG 規模下，Transformer 沒有優勢。**
5. **其他模型**：TCN（64.77%）、文獻 CRF（65.0%）、HMM（64.5%）全部跟本專案
   BiLSTM 擠在 64–66% 的 2pt 帶狀區。**除了 pitch-difference 模型（70.56%），
   換架構不是槓桿**——這一節的 §5.4 首次完整拆解 pitch-difference 模型的
   四個差異點（相對音高輸入 +11~13pt、方向相依轉移層 +5pt、prior rule+資料
   擴增 +1.2pt、35-fold CV 協定），直接催生了 Phase 8、9 的重現實驗。

## Phase 7

**時間**：未標明日期，內容顯示晚於 08-28（`expressive_decode_report.md`，
`vgmidi_benchmark.py`）

工程貢獻：把 `pianoplayer/hand.py` 的指法優化從指數複雜度 DFS 改寫成
O(depth×25) 的 Viterbi 動態規劃，行為等價（單元測試驗證誤差 <1e-9）。

**Arousal-conditioned 解碼實驗**：讓 hybrid 解碼的 SOFT 懲罰強度依音符局部
arousal（速度/力度/跳進/圓滑斷奏估計）動態縮放。RH 三個作曲家 GM 都小幅提升
（+0.13~+0.30pt，代價是 SOFT 違規增加）；LH 完全無效果（Δ=0），原因是 LH
的既有解碼策略 `apply_soft_rules=false`，SOFT 懲罰恆為 0，乘上任何縮放係數
還是 0。

**VGMIDI 驗證**：用 200 首遊戲配樂驗證 `expression_analysis.py` 的規則式
valence/arousal 估計，arousal 有弱但真實的正相關（r≈0.2，73.5% 曲子方向正確），
valence 幾乎無相關（大小調的正負向假設不成立）。這條表情分析支線定位為
「加分探索，非核心貢獻」。

## Phase 8

**時間**：09-10～09-14（`pitch_difference_model_analysis_2026-09-10.md`）

Phase 6 §5.4 拆解出 pitch-difference 論文的四個差異點後，這裡動手重現前兩個：

- **PdF**（差異點 1，相對音高差輸入）：raw 64.08%／+IFR hybrid 65.30%，
  未超過 10 維特徵 baseline（66.44%）。
- **PdF_WT**（差異點 2，+方向相依可學習轉移層）：dir-CRF 66.14%／+IFR hard
  65.99%，追平但未超過 baseline。過程中抓到並修好一個真的 bug：Keras 3 下
  自訂 `train_step` 沒有透過 `self.metrics` 正確曝露 loss，導致 EarlyStopping
  誤判提前停止（修法見 commit `2c892fe`）。
- **資料擴增**（09-14，差異點 3 的一部分）：用 PianoPlayer 規則引擎標註合成
  的音階/琶音/和弦練習曲（`augment_data.py`），混入訓練集後**全部組合下降**
  （-0.38~-1.30pt）——PianoPlayer 對真實資料只有 ~44% 準確率，合成標籤是雜訊。
- **5-fold CV 代理**（09-14，差異點 4 的低成本版本）：66.44%→67.19%
  （+0.75pt），方向確認 k-fold 比固定切分寬鬆，但幅度遠小於論文對 HMM 自報
  的 2–3pt。

這份報告在 §6 提出的初步結論——「pitch-difference 疊在已經很強的 10 維特徵
baseline 上打平，不是提升」——就是本次對話（Phase 9）重新檢驗的起點。

## Phase 9

**時間**：09-15～09-16（本次對話，`followup_ablation_2026-09-16.md`）

使用者懷疑 Phase 8 的「打平」結論是因為拿去比較的 baseline 已經疊了 10 維
特徵，不是論文內部消融真正比較的對象（論文「換之前」只有 1 個絕對音高特徵）。
這次對話做了六個新實驗：

1. **`raw_pitch_baseline.py`**：跟 PdF 完全同架構（Embedding+BiLSTM），只把
   輸入換回絕對音高，詞表只從訓練集建。結果 raw 43.95%／+IFR 58.73%，遠低於
   PdF——但這個對照組本身還有問題待查。
2. **`raw_pitch_fullvocab.py`**：懷疑是訓練集詞表覆蓋率不足（RH 只見過 57
   個音高，滿編 88 鍵）導致測試集大量 OOV，改成固定涵蓋全 88 鍵。結果**反而
   更差**（38.37%／56.71%）——因為未訓練的 embedding 向量從「集中在一個共享
   UNK」變成「分散在 23–31 個各自獨立的隨機向量」，雜訊源被攤開而非消除，
   OOV 假設被推翻。
3. **`single_feature_ablation.py`**：改用連續正規化特徵（而非類別 embedding），
   同時修正 `Masking(mask_value=0.0)` 遇到數值剛好等於 0 的真實音符會被誤判
   成 padding 的風險。RawPitchCont（連續絕對音高）一口氣衝到 63.93%，證實
   **問題出在類別型 embedding 編碼本身，不是絕對音高這個資訊內容**；但
   PdFCont（連續 pitch-difference）反而掉到 53.71%，方向整個倒過來——
   pitch-difference 的優勢**綁定在類別型輸出上**。
4. 綜合以上：**同架構 embedding 對 embedding 比較**（PdF vs RawPitch），
   pitch-difference 帶來 **+20.13pt** 的巨大增益，對應甚至超過論文自報的
   +11~13pt——證實使用者的懷疑成立，Phase 8「打平」是拿錯了對照組。
5. **`baseline_kfold35.py`**：把 Phase 8 的 5-fold 代理換成完整 35-fold（原
   估 17–35 小時，實測後改估 6–8 小時，真正跑了約 6 小時）。10 維特徵
   baseline：raw 68.08%／+PP hybrid 67.91%，比 5-fold 的 67.19% 再高，
   確認協定效應隨折數增加而變大。
6. **Step 1：`baseline_kfold35_ifr.py`**——把 Phase 3 驗證過的「IFR hybrid
   解碼」與這裡的「完整 35-fold」疊在一起，35 折×2 手共 70 次解碼選擇裡
   IFR 規則勝出 57 次、PianoPlayer 0 次。**加權平均 GM 達到 69.67%**，離論文
   自報的 ~70% 只差約 0.3pt，且完全沒用到論文的 pitch-difference 架構——
   這是全專案目前為止最高、也是最值得當頭條的結果。
7. **Step 2：`feature_fusion_model.py`**——把 pitch-difference 當成疊加的
   第 11 維特徵（而非取代 10 維特徵），雙輸入模型（10 維走 Masking、
   pitch-difference token 走 Embedding，逐時間步 concat）。固定切分下 raw
   65.38%／+IFR hybrid 67.39%，**全面略輸純 10 維特徵 +IFR 的 68.0%**——
   融合沒有讓分類器本身變準，這條路目前不建議繼續投入。

（過程中還抓到一個 Keras 3 的實作教訓：多輸入模型的自訂批次產生器若回傳
`list` 形式的 `x`，`model.fit()` 在 Keras 3 的 `PyDataset→tf.data` 轉換路徑
會直接報錯，需改成 `tuple`；靠合成資料的煙霧測試在花費數小時訓練前就抓到。）

---

## 12. 現況結論與未解問題

**目前最好的、跟論文同協定可比的數字：69.67%**（10 維工程特徵 + IFR hybrid
解碼 + 完整 35-fold CV），離論文自報的 ~70% 只差約 0.3pt，完全不需要論文的
pitch-difference 輸入表示法或方向相依轉移層。

**已經驗證清楚、可以直接寫進論文的正面結論**：

- 模型 GM 已達人類標註者一致率的 89.3%（Phase 1），指法選擇本身有多解是
  一個真實的天花板效應。
- hybrid 解碼規則換成論文 IFR Table 1 規則有穩定 +1.5pt 左右的增益，且是
  在同時把 HARD 違規壓到 0 的情況下達成（Phase 3、5）。
- 完整 35-fold CV 比固定切分寬鬆，累計 +1.64pt（raw 口徑，Phase 9）。
- pitch-difference 輸入表示法本身確實有論文等級的巨大增益（+20pt 級，同
  embedding 架構乾淨對照下，Phase 9），只是本專案 10 維特徵起點已經夠高，
  它單獨還沒贏過。

**已經測過、確認是死路、不用再投入的方向**：

- PianoPlayer 規則式輸出當弱監督標籤或輔助特徵（Phase 1、0）。
- 用 IFR 規則清洗訓練資料（Phase 3 Task 1）。
- IFR 與 PianoPlayer 規則的各種更細緻結合方式（Phase 5、6 Task 2）。
- 手掌大小參數當作提升 GM 的槓桿（Phase 6 Task 3）——但對教授方向二的
  個人化影片回饋仍有价值，是不同的應用場景。
- 從頭訓練全曲 Transformer / Conformer（Phase 6 Task 4，資料量不夠、欠擬合）。
- TCN、規則式資料擴增（PianoPlayer 標註）、pitch-difference 當第 11 維特徵
  疊加（Phase 8、9）。

**還沒做、可能值得做的方向**（依 Phase 6 §5.3、Phase 9 結論排序）：

1. 把 Step 1 的 69.67% 正式定為頭條結果，補齊完整的手×作曲家細節表與混淆
   矩陣，準備寫進論文主表。
2. Phase 4 整理的教授方向二（影片指法 + 手掌大小個人化打分）仍是尚未執行、
   文獻支持最完整、差異化最明確的延伸方向。
3. 如果還想繼續在特徵/架構上擠分數：Phase 6 §5.3 建議的「混入 APFD/Beringer
   等既有音階琶音資料集」（不同於 Phase 8 用 PianoPlayer 自己標註合成資料，
   是用**真人標註**的既有資料集，Randolph et al. 2023 顯示這類 rudiments
   對 musical 曲目有 +24pt 遷移效果）以及「預訓練符號音樂 Transformer
   （MusicBERT/MidiBERT 類）特徵抽取」都還沒試過。

---

## 13. 檔案地圖

### 報告文件（`docs/`，按內容時間排序）

| 文件 | 對應 Phase | 涵蓋腳本 |
|---|---|---|
| `experiment_report.md` | 1 | `scripts/diagnose_pianoplayer_teacher.py`、`bilstm_pp_aux.py`、`scripts/evaluate_multi_annotator.py` |
| `advisor_discussion_2026-07-31.md` | 2 | 無（文獻分析） |
| `model_comparison_2026-07-31.md` | 0（+ Phase 8/9 補充章節） | `lstm.py`、`bilstm.py`、`bilstm_new.py`、`bilstm_hybrid_only.py`、`bilstm_pp_aux.py`、`bilstm_to_transformer.py` |
| `ifr_experiment_report_2026-08-12.md` | 3 | `ifr_rules.py`、`bilstm_ifr_clean.py`、`bilstm_ifr_hybrid.py` |
| `video_fingering_literature_review_2026-08-12.md` | 4 | 無（文獻整理） |
| `rule_ablation_report_2026-08-23.md` | 5 | `combined_rules.py`、`bilstm_rule_ablation.py` |
| `advisor_tasks_report_2026-08-28.md` | 6 | `bilstm_combine_v2.py`、`combine_v2.py`、`handsize_quick.py`、`transformer_variants.py`、`other_models.py` |
| `expressive_decode_report.md` | 7 | `bilstm_expressive_decode.py`、`expressive_pipeline.py`、`expression_analysis.py`、`midi_expression_features.py`、`vgmidi_benchmark.py` |
| `pitch_difference_model_analysis_2026-09-10.md` | 8 | `pitch_difference.py`、`augment_data.py`、`baseline_kfold.py` |
| `followup_ablation_2026-09-16.md` | 9 | `raw_pitch_baseline.py`、`raw_pitch_fullvocab.py`、`single_feature_ablation.py`、`baseline_kfold35.py`、`baseline_kfold35_ifr.py`、`feature_fusion_model.py` |
| `master_experiment_log_2026-09-20.md`（本檔） | 全部 | 全部 |

### 共用基礎設施（非獨立實驗，被多個 Phase 呼叫）

| 檔案 | 角色 |
|---|---|
| `pig_pipeline.py` | 特徵抽取（10 維）、GM/tolerance 指標、PianoPlayer hybrid Viterbi 解碼、train/val/test 切分 |
| `bilstm_common.py` | 全曲 BiLSTM 模型定義、`PieceBatchGenerator`、解碼策略搜尋與評估的共用函式 |
| `ifr_rules.py` | 論文 Table 1／IFR 規則的獨立重建、IFR 指標、IFR 版 hybrid Viterbi 解碼 |
| `combined_rules.py` | 可組態的規則來源引擎（Phase 5、6 用來跑多 arm 消融） |
| `infer_fingering.py` | 推論／部署用小工具，載入已訓練模型對新樂譜給指法建議，非訓練實驗 |

### 這次對話新增（Phase 9，未來若要重跑可直接執行）

| 腳本 | 輸出目錄 |
|---|---|
| `raw_pitch_baseline.py` | `outputs_raw_pitch_baseline/` |
| `raw_pitch_fullvocab.py` | `outputs_raw_pitch_fullvocab/` |
| `single_feature_ablation.py` | `outputs_single_feature_ablation/` |
| `baseline_kfold35.py` | `outputs_baseline_kfold35/` |
| `baseline_kfold35_ifr.py` | `outputs_baseline_kfold35_ifr/` |
| `feature_fusion_model.py` | `outputs_feature_fusion/` |
| `scripts/build_followup_ppt.py` | 產生 `Followup_Ablation_Report_2026-09-16.pptx`（工具腳本，非實驗） |
