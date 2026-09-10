# 指導教授討論紀錄：三個研究方向初步分析（2026-07-31）

## 背景

目前主力研究 `AI_fingering/` 中的 BiLSTM 指法預測模型，準確度落在 66~68%，未能突破目前查到最高的 SOTA（*Estimation of playable piano fingering by pitch-difference fingering match model*，Mgen 70.56%）。曾嘗試將 PianoPlayer 的物理限制整合進 BiLSTM（結果無提升，見 `AI_fingering/experiment_report.md`），也嘗試加入樂譜情緒分析（`AI_fingering/expression_analysis.py`），但卡在缺乏客觀衡量標準。

與指導教授討論後，教授指定三個研究方向：

1. 確認目前 BiLSTM 研究與 SOTA 之間的差距，SOTA 用了什麼技術達到高準確度。
2. 評估結合影片偵測的可行性（俯拍鍵盤影片 → 偵測 88 鍵、彈奏者按了哪些鍵及對應指法 → 統整後由 BiLSTM 給出建議指法，並考慮演奏者手掌大小 → 輸出建議指法 + 打分）。
3. 評估結合 AR/VR 進行人機互動的可行性（即時虛擬手引導 + 演奏後影片回饋分析）。

以下為針對三個方向的初步分析與建議。

---

## 方向一：與 SOTA 的差距

### 現有的最強論點：多標註者一致性天花板

`AI_fingering/experiment_report.md`（2026-07-22）的多標註者評估顯示，baseline BiLSTM 的 GM 已達到人類標註者彼此一致率的 **89.3%**（模型 64.3% vs 人類一致率 72.0%），若用「跟最接近的標註者比對」則有 70.6%。這代表目前 66~68% 的數字，很可能不是「調參調不出來」，而是已經逼近這個任務本身「指法本來就有多解」的天花板。

### SOTA 論文的技術拆解

Guan & Zhao, *Estimation of playable piano fingering by pitch-difference fingering match model*（EURASIP Journal on Audio, Speech, and Music Processing, 2022 / arXiv:2108.09058）的關鍵技巧：

1. 把音符表示從**絕對音高**換成 **pitch-difference（相對音高差）序列**去做匹配，而非傳統直接用原始音高。
2. 把 **prior finger-transfer knowledge**（可彈性/手指跨度的先驗規則）直接注入匹配模型，確保輸出的指法是可彈的。
3. 提出新指標 **IFR（incapable-performing fingering rate）**衡量指法的可彈性。

值得注意的是，論文自己報告的進步幅度並不誇張：對 third-order HMM baseline 只贏約 **3pt（Mgen）/ 1.6pt（highest match rate）**。也就是說，連論文宣稱的 SOTA 提升都是「小步」，靠的是特徵表示法（相對音高）+ 規則先驗的組合，而非模型容量的碾壓。

### 跨論文比較需注意可比性

不同論文的 PIG train/test split、Mgen 計算方式（micro 或 macro 平均）、比對對象（單一標註者或多標註者取最佳）都不完全相同，跨論文比較數字時要留意這點。

另外查到 Ramoneda et al. 的 ArGNN（graph neural network + autoregressive decoder）只用 PIG 訓練時 match rate 約 64%，混入額外資料集（APFD）微調後才到 66.8%——比 pitch-difference 論文的 70.56% 還低。這說明「SOTA 排行榜」本身是散在 60~70% 之間、隨評測設定浮動，並沒有一條乾淨的技術階梯，進一步支持天花板效應的敘事。

### 建議下一步

成本較低、方向明確的實驗：在現有 `bilstm_common.py` pipeline 上做針對性小實驗——

- 加入一組 pitch-difference（相對音高）特徵。
- 在既有的 hybrid Viterbi 解碼中顯式加入可彈性約束（prior finger-transfer knowledge）。

直接驗證 SOTA 論文宣稱有效的兩個具體假說是否也對自己的資料/模型有效，而不是重做一次大實驗。

### 論文寫作建議

主論點放在「多標註者一致性 89.3% 天花板」，SOTA 差異分析當作補充/侷限性討論的章節。

---

## 方向二：結合影片偵測的可行性

### 已有直接前例，驗證可行性

Moryossef et al., *At Your Fingertips: Extracting Piano Fingering Instructions from Videos*（arXiv:2303.03745）做的正是類似的事：

- 因為彈鋼琴影片中手肘通常不入鏡，標準全身 pose estimation（如 OpenPose）失效，改用**兩階段手部偵測**。
- 用 **GAN 做跨場域微調**（適應真實教學影片畫質/角度的落差）。
- key/finger 對應的 **F1 達 97%**，從 90 支影片萃取出 **15 萬個音符**，是目前最大的鋼琴指法影片資料集。
- 用這批影片資料微調指法預測模型後，match rate 提升到約 **73.6%**，超過純樂譜（symbolic-only）SOTA。

這證實了教授的方向是有literature支持的：影片資料不只是介面噱頭，確實能補上樂譜看不到的資訊。

### 技術建議

**鍵位偵測 vs 手指辨識，難度不對稱**：手指辨識不需要自己重新發明——MediaPipe Hands 這類現成工具本身就給每隻手 21 個關鍵點，且已標好是哪根手指，1~5 指的辨識幾乎是現成的。真正麻煩的是「哪個鍵真的被按下」——純視覺（尤其正上方俯拍，手指會互相遮擋）很難可靠判斷「按下」還是「懸空經過」。

**建議**：用 MIDI 鍵盤或音訊 onset 當作按鍵事件的 ground truth，影片只負責提供「是哪根手指按的」，不要指望純視覺判斷按鍵時機——這也是 *At Your Fingertips* 論文的做法（影像對齊到實際彈奏的音符）。

**手掌大小特徵的整合方式，建議避開已踩過的坑**：`bilstm_pp_aux.py` 曾把 PianoPlayer 的建議指法當輔助特徵餵進 BiLSTM，結果全面下滑（見 `experiment_report.md` Phase D），原因是 PianoPlayer 自己的指法準確率只有 ~44%，雜訊大於幫助。

手掌大小的用法建議不同：不要把它當 BiLSTM 的輸入特徵去學「大概念」，而是當作**解碼後的物理過濾層**——BiLSTM 先給出候選指法（學到的是「一般人怎麼彈才順」），再用手掌大小（可從偵測到的手部關鍵點量測跨度）去檢查/重排這些候選是否超出這個人手的實際可及範圍。這正是 `pianoplayer` 本身規則式引擎擅長的事：BiLSTM 管「像不像人彈的」，物理層管「這個人彈不彈得到」，兩者分工而不是混進同一個特徵向量。

### 輸出/打分機制建議

1. **音符級**：不要只比對 BiLSTM 的 top-1 建議，用既有的 highest-match 概念——比對彈奏者的指法跟模型 top-k / Viterbi n-best 候選集的距離，「合理的另一種指法」不該被當成錯誤重罰。
2. **樂句級舒適度分數**：用 pianoplayer 的成本函數（跨度、移動量），拿彈奏者手掌大小去算「他這樣彈 vs 建議指法」的相對負擔差，這比單一準確率百分比對學習者更有actionable的意義。
3. **總結**：整體符合率 + 列出最耗費/最偏離的前 N 個音符位置，而不是丟一個籠統分數。

### 範疇提醒

88 鍵校正 + 手指辨識 + 時間同步整套做穩，本身就是不小的 CV/HCI 子專案；建議 MVP 先固定機位、每次 session 做一次鍵盤校正、按鍵事件一定要靠 MIDI/音訊，別硬幹純視覺。

---

## 方向三：結合 AR/VR 的可行性

### 兩塊工作的關係

方向三拆成兩塊：即時虛擬手引導（VR/AR 顯示）+ 演奏後影片回饋分析。值得點破的是：**「彈完後回傳影片分析回饋」這塊，backend 其實就是方向二的同一套 pipeline**（影片→偵測指法→跟 BiLSTM 建議比對→打分）。也就是說，方向二做完，方向三的回饋迴路幾乎是白撿的；方向三真正全新的工程量是「即時虛擬手引導」的 render 端，這是 XR/遊戲引擎（Unity + 手部追蹤，如 Quest/Leap Motion，或 webcam-based AR overlay）的技能樹，跟目前的 ML pipeline 是不同的活。

### 差異化定位

市面上已經有商用的 AR/VR 鋼琴教學產品，這個產品形態本身不是全新的。論文能站得住的差異化，會是「虛擬手教的指法是根據這個人手掌大小、由自己的 BiLSTM + pianoplayer 動態算出來的個人化建議」，而不是市售 app 常見的固定預錄指法——這是可以明確跟教授 pitch 的貢獻點。

### 風險與範疇建議

考量已投入很久的時間、論文有時程壓力，這是三個方向裡風險/成本最高的一個（可能需要目前工具箱之外的 XR 開發技能）。原本設想的「先做幾首簡單短曲當測試」方向是對的，建議再收斂一步：**先做一個 2D 螢幕上的 AR-lite 提示原型（哪個鍵該按哪根手指亮起來）驗證概念就好，不一定要上到完整 VR 頭盔開發**，把完整 VR 實作列為 future work。

這件事值得直接回去問教授：這個方向他期待的是「完整實作」還是「可行性研究/原型」，因為這會決定值不值得在論文時程內投入 XR 開發。

---

## 三個方向的排序建議

1. **方向一**：幾乎是現成的——已有 89.3% 天花板這個實驗結果，補上文獻對照即可成章。
2. **方向二**：有明確前例驗證可行性、且能重用 pianoplayer 的物理模型，是最值得優先往下做的延伸。
3. **方向三**：先以可行性分析/小原型交差，別在時程內硬上完整 VR 開發。

---

## Sources

- [Estimation of playable piano fingering by pitch-difference fingering match model (arXiv)](https://arxiv.org/abs/2108.09058)
- [Estimation of playable piano fingering by pitch-difference fingering match model (EURASIP Journal)](https://link.springer.com/article/10.1186/s13636-022-00237-8)
- [At Your Fingertips: Extracting Piano Fingering Instructions from Videos (arXiv)](https://arxiv.org/abs/2303.03745)
- [Automatic Piano Fingering from Partially Annotated Scores using Autoregressive Neural Networks (Ramoneda et al.)](https://eita-nakamura.github.io/articles/Ramoneda_PianoFingeringFromPartiallyAnnotatedScores_2022.pdf)
