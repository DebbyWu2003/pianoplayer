# 相關研究調查報告：本專案的系統功能是否已有人做過（2026-10-29）

## 0. 結論摘要

1. **系統的每個單一模組都有前人研究**：從樂譜預測指法（PIG／HMM／BiLSTM／RL）、
   從影片偵測指法（At Your Fingertips、PianoVAM）、用難度分級排課程（Ramoneda 等人）
   都已經是成熟的研究題目。單獨拿出任何一個模組，都**不能**主張是新的。
2. **把整個流程串起來的研究很少**，流程是：「AI 為任意曲子產生建議指法 → 學習者照著練 →
   用一般攝影機＋MIDI 偵測實際指法 → 跟建議指法比對 → 依符合率判斷過關、解鎖下一首
   （依難度排序）」。這次找到 4 篇性質接近的論文，加上 1 個商業產品，但**沒有一篇是同一套
   設計**（詳見 §4 比較表）。
3. **最需要在論文裡正面比較的三篇**：
   - **Li 2026（Scientific Reports）**：用音訊＋影片同時做「指法校正」跟「表情度評估」。
     和我們未來的「指法＋聲音」方向最像。
   - **Wang 2025（Informatica）**：攝影機偵測指法，即時回饋。
   - **Dang & Wang 2026（Web-enabled AI piano fingering optimization）**：MIDI＋3D 手指關節追蹤，
     給即時指法建議，並調整難度。
4. **可以主張的新穎點**（強度由高到低）：
   - (a) 用「**模型為任意曲子產生的建議指法**」當比對基準，再加上**人體工學負擔差**
     （cost_diff／reach_diff），說明為什麼某個指法比較好。前人多半拿固定的專家標註當標準答案。
   - (b) **從影片自動估計手掌跨度**，再回饋給指法成本模型，讓建議個人化。
   - (c) **依指法符合率決定過關的循序課程**。
   - (d) **表情（arousal）條件化的指法解碼**：這次沒找到前例，但實驗效果很小（RH +0.1～0.3 pt），
     只能當附帶發現，不適合當主貢獻。
   - (e) **對公開資料集（PianoVAM 官方人工標註）做誠實的準確率驗證**。前面幾篇性質接近的論文
     都用自建資料、沒有公開，結果無法重現。
5. **調查的限制**：好幾篇關鍵論文在付費牆後面（Springer、ScienceDirect、Nature 全文擋下），
   只讀到摘要和圖說。每一筆讀到的程度寫在 §8 的「查證程度」欄。寫進論文以前，**最接近的
   3 篇一定要找全文核對**。

> **2026-10-29 補充（已深入查證）**：§7 的待查項目已經查完，結果寫在
> `related_work_deep_dive_2026-10-29.md`。有兩點**重要更正**：
> (1) 新找到 **Takegawa et al. 2011**（IPSJ 論文誌）。它在 2011 年就用攝影機＋MIDI＋指甲標記，
> 逐音檢查學習者有沒有照樂譜上的指法彈，也做了「用錯手指就不前進」的過關機制和對照實驗。
> 所以新穎點 (c) 降為「低～中」。
> (2) Li 2026 其實有一個生成器，會從演奏影音推論建議指法，不是只拿固定的專家標註比對；
> 下面 F3 的描述已經更正。另外，最接近的幾篇中國期刊論文有可信度問題，**不要直接比較它們的數字**。

---

## 1. 調查範圍與方法

- **目的**：回答「`AI_fingering/` 裡的系統功能，有沒有人做過」。拿來當論文的 related work，
  以及說明本研究的定位。
- **方法**：先把系統拆成 8 個功能模組（§2），每個模組各自搜尋相關研究，最後再找「整套系統」
  層級的類似研究和商業產品。
- **搜尋來源**：
  - arXiv、ISMIR／TISMIR、IEEE（ICASSP、WACV、VR）、Nature Scientific Reports、
    Informatica、Advanced Electromagnetics、PubMed、ResearchGate、廠商官網與科技媒體。
  - 中文部分查了華藝、臺灣博碩士論文系統。
- **沒有涵蓋的範圍**：
  - IEEE Xplore、ACM DL 的全文檢索（要登入）。
  - 中國知網（CNKI）。
  - 專利全文（只看到標題、摘要）。

---

## 2. 本專案的功能清單（調查的比對對象）

| # | 功能 | 主要檔案 |
|---|---|---|
| F1 | 從樂譜預測指法：BiLSTM＋PianoPlayer／IFR 規則的 hybrid Viterbi 解碼 | `bilstm_new.py`、`pig_pipeline.py`、`combine_v2.py`、`infer_fingering.py` |
| F2 | 從影片＋MIDI 偵測實際指法：MediaPipe Hands、鍵盤四角校正＋黑鍵自動修正、音訊↔MIDI 自動對時 | `video_hand_extractor.py`、`pianovam_finger_prototype.py`、`key_grid_refine.py`、`audio_midi_align.py` |
| F3 | 比對實際指法和建議指法：符合率、人體工學負擔差（cost/reach）、最偏離的轉移排行、快速反覆音風險旗標 | `pipeline.py`、`app.py` |
| F4 | 依手掌大小個人化：從影片量手掌跨度 → 指法成本裡的手掌係數 hf | `hand_span_estimator.py`、`handsize_quick.py` |
| F5 | 難度分級：用 150 首 PIG 曲子算難度分數並分層 | `piece_difficulty.py`、`piece_tiers.py` |
| F6 | 循序學習：練習譜（piano-roll／MusicXML／PDF）、過關判定、進度保存 | `piece_practice_view.py`、`transcribe_notes.py`、`learning_gate.py`、`learning_progress.py` |
| F7 | 表情感知指法解碼：依局部 arousal 調整 SOFT 規則權重 | `expressive_pipeline.py`、`bilstm_expressive_decode.py` |
| F8 | 樂譜表情建議：用規則估計每個小節的 valence/arousal，再用 VGMIDI 驗證 | `expression_analysis.py`、`midi_expression_features.py`、`vgmidi_benchmark.py` |

---

## 3. 逐項比對

### F1 從樂譜預測指法 —— 新穎度：低（成熟題目）

- **前人研究**：
  - **HMM 系列**：Yonebayashi et al. 2007（IJCAI）。
  - **統計學習與 PIG 資料集**：Nakamura, Saito & Yoshii 2020。PIG 本身就是本專案的訓練資料。
  - **pitch-difference 模型**：arXiv 2108.09058。專案文件 `pitch_difference_model_analysis_2026-09-10.md`
    已經拆解過它的機制。
  - **強化學習**：Ramoneda & Miron 2021。
  - **Checklist 模型**：arXiv 2209.05622。
  - **轉譜→分手→指法一條龍**：Penner & Hindle 2026。在 PIG 上，手部分離準確率 90.8%，
    手＋指法聯合準確率 56.6%。
  - **中文**：臺灣碩士論文《鋼琴指法譜自動產生系統》，用 N-Best 演算法，評估指標是「匹配率」和「流暢度」。
- **本專案的差異**：
  - 用 hybrid 解碼把學習模型和物理／IFR 規則合在一起。
  - 做了多標註者一致率天花板分析（GM 達到人類一致率的 89.3%）。
  - 這些屬於工程上的改良和分析上的貢獻，不是新題目。
- **論文寫法**：當作「系統的基礎元件，達到接近 SOTA 的水準」，不要當主要貢獻。

### F2 從影片偵測實際指法 —— 新穎度：低～中

- **前人研究**：
  - **Moryossef, Elazar & Goldberg 2023, "At Your Fingertips"**：影片＋MIDI，算出每個音是哪根手指的
    機率分布，跑了 90 支影片、產生 15 萬音的指法資料。目的是**建資料集**，不是回饋給學習者。
  - **Lee et al. 2019（WACV, Indiana）"Observing Pianist Accuracy and Form with Computer Vision"**：
    影像＋音訊雙流 CNN，偵測哪個鍵被按下、由哪根手指按。作者提到相鄰手指、拇指穿指時容易混淆，
    跟我們觀察到的錯誤類型一致。
  - **PianoVAM 2025（ISMIR）**：MediaPipe＋半自動演算法產生偽指法標籤，約 20% 模糊音符人工修正。
    本專案的驗證資料就是它。
  - **SKY-Piano 2026**：用動作捕捉取代 MediaPipe 的深度估計，產生偽指法標註。
  - **PiAnnotate 2026**：專家指法標註網頁工具，保留「規則標籤 vs 人工修正」的成對紀錄。
- **本專案的差異**：
  - **輸入門檻低**：消費級攝影機加四點校正，再自動修正黑鍵、自動對時音訊↔MIDI，
    不需要動作捕捉或特殊硬體。
  - **有誠實的驗證**：拿 PianoVAM 官方人工標註驗證，還找出「快速反覆音手指替換」這個失敗類別。
- **論文寫法**：方法本身是沿用（跟 At Your Fingertips、PianoVAM 同一條路線），
  貢獻是把它接進學習系統，並做了錯誤分析。

### F3 建議指法 vs 實際指法的比對回饋 —— 新穎度：中～高（核心）

這是決定「有沒有人做過」最關鍵的一項。找到的相近研究如下：

| 研究 | 拿什麼當「正確指法」 | 比對／回饋方式 |
|---|---|---|
| **Li 2026, Sci Rep**（南京曉莊學院） | 3 位專家標註（從圖說推斷） | GAN 同時做逐影格指法分類和表情度評估，逐影格指法準確率 89.7% |
| **Wang 2025, Informatica**（南京藝術學院） | 2 位鋼琴老師逐影格標註 | CNN＋GRU 做手指動作分類，「關鍵影格偵測」即時回饋，延遲 0.47 s |
| **Dong 2026, Advanced Electromagnetics**（哈爾濱學院） | 頁面上沒寫清楚 | HRNet 21 個關鍵點＋MIDI＋MFCC，指法準確率 96.2%，再產生個人化練習方案 |
| **Dang & Wang 2026**（Web-enabled AI piano fingering optimization） | 系統自己產生（GNN＋RL） | MIDI＋3D 手指關節追蹤，即時指法建議，搭配難度調整和觸覺回饋 |
| **ROLI AI Music Coach 2026**（商業產品） | 不公開 | 用 Airwave 紅外線手部追蹤（每手 27 個關節、90 fps）＋ROLI 鍵盤，語音回饋指法、時間、技巧 |
| Lin & Liu 2006 "Intelligent virtual piano tutor" | 自動產生 | 3D 虛擬鋼琴家示範指法，並做人體工學姿勢評估。沒有偵測學習者實際的手 |

- **本專案的差異**：
  1. **比對基準**：用模型為任意曲子產生、而且跟學習者下載的練習譜完全一致的建議指法。
     見 `learning_gate.py`：存好的 `reference_fingering.json`，再用 LCS 對齊。
     - Takegawa 2011：用樂譜上已經印好的指法。
     - Wang 2025：拿專家標註當答案。
     - Li 2026（深入查證後更正）：生成器從**這次演奏的影音**推論建議指法，不讀樂譜。
       所以練習前拿不到建議指法，而且建議和偵測混在同一個模型裡。
  2. **能解釋「為什麼」**：除了「對不對」，還用 PianoPlayer 的幾何成本算負擔差和手指移動距離，
     告訴學習者「你的指法比建議多移動 X cm」。前面的研究都只回報對錯或準確率。
  3. **硬體門檻**：手機或一般攝影機加 MIDI 鍵盤就能用。ROLI 要買 Airwave，
     Dang & Wang 要 3D 關節追蹤，NTHU VR 平台要 Leap Motion 加指尖壓力感測器。
  4. **可重現性**：驗證用公開資料集和官方人工標註，程式也完整。
     前面幾篇中國期刊論文都是自建資料、沒有公開，數字無法核對。
- **注意**：Li 2026 已經做「指法＋表情度」聯合評估，跟我們未來要加的聲音評分方向重疊，
  一定要讀全文，並在論文裡說明差異。目前的推斷是：它的表情度是跟專家參考範圍比較，
  例如 velocity profile 比較（Fig. 8），沒有連結到「指法造成的聲音後果」。

### F4 依手掌大小個人化 —— 新穎度：中

- **前人研究**：
  - **讓使用者手動選手掌大小（XXS～XXL）**：PianoPlayer 原作（Marco Musy）、Piano Vision 這類 app。
  - **人體工學基礎**：Parncutt 1997 的人體工學指法模型。
  - **手掌大小和鍵盤尺寸的生物力學**：Boyle 2013。
- **本專案的差異**：**從影片自動量手掌跨度**，再回饋給指法成本。這次沒找到相同的做法。
- **論文寫法**：可以當次要貢獻，但要附上量測誤差的驗證（`validate_hand_span.py`）。

### F5 難度分級 —— 新穎度：低

- **前人研究**：
  - **用指法特徵預測樂譜難度**：Ramoneda et al. 2022（ICASSP）。資料集是 Mikrokosmos-difficulty，
    147 首。
  - **CIPI 資料集**：Ramoneda et al. 2024（ESWA），用 Henle 的 9 級難度，結合指法和表情的預訓練表示。
  - **PSyllabus 資料集**：2025（IEEE TASLP），7,901 首、11 級，從**音訊**預測難度。
  - **在 piano reduction 裡控制難度**：Nakamura 2018。
- **本專案的差異**：沒有新方法。用途是給課程排序，驗證只用了經典曲目的大致共識
  （`validate_piece_difficulty.py`），比 CIPI 或 PSyllabus 這種有出版社標籤的驗證弱。
- **建議**：論文裡可以考慮引用或使用 CIPI 標籤做外部驗證。

### F6 循序學習與過關判定 —— 新穎度：中

- **前人研究**：
  - **動態調整練習內容和難度**：Dong 2026、Dang & Wang 2026 都有，但依據是「辨識結果＋學習者
    profile」或「confidence-based」。
  - **依專業程度高亮需要練習的片段**：Profy 2026（東京大學／Sony CSL），
    跟 21 位專家標出的片段相關 r = 0.61。
  - **練習鷹架**："Optimizing piano practice with a utility-based scaffold"（arXiv 2106.12937，未讀全文）。
  - **商業 app**：Simply Piano、Flowkey、Yousician 都是依「彈對音、節奏」過關，**不看指法**
    （Flowkey 還被評論指出缺少指法指導）。
- **本專案的差異**：以「**有沒有照建議指法彈**」當過關條件，這次沒找到相同的設計。
  但門檻 50% 目前沒有實證基礎（`learning_gate.py` 檔頭已經寫了），論文要誠實說明。

### F7 表情感知指法解碼 —— 新穎度：高（但效果小）

- **前人研究**：沒有找到「依情緒或激動程度調整指法生成」的計算模型。
  - 最接近的是 Liu & Xu 2015（Frontiers in Psychology）。它從心理學實驗發現指法、物理限制會跟
    情緒、力度互動，而且「不同指法策略可以反映演奏者對結構、情緒的詮釋」。可以當動機引用。
  - 表情演奏模型（VirtuosoNet、Basis Mixer、Flossmann & Widmer）都**不把指法當輸入或輸出**。
- **本專案的結果**：RH 測試集 GM +0.13～0.30 pt，SOFT 違規增加；LH 在現有解碼策略下天生不會有效果
  （`expressive_decode_report.md`）。
- **論文寫法**：「首次嘗試，初步結果方向一致但幅度很小」，放在討論或未來工作。

### F8 樂譜表情建議 —— 新穎度：低

- **前人研究**：
  - **規則式表情系統**：KTH 規則系統（Friberg 等人的 Director Musices）。
  - **符號音樂情緒辨識**：EMOPIA 2021，4 象限，有 MIDI。
  - **逐小節 V/A 標註資料**：VGMIDI。
- **本專案的結果**：VGMIDI 驗證 arousal r ≈ +0.20、valence ≈ 0，跟音樂情緒辨識文獻
  「valence 比較難」的結論一致。
- **論文寫法**：附加功能，不是貢獻。

---

## 4. 整套系統層級的比較表

✅ 有做　△ 部分或不明確　✗ 沒做

| 研究／產品 | 輸入硬體 | 為任意曲子產生建議指法 | 偵測學習者實際指法 | 建議 vs 實際比對 | 解釋原因（負擔／距離） | 手掌個人化 | 聲音／表情評估 | 依難度循序課程 | 公開資料或程式 |
|---|---|---|---|---|---|---|---|---|---|
| **本專案** | 攝影機＋MIDI | ✅ | ✅ | ✅ | ✅ | ✅（自動量測） | △（只有樂譜端建議，演奏端規劃中） | ✅ | ✅（用公開資料驗證） |
| Li 2026（Sci Rep） | 攝影機＋音訊 | ✗（看起來是專家標註） | ✅（逐影格） | △（跟標註比） | ✗ | ✗ | ✅（velocity、timing 跟專家範圍比） | ✗ | 不明 |
| Wang 2025（Informatica） | 雙目攝影機 | ✗ | ✅（逐影格分類） | △（關鍵影格糾錯） | ✗ | ✗ | ✗ | ✗ | ✗（自建 10.3 萬影格） |
| Dong 2026（AEM） | 攝影機＋MIDI＋音訊 | 不明 | ✅ | △ | ✗ | ✗ | △（MFCC 特徵） | △（個人化方案） | ✗ |
| Dang & Wang 2026 | MIDI＋3D 關節追蹤（硬體沒交代） | ✅（GNN＋RL） | △ | △（並排顯示，沒有逐音比對；深入查證後更正） | △ | 不明 | ✗ | △（confidence-based 難度） | ✗ |
| **Takegawa 2011**（IPSJ，深入查證新增） | 攝影機＋MIDI＋指甲彩色標記 | ✗（用印好的指法） | ✅ | ✅（逐音、即時） | ✗ | ✗ | ✗ | △（逐音過關，沒有曲目課程） | ✗ |
| ROLI AI Music Coach | 專用紅外線追蹤＋專用鍵盤 | 不明 | ✅ | ✅（語音回饋） | 不明 | 不明 | △（音準、時間） | ✅（Learn app 課程） | ✗（商業產品） |
| Moryossef 2023 | 線上影片＋MIDI | ✗ | ✅ | ✗（目的是建資料集） | ✗ | ✗ | ✗ | ✗ | ✅ |
| PianoVAM 2025 | 俯拍攝影機＋MIDI＋音訊 | ✗ | ✅（偽標籤） | ✗ | ✗ | ✗ | ✗ | ✗ | ✅ |
| Lee 2019（WACV） | 攝影機＋音訊 | ✗ | ✅ | △（目標是回饋，主要做偵測） | ✗ | ✗ | ✗ | ✗ | △ |
| Profy 2026 | 1 kHz 鍵盤動作感測＋音訊 | ✗ | ✗（量鍵盤動作，不是手指） | ✗ | ✗ | ✗ | ✅（timing、articulation、dynamics 的專家／業餘差異） | ✗ | 不明 |
| Lin & Liu 2006 | MIDI | ✅ | ✗ | ✗ | ✅（人體工學姿勢評估） | ✗ | ✗ | ✗ | ✗ |
| NTHU VR 平台 2020 | 2× Leap Motion＋指尖壓力感測器＋VR 頭盔 | ✗ | ✅ | 不明 | ✗ | ✗ | ✗ | ✗ | ✗ |
| Simply Piano／Flowkey／Yousician | 麥克風或 MIDI | ✗ | ✗ | ✗ | ✗ | ✗ | △（只看彈對沒、節奏） | ✅ | ✗ |

**怎麼讀這張表**：其他研究都只做幾欄。本專案大部分欄位都有做；唯一缺的「演奏端的聲音／表情評估」，
正是 `audio_expression_scoring_plan_2026-10-29.md` 要補的。補完以後，跟 Li 2026 的差異會落在
「建議指法的來源」「能解釋原因」「指法和聲音的因果連結」這三點。

---

## 5. 可主張的新穎點，以及要預先準備的回應

### 5.1 新穎點（建議論文 Contribution 的寫法順序）

1. **封閉迴圈的指法學習系統**：產生建議指法 → 練習 → 用一般攝影機驗證 → 依符合率過關 → 解鎖下一首。
   每一步都可以在新曲子上自動執行，不依賴預先的人工標註。
2. **能解釋的回饋**：不只說對錯，還用人體工學成本和移動距離說明建議指法為什麼比較好；
   手掌係數從影片自動估計。
3. **誠實的系統層級驗證**：
   - 指法偵測：用 PianoVAM 官方人工標註驗證，並分析錯誤類型（快速反覆音的手指替換）。
   - 指法預測：做多標註者一致率天花板分析。
4. （附帶）表情條件化指法解碼的初步探索。

### 5.2 審查者可能的質疑和建議回應

| 質疑 | 建議回應 |
|---|---|
| 「Li 2026／Wang 2025 已經做了攝影機指法糾錯。」 | 它們的「正確指法」來自固定資料集的專家標註，沒辦法套到任意新曲子；本系統的基準是模型產生、跟練習譜一致的指法，而且有負擔差解釋。另外它們沒有公開資料，本研究用公開資料驗證。 |
| 「ROLI 已經是商業產品。」 | ROLI 要專用硬體，方法和準確率都沒有公開；本研究用一般攝影機，方法和驗證都公開，學術上可以重現。 |
| 「指法沒有唯一正確答案，拿符合率過關合理嗎？」 | 同意。PIG 的人類標註者之間一致率也只有約 69%，所以門檻設得比較寬（50%）。另外有負擔差當輔助：學習者用了不同、但同樣省力的指法時，負擔差會顯示出來。這也是加入聲音評分的動機：最後要看的是彈出來的結果。 |
| 「Takegawa 2011 早就做過攝影機指法檢查。」 | 承認它是這條研究路線的起點。差異有四點：它要貼標記、本系統不用；它要有印好指法的譜，本系統為任意曲子自動產生指法；它是逐音前進，本系統是依難度排序的整首曲目解鎖；本系統還有負擔差解釋。另外，它的消融實驗正好支持「依指法過關」這個設計。 |
| 「每個模組都不新。」 | 承認模組都是沿用或改良，貢獻定位在系統整合、能解釋的回饋設計，以及誠實的端到端驗證。 |

---

## 6. 論文 Related Work 章節的建議架構

1. **Automatic piano fingering estimation**：HMM → 統計學習（PIG）→ 深度學習 → RL／pitch-difference
   → 轉譜一條龍（Penner & Hindle 2026）。
2. **Fingering extraction from video**：Lee 2019 → Moryossef 2023 → PianoVAM 2025 → SKY-Piano／
   PiAnnotate 2026。
3. **Computer-assisted piano tutoring with hand tracking**：
   - 學術：Lin & Liu 2006、Johnson et al. 2016（RGB-D 姿勢錯誤偵測）、NTHU VR 2020、
     Wang 2025、Li 2026、Dong 2026、Dang & Wang 2026。
   - 商業：ROLI。
4. **Difficulty estimation and curriculum**：Ramoneda 2022／2024、PSyllabus 2025。
5. **Performance assessment and expressiveness**（加入聲音評分以後才需要）：PercePiano 2024、
   Zhang et al. 2024 benchmark、LLaQo、Profy 2026、Juslin lens model。

---

## 7. 尚未完成的查證（寫論文前要補）

> 2026-10-29：下列 7 項已全部查完，結果見 `related_work_deep_dive_2026-10-29.md` §1.2–1.8。
> 還沒完成的剩餘項目列在那份文件的 §6。

- [x] **Li 2026 Sci Rep 全文**：確認專家標註怎麼定義正確指法、表情度怎麼算、有沒有使用者研究。
      可以從 PubMed Central（PMC13172456）或 ResearchGate 拿到 PDF。
- [x] **Dang & Wang 2026 全文**：ScienceDirect 擋下。要確認硬體、指法產生方式、使用者實驗設計。
- [x] **Dong 2026（AEM）**：確認參考指法的來源；用 MAESTRO 但 MAESTRO 沒有指法標註，這點要釐清。
- [x] **Springer 2026 "Fingering optimization method of an intelligent piano sparring system based on
      multimodal HMM and RL"**（DOI 10.1007/s44163-026-02364-z）：被重新導向擋下，只知道標題。
- [x] **Wang 2025 引用的 "Ji, Wang & Wang 2024"**：Leap Motion 軌跡＋Viterbi 評分。原始出處沒查到。
- [x] **中文碩博論文**：用華藝或臺灣博碩士論文系統，篩 2020 年後的「鋼琴 指法 影像／MediaPipe」。
      這次只找到 2017 年《基於機器學習的鋼琴演奏技巧評量系統》（用 MIDI 特徵評音階指法熟練度），
      和中原大學 2024《基於 MediaPipe 的人體姿勢差異辨識系統》（不是鋼琴，但比對方法可以參考）。
- [x] **Piano Marvel 是否用攝影機分析手指位置**：只有一篇可信度低的文章提到，沒有確認。

---

## 8. 參考文獻與查證程度

查證程度：**全文**＝讀過 PDF 全文；**摘要**＝只讀到官方摘要或圖說；**二手**＝只有搜尋摘要或第三方介紹。

| 文獻 | 查證程度 | 連結 |
|---|---|---|
| Li, J. (2026). Multimodal GANs for piano fingering correction and performance expressiveness modeling through audio-visual feature fusion. *Sci Rep* 16:15076 | 摘要＋圖說 | [Nature](https://www.nature.com/articles/s41598-026-44473-w)・[PubMed](https://pubmed.ncbi.nlm.nih.gov/41888320/) |
| Wang, H. (2025). Real Time Piano Finger Recognition Using CNN and GRU. *Informatica* 49:335–348 | 全文 | [PDF](https://www.informatica.si/index.php/informatica/article/download/9650/5123) |
| Dong, J. Y. (2026). Research on Intelligent Recognition Algorithm of Piano Playing Fingering and Generation of Personalized Practice Schemes. *Advanced Electromagnetics* 15(3) | 摘要 | [AEM](https://www.aemjournal.org/index.php/AEM/article/view/3962) |
| Dang, L. & Wang, N. (2026). A Web-Enabled AI System for Real-Time Piano Fingering Optimization in Music Education | 二手 | [ScienceDirect](https://www.sciencedirect.com/org/science/article/pii/S1548109326000513) |
| Fingering optimization method of an intelligent piano sparring system based on multimodal HMM and RL (2026) | 只知道標題 | [Springer](https://link.springer.com/article/10.1007/s44163-026-02364-z) |
| Moryossef, Elazar & Goldberg (2023). At Your Fingertips: Extracting Piano Fingering Instructions from Videos | 摘要 | [arXiv 2303.03745](https://arxiv.org/pdf/2303.03745) |
| Lee et al. (2019). Observing Pianist Accuracy and Form with Computer Vision. *WACV* | 摘要 | [PDF](https://vision.soic.indiana.edu/papers/piano2019wacv.pdf) |
| Kim et al. (2025). PianoVAM: A Multimodal Piano Performance Dataset. *ISMIR* | 摘要（專案已實際使用） | [arXiv 2509.08800](https://arxiv.org/abs/2509.08800) |
| Bae et al. (2026). SKY-Piano: A Multimodal Piano Performance Dataset | 摘要 | [arXiv 2607.27296](https://arxiv.org/abs/2607.27296) |
| Bae et al. (2026). PiAnnotate: A Web Annotation Tool for Piano Fingering | 摘要 | [arXiv 2605.23982](https://arxiv.org/abs/2605.23982) |
| Penner & Hindle (2026). Statistical Models for Automatic Fingering-Annotated Piano Sheet Music Transcription | 摘要 | [arXiv 2609.28787](https://arxiv.org/abs/2609.28787) |
| Kawamura et al. (2026). Profy: Interpretable Visualization of Expertise-Dependent Motor Skills Toward Supporting Piano Practice | 摘要 | [arXiv 2606.10627](https://arxiv.org/abs/2606.10627) |
| Lin & Liu (2006). An intelligent virtual piano tutor | 二手 | [ResearchGate](https://www.researchgate.net/publication/220805424_An_intelligent_virtual_piano_tutor) |
| Johnson et al. (2016). Detecting Pianist Hand Posture Mistakes for Virtual Piano Tutoring. *ICMC* | 二手 | [ResearchGate](https://www.researchgate.net/publication/318028952_Detecting_Pianist_Hand_Posture_Mistakes_for_Virtual_Piano_Tutoring) |
| Wijaya et al. (2020). VR Piano Learning Platform with Leap Motion and Pressure Sensors. *IEEE VRW* | 摘要 | [NTHU MIS Lab](https://mislab.cs.nthu.edu.tw/project-pages/vr-piano-learning-platform.html) |
| ROLI AI Music Coach／Airwave（2026） | 官方行銷＋媒體試用 | [ROLI](https://roli.com/blog/introducing-ai-music-coach)・[MusicTech 試用](https://musictech.com/news/gear/roli-ai-music-coach-airwave-first-look/) |
| Nakamura, Saito & Yoshii (2020). Statistical Learning and Estimation of Piano Fingering | 專案已使用 | [arXiv 1904.10237](https://arxiv.org/pdf/1904.10237) |
| Estimation of Playable Piano Fingering by Pitch-difference Fingering Matching Model | 專案已分析 | [arXiv 2108.09058](https://arxiv.org/pdf/2108.09058) |
| Ramoneda & Miron (2021). Piano Fingering with Reinforcement Learning | 摘要 | [arXiv 2111.08009](https://arxiv.org/pdf/2111.08009) |
| Checklist Models for Improved Output Fluency in Piano Fingering Prediction (2022) | 標題 | [arXiv 2209.05622](https://arxiv.org/pdf/2209.05622) |
| Yonebayashi et al. (2007). Automatic Decision of Piano Fingering Based on HMM. *IJCAI* | 摘要 | [IJCAI](https://www.ijcai.org/Abstract/07/469) |
| Ramoneda et al. (2022). Score difficulty analysis for piano performance education based on fingering. *ICASSP* | 摘要 | [IEEE](https://ieeexplore.ieee.org/document/9747223) |
| Ramoneda et al. (2024). Combining piano performance dimensions for score difficulty classification. *ESWA* | 摘要 | [arXiv 2306.08480](https://ar5iv.labs.arxiv.org/html/2306.08480) |
| Ramoneda et al. (2025). Can Audio Reveal Music Performance Difficulty? (PSyllabus). *IEEE TASLP* | 摘要 | [arXiv 2403.03947](https://arxiv.org/abs/2403.03947) |
| Liu & Xu (2015). Relations between affective music and speech. *Front. Psychol.* | 摘要 | [Frontiers](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2015.00886/full) |
| Optimizing piano practice with a utility-based scaffold (2021) | 標題 | [arXiv 2106.12937](https://arxiv.org/pdf/2106.12937) |
| 臺灣碩士論文《鋼琴指法譜自動產生系統》 | 二手 | [NDLTD](https://ndltd.ncl.edu.tw/cgi-bin/gs32/gsweb.cgi?o=dnclcdr&s=id=%22096CGU05392005%22.&searchmode=basic) |
| 《基於機器學習的鋼琴演奏技巧評量系統》（2017） | 二手 | [華藝](https://www.airitilibrary.com/Article/Detail?DocID=U0030-2212201712055952) |
| Flowkey 評測（缺少指法指導） | 二手 | [pianoers.com](https://pianoers.com/flowkey-review/) |
