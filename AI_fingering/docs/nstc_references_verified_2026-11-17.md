# 國科會計畫書：方法依據文獻與外部數據查證紀錄（2026-11-17）

> **這份文件給誰看**：之後撰寫 CM03「國內外相關研究」「重要參考文獻」「研究方法」「可能遭遇之困難」的人。
> 這裡的每一筆都已上網核對過出處（2026-11-17），可直接引用；「⚠️」標記的是仍有限制或待確認的地方。
>
> **跟其他文獻文件的分工**：
> - 本文件：**方法依據**（每個子項「依據」欄引用的文獻）＋外部事實數據（設備、資料集）。
> - `related_work_survey_2026-10-29.md`、`related_work_deep_dive_2026-10-29.md`：**競爭／類似系統**
>   （Li 2026、Wang 2025、Takegawa 2011 等），用於說明研究原創性。
> - 計畫規劃：`../../nstc_proposal_plan_2026-11-06.md`（文獻回顧分類構想在第2節第4項）。

---

## 0. 子項目 → 文獻對照表（先看這裡）

**標記說明**：
- ✅ **已查證**：2026-11-17 核對過出處，完整書目見本文件第 1～3 節，可直接引用。
- 📄 **既有調查**：出自 `related_work_survey_2026-10-29.md` §8（多為競爭／類似研究），查證程度依該表
  （多數只讀到摘要），寫進「國內外相關研究」前要看該表的查證欄。

「用途」：**依據**＝支撐方法的理論或算法；**驗證**＝驗證用的資料或指標；**相關研究**＝前人類似做法，用於比較、說明原創性。

（2026-11-17 第二輪：原本「💡 建議補」的項目已全部查證並改列 ✅；四個文獻缺口已補查，見第 1.7～1.9 節。）

### 第一年

| 子項 | ✅ 已查證 | 📄 既有調查 |
|---|---|---|
| **1-1** 指法資料前處理與特徵設計 | Nakamura et al. (2020)：PIG 資料集〔驗證〕；**（第 9 節補查）** Guan, Zhao & Li (2022)：音高差特徵與資料增強方法〔依據〕；McFee et al. (2015) MUDA、Wen et al. (2021)：資料增強〔依據〕；Musy, PianoPlayer：成本特徵〔依據：工具〕；Ramoneda et al. (2022)、Al Kasimi et al. (2007)〔相關研究〕 | Yonebayashi et al. (2007) HMM〔相關研究〕 |
| **1-2** 序列模型架構建立與比較 | Hochreiter & Schmidhuber (1997) LSTM；Vaswani et al. (2017) Transformer〔依據〕；Nakamura et al. (2020) 多標註者比對〔驗證〕 | Ramoneda & Miron (2021) 強化學習、Checklist Models (2022)〔相關研究〕 |
| **1-3** 演奏規則約束與解碼優化 | Parncutt et al. (1997)、Jacobs (2001)：標準手型跨度限制〔依據〕；Sloboda et al. (1998)：模型困難度與正確率負相關〔依據〕 | — |
| **2-1** 鍵盤偵測、定位校正與拍攝條件 | Hartley & Zisserman (2004) 單應性透視校正〔依據〕；Otsu (1979) 自動二值化〔依據〕；琴鍵尺寸〔依據〕；**（第 8 節補查）** Akbari & Cheng (2015) claVision、Goodwin & Green (2013) 鍵盤偵測〔相關研究〕 | Lee et al. (2019, WACV)〔相關研究〕 |
| **2-2** 手部偵測與彈奏手指判定 | Zhang et al. (2020) MediaPipe Hands〔依據〕；PianoVAM（半自動指法標註）〔驗證〕 | Moryossef et al. (2023)；Wang (2025)〔相關研究〕 |
| **2-3** 影片與 MIDI 時間對齊、公開資料集驗證 | **（第 8 節修正＋補查）** Bello et al. (2005) 起音偵測〔依據〕；McFee et al. (2015) librosa〔依據：實作工具〕；Müller (2015) 音樂同步總論〔依據〕；PianoVAM〔驗證〕；Koepke et al. (2020) 視覺鋼琴轉譜〔相關研究〕 | — |
| **3-1** 多面向聲音表現量測 | Raffel et al. (2014) mir_eval 音符 F1〔依據〕；Jabusch et al. (2004) 均勻度〔依據〕；Repp (1995) 圓滑奏〔依據〕；PercePiano (Park et al., 2024)、ASAP (Foscarin et al., 2020)〔驗證〕 | Li (2026) 表情度評估〔相關研究〕 |
| **3-2** 情緒表現線索量測 | Juslin (2000)、Juslin & Laukka (2003)〔依據：理論框架〕；**Eerola, Friberg & Bresin (2013)**〔依據：各情緒線索方向〕；EMOPIA (Hung et al., 2021)、VGMIDI (Ferreira & Whitehead, 2019)、PercePiano「低／高能量」面向〔驗證〕 | Liu & Xu (2015)〔相關研究〕 |
| **3-3** 手掌跨度估測與伸展負荷計算 | Parncutt et al. (1997)、Jacobs (2001)〔依據〕；Boyle et al. (2015)、Deahl & Wristen (2003)〔研究動機〕；PianoVAM〔驗證〕；琴鍵尺寸〔依據〕 | — |

### 第二年

| 子項 | ✅ 已查證 | 📄 既有調查 |
|---|---|---|
| **4-1** 段落層級問題整合與練習優先排序 | **相關研究（缺口已補）**：Benetos et al. (2012)、Fukuda et al. (2015)、Ewert et al. (2016)、Wang et al. (2017)、Hori et al. (2019) 錯誤偵測與練習評估；ASAP、MAESTRO (Hawthorne et al., 2019)〔驗證：職業演奏基準〕；PIG 標註者不一致〔依據：指法偏離不直接算錯〕 | Kawamura et al. (2026) Profy〔相關研究〕 |
| **4-2** 依手型之替代指法建議 | Parncutt et al. (1997)、Jacobs (2001)〔依據〕；Deahl & Wristen (2017) 專書〔依據〕；Nakamura et al. (2020)〔驗證(b)〕；PianoVAM〔驗證(c)〕 | survey F4〔相關研究〕 |
| **4-3** 曲目技巧特徵與弱點導向選曲 | Vygotsky (1978) 最近發展區、Pelánek (2016) Elo〔依據〕；CIPI Henle 分級〔驗證〕 | Ramoneda et al. (2022；2024)；Utility-based scaffold (2021)〔相關研究〕 |
| **（混合曲庫）** | PIG、CIPI 資料集事實（第 2 節） | Ramoneda et al. (2024) CIPI |
| **5-1** 空間維度標註與建議文字 | Hattie & Timperley (2007)〔依據〕；**（第 10 節補查）** Mayer (2009) 空間鄰近原則〔依據〕；Dannenberg et al. (1990) Piano Tutor、Sokolovskis et al. (2018) 譜上逐拍正確率圖、Riley (2005)〔相關研究〕 | Profy (2026)；Lee et al. (2019)〔相關研究〕 |
| **5-2** 時間與多面向表現視覺化 | Hattie & Timperley (2007)〔依據〕；**（缺口已補）** Sadakata et al. (2008)、Hamond et al. (2019; 2020) 視覺回饋研究〔依據／相關研究〕 | Profy (2026) |
| **5-3** 練習歷程追蹤 | Jabusch et al. (2009)：均勻度隨練習量改善〔依據〕；**（第 7 節補查）** McPherson & Zimmerman (2011) 音樂學習自我調節〔依據〕；Bodily & Verbert (2017) 學生端學習儀表板回顧〔依據／設計提醒〕；Sokolovskis, Herremans & Chew (2018) 練習過程視覺化〔相關研究〕 | — |
| **6-1** MR 平台、效能基準與支援拍速 | OptoFidelity 量測、PianoVision、Meta 年齡規範〔可行性〕；van Vugt & Tillmann (2014)〔驗證〕；**（第 10 節補查）** Wessel & Wright (2002) 樂器延遲 10 ms 上限〔依據〕；Di Luca (2010)、Friston & Steed (2014) 延遲量測〔依據〕；Molero et al. (2021) HoloMusic XP、Amm et al. (2024)〔相關研究〕 | Wijaya et al. (2020)；Lin & Liu (2006)〔相關研究〕 |
| **6-2** 虛擬雙手示範動作生成 | Parncutt et al. (1997)、Jacobs (2001)〔依據〕；**（缺口已補）** Zhu et al. (2013)、Yamamoto et al. (2010)、Wang et al. (2024) FürElise、Jiao et al. (2025) BACH〔依據／相關研究〕 | Wijaya et al. (2020) |
| **6-3** MR 系統技術驗證 | 琴鍵尺寸、van Vugt & Tillmann (2014)〔驗證〕；**（第 7 節補查）** Di Luca (2010)、Friston & Steed (2014) 延遲量測方法〔依據〕；Hackl & Anthes (2017) HoloKeys、Rigby et al. (2020) piARno、Amm et al. (2024)、Wilson & Pfeiffer (2023) AR／MR 鋼琴教學〔相關研究〕 | — |

### 計畫定位／TA

| 主題 | ✅ 已查證 | 📄 既有調查 |
|---|---|---|
| 現有工具的缺口 | PianoVision（競品） | Flowkey 評測；ROLI AI Music Coach (2026) |
| 手小學習者與傷害預防 | Boyle et al. (2015)、Deahl & Wristen (2003; 2017) | — |

### 缺口補查結論（寫計畫書時怎麼用）

1. **2-1、2-3**：已補標準文獻（Hartley & Zisserman；Müller）。
2. **5-2 視覺回饋**：有實證研究支持「即時／事後視覺回饋有助演奏學習」（Sadakata 2008 節奏與力度；
   Hamond 2019/2020 鋼琴課堂力度回饋）。⚠️ 但 Hamond 的樣本很小（2 堂課），且觀察到師生並未系統性使用，
   寫法要保守：「已有研究顯示視覺回饋具潛力，但如何設計讓學習者看懂仍待研究」——正好是階段5 的切入點。
3. **6-2 手部動畫**：已有完整研究脈絡，可分兩派寫：
   - **規則／幾何派**：Yamamoto et al. (2010) 反向運動學＋關鍵影格；Zhu et al. (2013) 把指法當圖問題、用動作捕捉平滑。
     ——跟本計畫最接近（輸入同樣是指法），**建議 6-2 主要參考這派**。
   - **資料驅動派**：FürElise (2024) 動作捕捉＋強化學習的物理模擬；BACH (2025) 兩階段深度學習。
     ——品質高但需要大量手部動作資料與運算，適合寫成「未來方向」或「本計畫不採用的理由」。
   - **本計畫差異**：前人目標是「動畫好看」，本計畫的虛擬手要**依學習者手掌大小縮放**、**疊在真實鍵盤上當教學示範**。
4. **4-1 整合排序**：前人研究集中在「逐音錯誤偵測」（漏音、多音、彈錯）與練習過程視覺化；
   **沒找到「整合多個面向（錯音、節奏、力度、伸展）並排出段落練習優先順序」的研究**——可以主張為本計畫的貢獻，
   寫法：「既有研究多聚焦於逐音錯誤偵測，較少整合多面向表現並轉化為練習優先順序」。
   ⚠️ 搜尋只到摘要層級，不能寫「完全沒有人做過」，要寫「較少」。

---

## 1. 依文獻回顧分類整理

### 1.1 指法辨識與預測方法（階段1、1-3、4-2）

| 文獻 | 完整出處 | 計畫中用途 | 備註 |
|---|---|---|---|
| Parncutt, Sloboda, Clarke, Raekallio & Desain (1997) | An ergonomic model of keyboard fingering for melodic fragments. *Music Perception*, 14(4), 341–382. | 3-3 伸展模型的基礎：各指對舒適/可行/放鬆跨度；1-3、4-2 共用手部模型 | ⚠️ 原模型**只處理右手、單音旋律片段**；和弦、左手需自行延伸，寫「可能遭遇之困難」時要提。全文 PDF 在作者 Graz 大學網頁 |
| Jacobs (2001) | Refinements to the ergonomic model for keyboard fingering of Parncutt, Sloboda, Clarke, Raekallio, and Desain. *Music Perception*, 18(4), 505–511. | 把跨度從「半音數」改成物理距離，才能依手掌大小縮放 | 修正後模型更能預測鋼琴家在 Czerny 練習曲開頭的實際指法 |
| Sloboda, Clarke, Parncutt & Raekallio (1998) | Determinants of finger choice in piano sight-reading. *J. Exp. Psychol.: HPP*, 24(1), 185–203. | 可補強：Parncutt 模型算出的困難度與演奏正確率呈負相關 | 已核對（第二輪） |
| Nakamura, Saito & Yoshii (2020) | Statistical learning and estimation of piano fingering. *Information Sciences*, 517, 68–85. | PIG 資料集出處；1-2 驗證採其多標註者比對方式 | arXiv:1904.10237 |

### 1.2 手掌大小與鋼琴演奏人體工學（3-3、4-2、TA）

| 文獻 | 完整出處 | 計畫中用途 | 備註 |
|---|---|---|---|
| Boyle, Boyle & Booker (2015) | Pianist hand spans: Gender and ethnic differences and implications for piano playing. *Proceedings of the 12th Australasian Piano Pedagogy Conference*, Melbourne. | 手掌跨度有性別、族群差異（473 位成人鋼琴家） | ⚠️ **研討會論文，不是期刊**；部分數字來自作者團體網站（PASK）的二手整理 |
| Deahl & Wristen (2003) | Strategies for small-handed pianists. *American Music Teacher*, 52(6), 21–25. | 手小者彈奏時需更大幅度的手腕動作，受傷風險較高 → 支撐「傷害預防」社會價值 | **已更正**：原本誤寫成「窄鍵盤讓表現變好」 |
| Wristen, Jung, Wismer & Hallbeck (2006) | Assessment of muscle activity and joint angles in small-handed pianists: A pilot study on the 7/8-sized keyboard. *Medical Problems of Performing Artists*, 21(1), 3–9. | 窄鍵盤研究 | ⚠️ 只有 2 位受試者，**建議不引用或只當旁證** |
| Deahl & Wristen (2017) | *Adaptive Strategies for Small-Handed Pianists*. Oxford University Press. | 可補充：手小鋼琴家的調整策略（如重新分配和弦） | 專書，未讀全文 |

### 1.3 演奏表現與情緒評估（3-1、3-2）

| 文獻 | 完整出處 | 計畫中用途 | 備註 |
|---|---|---|---|
| Jabusch, Vauth & Altenmüller (2004) | Quantification of focal dystonia in pianists using scale analysis. *Movement Disorders*, 19(2), 171–180. | 3-1 節奏/均勻度：以 MIDI 音階的音符間隔（IOI）標準差量化演奏精確度 | 後續研究稱此指標有效、可靠、精確 |
| Jabusch et al. (2009) | *Human Movement Science*, 28(1), 74–84（見 1.7）. | 可補充：均勻度會隨練習量改善 → 適合當進步指標（5-3） | 已核對（第二輪） |
| Repp (1995) | Acoustics, perception, and production of legato articulation on a digital piano. *JASA*, 97(6), 3862–3874. DOI 10.1121/1.413065 | 3-1 奏法：圓滑奏時相鄰音的重疊時間 | **已更正**：原本誤寫成 Repp (1997) |
| Juslin (2000) | Cue utilization in communication of emotion in music performance: Relating performance to perception. *J. Exp. Psychol.: HPP*, 26(6), 1797–1813. | 3-2 lens model：演奏者用速度、力度、奏法等線索傳達情緒 | |
| Juslin & Laukka (2003) | Communication of emotions in vocal expression and music performance: Different channels, same code? *Psychological Bulletin*, 129(5), 770–814. | 3-2 情緒 → 線索對照表 | ⚠️ 原文表格未取得（TODO 已列：去學校圖書館查） |
| **Eerola, Friberg & Bresin (2013)** | Emotional expression in music: Contribution, linearity, and additivity of primary musical cues. *Frontiers in Psychology*, 4, 487. DOI 10.3389/fpsyg.2013.00487（CC BY 開放取用，PMC3726864） | **3-2 線索方向的主要依據**（2026-11-17 起取代 J&L 原文對照表） | 已讀全文結果表，見第 6 節 |
| Park et al. (2024) | PercePiano. *Scientific Reports*, 14. DOI 10.1038/s41598-024-73810-0 | 3-1 效標效度：專家感知評分 | 見第 2 節資料集限制 |

### 1.4 適性化學習（4-3）

| 文獻 | 完整出處 | 計畫中用途 |
|---|---|---|
| Pelánek (2016) | Applications of the Elo rating system in adaptive educational systems. *Computers & Education*, 98, 169–179. | 4-3 能力追蹤：把學習者作答視為與題目的「比賽」，同時估計能力與題目難度 |
| Ramoneda et al.（CIPI） | 見 `related_work_survey_2026-10-29.md` 與 `cipi_difficulty_handoff_2026-11-16.md` | 4-3 難度分級外部驗證（Henle 1～9 級） |

### 1.5 回饋設計（階段5）

| 文獻 | 完整出處 | 計畫中用途 |
|---|---|---|
| Hattie & Timperley (2007) | The power of feedback. *Review of Educational Research*, 77(1), 81–112. DOI 10.3102/003465430298487 | 5-1 圖文整合的依據：有效回饋要回答「目前表現如何」與「下一步怎麼做」 |

### 1.6 延遲感知（6-1、6-3）

| 文獻 | 內容 | 計畫中用途 | 備註 |
|---|---|---|---|
| van Vugt & Tillmann (2014), PLoS ONE | 彈奏時聲音延遲的察覺門檻：音樂家約 102±65 ms、非音樂家約 180±104 ms | 6-3 延遲結果的比較基準 | 量的是「按鍵→聲音」，不是「按鍵→畫面」 |
| Bishop et al. (2014) 等 | 鋼琴家對影音不同步較敏感；影音延遲可察覺約 20 ms 起 | 同上 | ⚠️ 數字來自搜尋摘要，引用前讀原文 |

**結論**：沒有單一公認的「可接受延遲」門檻。6-3 寫成「回報實測延遲，並與文獻中音樂家之延遲察覺範圍比較」，不寫死數字。

### 1.7 標準方法文獻（第二輪查證）

| 文獻 | 完整出處 | 用途 |
|---|---|---|
| Hochreiter & Schmidhuber (1997) | Long short-term memory. *Neural Computation*, 9(8), 1735–1780. DOI 10.1162/neco.1997.9.8.1735 | 1-2 |
| Vaswani et al. (2017) | Attention is all you need. *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*, 6000–6010. arXiv:1706.03762 | 1-2 |
| Sloboda, Clarke, Parncutt & Raekallio (1998) | Determinants of finger choice in piano sight-reading. *J. Exp. Psychol.: HPP*, 24(1), 185–203. DOI 10.1037/0096-1523.24.1.185 | 1-3：16 位鋼琴家視奏 Czerny，與 Parncutt 模型比較 |
| Hartley & Zisserman (2004) | *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press. ISBN 9780521540513 | 2-1 單應性 |
| Zhang et al. (2020) | MediaPipe Hands: On-device real-time hand tracking. arXiv:2006.10214（CVPR 2020 Workshop on CV for AR/VR） | 2-2；⚠️ 研討會名稱來自 arXiv 註記 |
| Müller (2015) | *Fundamentals of Music Processing: Audio, Analysis, Algorithms, Applications*. Springer. ISBN 978-3-319-21944-8（第 3 章：音樂同步與 DTW；第 6 章：起音／新穎度曲線） | 2-3 總論（⚠️ 本系統沒有用 DTW，見第 8 節） |
| Raffel et al. (2014) | mir_eval: A transparent implementation of common MIR metrics. *Proc. ISMIR 2014* (Taipei), 367–372 | 3-1 音符 F1 |
| Foscarin et al. (2020) | ASAP: A dataset of aligned scores and performances for piano transcription. *Proc. ISMIR 2020*, 534–541 | 3-1、4-1；222 份樂譜對齊 1,068 段演奏（GitHub 寫 236/1,067，版本不同） |
| Hawthorne et al. (2019) | Enabling factorized piano music modeling and generation with the MAESTRO dataset. *ICLR 2019* | 4-1 職業演奏基準；ASAP 的演奏主要來自 MAESTRO |
| Hung et al. (2021) | EMOPIA: A multi-modal pop piano dataset for emotion recognition and emotion-based music generation. *Proc. ISMIR 2021*, 318–325 | 3-2；約 1,087 片段（版本間數字略異） |
| Ferreira & Whitehead (2019) | Learning to generate music with sentiment. *Proc. ISMIR 2019*, 384–390 | 3-2 VGMIDI；⚠️ 標註曲數各版本不同（200 首有情緒標註） |
| Jabusch, Alpers, Kopiez, Vauth & Altenmüller (2009) | The influence of practice on the development of motor skills in pianists: A longitudinal study in a selected motor task. *Human Movement Science*, 28(1), 74–84. DOI 10.1016/j.humov.2008.08.001 | 5-3：19 位鋼琴家相隔 27 個月，練習量多者均勻度進步 |
| Vygotsky (1978) | *Mind in Society: The Development of Higher Psychological Processes*. Harvard University Press.（最近發展區定義常引 p. 86） | 4-3 |
| Deahl & Wristen (2017) | *Adaptive Strategies for Small-Handed Pianists*. Oxford University Press. | 4-2；未讀全文 |

### 1.8 缺口補查：錯誤偵測與練習評估（4-1 相關研究）

| 文獻 | 完整出處 | 內容 |
|---|---|---|
| Benetos, Klapuri & Dixon (2012) | Score-informed transcription for automatic piano tutoring. *Proc. EUSIPCO 2012*, 2153–2157 | 以參考樂譜評估學生錄音、找出錯誤（NMF 轉譜） |
| Fukuda, Ikemiya, Itoyama & Yoshii (2015) | A score-informed piano tutoring system with mistake detection and score simplification. *Proc. SMC 2015*, 105–110 | 錯誤偵測＋樂譜簡化；未讀摘要 |
| Ewert, Wang, Müller & Sandler (2016) | Score-informed identification of missing and extra notes in piano recordings. *Proc. ISMIR 2016*, 30–36 | 漏音／多音偵測 |
| Wang, Ewert & Dixon (2017) | Identifying missing and extra notes in piano recordings using score-informed dictionary learning. *IEEE/ACM TASLP*, 25(10), 1877–1889 | 上篇的期刊版 |
| Hori, Wilk & Sagayama (2019) | Piano practice evaluation and visualization by HMM for arbitrary jumps and mistakes. *Proc. CISS 2019*, 1–5 | 練習過程評估與視覺化；只查到書目 |

→ 共同點：都是「逐音」層級找錯，沒有整合多面向並排出練習優先順序。

### 1.9 缺口補查：視覺回饋（5-2）與手部動畫生成（6-2）

| 文獻 | 完整出處 | 內容 |
|---|---|---|
| Sadakata, Hoppe, Brandmeyer, Timmers & Desain (2008) | Real-time visual feedback for learning to perform short rhythms with expressive variations in timing and loudness. *Journal of New Music Research*, 37(3), 207–220 | 即時視覺回饋有助學習節奏與力度的表情細節（節奏模仿作業，非鋼琴）；未讀全文 |
| Hamond, Welch & Himonides (2019) | The pedagogical use of visual feedback for enhancing dynamics in higher education piano learning and performance. *OPUS*, 25(3), 581–601. DOI 10.20504/opus2019c2526 | 鋼琴課以 MIDI/DAW 視覺回饋改善力度；樣本小（2 堂課），開放取用 |
| Hamond, Himonides & Welch (2020) | The nature of feedback in higher education studio-based piano learning and teaching with the use of digital technology. *Journal of Music, Technology & Education*, 13(1), 33–56. DOI 10.1386/jmte_00015_1 | 同一研究的延伸 |
| Yamamoto et al. (2010) | Generating CG animation of natural hand motion in playing a piano. *Transactions of the Virtual Reality Society of Japan*, 15(3)（另有 IROS 2010 版本） | 反向運動學＋關鍵影格，由樂譜產生彈奏手部動畫；⚠️ 作者全名與頁碼未核對 |
| Zhu, Ramakrishnan, Hamann & Neff (2013) | A system for automatic animation of piano performances. *Computer Animation and Virtual Worlds*, 24(5), 445–457. DOI 10.1002/cav.1477（2012 線上刊出） | 指法建成圖問題（手勢成本＋和弦間移動成本），動作捕捉資料平滑過渡 |
| Wang, Xu, Shi, Schumann & Liu (2024) | FürElise: Capturing and physically synthesizing hand motions of piano performance. *SIGGRAPH Asia 2024*. arXiv:2410.05791 | 15 位頂尖鋼琴家、153 首、約 10 小時 3D 手部動作；擴散模型＋強化學習物理模擬 |
| Jiao et al. (2025) | BACH: Bi-stage data-driven piano performance animation for controllable hand motion. *Computer Animation and Virtual Worlds*. DOI 10.1002/cav.70044 | 兩階段深度學習（關鍵影格預測＋插值），輸入為樂譜 |

---

## 2. 資料集事實（寫研究方法、可能遭遇之困難時用）

| 資料集 | 事實 | 對計畫的影響 |
|---|---|---|
| **PIG**（Nakamura 2020） | 150 首、309 份標註；多為片段。69 首有多位標註者（4～6 位 30 首＝編號 1～30；2 位 39 首）。任兩位標註者逐音一致率平均約 73%，平均約 38% 的音有人選不同手指（本機計算）。可對照 CIPI 的 85 首中，Henle 初級 5%、中級 46%、高級 49% | 4-2 主要測試集用編號 1～30；指法偏離不直接算錯；混合曲庫的理由 |
| **CIPI**（Ramoneda et al.） | 652 部作品、760 個 MusicXML，完整樂章，Henle 1～9 級；**沒有系統性指法**，只有 64 個檔有零星編者指法。Henle 1～3 級 109 首 | 混合曲庫：初級曲目來源，指法由模型產生 |
| **PianoVAM**（Kim et al., ISMIR 2025, arXiv:2509.08800） | 10 位業餘演奏者、106 段、約 21 小時；影片＋音訊＋MIDI＋手部關鍵點＋指法。**沒有樂譜**（論文明說不適合與樂譜比較）。指法為**半自動標註**（手部模型產生＋人工修正約 20% 的音，抽樣精確度 >95%） | 3-1 職業 vs 業餘只比不需樂譜的指標；3-3 只看節奏不均、不看錯音；2-2 驗證要註明參考答案是半自動標註 |
| **PercePiano**（Park et al., 2024） | MIDI 格式、1,202 個片段、19 個感知面向（含節奏、奏法、力度等）；論文稱評估時結合樂譜資料 | ✅ **有附樂譜**（MusicXML＋pyScoreParser 對齊，見 4.3）；曲目只有 Schubert、Beethoven 3 部作品；含「低／高能量」情緒面向，可兼作 3-2 驗證 |
| **ASAP** | 222 份樂譜對齊 1,068 段演奏（MusicXML） | 3-1 驗證、4-1 職業演奏基準 |

---

## 3. 設備與外部數據（6-1、可能遭遇之困難、儀器配合）

| 項目 | 查證結果 | 來源 |
|---|---|---|
| 透視延遲 | Vision Pro 約 11 ms（Apple 宣稱 12 ms）；Quest 3、Quest Pro、Vive XR Elite 約 35～40 ms | OptoFidelity 2024 量測（報導：Mixed News、9to5Mac）；⚠️ 回報的是最小值 |
| Vision Pro 台灣 | 2024/12/17 正式上市，NT$119,900 起（256GB） | TechNews、INSIDE 等報導 |
| Quest 3 台灣售價 | ⚠️ 未查（計畫書列經費前需補查） | — |
| PianoVision | Quest 上的 MR 鋼琴教學 App；MIDI 可 USB 直連頭盔，或接電腦再無線傳到頭盔；也有虛擬鍵盤模式 | Meta Store、評測文章 → **證明「MIDI 接電腦轉傳」退路可行**；也是要比較的競品 |
| Quest 自製 App 直接讀 USB MIDI | 技術上應可行（Android MIDI API），但沒有官方文件或確認成功的案例；常見問題是 USB-C 無法同時傳資料與充電 | Meta 開發者論壇 |
| 頭戴裝置年齡 | Meta 自 2023 年起最低年齡 10 歲（10～12 歲需家長管理帳號）；開發者規範禁止 10 歲以下 | Road to VR、Meta 開發者文件 |
| 琴鍵尺寸 | 白鍵約 23.5 mm、黑鍵約 13.7 mm（八度 164～165 mm）→ 半個黑鍵約 7 mm | Wikipedia "Musical keyboard" |

---

## 4. 第三輪：全文核對結果（2026-11-17）

### 4.1 Parncutt et al. (1997)：已讀全文（作者 Graz 大學網頁 PDF）

對計畫最重要的原文內容：
- **原文直接支持「依手掌大小縮放」**：作者承認跨度表忽略手的大小差異，但說明可以調整表中數值來處理，
  例如**手較小時把所有數值乘以約 0.9**；並說模型「基於物理距離的各部分都可調整，以適應不同手的大小與形狀」。
  → 3-3、4-2 的縮放做法可以直接引用原作者的建議，不是我們自己發明的。
- **跨度表（Table 1，右手，單位半音）**：例如 1-5 指 MaxPrac 15、MaxComf 13；1-2 指 MaxPrac 10、MaxComf 8；
  MaxComf 一律比 MaxPrac 小 2 個半音。原文附註：每個半音平均約 13.7 mm（一個八度約 165 mm），
  並建議未來版本改用公釐表示——**正好是 Jacobs (2001) 和本計畫做的事**。
- **左手**：原文說明可把右手表鏡像（反轉手指順序或正負號）得到左手，假設兩手大小相同。
- ⚠️ **要誠實面對的限制**：
  1. 表中數值是作者依經驗「ad hoc」訂出來的，設定對象是「一般成年男性鋼琴家」。
  2. 只處理**右手、單音旋律片段**，不處理和弦；手不旋轉。
  3. 驗證：**28 位鋼琴家**為 7 首 Czerny 短曲寫指法，多數鋼琴家的指法落在模型預測最容易的指法中，
     但模型也預測了很多鋼琴家沒用的指法。
  → 寫「可能遭遇之困難」時要提：和弦與左手需延伸；縮放比例需以實測校準（3-3 的 15～20 人量測正好可用）。

### 4.2 Hattie & Timperley (2007)：已讀全文

- 三個回饋問題：**Where am I going?（目標，feed up）、How am I going?（進度，feed back）、Where to next?（下一步，feed forward）**，
  每個問題作用在四個層次：任務、過程、自我調節、自我。
- 回饋的平均效果量 **0.79**（Hattie 的後設分析綜整，約是一般教學影響的兩倍）；但 Kluger & DeNisi 的分析平均 0.38，
  且 **32% 的效果是負的**——回饋設計不好反而有害。
- **最有效**的回饋：提供線索、以**影音或電腦輔助**呈現、與目標相關；**最無效**：讚美、獎勵、懲罰。
  → 支撐階段5：圖文回饋要給「具體可照做的下一步」（feed forward），而不是只給分數或稱讚；
  也支撐「電腦輔助回饋」本身的價值。

### 4.3 PercePiano (Park et al., 2024)：已讀全文（Europe PMC 開放取用，PMC11450231）

- 正式書目：Park, J., Kim, J., Park, J. M., Choi, A., Li, W. S., Park, J., & Hwang, S. W. (2024).
  Piano performance evaluation dataset with multilevel perceptual features. *Scientific Reports*, 14, 23002.
- **✅ 有附樂譜**：MusicXML 取自 MuseScore，作者手動校對成 Henle 版；以 pyScoreParser 將 MIDI 與樂譜對齊。
  → **3-1 驗證②可行**（我們的指標需要樂譜，PercePiano 有）。
- 演奏來源：Yamaha e-Competition 與 MAESTRO；25 位鋼琴家；1,202 個片段（4／8／16 小節）；53 位標註者、12,652 筆標註。
- ⚠️ **曲目很少**：只有 Schubert D.960（第2、3樂章）、D.935 No.3，以及 Beethoven WoO 80——驗證結果的推論範圍要寫清楚。
- 19 個感知面向中與我們直接對應的：節奏（穩定／不穩定拍子）、奏法（短／長）、力度（範圍大小）、
  **情緒（愉悅／悲傷、低能量／高能量）**。
  → **新發現：「低能量／高能量」≈ arousal，可以同時當 3-2 情緒評分的驗證資料**，比 EMOPIA（流行鋼琴、評的是曲子本身）更貼近「演奏」。
- 程式碼：github.com/JonghoKimSNU/PercePiano。

### 4.4 van Vugt & Tillmann (2014)：已核對

- 正式書目：*PLoS ONE*, 9(2), e87176（開放取用，PMC3911931）。
- 作業：按鍵後聲音立即或延遲出現，受試者回報是否延遲；**音樂家門檻約 102 ± 65 ms、非音樂家約 180 ± 104 ms**，
  鋼琴家與銅管樂手無差異。作者結論：大腦判斷「動作與結果同時」的整合時間窗相當寬。
- ⚠️ 這是「按鍵→聲音」，MR 是「按鍵→畫面」，引用時要說明是參考範圍。

### 4.5 其他

| 項目 | 結果 |
|---|---|
| Yamamoto et al. (2010) | ✅ Yamamoto, K., Ueda, E., Suenaga, T., Takemura, K., Takamatsu, J., & Ogasawara, T. (2010). Generating CG animation of natural hand motion in playing a piano. *Transactions of the Virtual Reality Society of Japan*, 15(3), 495–502. DOI 10.18974/tvrsj.15.3_495。以成對比較實驗評估動畫自然度 |
| Fukuda et al. (2015) | 書目確認（SMC 2015, Maynooth），**官方紀錄沒有摘要**；只能引用書目，不要描述細節 |
| Hori et al. (2019) | 書目確認（CISS 2019, pp. 1–5），**找不到摘要或全文**；同上 |
| Hamond et al. (2019) 全文 | ❌ UCL 典藏網站擋下載（403）；摘要與書目已確認。需要時從瀏覽器手動下載（開放取用） |
| Juslin & Laukka (2003) 對照表 | ❌ 找不到可讀的公開全文；**仍需學校圖書館** |
| Quest 3 台灣售價 | ⚠️ 只查到 2023 年上市時台灣定價以美元標示（128GB US$529.99、512GB US$689.99 含稅）；目前新台幣價格需直接看 Meta 台灣官網或通路 |

## 5. 仍待確認

- Quest 3 目前新台幣售價（列經費時查 Meta 台灣官網）。
- Bishop et al. (2014) 影音不同步數字（目前只來自搜尋摘要，若要引用需讀原文）。

**2026-11-17 決定不追的兩項（對計畫書非必要）**：
- **Hamond et al. (2019) 全文**：已從期刊頁取得完整摘要——只有 **1 組師生、2 堂課的質性個案研究**，證據弱，
  只當「個案研究顯示」的旁證；階段5 的主要依據是已讀全文的 Hattie & Timperley (2007)。
  （另發現可補充：Riley, K. (2005). Understanding piano playing through MIDI: Students' perspectives on
  performance analysis and learning. *American Music Teacher*, 54(6), 33–37。）
- **Juslin & Laukka (2003) 原文對照表**（2026-11-17 改用 Eerola et al. 2013 取代，見第 6 節）：計畫書只需引用其結論（演奏與語音用同一套線索傳達情緒），摘要層級即可；
  3-2 的效度改由公開資料實測（EMOPIA、VGMIDI、PercePiano 低／高能量）。原文表格只影響程式
  `emotion_cue_profiles.py` 裡 3 列預設值（已知疑點：恐懼的奏法方向），屬於計畫通過後的程式校正，
  需要時再透過學校圖書館取得（APA PsycNet 需學校權限；頁面聲明保留文字探勘／AI 訓練權利）。

## 6. 3-2 線索方向改用 Eerola et al. (2013)（2026-11-17 定案，計畫書與碩論共用）

### 6.1 為什麼改

Juslin & Laukka (2003) 原文在 APA 付費資料庫，台科大沒有訂，台大只能到館使用。Eerola, Friberg & Bresin (2013)
是開放取用的實驗研究：以 J&L (2003) 為理論基礎，**系統性操控**調性、速度、力度、奏法、音色、音域，量測聽者對
快樂／悲傷／平靜／恐怖的評分，比整理表更有實證力。

### 6.2 論文結果（Table 1，標準化 β；*** p<.001）

| 情緒 | 速度 | 力度 | 奏法 |
|---|---|---|---|
| 快樂 | 快（β=.25***，主要線索） | 不顯著 | 小效果（β=.14***；方向見下方 ⚠️） |
| 悲傷 | 慢（β=−.32***，最強線索） | 弱（β=−.05**，可忽略） | 小效果（β=−.18***） |
| 平靜（≈溫柔） | 慢（β=−.27***） | 弱（β=−.28***） | 可忽略（β=−.10**） |
| 恐怖（憤怒＋恐懼合併） | 可忽略（β=.07**） | 強（β=.20***） | 不顯著 |

⚠️ **奏法方向論文本身前後不一**：Method 說奏法值 1＝圓滑、0.25＝極斷奏；但內文又說快樂「以斷奏表達」。
依內文與 Juslin 傳統，解讀為**快樂偏斷奏、悲傷偏圓滑**；碩論寫作時建議只說「奏法效果小」，不強調方向。

### 6.3 跟程式 `emotion_cue_profiles.py` 的對照（只比論文有涵蓋的 3 個線索）

| 情緒 | 速度 | 音量 | 奏法 | 結論 |
|---|---|---|---|---|
| 快樂 (+1, +1, 斷奏) | ✅ | ⚠️ 論文：不顯著 | ✅（依內文解讀） | 一致；音量方向沒有反證，只是效果小 |
| 悲傷 (−1, −1, 圓滑) | ✅ | ✅（弱） | ✅ | 一致 |
| 溫柔 (−1, −1, 圓滑) | ✅ | ✅（強） | ✅（可忽略） | 一致 |
| 激昂 (+1, +1, 斷奏) | ✅（弱） | ✅ | 論文不顯著 | 一致 |
| 不安 (0, −1, 斷奏) | ≈ | ❌ 論文「恐怖」是變大聲 | 論文不顯著 | **唯一不一致**：但論文把憤怒和恐懼合併，「變大聲」很可能來自憤怒；Juslin 傳統中恐懼是偏小聲。**維持程式現值**，在碩論列為限制 |

→ **結論：程式數值不需修改。** 另外 4 個線索（音量變化、奏法變化、時間變化、起音）論文沒有涵蓋，
仍沿用原預設值，以公開資料實測驗證（EMOPIA、VGMIDI、PercePiano「低／高能量」）。

### 6.4 碩論與計畫書的引用寫法

- **理論框架**：Juslin (2000) lens model；Juslin & Laukka (2003) 指出演奏與語音以相同聲學線索傳達情緒（摘要層級引用即可）。
- **線索方向**：依 Eerola, Friberg & Bresin (2013) 的實驗結果；速度、力度、奏法三項有實證，其餘線索沿用文獻常見方向並以資料驗證。
- **限制**：Eerola (2013) 將憤怒與恐懼合併為「恐怖」，無法分別兩者；本研究情緒評分以激昂程度（arousal）為主，此限制影響有限。
- 可補充（只確認摘要）：Bresin & Friberg (2011, *Cortex*, DOI 10.1016/j.cortex.2011.05.009）20 位演奏者為 5 種情緒調整速度、音量、
  奏法等 7 個變數，有分開憤怒與恐懼；若之後能取得全文，可用來補強「不安」一列。

## 7. 補查：5-3 練習歷程追蹤、6-3 MR 系統技術驗證（2026-11-17）

### 7.1 5-3 練習歷程追蹤

| 文獻 | 完整出處 | 用途與內容 |
|---|---|---|
| McPherson & Zimmerman (2011) | Self-regulation of musical learning: A social cognitive perspective on developing performance skills. In R. Colwell & P. Webster (Eds.), *MENC Handbook of Research on Music Learning* (Vol. 2, pp. 130–175). Oxford University Press. DOI 10.1093/acprof:osobl/9780199754397.003.0004 | **依據**：把 Zimmerman 自我調節三階段（預備→表現→自我反思）套到樂器學習；「監控、評估、調整自己的表現」是核心。→ 5-3 的定位：**練習紀錄＋進步曲線是支援學習者自我監控與自我反思的工具**。⚠️ 頁碼來自二手文獻，引用前核對 DOI |
| Bodily & Verbert (2017) | Review of research on student-facing learning analytics dashboards and educational recommender systems. *IEEE Transactions on Learning Technologies*, 10(4), 405–418. DOI 10.1109/TLT.2017.2740172 | **設計提醒**：回顧學生端學習儀表板，指出多數**缺乏成效評估、也缺少學習理論基礎**。→ 5-3 要用 McPherson & Zimmerman 的理論撐設計，也呼應 4-3（推薦系統）。⚠️ 篇數等細節來自二手描述 |
| Sokolovskis, Herremans & Chew (2018) | A novel interface for the graphical analysis of music practice behaviors. *Frontiers in Psychology*, 9. DOI 10.3389/fpsyg.2018.02292 | **最接近的前例**：Music Practice Browser 用 Disklavier 的 MIDI 練習紀錄，畫出練習段落圖、逐拍正確率圖、速度／力度演變圖；8 位鋼琴手（專家 2、中級 4、初學 2）練 Chopin Mazurka 1 小時，專家較多「反覆練順」的模式。→ 差異：它分析**單次練習過程**、對象是研究者與老師；本計畫追蹤**跨次練習的多面向分數**、對象是學習者本人 |

⚠️ **重要限制**：查不到「練習紀錄或進步視覺化本身能提升演奏能力」的對照實驗（市面 App 只有廠商宣稱）。
→ 5-3 寫法要保守：定位為「支援自我監控的工具」，**不宣稱它能提升學習成效**（也符合本計畫不招募學習者的原則）。

### 7.2 6-3 MR 系統技術驗證

| 文獻 | 完整出處 | 用途與內容 |
|---|---|---|
| Di Luca (2010) | New method to measure end-to-end delay of virtual reality. *Presence: Teleoperators and Virtual Environments*, 19(6), 569–584. DOI 10.1162/pres_a_00023 | **依據**：用兩個光感測器量 VR 的動作到畫面延遲；發現延遲可能隨動作頻率變化、不一定固定 → 6-3 要在不同拍速下分別量延遲 |
| Friston & Steed (2014) | Measuring latency in virtual environments. *IEEE Transactions on Visualization and Computer Graphics*, 20(4). DOI 10.1109/TVCG.2014.30 | **依據**：比較多種延遲量測法，結論是**影格計數類方法準確又不需特殊硬體** → 直接支持本計畫「用 240fps 慢動作拍攝量延遲」的做法 |
| Hackl & Anthes (2017) | HoloKeys – An augmented reality application for learning the piano. *Proceedings of the Forum Media Technology 2017*, CEUR Workshop Proceedings Vol. 2009 | **相關研究**：HoloLens＋鋼琴上的標記物定位，在真實琴鍵上標出下一個音；作者回報視野太小、追蹤不穩 → 支持本計畫把「疊合精度」列為驗證重點 |
| Rigby, Wünsche & Shaw (2020) | piARno – An augmented reality piano tutor. *Proc. 32nd Australian Conference on Human-Computer Interaction (OzCHI '20)*, 481–491. DOI 10.1145/3441000.3441039 | **相關研究**：AR 鋼琴教學系統，22 人使用者研究 |
| Wilson & Pfeiffer (2023) | Feedback in augmented and virtual reality piano tutoring systems: A mini review. *Frontiers in Virtual Reality*, 4, 1207397. DOI 10.3389/frvir.2023.1207397 | **相關研究**：AR／VR 鋼琴教學系統的回饋方式回顧，寫「國內外相關研究」AR/MR 類別時可當總覽 |
| Amm, Chandran, Engeln & McGinity (2024) | Mixed reality strategies for piano education. *Frontiers in Virtual Reality*, 5, 1397154. DOI 10.3389/frvir.2024.1397154（CC BY 4.0） | **相關研究**：頭戴式 MR 鋼琴教學策略，含手部追蹤視覺化 |

**對 6-3 的意義**：前人 AR 鋼琴系統多半做使用者研究，**很少回報量化的疊合誤差與延遲**（只查到少數學生專題或早期系統回報像素誤差，未列入）。
→ 本計畫 6-3 以量化技術驗證為主，可主張「補足前人少有的系統層級量測」；量測方法引用 Di Luca (2010)、Friston & Steed (2014)。

**未列入（查證不足）**：Pianow（香港大學 2017 學生專題）、Piano AR (2011)、FunPianoAR (2019)、KTH 手部視覺化論文（網站擋查證）。

## 8. 補查：2-1 鍵盤偵測、2-3 影片與 MIDI 對齊（2026-11-17）

### 8.1 修正：2-3 的方法不是 DTW

先前對照表寫 2-3 依據 Müller (2015) 的 DTW，但核對程式 `audio_midi_align.py` 後發現：本系統是
**抽出影片音軌的起音強度曲線（spectral flux），和 MIDI 音符起音曲線做交叉相關（cross-correlation），找一個固定時間差**。
因為影片與 MIDI 來自同一場演奏、只差起始點，不需要能處理變速的 DTW。→ 依據改為起音偵測文獻，Müller 只當音樂同步總論。

### 8.2 2-1 鍵盤偵測與校正

| 文獻 | 完整出處 | 用途與內容 |
|---|---|---|
| **Akbari & Cheng (2015)** | Real-time piano music transcription based on computer vision. *IEEE Transactions on Multimedia*, 17(12), 2113–2121. DOI 10.1109/TMM.2015.2473702 | **最接近的前例（已讀全文）**：claVision 以俯拍攝影機做視覺轉譜。鍵盤偵測流程：Hough 直線找四邊 → 單應性轉換校正成矩形 → 以「下 1/3 最亮、上 2/3 黑鍵數最多」挑出鍵盤 → **Otsu 二值化＋連通元件數黑鍵**。跟本計畫 2-1「以黑鍵亮度特徵＋Otsu 定位」做法高度相近，可直接引用為方法依據與比較對象 |
| Goodwin & Green (2013) | Key detection for a virtual piano teacher. *Proc. 28th International Conference on Image and Vision Computing New Zealand (IVCNZ 2013)*, 282–287. IEEE | 相關研究：網路攝影機畫面辨識琴鍵，容許鏡頭移動與琴鍵遮擋（後人摘要：Hough＋二值化）；⚠️ 只查到書目與二手描述 |
| Otsu (1979) | A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66. DOI 10.1109/TSMC.1979.4310076 | 依據：自動二值化門檻（本系統與 claVision 都用） |

**本計畫與前例的差異**：claVision 要求攝影機固定在鍵盤正上方，本計畫面對的是學習者自行拍攝、角度不一的影片，
因此 2-1 另外做「拍攝條件分析」並以 PianoVAM 官方角點驗證定位誤差——這是可以主張的延伸。

### 8.3 2-3 影片與 MIDI 時間對齊

| 文獻 | 完整出處 | 用途與內容 |
|---|---|---|
| **Bello et al. (2005)** | Bello, J. P., Daudet, L., Abdallah, S., Duxbury, C., Davies, M., & Sandler, M. B. A tutorial on onset detection in music signals. *IEEE Transactions on Speech and Audio Processing*, 13(5), 1035–1047. DOI 10.1109/TSA.2005.851998 | **依據**：起音偵測的經典回顧，spectral flux 是其中的標準方法 → 支撐「用起音強度曲線對齊」 |
| McFee et al. (2015) | librosa: Audio and music signal analysis in Python. *Proc. 14th Python in Science Conference (SciPy 2015)*, 18–24 | 依據（實作工具）：`librosa.onset.onset_strength`；⚠️ 結束頁碼只查到起始頁 18 |
| Müller (2015) | 見 1.7 | 音樂同步總論 |
| Koepke, Wiles, Moses & Zisserman (2020) | Sight to sound: An end-to-end approach for visual piano transcription. *Proc. IEEE ICASSP 2020*, 1838–1842. DOI 10.1109/ICASSP40776.2020.9053115 | 相關研究：從鋼琴演奏影片直接預測音符起音；說明「純視覺判斷按鍵時機」很難，支持本計畫改用**音訊對齊**的設計 |
| PianoVAM (Kim et al., 2025) | 見第 2 節 | 驗證資料；其 v1.1 版本曾修正部分影片與 MIDI 不同步的檔案，顯示對齊是實務上真實存在的問題 |

**未列入（查證不足或性質不同）**：OMAPS 資料集（手動對齊，只查到 GitHub）、R3／「Pay Attention to the Keys」（IJCAI 2025，作者未核對）、Suteparuk 學生報告、2020 ACM「Robust Piano Music Transcription」（作者未核對）。

## 9. 補查：1-1 指法資料前處理與特徵設計（2026-11-17）

先核對程式：1-1 的特徵包含音高差、時間、黑白鍵、和弦結構，以及 PianoPlayer 算出的建議指法／成本（`pig_pipeline.py`）；
資料增強依 `augment_data_markov.py`，是**忠實重現 Guan & Zhao 論文附錄的方法**——從 PIG 訓練集統計指法轉移機率，再生成合成序列。

| 文獻 | 完整出處 | 用途與內容 |
|---|---|---|
| **Guan, Zhao & Li (2022)** | Estimation of playable piano fingering by pitch-difference fingering match model. *EURASIP Journal on Audio, Speech, and Music Processing*, 2022, 7. DOI 10.1186/s13636-022-00237-8（CC BY 4.0）；預印本 arXiv:2108.09058 | **依據（原列「既有調查」，改為已查證）**：以音高差為核心特徵的指法模型，並提出 IFR 可彈性指標；**本專案的資料增強方法直接重現其附錄**（附錄見 arXiv 版）。⚠️ 期刊版與 arXiv 版標題、IFR 名稱、報告的提升幅度略有不同，引用以期刊版為主 |
| McFee, Humphrey & Bello (2015) | A software framework for musical data augmentation. *Proc. 16th International Society for Music Information Retrieval Conference (ISMIR 2015)*, Málaga | 依據：音樂資料增強的代表性框架（MUDA）；⚠️ 頁碼未查到 |
| Wen et al. (2021) | Wen, Q., Sun, L., Yang, F., Song, X., Gao, J., Wang, X., & Xu, H. Time series data augmentation for deep learning: A survey. *Proc. IJCAI 2021* (Survey Track), 4653–4660. DOI 10.24963/ijcai.2021/631 | 依據：序列資料增強的回顧，可說明「以統計模型生成合成序列」屬於常見的增強類別 |
| Musy, M. | *PianoPlayer*（開源軟體，MIT 授權）. https://github.com/marcomusy/pianoplayer（有 Zenodo DOI，撰寫時從 repo 徽章取得正確編號） | 依據（工具）：本專案的 PianoPlayer 成本特徵與對照公式來源；以軟體引用格式引用 |
| Ramoneda, Jeong, Nakamura, Serra & Miron (2022) | Automatic piano fingering from partially annotated scores using autoregressive neural networks. *Proc. 30th ACM International Conference on Multimedia (MM '22)*, 6502–6510. DOI 10.1145/3503161.3548372 | 相關研究：自回歸神經網路指法預測，並釋出由 MuseScore 樂譜整理的 ThumbSet 資料集 → 1-1 若要擴充訓練資料可參考 |
| Al Kasimi, Nichols & Raphael (2007) | A simple algorithm for automatic generation of polyphonic piano fingerings. *Proc. 8th International Conference on Music Information Retrieval (ISMIR 2007)*, Vienna, 355–356 | 相關研究：以動態規劃處理多聲部（和弦）指法，屬規則／最佳化派前例 |

→ 1-1 從 3 篇增為 7 篇（已查證 6、既有調查 1）。

## 10. 補查：5-1 空間標註與建議文字、6-1 MR 平台與效能基準（2026-11-17）

### 10.1 5-1 空間維度標註與建議文字

| 文獻 | 完整出處 | 用途與內容 |
|---|---|---|
| **Mayer (2009)** | Spatial contiguity principle. In R. E. Mayer, *Multimedia Learning* (2nd ed., Ch. 7, pp. 135–152). Cambridge University Press | **依據**：多媒體學習的「空間鄰近原則」——**文字放在對應圖像旁邊，學得比分開放好**（書中報告的中位數效果量約 d = 1.09；後續手冊中 22 項實驗全部支持）。→ 直接支撐 5-1「每個標註旁邊附一句建議」的圖文整合設計 |
| Dannenberg, Sanchez, Joseph, Capell, Joseph & Saul (1990) | A computer-based multi-media tutor for beginning piano students. *Interface – Journal of New Music Research*, 19(2–3), 155–173 | 相關研究（經典前例）：CMU 的 Piano Tutor，用樂譜追蹤解讀學生演奏、專家系統分析錯誤，並以樂譜圖形、影片、語音給予修正建議。⚠️ 書目來自作者實驗室網頁，未讀全文 |
| Sokolovskis, Herremans & Chew (2018) | 見第 7 節 | 相關研究：在樂譜位置上標示逐拍正確率的「Precision Map」，是「把問題標回樂譜」的前例 |
| Riley (2005) | Understanding piano playing through MIDI: Students' perspectives on performance analysis and learning. *American Music Teacher*, 54(6), 33–37 | 相關研究：學生透過 MIDI 分析自己的演奏。⚠️ 書目只從 Hamond et al. (2019) 的參考文獻取得，未查到原文 |

### 10.2 6-1 MR 平台、硬體效能基準與支援拍速

| 文獻 | 完整出處 | 用途與內容 |
|---|---|---|
| **Wessel & Wright (2002)** | Problems and prospects for intimate musical control of computers. *Computer Music Journal*, 26(3), 11–14（原發表於 NIME 2001） | **依據**：數位樂器「動作→聲音」反應的可接受上限約 **10 ms**、變動不超過 1 ms → 6-1 的 MIDI 傳輸延遲目標可以引用（注意：這是聲音回饋；MR 的畫面回饋門檻另以 van Vugt & Tillmann 等文獻比較） |
| Di Luca (2010)、Friston & Steed (2014) | 見第 7 節 | **依據**：6-1 的延遲基準測試方法（影格計數法） |
| **Molero, Schez-Sobrino, Vallejo, Glez-Morcillo & Albusac (2021)** | A novel approach to learning music and piano based on mixed reality and gamification. *Multimedia Tools and Applications*, 80(1), 165–186. DOI 10.1007/s11042-020-09678-9 | 相關研究：以 MR＋遊戲化學鋼琴的系統 HoloMusic XP。⚠️ 只讀到摘要片段 |
| Amm et al. (2024) | 見第 7 節 | 相關研究：頭戴式 MR 鋼琴教學策略 |

**寫法建議**：6-1 的「延遲門檻」可以分兩層引用——MIDI／聲音層用 Wessel & Wright 的 10 ms，畫面層用 van Vugt & Tillmann 的音樂家察覺範圍，再用 Di Luca、Friston & Steed 的方法實測。

## 11. 全文連結清單（2026-11-17 整理）

> 「可讀程度」：**全文**＝連結可直接讀全文（開放取用或作者公開版本）；**付費**＝出版社頁面，需學校權限；
> **書目**＝只有書目／摘要頁。DOI 連結（`https://doi.org/...`）會導向出版社頁面。
> 連結是 2026-11-17 查證時使用的網址，日後可能失效；失效時用 DOI 或書名搜尋。

### 階段 1：指法預測

| 文獻 | 連結 | 可讀程度 |
|---|---|---|
| Parncutt et al. (1997) | https://static.uni-graz.at/fileadmin/_Persoenliche_Webseite/parncutt_richard/Pdfs/PaSlClRaDe97_FingeringModel.pdf | 全文 |
| Jacobs (2001) | https://acnpsearch.tweb-dev.unibo.it/singlejournalindex/82968845 | 書目 |
| Sloboda et al. (1998) | https://doi.org/10.1037/0096-1523.24.1.185 | 付費 |
| Nakamura et al. (2020) | https://arxiv.org/pdf/1904.10237 | 全文 |
| Guan, Zhao & Li (2022) | https://doi.org/10.1186/s13636-022-00237-8（期刊，CC BY）；https://arxiv.org/pdf/2108.09058（預印本，含資料增強附錄） | 全文 |
| Hochreiter & Schmidhuber (1997) | https://doi.org/10.1162/neco.1997.9.8.1735 | 付費 |
| Vaswani et al. (2017) | https://arxiv.org/abs/1706.03762 | 全文 |
| Ramoneda et al. (2022) | https://eita-nakamura.github.io/articles/Ramoneda_PianoFingeringFromPartiallyAnnotatedScores_2022.pdf | 全文 |
| Al Kasimi et al. (2007) | https://archives.ismir.net/ismir2007/paper/000355.pdf | 全文 |
| McFee, Humphrey & Bello (2015) MUDA | https://www.ismir2015.uma.es/articles/228_Paper.pdf | 全文 |
| Wen et al. (2021) | https://www.ijcai.org/proceedings/2021/631 | 全文 |
| PianoPlayer（軟體） | https://github.com/marcomusy/pianoplayer | 程式碼 |

### 階段 2：影片指法辨識

| 文獻 | 連結 | 可讀程度 |
|---|---|---|
| Akbari & Cheng (2015) claVision | https://www.cs.uleth.ca/~cheng/papers/tmm2015.pdf | 全文 |
| Goodwin & Green (2013) | https://researchr.org/publication/GoodwinG13 | 書目 |
| Otsu (1979) | https://doi.org/10.1109/TSMC.1979.4310076 | 付費 |
| Hartley & Zisserman (2004) | ISBN 9780521540513（教科書，圖書館借閱） | 書本 |
| Zhang et al. (2020) MediaPipe Hands | https://arxiv.org/abs/2006.10214 | 全文 |
| PianoVAM (Kim et al., 2025) | https://arxiv.org/abs/2509.08800；資料集 https://huggingface.co/datasets/PianoVAM/PianoVAM_v1 | 全文 |
| Bello et al. (2005) | https://www.cs.bu.edu/fac/snyder/cs583/Literature%20and%20Resources/bello_onset_tutorial.pdf | 全文 |
| McFee et al. (2015) librosa | https://proceedings.scipy.org/articles/Majora-7b98e3ed-003.pdf | 全文 |
| Müller (2015) FMP | https://www.audiolabs-erlangen.de/resources/MIR/FMP/C3/C3.html（配套網站） | 部分 |
| Koepke et al. (2020) | https://doi.org/10.1109/ICASSP40776.2020.9053115 | 付費 |

### 階段 3：演奏表現與手部伸展

| 文獻 | 連結 | 可讀程度 |
|---|---|---|
| Raffel et al. (2014) mir_eval | https://archives.ismir.net/ismir2014/paper/000320.pdf | 全文 |
| Jabusch et al. (2004) | https://doi.org/10.1002/mds.10671 | 付費 |
| Repp (1995) | https://doi.org/10.1121/1.413065 | 付費 |
| PercePiano (Park et al., 2024) | https://europepmc.org/articles/PMC11450231；程式碼 https://github.com/JonghoKimSNU/PercePiano | 全文 |
| ASAP (Foscarin et al., 2020) | https://ir.webis.de/anthology/2020.ismir_conference-2020.66/；資料集 https://github.com/fosfrancesco/asap-dataset | 全文 |
| MAESTRO (Hawthorne et al., 2019) | （本次未記錄網址，以書名搜尋 ICLR 2019） | — |
| Juslin (2000) | https://doi.org/10.1037/0096-1523.26.6.1797 | 付費（APA） |
| Juslin & Laukka (2003) | https://psycnet.apa.org/doiLanding?doi=10.1037%2F0033-2909.129.5.770 | 付費（APA；台大可到館使用） |
| **Eerola, Friberg & Bresin (2013)** | https://pmc.ncbi.nlm.nih.gov/articles/PMC3726864/ | 全文 |
| EMOPIA (Hung et al., 2021) | https://arxiv.org/abs/2108.01374 | 全文 |
| VGMIDI (Ferreira & Whitehead, 2019) | https://arxiv.org/pdf/2103.06125 | 全文 |
| Boyle et al. (2015) | https://paskpiano.org/wp-content/uploads/2023/10/Boyle-Boyle-Booker-_APPCA-2015_Dec-2015.pdf | 全文 |
| Deahl & Wristen (2003) | https://paskpiano.org/principles-of-ergonomics-and-biomechanics/（二手整理；原文在 *American Music Teacher*） | 書目 |
| Wristen et al. (2006) | https://digitalcommons.unl.edu/musicfacpub/7 | 書目 |

### 階段 4：綜合診斷與個人化建議

| 文獻 | 連結 | 可讀程度 |
|---|---|---|
| Benetos et al. (2012) | https://openaccess.city.ac.uk/id/eprint/2094/ | 全文 |
| Fukuda et al. (2015) | https://zenodo.org/record/851129 | 書目 |
| Ewert et al. (2016) | https://archives.ismir.net/ismir2016/paper/000123.pdf | 全文 |
| Wang, Ewert & Dixon (2017) | https://webspace.eecs.qmul.ac.uk/s.e.dixon/pub/2017/WangEwertDixon-TASLP2017.pdf | 全文 |
| Hori et al. (2019) | https://dblp.org/rec/conf/ciss/HoriWS19 | 書目 |
| Pelánek (2016) | https://www.fi.muni.cz/~xpelanek/publications/CAE-elo.pdf | 全文 |
| Ramoneda et al. (2024) CIPI | https://ar5iv.labs.arxiv.org/html/2306.08480 | 全文 |
| Vygotsky (1978) | 書本（Harvard University Press） | 書本 |

### 階段 5：圖文整合回饋

| 文獻 | 連結 | 可讀程度 |
|---|---|---|
| **Hattie & Timperley (2007)** | https://www.uky.edu/~gmswan3/575/Hattie_Timperly_2007.pdf | 全文 |
| Mayer (2009) 空間鄰近原則 | https://www.cambridge.org/core/books/abs/multimedia-learning/spatial-contiguity-principle/B9B79EDC777C375C7ED410B82EF80247 | 付費 |
| Dannenberg et al. (1990) Piano Tutor | https://www.cs.cmu.edu/afs/cs/Web/People/rbd/bib-ptutor.html | 書目 |
| Sokolovskis et al. (2018) | https://www.frontiersin.org/articles/10.3389/fpsyg.2018.02292 | 全文 |
| Sadakata et al. (2008) | https://www.researchgate.net/publication/248906448_Real-Time_Visual_Feedback_for_Learning_to_Perform_Short_Rhythms_with_Expressive_Variations_in_Timing_and_Loudness | 書目 |
| Hamond et al. (2019) | https://www.anppom.com.br/revista/index.php/opus/article/view/opus2019c2526（頁面有 PDF 下載） | 全文 |
| Hamond et al. (2020) | https://doi.org/10.1386/jmte_00015_1 | 付費 |
| McPherson & Zimmerman (2011) | https://doi.org/10.1093/acprof:osobl/9780199754397.003.0004 | 付費 |
| Bodily & Verbert (2017) | https://doi.org/10.1109/TLT.2017.2740172 | 付費 |
| Jabusch et al. (2009) | https://doi.org/10.1016/j.humov.2008.08.001 | 付費 |

### 階段 6：MR 引導

| 文獻 | 連結 | 可讀程度 |
|---|---|---|
| van Vugt & Tillmann (2014) | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3911931/ | 全文 |
| Wessel & Wright (2002) | https://arxiv.org/abs/2010.01570 | 全文 |
| Di Luca (2010) | https://doi.org/10.1162/pres_a_00023 | 付費 |
| Friston & Steed (2014) | https://discovery-pp.ucl.ac.uk/1418958/1/Friston%20Latency%20Measurement%20b.pdf | 全文 |
| Molero et al. (2021) | https://doi.org/10.1007/s11042-020-09678-9 | 付費 |
| Amm et al. (2024) | https://www.frontiersin.org/articles/10.3389/frvir.2024.1397154/full | 全文 |
| Wilson & Pfeiffer (2023) | https://www.frontiersin.org/articles/10.3389/frvir.2023.1207397/full | 全文 |
| HoloKeys (Hackl & Anthes, 2017) | https://ceur-ws.org/Vol-2009/fmt-proceedings-2017-paper19.pdf | 全文 |
| piARno (Rigby et al., 2020) | https://doi.org/10.1145/3441000.3441039 | 付費 |
| Zhu et al. (2013) | https://www.cs.ucdavis.edu/~neff/papers/cav1477.pdf | 全文 |
| Yamamoto et al. (2010) | https://www.jstage.jst.go.jp/article/tvrsj/15/3/15_KJ00007408731/_article | 全文 |
| FürElise (Wang et al., 2024) | https://arxiv.org/abs/2410.05791 | 全文 |
| BACH (Jiao et al., 2025) | https://onlinelibrary.wiley.com/doi/10.1002/cav.70044 | 付費 |

### 設備與外部數據（非學術文獻）

| 項目 | 連結 |
|---|---|
| OptoFidelity 透視延遲量測 | https://mixed-news.com/en/quest-3-vision-pro-passthrough-latency-measurement/ |
| Vision Pro 台灣上市 | https://technews.tw/2024/12/03/vision-pro-in-taiwan/ |
| PianoVision | https://www.meta.com/experiences/pianovision/5271074762922599/ |
| Meta Quest 最低年齡 | https://roadtovr.com/meta-quest-age-limit-10-years/ |
| 琴鍵尺寸 | https://en.wikipedia.org/wiki/Musical_keyboard |

---

## 12. 補查：4-1 排序公式依據（2026-11-18）

| 文獻 | 完整出處 | 計畫中用途 | 備註 |
|---|---|---|---|
| Liu, Liu & Liu (2013) | Risk evaluation approaches in failure mode and effects analysis: A literature review. *Expert Systems with Applications*, 40(2), 828–838. DOI 10.1016/j.eswa.2012.08.010 | 4-1 排序公式：FMEA 風險優先數（嚴重度 × 發生頻率 × 偵測度）為類比依據；該文回顧 RPN 的已知限制（權重、尺度），支持本計畫做敏感度分析 | 書目已核對；只讀到摘要層級 |
| Duke, Simmons & Cash (2009) | It's not how much; it's how: Characteristics of practice behavior and retention of performance skills. *Journal of Research in Music Education*, 56(4), 310–321. DOI 10.1177/0022429408328851 | 4-1：練習成效最好的鋼琴學生會精確找出錯誤位置與來源並針對該處修正 → 支持「聚焦問題段落」 | ⚠️ 期刊頁面付費（403），策略細節來自二手整理；17 位鋼琴主修生、相關性研究，引用時寫保守 |
