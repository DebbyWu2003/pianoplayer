# 鋼琴影片鍵盤／指法偵測文獻整理（2026-08-12）

## 背景與範圍

`advisor_discussion_2026-07-31.md` 的「方向二」已引用 Moryossef et al. 的
*At Your Fingertips* 作為「影片→指法」路線可行的主要前例。本篇是針對教授要求的
第三項任務，進一步、更完整地整理「鋼琴影片中鍵盤偵測／指法偵測」相關研究，
確認除了 *At Your Fingertips* 之外還有哪些人做過類似的事，以及各自用什麼技術、
資料規模、準確度，作為方向二（影片偵測 + BiLSTM 建議指法 + 手掌大小打分）規劃
時的技術參照。

檢索方式：以「piano fingering video detection」「piano keyboard key detection
computer vision」「piano hand pose dataset」「MediaPipe piano fingering」等關鍵字
搜尋 2015～2026 年的論文與資料集，優先納入有公開資料集或量化準確度數字的工作。

---

## 1. 純視覺「按鍵偵測」（不含指法，只判斷哪個鍵被按下）

這條路線比指法辨識更早出現，技術上也相對成熟，是後續指法研究常借用的前置步驟。

- **Suteparuk (Stanford CS231A project), *Detection of Piano Keys Pressed in
  Video***：用 Hough transform + 二值化定位琴鍵邊界，再用逐鍵的影像變化偵測按鍵，
  對俯拍/側拍畫面做過測試，指出正上方俯拍時「按下的鍵幀間變化很小，難以偵測」的
  核心限制——這一點與 `advisor_discussion.md` 建議「按鍵時機交給 MIDI/音訊、影片
  只負責判斷手指」的立場一致，是很早期就被指出的已知痛點。
- **Real-Time Piano Music Transcription Based on Computer Vision**（Akbari &
  Cheng）：結合 Sobel 邊緣偵測＋CNN 判斷琴鍵是否被按下與力度，是「純視覺音樂轉譜」
  的代表工作之一，同樣是鍵盤定位＋逐鍵狀態分類的兩段式架構。
- **Pay Attention to the Keys: Visual Piano Transcription Using Transformers**
  （2024，arXiv:2411.09037）：用 Transformer 架構直接從鍵盤影像序列做視覺轉譜，
  在 MAESTRO 資料集的影片版本上訓練/評估，是這條路線目前技術上最新的做法，
  但仍只判斷「哪個鍵被按」，不含指法。

**共同結論**：鍵盤定位＋按鍵偵測本身已有十年以上的研究積累，且技術路徑相對收斂
（邊緣/幾何定位鍵盤 → CNN 或 Transformer 判斷按鍵狀態）。純視覺判斷按鍵時機的
可靠度上限，一直受「俯拍時按下瞬間畫面變化小」這個物理限制影響，這也是
`advisor_discussion.md` 建議改用 MIDI/音訊做 ground truth、影片只負責手指辨識的
主要依據，這份調查沒有找到能推翻此結論的新方法。

---

## 2. 影片指法萃取（含手指辨識，非只判斷按鍵）

- **At Your Fingertips: Extracting Piano Fingering Instructions from Videos**
  （Moryossef et al., 2023, arXiv:2303.03745）：`advisor_discussion.md` 已詳細
  引用，這裡補充定位——這是目前唯一「從真實教學影片端到端萃取指法標註、且公開
  大規模資料集」的工作。核心技術是兩階段手部偵測（先偵測手再抓姿態，避開手肘
  不入鏡導致全身 pose estimation 失效的問題）＋GAN 跨場域微調（讓在乾淨資料上
  訓練的姿態模型適應真實教學影片的畫質/角度落差）。key/finger 對應 F1 達 97%，
  從 90 支影片萃取出約 15 萬個音符，是目前最大的鋼琴指法影片資料集；用這批資料
  微調指法預測模型後 match rate 提升到約 73.6%，超過純樂譜 SOTA。是這個方向的
  標竿工作，方法論值得直接參考。
- **PiAnnotate: A Web Annotation Tool for Piano Fingering, with a Diagnostic
  Probe**（2026，arXiv:2605.23982）：不是偵測模型，而是一套讓人工標註指法更快、
  更一致的網頁工具，並附一個「診斷探針」檢查標註品質。跟本專案較無直接技術重疊，
  但反映了一個和 `experiment_report.md` 的「多標註者一致性天花板」呼應的問題
  意識：指法標註本身的可信度/一致性，是這整個研究領域共同要面對的資料品質議題。

---

## 3. 大規模「手部動作」影片資料集（鍵盤鄰近但目標略有不同）

這兩個是 2024～2025 年新出現、規模遠超過 PIG 與 *At Your Fingertips* 的資料集，
值得特別注意，但要留意它們的核心任務跟「指法標註」並不完全相同。

- **PianoMotion10M**（ICLR 2025 Spotlight, arXiv:2406.09326）：116 小時俯拍鋼琴
  演奏影片，一千萬筆手部姿態標註，是目前規模最大的鋼琴手部動作資料集。但其
  benchmark 任務是「手動作生成」（從音訊生成手部動作動畫，用於教學動畫/虛擬手
  引導），評估指標是動作相似度/流暢度，**不是逐音符的指法（1-5指）分類**——
  跟方向二要的「這個音是哪根手指彈的」不是同一個任務，但其資料規模與俯拍手部
  姿態標註方法，對方向三（即時虛擬手引導）的「動作生成」子問題反而更直接相關，
  值得跨方向參考。
- **PianoVAM: A Multimodal Piano Performance Dataset**（2025，arXiv:2509.08800）：
  10 位業餘演奏者、106 段演奏、約 21 小時，單一俯拍攝影機（1080p/60fps），
  同步收錄影片／音訊／MIDI／手部關鍵點／**指法標籤**。指法標籤的產生方式是半自動：
  先用 MediaPipe Hands 抓手部關鍵點，再依「指尖落在該音符對應鍵位範圍內的幀數」
  算出候選指法，無歧義的直接自動標註，有歧義（多候選或無候選）的才交給人工用
  自建 GUI 工具覆核。跟人工覆核後的 ground truth 比對，自動演算法平均準確率
  **超過 95%**（多數錯誤發生在鄰近手指之間），但約 13% 的音符完全沒有候選、
  5.1% 有多個候選需要人工介入。**這是目前對「MediaPipe 關鍵點 → 指法自動標註」
  這條技術路徑準確度最直接的量化參考**，跟 `advisor_discussion.md` 建議的
  「MediaPipe 現成手指辨識＋MIDI 對齊按鍵時機」路線高度一致，且提供了一個具體的
  可達成準確度基準（~95%，非 100%）。

---

## 4. 技術路徑總表

| 工作 | 年份 | 任務 | 鏡位 | 按鍵時機來源 | 指法怎麼來 | 規模 | 準確度 |
|---|---|---|---|---|---|---|---|
| Suteparuk | ~2015 | 按鍵偵測 | 俯拍/側拍 | 純視覺 | 無 | 小規模 demo | 未量化，指出俯拍盲點 |
| Pay Attention to the Keys | 2024 | 按鍵偵測（視覺轉譜） | 側拍為主 | 純視覺 | 無 | MAESTRO | 未在本次調查中取得精確數字 |
| At Your Fingertips | 2023 | 指法萃取 | 教學影片，多角度 | 影片對齊實際演奏 | 兩階段手部偵測＋GAN 域適應 | 90 支影片／15 萬音符 | key/finger F1 97%；微調後 match rate ~73.6% |
| PianoMotion10M | 2025 | 手部動作生成 | 俯拍 | 不適用（生成任務） | 姿態標註（非 1-5 指分類） | 116 小時／1000 萬姿態 | 動作相似度指標，非指法準確率 |
| PianoVAM | 2025 | 多模態資料集＋半自動指法標註 | 俯拍 | MIDI（同步錄製） | MediaPipe 關鍵點＋鍵位範圍比對 | 21 小時／106 段 | 自動標註準確率 >95%（對比人工覆核） |

---

## 5. 對方向二規劃的具體啟示

1. **「MIDI/音訊定按鍵時機、影片只管手指」這個既有建議，現在有更具體的量化支持**：
   PianoVAM 證實了這條路線的自動標註準確率可以做到 95% 以上，是一個實際可達成、
   而非樂觀假設的數字，方向二的 MVP 可以直接把「~95% 自動標註準確率、其餘交由
   人工複核」設為合理的目標基準，而不必自己從零建立信心。
2. **鍵盤定位＋按鍵偵測是已解決度較高的子問題**，不需要自己重新發明，可以直接
   沿用 Suteparuk／視覺轉譜類工作的鍵盤幾何定位方法做初始鍵盤校正，把研究精力
   留給「手指辨識＋跟 BiLSTM 建議指法比對打分」這個更有貢獻空間的部分。
3. **PianoMotion10M 的俯拍手部姿態資料，對方向三的「即時虛擬手引導」動作生成
   子問題比對方向二更直接相關**，如果之後要做方向三的 AR-lite 原型，這個資料集
   /baseline 值得回頭參考，可以在論文中把方向二、三的文獻回顧適度互相引用。
4. **仍然沒有找到「結合手掌大小做個人化指法打分」的既有工作**——PianoVAM／
   *At Your Fingertips* 都聚焦在「偵測到的指法標籤」本身，沒有再往下用手掌尺寸
   去做可及性過濾或舒適度打分。這與 `advisor_discussion.md` 原本的判斷一致，
   代表「BiLSTM 建議指法 + 偵測到的手掌大小 → 物理可及性複核與打分」仍然是這個
   題目上一個沒有被做過、可以站得住的差異化貢獻點。

---

## Sources

- [Detection of Piano Keys Pressed in Video (Suteparuk, Stanford CS231A)](https://stacks.stanford.edu/file/druid:bf950qp8995/Suteparuk.pdf)
- [Real-Time Piano Music Transcription Based on Computer Vision](https://www.cs.uleth.ca/~cheng/papers/tmm2015.pdf)
- [Pay Attention to the Keys: Visual Piano Transcription Using Transformers (arXiv:2411.09037)](https://arxiv.org/pdf/2411.09037)
- [At Your Fingertips: Extracting Piano Fingering Instructions from Videos (arXiv:2303.03745)](https://arxiv.org/pdf/2303.03745)
- [PianoMotion10M: Dataset and Benchmark for Hand Motion Generation in Piano Performance (arXiv:2406.09326)](https://arxiv.org/abs/2406.09326)
- [PianoVAM: A Multimodal Piano Performance Dataset (arXiv:2509.08800)](https://arxiv.org/html/2509.08800v1)
- [PiAnnotate: A Web Annotation Tool for Piano Fingering, with a Diagnostic Probe (arXiv:2605.23982)](https://arxiv.org/pdf/2605.23982)
- [Visual motion analysis of the player's finger (arXiv:2303.12697)](https://arxiv.org/pdf/2303.12697)
