# 指導教授任務報告（2026-10-20）：方向 1 子項 1-4（系統偵測指法準確度）首次取得可信數字

延續 `advisor_tasks_report_2026-10-14.md`——當時方向 1-4（系統偵測影片準確度：
按下的鍵盤＋對應的指法是否正確）標記為「⏸ 尚未開始」，已知最大障礙是
**沒有真正的 ground truth**：`video_fingering_system_plan_2026-09-20.md` §10
已經承認，現有系統拿來當「真實指法」比對基準的 `real_finger`，其實是
`pianovam_finger_prototype.py` 自己用 MediaPipe 手部骨架＋鍵盤幾何位置算出
來的偽標籤，從沒被獨立驗證過準不準，所以沒辦法回答「系統到底準不準」。

這次教授建議「現在應該有 skeleton 偵測系統可以直接偵測是哪根手指按鍵」，
使用者則擔心驗證準確度勢必要人工一支一支看影片校對、太花時間，想知道有
沒有更省力的做法。這份報告整理這次討論＋調查＋實際驗證的完整過程。

---

## 1. 釐清：老師建議的「skeleton 偵測系統」其實是現有方法，不是新方向

檢查 `pipeline.py`／`pianovam_finger_prototype.py` 後確認：本專案現有流程
本來就是「MediaPipe Hands 抽 21 點手部骨架關鍵點→取 5 個指尖 landmark
（index 4/8/12/16/20）→判斷哪個指尖落在哪個鍵位範圍內」，這正是「skeleton
偵測＋判斷哪根手指按鍵」。

**用這套方法驗證這套方法自己沒有意義**（circular）——現有的「真實指法」
偽標籤本身就是這套幾何演算法猜的，拿它當答案來打分數，測到的只是「模型
跟這套演算法的猜測吻合度」，不是「模型跟真實指法的吻合度」。真正卡住的
問題不是「要不要用 skeleton」，而是**需要一個獨立於這套演算法的 ground
truth 來源**。

## 2. 問題拆解：「按下哪個鍵」跟「哪根手指按」難度差很多

- **按下哪個鍵**：MIDI 本身就是精確的 ground truth（哪個音高、哪個時刻按
  下），配合已驗證過的音訊/MIDI 對齊（見 `advisor_tasks_report_2026-10-14.md`
  子項 1-1，誤差中位數只有 6.2ms），這部分幾乎不需要人工校對。
- **哪根手指按**：MIDI 完全不記錄是哪根手指彈的，只能靠影片——這才是真正
  困難、也是 §10 侷限的核心。

## 3. 查文獻／資料集現況（2026-10-20），發現關鍵進展

查了 arXiv/Zenodo/Hugging Face 上 PianoVAM 的最新狀態（本機 `pianovam_sample`
的 `README.md` 是舊版 v1.1 快取，`Fingering/` 當時還標「Coming Soon」），
確認 **PianoVAM 已經更新到 v1.2**，新增了兩個資料夾：

| 資料夾 | 內容 | 性質 |
|---|---|---|
| `Fingering/` | 106 筆錄音、105 萬+ 音符，演算法自動預測 | 偽標籤（跟本專案自己做的同性質）|
| **`Fingering_GT/`** | **11 筆錄音、1,800 個音符** | **人工標註，真正的 ground truth** |

兩者皆為 TSV 格式，欄位：`onset, key_offset, frame_offset, note, velocity,
hand, finger`。PianoVAM 論文（ISMIR 2025，`arXiv:2509.08800`）Table 3 描述
了這批人工 GT 的來源：對 10 首特定曲目的前 150 個音符人工標註，用來評估
他們自己「MediaPipe 骨架＋候選手指評分，模糊案例交給人工 GUI 選」這套
半自動演算法的精準度——論文報的數字是 **平均精準度 95.6%**，且明確指出
「大部分預測錯誤都發生在相鄰手指之間」。

授權：README 標示 **CC BY-NC-SA 4.0**（非商業用途、改作需同授權分享），
碩論使用沒有問題。下載方式：

```bash
huggingface-cli download PianoVAM/PianoVAM_v1 --repo-type dataset --local-dir ./PianoVAM_v1.2
# 或只抓需要的檔案：
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('PianoVAM/PianoVAM_v1', 'Fingering_GT/<record>.tsv', repo_type='dataset', local_dir='pianovam_sample')"
```

**意外發現**：PianoVAM 作者自己也做了一個標註輔助工具 **ASDF**
（`PianoVAM-Code` repo 的 `FingeringDetection/ASDF.py`，Streamlit 做的網頁
介面）——運作方式正是「演算法先猜、介面只把不確定的音符挑出來讓人標」，
跟我們討論過的「只標 onset 瞬間、演算法輔助確認」構想一致，而且是現成、
可參考怎麼寫或直接拿來用的工具，不用自己從零做。這點之後如果要幫使用者
自己拍的影片做標註，可以回頭研究。

## 4. 實際驗證：下載官方 GT，跑現有演算法，算出真實準確率

### 4.1 資料準備

用 `huggingface_hub` 下載 11 筆 `Fingering_GT` 標註檔。其中 6 筆
（2024-02-15_20-07-54、2024-02-17_21-44-37、2024-02-17_22-33-45、
2024-09-02_14-10-41、2024-09-04_19-52-57、2024-09-05_13-25-10）本機
`pianovam_sample/TSV`、`Handskeleton` 剛好已經有快取，另外 5 筆
（2024-02-15_21-40-43、2024-02-15_21-57-38、2024-02-22_11-58-09、
2024-03-11_22-23-29、2024-04-08_22-49-18）也已經有 `TSV`／`Handskeleton`
快取，`metadata.json` 的鍵盤四角點也都已經有——不需要額外下載大型影片檔，
省掉大量下載時間/硬碟空間。

### 4.2 跑現有的 `pianovam_finger_prototype.py`

對 5 筆尚未跑過的錄音執行既有腳本（不修改任何邏輯），得到全部 11 筆的
`*_finger_prototype.csv`（本專案演算法對每個音符的手別/指法/信心分數預測）。

### 4.3 新增比對腳本：`validate_finger_prototype_against_gt.py`

用 onset（容忍 5ms）＋ MIDI 音高對齊官方 `Fingering_GT` 跟本專案的預測，
逐音符比對手別/指法是否一致，輸出逐筆明細＋逐錄音摘要兩份 CSV。

### 4.4 結果

| 指標 | 數值 |
|---|---:|
| 對齊成功率（onset+音高都找得到對應預測） | 100%（1800/1800）|
| **左右手正確率** | **97.7%** |
| **指法完全正確率** | **87.0%** |
| 指法正確率（容忍相鄰一指） | 96.8% |
| 完全沒偵測到任何指尖落在目標鍵位的音符 | 15/1800（0.8%）|

逐錄音明細（最弱與最強案例）：

| 錄音 | 曲目 | 指法完全正確率 |
|---|---|---:|
| 2024-02-15_20-07-54 | Chopin, Grande Valse Brillante Op.18 | **74.7%（最弱）** |
| 2024-03-11_22-23-29 | Kapustin, Concert Etude No.6 | 94.7%（最強）|
| 其餘 9 筆 | — | 76.7%～93.0% 之間 |

**錯誤模式**：統計所有判斷錯誤的音符，`gt_finger → pred_finger` 最常見的
組合是 `5→4`（48次）、`4→3`（41次）、`2→1`（25次）、`3→2`（18次）、
`5→3`（18次）、`2→3`（16次）、`3→4`（15次）——**絕大多數錯誤都發生在相鄰
手指之間**，跟 PianoVAM 論文自己報告的錯誤模式完全吻合，不是本專案演算法
特有的毛病，是這類「指尖落在鍵位範圍」幾何判斷法本身的通病（手指互相遮擋
時，相鄰手指最容易被誤判成彼此）。

**信心分數是有效的風險訊號**：把音符依 `is_ambiguous`（信心 <0.8）切成兩組
比較——

| 分組 | 音符數 | 指法正確率 |
|---|---:|---:|
| 信心 ≥0.8（非ambiguous） | 1596 | 88.3% |
| 信心 <0.8（ambiguous） | 224 | 71.9% |

信心低的那組正確率明顯下降，證實現有的信心分數機制確實能反映預測可不可
信——最弱的蕭邦那筆錄音，ambiguous 比例高達 29.2%（其餘錄音平均約一成
出頭），正確率只有 73.4%，兩者對得上，不是隨機波動。**這代表之後如果要
把這套偵測結果接進正式流程，可以用信心分數當門檻，篩掉低信心的音符或
標記成「建議人工複核」，而不是全部音符一視同仁。**

## 5. 跟 PianoVAM 官方數字的比較，誠實看待可比性

容易混淆的三個數字，整理如下：

| 數字 | 誰的系統 | 跟誰比對 | 標準 |
|---|---|---|---|
| **87.0%** | 本專案 `pianovam_finger_prototype.py` | PianoVAM 官方人工標註 | 完全正確才算對 |
| 96.8% | 本專案 `pianovam_finger_prototype.py` | PianoVAM 官方人工標註 | 容忍相鄰一指 |
| **95.6%** | PianoVAM 官方自己的半自動演算法 | PianoVAM 官方人工標註 | 完全正確才算對 |

**同標準（完全正確）下可以直接比較的是 87.0% vs 95.6%**：PianoVAM 官方
演算法略勝一籌，但差距不算誇張，而且官方那套多了「不確定的 20% 音符交給
人工 GUI 挑」這一步，本專案這支是 100% 全自動、沒有人工介入，兩者本來就
不是完全公平的比較基礎。**誠實結論**：本專案自己重現的幾何演算法，水準
跟官方做法同一個檔次，不算差，但還有進步空間（尤其是信心分數低的那
~12% 音符）。

## 6. 已知限制

1. 這次驗證的是 `pianovam_finger_prototype.py` 這支腳本本身（鍵盤幾何用
   理論模型，未套用 `key_grid_refine.py` 的修正曲線），不是 `app.py`／
   `pipeline.py` 正式流程的每一個環節——如果正式流程有套用鍵盤切分修正，
   實際準確率可能更高，這點還沒有單獨驗證過。
2. 11 筆 GT 錄音跟本機原本已經分析過、用於方向 1-3／鍵盤自動偵測驗證的
   那 4 筆（`2024-09-04_17-02-04` 等）不重疊，是另外一批錄音。
3. 樣本雖然有 1,800 個音符，但只來自 11 位/首曲子的演奏者/作品，跟
   PianoVAM 論文一樣的侷限——音樂風格、彈奏速度、鏡頭角度的覆蓋範圍仍然
   有限，不代表所有演奏情境下都有這個準確率。
4. 最弱案例（蕭邦，74.7%）還沒有回去肉眼核對影片本身是否有特殊原因
   （例如快速反覆音需要多指準備動作，論文 §7 Discussion 也提到蕭邦
   Grande valse brillante 正是這種案例），這次只做到數字層級的分析。

## 7. 產出檔案

- `AI_fingering/validate_finger_prototype_against_gt.py`（新增）：比對腳本，
  可重複執行、之後 PianoVAM 若釋出更多 GT 可直接重跑。
- `AI_fingering/pianovam_sample/Fingering_GT/*.tsv`（新增，11 筆）：官方人工
  標註下載回來的原始檔。
- `AI_fingering/pianovam_sample/finger_prototype_vs_gt_summary.csv`（新增）：
  逐錄音準確率摘要。
- `AI_fingering/pianovam_sample/finger_prototype_vs_gt_detail.csv`（新增）：
  逐音符明細，含 gt/pred 手別指法，方便挑案例回去核對。
- `AI_fingering/pianovam_sample/outputs/*_finger_prototype.csv`（補齊 5 筆）：
  之前沒跑過的錄音這次補上。

## 8. 後續追加：下一步四項全部完成（2026-10-20 同日）

原本列的四項下一步，當天就接著做完了，整理如下。

### 8.1 肉眼核對蕭邦弱案例——找到真正根因：快速反覆音的「手指替換」

先用資料分析縮小範圍：蕭邦這筆 38 個錯誤音符裡，MIDI note=70 這個音
在 7.36~10.42 秒之間被反覆彈了 10 次（典型的快速反覆音技巧），GT 標註
顯示演奏者用 **3→2→1 輪流替換手指**（鋼琴技巧上常見的「手指替換」，
目的是讓同一個鍵可以彈更快），但系統**整段幾乎都判斷成拇指（finger 1）**，
10 次裡錯了 7 次。

下載該片段影片、擷取 onset=8.058s 的影格肉眼核對（`AI_fingering/
chopin_rapid_repeat_frame_onset8.06s.png`），清楚看到**實際按鍵的是中指
（finger 3，GT答案），拇指只是靠在鍵附近沒有按下**——但系統仍判斷成拇指。
原因：`detect_hand_finger_for_note` 的計分邏輯是「這個音符時間窗內，哪根
手指落在鍵位範圍內的影格數最多」；快速反覆時拇指幾乎全程靠在鍵附近（手
的支點），即使只是「靠近」沒有真的按下，累積的影格數仍然會超過真正按下、
但只停留一瞬間的那根手指，造成系統性誤判。

**更關鍵的發現**：這類錯誤的信心分數是 **confidence=1.000、
is_ambiguous=False**（完全不落在既有的「低信心」警示範圍內）——代表
現有的信心門檻機制對這類錯誤完全沒有偵測力，是獨立於信心分數之外的另一
種失誤模式。量化統計：這筆錄音裡「快速反覆音」（跟上一個同音高音符間隔
<0.3秒）正確率只有 **50%**（n=12），相較於非快速反覆音符的 **76.8%**
（n=138），差距明顯。

### 8.2 套用 `key_grid_refine.py` 鍵盤修正後重新驗證——效果很小，誠實記錄負面結果

下載全部 11 筆 GT 錄音的影片（共 1.66GB），對每筆取第一個可用影格跑
`key_grid_refine.refine_calibration_for_frame()`，用修正後的鍵位表重新
跑 `run_finger_detection`，再比對官方 GT（新增 `validate_finger_
prototype_with_key_refine.py`）：

| 指標 | 修正前 | 修正後 | 差異 |
|---|---:|---:|---:|
| 指法完全正確率（11筆平均） | 86.5% | 86.8% | **+0.4%** |

11 筆裡有升有降（最弱的蕭邦案例從 74.7%→77.3% 略有改善，但也有 3 筆
反而略降），**整體效果微乎其微**。這跟 8.1 的根因分析互相印證：指法判斷
的主要瓶頸是「手指遮擋/快速反覆時的時間動態」，不是鍵盤位置的像素級精度
——鍵盤修正能解決的是「鍵位判斷」這類空間問題，但「這一瞬間是哪根手指」
是時間/動作層面的問題，兩者不是同一個瓶頸，誠實記錄這是個負面結果，不用
再往這個方向投入更多資源優化指法準確度（鍵盤修正本身對方向 1-2 的鍵位
判斷仍然有效，只是對方向 1-4 的指法判斷幫助不大）。

### 8.3 研究 PianoVAM 的 ASDF 標註工具——不建議整套搬過來，但 UI 概念值得參考

下載原始碼（`PianoVAM-Code` repo `FingeringDetection/`）詳細讀過，結論：

- ASDF 是一條完整的 **8 步驟 Streamlit 工作流**（鍵盤校正→鏡頭畸變調整→
  刪除 Logic Pro Smart Tempo→跑 MediaPipe→自動候選指法評分→人工複核
  模糊音符→完整人工標註模式），跟 PianoVAM 自己的檔案/pickle 命名慣例
  緊密綁定，**不是能直接接進本專案的通用工具**——而且前面幾步（鍵盤校正、
  MediaPipe 擷取）本專案早就有自己驗證過、更成熟的版本
  （`keyboard_calibration.py`／`keyboard_auto_detect.py`／
  `video_hand_extractor.py`），不需要也不應該换成 ASDF 那套。
- **真正值得參考的是「Label」這一分頁的 UI 設計**：對每個被判定為「模糊」
  的音符，直接把內嵌影片播放器跳到那個音符的精確時間點
  （`st.video(file, start_time=frame_num/fps)`），同時畫出 piano-roll
  標出是哪個音，候選手指做成按鈕讓使用者一鍵選——**不用自己搜尋/拖拉
  影片進度，點幾下就能標完一個模糊音符**，正是之前討論過「只標 onset
  瞬間、演算法輔助確認」的具體實作範例。
- 本專案的 Gradio 技術棧（`app.py`／`learning_app.py`）跟 ASDF 用的
  Streamlit 不同，之後如果要做類似功能，建議**參考這個 UI 概念重新用
  Gradio 寫一個輕量版**（而不是改用 Streamlit 或整套搬 ASDF 過來），
  已知要做到的最小功能：讀 `is_ambiguous`／`is_rapid_repeat`（見 8.4）
  標記出來的音符清單→逐一跳到該時間點影格→顯示候選手指按鈕→存回
  修正結果。這次沒有實作，列為未來項目。

### 8.4 新增 `is_rapid_repeat` 風險旗標，接進 `pipeline.py` 報告

8.1 發現「快速反覆音」是信心分數完全偵測不到的獨立失誤模式，所以沒有
照原計畫「只是把既有信心門檻接進去」（那部分其實 `pipeline.py` 本來就
已經有：`scored = detail_df[detail_df["confidence"] >= min_confidence]`
早就用信心門檻篩選過 `match_rate`／`cost_diff` 的計算範圍，只是篩掉
多少筆是靜默的，使用者看不到），而是做了兩件更有意義的事：

1. **`pianovam_finger_prototype.run_finger_detection` 新增 `is_rapid_repeat`
   欄位**：跟上一個同音高音符的 onset 間隔 <0.3 秒就標記（門檻可調，見
   `RAPID_REPEAT_GAP_SEC`），純粹從 `notes` 本身的時間資訊算出來，不依賴
   手部偵測結果，計算成本幾乎是零。
2. **`pipeline.py` 的 `summary` 新增三個欄位**：
   - `n_low_confidence_excluded`：原本靜默排除的低信心音符數，現在明確
     報出來（讓使用者知道這份報告的 match_rate／cost_diff 其實只算了
     多少比例的音符，而不是全部）。
   - `n_rapid_repeat_notes`：這份影片裡有多少音符屬於快速反覆情境。
   - `rapid_repeat_match_rate`：這些音符單獨算出來的符合率，供對照——
     用 `(hand, onset)` 當 key 跟 `trans` 做 merge，避免左右手剛好
     onset 時間點撞在一起被誤配對。

**沒有改動既有的偵測演算法或 `match_rate`／`cost_diff` 的計算方式**，
純粹是多暴露資訊供人工複核/報告引用參考，風險低。用本機既有的一筆
PianoVAM 錄音（2024-03-27_11-49-04）端到端跑過 `pipeline.py` 全流程
確認不會崩潰、新欄位數字合理（1028 個音符裡 326 個因低信心被排除、
153 個屬於快速反覆，這兩者本身是獨立的分類，不互斥）。

**產出檔案**：
- `AI_fingering/validate_finger_prototype_with_key_refine.py`（新增）
- `AI_fingering/chopin_rapid_repeat_frame_onset8.06s.png`（新增，視覺證據）
- `AI_fingering/pianovam_sample/finger_prototype_key_refine_comparison.csv`
  （新增，鍵盤修正前後逐錄音比較）
- `AI_fingering/pianovam_finger_prototype.py`（修改：新增
  `RAPID_REPEAT_GAP_SEC` 常數、`run_finger_detection` 輸出多一欄
  `is_rapid_repeat`）
- `AI_fingering/pipeline.py`（修改：`summary` 多三個欄位，見上）

## 9. 真正還沒做的下一步

1. 之後要幫使用者標註自己拍的全新影片時，可以照 8.3 的方向寫一個 Gradio
   版「只標模糊/快速反覆音符」的輕量標註頁面。
2. 探索能不能用「音程/速度」特徵預先偵測快速反覆音段落，在模型推論或
   報告呈現時額外加權處理，而不是只被動標記出來——這次只做到標記，沒
   有嘗試修正演算法本身讓快速反覆音判斷更準。
