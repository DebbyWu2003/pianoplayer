# 計劃書：把「聲音」與「情緒表現」納入評分（2026-10-29 撰寫，尚未開始實作）

> **這份文件給誰看**：之後要實作的 Claude（或任何接手的人）。使用者希望之後只要說一句
> 「照 `docs/audio_expression_scoring_plan_2026-10-29.md` 做 Phase X」，就能直接開工，不用再
> 重新解釋背景。所以這裡把背景、決策、檔案、函式介面、驗收標準、何時停下來問使用者，
> 都寫清楚了。
>
> **相關文件**：
> - `docs/related_work_survey_2026-10-29.md`：相關研究調查。§3 F3 和 §4 說明了為什麼要做這件事，
>   以及最接近的競爭研究（Li 2026 Sci Rep）。
> - `docs/expressive_decode_report.md`：既有的 arousal 研究，以及 VGMIDI 驗證結果。

---

## 0. 給執行者的工作規則（每個 Phase 開始前都要先讀）

1. **先讀再改**：每個 Phase 開工前，先讀該 Phase「會動到的檔案」列出的程式。
   這份計劃是 2026-10-29 寫的，程式之後可能有變動；**以當下的程式為準**，
   發現跟計劃描述不一致時，在 Phase 報告裡記下差異。
2. **沿用專案慣例**：
   - 程式放在 `AI_fingering/` 這一層，用扁平 import（`from pipeline import analyze`），**在 `AI_fingering/` 裡執行**。
   - 檔頭用中文 docstring，寫「背景／方法／⚠️ 已知限制／用法」。
   - 沒有實證基礎的門檻值要在常數旁邊註明「起始值，待校準」，參考 `learning_gate.py`
     的 `PASS_THRESHOLD_MATCH_RATE` 寫法。
   - 樣本太少時回傳 `None` 或 `insufficient_data`，不要硬給分數。
3. **不破壞既有介面**：
   - `pipeline.analyze()`、`learning_gate.evaluate_attempt()`、`score_against_reference()`、
     `read_midi_as_notes()` 已經有其他呼叫端。**只能加新欄位、新的可選參數（預設維持舊行為）**，
     不能改名、刪欄位或改回傳型別。
   - `reference_fingering.json` 只能加欄位，舊檔要能繼續讀。
4. **執行環境**：
   - 使用者主要在 Windows 用 `C:\pianoplayer\AI_fingering\.venv\Scripts\python.exe`；目前這台 Mac 也有一份。
   - 新增套件前先確認 venv 裡有沒有。要裝新套件（尤其是 torch 這種大套件），**先問使用者**。
   - 新套件寫進 `requirements.txt` 的註解區塊，不要重新 freeze 整份。
5. **每個 Phase 結束時要做的事**：
   - 在 `tests/` 加單元測試，並跑過 `pytest`。
   - 在 `docs/` 寫一份 `audio_expression_phaseX_report_YYYY-MM-DD.md`，內容包括：
     做了什麼、數字、負面結果、已知限制、跟計劃的差異。
   - 把報告加進 `README.md` 的「報告索引」。
   - 回到本文件 §9 的進度表打勾，並寫上日期。
6. **不要自己 commit**，除非使用者要求。
7. **什麼時候要停下來問使用者**：只在本文件標 🛑 的地方。其他決策都有寫「預設值」，
   使用者沒有另外指定就照預設做，並在報告裡說明採用了預設。

---

## 1. 背景：目前的評分只看指法

| 現況 | 位置 |
|---|---|
| 過關只看 `match_rate`（實際指法 vs 練習譜指法的符合率），門檻 0.5 | `learning_gate.py` |
| 報告呈現符合率、負擔差、移動距離、手掌大小 | `app.py` 約 L455–510 |
| MIDI 有讀 velocity，但 `pipeline.analyze()` 最後回傳的 `detail_df` **沒有帶 velocity 和 offset**（只在中間的 `detail` 有） | `pipeline.py` [5/7]、[6/7] |
| `read_midi_as_notes()` **不讀踏板（CC64）**，`frame_offset` 直接等於 note_off | `midi_note_reader.py` |
| 練習譜基準 `reference_fingering.json` 只有 `pitch`、`time`、`finger` 三個欄位 | `transcribe_notes.py` L400 附近 |
| 已經有 LCS 音高對齊 `_align_by_pitch()`，可以直接拿來做演奏↔樂譜的逐音對齊 | `learning_gate.py` |
| 影片音軌已經用 librosa 抽出來了，但只拿來對齊時間 | `audio_midi_align.py` |
| 樂譜端的 valence/arousal 是規則式估計。VGMIDI 驗證：**arousal r ≈ +0.20（74% 的曲子方向正確），valence ≈ 0（無效）** | `expression_analysis.py`、`expressive_decode_report.md` §3 |
| 逐音的局部 arousal（速度、力度、音程、斷奏）已經實作了 | `expressive_pipeline.compute_local_arousal()` |
| PIG 檔案有 `onset_vel`，但**沒有力度記號、圓滑線、踏板** | `pig_pipeline.py` |

**目標**：
- 在現有的指法評分之外，再加兩個評分維度：
  - **「聲音表現」**（Part A）：正確性、節奏、力度控制、奏法。
  - **「情緒表現」**（Part B）：表情跟想表達的情緒一不一致。
- 每個分數都要附上**可以照著改的具體建議**。
- 研究上最有價值的是 **Phase A4「指法 → 聲音」的連結分析**：這是 Li 2026 等競爭研究沒做的。

---

## 2. 整體設計原則（已經決定，不用再討論）

1. **先用 MIDI，音訊放到最後**：使用者本來就要上傳 MIDI，MIDI 的 velocity、onset、offset、CC64
   比從音訊推估準得多，不需要任何新模型。只有影片、沒有 MIDI（原聲鋼琴）的情況放在 Phase A7（選做）。
2. **評「相對」而不是「絕對」**：不同鍵盤的 velocity 曲線差很多，所以力度類指標盡量用
   「曲子內部的相對變化」（標準差、對比、跟樂譜目標的相關性），不要用絕對的 velocity 值。
3. **分數一定要能拆開看**：不做一個黑箱總分。報告分項呈現（指法／正確性／節奏／力度／奏法／情緒），
   總分只是加權平均，權重寫成常數。
4. **情緒評的是「一致性」，不是「對不對」**：音樂詮釋沒有標準答案。系統評的是
   「你想表達 X，你的速度、力度、奏法線索有沒有往 X 的方向走」（Juslin lens model）。
5. **情緒分數預設不參與過關**：只當回饋。是否要納入過關見 🛑 決策 D3。
6. **valence 不從樂譜自動推**：VGMIDI 驗證已經證明規則式 valence 無效。目標情緒的 valence 只能由
   **使用者選**，系統只自動推 arousal。

---

## 3. 需要使用者決定的事項（都有預設值）

| 編號 | 決策 | 預設值（使用者沒指定就用這個） | 何時需要 |
|---|---|---|---|
| D1 | 聲音總分各子項的權重 | 正確性 0.35、節奏 0.30、力度 0.20、奏法 0.15 | Phase A5 |
| D2 | 過關規則要不要加聲音條件 | 維持 `match_rate ≥ 0.5`，**另外加**「音符正確率 F1 ≥ 0.8」才過關；其他聲音分數只當回饋 | Phase A5 |
| D3 | 情緒分數要不要參與過關 | **不參與**，只當回饋 | Phase B5 |
| 🛑 D4 | 要不要裝 torch／音訊轉譜模型（Phase A7） | 先不做；要做時先問使用者 | Phase A7 |
| D5 | 人為驗證要怎麼做（Phase A6、B4） | **預設不找外部受試者**（2026-10-29 跟使用者確認過：找真人有困難）。改用公開資料集和使用者本人錄音，見 A6-3（PercePiano）、A6-4（職業 vs 業餘）、A6-5（自錄好／壞版本）、B4-2（自錄不同意圖）。老師評分、聽者實驗降為選做（A6-6、B4-4），使用者主動提才做。**2026-11-12 更新：取消使用者自錄（A6-5、B4-2），只做公開資料驗證（A6-3、A6-4），見 §11** | Phase A6、B4 |
| D7 | ~~使用者自錄的曲目清單~~ | **2026-11-12 取消**：自錄驗證不做了，不再需要曲目清單（見 §11） | — |
| D6 | 情緒類別 | Juslin 的 5 類：快樂、悲傷、溫柔、憤怒（激昂）、恐懼（不安），再加「不指定」（只評 arousal 曲線跟隨度） | Phase B2 |

---

## 4. Part A：聲音評分

### Phase A0：前置確認（約半天，只讀不改）

逐項確認，結果寫進 Phase A0 報告：

1. **PIG 的 `onset_vel` 是真實演奏力度還是常數**：抽 10 首統計 velocity 分布。
   如果大多是常數，就代表 PIG 不能當「力度目標」，只能用樂譜記號或參考演奏。
   這個結果會影響 A3 的力度目標來源。
2. **`reference_fingering.json` 的 `time` 是什麼**：確認它是量化後的理想時間（秒），
   還是原始 PIG 時間。它決定節奏比對的基準。
3. **PianoVAM 的 MIDI 有沒有 CC64 踏板事件**：抽 5 個檔案用 mido 統計。
4. **找 3 組可以端到端測試的素材**，記下路徑：
   - PianoVAM 影片＋MIDI＋官方指法 GT（之前 `validate_finger_prototype_against_gt.py` 用過）。
   - 一首 PIG 曲子已經產生的練習譜和 `reference_fingering.json`。
     沒有的話，跑 `transcribe_notes.py --piece-id 17` 產生。
5. 確認 venv 裡有沒有 `librosa`、`scipy`、`mido`、`music21`。

**驗收**：報告列出 5 項的答案。如果第 1 項的結果是「PIG velocity 不能用」，
A3-3 的力度目標就照「替代方案」寫的做。

### Phase A1：演奏資料層（讓下游拿得到完整的演奏資訊）

**會動到的檔案**：`midi_note_reader.py`、`pipeline.py`、`transcribe_notes.py`。

1. **`midi_note_reader.py`**：
   - 新增 `read_midi_pedal(midi_path) -> list[tuple[float, float]]`，回傳 CC64 ≥ 64 的區間
     （開始秒、結束秒）。
   - `read_midi_as_notes()` 加可選參數 `with_pedal: bool = False`。開啟時，用踏板區間延長
     `frame_offset`：如果音符在踏板踩下時放開，就延到踏板放開的時間。
     預設 False，維持舊行為。
   - 順便修正：同一個音高還沒放開又再按下時，現在的 `open_notes` 會覆蓋前一個音。
     改成先把前一個音結束掉。**這是行為修正，要在報告裡註明**，並確認既有驗證數字
     （例如 `validate_audio_midi_align.py`）沒有明顯變化。
2. **`pipeline.py`**：
   - `detail_rows` 多帶 `velocity`、`key_offset`、`frame_offset` 三個欄位。從 `detail_valid`
     用同樣的 `hand_rows` 排序接回來，作法跟 `is_rapid_repeat` 一樣。
   - 回傳的 dict 多一個 `"pedal": [...]` 鍵。
3. **`transcribe_notes.py`**：`reference` 的每個音多存：
   - `duration`（秒）。
   - `beat`（量化後的拍點位置）。
   - `measure`（小節號，music21 量化後拿得到的話）。
   舊檔沒有這些欄位時，下游要能退回只用 `time`。

**測試**：`tests/test_midi_note_reader.py`，用 mido 動態產生小 MIDI 測踏板延長和同音重按。
**驗收**：`pipeline.analyze()` 舊的呼叫方式結果不變，只是多了欄位。

### Phase A2：演奏 ↔ 練習譜逐音對齊

**新檔案**：`performance_alignment.py`。

```python
def align_performance_to_reference(detail_df, reference, *, chord_tol_s=0.05) -> dict:
    """回傳：
      pairs: DataFrame[hand, user_idx, ref_idx, pitch, perf_onset, ref_time, ref_beat,
                       velocity, perf_duration, ref_duration, real_finger, ref_finger]
      missed: DataFrame（參考有、使用者沒彈到）
      extra:  DataFrame（使用者多彈、或彈錯的音）
      per_hand: {hand: {n_ref, n_user, n_pairs}}
    """
```

- **對齊方法**：直接 import `learning_gate._align_by_pitch`，不要複製一份。
  先在 `learning_gate.py` 裡加一行註解，說明 `performance_alignment` 也用到它。
- **和弦的問題**：同時按下的音，演奏時先後順序會亂。對齊前先把 onset 差小於 `chord_tol_s`
  的音視為同一組，組內依音高排序。演奏端和參考端都要這樣處理。
- **左右手**：用影片判斷的 `hand` 分手對齊，作法跟 `score_against_reference()` 一致。
- **之後的升級**（不是這次的範圍）：如果 LCS 在多錯音的情況下表現不好，可以改用 `parangonar`
  （pip 套件，DualDTWNoteMatcher）。要換的話先在 Phase 報告裡記錄 LCS 的失敗案例。

**測試**：人工造出「漏 1 個音、多 1 個音、1 個錯音、和弦順序顛倒」的序列，
確認 pairs、missed、extra 都正確。

### Phase A3：聲音指標

**新檔案**：`sound_metrics.py`。每個函式回傳 `dict(raw=..., score_0_100=..., n=..., notes_zh=[...])`；
樣本不夠時 `score_0_100=None`。
所有門檻常數集中放在檔案開頭，並註明「起始值，待 A6 校準」。

#### A3-1 音符正確性 `note_accuracy(alignment)`

- precision = pairs ÷ 使用者彈的音數；recall = pairs ÷ 參考音數；F1。
- 分數 = F1 × 100。
- 建議：列出漏音、錯音最集中的 3 個時間點（換成「分:秒」格式，跟 `app.py` 一致），
  例如「1:23 附近漏了 3 個音」。

#### A3-2 節奏 `timing(alignment)`

1. **整體速度**：用 Theil–Sen 穩健迴歸（`scipy.stats.theilslopes`）擬合
   `perf_onset ≈ a × ref_time + b`，a 就是整體速度比。
   a 只報告不扣分，因為練習時放慢是正常的。
2. **局部速度曲線**：用滑動視窗（8 個 pair）各自擬合斜率。速度穩定度 = 局部斜率的變異係數（CV）。
3. **逐音時間偏差**：扣掉局部速度後的殘差（毫秒）。指標是 median |residual|。
4. **平均度**：參考裡時值相同的連續音群（例如 16 分音符音階），計算演奏 IOI 的 CV。
   這是學音階時老師最常講的「顆粒不均勻」。
5. **分數**：
   - `100 × clip(1 − median_abs_ms / TIMING_MS_BAD, 0, 1)`，起始值 `TIMING_MS_BAD = 120`。
   - 跟速度穩定度、平均度分數做加權平均。
6. **建議範例**：「第 12–14 小節越彈越快（局部速度 +18%）」、
   「右手 16 分音符不平均（IOI 變異 23%，建議 < 10%）」。

> ⚠️ 不要把 rubato 都當成錯誤。如果 B 部分的使用者選了「悲傷／溫柔」，A3-2 的速度穩定度權重
> 要降低，或在報告裡註明「這段速度變化可能是刻意的表情處理」。這個規則寫成常數 `RUBATO_TOLERANT_EMOTIONS`。

#### A3-3 力度控制 `dynamics(alignment, reference)`

1. **平均度**：時值相同的連續音群裡，velocity 的標準差。
2. **旋律突出（聲部平衡）**：
   - 同一時刻（和弦組）有多個音時，右手最高音的 velocity − 其餘音的平均 velocity。
   - 預期 > 0。
   - 分數依「> 0 的比例」和平均差值計算。
3. **力度幅度**：整首 velocity 的 p90 − p10。太小代表「平」，只回饋，不扣太多分。
4. **跟樂譜目標的符合度**（只有拿得到目標時才算）：
   - **目標來源 1**：MusicXML 有力度記號 → `expression_analysis` 的 `dynamics_level`，
     計算逐小節 Spearman(目標, 演奏平均 velocity)。
   - **目標來源 2**：A0 確認 PIG velocity 是真實演奏 → 計算逐小節 Spearman(PIG velocity, 演奏 velocity)，
     把 PIG 那份當成「一位參考演奏者」。
   - **替代方案**（兩種都沒有）：跳過這一項，報告寫「這首曲子沒有力度目標，只評平均度與聲部平衡」。
5. **建議範例**：「旋律音沒有比伴奏大聲（只有 41% 的和弦旋律音較突出）」、
   「整首力度變化很小（velocity 只差 14），可以嘗試更明顯的強弱對比」。

#### A3-4 奏法與踏板 `articulation(alignment, pedal)`

1. **legato 比例**：同一手相鄰音，(前音 key_offset − 後音 onset) ÷ IOI。> 0 代表重疊（圓滑），< 0 代表斷開。
2. **跟參考比較**：參考有 `duration` 時，比較演奏 gate ratio 和參考 gate ratio 的相關性。
3. **踏板**（實驗性質，只當回饋）：
   - 踏板覆蓋率。
   - 「混濁風險」：踏板區間內累積發聲的音，用 `expression_analysis._dissonance_score()` 算不協和度，
     超過門檻的區間列出來。
4. **建議範例**：「第 5 小節踏板沒換，和聲混在一起」。

> ⚠️ PIG 沒有圓滑線和踏板標記，所以 A3-4 在 PIG 曲子上只能做「描述」，不能做「對錯」判斷，
> 報告要寫清楚。

#### A3-5 聲音總分 `sound_summary(...)`

- 依 D1 權重做加權平均，子項為 None 的就排除後重新正規化權重。
- 回傳 `{"overall": ..., "sub": {...}, "advice_zh": [前 5 條最重要的建議]}`。
- 建議依「子分數多低 × 這個問題出現幾次」排序。

**測試**：`tests/test_sound_metrics.py`。
- 完美演奏應該接近 100。
- 加入已知的時間抖動、力度不均、錯音以後，分數要**單調下降**。

### Phase A4：指法 × 聲音的連結分析（研究亮點）

**新檔案**：`fingering_sound_link.py`。

- **假設**：指法跟建議不一樣，或負擔比較高的轉移，局部的聲音品質會比較差。
  具體來說，局部時間殘差、IOI 不平均、velocity 突變都會比較大。
  拇指穿指和跨指（含手指 1 的轉移）是重點觀察對象。
- **方法**：
  1. 用 `(hand, onset)` 把 `pipeline` 的 `transitions`（含 `match`、`cost_real`、`cost_diff`）
     接到 A3 算出的逐音指標上。
  2. 對每個轉移算局部聲音異常值：
     - 後音的 |timing residual|。
     - 後音的 |velocity − 前後 2 音中位數|。
  3. 分組比較：
     - match vs mismatch。
     - cost_real 上四分位 vs 下四分位。
     - 拇指相關轉移 vs 其他轉移。
  4. 檢定：Mann–Whitney U，加上效果量（Cliff's delta）。
- **報告呈現**（給使用者看的版本）：「你有 N 處指法跟建議不同，其中 M 處聲音也比較不平均
  （例如 0:42 換指時慢了 60 ms）→ 建議先練這幾處的建議指法。」
- **研究版本**：
  - 在 PianoVAM 全部可用的錄音上跑，報告整體效果量。
  - **結果可能是負的或不顯著**，照實記錄。業餘演奏者的錯誤來源很多，不一定有顯著差異。
- **驗收**：產出 `fingering_sound_link_results.csv` 和 Phase 報告。不管結果正面還是負面都算完成。

### Phase A5：接進系統（pipeline、過關、網頁）

**會動到的檔案**：`pipeline.py`、`learning_gate.py`、`app.py`。

1. **`pipeline.analyze(..., sound_analysis: bool = False, reference: dict | None = None)`**：
   - 開啟時呼叫 A2、A3、A4，回傳的 dict 多一個 `"sound"` 鍵。
   - 沒有 reference 時，正確性、節奏、目標符合度跳過，只算平均度、平衡、奏法描述。
2. **`learning_gate.evaluate_attempt()`**：
   - 預設開啟 `sound_analysis`，因為它已經有 reference。
   - 過關規則照 D2。
   - 新增 `verdict` 種類：`"fail_notes"`（指法有過、音符正確率沒過），`message` 要說明是哪一項沒過。
   - 回傳 dict 多 `sound` 鍵。舊的鍵都不能動。
3. **`app.py`**：
   - 在「🖐️ 指法」段落後面加「🔊 聲音表現」段落：
     - 各子分數，用一行一個的進度條文字，例如 `節奏 ████████░░ 78`。
     - 最重要的 5 條建議。
     - A4 的「指法造成的聲音問題」清單。
   - 「點表格跳轉影片」的互動要支援新清單，沿用 `top_df_raw` 的作法。
4. **`app.py --smoke-test`** 要能通過。

### Phase A6：驗證

**新檔案**：`validate_sound_metrics.py`，仿照 `validate_audio_midi_align.py` 的結構。

1. **合成擾動測試（一定要做）**：
   - 拿一份參考演奏（PianoVAM 的真實 MIDI，或 PIG 時間），注入已知擾動：
     - 時間抖動 σ = 10、30、60、100 ms。
     - velocity 抖動 σ = 5、10、20。
     - 錯音和漏音比例 2%、5%、10%。
     - 局部加速 ±10%、20%。
   - 檢查每個指標隨擾動強度**單調變化**（Spearman ρ 接近 1）。
   - 每種擾動應該只拉低對應的子分數。例如時間抖動不應該明顯影響力度分數。
     用表格呈現這個「交叉影響矩陣」。
2. **真實資料分布**：在 PianoVAM 所有錄音上跑，畫各指標的分布。
   用分布決定 `TIMING_MS_BAD` 這類門檻的合理範圍，例如取 p90 當「差」。
   **這一步會更新 A3 的門檻常數。**
3. **借用公開的專家評分：PercePiano 相關性（主要的外部效度證據，取代老師評分）**：
   - PercePiano 有 1,202 段演奏、19 個專家評分的感知維度，而且**有 MIDI**
     （它的 symbolic baseline 就是用 MIDI），可以直接餵給 A3，不需要音訊轉譜。
   - 開工前先確認：資料下載位置（從 Sci Rep 論文 DOI 10.1038/s41598-024-73810-0 找官方 repo）、
     授權、MIDI 有沒有對應的樂譜或參考可以對齊。
   - **沒有參考樂譜時**，只算不需要對齊的指標：力度幅度、力度平均度、legato 比例、
     踏板覆蓋率、局部 IOI 穩定度。正確性和時間偏差跳過。
   - 預先指定的配對（寫在報告裡，**不要看完結果才挑**）：

     | 我們的指標 | PercePiano 維度 |
     |---|---|
     | 速度穩定度、時間偏差 | Timing（stable–unstable） |
     | 力度幅度 | Dynamic range（little–large） |
     | legato 比例 | Articulation length（short–long） |
     | 踏板覆蓋率、混濁風險 | Pedal amount／clarity |
     | B1 的 perf_arousal | Emotion & Mood 的 energy 維度（如果有） |

   - 指標：Spearman ρ 和 95% bootstrap 信賴區間。
   - 預期：ρ 不會很高。Dhiman 2026 的 symbolic baseline 整體 R² 只有 0.347，
     ρ 在 0.3 左右就算有意義。照實記錄。
4. **職業 vs 業餘對比（已知群體效度，不用找人）**：
   - 職業組：ASAP 資料集（MAESTRO 演奏，已經對齊到樂譜，**有現成的逐音對齊**，可以跳過 A2 直接算 A3 全部指標）。
   - 業餘組：PianoVAM。
   - 預期：職業組在節奏穩定度、力度平均度、聲部平衡上明顯比較好。
     用 Mann–Whitney U 加 Cliff's delta。
   - ⚠️ 兩組曲目不一樣，曲子難度是干擾因素。報告時至少要分「難度相近的子集」再比一次
     （用 `piece_difficulty.py` 或曲目的公認難度）。結論只寫「方向一致」，不寫「系統能分辨程度」。
5. **使用者自錄的好／壞版本（受控的真人擾動）**：
   - 依 D7，從使用者會彈的曲子挑 1–2 首。每首錄：
     - 認真彈 2 次。
     - 刻意節奏不穩 1 次。
     - 刻意力度不均（例如忽大忽小）1 次。
     - 刻意彈錯幾個音 1 次。
   - 檢查：每種「刻意不好」的版本，對應的子分數要比認真版低，其他子分數不要被連帶拉低太多。
   - 開工時產出一頁**錄音說明**給使用者，寫清楚每一段要怎麼彈、檔名規則（例如 `pieceA_good_1.mid`、
     `pieceA_timing_bad.mid`）、放在哪個資料夾。
   - 只需要 MIDI，影片可以不錄（A5 整合測試另外用 PianoVAM 素材）。
6. **（選做）老師評分**：使用者主動提出、而且找得到老師時才做。
   1–2 位老師對 15–20 段錄音的節奏、力度、整體各打 1–5 分，算 Spearman，目標 ρ ≥ 0.5。
7. **（選做）NeuroPiano**：學生錄音加老師評分，但大多是音訊，要先做 A7 的轉譜才能用。
   開工前先查授權和格式。

### Phase A7（選做）：沒有 MIDI，只有影片音訊（原聲鋼琴）

🛑 開工前先問使用者（決策 D4），因為要裝 torch。

1. 用 Kong et al. 2021 的高解析度鋼琴轉譜模型（pip 套件 `piano_transcription_inference`），
   從音訊轉出含 velocity、pedal 的 MIDI。
2. 在 PianoVAM 上驗證：轉出來的 MIDI 對官方 MIDI，用 `mir_eval.transcription` 算 note F1
   （onset 50 ms 容忍）和 velocity 誤差。
3. 把轉出來的 MIDI 直接餵給現有 pipeline，看指法偵測準確率掉多少，跟用官方 MIDI 的結果比較。
4. （更後面）預訓練音訊模型的感知分數：Dhiman 2026 已經公開用 MuQ/MERT 預測 PercePiano 19 個維度的
   程式和模型（R² = 0.537）。可以當「感知參考分數」放在報告附錄，**不要用來判斷過關**。

---

## 5. Part B：情緒表現評分

### 理論依據

**Juslin 的 lens model**：演奏者透過一組**表情線索**（速度、音量、奏法、時間變化、起音）把情緒
傳給聽者。這些線索和情緒的對應是**機率性的、而且彼此相關**（Juslin 1997、2000；Juslin & Laukka 2003）。
所以評分要看「多個線索整體的方向」，不能只看單一線索。

### Phase B0：前置確認

1. 讀 `expressive_pipeline.compute_local_arousal()`。它的速度、力度、音程、斷奏權重方向是 VGMIDI 驗證過的，
   B1 的演奏端 arousal 要**沿用同一套權重**，前後才一致。
2. 讀 `expression_analysis.py` 的 `analyze_expression()` 輸出格式（逐小節 V/A 和 `_group_phrases()` 的樂句分組）。

### Phase B1：演奏表情線索萃取

**新檔案**：`expression_cues.py`。

```python
def extract_cues(alignment, pedal, *, segment="phrase"|"window", window_s=8.0) -> pd.DataFrame:
    """每一列是一個片段，欄位：
      seg_start, seg_end, tempo_ratio, level, level_var, legato, legato_var,
      timing_var, attack_sharpness, pedal_ratio, perf_arousal
    """
```

| 線索 | 定義 | 正規化方式 |
|---|---|---|
| tempo_ratio | 片段局部速度 ÷ 參考速度（A3-2 的局部斜率） | 跟整首中位數比 |
| level | 片段平均 velocity | 跟這位演奏者整首的中位數、IQR 做 z-score |
| level_var | 片段 velocity 標準差 | 同上 |
| legato | 片段平均 legato 比例（A3-4） | 原值 |
| legato_var | 片段 legato 比例的標準差 | 原值 |
| timing_var | 片段 timing residual 標準差（A3-2） | 原值（ms） |
| attack_sharpness | 片段 velocity p90 − 中位數（MIDI 沒有起音形狀，這是代理指標） | 跟整首比 |
| pedal_ratio | 片段被踏板覆蓋的比例 | 原值 |
| perf_arousal | 用 `compute_local_arousal()` 同一套權重算出的片段平均 | [-1, 1] |

- **片段劃分**：
  - 有小節和樂句資訊（MusicXML，或 A1 存的 `measure`）時，用 `expression_analysis._group_phrases()`。
  - 沒有的話，用 8 秒滑動視窗。
- ⚠️ **為什麼要正規化**：所有和力度有關的線索都**對自己整首的基準做正規化**，原因是不同鍵盤的
  velocity 曲線不同（§2 原則 2）。代價是只看得出「相對變化」，看不出「整首都太大聲」。
  整首層級的絕對表現（例如整首速度）另外用 `tempo_ratio` 的整首值回報。

### Phase B2：情緒和線索的對照表

**新檔案**：`emotion_cue_profiles.py`。依 D6 的 5 類情緒，每類寫成「線索 → 方向（+1／−1／0）＋權重」：

| 情緒 | 速度 | 音量 | 音量變化 | 奏法（legato） | 奏法變化 | 時間變化 | 起音 |
|---|---|---|---|---|---|---|---|
| 快樂 | + | + | 0 | −（偏斷奏） | + | −（小） | + |
| 悲傷 | − | − | 0 | +（圓滑） | − | +（大） | − |
| 溫柔 | − | − | 0 | + | 0 | + | − |
| 憤怒／激昂 | + | +（強） | 0 | − | 0 | −（小） | +（強） |
| 恐懼／不安 | 0 | − | + | − | + | +（很不規則） | 0 |

- **來源**：Juslin 2000（JEP:HPP）、Juslin & Laukka 2003（Psychological Bulletin）的回顧整理。
  快樂和悲傷這兩列已經在二手資料裡核對過了。
  🔎 **開工時要再核對 Juslin & Laukka 2003 原文的 Table**（DOI 10.1037/0033-2909.129.5.770），
  修正憤怒、恐懼、溫柔三列，並在程式註解裡寫上頁碼。
  **2026-10-30 執行結果：嘗試了，沒有成功**——`WebFetch` 兩個原文 PDF 來源都因為
  文字層編碼問題讀不出表格，`WebSearch` 到的二手來源對「恐懼」的奏法線索方向
  互相矛盾。維持原預設值不變，沒有頁碼可寫。建議使用者之後用機構圖書館訂閱
  親自核對。詳見 `audio_expression_phaseB2_report_2026-10-30.md`。
- **權重**：起始值全部是 1，寫成常數，註明「假設值，待 B4 校準」。
- 「不指定」模式不用這張表，改用 B3-2 的 arousal 曲線跟隨度。

### Phase B3：一致性評分與建議

**新檔案**：`emotion_scoring.py`。

1. **類別一致性**（使用者選了目標情緒時）：
   - 每個片段的線索向量（z-score）和目標情緒的方向向量做加權 cosine similarity，
     只算該情緒方向不是 0 的線索。
   - 整首分數 = 片段平均，從 [−1, 1] 映射到 0–100。
   - 也可以只針對使用者指定的片段算（例如「第 9–16 小節要悲傷」），這需要 UI 支援，屬於選做。
2. **arousal 曲線跟隨度**（一定要做，也是「不指定」模式的主分數）：
   - **目標曲線**：`expression_analysis` 的逐小節 arousal（MusicXML），或 `compute_local_arousal()`
     作用在參考序列上（PIG），再對齊到 B1 的片段。
   - **演奏曲線**：B1 的 `perf_arousal`。
   - **分數** = Spearman(目標, 演奏)，映射到 0–100。這是**相對指標**：看「該激動的地方有沒有比
     該平靜的地方更激動」，不受鍵盤絕對力度影響。
   - ⚠️ 樂譜端 arousal 只有 r ≈ 0.2 的效度，所以這個分數**要在報告裡標示「參考用」**。
3. **建議生成**：
   - 找出和目標方向差最多的 2–3 個線索，套中文模板。例如：
     - 「你想表達『悲傷』：這段速度比參考快 12%，試著放慢；音量變化太小，可以讓樂句尾巴更弱。」
     - 「第 17–24 小節樂譜情緒比較激動，但你的力度和速度跟前一段差不多，可以做出更明顯的對比。」
   - 模板集中放在 `ADVICE_TEMPLATES_ZH` 常數。
4. **（選做）用 LLM 改寫建議**：把結構化結果（分數、偏差線索、時間點）丟給 LLM，改寫成老師口吻。
   要做時先載入 `claude-api` skill 確認模型和 SDK 用法。
   **只改寫文字，不讓 LLM 產生分數。**

### Phase B4：驗證

1. **EMOPIA 方向性檢查**（不用使用者介入）：
   - 用 EMOPIA 的 MIDI 跑 B1，看 `perf_arousal` 能不能分出高、低 arousal 象限（Q1+Q2 vs Q3+Q4），報 AUC。
   - ⚠️ 限制：EMOPIA 的情緒大多來自作曲本身，不是演奏處理。這項只能證明「線索方向沒錯」，
     不能證明「能評演奏表情」。
2. **使用者本人的「同曲不同意圖」錄音（核心驗證，不需要外部受試者）**：
   - **為什麼曲子少沒關係**：Juslin 的經典實驗本來就是用很少的短旋律，請演奏者用不同情緒反覆彈；
     實驗操弄的是「意圖」，不是曲目。
   - **設計**：
     - 曲目：依 D7，從使用者會彈的曲子挑 2–3 首，每首只取 8–16 小節。
       音階或簡單旋律也可以。最好有一首大調、一首小調。
     - 意圖：快樂、悲傷、溫柔、激昂、中性，共 5 種。「不安」不好刻意彈，預設不錄。
     - 每種錄 2 次，總共 2–3 首 × 5 × 2 = **20–30 段 MIDI**。
     - 每次錄音前，從亂數清單抽下一個意圖，**不要照固定順序**，避免越彈越累或越熟練造成系統性偏差。
     - **錄音前和錄音期間都不要看系統分數**，全部錄完才跑分析，避免無意識地「彈給系統看」。
   - 開工時產出一頁**錄音說明**：每種意圖的一句提示（例如「悲傷：像在跟人道別」）、
     亂數順序表、檔名規則（`pieceA_sad_1.mid`）、資料夾位置。
     **不要在說明裡寫出系統看的線索**（例如「悲傷要慢、要小聲」），否則就變成照著線索彈，驗證失效。
   - **指標 1**：用 B3-1 的分數做 5 類分類（取最高分的類別），算準確率（亂猜 20%），畫混淆矩陣。
   - **指標 2**：「中性 vs 各情緒」的線索差異方向，跟 B2 對照表一致的比例。
   - ⚠️ **限制（要寫進報告）**：只有一位演奏者，而且這位演奏者知道研究目的；
     結果只能說明「系統讀得出這位演奏者的意圖」，不能推廣到所有人。
3. **KTH 規則合成的 sanity check（不用找人，選做）**：
   - 拿中性 MIDI，用 KTH 規則系統（Director Musices 的情緒 macro-rule，Bresin & Friberg 2000）
     自動產生各情緒版本，看 B3-1 分不分得出來。
   - ⚠️ KTH 規則和 B2 對照表的原理相近，有循環論證的問題，只能證明「程式沒寫錯」，
     不能當效度證據。工具取得有困難的話，直接跳過。
4. **（選做）輕量聽者評分**：使用者願意的話，把 B4-2 錄的音檔（MIDI 用同一個音源轉成音訊）
   做成 5 分鐘的線上表單，傳給同學或朋友（不需要學過音樂）。
   - 每段問「這段聽起來比較像哪一種情緒」（5 選 1）和「強烈程度 1–7」。
   - 有 5 位以上作答就算 Spearman(系統一致性分數, 聽者平均)。
   - 沒人填也沒關係，報告寫成限制：「尚未進行聽者實驗」。
5. **（選做）同曲不同鋼琴家的公開資料**：Chowdhury & Widmer 2021（arXiv 2107.13231）有
   「同一批巴哈曲目、多位鋼琴家演奏」的聽者情緒評分。
   - 但那是商業錄音的音訊，要先做 A7 的轉譜。
   - 要做的話先確認資料能不能取得。
6. **校準**：用 B4-2（加上 B4-4，如果有的話）的資料以 logistic regression 調 B2 的權重。
   **只有在資料量夠（≥ 40 段）時才調**。單人 20–30 段不夠，預設保留起始值，並在報告說明；
   這時只報告 B4-2 的準確率，不調權重，避免對單一演奏者過度擬合。

### Phase B5：接進系統

1. **`app.py`**：
   - 「③ 分析設定」頁加一個下拉選單「這次想表達的情緒」：不指定／快樂／悲傷／溫柔／激昂／不安。
   - 結果頁加「🎭 情緒表現」段落：
     - 一致性分數。
     - arousal 曲線圖（目標 vs 演奏，matplotlib 畫成 PNG）。
     - 2–3 條建議。
2. **`learning_gate`**：依 D3，情緒分數只放進回傳的 dict，不影響 `passed`。
3. **報告文字要誠實**：段落開頭固定加一句「情緒表現沒有標準答案，這裡評的是你的表情處理有沒有
   往你選的方向走」。

---

## 6. 新增和修改的檔案總表

| 檔案 | 新增或修改 | Phase |
|---|---|---|
| `midi_note_reader.py` | 修改（踏板、同音重按） | A1 |
| `pipeline.py` | 修改（帶 velocity/offset/pedal、`sound_analysis` 參數） | A1、A5 |
| `transcribe_notes.py` | 修改（reference 加 duration/beat/measure） | A1 |
| `performance_alignment.py` | 新增 | A2 |
| `sound_metrics.py` | 新增 | A3 |
| `fingering_sound_link.py` | 新增 | A4 |
| `learning_gate.py` | 修改（過關規則、sound 鍵） | A5 |
| `app.py` | 修改（聲音、情緒段落，情緒選單） | A5、B5 |
| `validate_sound_metrics.py` | 新增 | A6 |
| `expression_cues.py` | 新增 | B1 |
| `emotion_cue_profiles.py` | 新增 | B2 |
| `emotion_scoring.py` | 新增 | B3 |
| `validate_emotion_scoring.py` | 新增 | B4 |
| `tests/test_midi_note_reader.py`、`test_performance_alignment.py`、`test_sound_metrics.py`、`test_emotion_scoring.py` | 新增 | 各 Phase |

---

## 7. 建議的執行順序和工作量估計

```
A0 → A1 → A2 → A3 → A6-1/A6-2 → A5 → A4 → B0 → B1 → B2 → B3 → B4-1 → B5 → A6-3/A6-4（公開資料） → A6-5、B4-2（使用者自錄，可以一次錄完） → (A6-6、B4-4 選做) → (A7 選做)
```

- 先做 A6-1、A6-2，再接進 UI（A5），因為門檻要先用真實分布校準，否則 UI 會顯示沒意義的分數。
- A4 放在 A5 之後，因為它需要整條管線都能跑。A4 是研究亮點，時間不夠也要優先保住。
- 工作量（以過去 Phase 的經驗粗估）：

| Phase | 估計 |
|---|---|
| A0 | 0.5 天 |
| A1 | 1 天 |
| A2 | 1 天 |
| A3 | 2–3 天 |
| A4 | 1–2 天 |
| A5 | 1–2 天 |
| A6-1、A6-2 | 1 天 |
| B0–B3 | 3 天 |
| B4-1 | 0.5 天 |
| B5 | 1 天 |
| A6-3、A6-4（公開資料） | 1–2 天（含下載、確認授權） |
| A6-5、B4-2（使用者自錄） | 錄音約 1–2 小時（使用者），分析 1 天 |

---

## 8. 已知風險和預先準備的退路

| 風險 | 退路 |
|---|---|
| LCS 對齊在錯音很多時對歪 | 換 `parangonar` 的 DualDTWNoteMatcher（A2 末段）；或限制只評正確率 ≥ 50% 的演奏 |
| PIG velocity 是常數（A0-1） | 力度只評平均度、聲部平衡、幅度，不評目標符合度 |
| 業餘演奏的指法、聲音連結不顯著（A4） | 照實報告為負面結果。改寫成「指法負擔高的轉移，是否在**重複練習之間**比較不穩定」（需要同一人多次錄音） |
| 樂譜端 arousal 效度低（r ≈ 0.2） | B3-2 標示「參考用」；以 B3-1（使用者自選情緒）為主 |
| 情緒評分被質疑太主觀 | 堅持「一致性」框架；靠 B4-2 的意圖辨識準確率支撐（有做 B4-4 的話再加上聽者評分）；論文引用 PercePiano 對主觀性的處理方式 |
| 速度變化被誤判成錯誤（rubato） | A3-2 的 `RUBATO_TOLERANT_EMOTIONS`；報告用「可能是刻意處理」的語氣 |
| 跟 Li 2026 撞題 | 差異點：指法來源是模型產生、有負擔解釋、有 A4 因果連結、分數可以拆開看、資料公開（見調查報告 §5.2） |

---

## 9. 進度表（執行時更新）

| Phase | 狀態 | 完成日期 | 報告 |
|---|---|---|---|
| A0 前置確認 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseA0_report_2026-10-30.md` |
| A1 演奏資料層 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseA1_report_2026-10-30.md` |
| A2 逐音對齊 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseA2_report_2026-10-30.md` |
| A3 聲音指標 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseA3_report_2026-10-30.md` |
| A4 指法×聲音連結 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseA4_report_2026-10-30.md` |
| A5 接進系統 | ✅ 完成（含 A4 清單補記） | 2026-10-30 | `audio_expression_phaseA5_report_2026-10-30.md` |
| A6 驗證（1、2） | ✅ 完成 | 2026-10-30 | `audio_expression_phaseA6_1_2_report_2026-10-30.md` |
| A6-3 PercePiano 相關性（含計畫 3-2 能量維度） | ✅ 完成（10 組中 9 組方向正確且顯著；奏法段落內無訊號） | 2026-11-27 | `audio_expression_phaseA6_3_report_2026-11-27.md` |
| A6-4 職業 vs 業餘（ASAP vs PianoVAM） | ⬜ 待做（2026-11-12 起為主要驗證，不需使用者介入） | | |
| A6-5 使用者自錄好／壞版本 | ❌ 取消（2026-11-12，由 A6-1 合成擾動替代） | | |
| A6-6 老師評分（選做） | ⬜ | | |
| A7 純音訊（選做）🛑 | ⬜ | | |
| B0 前置確認 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseB0_report_2026-10-30.md` |
| B1 表情線索 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseB1_report_2026-10-30.md` |
| B2 情緒對照表 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseB2_report_2026-10-30.md` |
| B3 一致性評分與建議 | ✅ 完成（不含選做 LLM 改寫） | 2026-10-30 | `audio_expression_phaseB3_report_2026-10-30.md` |
| B4-1 EMOPIA 方向性 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseB4_1_report_2026-10-30.md` |
| B4-2 使用者自錄不同意圖 | ⏸ 暫緩，列為計畫後續工作（2026-11-12；若補做用簡化版） | | |
| B4-3 KTH 規則 sanity check（選做） | ⬜ | | |
| B4-4 輕量聽者評分（選做） | ⬜ | | |
| B5 接進系統 | ✅ 完成 | 2026-10-30 | `audio_expression_phaseB5_report_2026-10-30.md` |

---

## 10. 參考文獻（實作時會用到的）

- Juslin, P. N. (1997, 2000). 演奏情緒溝通與 lens model。Juslin & Laukka (2003). Communication of
  emotions in vocal expression and music performance. *Psychological Bulletin* 129(5).
  [lens model 介紹](https://core.ac.uk/download/191896573.pdf)
- Park et al. (2024). PercePiano. *Sci Rep*. 19 個感知維度、1,202 段。
  [DOAJ](https://doaj.org/article/8733be1c2ccb442d8004a0b53af76a3b)
- Dhiman (2026). Audio Foundation Models Outperform Symbolic Representations for Piano Performance
  Evaluation（MuQ/MERT，R² 0.537 vs 0.347，有公開程式）。[arXiv 2601.19029](https://arxiv.org/abs/2601.19029)
- Zhang, Liang & Dixon (2024). 預訓練音訊編碼器的演奏評估 benchmark。[arXiv 2407.04518](https://www.arxiv.org/abs/2407.04518)
- LLaQo (2024). 音訊＋語言模型的演奏教練。[arXiv 2410.03139](https://arxiv.org/html/2410.03139v1)
- NeuroPiano (ISMIR 2024 demo). 學生錄音＋專業老師評分。[Duke](https://scholars.duke.edu/publication/1477745)
- Hung et al. (2021). EMOPIA. [arXiv 2108.01374](https://arxiv.org/abs/2108.01374)
- Cancino-Chacón et al. (2021). 演奏表情中 mid-level 特徵對情緒的貢獻。[arXiv 2107.13231](https://arxiv.org/pdf/2107.13231)
- Hyon Kim 博士論文（UPF）：逐音 velocity 估計、自動回饋標籤和評分原型。
  [UPF MTG](https://www.upf.edu/web/mtg/blog/-/asset_publisher/pYSKGP3RLdWn/content/hyon-kim-defends-his-phd-thesis)
- Kawamura et al. (2026). Profy（專家／業餘差異的片段高亮）。[arXiv 2606.10627](https://arxiv.org/abs/2606.10627)
- Li (2026). 指法校正＋表情度 GAN（主要競爭研究）。[PubMed](https://pubmed.ncbi.nlm.nih.gov/41888320/)
- parangonar（符號音樂對齊套件）。[GitHub](https://github.com/sildater/parangonar)
- Kong et al. (2021). High-resolution piano transcription with pedals（`piano_transcription_inference`）。
- Foscarin et al. (2020). ASAP: a dataset of aligned scores and performances for piano transcription
  （MAESTRO 演奏對齊到樂譜，A6-4 職業組用）。
- Bresin & Friberg (2000). Emotional coloring of computer-controlled music performances（KTH 情緒規則，B4-3 用）。
- Chowdhury & Widmer (2021). On Perceived Emotion in Expressive Piano Performance（同曲多位鋼琴家＋聽者情緒評分，B4-5 用）。
  [arXiv 2107.13231](https://arxiv.org/pdf/2107.13231)

---

## 11. 修訂紀錄

- 2026-10-29：初版。
- 2026-10-29：使用者表示找外部受試者有困難。人為驗證改成預設用公開資料集（A6-3 PercePiano、
  A6-4 ASAP vs PianoVAM）和使用者本人錄音（A6-5、B4-2），老師評分和聽者實驗降為選做（A6-6、B4-4）；
  新增 KTH 規則 sanity check（B4-3）和 D7（自錄曲目清單）。
- 2026-10-30：完成 Phase A0。發現這台 Windows 機器 TensorFlow 無法載入（阻擋
  `infer_fingering.py` 相關路徑）；PIG velocity 的常數/變異分布比預期更細緻（56% 有變異但
  幅度不大，A3-3 需要逐曲判斷門檻，不是全有或全無）；確認 `reference_fingering.json` 的
  `time` 是量化後的固定速度理想時間；PianoVAM CC64 確認為連續值；本機 PianoVAM 資料是
  「MIDI＋影片（無GT）」和「官方GT＋影片（無原始MIDI）」兩群分開，不是三位一體。
  詳見 `audio_expression_phaseA0_report_2026-10-30.md`。
- 2026-10-30：完成 Phase A1。開工時更正了 A0 的兩個結論：(1) TensorFlow DLL 問題是
  暫時性的，重試就正常了，不是持續性環境問題；(2) `reference_fingering.json` 的
  `time` 其實是量化後的拍數（quarterLength），不是秒數——這個更正直接決定了
  `transcribe_notes.py` 新增 `beat` 欄位的算法。`midi_note_reader.py` 新增
  `read_midi_pedal()`、`with_pedal` 參數，並修正同音高 retrigger 會讓前一個音憑空消失
  的 bug（驗證對既有 `validate_audio_midi_align.py` 數字無影響）。`pipeline.py`
  新增 velocity/key_offset/frame_offset/pedal 欄位，用真實 PianoVAM 影片端到端跑過，
  確認舊的摘要數字不變。詳見 `audio_expression_phaseA1_report_2026-10-30.md`。
- 2026-10-30：完成 Phase A2。新增 `performance_alignment.py`，重用
  `learning_gate._align_by_pitch`（已在該檔案加註解說明這個共用關係）。和弦分組容忍度
  演奏端（秒，`chord_tol_s=0.05`）跟參考端（拍數，`REF_CHORD_TOL_BEATS=0.06`，蓋住
  `chord_note_stagger_s` 造成的已知錯開）分開設定，因為兩邊時間單位不同（見 A0/A1
  的更正）。6 個合成測試＋1 個用 piece 17 真實 reference 資料的端到端 sanity check
  （193 個音符 100% 配對成功）。詳見 `audio_expression_phaseA2_report_2026-10-30.md`。
- 2026-10-30：完成 Phase A3。新增 `sound_metrics.py`（正確性/節奏/力度/奏法四指標 +
  加權總分）。開工時發現 Phase A2 的 `pairs` 少了 `key_offset` 欄位（legato 要用它，
  跟含踏板延音的 `frame_offset` 分開），已補上。力度目標符合度（跟樂譜/PIG velocity
  比較）因為 `reference_fingering.json` 還沒帶力度目標資料，介面留好但沒接上真實資料，
  照計劃書「替代方案」處理。6 個合成測試（含完美演奏高分、注入時間/力度擾動單調下降、
  漏彈音符單調下降）+ 用 piece 17 真實 reference 資料跑通全部四指標。
  詳見 `audio_expression_phaseA3_report_2026-10-30.md`。
- 2026-10-30：完成 Phase A6-1/A6-2。新增 `validate_sound_metrics.py`。合成擾動的
  交叉影響矩陣發現一個真實限制：節奏夠密集的曲子上，時間抖動強度夠大（σ≥30ms）時
  會連帶讓 LCS 對齊失敗，拖累 note_accuracy/dynamics，不是只有彈錯音高才會對歪
  （呼應計劃書 §8 已知風險）。真實資料分布只能完整校準力度幅度門檻（用 PIG 150 首
  校準，`DYNAMICS_RANGE_GOOD: 30→45`、`DYNAMICS_RANGE_BAD: 8→25`）；節奏類三個門檻
  （`TIMING_MS_BAD`/`TEMPO_STABILITY_CV_BAD`/`EVENNESS_CV_BAD`）發現需要獨立的
  「演奏 vs 參考」配對才能校準，PIG 自身資料不適用（嘗試過用原始演奏時值分組算
  evenness，發現量的是跟 production 流程不同的東西），誠實記錄維持原值，留給
  Phase A6-5。原文要求的「PianoVAM 全量錄音分布」因為缺少配對參考樂譜，改成只做
  自我參照的描述性統計。詳見 `audio_expression_phaseA6_1_2_report_2026-10-30.md`。
- 2026-10-30：完成 Phase A5（不含 A4 部分）。`pipeline.analyze()` 新增
  `sound_analysis`/`reference`/`target_emotion`，接 A2+A3；`learning_gate.
  evaluate_attempt()` 預設開啟 `sound_analysis`，新增 D2 過關規則（`fail_notes`
  verdict）；`app.py` 加「🔊 聲音表現」段落。開工時發現並修正兩個真問題：
  (1) `pipeline→performance_alignment→learning_gate→pipeline` 循環 import
  （把 `_align_by_pitch` 搬到 `performance_alignment.py` 解決）；(2) 真實資料
  端到端測試（不是單元測試）抓到 `articulation()` 在沒有參考時對 `None` 相減直接
  崩潰的 bug，已修正並補回歸測試。兩條路徑（有/沒有參考）都用真實影片+MIDI 跑過，
  沒有例外。A4 的「指法造成的聲音問題」清單這次沒做，照 §7 建議順序等 A4 完成後補。
  詳見 `audio_expression_phaseA5_report_2026-10-30.md`。
- 2026-10-30：完成 Phase A4。新增 `fingering_sound_link.py`。**改用自我參照的
  timing/velocity 異常值**（跟鄰近音中位數比，不需要參考樂譜），不是計劃書字面
  暗示的「扣掉 Theil–Sen 整體速度的殘差」版本——因為 PianoVAM 錄音沒有對應參考樂譜，
  研究版本要在上面跑的話只能這樣設計，已在模組檔頭說明理由。開工時抓到真 bug：
  合併鍵只用 `(hand, onset)`，和弦（同一手同時按下多個不同音高）讓這個鍵不唯一，
  merge 變成笛卡兒積，4 筆 PianoVAM 錄音疊起來列數從該有的 1999 筆暴增到 4703 筆
  （2.35 倍），改成 `(hand, onset, midi_note)` 三欄鍵修正，補了回歸測試。
  真實資料結果：效果量全部落在「可忽略～小」區間，而且**部分方向跟假設相反**
  （負擔重的轉移時間反而更穩，但力度更不穩；拇指轉移時間確實比較不穩）——照實記錄，
  不是乾淨的正面結果，符合計劃書「結果可能是負的或不顯著」的預期。
  詳見 `audio_expression_phaseA4_report_2026-10-30.md`。
- 2026-10-30：回頭補上 Phase A5 當時延後的項目——`app.py` 新增「🔊🖐️ 指法跟建議
  不同、聲音也比較不穩的轉移」表格，資料來源 `fingering_sound_link.
  link_fingering_to_sound()` 的 `flagged`，沿用既有的點列跳轉影片互動。用真實
  PianoVAM 影片端到端跑過。詳見 `audio_expression_phaseA5_report_2026-10-30.md`
  「補記」。**Part A（聲音評分）全部完成。**
- 2026-10-30：完成 Phase B0。讀完 `expressive_pipeline.compute_local_arousal()`
  的四個成分權重/算法，確認 B1 要直接重用這支函式本身（把 `pairs` 換成
  `onset_time`/`offset_time`/`onset_vel`/`temp_midi` 欄位名餵進去），不是複製
  公式。讀完 `expression_analysis.analyze_expression()`／`_group_phrases()` 的
  輸出格式（`measures`/`phrases` 兩個鍵的確切結構），確認 `_group_phrases()`
  的分組依據是「標籤連續相同」，不是任意小節範圍。沒有發現跟計劃書的落差。
  詳見 `audio_expression_phaseB0_report_2026-10-30.md`。
- 2026-10-30：完成 Phase B1。新增 `expression_cues.py`（九個表情線索）。**兩個跟
  計劃書字面不同的設計決定**：(1) 片段劃分改用「依參考端小節號切」，不套用
  `_group_phrases()`（B0 已確認那支函式要吃已經算好情緒標籤的小節序列，演奏資料
  沒有這種標籤）；(2) 視窗切法改成不重疊（tumbling），不是真的滑動重疊，避免相鄰
  片段線索高度相關。重用 `compute_local_arousal()`（跟樂譜端同一套權重）；把
  `sound_metrics.articulation()` 內部的 gate ratio 計算抽成公開函式
  `compute_gate_ratios()` 讓兩邊共用。順手修了 `_fit_global_tempo()` 沒有防呆
  `ref_time` 全缺值的情況（寫測試時才曝露，因為這條路徑之前沒有程式碼會踩到）。
  9 個測試（刻意構造一段彈快/大聲/圓滑/踩踏板的小節，驗證每個線索都抓得到）+
  用 piece 17 真實資料驗證過。詳見 `audio_expression_phaseB1_report_2026-10-30.md`。
- 2026-10-30：完成 Phase B2。新增 `emotion_cue_profiles.py`（5 類情緒 × 7 個
  線索的對照表）。🔎 標記的「核對 Juslin & Laukka 2003 原文」**嘗試了但沒有
  成功**（`WebFetch` 原文 PDF 兩次都因文字層編碼問題讀不出表格；`WebSearch`
  二手來源對恐懼的奏法線索方向互相矛盾）——維持計劃書原預設值不變，誠實記錄
  過程，沒有頁碼可寫，建議使用者之後用機構訂閱親自核對。快樂/悲傷兩列（已
  核對過）原封不動照抄。權重統一是 1.0，不因表格形容詞加碼。7 個測試全過。
  詳見 `audio_expression_phaseB2_report_2026-10-30.md`。
- 2026-10-30：完成 Phase B3（不含選做的 LLM 改寫建議）。新增
  `emotion_scoring.py`：類別一致性（把 B1 的 7 個線索統一轉成跟情緒表方向
  一致的符號，`tempo_ratio`/`attack_sharpness` 需要翻轉或置中，`legato`/
  `legato_var`/`timing_var` 需要補做跨片段 z-score，再做加權 cosine
  similarity）；arousal 曲線跟隨度（Spearman，固定標示「參考用」）；
  `target_arousal_from_reference()` 當沒有 MusicXML 時的目標曲線退路（誠實
  記錄：`reference` 沒有力度資料，用常數假設值，arousal 公式的力度成分不
  貢獻變化）；建議生成用「跟目標方向的對齊程度」排序，不是用絕對值大小。
  12 個測試 + piece 17 真實資料驗證（五類情緒分數 34~66 分有鑑別力）。
  詳見 `audio_expression_phaseB3_report_2026-10-30.md`。
- 2026-10-30：完成 Phase B4-1。從 Zenodo 下載 EMOPIA 1.0（1078 首 MIDI，
  不進版本控制），用 `compute_local_arousal()` 分高/低喚醒象限（Q1+Q2 vs
  Q3+Q4），**AUC=0.949，清楚的正面結果**（高喚醒平均 0.521、低喚醒平均
  0.313）。誠實標註限制：EMOPIA 的標籤大多來自作曲本身，不是演奏處理，這項
  只證明線索方向沒錯，不能證明能評演奏表情——那個驗證要等 B4-2（使用者自錄
  不同意圖）。B4 的其他子項（B4-2/B4-3/B4-4）這次沒做：B4-2 卡在決策 D7 🛑
  （要先有使用者的曲目清單），留到之後集中確認。9 個測試全過。
  詳見 `audio_expression_phaseB4_1_report_2026-10-30.md`。
- 2026-10-30：完成 Phase B5。**Part A + Part B 全部接進系統**，「不需要使用者
  介入」的項目都做完了。`pipeline.analyze()` 新增情緒表現計算（跟 `sound_
  analysis` 共用同一個開關），`emotion` dict 多存了 `target_arousal` 原始
  曲線方便畫圖。`learning_gate` 依決策 D3，情緒分數完全不影響 `passed`。
  `app.py` 加情緒下拉選單、「🎭 情緒表現」結果段落（固定誠實提示句）、
  arousal 曲線圖。**真實資料端到端測試抓到一個真 bug**：matplotlib 預設字型
  沒有中文字形，圖上的中文標題/座標軸/圖例會整個顯示不出來（不報錯，肉眼
  才看得出來），改用「微軟正黑體」優先的字型清單修正，存成 PNG 實際看過
  確認中文正常顯示。兩條路徑（有/沒有參考）都用真實資料跑過。
  詳見 `audio_expression_phaseB5_report_2026-10-30.md`。
- 2026-11-12：**取消使用者自錄驗證**（使用者認為錄音負擔太大）。
  - A6-5（自錄好／壞版本）取消：「刻意彈不好會不會只拉低對應分數」已由 A6-1 合成擾動測試
    （交叉影響矩陣）涵蓋，真人版本只是錦上添花。
  - B4-2（自錄不同意圖）暫緩，列為計畫後續工作。若之後要補，改用簡化版：1 首短曲 ×
    悲傷／快樂／中性 × 各 1 次（約 10 分鐘），只報告方向是否一致，不算 5 類準確率。
  - D7（曲目清單）不再需要。
  - 聲音／情緒評分的外部效度改由 **A6-3（PercePiano）、A6-4（ASAP vs PianoVAM）** 承擔，
    兩項都不需要使用者介入，之後由 Claude 實作。
  - ⚠️ 報告要誠實寫限制：沒有真人「同曲不同意圖」資料，情緒評分目前只證明線索方向正確
    （B4-1），尚未證明能讀出演奏者的表達意圖。
- 2026-11-27：完成 Phase A6-3（碩論沿用國科會計畫方法，一併做計畫 3-2 的 PercePiano「低／高能量」驗證）。新增 `validate_percepiano.py`。PercePiano 全部有樂譜 MIDI，四指標都能算（計劃書原本擔心沒有樂譜）。新增「段落內」分析控制曲目差異。結果：節奏最強且不受曲目影響；力度、踏板、arousal 段落內約減半但仍顯著；奏法段落內無訊號、混濁風險旗標無效（負面結果）。詳見 `audio_expression_phaseA6_3_report_2026-11-27.md`。
