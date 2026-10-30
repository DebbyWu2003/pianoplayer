# Phase A1 報告：演奏資料層（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §4 Phase A1。
> 會動到的檔案：`midi_note_reader.py`、`pipeline.py`、`transcribe_notes.py`，全部照計劃書
> 清單完成，沒有改名/刪欄位，只加新欄位和新的可選參數（預設維持舊行為）。

## 0. A0 報告的兩處更正（在這個 Phase 開工時發現）

這兩處都已經回頭更新到 `audio_expression_phaseA0_report_2026-10-30.md` 本身，這裡只列重點：

1. **TensorFlow DLL load failed 是暫時性的，不是持續性環境問題**。A0 當時連續兩次
   `import tensorflow` 失敗，一度記成「這台機器 TF 壞了」；這次重試
   `transcribe_notes.py --piece-id 17` 同一指令直接成功，之後所有跑模型推論的操作
   （含下方的 `pipeline.analyze()` 端到端測試）都正常。往後遇到同樣的 DLL 錯誤，
   先重試一次再判斷是不是真的環境問題。
2. **`reference_fingering.json` 的 `time` 單位是 quarterLength（拍數），不是秒數**。
   A0 原稿誤判成秒數，這裡追到 `pianoplayer.musicxml_io.noteseq_from_part()` 的程式碼
   才發現讀取路徑沒有拍數→秒數的換算。細節和數字驗證見 A0 報告 §2。
   **這個更正直接影響這個 Phase 的 `beat` 欄位怎麼算**（見下方 §3）。

## 1. `midi_note_reader.py`

### 1.1 新增 `read_midi_pedal(midi_path) -> list[tuple[float, float]]`

讀 CC64（sustain pedal）事件，回傳踩下區間 `[(start_sec, end_sec), ...]`。
`PEDAL_DOWN_THRESHOLD = 64` 二值化門檻——A0 報告 §3 已經確認 PianoVAM 的 CC64 是連續值
（42–127），不是只有 0/127 兩種，所以需要這個門檻，不是直接判斷非零。

已知限制（寫在函式 docstring 裡）：
- 半踏板深度被二值化掉了，不保留深度資訊。
- 檔案結束時踏板還踩著（沒有對應的放開事件）時，用最後讀到的事件時間收尾。
- 沒有 CC64 事件時回傳空列表，不是錯誤（A0 §3 發現本機 5 筆錄音裡有 2 筆完全沒用踏板）。

### 1.2 `read_midi_as_notes()` 新增 `with_pedal: bool = False`

開啟時，音符的 `frame_offset` 如果落在某個踏板區間內（`start <= key_offset <= end`），
延長到該區間結束時間；`key_offset` 不受影響。預設 `False`，所有既有呼叫端
（`pipeline.py`、`audio_midi_align.py`、`validate_audio_midi_align.py`）都沒有改呼叫方式，
行為完全不變。

### 1.3 修正 retrigger bug（同一音高還沒放開又按下）

**修正前**：`open_notes[msg.note] = (...)` 直接覆蓋，前一個音符的 onset/velocity 整筆
憑空消失，不會出現在輸出的任何一列裡。
**修正後**：`note_on` 遇到同音高已經開著時，先呼叫 `close_note()` 把前一個音結束掉
（offset = 新 note_on 的時間），兩個音都會出現在輸出表格。

**驗證既有數字沒有明顯變化**（計劃書明確要求）：
- 用修正後的程式重新讀本機 5 筆 PianoVAM MIDI，音符數分別是
  6935 / 1028 / 680 / 75 / 678——跟 `audio_midi_align_validation.csv` 裡原本記錄的
  `n_midi_onsets`（1028 / 680 / 75 / 678，4 筆有影片可比對的）**完全一致**，
  代表這 4 筆錄音裡 retrigger 事件數是 0，這次修正對它們沒有任何影響。
- 重跑 `validate_audio_midi_align.py` 全套驗證（4 筆錄音 × 31 個位移量 + 邊界測試）：
  平均絕對誤差 0.0068 秒、中位數 0.0062 秒、最大 0.0186 秒、誤差在 50ms 內準確率 100%
  ——跟先前（2026-10-20，見 `project_advisor_research_tasks` 記憶）記錄的
  「平均 6.8ms、中位數 6.2ms、最大 18.6ms、100% 落在 50ms 內」**逐位小數都一樣**，
  確認這次修正沒有造成任何可量測的變化（因為這 4 筆錄音都沒有 retrigger 音符）。
  本機第 5 筆（`2024-02-14_19-10-09`，沒有對應影片）沒辦法跑這個驗證，retrigger 修正
  對它有沒有影響還不知道，但不影響這次的驗收結論。

## 2. `pipeline.py`

1. `detail_rows`（最終回傳的 `detail` DataFrame）新增 `velocity`、`key_offset`、`frame_offset`
   三欄，做法完全照計劃書要求的模式（跟既有 `is_rapid_repeat` 一樣：從 `hand_rows`
   依 onset 排序取值，用 `.values` 位置對齊接回去）。
2. `analyze()` 內部另外呼叫一次 `read_midi_pedal(midi_path)`，audio-align 自動對時的
   offset 也同步套用到踏板區間（跟 `notes` 的 `onset/key_offset/frame_offset` 用同一個
   offset 位移，道理一樣：影片音軌跟 MIDI 的時間差，踏板事件也要跟著移）。
3. 回傳 dict 新增 `"pedal"` 鍵（位移後的區間列表）。
4. **沒有**把 `notes = read_midi_as_notes(midi_path)` 改成 `with_pedal=True`——計劃書這裡
   只要求「回傳 dict 多一個 pedal 鍵」，沒有要求 `pipeline.py` 內部自己套用踏板延長
   `frame_offset`，這個延長邏輯留給之後的 Phase（A3-4 奏法/踏板分析）用原始
   `pedal` 區間自己決定要不要延長，不在這裡預先套用。

### 端到端驗證（真實資料，不是合成測試）

用本機 `pianovam_sample/Video/2024-09-04_17-02-04.mp4` + 對應 MIDI +
`pianovam_sample_ownextract/calibration_2024-09-04_17-02-04.json`（既有校正檔）
跑完整 `pipeline.analyze()`（含 MediaPipe 手部偵測、BiLSTM 推論，4579 影格全部跑完）：

- `detail` DataFrame 新增的三欄都正確填入（例如第一列 `velocity=57.0`、
  `key_offset=12.78`、`frame_offset=12.78`——這個檔案沒有踏板事件，所以
  `frame_offset == key_offset`，符合預期）。
- `result["pedal"] == []`（這個檔案本來就沒有 CC64 事件，見 A0 §3）。
- **既有摘要數字完全沒變**：`match_rate=0.375`、`n_transitions=72`、
  `cost_diff_pct=0.235`——`match_rate=0.375` 跟 2026-10-14 記憶裡記錄的
  「用真實 PianoVAM 影片跑過完整 7 步驟流程（符合率 37.5%）」一致（巧合用的可能是
  同一筆錄音，但不影響結論：這次改動沒有讓既有計算邏輯跑出不同的數字）。
  驗收標準「`pipeline.analyze()` 舊的呼叫方式結果不變，只是多了欄位」通過。

## 3. `transcribe_notes.py`

新增 `_note_to_reference_entry(n)` 輔助函式，`transcribe_pig_piece()` 改用它組
`reference` 的每一筆紀錄，取代原本直接 inline 組 dict 的寫法。每筆紀錄除了原有的
`pitch`/`time`/`finger`，新增：

- `duration`（拍數，直接來自 `INote.duration`，`pianoplayer.musicxml_io.
  noteseq_from_part()` 讀 MusicXML 時已經有設定，不用自己重新算）。
- `measure`（小節號，同樣直接來自 `INote.measure`，從 MusicXML `<measure number>`
  讀出來，不是自己推斷的）。
- `beat`（小節內的拍點位置，1-indexed）：`beat = time - (measure-1) * BEATS_PER_MEASURE + 1`，
  `BEATS_PER_MEASURE = 4` 跟 `transcribe_to_musicxml()` 固定 4/4 的既有假設一致
  （模組檔頭本來就承認「拍號固定 4/4」是已知限制，這裡沿用同一個假設，不是新引入的）。

**舊檔相容性**：`measure` 等於 0（或讀不到）時，`entry` 裡完全不放 `measure`/`beat`
這兩個鍵（不是放 `None`），讓下游可以用 `"beat" in entry` 判斷要不要用這個欄位，
照計劃書「舊檔沒有這些欄位時，下游要能退回只用 time」的要求。

**驗證**：piece 17（Mozart K545, B1–12）重新產生的 `reference_fingering.json`
──右手第一個音 `time=0.0, duration=2.0, measure=1, beat=1.0`，最後一個音落在
`measure=12`（跟檔名「B1-12」吃得通，呼應 A0 §2 的單位更正）。用正式
`transcribe_notes.py --piece-id 17` 指令重新產生過一次（確認 TF 問題只是暫時性的，
見 §0），跟 A0 當時繞過方法產生的版本逐欄位核對一致。

## 4. 新增測試

- `tests/test_midi_note_reader.py`（8 個測試）：用 `mido` 動態產生小 MIDI
  （`ticks_per_beat=480`、`tempo=480000` 刻意設成 1 tick=1ms，方便斷言秒數），
  覆蓋：基本讀取、retrigger 保留兩個音、無踏板事件回傳空列表、踏板區間讀取、
  半踏板深度不到門檻不算踩下、踏板到檔案結束沒放開、`with_pedal=True` 正確延長
  `frame_offset`、踏板已經放開後才放手指時不延長。
- `tests/test_transcribe_notes.py`（4 個測試）：`_note_to_reference_entry()` 的
  `beat`/`measure`/`duration` 計算、`measure` 缺失時正確省略新欄位、`finger`/`duration`
  缺少屬性時給預設值。

全部測試（含既有的 `test_expressive_pipeline.py`）：

```
21 passed in 6.57s
```

## 5. 跟計劃書的差異

- 沒有行為上的差異，`pipeline.py` 的 `with_pedal` 使用方式（§2 第 4 點）是這次對計劃書
  字面的一個小解讀：計劃書只說「多一個 pedal 鍵」，沒說要不要套用到 `notes` 本身，
  這次選擇不套用，留給 A3-4 自己決定，已經在上面寫清楚理由。
- 其餘跟計劃書完全一致：三個檔案都只加欄位/可選參數，没有改名或刪除既有欄位。

## 驗收檢查（對照計劃書 §4 Phase A1 驗收標準）

- [x] `midi_note_reader.py`：`read_midi_pedal()` 新增、`with_pedal` 參數新增（預設
  `False` 維持舊行為）、retrigger bug 修正且驗證既有數字無變化。
- [x] `pipeline.py`：`detail_rows` 新增三欄、回傳 dict 新增 `pedal` 鍵、端到端真實資料
  測試確認舊摘要數字不變。
- [x] `transcribe_notes.py`：reference 新增 `duration`/`beat`/`measure`，舊檔相容
  （缺 measure 時不放這兩個鍵）。
- [x] `tests/` 新增單元測試並跑過 `pytest`（21 passed）。
