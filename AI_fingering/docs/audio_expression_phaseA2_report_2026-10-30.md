# Phase A2 報告：演奏 ↔ 練習譜逐音對齊（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §4 Phase A2。
> 新檔案：`performance_alignment.py`。照計劃書要求直接 import
> `learning_gate._align_by_pitch`，沒有複製一份；已在 `learning_gate.py` 加一行註解
> 說明這個共用關係。

## 1. 設計：跟計劃書一致，兩個單位落差需要特別處理

`align_performance_to_reference(detail_df, reference, *, chord_tol_s=0.05)` 完全照
計劃書的函式介面和回傳格式（`pairs`/`missed`/`extra`/`per_hand`）實作。跟計劃書寫的時候
不一樣的地方，是 Phase A0/A1 已經發現、這次要認真處理的兩個落差：

1. **`reference` 的 `time` 是拍數，`detail_df` 的 `onset` 是秒數**——這個函式本身不做
   單位換算（不確定使用者/呼叫端想用什麼速度基準換算），只負責「對齊」，回傳的
   `pairs` 同時保留 `perf_onset`（秒）跟 `ref_time`（拍）兩欄，換算交給下游（A3 的節奏
   指標，那裡本來就要做 Theil–Sen 回歸去估這個換算關係，見 A0 報告 §2）。
2. **和弦分組的容忍度，演奏端跟參考端不能共用同一個數字**：
   - 演奏端（`detail_df.onset`，秒）用 `chord_tol_s`（預設 0.05 秒）。
   - 參考端（`reference` 的 `time`，拍數）用獨立的 `REF_CHORD_TOL_BEATS = 0.06`——
     因為 `reference_fingering.json` 的和弦音符本身就不是真的同時（`transcribe_notes.py`
     讀回指法時，`pianoplayer.musicxml_io.noteseq_from_part()` 對和弦套用
     `chord_note_stagger_s=0.05`，人工錯開最多 0.05 拍，不是對齊誤差，是刻意設計），
     容忍度要蓋住這個已知的錯開幅度，才不會把同一個和弦誤判成兩個獨立音符而對不起來。
     這個常數標成「起始值，待 A6 校準」，跟計劃書 §0 的工作規則一致。

## 2. 和弦分組邏輯 `_chord_grouped_order()`

依時間排序後，把「跟同一組裡前一個音的時間差 <= tol」的音視為同一組（鏈式分組，
不是跟組內第一個音比較，避免和弦內部累積錯開時被容忍度誤判成同一組），組內依音高
由低到高重新排序。演奏端和參考端都呼叫同一個函式，只是容忍度不同——這就是計劃書
「演奏端和參考端都要這樣處理」的意思。

## 3. 測試

`tests/test_performance_alignment.py`，6 個測試，照計劃書驗收標準逐一造出來：

| 測試 | 驗證什麼 |
|---|---|
| `test_perfect_match_no_missed_no_extra` | 完全對上時 pairs/missed/extra 正確，`per_hand` 不包含兩邊都是 0 筆的手 |
| `test_missing_one_note_shows_up_in_missed` | 漏 1 個音 → 出現在 `missed` |
| `test_extra_note_shows_up_in_extra` | 多彈 1 個音 → 出現在 `extra` |
| `test_one_wrong_note_produces_one_missed_and_one_extra` | 彈錯 1 個音 → 對應的參考音進 `missed`，彈錯的音進 `extra` |
| `test_chord_order_reversal_still_aligns_correctly` | **關鍵測試**：參考序列和弦刻意用「高音先列」，使用者刻意「低音先彈」（兩者順序互相顛倒）。斷言 `n_pairs == 2`——如果沒有先分組排序，naive LCS 在這種雙向顛倒的序列上只能保留 1 個配對（LCS 沒辦法同時保留兩個方向相反的配對），這個斷言直接證明分組排序邏輯真的有在生效，不是裝飾性的程式碼 |
| `test_reference_without_duration_or_beat_fields_does_not_crash` | 舊格式 reference（沒有 `duration`/`beat`）不會讓函式壞掉，`ref_duration`/`ref_beat` 退回 `None` |

全部測試（含既有的）：

```
27 passed in 5.37s
```

### 額外的真實資料驗證（不是 pytest，手動跑的 sanity check）

拿 piece 17（Mozart K545, B1–12）**自己的** `reference_fingering.json`，用假設
`seconds_per_quarter=0.5`（跟 `transcribe_notes.DEFAULT_SECONDS_PER_QUARTER` 一致）
把拍數換算成秒數，造一個「完美演奏」（`real_finger` 直接複製 `ref` 的 `finger`），
餵進 `align_performance_to_reference()`：

- 右手 121/121、左手 72/72，全部配對成功，`missed`/`extra` 都是 0。
- 193 個配對裡指法全部一致（`real_finger == ref_finger` 的 mismatch 數 = 0）。
- 特別檢查了 A0 報告 §2 當時找到的真實和弦案例（左手 pitch 53 @ ref_time=18.95 跟
  pitch 60 @ ref_time=19.0，差 0.05 拍，是 `chord_note_stagger_s` 造成的真實和弦錯開）：
  兩個音都正確配對、指法正確，證明 `REF_CHORD_TOL_BEATS=0.06` 這個門檻在真實資料上
  確實蓋得住這個已知的錯開幅度。

## 4. 跟計劃書的差異

沒有結構性差異。函式簽章、回傳格式、對齊方法（直接 import `_align_by_pitch`）、
和弦分組的概念都跟計劃書一致。唯一的落差是計劃書寫的時候沒有特別提到「和弦分組容忍度
演奏端跟參考端要分開設」，這是 Phase A0/A1 發現兩邊時間單位不同之後，這次才具體
補上的實作細節，已經記錄在上面 §1。

## 驗收檢查（對照計劃書 §4 Phase A2 驗收標準）

- [x] `performance_alignment.py` 新增，介面跟計劃書一致。
- [x] 直接 import `learning_gate._align_by_pitch`，`learning_gate.py` 加了說明註解。
- [x] 和弦分組（onset 差小於容忍度視為同一組，組內依音高排序），演奏端和參考端都處理。
- [x] 左右手分別用 `hand` 欄位對齊，作法跟 `score_against_reference()` 一致。
- [x] 人工造出漏音/多音/錯音/和弦順序顛倒四種情境，`pairs`/`missed`/`extra` 都驗證正確。
- [x] 額外用真實 piece 17 reference 資料做了完整驗證（非必選，但確認了 A0/A1 找到的
  真實和弦錯開案例在這個函式上運作正確）。
