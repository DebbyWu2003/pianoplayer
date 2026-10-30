# Phase B1 報告：演奏表情線索萃取（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §5 Phase B1。新檔案：
> `expression_cues.py`。

## 1. 跟計劃書字面不完全一樣的設計決定

### 1.1 片段劃分：改用「依小節號切」，不是直接套用 `_group_phrases()`

計劃書寫「有小節和樂句資訊（MusicXML，或 A1 存的 `measure`）時，用
`expression_analysis._group_phrases()`」。Phase B0 讀完這支函式才發現：
`_group_phrases()` 的分組依據是「**連續、情緒標籤相同**的小節」，它要吃的輸入是
已經算好 `tag_en`（bright/tender/tense/melancholic/neutral）的小節序列，不是任意
的逐音演奏資料——演奏資料（`pairs`）沒有這種樂理標籤，沒辦法直接套用。

**改成**：直接依參考端 `ref_time` 推算小節號（固定 4/4，跟 `transcribe_notes.py`
一致），每個小節切一段。這仍然符合計劃書同一句話列出的「有小節…資訊」這個條件
（小節號本身就是一種可用的小節資訊），只是不經過 `_group_phrases()` 這一層。
沒有參考（`ref_time` 全部是 `None`）時，自動退回計劃書寫的另一個方案：固定
`window_s`（預設 8 秒）的視窗，覆蓋整首演奏的時間範圍。

### 1.2 視窗切法：不重疊（tumbling），不是真的「滑動」

計劃書寫「8 秒滑動視窗」，字面上像是有重疊的 rolling window。這裡實作成**不重疊**
的固定視窗（0–8s、8–16s、16–24s…）——因為 `extract_cues()` 的輸出是要給 Phase
B2/B3 拿去跟情緒對照表比較的**離散片段**，重疊視窗會讓相鄰片段的線索高度相關，
對後面的比較沒有幫助，反而會讓「哪一段符合哪種情緒」的判斷變得模糊。

## 2. 重用既有函式，不重新發明

- **`perf_arousal`**：直接呼叫 `expressive_pipeline.compute_local_arousal()`
  （Phase B0 已經確認它的輸入形狀跟四個成分權重），把 `pairs` 的欄位名換成
  `onset_time`/`offset_time`/`onset_vel`/`temp_midi` 餵進去——跟樂譜端 arousal
  用同一套權重，不是另外複製一份公式。
- **`legato`/`legato_var`**：重用 `sound_metrics.articulation()` 內部算 gate
  ratio 的邏輯。這次把它**抽成獨立的公開函式** `sound_metrics.compute_gate_ratios()`
  （原本是寫在 `articulation()` 裡面的區域變數），讓 `articulation()` 跟
  `extract_cues()` 共用同一份計算，不是各自算一次。`articulation()` 本身的行為
  完全沒變（純粹抽函式，既有 7 個測試仍然全過）。
- **`tempo_ratio`/`timing_var`**：重用 `sound_metrics._fit_global_tempo()`
  （A3-2 的 Theil–Sen 全曲速度擬合）當基準。

### 2.1 順手修的一個小缺口：`_fit_global_tempo()` 沒有防呆完全沒有 `ref_time` 的情況

寫測試時發現：`build_self_alignment()`（沒有參考時的退路）產生的 `pairs`，
`ref_time` 全部是 `None`。`_fit_global_tempo()` 原本只檢查「配對數夠不夠」，沒有
檢查 `ref_time` 是不是全部缺值，直接把全 NaN 的陣列餵給 `scipy.stats.theilslopes`，
會印出一堆 `RuntimeWarning`（雖然不會真的崩潰，`theilslopes` 對全 NaN 輸入回傳
NaN，不是拋例外）。這個路徑之前沒有任何既有程式碼會踩到（`sound_metrics.timing()`
在沒有參考時根本不會被呼叫，見 Phase A5），這次 `extract_cues()` 第一次讓它曝露
出來。修法：`_fit_global_tempo()` 先用 `pairs.dropna(subset=["ref_time"])` 篩過，
沒有參考時乾淨地回傳 `None`，不印警告。

## 3. 九個線索欄位

| 欄位 | 這次的計算方式 |
|---|---|
| `tempo_ratio` | 片段內 Theil–Sen 局部速度 ÷ 全曲速度，再除以**所有片段**這個比值的中位數 |
| `level` | 片段平均 velocity，用所有片段的中位數/IQR 做穩健 z-score |
| `level_var` | 片段 velocity 標準差，同一套 z-score |
| `legato` | 片段內 gate ratio 平均值（原值，不正規化） |
| `legato_var` | 片段內 gate ratio 標準差（原值） |
| `timing_var` | 片段內時間殘差（扣掉全曲速度）標準差，毫秒（原值） |
| `attack_sharpness` | 片段 velocity p90−中位數，除以整首同一個量 |
| `pedal_ratio` | 片段被踏板覆蓋的時間比例（原值，沒有踏板資料時是 `None` 不是 0——跟
  `sound_metrics.articulation()` 的既有慣例一致） |
| `perf_arousal` | `compute_local_arousal()` 片段內平均，[-1, 1] |

片段數 < `MIN_SEGMENTS_FOR_NORMALIZATION`（3）時，所有需要跨片段正規化的欄位
（`tempo_ratio`/`level`/`level_var`）直接是 `None`，不硬算一個不可靠的 z-score。

## 4. 測試

`tests/test_expression_cues.py`，9 個測試。用 5 個小節的合成演奏（第 2 小節刻意
彈快、大聲、圓滑、踩踏板，其餘小節正常），驗證每個線索都抓得到這個對比：

| 測試 | 驗證什麼 |
|---|---|
| `test_phrase_segmentation_produces_one_segment_per_measure` | 5 個小節切出 5 個片段 |
| `test_window_segmentation_used_without_reference` | 沒有參考時自動退回視窗切法，片段數跟時長/`window_s` 吃得通 |
| `test_level_cue_flags_the_loud_measure` | 刻意彈大聲的那個小節 `level` 是正值且比其他小節都高 |
| `test_legato_cue_flags_the_legato_measure` | 刻意圓滑的那個小節 `legato` > 0，其他小節（刻意斷奏）< 0 |
| `test_tempo_ratio_flags_the_fast_measure` | 刻意彈快的那個小節 `tempo_ratio` < 1，比其他小節都小 |
| `test_pedal_ratio_only_covers_flagged_segment` | 踏板只蓋住某一段時，`pedal_ratio` 正確只有那一段接近 1、其他接近 0 |
| `test_perf_arousal_higher_for_fast_loud_measure` | 快+大聲的小節 `perf_arousal` 比其他小節高 |
| `test_empty_alignment_returns_empty_dataframe` | 完全沒有配對資料時回傳空表，不報錯 |
| `test_too_few_segments_skips_normalization_gracefully` | 只有 1 個片段時，正規化欄位是 `None`，不是亂算的數字 |

**寫測試時踩到的陷阱（記錄起來避免下次重踩）**：一開始用
`onset = ref_time * SPQ * factor` 各自獨立換算某個小節的演奏時間，在「刻意彈快」
的小節把 `factor` 設成 0.5 時，算出來的時間往回跳，跟前一個小節的音在時間軸上
撞在一起——LCS 對齊因為音高順序衝突漏掉了兩個音符，不是 `expression_cues.py`
本身的 bug，是測試資料構造的問題。改成**累積**計算 onset（每個音的 IOI 乘上
所屬小節的速度倍率，接在前一個音後面）解決，這跟 `validate_sound_metrics.py`
的 `inject_local_tempo_shift()` 是同一個技巧。

全部測試（含既有的）：

```
58 passed
```

## 5. 真實資料驗證（不是 pytest，手動跑的 sanity check）

拿 piece 17（Mozart K545, B1–12）造一個合成演奏（跟之前幾個 Phase 的做法一樣，
拍數乘 `SPQ=0.5` 還原成秒），`segment="phrase"` 切出 12 個片段（剛好對應 12 個
小節），`segment="window"`（8 秒）切出 3 個片段（總長約 24 秒）。`perf_arousal`
落在 0.42~0.52，數字分布合理，沒有任何例外。

## 驗收檢查（對照計劃書 §5 Phase B1 驗收標準）

- [x] `expression_cues.py` 新增，`extract_cues()` 介面跟計劃書一致。
- [x] 九個線索欄位全部實作。
- [x] 片段劃分支援「有參考用小節號」「沒有參考用固定視窗」兩種模式，差異已說明（§1.1）。
- [x] 力度相關線索對自己這次演奏的基準做正規化（§1 已知限制有寫在模組檔頭）。
- [x] `perf_arousal` 直接重用 `compute_local_arousal()`，跟樂譜端用同一套權重。
- [x] 片段數太少時正規化欄位退回 `None`，不硬算。
