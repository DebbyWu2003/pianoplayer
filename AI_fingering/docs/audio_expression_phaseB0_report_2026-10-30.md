# Phase B0 報告：Part B 前置確認（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §5 Phase B0。只讀不改，
> 沒有新增/修改任何程式碼。

## 1. `expressive_pipeline.compute_local_arousal()`

讀完整個函式（`expressive_pipeline.py` L49 起）。重點：

- **輸入欄位**：`onset_time`、`offset_time`、`onset_vel`、`temp_midi`——這是 PIG
  pipeline 的命名慣例（跟 `pig_pipeline.parse_pig_txt()` 的輸出欄位名一致），
  **不是** `performance_alignment.align_performance_to_reference()` 的 `pairs`
  用的命名（`perf_onset`/`perf_duration`/`velocity`/`pitch`）。Phase B1 要直接重用
  這支函式算「演奏端 arousal」時，需要先把 `pairs` 重新命名/整理成這四個欄位名，
  不能直接餵 `pairs` 進去。
- **四個成分跟權重**（`_RAW_WEIGHTS = {"tempo": 0.35, "dynamics": 0.20, "interval":
  0.10, "staccato": 0.10}`，扣掉不適用的 density 後重新正規化到總和 1）：

  | 成分 | 正規化後權重 | 算法 |
  |---|---:|---|
  | tempo | 0.467 | 局部 BPM（`60/IOI`，IOI 用 `MIN_IOI_SECONDS=0.05` 防除零）餵給 `expression_analysis._tempo_to_arousal()` |
  | dynamics | 0.267 | velocity 餵給 `midi_expression_features._velocity_to_dynamics_level()` 再轉 `expression_analysis._dynamics_to_signal()` |
  | interval | 0.133 | 跟前一個音的音高差（絕對值），`/12` 正規化（一個八度封頂） |
  | staccato | 0.133 | gate ratio（`duration/下一個音的onset間隔`）< 門檻就是 +1（斷奏→激動），否則 -1 |

  **這四個權重跟算法，Phase B1 的演奏端 `perf_arousal` 要直接重用這支函式本身**
  （不是自己重新複製公式），才能保證跟樂譜端 arousal（`expression_analysis`／
  `expressive_pipeline` 既有、VGMIDI 驗證過方向性的版本）用的是同一套邏輯，前後
  一致——這是計劃書 B0 第 1 點講的用意，確認過函式介面之後，B1 的實作方式已經清楚：
  把 `pairs` 整理成 `{"onset_time": perf_onset, "offset_time": perf_onset+perf_duration,
  "onset_vel": velocity, "temp_midi": pitch}` 這個形狀的 DataFrame 餵進去即可。
- **第一個音的邊界處理**：`ioi = np.diff(onsets, prepend=onsets[0])` 讓第一個音的
  IOI 變成 0（會被夾成極端高速的假訊號），程式碼已經有特別處理：
  `tempo_signal[0] = tempo_signal[1]`（用第二個音的速度訊號頂替第一個音），這個
  邊界案例不用 B1 自己重新處理。

## 2. `expression_analysis.analyze_expression()` 輸出格式

讀完整個函式鏈（`build_measure_features()` → `compute_expression()` →
`_group_phrases()` → `analyze_expression()`）。

### `analyze_expression()` 回傳的 dict 結構

```python
{
    "input": str,
    "disclaimer": str,  # 固定的「非情緒偵測模型」免責聲明
    "data_availability": {"key_signature": bool, "tempo": bool, "dynamics": bool},
    "warnings": [str, ...],  # 資料不足時的提示
    "measures": [
        {"measure": int, "valence": float, "arousal": float, "tag": str, "tag_zh": str,
         "suggestion_zh": str, "key_mode": str, "key_fifths": int, "tempo_bpm": float,
         "dynamics_level": float, "note_count": int, "dissonance": float,
         "chromatic_ratio": float, "staccato_ratio": float},
        ...
    ],
    "phrases": [
        {"start_measure": int, "end_measure": int, "tag_en": str, "tag_zh": str,
         "suggestion_zh": str, "avg_valence": float, "avg_arousal": float},
        ...
    ],
}
```

### `_group_phrases()` 的樂句分組邏輯

把**連續、`tag_en` 標籤相同**的小節合併成一個樂句（`tag_en` 是四象限標籤之一：
`bright`/`tender`/`tense`/`melancholic`，或 `neutral`），回傳 `start_measure`/
`end_measure`/`avg_valence`/`avg_arousal`。**這個分組依據是「情緒標籤連續相同」，
不是單純的小節範圍**——如果 Phase B1 要用這個函式幫演奏端的片段分組，需要先把
演奏端也算出跟樂譜端一致的 `MeasureExpression` 物件（含 `tag_en`）才能套用，
不能直接拿 `_group_phrases()` 處理原始的逐音資料。**對 B1 比較實際的做法**：
計劃書本身已經寫了退路——「有小節和樂句資訊時用
`expression_analysis._group_phrases()`，沒有的話用 8 秒滑動視窗」，B1 開工時
再依實際情況（有沒有 MusicXML／`measure` 欄位）決定走哪條路，這裡只需要先確認
`_group_phrases()` 吃的是「已經算好標籤的小節序列」，不是任意的逐音資料。

## 跟計劃書的差異

沒有發現落差。計劃書 B0 要讀的兩個函式，介面跟內部邏輯都跟描述一致，這次確認後
**B1 的實作方式已經更具體化**（見上面 §1 最後一段），不是只停留在「讀過」而已。

## 驗收檢查（對照計劃書 §5 Phase B0）

- [x] 讀 `expressive_pipeline.compute_local_arousal()`，確認四個成分的權重跟算法，
  確定 B1 要直接重用這支函式（換欄位名餵進去），不是重新複製公式。
- [x] 讀 `expression_analysis.analyze_expression()` 的輸出格式，含 `measures`／
  `phrases` 兩個鍵的確切結構，以及 `_group_phrases()` 的分組依據（標籤連續相同，
  不是任意小節範圍）。
