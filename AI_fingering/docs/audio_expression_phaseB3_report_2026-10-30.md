# Phase B3 報告：一致性評分與建議（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §5 Phase B3。新檔案：
> `emotion_scoring.py`。計劃書第 4 點（選做：用 LLM 改寫建議）這次沒有做，
> 不影響核心驗收標準。

## 1. 核心設計：把 7 個線索統一轉成同一個符號方向

`expression_cues.extract_cues()` 回傳的 7 個線索裡，有幾個的「正值方向」跟
`emotion_cue_profiles` 表格的方向定義不一致（B1 當時是依「跟整首比起來的相對
變化」設計，不是依「情緒表要的方向」設計），這次在 `_signed_cue_vector()`
統一轉換：

- `tempo_ratio`：B1 定義是「局部速度 ÷ 整首速度」，數值**小**＝彈得**快**，
  跟情緒表「速度：+1＝快」方向相反，轉成 `1 - tempo_ratio` 翻正。
- `attack_sharpness`：B1 定義是「片段 ÷ 整首」比值，`>1`＝比整首更尖銳，
  跟情緒表「起音：+1＝強」方向一致，轉成 `attack_sharpness - 1` 置中（純位移，
  不影響方向）。
- `legato`/`legato_var`/`timing_var`：B1 回傳**原始值**（沒有跨片段正規化），
  這裡才做跨片段 z-score（重用 B1 的 `_robust_zscore()`），z-score 不翻轉
  正負號，直接跟情緒表方向一致。
- `level`/`level_var`：B1 已經是 z-score，方向跟情緒表一致，原樣使用。

轉換完之後，每個片段的 7 維向量跟 `emotion_cue_profiles` 的方向向量（只看
方向不是 0 的線索）做加權 cosine similarity，片段平均後從 `[-1,1]` 映射到
`0–100`。

## 2. arousal 曲線跟隨度：目標曲線的退路有一個誠實的簡化

計劃書要求目標曲線用「`expression_analysis` 的逐小節 arousal（MusicXML），
或 `compute_local_arousal()` 作用在參考序列上（PIG）」。這次**只實作了第二條
路**（`target_arousal_from_reference()`），MusicXML 那條路沒有實作——因為那
需要呼叫端先準備好對應的 MusicXML 分析結果並對齊到片段，這支模組只負責
「拿到兩條曲線之後怎麼算分數」（`arousal_following_score()`），不負責「目標
曲線從哪裡來」，呼叫端有 MusicXML 分析時可以直接把數字餵進來，一樣能用。

**`target_arousal_from_reference()` 有一個已知限制，不是忘記接的 bug**：
`reference`（`transcribe_notes.py` 存的固定指法參考）本身**沒有力度資料**
（跟 Phase A3「力度目標符合度沒有接上真實資料」是同一個資料缺口），這裡對
所有參考音符用同一個假設 velocity（`DEFAULT_REFERENCE_VELOCITY=64`），
`compute_local_arousal()` 公式裡的力度成分因此變成常數、不貢獻任何變化——
算出來的目標曲線只反映速度（音符密度/IOI）、音程、斷奏三個成分，不是完整
四成分版本。已經在模組檔頭清楚寫明，不是悄悄降級。

**已經把這個分數標示「參考用」**：`arousal_following_score()` 的 `notes_zh`
固定附一句「⚠️ 參考用：樂譜端 arousal 的效度只驗證到 r≈0.2，這個分數不代表
精確的對錯，只能看大方向」，跟計劃書要求一致。

## 3. 建議生成：用「對齊程度」排序，不是用「絕對值大小」排序

`generate_advice()` 對每個相關線索算 `對齊程度 = weight × direction × 平均值`
——數值越**小（越負）**代表這個線索越偏離目標方向（方向抓反了，或力度不夠），
不是看線索本身數值的絕對大小。這樣可以正確處理「這個線索已經往對的方向走、
只是沒那麼極端」跟「這個線索完全往反方向走」兩種情況的優先順序（後者才該被
優先點出來）。模板集中在 `ADVICE_TEMPLATES_ZH`（7 個線索 × 2 個方向）。

## 4. 測試

`tests/test_emotion_scoring.py`，12 個測試：

| 測試 | 驗證什麼 |
|---|---|
| `test_signed_cue_vector_inverts_tempo_and_centers_attack_sharpness` | `tempo_ratio`/`attack_sharpness` 的符號轉換正確 |
| `test_category_consistency_high_for_matching_profile` | 線索完全符合「快樂」方向的合成資料 → 分數 > 80 |
| `test_category_consistency_low_for_opposite_profile` | 同一份資料拿去跟「悲傷」比（方向完全相反）→ 分數 < 20 |
| `test_category_consistency_handles_unspecified_emotion` | 「不指定」回傳 `None`，不是 0 或報錯 |
| `test_category_consistency_too_few_segments_returns_none` | 只有 1 個片段時不計分 |
| `test_arousal_following_score_high_for_correlated_curves` | 兩條正相關曲線 → 高分，且 `notes_zh` 有「參考用」標示 |
| `test_arousal_following_score_low_for_inverted_curves` | 兩條完全反相關曲線 → 低分 |
| `test_arousal_following_score_too_few_points_returns_none` | 配對數太少不計分 |
| `test_target_arousal_from_reference_groups_by_measure` | 依小節分組，數值在合理範圍 |
| `test_target_arousal_from_reference_empty_returns_empty_list` | 空參考回傳空清單，不報錯 |
| `test_generate_advice_flags_the_most_mismatched_cues` | 想表達快樂卻彈得像悲傷時，速度/力度這類明顯反向的線索被點出來 |
| `test_generate_advice_empty_for_unspecified_emotion` | 「不指定」回傳空清單 |

全部測試（含既有的）：

```
77 passed
```

## 5. 真實資料驗證（不是 pytest，手動跑的 sanity check）

拿 piece 17（Mozart K545, B1–12）的合成演奏（跟前幾個 Phase 一樣的做法），
`extract_cues()` 切出 12 個片段，對 5 類情緒分別算類別一致性分數：

```
快樂  40.4
悲傷  59.6
溫柔  65.6
激昂  34.4
不安  52.5
```

分數有明顯分散（34~66），不是所有情緒都算出同一個數字，顯示這個合成演奏的
線索組合（固定假設奏法比例、跟音高相關的力度模式）確實跟某些情緒方向比較
接近——這只是驗證管線跑得通、分數有鑑別力，不代表這份合成資料本身有任何
「真的」情緒意圖（它本來就是為了測試隨便湊出來的）。

`target_arousal_from_reference()` 算出 12 個小節的目標 arousal，跟演奏端
`perf_arousal` 的 `arousal_following_score` 是 77.97（Spearman ρ=0.56，
12 對）——分數偏高是合理的，因為這份合成演奏本身就是直接照參考的拍數/音高
算出來的，演奏端 arousal 跟參考端 arousal 用的輸入資料高度相關。

`generate_advice()` 針對「悲傷」生成 4 條建議（1 句開頭 + 3 條），內容合理
（例如指出速度/力度跟目標方向不符的地方）。

## 驗收檢查（對照計劃書 §5 Phase B3）

- [x] 類別一致性：線索向量跟目標方向向量做加權 cosine similarity，片段平均
  映射到 0–100。
- [x] arousal 曲線跟隨度：Spearman(目標,演奏) 映射到 0–100，**已標示「參考用」**。
- [x] 建議生成：找出跟目標方向差最多的線索，套中文模板。
- [~] （選做）用 LLM 改寫建議——**這次沒做**，不影響核心驗收標準，之後要做
  時再載入 `claude-api` skill。
- [x] 真實資料（piece 17）端到端跑過，五類情緒分數有鑑別力、不是常數。
