# Phase A4 報告：指法 × 聲音的連結分析（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §4 Phase A4（研究亮點）。
> 新檔案：`fingering_sound_link.py`。照計劃書 §7 建議順序，排在 A5 之後做
> （A5 已經把整條管線接通，這裡才能直接拿 `pipeline.analyze()` 的真實輸出測試）。

## 1. 跟計劃書字面不完全一樣的設計決定（已在模組檔頭說明）

計劃書寫「後音的 `|timing residual|`」，字面上容易聯想到 `sound_metrics.timing()`
那種「扣掉 Theil–Sen 整體速度後、相對一份獨立參考樂譜的殘差」。**這次改成完全自我
參照**：後音的 IOI（跟前一個音的間隔）跟它前後幾個音 IOI 中位數的絕對差，velocity
也用同樣的「跟鄰近音中位數比」邏輯。

**理由**：計劃書同一段也寫「研究版本要在 PianoVAM 全部可用的錄音上跑」，但 PianoVAM
的錄音沒有對應的參考樂譜（A0/A5/A6 報告都記錄過這個資料缺口）——如果堅持用需要參考
的版本，A4 在 PianoVAM 上就完全跑不動，等於做不了計劃書要求的「研究版本」。自我參照
版本不需要任何參考樂譜，`timing_residual`/`velocity_anomaly` 用同一套「跟鄰近音比」
的邏輯，好解釋、好測試，而且剛好可以直接吃 A5 接通的 `pipeline.analyze()` 原始輸出
（`transitions`/`detail`），不用額外準備 `reference`。

## 2. 開工時抓到的真 bug：和弦造成 merge 列數暴增

**第一次跑真實 PianoVAM 資料時**（4 筆錄音，`transitions` 總筆數應該是
661+630+72+636=1999），疊起來的結果卻是 **4703 筆**，多了 2.35 倍！

**根因**：`transitions`/逐音聲音異常值表/前音指法表這三份表，原本都只用
`(hand, onset)` 當合併鍵。但同一手同時按下的和弦（多個不同音高、`onset` 完全相同）
會讓 `(hand, onset)` 不是唯一鍵——和弦有幾個音，這個鍵就重複幾次。三份表都有這個
重複，`pd.merge()` 在非唯一鍵上合併會變成**多對多笛卡兒積**，列數不當暴增，而且
是**悄悄發生的**（沒有報錯，`merged` 的列數就是看起來合理的一個數字，不會讓人直覺
覺得哪裡不對，只有拿去跟「應該有多少筆」的期望值對照才會發現）。

**修法**：合併鍵改成 `(hand, onset, midi_note)` 三個欄位一起用——和弦裡每個音高
不一樣，這樣才是真正唯一的鍵。`per_note_sound_anomaly()`／`_prev_fingers()`
的輸出欄位名也從 `pitch` 統一改成 `midi_note`，跟 `transitions` 的欄位名對齊。

修好後重跑：疊起來剛好是 **1999 筆**，跟 4 筆錄音 `transitions` 的總筆數完全一致。
補了一個回歸測試 `test_chord_notes_do_not_inflate_merged_row_count`（刻意造一個
3 個音高不同但 onset 相同的小和弦，斷言 `merged` 列數等於 `transitions` 列數）鎖住
這個修正。

**這個教訓值得記下來**：這類「merge 鍵不唯一造成悄悄的笛卡兒積」的 bug，**不會讓
程式報錯，只會讓數字看起來可信但其實是錯的**——這次全靠「疊起來的列數對不上個別
錄音總和」這個交叉檢查才抓到，單純跑過、沒有報例外，並不代表合併邏輯是對的。

## 3. 核心函式

- `per_note_sound_anomaly(detail_df)`：對每個音算 `timing_residual_abs_ms`
  （跟鄰近 2 個音 IOI 中位數的絕對差，毫秒）跟 `velocity_anomaly`（跟鄰近 2 個音
  velocity 中位數的絕對差），逐手分開算，不需要參考。
- `link_fingering_to_sound(transitions, detail_df)`：主函式。合併轉移跟聲音異常值
  後，做三組分組比較（`match_vs_mismatch`、`cost_real_top_vs_bottom_quartile`、
  `thumb_vs_other`），每組都用 Mann–Whitney U + Cliff's delta。另外生成給使用者看的
  中文建議（指法不同、聲音也比較不穩的轉移，依嚴重度排序，時間用跟 A3 一致的
  「分:秒」格式）。
- `aggregate_across_recordings(per_recording, recording_ids)`：研究版本用，把多筆
  錄音的結果疊起來再做一次分組比較，單筆錄音不夠大時才有統計檢定力。

## 4. 真實資料結果（PianoVAM，4 筆影片+MIDI 都有的本機錄音）

單筆錄音轉移數：661 / 630 / 72 / 636，共 **1999 個轉移**，其中 **788 處**指法跟
AI 建議不同（約 39%——這些是一般使用者自己彈的 PianoVAM 練習錄音，不是照著這個系統
的建議指法練過的，跟建議不完全一樣完全合理，不是系統的問題）。

### 整體分組比較（Mann–Whitney U + Cliff's delta，`δ` 的方向：group_a 相對 group_b）

| 分組 | 指標 | n_a / n_b | median_a / median_b | Cliff's δ | p |
|---|---|---:|---:|---:|---:|
| match vs mismatch | timing_residual (ms) | 1211 / 788 | 68.2 / 65.1 | −0.019 | 0.47（不顯著） |
| match vs mismatch | velocity_anomaly | 1211 / 788 | 4.5 / 5.0 | −0.021 | 0.44（不顯著） |
| cost_real 上四分位 vs 下四分位 | timing_residual (ms) | 500 / 500 | 64.1 / 88.3 | **−0.192** | <0.0001 |
| cost_real 上四分位 vs 下四分位 | velocity_anomaly | 500 / 500 | 5.5 / 4.5 | **+0.115** | 0.0016 |
| 拇指相關 vs 其他轉移 | timing_residual (ms) | 1103 / 896 | 78.1 / 41.1 | **+0.115** | <0.0001 |
| 拇指相關 vs 其他轉移 | velocity_anomaly | 1103 / 896 | 4.5 / 4.5 | +0.018 | 0.50（不顯著） |

Cliff's delta 的慣例判讀（Romano et al. 2006）：|δ|<0.147 算「可忽略」、0.147~0.33
算「小」、0.33~0.474「中」、≥0.474「大」。

### 誠實的判讀：假設只有部分支持，而且方向不完全一致

1. **「指法對不對」本身（match vs mismatch）跟局部聲音異常完全沒有關係**——兩個
   p 值都遠大於 0.05，效果量也接近 0。單純「這個音的指法跟 AI 建議是否一樣」，
   在這批資料上**看不出**跟聲音品質有關。
2. **人體工學負擔（`cost_real`）跟聲音品質的關係是「一半支持、一半相反」**：
   - velocity_anomaly 的方向跟假設一致：負擔重的轉移，力度確實比較容易突變
     （δ=+0.115，剛好在「可忽略」的邊界附近，不算強，但方向對）。
   - timing_residual 的方向**跟假設相反**：負擔重的轉移，時間反而比較規律
     （δ=−0.192，是四個比較裡效果量最大的一個，但方向是「負擔重→更穩」，不是
     「負擔重→更亂」）。合理的猜測（沒有驗證過，只是猜測）：遇到人體工學負擔重
     的轉移時，使用者可能會本能地放慢/謹慎處理，局部節奏反而比較守規矩；真正讓
     節奏亂掉的常常是「看起來簡單但速度快」的段落，不是「困難的轉移」本身。
3. **拇指相關轉移在節奏上確實比較不穩**（δ=+0.115，跟 cost_real 的效果量相當，
   median 78.1ms vs 41.1ms，將近兩倍），跟計劃書的假設「拇指穿指和跨指是重點觀察
   對象」方向一致；但力度上看不出差異（p=0.50）。

**整體結論**：效果量全部落在「可忽略～小」的區間，沒有一個達到「中」以上。
**部分方向跟假設一致（拇指轉移節奏較不穩、負擔重的轉移力度較不穩），部分方向
跟假設相反（負擔重的轉移節奏反而更穩）**，跟計劃書 §8「已知風險」事先寫好的
退路一致：「業餘演奏者的錯誤來源很多，不一定有顯著差異」——這次是「有顯著性
（n 夠大時 p 值容易顯著），但效果量小、方向不完全一致」，不是乾淨的正面結果，
照實記錄，不誇大。

## 5. 單筆錄音報告範例（給使用者看的版本）

```
你有 45 處指法跟建議不同，其中 21 處聲音也比較不穩定（時間不準或力度突變）。
0:09.19 換指時（力度突變 13），建議改練 AI 建議的 5 指（這次彈的是 1 指）。
0:48.64 換指時（時間偏差 4888ms、力度突變 9），建議改練 AI 建議的 2 指（這次彈的是 1 指）。
```

## 6. 測試

`tests/test_fingering_sound_link.py`，9 個測試：

| 測試 | 驗證什麼 |
|---|---|
| `test_per_note_sound_anomaly_flags_injected_jitter` | 刻意注入的時間/力度異常確實比乾淨的音符算出更高的異常值 |
| `test_first_note_has_no_timing_residual` | 第一個音沒有前一個音，`timing_residual` 是缺值不是 0 或報錯 |
| `test_cliffs_delta_known_values` | Cliff's delta 的已知邊界情況（完全分離=±1、交錯分布≈0） |
| `test_mismatch_group_shows_higher_anomaly_than_match_group` | 刻意製造的 mismatch+異常組合，統計檢定能正確抓出來（δ<−0.3, p<0.05） |
| `test_thumb_transitions_flagged_and_show_higher_anomaly` | 拇指分組邏輯正確、刻意製造的拇指異常能被偵測到 |
| `test_advice_mentions_mismatch_count_and_uses_mmss_format` | 建議文字正確帶數字跟「分:秒」格式 |
| `test_no_mismatches_returns_friendly_message` | 完全沒有 mismatch 時給正向訊息，不是空清單或錯誤 |
| `test_chord_notes_do_not_inflate_merged_row_count` | **鎖住 §2 的合併鍵修正**：和弦不會讓 `merged` 列數暴增 |
| `test_aggregate_across_recordings_pools_multiple_recordings` | 多筆錄音疊起來的邏輯正確（列數、`recording` 欄位、有做分組比較） |

全部測試（含既有的）：

```
48 passed
```

## 驗收檢查（對照計劃書 §4 Phase A4 驗收標準）

- [x] 產出 `fingering_sound_link_results.csv`（1999 筆，4 筆 PianoVAM 錄音疊起來）。
- [x] 產出 Phase 報告，包含研究版本的整體效果量。
- [x] **結果不是乾淨的正面結果**（效果量全部可忽略～小、部分方向跟假設相反），
  照實記錄，不管結果正面還是負面都算完成，符合計劃書驗收標準。
- [x] 單筆錄音的使用者報告格式（§5）跟計劃書範例一致。
- [x] 開工時發現並修正一個真的合併邏輯 bug（§2），補了回歸測試。
