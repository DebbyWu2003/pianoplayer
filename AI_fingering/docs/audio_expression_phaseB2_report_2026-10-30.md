# Phase B2 報告：情緒和線索的對照表（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §5 Phase B2。新檔案：
> `emotion_cue_profiles.py`。

## 1. 計劃書要求的 🔎 核對：嘗試過，沒有成功——誠實記錄

計劃書標記 🔎（不是 🛑，依工作規則不用停下來問使用者，查完就接著做）要求這次
開工時核對 Juslin & Laukka (2003) 原文 Table（*Communication of Emotions in
Vocal Expression and Music Performance: Different Channels, Same Code?*
*Psychological Bulletin*, 129(5), 770–814, DOI 10.1037/0033-2909.129.5.770），
修正「憤怒」「恐懼」「溫柔」三列，並寫上頁碼。**這次真的嘗試了，但沒有成功**：

1. **`WebFetch` 兩個原文 PDF 來源**：
   - `brainmusic.org/EducationalActivities/Juslin_emotion2003.pdf`（Juslin &
     Laukka 2003 本文）
   - `speech.kth.se/publications/pdfs/bresin_r.pdf`（Bresin 博士論文，裡面也
     整理了 Juslin 的線索表）

   兩次 `WebFetch` 都回報**無法可靠讀出表格內容**（PDF 文字層壓縮/編碼格式的
   問題，不是檔案太大或連不上）。沒有逐欄文字，當然也沒有頁碼可以寫。

2. **`WebSearch` 多個二手來源**：
   - Bresin & Friberg (2000)，*Computer Music Journal* 24(4), 44–63 的
     Table 1（KTH Director Musices 規則設定表，不是 Juslin 原表，但引用了
     Juslin 的線索方向）。
   - PMC 上幾篇引用 Juslin & Laukka (2003) Table 7/8 的後續綜述論文
     （例如討論「音樂傳達的是情感維度不是離散情緒類別」的論文）。

   找到的二手摘要**互相矛盾**：其中一個摘要說「恐懼」的奏法線索是 legato
   （圓滑），跟計劃書原本的預設值（奏法方向 `-1`，偏斷奏）相反。這個矛盾本身
   也符合文獻裡常見的結論——**恐懼是 Juslin & Laukka (2003) 自己報告裡，跨研究
   最難一致溝通、結果最分散的情緒類別**，不是我這次查得不夠仔細。

3. **結論**：沒有任何管道能可靠讀到原文逐欄文字，這次維持計劃書原本的預設值
   **不變**，不基於互相矛盾、沒驗證成功的二手資料去改「憤怒」「恐懼」「溫柔」
   三列——引入一個沒驗證過的改動，比保留原本已經標明「待驗證」的預設值更糟。
   「快樂」「悲傷」兩列是計劃書作者已經核對過的，這次原封不動照抄。

**建議**：如果之後要正式寫進論文，使用者應該用學校圖書館的資料庫存取權限
親自核對原文 Table 7/8——機構訂閱通常能看到完整文字層的 PDF，不會有這次
`WebFetch` 工具遇到的抽取問題。這個待辦已經寫進 `emotion_cue_profiles.py`
檔頭，不會因為沒寫進這份報告就被忘記。

## 2. 實作

`emotion_cue_profiles.py`：

- `CueDirection`：一個線索對某個情緒的方向（`+1`/`-1`/`0`）跟權重的資料類別。
- `EMOTION_PROFILES`：5 類情緒（`快樂`/`悲傷`/`溫柔`/`激昂`/`不安`——用跟
  Phase B5 計劃的下拉選單一致的短標籤，`激昂`＝憤怒、`不安`＝恐懼）× 7 個線索
  （跟 `expression_cues.extract_cues()` 的欄位名直接對齊：`tempo_ratio`/
  `level`/`level_var`/`legato`/`legato_var`/`timing_var`/`attack_sharpness`，
  `pedal_ratio`/`perf_arousal` 不在這張表裡——踏板沒有明確的 Juslin 線索方向，
  `perf_arousal` 是 B3-2「不指定」模式單獨用的）。
- `get_profile(emotion)`：查表，情緒名稱不存在（例如「不指定」）時回傳
  `None`，呼叫端（B3）自己決定退回 arousal 曲線跟隨度。
- **所有權重起始值統一是 `1.0`**（`DEFAULT_WEIGHT` 常數），表格裡「強」「很
  不規則」這類形容詞**只當描述性註解**，不代表起始權重不一樣——嚴格照計劃書
  「權重起始值全部是 1」的要求，不要自己加碼。

## 3. 測試

`tests/test_emotion_cue_profiles.py`，7 個測試：

| 測試 | 驗證什麼 |
|---|---|
| `test_all_five_emotions_present_with_expected_labels` | 5 類情緒標籤跟計劃書一致 |
| `test_every_emotion_has_all_seven_cue_names` | 每個情緒都有全部 7 個線索欄位 |
| `test_all_directions_are_valid_and_weights_start_flat_at_one` | 方向只能是 -1/0/1，**所有權重都是 1.0**（鎖住「不要自己加碼」這個規則） |
| `test_happy_and_sad_match_the_pre_vetted_plan_table_exactly` | 快樂/悲傷兩列跟計劃書原表逐項比對一致 |
| `test_happy_and_sad_are_exact_opposites` | 快樂/悲傷方向逐項相反（交叉檢查抄錄正確） |
| `test_get_profile_returns_none_for_unspecified_or_unknown_emotion` | 「不指定」跟亂打的字都回傳 `None` |
| `test_get_profile_returns_same_object_as_dict_lookup` | `get_profile()` 跟直接查字典結果一致 |

全部測試（含既有的）：

```
65 passed
```

## 驗收檢查（對照計劃書 §5 Phase B2）

- [x] 5 類情緒 × 7 個線索的對照表，格式是「方向 + 權重」。
- [x] 快樂/悲傷兩列照計劃書原樣（作者已核對過）。
- [~] 🔎 核對原文修正憤怒/恐懼/溫柔三列：**嘗試了，工具限制沒有成功**，
  誠實記錄過程，維持原預設值不變，沒有寫得出頁碼（因為沒讀到原文）。
- [x] 權重起始值全部是 1，寫成常數，註明「假設值，待 B4 校準」。
- [x] 「不指定」模式查表回傳 `None`，不硬套。

---

## 補記（2026-11-17）：線索方向依據改為 Eerola et al. (2013)

Juslin & Laukka (2003) 原文對照表無法取得（APA 付費資料庫，台科大未訂閱），改以開放取用的
Eerola, Friberg & Bresin (2013, *Frontiers in Psychology*, 4, 487) 為線索方向依據。對照其 Table 1 後，
`emotion_cue_profiles.py` 的速度／音量／奏法三欄與論文一致，**數值不需修改**；唯一疑點是「不安」的音量
（論文把憤怒與恐懼合併為「恐怖」，結果是變大聲），維持現值並列為限制。碩論與國科會計畫書的引用寫法見
`docs/nstc_references_verified_2026-11-17.md` 第 6 節。
