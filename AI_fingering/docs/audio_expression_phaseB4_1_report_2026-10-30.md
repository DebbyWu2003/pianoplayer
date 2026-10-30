# Phase B4-1 報告：EMOPIA 方向性檢查（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §5 Phase B4 第 1 項
> （不需要使用者介入）。新檔案：`validate_emotion_scoring.py`。
> **B4 的其他項目**（B4-2 使用者自錄不同意圖、B4-3 KTH 規則選做、B4-4 聽者
> 評分選做）**這次沒有做**——B4-2 標記決策 D7 🛑，需要使用者先提供會彈的
> 曲目清單才能開始，留到之後集中跟使用者確認，不是忘記做。

## 1. 資料

從 Zenodo 下載 EMOPIA 1.0（`https://zenodo.org/records/5090631/files/
EMOPIA_1.0.zip`，Hung et al. 2021），解壓到 `AI_fingering/emopia_data/`
（沒有加進版本控制，跟 `vgmidi_data/`／`pianovam_sample/` 同一個慣例，已經
加進 `.gitignore`）。1078 個 MIDI 檔案，檔名前綴 `Q1`~`Q4` 對應 Russell
circumplex 模型的四象限（`Q1`＝高喚醒＋正向、`Q2`＝高喚醒＋負向、`Q3`＝低
喚醒＋負向、`Q4`＝低喚醒＋正向）。依喚醒程度分兩群：`Q1+Q2`（高喚醒）vs
`Q3+Q4`（低喚醒）。

## 2. 方法

對每首曲子的全部音符（不分段，EMOPIA 的標籤是整個 clip 一個，不是逐片段），
用 `expressive_pipeline.compute_local_arousal()`（跟 Phase B1 `perf_arousal`
同一套函式/權重，見 `docs/audio_expression_phaseB0_report_2026-10-30.md`）
算出逐音局部 arousal，取整首平均。拿這個平均值去分高/低喚醒兩群，算 AUC
（`sklearn.metrics.roc_auc_score`）。

## 3. 結果：清楚、乾淨的正面結果

全部 1078 首都成功算出 `perf_arousal`（0 首因為音符太少被跳過）：

| 象限 | n | 平均 perf_arousal | 標準差 |
|---|---:|---:|---:|
| Q1（高喚醒＋正向） | 250 | 0.516 | 0.074 |
| Q2（高喚醒＋負向） | 265 | 0.526 | 0.086 |
| Q3（低喚醒＋負向） | 253 | 0.314 | 0.128 |
| Q4（低喚醒＋正向） | 310 | 0.312 | 0.112 |

高喚醒（Q1+Q2，n=515）平均 **0.521**，低喚醒（Q3+Q4，n=563）平均 **0.313**，
兩群分得很開（高喚醒兩個象限彼此接近、低喚醒兩個象限彼此接近，但高低之間
差距明顯大於同組內的差距——跟「這個指標主要反映喚醒維度，不反映正負向」的
預期完全吃得通，呼應 VGMIDI 當時的發現：這套方法對 arousal 方向性有效，
valence 沒有驗證出相關性）。

**AUC = 0.949**——這是一個清楚的正面結果，比預期好。

## 4. 誠實的限制（計劃書原文就寫明的，這裡不是事後找藉口）

這個結果**只能證明「`compute_local_arousal()` 的線索方向沒有搞反」**：
EMOPIA 的高/低喚醒標籤大多來自**作曲本身**的性質（這首歌寫起來就是快節奏
大聲的搖滾、還是慢節奏輕柔的抒情曲），不是「同一首曲子，演奏者刻意彈得激動
或平靜」的對照。這次驗證完全沒有用到任何「演奏處理」的變化——EMOPIA 的 MIDI
本來就是從對應曲風的真實演奏/MIDI 轉出來的，高喚醒的曲子本身音符密度高、
速度快、力度大是曲子寫作本身的特性，不是這次方法偵測到了「演奏者的表情
處理」。

**這個限制不會因為 AUC 很高就消失**——AUC=0.949 證明的是「如果你拿兩首風格
差很多的歌來比，這套公式分得出哪首比較激動」，不是「如果同一個人用不同心情
彈同一首歌，這套公式分得出差別」。後者才是這個系統真正要評的事情（使用者
演奏時的表情處理），需要 Phase B4-2（使用者自己錄不同意圖的演奏）才能驗證，
這次還沒做。

## 5. 測試

`tests/test_validate_emotion_scoring.py`，9 個測試：

| 測試 | 驗證什麼 |
|---|---|
| `test_quadrant_from_filename`（6 組參數化） | 檔名前綴解析正確（Q1~Q4 對應，不合法前綴回傳 `None`） |
| `test_quadrant_sets_cover_all_four_and_do_not_overlap` | 高/低喚醒集合不重疊、剛好覆蓋 Q1~Q4 |
| `test_compute_piece_arousal_higher_for_fast_loud_piece` | 合成的「快+大聲+斷奏」MIDI 算出的 `perf_arousal` 確實比「慢+小聲+圓滑」的高（不用跑整個 EMOPIA 就能測到欄位轉換邏輯本身對不對） |
| `test_compute_piece_arousal_returns_none_for_too_few_notes` | 音符太少時回傳 `None`，不是硬算一個不可靠的值 |

全部測試（含既有的）：

```
86 passed
```

## 驗收檢查（對照計劃書 §5 Phase B4-1）

- [x] 用 EMOPIA 的 MIDI 跑 B1 用的 `compute_local_arousal()`，分出高/低喚醒
  象限，報 AUC（0.949）。
- [x] 誠實標註限制：這項只證明線索方向沒錯，不能證明能評演奏表情（§4）。
- [x] 產出 `emopia_arousal_validation.csv`（1078 筆逐曲結果）。
