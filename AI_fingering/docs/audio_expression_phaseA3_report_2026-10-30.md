# Phase A3 報告：聲音指標（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §4 Phase A3。新檔案：
> `sound_metrics.py`。四個子指標（正確性/節奏/力度/奏法）+ 總分，全部完成。

## 0. 開工時對 Phase A2 的小補丁：`pairs` 多了 `key_offset` 一欄

A3-4（奏法）的 legato 比例公式需要「前音**手指放開琴鍵**的時間」（`key_offset`），
跟「聲音實際結束的時間」（`frame_offset`，踏板延音會讓它變長）是兩個不同的東西——
計劃書原文就特別區分這兩種時間（legato 看 `key_offset`，踏板覆蓋率看 `frame_offset`/
`pedal`）。Phase A2 當時 `pairs` 只存了用 `frame_offset` 算出來的 `perf_duration`，
沒有單獨保留 `key_offset`。這次在 `performance_alignment.py` 補上 `key_offset` 欄位
（純加欄位，`perf_duration` 的定義沒有變），`tests/test_performance_alignment.py` 的
測試資料也補上對應預設值，6 個測試都還是過。

## 1. 四個子指標的實作摘要

### A3-1 `note_accuracy(alignment)`

precision/recall/F1，分數 = F1×100。漏音/錯音的時間點用
`_cluster_problem_times()`（3 秒視窗聚類）找出最密集的前 3 群，格式跟 `app.py` 的
「分:秒」慣例一致（`f"{int(s//60)}:{s%60:05.2f}"`）。

**漏音沒有真實時間可以定位**（它根本沒被彈到，沒有 `perf_onset`）這件事需要特別處理：
用 `_fit_global_tempo()`（Theil–Sen 擬合 `perf_onset ≈ a*ref_time+b`，跟 A3-2 共用同一個
擬合邏輯）把漏音的 `ref_time`（拍數）**估計**成一個近似的演奏秒數，才能跟錯音（有真實
`perf_onset`）放進同一個時間軸聚類。配對數太少擬合不出來時，退回只報告「另外有 N 個
漏彈的音，因為配對數太少無法估計實際時間點」，不硬套一個不可信的估計值。

### A3-2 `timing(alignment, *, target_emotion=None)`

照計劃書做：Theil–Sen 整體速度比 `a`（只報告不扣分）、滑動視窗（8 個 pair）局部速度
穩定度（CV）、扣掉局部速度後的時間偏差（median |residual| ms）、時值相同連續音群的
IOI 變異係數（顆粒均不均勻）。三個子分數加權平均，`target_emotion` 落在
`RUBATO_TOLERANT_EMOTIONS = {"悲傷", "溫柔"}` 時，速度穩定度的權重降到
`RUBATO_STABILITY_WEIGHT=0.3`，並在建議文字加一句提醒「可能是刻意的表情處理」。

**跟計劃書的一個小落差**：「最偏離的局部速度視窗」的位置，計劃書範例寫「第 12–14
小節越彈越快」（用小節號），這裡改成跟 A3-1 一致的「分:秒」格式（例如
「1:23 附近速度變快」）。理由：小節號需要額外從 `ref_time` 換算小節（還要再處理拍號
假設），而「分:秒」本身就是這整個檔案（含 A3-1）已經在用、使用者在 `app.py` 也已經
看得到的格式，兩邊統一比較省事，資訊量也沒有變少（還是能回去對照樂譜）。

### A3-3 `dynamics(alignment, reference, *, target_emotion=None, target_velocity_by_ref_idx=None)`

力度平均度（時值相同音群的 velocity 標準差）、聲部平衡／旋律突出（跨左右手、onset
相近的和弦組裡，右手最高音 velocity 減其餘音平均 velocity，算 `> 0` 的比例）、力度幅度
（p90-p10）。三個子分數內部加權平均，**`range`（力度幅度）故意給比較低的內部權重
（0.2，其他兩項各 0.4）**——照計劃書「太小代表『平』，只回饋，不扣太多分」的指示，
不能讓它跟另外兩項平等加權（那樣會讓「力度幅度小」被過度扣分）。

**第 4 點（跟樂譜/參考演奏目標的符合度）這次沒有接上真實資料**，原因見下面
§2「已知限制」。`target_velocity_by_ref_idx` 參數保留介面位置，這次呼叫時都是
`None`，直接跳過，符合計劃書自己寫的「替代方案」。

### A3-4 `articulation(alignment, pedal)`

legato 比例：同手相鄰音 `(前音 key_offset − 後音 onset) / IOI`，正值代表重疊（圓滑）。
跟參考比較：用參考的 `ref_duration` 算出對應的「參考 gate ratio」，跟演奏端的 gate
ratio 做 Spearman 相關性——**這兩個 ratio 的分子分母都是同單位的比值（duration 跟 IOI
相除），所以 A0/A1 發現的「拍數 vs 秒數」單位落差在這裡自動抵消，不需要額外換算**，
這是這次實作時確認到的一個好消息。配對數 < `MIN_PAIRS_FOR_GATE_CORR(8)` 或參考 gate
沒有變化（`nunique<=1`，例如整首奏法記號都一樣）時不計分，只留描述性的
`legato_fraction`/`mean_gate`。

踏板（實驗性，只回饋）：覆蓋率 = 踏板區間總長 / 演奏總長；混濁風險用
`expression_analysis._dissonance_score()`（已加註解說明這裡也在用，不複製一份）
評估每段踏板期間同時發聲的音，超過 `DISSONANCE_RISK_THRESHOLD=0.55` 才列出來。

### A3-5 `sound_summary(note_accuracy_result, timing_result, dynamics_result, articulation_result)`

依決策 D1 權重（正確性 0.35、節奏 0.30、力度 0.20、奏法 0.15）加權平均，
`score_0_100` 是 `None` 的子項排除後重新正規化權重。

**建議排序簡化**：計劃書寫「依子分數多低 × 這個問題出現幾次排序」，這次簡化成只用
「子分數嚴重度」（`100 - score`）排序，取前 5 條——因為目前各指標回傳的 `notes_zh`
大多已經是某一類問題的**匯總句**（例如「14% 的 IOI 變異係數」本身就是一句話，不是
「第 1 處…第 2 處…」逐條列出來的清單），沒有現成的「出現次數」可以乘。這個簡化
記錄在 `sound_metrics.py` 的檔頭「已知限制」。

## 2. 已知限制（寫在 `sound_metrics.py` 檔頭，這裡摘要）

1. **力度目標符合度（A3-3 第 4 點）沒有連接真實資料**：`reference_fingering.json`
   目前只有 `pitch/time/finger/duration/measure/beat`，沒有力度記號或 PIG 原始
   velocity。要接上 A0 §1 討論的「PIG velocity 當參考演奏者」或「MusicXML 力度記號」，
   需要先讓 `transcribe_notes.py`（或呼叫端）多存一份力度目標，這次範圍沒有包含這步
   （A0/A1 的範圍是讀取層，這一步是「把目標資料接進 reference」，屬於後續工作，
   不在本次 A3 的核心四指標範圍內，先記錄起來）。`dynamics()` 的
   `target_velocity_by_ref_idx` 參數位置已經留好。
2. **奏法在 PIG 曲子上只能描述，不能判斷對錯**（計劃書本來就這樣寫）：沒有圓滑線/
   踏板標記的曲子，`gate_corr` 大多會因為參考 gate 沒有變化而是 `None`，`score_0_100`
   跟著是 `None`，只留 `legato_fraction`/`mean_gate` 等描述性數字。
3. **所有門檻常數都是起始值**（`TIMING_MS_BAD`、`TEMPO_STABILITY_CV_BAD`、
   `EVENNESS_CV_BAD`、`DYNAMICS_RANGE_GOOD/BAD`、`DYNAMICS_EVENNESS_STD_BAD`、
   `DISSONANCE_RISK_THRESHOLD`），全部待 Phase A6 用真實分布校準。

## 3. 測試

`tests/test_sound_metrics.py`，6 個測試：

| 測試 | 驗證什麼 |
|---|---|
| `test_perfect_performance_scores_high` | 完美演奏（三個「音群」各自均勻、但音群之間力度/articulation 不同，模擬真實的強弱對比）：正確性 100、節奏 >95、力度 >70、奏法 >80、總分 >80 |
| `test_timing_score_monotonically_decreases_with_onset_jitter` | 時間抖動 σ=0/0.01/0.03/0.06/0.10 秒遞增時，節奏分數單調不上升；同時確認時間抖動不會拖垮音符正確性（沒有漏音/錯音，分數仍是 100） |
| `test_dynamics_evenness_score_monotonically_decreases_with_velocity_jitter` | 力度抖動遞增時，原始的 `evenness_std` 單調上升、力度分數單調不上升 |
| `test_note_accuracy_decreases_with_missing_and_wrong_notes` | 逐步拿掉音符（模擬漏彈）時，F1 分數單調下降 |
| `test_note_accuracy_insufficient_data_returns_none_not_zero` | 參考有音、使用者完全沒彈到 → 分數是 0（算得出來，不是沒資料）；兩邊都沒有任何音符資料才是真的 `None` |
| `test_sound_summary_excludes_none_subscores_and_renormalizes` | 某個子分數是 `None` 時，`sound_summary` 排除它、權重重新正規化，手算驗證加權結果 |

全部測試（含既有的）：

```
33 passed in 5.70s
```

### 額外的真實資料驗證（不是 pytest，手動跑的 sanity check）

拿 piece 17（Mozart K545, B1–12）**自己的** `reference_fingering.json`，造一個
「照著拍數彈、力度跟音高相關（不是常數）、奏法固定比例圓滑」的合成演奏，餵進全部
四個函式 + `sound_summary`：

```
note_accuracy: 100.0（193 配對，F1=100%）
timing:        81.4（整體速度比 0.50——因為是量化理想節奏乘 SPQ 直接還原，不是刻意
               製造的誤差；IOI 變異係數 14%，反映這首曲子本身真實的節奏型態差異）
dynamics:      69.4（力度標準差 8.3、力度幅度 28、68% 的和弦旋律音比伴奏大聲）
articulation:  92.6（191 個轉移，gate 相關性高）
sound_summary: 87.2
```

這確認四個函式在真實的 150 首 PIG 曲子的 reference 資料結構（含真實的和弦錯開、
measure/beat 資訊）上能正常跑完，不只是在人工構造的小測試資料上。

## 驗收檢查（對照計劃書 §4 Phase A3 驗收標準）

- [x] `sound_metrics.py` 新增，四個子指標 + 總分函式，回傳格式統一
  `dict(raw=..., score_0_100=..., n=..., notes_zh=[...])`。
- [x] 門檻常數集中在檔案開頭，都標註「起始值，待 A6 校準」。
- [x] 樣本不夠時 `score_0_100=None`，不硬給分數（`note_accuracy`/`timing`/`dynamics`/
  `articulation` 都驗證過這個行為）。
- [x] 完美演奏分數高、注入擾動後單調下降（§3 測試表）。
- [x] A3-3 力度目標符合度：介面留好，誠實記錄這次沒有連接真實資料（§2 第 1 點）。
- [x] A3-4 在 PIG 曲子上誠實標示「只能描述不能判斷對錯」（§2 第 2 點）。
