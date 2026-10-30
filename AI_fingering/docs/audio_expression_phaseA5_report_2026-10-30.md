# Phase A5 報告：接進系統（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §4 Phase A5。
> 會動到的檔案：`pipeline.py`、`learning_gate.py`、`app.py`（照計劃書清單）。
> 這個 Phase 呼叫 A2（`performance_alignment`）+ A3（`sound_metrics`），**不含 A4**
> （指法×聲音連結還沒做——計劃書 §7 建議順序本來就是「A5 放在 A4 前面，因為 A4 需要
> 整條管線先能跑」，這次照這個順序，app.py 的「A4 指法造成的聲音問題清單」那一條
> 這次先不做，等 A4 完成後再補）。

## 1. `pipeline.analyze()` 新增 `sound_analysis`／`reference`／`target_emotion` 參數

- `sound_analysis: bool = False`（預設關閉，維持舊行為）、`reference: dict | None = None`、
  `target_emotion: str | None = None`。
- 開啟時呼叫 `performance_alignment.align_performance_to_reference()`（有 `reference`）
  或 `performance_alignment.build_self_alignment()`（沒有 `reference`，Phase A5 新增，
  見下方 §2），再呼叫 `sound_metrics` 的四個指標 + `sound_summary()`，回傳 dict 多一個
  `"sound"` 鍵：`{"note_accuracy", "timing", "dynamics", "articulation", "overall",
  "sub", "advice_zh"}`。
- 沒有 `reference` 時，`note_accuracy`／`timing` 直接給 `score_0_100=None` 的佔位結果
  （不呼叫 `align_performance_to_reference`，也不用 `build_self_alignment` 的結果去算
  這兩項——這兩項的計算本身就需要外部參考，硬套自我比對的結果只會算出沒意義的數字，
  例如 precision 永遠是 1、recall 永遠是 0）；`dynamics`／`articulation` 照樣能評分
  （這兩項不需要參考）。完全照計劃書「沒有 reference 時，正確性、節奏、目標符合度跳過，
  只算平均度、平衡、奏法描述」的指示。

## 2. 新增 `performance_alignment.build_self_alignment(detail_df)`

沒有固定指法參考時的退路：把每個使用者音符都當成「跟自己比」，產生跟
`align_performance_to_reference()` 格式相容的 `pairs`/`missed`/`extra`/`per_hand`，
但 `ref_time`/`ref_beat`/`ref_duration`/`ref_finger` 全部是 `None`。`missed`/`extra`
永遠是空的（沒有「漏彈」或「多彈」的概念）。

## 3. 開工時的兩個發現

### 3.1 循環 import（程式層面的 bug，不是計劃書沒寫到）

`pipeline.py` 要 `import performance_alignment`，但 `performance_alignment.py`
原本（Phase A2）是 `from learning_gate import _align_by_pitch`，而 `learning_gate.py`
本身又 `from pipeline import analyze`——三者連起來就是
`pipeline → performance_alignment → learning_gate → pipeline` 的循環 import，
Python 直接 `ImportError`。

**修法**：`_align_by_pitch` 這支函式本身沒有任何依賴，把它從 `learning_gate.py`
搬到 `performance_alignment.py`（層級比 `pipeline.py` 低，`learning_gate.py` 比
`pipeline.py` 層級高，搬到更低層解決方向性問題），`learning_gate.py` 改成反過來
`from performance_alignment import _align_by_pitch`。呼叫端（`learning_gate.
_align_by_pitch(...)`、`score_against_reference()` 內部呼叫）完全不用改，因為
import 進來的名字還是掛在 `learning_gate` 模組的命名空間底下。

### 3.2 真實資料端到端測試抓到的真 bug（已修正）

**這次主動用真實影片＋MIDI（沒有套測試 mock）跑了兩條路徑**，不是只靠單元測試：

1. `sound_analysis=True, reference=None`（app.py 的用法）：第一次跑就在
   `articulation()` 炸掉——`curr["ref_time"] - prev["ref_time"]` 在兩邊都是
   `None`（`build_self_alignment()` 的設計）時直接 `TypeError: unsupported
   operand type(s) for -: 'NoneType' and 'NoneType'`。**這是一個真的程式 bug**，
   不是計劃書沒考慮到的情境——沒有任何既有單元測試覆蓋到「`articulation()` 吃
   `build_self_alignment()` 的結果」這條路徑。
   **修法**：加一個 `pd.notna()` 守衛，兩邊的 `ref_time` 都有值才計算 `ref_ioi`/
   `ref_gate`，沒有的話 `ref_gate` 保持 `None`（跟原本「沒有參考就不計分」的設計
   一致，只是之前漏了這個邊界條件）。補了一個回歸測試
   `test_dynamics_and_articulation_do_not_crash_without_reference`
   鎖住這個行為。
2. 修好以後重跑：`sound_analysis=True, reference=None` 跟
   `sound_analysis=True, reference=<piece 17 的參考>` 兩條路徑都順利跑完
   （含 MediaPipe 手部偵測、BiLSTM 推論整條管線），數字也合理（見 §5）。

**另外一個小的使用者體驗瑕疵**（同一輪端到端測試發現，順手修了）：沒有參考時，
`note_accuracy` 跟 `timing` 各自獨立生出同一句「沒有提供練習參考...」，
`sound_summary()` 的建議清單原本會把這句話列兩次。改成用 dict 去重（保留嚴重度
較高的那次），不讓使用者看到重複的句子。

## 4. `learning_gate.evaluate_attempt()`

1. 新增 `sound_analysis: bool = True`（**預設開啟**，照計劃書：這裡本來就會載入
   `reference` 給指法評分用，轉給 `pipeline.analyze()` 多算聲音表現幾乎不花
   額外成本）。
2. **改了呼叫順序**：原本 `reference` 是在呼叫完 `analyze()` 之後才載入（給
   `score_against_reference()` 用）；現在改成**先載入 `reference`，再呼叫
   `analyze()`**，把同一份 `reference` 轉給 `pipeline.analyze()` 的
   `sound_analysis`，不用載兩次或讓 `pipeline.py` 自己重新推論一次。
3. 新增決策 D2 的過關規則：指法符合率（`PASS_THRESHOLD_MATCH_RATE=0.5`）過了之外，
   另外要求音符正確率 F1 >= `NOTE_ACCURACY_PASS_THRESHOLD=80.0`，兩者都過才是
   `"pass"`；指法過了但音符正確率沒過是新的 `"fail_notes"` verdict，`message`
   說明是哪一項沒過。**只有在算出音符正確率分數時才檢查這個門檻**——
   `sound_analysis=False` 或樣本太少導致 `score_0_100=None` 時，退回只看指法符合率，
   不因為缺資料就判不過關（跟整個專案「樣本不足不要硬判」的一貫風格一致）。
   指法符合率本身沒過時維持既有的 `"fail"`，不會被音符正確率蓋過去
   （`fail` 的優先權比 `fail_notes` 高，因為指法是主要依據，D2 的 F1 只是
   「指法過了之外」的**額外**門檻）。
4. 回傳 dict 新增 `"sound"` 鍵，舊的鍵都沒動。
5. CLI `main()` 順手加印聲音分數摘要（子分數 + 前幾條建議），不是計劃書要求項目，
   但跟既有 CLI 輸出風格一致，方便之後命令列測試時也看得到。

## 5. `app.py`

1. `run_analysis()` 呼叫 `analyze(..., sound_analysis=True)`——**這個頁面沒有綁定
   特定曲子的練習參考**（不像 `learning_gate` 走 `piece_id`），所以 `reference`
   維持預設 `None`，正確性/節奏會是「資料不足」，只有力度/奏法真的計分。
2. 新增「🔊 聲音表現」段落（插在既有「🖐️ 你彈的手指」段落之後、「✋ 你的手掌大小」
   之前），內容：
   - 總分（資料不足時顯示「資料不足，無法算總分」）。
   - 四個子分數各一行進度條文字（`_progress_bar_line()`），例如
     `力度 ████░░░░░░ 36`，資料不足的子分數顯示「（資料不足，無法評分）」。
   - 最重要的建議（`sound["advice_zh"]`，最多 5 條）。
   - 一個 `<details>` 摺疊說明，解釋為什麼這個頁面的正確性/節奏通常是「資料不足」。
3. **沒有新增「A4 指法造成的聲音問題」清單跟對應的點表格跳轉互動**——A4 這次還沒做
   （見檔頭說明），這部分列入下次做完 A4 之後的待辦，不是漏做。
4. `app.py --smoke-test` 通過（只確認 app 建得起來、啟動得了，不實際跑 `run_analysis`，
   因此不會觸發真正的 `analyze()` 呼叫——真正的端到端驗證是另外手動跑的，見 §6）。

## 6. 真實資料端到端驗證（兩條路徑都跑過）

### 6.1 沒有參考（`app.py` 的用法）

用本機 `pianovam_sample/Video/2024-09-04_17-02-04.mp4` + 對應 MIDI：

```
summary（跟 Phase A1 當時記錄的數字完全一致，確認這次改動沒有影響既有邏輯）：
  match_rate=0.375, n_transitions=72, cost_diff_pct=0.235

sound:
  note_accuracy: None（資料不足：沒有參考）
  timing:        None（資料不足：沒有參考）
  dynamics:      36.0
  articulation:  None（score_0_100 需要 gate_corr，沒有參考算不出來；
                  raw 裡的 mean_gate/legato_fraction 這些描述性統計仍然有算出來）
  overall:       36.0
```

`app.py` 的 `describe_sound_analysis()` 渲染結果：

```
#### 🔊 聲音表現
**總分：36**

正確性　（資料不足，無法評分）
節奏　（資料不足，無法評分）
力度 ████░░░░░░ 36
奏法　（資料不足，無法評分）

最重要的建議：
- 整首力度變化很小（velocity 只差 13），可以嘗試更明顯的強弱對比。
- 旋律音有 40% 的比例比伴奏大聲（5 組和弦）。
- 沒有提供練習參考（reference），只能描述演奏本身，無法評估跟參考的符合度。
- 整體奏法偏斷奏（detached）（10% 的轉移是重疊/圓滑的）。
```

### 6.2 有參考（`learning_gate.evaluate_attempt()` 的用法）

用同一筆 PianoVAM 錄音，但故意指定 `piece_id=17`（Mozart K545 的參考）——**這筆
PianoVAM 錄音顯然不是真的在彈 Mozart K545**，這裡只是為了跑通「有參考」這條程式路徑，
不是有意義的分數，數字低是預期中的（彈的曲子跟參考完全不同）：

```
verdict: fail（指法符合率 25% < 50% 門檻，照既有邏輯判不過關，優先權比 fail_notes 高）
sound:
  note_accuracy: 26.9
  timing:        0.0
  dynamics:      61.1
  articulation:  36.6
  overall:       27.1
advice（節錄）：
  - 整體速度比 ≈ 1.70（僅供參考）
  - 0:45.21 附近速度變慢（局部速度偏離整體 451%）
  - 同時值音群的時間間隔變異係數 64%
  - 音符正確性：精確率 48%、召回率 19%（F1 = 27%）
  - 0:16.51 附近有 14 個漏音/錯音
```

兩條路徑都**沒有拋出任何例外**，`summary` 裡既有的欄位數字跟改動前完全一致。

## 7. 測試

新增 `tests/test_learning_gate_sound_gate.py`（5 個測試，monkeypatch 掉
`pipeline.analyze()`，只測 `evaluate_attempt()` 的過關判定邏輯本身）：

| 測試 | 驗證什麼 |
|---|---|
| `test_pass_when_fingering_and_notes_both_above_threshold` | 指法跟音符正確率都過 → `"pass"` |
| `test_fail_notes_when_fingering_passes_but_note_accuracy_too_low` | 指法過、音符正確率沒過 → `"fail_notes"`，訊息有講清楚 |
| `test_fail_fingering_takes_priority_over_note_accuracy` | 指法本身沒過（即使音符正確率很高）→ 還是 `"fail"`，不是 `"fail_notes"` |
| `test_sound_analysis_off_falls_back_to_original_fingering_only_gate` | `sound=None` 時退回只看指法符合率，不因缺資料判不過關 |
| `test_sound_key_present_in_return_dict` | 回傳 dict 正確帶著 `sound` 鍵 |

另外在 `tests/test_sound_metrics.py` 補了一個回歸測試
`test_dynamics_and_articulation_do_not_crash_without_reference`（見 §3.2）。

全部測試（含既有的）：

```
39 passed
```

## 跟計劃書的差異總結

1. **範圍縮小**：這次只接 A2+A3，不含 A4（`app.py` 的「指法造成的聲音問題」清單
   這次沒做），照計劃書 §7 建議順序，等 A4 完成後再補這部分。
2. **發現並修正一個循環 import 問題**：`_align_by_pitch` 從 `learning_gate.py`
   搬到 `performance_alignment.py`，詳見 §3.1。這是接系統時才會暴露出來的
   架構問題，Phase A2 當時單獨測 `performance_alignment.py` 不會發現。
3. **發現並修正一個真的程式 bug**：`articulation()` 在沒有參考時對 `None` 做減法
   直接噴例外，詳見 §3.2。這是真實資料端到端測試（不是單元測試）才抓到的，
   補了回歸測試鎖住。
4. **`learning_gate.evaluate_attempt()` 的呼叫順序對調**：`reference` 改成在
   `analyze()` 之前就載入，詳見 §4 第 2 點。

## 驗收檢查（對照計劃書 §4 Phase A5 驗收標準）

- [x] `pipeline.analyze()` 新增 `sound_analysis`/`reference` 參數，開啟時呼叫
  A2+A3（A4 還沒做，見上）。
- [x] 沒有 reference 時正確性/節奏跳過，只算平均度/平衡/奏法描述。
- [x] `learning_gate.evaluate_attempt()` 預設開啟 `sound_analysis`，過關規則照 D2，
  新增 `fail_notes` verdict，回傳 dict 多 `sound` 鍵，舊鍵都沒動。
- [x] `app.py` 加「🔊 聲音表現」段落（子分數進度條 + 建議）。
- [~] A4 的「指法造成的聲音問題」清單跟對應點表格跳轉——**還沒做，等 A4 完成**。
- [x] `app.py --smoke-test` 通過。
- [x] 額外完成：兩條真實資料端到端路徑（有/沒有參考）都手動跑過，不只是
  smoke-test 跟 mock 單元測試。

## 補記（2026-10-30，A4 完成後回頭補上）

A4（`fingering_sound_link.py`）做完後，回頭把當時延後的這一條補上：

- `app.py` 的「④ 分析結果」頁新增「🔊🖐️ 指法跟建議不同、聲音也比較不穩的轉移」表格
  （`sound_divergent_output`），資料來源是 `fingering_sound_link.link_fingering_to_sound()`
  回傳的 `flagged`。
- 沿用既有的 `on_divergent_row_select` 點列跳轉互動，不是另外寫一個——`flagged` 的欄位
  （`hand`/`onset`/`midi_note`/`real_finger`/`model_finger`/`cost_diff`）跟
  `top_divergent` 完全相容，兩個表格共用同一組預覽元件（`preview_frame`/
  `preview_video`/`preview_caption`）。
- 用真實 PianoVAM 影片端到端跑過：21 筆標記出來的轉移，表格正確顯示「分:秒」時間、
  時間偏差（ms）、力度突變數值，點列跳轉互動正常。`app.py --smoke-test` 也重新跑過。
- `run_analysis()` 的回傳值從 5 個變成 7 個（多了 `sound_divergent_output`／
  `sound_divergent_raw_state`），三個 return 點都同步改過。
