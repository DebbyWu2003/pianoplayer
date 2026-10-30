# Phase A0 報告：前置確認（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §4 Phase A0。本階段只讀不改，
> 沒有新增/修改程式邏輯；但為了準備第 4 項的測試素材，產生了一份衍生資料檔
> （見下方「額外產出」）。

## 0. 機器環境差異（計劃書在另一台 Mac 上寫的，先記錄落差）

- **（2026-10-30 當天更正）TensorFlow DLL load failed 是暫時性的，不是持續性的環境問題**：
  A0 當時 `import tensorflow`／`import infer_fingering` 連續兩次都在
  `_pywrap_tfe` / `_op_def_library_pybind` 這一步失敗，當時判斷是持續性的機器環境問題
  （版本 `tensorflow==2.21.0`、Python 3.12.10 64-bit，排除版本不相容，懷疑缺 Visual C++
  可轉發套件或 DLL 被鎖住）。**到 Phase A1 要正式跑 `transcribe_notes.py --piece-id 17`
  時重試，同一個指令、同一個環境，直接就成功了**（完整跑完轉譜＋BiLSTM 推論＋存檔，
  見下方 §4c 的重新生成記錄）。後來證實是暫時性問題（很可能是防毒軟體掃描新寫入/
  剛讀取的 DLL 檔、或某個程序短暫鎖住檔案），重開一次 Python process 就正常了。
  **結論：目前這台機器的 TensorFlow 是可以正常用的**，之後如果又遇到類似的 DLL load
  failed，先重試一次再當成持續性問題處理，不用立刻假設環境壞了。
  - A0 report 當初繞過失敗產生的 `reference_fingering.json`（用
    `pianoplayer.core.load_note_sequences()` 直接讀既有 `_fingered.xml`）內容跟後來用
    正常指令重新產生的**完全一致**（有對照過，見 §4c），所以這個暫時性問題沒有造成
    任何資料錯誤，只是當時多繞了一步。

---

## 1. PIG 的 `onset_vel` 是真實演奏力度還是常數？

**結論：不是全部常數，但也不能直接當「演奏力度目標」全面使用——需要逐曲判斷。**

用 `pig_pipeline.parse_pig_txt()` 讀全部 150 首曲子的 `onset_vel` 欄位統計：

| 類別 | 定義 | 曲數 | 佔比 |
|---|---|---:|---:|
| 完全常數 | 全曲只有 1 個相異速度值 | 23 | 15.3% |
| 低變異 | 2–5 個相異速度值（像是量化成幾級） | 43 | 28.7% |
| 有變異 | > 5 個相異速度值 | 84 | 56.0% |

標準差分布（全部 150 首，0–127 刻度）：最小 0.0、第 25 百分位 1.7、中位數 5.0、
第 75 百分位 14.5、最大 33.6。

抽 10 首人工核對的例子（`random.seed(0)` 抽樣）：

| piece_id | 曲名 | n_unique | std | 判讀 |
|---:|---|---:|---:|---|
| 123 | PSon No3 Mov2 | 1 | 0.0 | 完全常數 |
| 92 | LyricPieces Op38-1 | 1 | 0.0 | 完全常數 |
| 108 | Prelude Op3-2 | 3 | 25.0 | 只有 3 級，但級距很大（30/75/126），像是人工分段設定的力度記號，不是連續演奏 |
| 67 | PSon No14 iii | 3 | 14.4 | 同上，3 級 |
| 104 | Liebestraum No3 | 4 | 7.6 | 4 級 |
| 11 | PSon K283 | 19 | 4.8 | 看起來有連續變化，但幅度小 |
| 125 | PSon No24 Mov2 | 32 | 24.0 | 變異大，像是真實演奏 |
| 78 | Etude Op25-11 | 35 | 7.6 | 變異多但幅度不大 |
| 99 | HolborgSuite Op40-5 | 10 | 20.5 | 中等 |
| 131 | Humoreske Op101-7 | 52 | 28.2 | 變異最大，最像真實演奏 |

**判讀**：PIG 資料集裡至少有兩種來源混在一起——一部分曲子（像 92、123）明顯是機械式/量化
輸入（整曲一個力度），另一部分（像 108、67、104）是少數幾級的「記號式」力度（可能是人工
依樂譜強弱記號設的固定值，不是真實演奏的連續變化），只有一部分（像 125、131）看起來有
連續、豐富的變化，比較像真的演奏錄音。而且就連「有變異」那 56% 裡，標準差中位數也只有 5
（0–127 尺度的 4%），不算很大的動態範圍。

**對 A3-3 的影響（照計劃書的條件判斷）**：
- 不能像計劃書寫的「如果大多是常數」那樣一刀切（因為實際上大多數不是常數）。
- 但也不能無條件信任，**需要逐曲先過一個變異量門檻**才能把 PIG velocity 當「參考演奏者」
  目標（A3-3 目標來源 2）。建議門檻：`n_unique >= 6` 且 `std >= 8`（grounded in 上面
  的分布：這大約排除掉完全常數和明顯的 3–4 級記號式曲子）。這個門檻之後要在 `sound_metrics.py`
  常數區標註「起始值，待 A6 校準」，與計劃書 §0 規則一致。
- 低於門檻的曲子，A3-3 退回計劃書寫的「替代方案」：只評平均度、聲部平衡、力度幅度，
  跳過「跟樂譜目標的符合度」這一項。

---

## 2. `reference_fingering.json` 的 `time` 是什麼？

**結論（Phase A1 開工時發現 A0 這裡原本的結論是錯的，已更正）：
`time` 是量化後的 quarterLength（拍數）offset，不是秒數。**

> ⚠️ **更正說明**：A0 report 原稿寫「是量化後的理想時間（秒）」，推理依據是
> `DEFAULT_SECONDS_PER_QUARTER = 0.5` 這個常數名稱和「用固定假設速度換算」的直覺。
> 到 Phase A1 要幫 reference 加 `duration`/`beat`/`measure` 欄位時，實際去讀
> `pianoplayer.musicxml_io.noteseq_from_part()` 的程式碼才發現：MusicXML 的
> `<duration>`／小節內 offset 本來就是用 `<divisions>` 表示的 quarterLength
> （樂理上的「拍數」），這個讀取函式**從頭到尾沒有任何地方把 quarterLength
> 換算回秒**——`an.time = evt.offset` 直接存的就是 quarterLength。`seconds_per_quarter`
> 這個參數只在**反方向**（`transcribe_notes.notes_to_music21_part()` 把原始演奏的秒數
> 除以 `seconds_per_quarter` 換算成 quarterLength，寫進 MusicXML）用到，讀回來的時候
> 沒有對應的逆運算。
>
> **數字驗證**：piece 17（Mozart K545，B1–12，即小節 1–12）的 `reference_fingering.json`，
> 右手最後一個音 `time=46.0`、`measure=12`——如果 `time` 是秒數，46 秒對 12 小節的
> 4/4 曲子完全不合理；但換成拍數，46 拍 ÷ 4 拍/小節 ≈ 11.5 小節，跟「這首曲子共 12
> 小節、最後一個音在第 12 小節」完全吃得通。另外抽查前幾個音：`time=0.0, 2.0, 3.0`
> 都是乾淨的整數／四分之一的倍數，也符合「16 分音符網格量化後的拍數」，不是秒數
> （秒數的話應該會看到跟 `DEFAULT_SECONDS_PER_QUARTER=0.5` 相關的小數）。

**對下游的影響（這段原本的結論改成拍數版本，其餘判斷不變）**：
- `reference_fingering.json` 的 `time` 和 PIG 原始的 `onset_time`（秒）**不只是不同時間軸，
  連單位都不一樣**（拍數 vs 秒）。A2/A3 要拿這個 `time` 跟使用者演奏的 MIDI 時間（秒）對齊時，
  **必須先知道這是拍數，再乘上某個「假設速度」換算成秒，或者反過來把演奏的秒數除以同一個
  假設速度換算成拍數**，不能直接當同單位的數字做回歸/相減。
- 這跟計劃書 A3-2 寫的「`a` 只報告不扣分，因為練習時放慢是正常的」precisely 吃得通，而且
  現在看來這一步**不是「選擇性加強穩健度」，是必須的**：Theil–Sen 擬合
  `perf_onset（秒） ≈ a × ref_time（拍數） + b` 這條線的斜率 `a` 本身就同時扮演
  「假設速度換算」跟「使用者實際速度」兩個角色，兩者混在一起，無法單獨拆開
  （例如 `a` 偏高，沒辦法區分是「使用者彈得比假設速度快」還是「假設速度本來就訂得保守」）。
  如果之後要分析「使用者彈奏速度」這個絕對量，需要額外知道 `transcribe_to_musicxml()`
  用的 `seconds_per_quarter`（目前固定 `DEFAULT_SECONDS_PER_QUARTER=0.5`，120bpm）當分母。
- 對 Phase A2 逐音對齊、A3-2 節奏比對：`ref_time` 永遠是這個「量化後的拍數」，是
  **相對**時間軸（這首曲子自己的拍子網格），不是秒數，更不是某次特定演奏的時間。

**計劃書要再補的一句**：A1 提到 `transcribe_notes.py` 要幫 reference 加 `beat`、`measure`——
這兩個欄位因為來源是量化後的 MusicXML，可以直接從既有的 `measure` 屬性（`noteseq_from_part()`
已經有設 `an.measure`，從 MusicXML `<measure number>` 讀出來，不用自己重新推斷）和
`time`（拍數）算出「小節內的拍點」，不需要額外再做一次節奏推斷，跟計劃書假設一致，
只是基準單位從我原本以為的秒變成拍數。

---

## 3. PianoVAM 的 MIDI 有沒有 CC64 踏板事件？

**結論：有，而且是連續值（有踩深度），不是單純開/關。但不是每一筆錄音都有用踏板。**

本機 `pianovam_sample/MIDI/` 底下剛好有 5 個 `.mid` 檔（跟計劃書要的「抽 5 個檔案」數量一致），
用 `mido` 逐一統計 CC64（control=64）事件：

| 檔案 | CC64 事件數 | 數值範圍 | 備註 |
|---|---:|---|---|
| 2024-02-14_19-10-09.mid | 3349 | 42–127 | 密集、連續變化，明顯是真的半踏板動作 |
| 2024-03-27_11-49-04.mid | 1419 | 51–127 | 同上 |
| 2024-09-02_18-25-31.mid | 15 | 0–64 | 事件很少，可能只踩了一兩次 |
| 2024-09-04_17-02-04.mid | 0 | — | 這首沒有踩踏板 |
| 2024-09-04_22-06-40.mid | 0 | — | 這首沒有踩踏板 |

**對 A1/A3-4 的影響**：
- `read_midi_pedal()` 用「CC64 ≥ 64 視為踩下」這個二值化門檻是合理的簡化，因為實測數值
  確實是連續漸變（42～127），不是只有 0/127 兩種值。
- 要測試 `read_midi_pedal()` 的單元測試，除了 mido 動態產生的小 MIDI，也可以拿
  `2024-02-14_19-10-09.mid`（事件最多）當一個真實資料的 smoke test。
- 2 筆完全沒有踏板事件的錄音提醒我們：A3-4 的踏板分析要能處理「這首沒用踏板」這種
  正常情況，回報空的覆蓋率（0%），不能當成錯誤或缺資料。

---

## 4. 找 3 組可以端到端測試的素材

跟計劃書原本假設（「PianoVAM 影片+MIDI+官方指法 GT」是同一組三位一體的素材）不同，
**這台機器上實際的資料配置是分開的兩群**，記錄如下，供 A1 之後的階段直接取用：

### 4a. PianoVAM 影片＋MIDI（無官方 GT，用於 A1 踏板/一般聲音指標測試）

本機 `pianovam_sample/MIDI/` 的 5 個檔案裡，**4 個**跟 `Video/` 有同檔名的對應影片
（`2024-03-27_11-49-04`、`2024-09-02_18-25-31`、`2024-09-04_17-02-04`、`2024-09-04_22-06-40`），
`2024-02-14_19-10-09` 這一筆則沒有對應影片（只有 MIDI）。都**沒有**對應的 `Fingering_GT/`
標註（檔名跟 GT 資料夾裡的 11 筆完全不重疊，見下方 4b）；`Audio/` 資料夾是空的，音訊是
從影片用 librosa 動態抽取（跟計劃書背景描述一致，不是另存成獨立檔案）。

- `2024-03-27_11-49-04` 這一組（MIDI + Video 都有，CC64 事件 1419 筆）之前已經在
  `audio_midi_align_validation.csv` 驗證過影片↔MIDI 對時，是目前最適合當「端到端含踏板」
  測試素材的一組。
- `2024-02-14_19-10-09.mid`（CC64 事件最多，3349 筆）沒有對應影片，只能單獨測 MIDI 層面
  的功能（例如 A1 的 `read_midi_pedal()`），不能用來測完整的影片→指法→聲音端到端流程。

### 4b. PianoVAM 官方 `Fingering_GT`（11 筆，含逐音 onset/velocity/hand/finger，但本機沒有對應原始 MIDI）

`pianovam_sample/Fingering_GT/*.tsv`（11 個檔案）每一列已經是逐音展開好的
`onset, key_offset, frame_offset, note, velocity, hand, finger`，不需要另外讀 MIDI 檔
就能拿到 A2/A3 需要的大部分欄位（**例外：沒有 CC64 踏板資訊**，TSV 格式沒有踏板欄）。
本機沒有這 11 筆對應的原始 `.mid`，但有對應的 `Video/`（經核對，檔名一致，例如
`Fingering_GT/2024-02-15_20-07-54.tsv` ↔ `Video/2024-02-15_20-07-54.mp4`）。
`validate_finger_prototype_against_gt.py` 本來就是這樣用的（讀 TSV + `outputs/*_finger_prototype.csv`，
不碰原始 MIDI），A6 驗證可以沿用同一個模式。

### 4c. PIG 曲子的練習譜 + `reference_fingering.json`（piece 17, Mozart K545）

`transcribed_output/17_Mozart_PSon_K545_C_i_B1-12_fingered.xml` 已經存在（121 個右手音、
72 個左手音），但原本沒有 `reference_fingering.json`（這個欄位是這次計劃書才要求存的，
之前產生 `_fingered.xml` 時還沒有這個功能，或是在別的環境產生的）。

**本次已補產生**：`transcribed_output/17_Mozart_PSon_K545_C_i_B1-12_reference_fingering.json`
——A0 當時因為 TensorFlow DLL 問題（見§0）先繞過，改成直接呼叫
`pianoplayer.core.load_note_sequences()` 讀取既有的 `_fingered.xml` 重建。
**到 Phase A1 重試 `transcribe_notes.py --piece-id 17` 時這個指令本身已經能正常跑完**
（TF 問題是暫時性的，見§0 更正），用正式指令重新產生過一次，兩份內容逐欄位核對一致，
確認 A0 當時的繞過方法沒有引入資料誤差。目前這個檔案是用正式指令
（含 Phase A1 新增的 `duration`/`beat`/`measure` 欄位）產生的版本。

---

## 5. venv 套件確認

| 套件 | 狀態 | 版本 |
|---|---|---|
| librosa | ✅ 已安裝 | 1.0.0 |
| scipy | ✅ 已安裝 | 1.17.1 |
| mido | ✅ 已安裝 | （無 `__version__` 屬性，但 import 正常） |
| music21 | ✅ 已安裝 | 10.5.0 |

全部都有，Phase A1–A3 不需要額外安裝套件。

---

## 額外產出（本階段唯一寫入的檔案）

- `transcribed_output/17_Mozart_PSon_K545_C_i_B1-12_reference_fingering.json`
  （見第 4c 項，測試素材，不是程式碼修改）

## 跟計劃書的差異總結

1. **機器環境**：A0 當時遇到 TensorFlow DLL load failed，一度以為是這台 Windows 機器
   持續性的環境問題；Phase A1 重試同一指令時已經正常，證實是暫時性問題，不是真的環境差異。
   詳見 §0 更正。
2. **PIG velocity 的結論比計劃書預期的兩極情況更細緻**：不是「大多是常數」，而是
   「分布在常數／量化記號／真實演奏三種之間，且只佔 56% 有意義變異的那組，變異幅度也不大」。
   A3-3 需要逐曲判斷（門檻草案見 §1），不是全有或全無。
3. **（Phase A1 開工時發現並更正）`reference_fingering.json` 的 `time` 單位搞錯了**：
   不是秒數，是量化後的 quarterLength（拍數）。見 §2 更正說明。這個更正發生在寫完
   A0 報告之後、開始寫 A1 的 `duration`/`beat`/`measure` 欄位時才發現，記錄在這裡
   避免下次又重新誤判一次。
4. **PianoVAM 本機資料配置跟計劃書假設的不一樣**：沒有同時具備「影片＋MIDI＋官方 GT」
   三者的單一筆錄音；而是「MIDI＋影片（無 GT，5 筆裡 4 筆有對應影片）」和「官方 GT＋影片
   （無原始 MIDI，但 TSV 已含逐音資訊）」11 筆兩群分開的資料。要同時測到「有 GT」又
   「有踏板」的情境，目前本機資料做不到，只能分開測。

## 驗收檢查（對照計劃書 §4 Phase A0 驗收標準）

- [x] 第 1 項：PIG onset_vel 常數/變異分析 → 結論見 §1，並更新了 A3-3 的判斷邏輯建議。
- [x] 第 2 項：`reference_fingering.json` 的 `time` 定義 → 確認是量化理想時間，見 §2。
- [x] 第 3 項：PianoVAM CC64 踏板事件抽驗 5 筆 → 見 §3。
- [x] 第 4 項：3 組端到端測試素材路徑 → 見 §4（含一項需要事後查證的資料配對問題）。
- [x] 第 5 項：venv 套件確認 → 全部已安裝，見 §5。
