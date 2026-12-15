# 混合曲庫（CIPI Henle 1～3 併入學習系統）— 2026-12-15

> 背景：`windows_handoff_2026-12-09.md` §6、`TODO.md` A.5／B「混合曲庫」項、
> `nstc_proposal_plan_2026-11-06.md`「練習曲庫：PIG 片段 vs CIPI 完整曲」一節。
> 2026-11-17 定案的做法；2026-12-15 使用者決定不等計畫書審查通過就先做（詳見
> `TODO.md` A.5 的附註）。

## 做了什麼

把 CIPI（Henle 1～3 級，109 首作品、111 個樂章檔）併入 `piece_tiers.csv`，
跟原本 PIG 150 首一起分級、一起給循序漸進學習系統（`learning_app.py`）使用。
PIG 150 首原封不動留著（人工指法、過關判定基準都不變）。

### 1. 分級（`build_mixed_repertoire.py`，新增）

- CIPI 的四個難度訊號（note_density/interval_velocity/chord_complexity/
  finger_cost）直接讀 `cipi_difficulty.py` 2026-12-15 稍早全量重跑時已經算好、
  快取在 `cipi_cache/cipi_movement_features.csv` 的結果，不重算。
- piece_id：CIPI 曲子從 10000 起算（`CIPI_PIECE_ID_BASE`），不跟 PIG 的
  1～150 衝突。
- henle_level：CIPI 直接用資料集本身的 Henle 標籤（ground truth），不用模型
  預測（CIPI 65 首沒有 PIG 配對時才需要模型預測，這裡全部有真實標籤）。
- 呼叫既有的 `piece_tiers.assign_henle_tiers()`（沒有重寫分級邏輯），把
  PIG 的 `henle_ref`（85 首配對）擴充進 CIPI 的 111 筆真實標籤一起餵進去。
- 結果：**261 首**（PIG 150 + CIPI 111），CIPI 111 個樂章檔全部落在「初級」
  （henle<=3，符合分級設計本身的定義），緩解了「PIG 新分級下初級只有 5 首」
  的問題。

### 2. 技巧特徵（為「依弱點選曲」鋪路，2026-12-15 使用者與老師討論後決定）

沒有新建標籤系統——`piece_difficulty.SIGNAL_COLUMNS` 那 4 個已驗證過的訊號
本來就對應不同技巧面向（音群密度／跳躍速度／和弦跨度／整體指法成本），
PIG／CIPI 用同一套定義（`piece_difficulty.signals_from_features`），現在
261 首曲子都有這 4 欄。**選曲演算法本身（怎麼從這些特徵＋使用者弱點挑下一首）
還沒做**，這次只做到「資料都準備好了」，見 `TODO.md` B 的待辦。

### 3. 指法／練習素材產生（通用化既有流程，不是重寫）

CIPI 的 `.musicxml` 本身就是正式樂譜（不像 PIG 只有音符事件 `.txt`），不需要
`transcribe_notes.transcribe_to_musicxml()` 那一步量化轉譜。改動：

- `piece_difficulty.list_all_pieces()`（新增）：讀 `piece_tiers.csv` 統一查
  piece_id → file_path/composer/title，PIG／CIPI 一視同仁。`learning_app.py`、
  `learning_gate.py`、`piece_practice_view.py` 原本呼叫 `list_pig_pieces()`
  的三個地方都改用這個（`list_pig_pieces()` 本身保留，`piece_difficulty.py`
  自己重算 PIG 分數時還在用）。
- `transcribe_notes.transcribe_pig_piece()`：輸入副檔名是 `.musicxml/.xml/.mxl`
  時，跳過轉譜量化，直接把原始檔案交給 `infer_fingering.run_inference()`
  標指法（PIG `.txt` 輸入行為完全不變）。

### 4. 真 bug：verovio 讀不懂含重音字元的檔名路徑

`render_musicxml_to_pdf()` 原本用 `tk.loadFile(musicxml_path)`，CIPI 曲名/
作曲家常有重音符號（Bartók、Dvořák…），這類檔名路徑會讓 verovio（C++ 擴充
套件）回傳讀檔失敗，但同一份檔案內容用 `loadData()` 讀字串完全沒問題。已
改成讀檔內容後用 `loadData()`，PIG 曲子（檔名多半是 ASCII）行為不變。已經
實際讀出產生的 PDF 確認排版正常（標題/作曲家/指法數字都正確顯示，沒有疊字）。

## 驗證

### PIG 全部測試＋smoke test：都還過

`pytest tests -q`（104 項）、`learning_progress.py`、`learning_app.py
--smoke-test` 在改動後重跑都通過，確認沒有破壞既有功能。

### CIPI 編者指法抽查（`validate_cipi_fingering_spotcheck.py`，新增）

111 個樂章檔裡有 32 個帶非零 `<fingering>` 編者標註（總計 2960 個可比對的
音符，用 `performance_alignment._align_by_pitch()` 的 LCS 把稀疏的編者指法
對齊到模型完整指法序列）：

| 指標 | 數值 |
|---|---:|
| 完全一致率 | 51.5% |
| 相鄰一指內 | 84.8% |

⚠️ 這不是嚴謹驗證——編者指法本身只是「這個人這樣編」，不是唯一正確答案。
作為參考基準：本專案過去量過 PIG 標註者彼此之間平均約 38% 的音不一致（即
約 62% 一致率，`project-advisor-research-tasks` 記憶／`piece_tiers.py`
檔頭），模型跟單一編者的 51.5% 落在同一個量級，不是異常低。逐檔結果見
`cipi_fingering_spotcheck_results.csv`。

### PIG／CIPI 曲名重疊（粗略字串比對，僅供參考）

5 組疑似同曲（都是 Bach Inventions）：PIG 保留人工指法原樣不動，CIPI 同一首
的完整版另外新增一列（模型指法），兩者在曲庫裡並存，使用者練習時會看到
兩個條目。沒有做「片段用人工指法、其餘用模型」的逐音拼接（評估過，拼接
複雜度不成比例，保留兩個獨立條目更單純、也不影響結果正確性）。

### 指法/PDF/參考檔產生（`generate_mixed_repertoire_assets.py`，新增）

對 111 個 CIPI 樂章檔批次產生 `learning_app_previews/` 底下的指法 XML／PDF／
`reference_fingering.json`，跟 PIG 的 `on_generate_score()` 走同一條路徑。
**最終結果：111/111 全部成功，0 筆失敗**（過程中抓到並修好 3 個真 bug，見下）。

### 過程中抓到的 3 個真 bug（都是實際打開產出檔案才發現，不是只看程式有沒有報錯）

1. **verovio 讀不懂含重音字元的檔名路徑**（上面第 4 點已說明）。
2. **Windows 不合法檔名字元造成靜默資料損毀**：CIPI 有些曲名帶雙引號
   （如 `Piece from the "London Music Book"`）或冒號（如 `Aria: So oft...`）。
   雙引號會讓 `open()` 直接丟 `OSError`（有被原本的失敗清單抓到，5 首）；
   **冒號更隱密**——Windows 把 `名稱:其餘字串` 解讀成 NTFS 替代資料流
   （alternate data stream）語法，`open()` **不會報錯**，但只會建立一個
   0 位元組的空檔案，其餘內容悄悄消失。這 9 首曲子在第一輪批次跑完時
   顯示「成功」，是靠「比對 piece_tiers.csv 筆數跟實際產生的 PDF 數量
   對不對得上」才抓到的，不是靠程式本身的錯誤訊息。修法：統一寫一個
   `piece_difficulty.piece_output_name()`，把所有 Windows／macOS 都不允許
   的檔名字元（`<>:"/\|?*`）整個拿掉，三個原本各自維護一份同款邏輯的
   地方（`transcribe_notes.py`、`learning_gate.py`、
   `generate_mixed_repertoire_assets.py`）都改成呼叫這一份。
3. **標題／作曲家文字重疊**：CIPI 曲名常比 PIG 長很多（例如
   `Bagatelle (Für Elise) a minor WoO 59`），原本固定 20pt 置中標題＋
   右側作曲家的排版，PIG 短曲名從沒出過問題，長曲名置中後右半段會直接
   疊到作曲家文字上——這個也是打開 PDF 肉眼看才發現，字串存在與否的
   自動檢查測不出來。修法：標題字級動態縮小到跟作曲家保留區域不重疊
   為止，短曲名完全不受影響。

修完後把全部 111 首用 `--force` 重跑一次，確認 0 失敗、0 個 0 位元組檔案，
`pytest`（104 項）全過，並抽查過修正後的 PDF（含這首 Für Elise）排版正常。

## 沒有做、留給下一步

- **弱點導向選曲的演算法本身**：`learning_progress.py`/`recommend_next_piece()`
  目前還是單一索引線性推進，完全沒用到技巧特徵或 `attempts` 的分項分數。
  這次只做到「資料準備好了」，演算法設計（弱點怎麼定義、候選池怎麼圈）
  是獨立的下一步，不在這次範圍內。
- 4-1（段落層級問題整合）本身還沒做。
- PIG/CIPI 重疊的 5 組沒有人工逐一確認是否真的同曲（只是曲名粗略比對）。

沒有 commit，等使用者確認。
