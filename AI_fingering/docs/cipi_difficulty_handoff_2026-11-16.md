# CIPI 難度分級：進度交接（2026-11-16）

> 給「下次回到 Windows 電腦時」的自己看。照第 3 節的步驟從上往下做就能接著跑。
> 總待辦清單仍以 `../TODO.md` 為準，這份只講 CIPI 難度分級這一項。

---

## 1. 背景（一段話）

循序漸進學習系統用 `piece_difficulty.py` 幫 PIG 150 首曲子算難度分數，再由
`piece_tiers.py` 切成初級／中級／高級。原本的驗證（`validate_piece_difficulty.py`）
只拿 15 首經典曲、對照我們**自己給**的 1～5 分，Spearman 0.767。
`related_work_survey_2026-10-29.md` §F5 指出這樣太弱，建議改用 CIPI 資料集
（Ramoneda et al. 2024，Henle 出版社 1～9 級標籤）。

---

## 2. 目前做到哪裡

### ✅ 已完成

| 項目 | 說明 |
|---|---|
| 取得 CIPI 授權並下載 | 只下載 `index.json`、`splits.json`、`scores.zip`（已解壓）。`embeddings.zip`（9.3 GB）和其他 `splits_*.json` 沒載，目前用不到 |
| 檢查資料內容 | 652 首作品、744 個 MusicXML，全部存在、沒缺檔 |
| PIG ↔ CIPI 對照 | 150 首裡配對到 85 首，寫在 `validate_piece_difficulty.py` 的 `HENLE_REFERENCE` |
| 驗證腳本加上 Henle 外部驗證 | `validate_against_henle()`；執行時從本機 `CIPI/index.json` 讀級數 |

### 結果（✅ 2026-11-16 已在 Windows 用正式腳本確認，數字一致：0.391／0.509／0.323）

| 比對範圍 | n | Spearman ρ |
|---|---|---|
| 全部 | 85 | 0.39（p≈0.0002） |
| exact：同一首／同一樂章 | 50 | 0.51（p≈0.0002） |
| work：整首奏鳴曲標籤套到單一樂章 | 35 | 0.32（p≈0.06） |

- 方向對，但比原本 15 首自評的 0.767 弱很多，論文要照實寫。
- 離群（系統百分位和 Henle 換算百分位差 > 40）幾乎都是**系統低估**，兩類原因：
  1. PIG 只標一小段，剛好是平靜段落（例：Chopin Scherzo No.2 B304-328，Henle 7，系統排在後 3%）。
  2. 慢曲，難度在觸鍵與音樂性（月光、Rêverie、Berceuse）——已知限制。
- 被高估的只有 Chopin Polonaise Op.40-1、Debussy Arabesque No.2。

### CIPI 資料的注意事項（寫程式時會踩到）

- **授權限制：CIPI 不能進 git。** 程式只存「PIG 編號 ↔ CIPI 編號」，級數執行時才讀。
- 放置位置：跟 `pianoplayer` 專案資料夾**並排**的 `CIPI/`（例：`Desktop\CIPI\`）。
  放別處的話設環境變數 `CIPI_DIR`。
- `index.json`：key 是 `c-*`／`x-*`／`m-*`；`henle` 是 1～9；`path` 是「樂章 → 檔案」，
  一首作品可能有好幾個樂章檔（路徑相對於 `CIPI/scores/`）。
- `splits.json`：5 組切分（train 395／val 132／test 133），**裡面的級數是 henle − 1**
  （從 0 開始），而且有 8 個 key 不在 `index.json` 裡。
- `scores/craig_files/beethoven-piano-sonatas-master/` 裡另外有一個
  `beethoven_sonatas.zip`，`index.json` 用到的檔案已經在 `kern/` 底下，不用解壓。
- 刻意**沒**配對的 6 首（名稱相近但不是同一首／不同版本）：
  K570 i/ii、WTC I No.2 前奏曲、WTC II No.11 前奏曲、Schumann Op.12-7、
  Brahms Op.39-15（CIPI 是簡易版）。原因寫在腳本註解。

---

## 3. 下次在 Windows 上要做的事（照順序）

### 步驟 0：準備

1. `git pull`，拿到這次的修改。
2. 把 Mac 上的 `Desktop/CIPI/` 整個資料夾複製到 Windows，放在跟專案並排的位置
   （例：專案在 `C:\pianoplayer\`，就放 `C:\CIPI\`）。只需要 `index.json`、
   `splits.json`、`scores/`。
3. 啟動原本的 `AI_fingering` 虛擬環境（Python 3.11，`requirements.txt`）。

> **進度（2026-11-16）**：步驟 0、1 已完成。Windows 原本沒裝 Python，已用 winget 裝
> Python 3.11.9（使用者範圍），在 `AI_fingering\.venv` 建虛擬環境並裝好 `requirements.txt`。
> 執行方式：`.venv\Scripts\python.exe validate_piece_difficulty.py`（中文輸出亂碼時先
> `set PYTHONIOENCODING=utf-8`）。**下一步是步驟 2：跟老師討論。**

### 步驟 1：正式跑 A 的驗證（約 1 分鐘）——✅ 已完成

```bat
cd AI_fingering
python validate_piece_difficulty.py
```

- 預期：先印原本 15 首的檢查，再印「Henle 外部驗證」三組 ρ 和離群清單，
  最後產生 `piece_difficulty_henle_validation.csv`。
- **確認數字跟第 2 節的表一致**（0.39／0.51／0.32）。不一致的話，以腳本結果為準，
  回來更新這份文件和 `TODO.md`。
- 若出現「找不到 CIPI 的 index.json」：檢查步驟 0-2 的位置，或
  `set CIPI_DIR=C:\你的路徑\CIPI` 再跑。
- 跑完把 `piece_difficulty_henle_validation.csv` commit 進去（它只有分數和級數，
  不含 CIPI 樂譜內容）。

### 步驟 2：跟老師討論（做 B 之前）

要帶去的問題：
- 驗證結果比之前弱（0.39～0.51 vs 0.767），計畫書／論文怎麼寫？
- 要不要做 B（用 CIPI 學權重）？`TODO.md` 原本把這項放在「等計畫通過再做」。

### 步驟 3（B，老師同意後才做）：在 CIPI 全部 652 首上驗證＋學權重

預估 1～2 天。要做的事：

1. **讓 `piece_difficulty.py` 能讀 MusicXML**：目前只讀 PIG 的 `.txt`
   （透過 `pig_pipeline.build_piece_sequence`）。改用 `pianoplayer.core.load_note_sequences`
   讀 MusicXML，拆左右手後算同樣四個特徵（音符密度、跳躍速度、和弦複雜度、
   手指移動成本）。注意：`INote.x` 只有讀 MusicXML 時才會算好
   （`piece_practice_view.py` 檔頭有記錄這個坑），`pp_cost` 要確認拿得到。
2. **多樂章作品**：一首作品有多個樂章檔時，先每個樂章算，再取平均（或最大值），
   兩種都試、記錄差異。
3. **四個特徵平均（現狀）在 652 首上的 ρ**：這是 B 的 baseline。
4. **學權重**：用 `splits.json` 的 5 組切分（記得級數 −1），試線性迴歸／順序迴歸，
   報告 test set 的 ρ 和「誤差 ±1 級內的比例」，跟 CIPI 論文比較。
5. **套回 PIG 重分級**：用學好的權重重算 150 首 → 重跑 `piece_tiers.py` →
   `learning_app.py` 的初級／中級／高級就會更新。用步驟 1 的 85 首對照表檢查有沒有變好。

---

## 4. 相關檔案

| 檔案 | 用途 |
|---|---|
| `validate_piece_difficulty.py` | 驗證腳本（15 首自評 + Henle 外部驗證） |
| `piece_difficulty.py` | 算難度分數（B 要改這支讓它讀 MusicXML） |
| `piece_difficulty_scores.csv` | 目前 150 首的分數 |
| `piece_tiers.py` / `piece_tiers.csv` | 分級（重分級時重跑） |
| `docs/related_work_survey_2026-10-29.md` §F5 | 為什麼要用 CIPI |
| `TODO.md` | 總待辦清單 |

---

## 5. 順便記：在 Windows 上開兩個網頁系統

```bat
cd AI_fingering
python app.py            &:: 指法小教練 → http://127.0.0.1:7860
python learning_app.py   &:: 循序漸進學習系統 → http://127.0.0.1:7861（另開一個視窗）
```

兩個都要開著，首頁的互相連結才點得開；關閉按 `Ctrl + C`。
