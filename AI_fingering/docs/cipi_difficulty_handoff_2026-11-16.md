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

### 為什麼 Henle 驗證（0.39～0.51）比 15 首自評（0.767）弱——論文要寫

依影響大小排序。數字來自 `piece_difficulty_henle_validation.csv`。

1. **0.767 本身偏高、樣本又太小。** 15 首的 1～5 分是我們自己給的，而且刻意挑了
   從入門到炫技分布很開的經典曲，容易排對。Fisher 轉換估 95% 信賴區間（Spearman 近似）：

   | 比對 | n | ρ | 95% 區間（約） |
   |---|---|---|---|
   | 15 首自評 | 15 | 0.767 | 0.42～0.92 |
   | Henle exact | 50 | 0.509 | 0.27～0.69 |
   | Henle 全部 | 85 | 0.391 | 0.19～0.56 |
   | Henle work | 35 | 0.323 | −0.01～0.59 |

   exact 和自評的區間重疊。比較合理的解讀是：0.767 是小樣本＋自評的高估，
   0.4～0.5 比較接近真實水準。

2. **PIG 只標一小段，Henle 評的是整首。** 系統只看到 PIG 標註的十幾到三十幾小節，
   Henle 看的是全曲最難的地方。例：Chopin Scherzo No.2 的 B304-328 是平靜段落，
   系統排在後 3%，Henle 7 級。「work」組更嚴重：整首奏鳴曲一個級數套到單一樂章的
   一小段，ρ 只有 0.32、區間碰到 0，把「全部」往下拉。

3. **85 首的 Henle 級數擠在中高級（全距限制）。** 分布：2 級 1、3 級 3、4 級 9、
   5 級 10、6 級 20、7 級 21、8 級 11、9 級 10（6～9 級共 62 首，沒有 1 級）。
   work 組平均 7.0 級、標準差 1.25。難度接近的曲子本來就難排序，相關會被壓低；
   自評的 15 首則是刻意挑得很分散。

4. **Henle 評的不只是手指技巧。** 四個特徵（音符密度、跳躍速度、和弦複雜度、
   手指移動成本）只量得到「手指忙不忙」。月光、Rêverie、Berceuse 等慢曲難在觸鍵、
   音色、音樂性，系統一律低估。這是已知限制（自評裡月光也是離群）。

**做了 B 之後各原因的處理：**

| 原因 | 做 B 後 | 論文寫法 |
|---|---|---|
| 1 | 652 首、外部標籤，解決 | 帶過，說明 15 首只是初步檢查 |
| 2 | CIPI 上用完整樂譜，解決；但套回 PIG 分級時仍存在 | 當作「為什麼要在完整樂譜上驗證」的動機 |
| 3 | CIPI 有 1～9 級，解決 | 一句話說明 |
| 4 | **解決不了**（特徵量不到音樂性） | 一定要寫在「限制」 |

建議論文結構：先報 85 首結果並用原因 2、3 說明為什麼不夠公平 → B 的結果當主要結果
（test set ρ、±1 級內比例，跟 CIPI 論文比）→ 原因 4 寫成限制。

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
> `set PYTHONIOENCODING=utf-8`）。使用者決定不等老師、先做 B（步驟 3），1～4 已完成，
> 結果見步驟 3。**下一步：跟老師討論結果，以及 PIG 分級要不要換成 CIPI 權重。**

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

### 步驟 3（B）：在 CIPI 全部 652 首上驗證＋學權重——✅ 1～4 已完成，5 待決定

> **2026-11-16 結果**（使用者決定先開始做 B）
>
> 程式：`cipi_difficulty.py`（算特徵）→ `cipi_difficulty_eval.py`（評估、學權重）。
> 中間檔放在 gitignore 的 `cipi_cache/`（含 Henle 級數，不進 git）；
> 指標結果 `cipi_difficulty_eval_results.csv` 不含標籤，可進 git。
>
> **實作重點**
> - 沒用 `pianoplayer.core.load_note_sequences`：它的 MusicXML 讀取器時間單位是「拍」、
>   不讀速度。改成自己讀 `<sound tempo>`（744 檔中 632 檔有，數值多樣），把拍換成秒，
>   轉成跟 PIG `.txt` 同格式的音符表，再走 PIG 同一條特徵管線
>   （公式抽成 `piece_difficulty.signals_from_features`，兩邊共用）。
>   沒速度標記的 112 檔用 120 BPM，結果裡另外標出。
> - 左右手：1 個 part 用 staff 1／2 分；2 個 part 用 part 0／1 分。744 檔全部成功，
>   只有 1 檔只有一手。PianoPlayer 每檔不到 1 秒，全部跑完約 30 秒。
> - 換算後 CIPI 和 PIG 的特徵尺度幾乎一樣（平均音符密度 4.5 vs 4.9 音/秒，其他三項
>   幾乎相同），表示轉換合理。
>
> **結果 1：完整樂譜上，現行等權重分數 ρ = 0.654（n=652）**
>
> | 方法 | 全部 652 首 ρ | 只看有速度標記的 540 首 |
> |---|---|---|
> | 等權重（平均聚合） | 0.654 | 0.690 |
> | 等權重（最大值聚合） | 0.674 | 0.710 |
> | 單一特徵：跳躍速度／手指成本／音符密度／和弦 | 0.657／0.541／0.511／0.401 | |
>
> 同一套方法，在 PIG 片段上是 0.39，在完整樂譜上是 0.65——證實上面原因 2、3
> （只標一小段、級數擠在中高級）是 PIG 驗證偏低的主因，不是方法本身不行。
> 多樂章「取最大值」比「取平均」略好（約 +0.02）。
>
> **結果 2：學權重（5 組官方切分 test set，平均 ± 標準差）**
>
> | 方法 | ρ | Acc±1 | bal Acc-9 | bal Acc-3 | bal Acc±1 | bal MSE |
> |---|---|---|---|---|---|---|
> | 等權重（不訓練，max） | 0.689±0.035 | | | | | |
> | 線性迴歸（max） | 0.733±0.039 | 0.747 | 0.224 | 0.507 | 0.588 | 2.84 |
> | 順序迴歸（max） | 0.736±0.040 | 0.741 | 0.220 | 0.512 | 0.629 | 2.77 |
> | 永遠猜中位數 | — | 0.573 | 0.111 | 0.333 | 0.333 | 6.87 |
> | CIPI 論文最佳（深度學習 ensemble） | 未報告 | | 0.395 | 0.713 | 0.873 | 1.1 |
>
> - bal＝每個級數各算再平均（CIPI 論文 Ramoneda et al. 2024 Table 2 的定義），
>   Acc±1 是一般平均。論文沒報 Spearman。
> - 論文寫法：4 個可解釋特徵＋線性模型，排序能力不錯（ρ≈0.73），但逐級分類明顯
>   不如論文的深度模型（bal Acc-9 0.22 vs 0.395）。我們的用途是分 3 級排序，不是
>   預測精確級數，所以 ρ 和 Acc-3 比較相關。
> - 學到的權重（z-score 後，線性）：跳躍速度 +0.86、手指成本 +0.42、和弦 +0.10、
>   音符密度 +0.06——音符密度在控制其他特徵後幾乎沒貢獻。
>
> **結果 3：套回 PIG（步驟 5）沒有變好 → 先不改分級**
>
> | PIG 85 首對照 | 全部 | exact | work |
> |---|---|---|---|
> | 現行等權重 | 0.391 | 0.509 | 0.323 |
> | CIPI 學到的權重（8 種變體範圍） | 0.327～0.343 | 0.490～0.499 | 0.283～0.297 |
>
> - 差距在 85 首的誤差範圍內（95% 區間約 ±0.18），不能說變差，但也沒有變好。
> - 可能原因：在 PIG 片段上最有用的單一特徵是音符密度（ρ 0.358），但 CIPI 權重幾乎
>   把它歸零。PIG 的秒數來自真人演奏，CIPI 來自樂譜速度標記，兩邊「速度」的意義不同。
> - 換權重的話約 15% 曲子會換級（83～87% 維持原級）。
> - **所以 `piece_difficulty_scores.csv`、`piece_tiers.csv`、`learning_app.py` 都沒改。**
>   要不要換、換成哪一種，跟老師討論後再決定。
>
> **還可以做的（沒做）**：用類別權重讓模型多猜兩端級數（改善 bal 指標）；加新特徵
> （例如曲長、調號複雜度、節奏複雜度），CIPI 夠大可以驗證新特徵有沒有用。

原始規劃（保留做對照）：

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
| `piece_difficulty.py` | 算 PIG 難度分數；四個訊號的公式在 `signals_from_features`（PIG／CIPI 共用） |
| `cipi_difficulty.py` | B：CIPI MusicXML → 音符表 → 四個訊號（輸出到 `cipi_cache/`，不進 git） |
| `cipi_difficulty_eval.py` / `cipi_difficulty_eval_results.csv` | B：652 首評估、5 組切分學權重、跟 CIPI 論文比較 |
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
