# 從 Mac 轉回 Windows 的交接文件（2026-12-09）

> 給「回到 Windows 電腦時」的自己看，從第 3 節的清單往下做。
> 總待辦仍以 `../TODO.md` 為準；上一份 Windows 交接是 `cipi_difficulty_handoff_2026-11-16.md`。

---

## 1. 這段時間在 Mac 上做了什麼（2026-11-27～12-09）

全部已經推上 GitHub（`master`），Windows 只要 `git pull`。

| 日期 | 內容 | 報告 |
|---|---|---|
| 11/27 | 碩論範圍定案（沿用國科會計畫方法）；A6-3 PercePiano 專家評分相關性 | `audio_expression_phaseA6_3_report_2026-11-27.md` |
| 11/30～12/02 | 奏法和弦修正、踏板深度、半踏板、能量曲線放進系統 | `audio_expression_articulation_followup_2026-11-30.md`、`expression_metric_improvement_2026-12-02.md`、`pedal_metric_improvement_2026-12-02.md` |
| 12/02 | A6-4 職業（ASAP）vs 業餘（PianoVAM） | `audio_expression_phaseA6_4_report_2026-12-02.md` |
| 12/09 | 學習系統顯示聲音／情緒、保存每次練習分數 | `TODO.md` 第 6 點 |
| 12/09 | 手掌大小驗證工具（琴鍵當比例尺）`hand_scale_validation.py` | 檔頭有拍攝步驟 |
| 12/09 | 難度分級改依 Henle 等級（1～3／4～6／7～9） | `henle_tiers_report_2026-12-09.md` |

---

## 2. Mac 上額外下載的資料集（都不進 git）

| 資料集 | Mac 位置 | 大小 | 來源／授權 | 哪些程式用 | Windows 怎麼拿 |
|---|---|---|---|---|---|
| **CIPI** | `~/Desktop/CIPI` | 607 MB | 需申請授權（Ramoneda et al. 2024）；**不能進 git、不能公開分享** | `cipi_difficulty*.py`、`validate_piece_difficulty.py`、`piece_tiers.py` | **11/16 已經複製到 Windows**，確認還在就好 |
| **PercePiano** | `~/Desktop/PercePiano` | 45 MB | GitHub `JonghoKimSNU/PercePiano`（MIT），commit `e672299` | `validate_percepiano.py`、`validate_pedal_features.py`、`validate_expression_features.py`（A6-3） | `git clone https://github.com/JonghoKimSNU/PercePiano.git`（資料就在 repo 裡，不用另外下載） |
| **ASAP** | `~/Desktop/asap-dataset` | 448 MB | GitHub `fosfrancesco/asap-dataset`（CC BY-NC-SA 4.0），commit `afc815c` | `validate_pro_vs_amateur.py`（A6-4） | `git clone https://github.com/fosfrancesco/asap-dataset.git`（`metadata.csv` 在 repo 裡） |
| **PianoVAM（只有 MIDI）** | `~/Desktop/PianoVAM` | 5.8 MB | Hugging Face `PianoVAM/PianoVAM_v1`（CC BY-NC 4.0）；只下載 `metadata.json`＋`MIDI/`（107 檔） | `validate_pro_vs_amateur.py`（A6-4） | 最簡單：從 Mac 直接複製整個資料夾（很小）；或從 Hugging Face 重新下載同樣兩項 |

⚠️ 跟 `AI_fingering/pianovam_sample/`（有影片的 PianoVAM 樣本，Windows 上原本就有）是不同的東西，不要搞混。

### 放在哪裡、程式怎麼找到

程式預設的位置不一致，**建議 4 個都放在跟 `pianoplayer` 並排的地方**（例：專案在 `C:\pianoplayer\`，就放
`C:\CIPI\`、`C:\PercePiano\`、`C:\asap-dataset\`、`C:\PianoVAM\`），再設兩個環境變數：

| 資料集 | 程式預設位置 | 並排放時要不要設環境變數 |
|---|---|---|
| CIPI | 跟 `pianoplayer` 並排（`CIPI_DIR` 可改） | 不用 |
| PercePiano | 跟 `pianoplayer` 並排（`PERCEPIANO_DIR` 可改） | 不用 |
| ASAP | `~/Desktop/asap-dataset`（`ASAP_DIR` 可改） | **要**：`setx ASAP_DIR C:\asap-dataset` |
| PianoVAM | `~/Desktop/PianoVAM`（`PIANOVAM_DIR` 可改） | **要**：`setx PIANOVAM_DIR C:\PianoVAM` |

`setx` 設完要**重開命令列視窗**才會生效。

### 只有要重跑驗證時才需要

日常開發（學習系統、手掌工具、混合曲庫）**只需要 CIPI**。PercePiano、ASAP、PianoVAM 只有在重跑
A6-3／A6-4 或改聲音指標時才用到，結果數字已經寫在報告裡，不急著搬。

---

## 3. 到 Windows 之後的清單

1. **拉最新程式**：`git pull`（最新一筆應該是 `7f477cf`）。
2. **刪掉舊的學習進度**（如果有）：`AI_fingering\learning_progress.json`。分級順序改了，舊檔的
   「解鎖到第幾首」會對到別首曲子。
3. **確認套件**：`requirements.txt` 是 2026-08-28 凍結的，沒有列 gradio、mediapipe、opencv、librosa、
   soundfile。Windows 的 `.venv` 如果跑 `app.py` 本來就正常，應該已經有了；沒有的話：
   ```bat
   .venv\Scripts\python.exe -m pip install gradio mediapipe opencv-contrib-python librosa soundfile
   ```
   （Mac 上的版本：gradio 6.32.0、mediapipe 1.2.3、opencv-contrib-python 5.1.0.95、librosa 1.0.1、
   soundfile 0.14.0；Mac 是 Python 3.12，Windows 是 3.11，版本不一定要一樣。）
4. **快速檢查**（在 `AI_fingering`，中文亂碼先 `set PYTHONIOENCODING=utf-8`）：
   ```bat
   .venv\Scripts\python.exe learning_progress.py                 &:: 最後幾行都要是 True
   .venv\Scripts\python.exe hand_scale_validation.py --self-test &:: 自我檢查通過
   .venv\Scripts\python.exe learning_app.py --smoke-test         &:: Smoke test 通過
   .venv\Scripts\python.exe -m pytest tests -q
   ```
5. **不用重跑 CIPI**：Windows 11/16 產生的 `cipi_cache\` 跟 Mac 重跑的結果完全一致；新的
   `piece_tiers.csv` 已在 git 裡。若 `cipi_cache\` 不見了，重跑 `cipi_difficulty.py` → `cipi_difficulty_eval.py`
   （約 30 秒）。
6. **要搬的話**才搬 PercePiano／ASAP／PianoVAM（第 2 節），然後設環境變數。

---

## 4. 不在 git 裡、要另外帶的檔案

用雲端硬碟或隨身碟帶（CIPI 也是，但已經在 Windows 上了）：

- 簡報：`1215個咪_職業vs業餘比較.pptx`（12/09 加了第 6～11 張）、`1201個咪.pptx`、`碩論進度報告_2026-11-27.pptx` 等
- 國科會：`nstc_draft/`、`nstc_proposal_plan_2026-11-06.md`、各版 `.docx`／`.pptx`
- 帶之前先在 PowerPoint／Word 存檔關掉（看到 `~$` 開頭的檔案代表還開著，不用帶）

---

## 5. 接下來的工作

| 項目 | 誰 | 說明 |
|---|---|---|
| 手掌比例尺驗證拍照標記 | 使用者 | `hand_scale_validation.py` 檔頭的拍攝步驟，約 20～25 張；照片和 CSV 不進 git，建議在同一台電腦做完 |
| 學習系統真實測試 | 使用者 | 用一段短影片＋MIDI 在 `learning_app.py` 送出一次，確認聲音／情緒結果和練習紀錄正常 |
| 12/15 問老師 | 使用者 | A6-4「方向一致但不顯著」、踏板修正要不要註明、Henle 切點、單一樂章用整首等級 |
| **混合曲庫**（下一個實作） | Claude | CIPI Henle 1～3 級 109 首放進學習系統：MusicXML → 音符表（`cipi_difficulty.parse_musicxml_notes` 可重用）→ 指法模型產生指法 → 練習圖／PDF／參考指法 JSON → 進 `piece_tiers.csv`；跟 PIG 重疊時用 PIG 人工指法；用 64 個帶編者指法的 CIPI 檔抽查。約 2～3 天 |

開新對話時說「接著做混合曲庫」，並請 Claude 先讀這份文件和 `henle_tiers_report_2026-12-09.md`。
