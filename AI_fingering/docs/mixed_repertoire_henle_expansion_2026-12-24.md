# 混合曲庫擴充：CIPI Henle 1-3 → 1-9（2026-12-24）

> 接續 [`mixed_repertoire_report_2026-12-15.md`](mixed_repertoire_report_2026-12-15.md)（CIPI
> Henle 1-3 併入）與 [`weakness_validation_report_2026-12-23.md`](weakness_validation_report_2026-12-23.md)
> （模擬驗證量化出候選池全範圍空缺率 58.6%）。老師問起「候選池空缺率有辦法改善嗎」，
> 使用者決定直接做根本解法：擴充 CIPI 收錄的 Henle 難度範圍，不只滿足「高一級」的候選需求。

## 為什麼空缺率會是 58.6%

`weakness_selection.candidate_pool()` 的候選曲目限定 `source == "CIPI"`，但擴充前 CIPI
只收錄 Henle 1-3（全部落在 `tier_index == 0`）。一旦學生解鎖進度推進到 tier 1、2，候選池
就結構性地空了——不是演算法邏輯的問題，是曲庫資料本身的覆蓋缺口。

## 開工前先修一個會被這次擴充放大的 bug

`build_mixed_repertoire.py` 原本的 `piece_id` 指派方式是「先用 `henle_max` 篩選出子集合，
再對篩選後的子集合從 0 重新編號」。這表示每次調整 `henle_max`，**全部 CIPI 曲子的
piece_id 都會整批改變**——這次從 3 擴大到 9，如果不修，原本已經生成好指法/PDF 的 111 首
會變成完全對不上新 piece_id 的孤兒檔案，而且下次如果還想再調整範圍（例如之後還要再擴到
別的切法），又會再洗牌一次，沒有終點。

**修法**：piece_id 改成固定看「全部 744 個樂章依 `cipi_key`/`movement` 排序後的位置」，
跟 `henle_max` 篩選門檔無關——篩選只決定「這次要不要把這首收進曲庫」，不影響它的編號。
用真實資料驗證過：`build_cipi_rows(henle_max=3)` 算出來的 piece_id，跟 `build_cipi_rows(henle_max=9)`
篩出同一批 henle<=3 曲子後的 piece_id 完全一致（111/111 筆比對一致）。以後再調整
`henle_max`，已經生成過資產的曲子不會再被迫重做。

**代價（一次性）**：這次換編號方式本身，就讓原本 111 首「舊編號」底下的資產變成孤兒——
這跟擴充 henle_max 是兩件不同的事，但剛好同一次發生，所以這批舊資產這次也要重新產生。
往後不會再有這個代價。

順手修了一個小 bug：`build_mixed_repertoire.py` 印 PIG/CIPI 重疊曲目清單時，遇到歐陸姓名
重音字元（é 等）在這台機器的主控台編碼下會直接 `UnicodeEncodeError` 當掉——加上專案裡
已經用過好幾次的 `sys.stdout.reconfigure(encoding="utf-8", errors="replace")`。

## 擴充結果

```
python build_mixed_repertoire.py --henle-max 9
```

| | 擴充前（henle_max=3） | 擴充後（henle_max=9） |
|---|---|---|
| CIPI 作品數 | 109 | 652 |
| CIPI 樂章數 | 111 | 744 |
| 曲庫總數（PIG 150 + CIPI） | 261 | 894 |
| tier 0（CIPI 數） | 111 | 111 |
| tier 1（CIPI 數） | 0 | 399 |
| tier 2（CIPI 數） | 0 | 234 |

PIG/CIPI 疑似同曲重疊（曲名粗略比對，純報告用途，不影響資料結構，PIG 保留人工指法、
CIPI 另外新增一列模型指法）：擴充前 5 組，擴充後 27 組（新增的多半是 Bach 創意曲、
Scarlatti 奏鳴曲等 PIG 150 首裡本來就收錄較多作曲家的作品）。

## 資產生成

```
python generate_mixed_repertoire_assets.py
```

744 個樂章全部處理：**成功 739、跳過（之前小批次測試已產生）5、失敗 0**。耗時約 10292 秒
（約 2.9 小時）。沒有任何一首失敗——跟 12-15 report 的「111/111 成功」一樣乾淨。

**清理孤兒檔案**：換 piece_id 編號方式後，舊的 111 首（`10000`~`10110`）底下共 333 個檔案
（PDF／XML／`reference_fingering.json` 各 111 個）不再對應 `piece_tiers.csv` 任何一列，
全部確認無誤後刪除（`learning_app_previews/` 從 2567 個檔案降到 2234，之後生成 739 首
新資產後回升到合理範圍）。

## 驗證：候選池空缺率大幅下降

重跑既有測試（`pytest tests/`，153 項全過，沒有因為這次擴充壞掉任何既有功能）之後，
重跑 [`validate_weakness_selection.py`](../validate_weakness_selection.py)（模擬學習者驗證，
見 `weakness_validation_report_2026-12-23.md`）：

| | 擴充前（2026-12-23） | 擴充後（2026-12-24） |
|---|---|---|
| 候選池全範圍空缺率 | 58.6% | **1.6%** |
| 各弱點維度條件下空缺率 | 2.7%~4.0%（限制在 tier 0 範圍取樣） | 1.7%~2.7%（**全部曲目範圍取樣**，不再需要限制 tier 0） |
| 弱點導向 vs 只看難度／隨機 的顯著性 | 不變 | 不變（p 值仍遠小於 0.001，結論方向一致） |

這次重跑連模擬本身的取樣範圍都放寬了：之前 `validate_weakness_selection.py` 為了讓候選池
「大部分情況非空」，故意把模擬的進度位置限制在 tier 0 範圍內取樣——這個限制本身就是
58.6% 空缺率問題的產物，擴充 CIPI 之後已經不需要這個限制，直接在**全部曲目範圍**內
取樣，呼叫端（`make_synthetic_state()`）跟報告文字都已同步更新，不是只改了數字、放著
舊的模擬設計假設不管。

## 沒有解決、仍然存在的限制

- 候選池空缺率從 58.6% 降到 1.6%，不是 0%——極少數進度位置（例如某個 tier 剛好所有
  CIPI 都被標成已過關）仍然會沒有候選曲目，這是「候選曲目不能是已過關的」這條規則
  本身造成的，不是資料覆蓋問題，不需要也不應該用擴充曲庫的方式解決。
- 弱點→曲子特徵的對應規則本身是否教學上合理，這次沒有新增證據，仍然只是合理猛測
  （跟 12-15、12-23 report 記載一致）。
- 真實學生資料的教學成效驗證，仍然沒有，需要等累積真實 `learning_progress.json` 練習
  紀錄後才能做。

## 檔案異動

- `build_mixed_repertoire.py`：piece_id 編號方式改成全域穩定（見上）、修 Unicode 列印 bug。
- `piece_tiers.csv`：894 首（PIG 150 + CIPI 744），備份在
  `piece_tiers_pre_henle9_backup_2026-12-23.csv`（本次擴充前的 261 首版本）。
- `learning_app_previews/`：新增 739 首 CIPI 資產，刪除 333 個舊編號孤兒檔案。
- `validate_weakness_selection.py`：取樣範圍從「限制 tier 0」改成「全部曲目範圍」，
  相關文件字串同步更新；重新產生 `weakness_validation_trials.csv`／`_summary.csv`／
  `_emptiness_sweep.csv`。

沒有 commit，等使用者確認（這次連同 2026-12-15 混合曲庫＋弱點選曲、2026-12-23 模擬驗證，
都還是同一批尚未 commit 的工作）。
