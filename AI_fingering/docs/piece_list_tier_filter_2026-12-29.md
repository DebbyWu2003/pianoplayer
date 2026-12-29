# 選曲清單加難度層篩選器 + 候選池空訊息修正（2026-12-29）

> 接續 [`tier_unlock_redesign_2026-12-29.md`](tier_unlock_redesign_2026-12-29.md)。
> 這次是跟使用者討論「弱點導向選曲」現況時，順便發現、順便修的兩個小問題。

## 1. 候選池空的時候，訊息分不清兩種情況

`weakness_selection.candidate_pool()` 只從 CIPI 曲子裡推薦，但
`learning_progress.mark_passed()` 的晉級門檻（80%）是算整層（PIG+CIPI）不分
來源。中級／高級兩層 PIG 占將近 1/5（初級 3.5%、中級 19.2%、高級 17.9%，
`piece_tiers.csv` 統計），所以「這層 CIPI 都練完過關了，但還差幾首 PIG 沒過、
還沒到 80%」這個情境在中高級是真的會發生的。舊版訊息「可能已解鎖的曲子都
練完了，或弱點還不夠明顯」會讓人誤以為真的沒曲子可練。

新增 `weakness_selection.tier_has_unpassed_non_candidate_pieces()`：候選池空的
時候，先檢查這層是不是還有「不算候選對象（PIG）、但還沒過關」的曲子，有的話
改顯示「這層可以推薦的曲子都練完了，這層還有幾首曲子沒過關，但不在弱點推薦
的範圍內——把它們也練完，一樣能解鎖下一層」。**刻意不提 PIG／CIPI 這兩個學生
端看不到的內部資料集名稱**——使用者討論時特別點出這點，直接講「不在推薦範圍
內」就夠了，不需要讓學生知道曲庫的內部分類。

## 2. 選曲清單改用難度層篩選器，不是一次看 894 首

使用者覺得單一大表格（894 列）很笨重，想分成「初/中/高級」三個分開的清單。
第一次做法是巢狀 `gr.Tabs()`（三個 `TabItem` 各放一張表格），**實測發現點擊
完全沒反應**：`theme.py` 有一條全域 CSS

```css
.tab-nav button, [role="tablist"] button {
    pointer-events: none !important;
    cursor: default !important;
}
```

這是專門為最上層「①②③④」那種「分頁標籤只當目前第幾步的指示燈，不能直接
點擊跳頁，要用頁面裡的上一步/下一步按鈕」的精靈式流程寫的規則（2026-12-17
的決定），但它沒有限定作用範圍，連這次新加的難度層分頁也一起被擋掉。

改用 `gr.Radio`（初級/中級/高級）當篩選器，搭配**一張**會依篩選結果重新查詢
的 `gr.Dataframe`，不會撞到這條全域 CSS，語意上也更貼切（這是「篩選看哪一
層」，不是「精靈走到第幾步」）。`build_piece_table()` 加一個可選的 `tier_index`
參數；`refresh_piece_list()`／`submit_attempt()` 都多吃一個 `tier_label` 參數，
送出測驗、回選曲頁時會照目前選的篩選層重建表格（不會把使用者彈回初級）。
弱點推薦卡片的文字也跟著從「到下面的清單」改成「把下面的難度層切到『XX』」，
講清楚要去哪裡找被推薦的曲子。

## 驗證

- `tests/test_weakness_selection.py` 新增 3 項（`tier_has_unpassed_non_candidate_pieces`
  的三種情境）+ 既有測試補上 `tier_label` 欄位（`recommend_by_weakness()` 現在
  回傳的 dict 多了這個欄位，給 UI 標示要切到哪個難度層）。
- `pytest tests -q`：167 項全過。
- `learning_app.py --smoke-test`：app 正常啟動/關閉。
- 實際啟動 app、用瀏覽器操作確認：篩選器切換「中級」後表格正確只顯示中級
  曲子（Henle 4 級、狀態「🔒 鎖定」——目前進度還在初級，符合預期）。

## 檔案異動

- `weakness_selection.py`：新增 `tier_has_unpassed_non_candidate_pieces()`，
  `recommend_by_weakness()` 回傳值加 `tier_label`。
- `learning_app.py`：`piece_table`（單一表格）+ 新增 `tier_filter`（Radio）取代
  原本規劃的三個 `gr.Dataframe`；`build_piece_table()` 加 `tier_index` 參數；
  `refresh_piece_list()`／`submit_attempt()` 簽名各加一個 `tier_label` 參數；
  `describe_weakness_recommendation()` 的候選池空訊息跟推薦卡片文字更新。
- `tests/test_weakness_selection.py`：新增 3 項測試、既有 fixture 補 `tier_label`。

沒有 commit，等使用者確認。
