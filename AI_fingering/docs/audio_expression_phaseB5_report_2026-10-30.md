# Phase B5 報告：Part B 接進系統（2026-10-30）

> 對應 `docs/audio_expression_scoring_plan_2026-10-29.md` §5 Phase B5。
> 會動到的檔案：`pipeline.py`、`learning_gate.py`、`app.py`（照計劃書清單）。
> **至此 Part A（聲音評分）跟 Part B（情緒表現）都接進系統了**，計劃書 §9
> 進度表裡「不需要使用者介入」的項目全部完成。

## 1. `pipeline.analyze()` 新增情緒表現計算

`sound_analysis=True` 時（跟 Phase A5 共用同一個開關，不是另外加一個
`emotion_analysis` 參數——情緒分析需要的 `alignment`/`pedal` 跟聲音分析完全
一樣，拆成兩個開關沒有實際好處，只會讓呼叫端多記一個參數），在算完聲音表現
之後，額外用 Phase B1/B2/B3 的 `expression_cues`／`emotion_scoring` 算情緒
表現，回傳 dict 多一個 `"emotion"` 鍵：

```python
{
    "target_emotion": ...,   # 呼叫端傳的 target_emotion 原樣回傳
    "cues": ...,              # expression_cues.extract_cues() 的逐片段 DataFrame
    "target_arousal": ...,    # 對齊好的目標 arousal 曲線（沒有 reference 時是 None）
    "consistency": ...,       # category_consistency_score() 的完整回傳值
    "arousal_following": ..., # arousal_following_score() 的完整回傳值
    "advice_zh": [...],       # generate_advice() 的建議清單
}
```

`target_arousal` 這個欄位是這次新增的（`emotion_scoring.py` 的函式本身只回傳
分數，不回傳原始曲線）——app.py 要畫「目標 vs 演奏」曲線圖，需要兩條曲線的
原始數值，不是只有一個 Spearman ρ 數字，所以 `pipeline.py` 把
`target_arousal_from_reference()` 算出來的曲線也存進 `emotion` dict，不用
呼叫端自己重新算一次。

## 2. `learning_gate.evaluate_attempt()`：依決策 D3，情緒分數完全不影響過關

`result.get("emotion")` 原樣轉存進 `evaluate_attempt()` 的回傳 dict，**完全
不參與** `passed`/`verdict` 的判定邏輯——跟 `sound` 不一樣：`sound` 的
`note_accuracy` 子分數會影響 `verdict`（決策 D2，見 Phase A5），但 `emotion`
整個分支（包含 `consistency`、`arousal_following`）**連主分數都不影響過關**，
純粹回饋，這是計劃書決策 D3 明確要求的。

## 3. `app.py`

1. 「③ 分析設定」頁新增下拉選單「🎭 這次想表達的情緒」
   （`TARGET_EMOTION_CHOICES = ("不指定",) + emotion_cue_profiles.
   EMOTION_LABELS_ZH`，即「不指定／快樂／悲傷／溫柔／激昂／不安」，直接重用
   Phase B2 定義好的標籤，不是另外硬寫一份）。
2. 結果頁新增「🎭 情緒表現」段落（`describe_emotion_analysis()`），**段落開頭
   固定一句**：「情緒表現沒有標準答案，這裡評的是你的表情處理有沒有往你選的
   方向走，不是對錯判斷。」照計劃書要求。內容：
   - 表情線索一致程度（只有選了目標情緒時才顯示）。
   - 激動程度曲線跟隨度（**一定顯示**，標示「參考用」——這是「不指定」模式
     的主分數，也是所有模式都該參考的分數，照 Phase B3 設計）。
   - 2–3 條建議。
   - 一個摺疊的「進階」說明，解釋為什麼這個頁面的曲線跟隨度常常是「資料
     不足」（這個頁面沒有綁定練習參考），以及 arousal 效度 r≈0.2 的限制。
3. 新增 `plot_arousal_curve()`：用 matplotlib 畫「目標 vs 演奏」的激動程度
   曲線圖，回傳 RGB 陣列給 `gr.Image` 顯示。沒有目標曲線（`target_arousal`
   是 `None`，這個頁面本來就常常如此）或片段數太少（< 2）時回傳 `None`，
   不畫一張空白/誤導的圖。

## 4. 真實資料端到端測試抓到的真 bug：matplotlib 預設字型沒有中文字形

第一次用真實資料（piece 17）跑 `plot_arousal_curve()`，終端機印出一串
`UserWarning: Glyph ... missing from font(s) DejaVu Sans`——matplotlib 預設
字型（DejaVu Sans）不支援中文，圖上的標題、座標軸標籤、圖例（全部是中文）
**會整個顯示不出來**（字形缺失時 matplotlib 不會報錯，只是那個字直接空白，
很容易沒注意到）。**這是只有實際跑出圖、肉眼看過才會發現的問題**——寫完程式
碼邏輯本身沒有任何語法或執行期錯誤，`plot shape: (300, 600, 3)` 一樣會正常
印出來，純粹是「圖畫出來了，但字看不到」。

**修法**：確認這台機器（Windows）內建「微軟正黑體」（`Microsoft JhengHei`），
把 `plt.rcParams["font.sans-serif"]` 設成
`["Microsoft JhengHei", "Noto Sans TC", "DejaVu Sans"]`（微軟正黑體優先，
`Noto Sans TC` 當跨平台退路，`DejaVu Sans` 最後墊底），另外設
`axes.unicode_minus = False`（中文字型常常沒有負號字形，這張圖的 y 軸有
負值）。修完後重新產圖、存成 PNG 用 `Read` 工具實際看過，標題「激動程度曲線：
目標 vs 你的演奏」、座標軸「小節/片段順序」「激動程度 (arousal)」、圖例
「樂譜/參考（目標，僅供參考）」「你的演奏」全部正確顯示中文，不是空白。

**這個教訓呼應了這個使用者專案裡已經記過的教訓**（PDF 排版那幾輪：「內容有
沒有被畫出來」跟「畫得對不對」是兩回事，前者的自動化檢查幾乎不能證明後者）
——這次同樣是「程式沒有報錯」≠「輸出結果使用者真的看得懂」，只有實際打開
產出的圖片看過才抓到。

## 5. 真實資料端到端驗證（兩條路徑都跑過）

### 5.1 沒有參考（app.py 的用法，PianoVAM 真實影片，target_emotion="悲傷"）

```
跟「悲傷」的表情線索一致程度：56/100
激動程度曲線跟隨度：資料不足，無法評分（這個頁面沒有綁定練習參考）
arousal_plot: None（正確：沒有目標曲線，不畫誤導的圖）
建議：這段力度偏大，可以收斂一點／奏法變化太多，可以讓整段奏法更一致／
      起音太尖銳，可以用更柔和的觸鍵。
```

### 5.2 有參考（piece 17，target_emotion="悲傷"）

```
跟「悲傷」的表情線索一致程度：60/100
激動程度曲線跟隨度（參考用）：78/100
arousal_plot: (300, 600, 3) 的 RGB 陣列，實際存成 PNG 肉眼核對過，中文顯示正常
```

兩條路徑都沒有拋出任何例外，`app.py --smoke-test` 也重新跑過確認通過。

## 驗收檢查（對照計劃書 §5 Phase B5）

- [x] `app.py` 「③ 分析設定」頁加下拉選單（不指定／快樂／悲傷／溫柔／激昂／不安）。
- [x] 結果頁加「🎭 情緒表現」段落：一致性分數、arousal 曲線圖（matplotlib PNG）、
  2–3 條建議。
- [x] 段落開頭固定加誠實提示句（跟計劃書文字一致）。
- [x] `learning_gate`：情緒分數放進回傳 dict，不影響 `passed`（決策 D3）。
- [x] 真實資料端到端測試，抓到並修正一個真 bug（matplotlib 中文字型）。
- [x] `app.py --smoke-test` 通過。
