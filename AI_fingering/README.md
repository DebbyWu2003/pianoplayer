# AI_fingering

> 📋 **想知道目前還有哪些事項待辦？看 [`TODO.md`](TODO.md)，不要在這份報告索引裡找。**

PIG（Piano Fingering Dataset）上的自動指法研究程式碼與實驗報告。

主線：用序列模型（BiLSTM 為主）從樂譜預測指法，並用規則式約束
（PianoPlayer 物理規則 / 論文 IFR 規則）做 Viterbi 混合解碼。
副線：表情感知（arousal-conditioned）解碼。

## 資料夾結構

| 路徑 | 內容 |
|---|---|
| `docs/` | 所有實驗報告與文獻整理（`.md`），依日期命名 |
| `examples/` | 範例樂譜（`bach_prelude.xml`、`pachelbel_canon.xml`）與 `expression_analysis.py` 產生的表情輸出 |
| `scripts/` | 獨立診斷／評估腳本（自行處理 `sys.path`，從專案根目錄執行） |
| `tests/` | 單元測試 |
| `*.py`（本層） | 核心模組與各實驗訓練腳本，彼此以扁平 import 相依（`from pig_pipeline import ...`），一律**在本資料夾內**執行 |
| `checkpoints_*/`、`outputs_*/`、`training_logs/` | 訓練權重／結果 CSV／log，皆在 `.gitignore` 中，不進版控 |

## 報告索引（`docs/`）

| 檔案 | 主題 |
|---|---|
| `experiment_report.md` | 早期整體實驗與「多標註者一致率天花板」分析 |
| `model_comparison_2026-07-31.md` | 所有訓練腳本重跑後的架構／特徵／準確度總覽（基準：全曲 BiLSTM 加權 GM 66.44%） |
| `advisor_discussion_2026-07-31.md` | 與指導教授討論紀錄（含影片指法方向二、三） |
| `expressive_decode_report.md` | 表情感知解碼三條研究線的整合敘事 |
| `ifr_experiment_report_2026-08-12.md` | 論文 IFR 規則：清洗訓練資料 / 替換 hybrid 解碼規則（+1.5pt） |
| `video_fingering_literature_review_2026-08-12.md` | 鋼琴影片鍵盤／指法偵測文獻整理 |
| `rule_ablation_report_2026-08-23.md` | 消融：hybrid 解碼規則來源（PianoPlayer-only / IFR-only / 合併） |
| `advisor_tasks_report_2026-08-28.md` | 教授五項任務：手掌大小分類、IFR×PianoPlayer 細緻結合、消融第 4 項、Transformer、其他模型 |
| `pitch_difference_model_analysis_2026-09-10.md` | 為什麼 pitch-difference 模型（Guan & Zhao 2022）在對照表裡最高——機制拆解 |
| `related_work_survey_2026-10-29.md` | 相關研究調查：系統各功能是否已有人做過、最接近的競爭研究、可主張的新穎點 |
| `audio_expression_scoring_plan_2026-10-29.md` | **計劃書**：把聲音（Part A）與情緒表現（Part B）納入評分的分 Phase 執行計畫 |
| `audio_expression_phaseA0_report_2026-10-30.md` | Phase A0 前置確認：PIG velocity 不能全面當力度目標、reference time 其實是拍數不是秒數、PianoVAM CC64 踏板抽驗、端到端測試素材清單（含兩處事後更正：TF DLL 問題是暫時性的、time 單位更正） |
| `audio_expression_phaseA1_report_2026-10-30.md` | Phase A1 演奏資料層：`midi_note_reader.py` 加踏板讀取/修 retrigger bug、`pipeline.py` 補 velocity/offset/pedal 欄位、`transcribe_notes.py` reference 加 duration/beat/measure，真實資料端到端驗證舊數字不變 |
| `audio_expression_phaseA2_report_2026-10-30.md` | Phase A2 逐音對齊：`performance_alignment.py` 重用 `learning_gate._align_by_pitch`，和弦分組（演奏端/參考端容忍度不同單位），合成測試+真實 piece 17 資料驗證 |
| `audio_expression_phaseA3_report_2026-10-30.md` | Phase A3 聲音指標：`sound_metrics.py` 正確性/節奏/力度/奏法四指標+總分，門檻常數待 A6 校準，完美演奏高分+注入擾動單調下降測試 |
| `audio_expression_phaseA6_1_2_report_2026-10-30.md` | Phase A6-1/2 驗證：合成擾動交叉影響矩陣（含時間抖動在高強度時連帶影響正確性/力度的真實限制）、力度幅度門檻用 PIG 真實分布校準、節奏類門檻誠實記錄暫無法校準的原因 |
| `audio_expression_phaseA5_report_2026-10-30.md` | Phase A5 接進系統：`pipeline.py`/`learning_gate.py`/`app.py` 接 A2+A3（不含 A4），修正循環 import 跟真實資料端到端測試抓到的 `articulation()` 崩潰 bug，兩條路徑（有/沒有參考）都手動跑過真實資料；補記：A4 完成後回頭補上 app.py 的指法×聲音問題清單 |
| `audio_expression_phaseA4_report_2026-10-30.md` | Phase A4 指法×聲音連結（研究亮點）：`fingering_sound_link.py`，4 筆 PianoVAM 錄音真實結果（效果量可忽略～小、部分方向跟假設相反，照實記錄），開工時抓到和弦造成 merge 列數暴增的真 bug |
| `audio_expression_phaseB0_report_2026-10-30.md` | Phase B0 Part B 前置確認：`compute_local_arousal()` 權重/算法、`analyze_expression()`/`_group_phrases()` 輸出格式，確認 B1 要重用函式本身（換欄位名）不是複製公式 |
| `audio_expression_phaseB1_report_2026-10-30.md` | Phase B1 演奏表情線索萃取：`expression_cues.py` 九個線索，改用依小節號切段（不套用需要樂理標籤的 `_group_phrases()`）、不重疊視窗切法，重用 `compute_local_arousal()`/新抽出的 `compute_gate_ratios()` |
| `audio_expression_phaseB2_report_2026-10-30.md` | Phase B2 情緒線索對照表：`emotion_cue_profiles.py` 5情緒×7線索，誠實記錄嘗試核對 Juslin & Laukka 2003 原文表格未成功（PDF 抽取工具限制+二手來源互相矛盾），維持原預設值 |
| `audio_expression_phaseB3_report_2026-10-30.md` | Phase B3 一致性評分與建議：`emotion_scoring.py` 類別一致性(cosine similarity)、arousal曲線跟隨度(標示參考用)、建議生成，真實資料驗證五類情緒分數有鑑別力 |
| `audio_expression_phaseB4_1_report_2026-10-30.md` | Phase B4-1 EMOPIA方向性檢查：1078首MIDI分高/低喚醒AUC=0.949，清楚正面結果，誠實標註只證明線索方向沒錯、不能證明能評演奏表情 |
| `audio_expression_phaseB5_report_2026-10-30.md` | Phase B5 Part B 接進系統：`pipeline.py`/`learning_gate.py`/`app.py` 情緒下拉選單+結果頁+arousal曲線圖，真實資料測試抓到 matplotlib 中文字型缺字的真 bug 並修正，Part A+B 全部完成 |
| `audio_expression_phaseA6_3_report_2026-11-27.md` | Phase A6-3 ＋ 計畫 3-2：PercePiano 1,073 段真人演奏 vs 專家評分，事先指定 10 組中 9 組方向正確且顯著；段落內分析：節奏 ρ≈0.36～0.54、力度/踏板/arousal ρ≈0.2～0.3，奏法段落內無訊號（負面結果） |
| `weakness_selection_report_2026-12-15.md` | 4-3 依弱點安排下一首練習曲：`weakness_selection.py`，弱點只看 note_accuracy/timing/articulation，全歷史平均，候選池＝CIPI 同層或高一層已解鎖未過關，純加法接進 `learning_app.py` |
| `weakness_validation_report_2026-12-23.md` | 4-3 模擬學習者驗證（沒有真實學生資料，改用模擬）：1800 次模擬，弱點導向選曲在 timing/articulation 顯著優於只看難度／隨機基準，note_accuracy 設計上等同只看難度，候選池全範圍空缺率 58.6%（後續見下一篇）；誠實標註只驗證演算法邏輯，不是教學成效 |
| `mixed_repertoire_henle_expansion_2026-12-24.md` | 混合曲庫擴充 CIPI Henle 1-3→1-9（111→744 個樂章），修 `build_mixed_repertoire.py` 的 piece_id 洗牌 bug（改成全域穩定編號），739 首新資產 0 失敗，候選池全範圍空缺率 58.6%→1.6% |
| `audio_expression_session_summary_2026-10-30.md` | **2026-10-30 整天執行總結**：Part A/B 全部 Phase 的總覽索引、過程中抓到的 5 個真問題、還沒做的部分（待使用者自錄），給快速掌握全貌用 |

## 程式碼分組（本層 `*.py`）

### 核心模組（被各腳本 import）

| 檔案 | 角色 |
|---|---|
| `pig_pipeline.py` | PIG 讀取、特徵工程、PianoPlayer 約束、Viterbi 混合解碼、評估指標 |
| `bilstm_common.py` | BiLSTM 系列共用的模型定義、資料產生器、解碼與評估工具 |
| `ifr_rules.py` | 論文 IFR / Table 1 規則的獨立實作 |
| `combined_rules.py` | PianoPlayer 物理規則 + IFR 規則的合併（消融用） |
| `combine_v2.py` | 可組態規則來源 + 連續 PianoPlayer 幾何成本 + 可組態 Viterbi（2026-08-28 細緻結合實驗核心） |

### 指法模型（訓練腳本）

| 檔案 | 架構 |
|---|---|
| `lstm.py` | 單向 LSTM baseline（1 維特徵、窗口式） |
| `bilstm.py` | 窗口式 BiLSTM（4 維特徵，舊測試切分，數字不可與其他直接比較） |
| `bilstm_new.py` | 全曲序列 BiLSTM（10 維特徵）——**主 baseline** |
| `bilstm_hybrid_only.py` | 同 `bilstm_new.py`，但強制套用 hybrid 解碼 |
| `bilstm_pp_aux.py` | 16 維特徵版（多餵 PianoPlayer 建議指法，結論為負面） |
| `bilstm_to_transformer.py` | 窗口式 Transformer encoder |
| `transformer_variants.py` | 全曲 Transformer / Conformer / BiLSTM+attention 四種 |
| `other_models.py` | TCN、BiLSTM-CRF |

### 規則 / 消融實驗

| 檔案 | 內容 |
|---|---|
| `bilstm_rule_ablation.py` | 消融 arm 1–3：只換 hybrid 解碼的規則來源 |
| `bilstm_ifr_clean.py` | 用 IFR 規則清洗訓練資料再訓練 |
| `bilstm_ifr_hybrid.py` | hybrid 解碼規則換成 IFR |
| `bilstm_combine_v2.py` | IFR×PianoPlayer 細緻結合 5 arm + 消融第 4 項 |
| `handsize_quick.py` | 手掌大小 S/M/L/XL 掃描 |
| `pitch_difference.py` | pitch-difference 輸入表示法 + 方向相依可學習轉移層的重現實驗（見 `docs/pitch_difference_model_analysis_2026-09-10.md` §5.4.5） |

### 推論

| 檔案 | 內容 |
|---|---|
| `infer_fingering.py` | 用訓練好的 BiLSTM + hybrid Viterbi 為任意樂譜產生指法 |

### 表情感知解碼（副線）

| 檔案 | 內容 |
|---|---|
| `expression_analysis.py` | 規則式樂譜 valence/arousal 表情特徵（MusicXML） |
| `midi_expression_features.py` | 從 MIDI 萃取表情特徵，供 `expression_analysis.py` 使用 |
| `expressive_pipeline.py` | arousal 相依的 Viterbi 混合解碼變體 |
| `bilstm_expressive_decode.py` | baseline vs 表情感知解碼比較實驗 |
| `vgmidi_benchmark.py` | 用 VGMIDI 驗證表情特徵的方向性 |

## 執行方式

```bash
# 本層腳本：在 AI_fingering/ 內執行
cd AI_fingering
python bilstm_new.py

# scripts/ 下的腳本：從專案根目錄執行
cd ..
python AI_fingering/scripts/evaluate_multi_annotator.py
```

環境見 `requirements.txt`（Python 3.11、TensorFlow 2.21、純 CPU 即可）。
