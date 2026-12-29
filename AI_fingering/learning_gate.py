"""方向 2 Phase 4：過關判定——練完一首曲子後，上傳自己彈奏的影片＋MIDI，
系統判斷彈得夠不夠好，決定要不要解鎖下一首/下一關。

背景
----
`docs/advisor_tasks_report_2026-10-14.md`「方向 2」Phase 4 規劃：直接重用
現有的影片比對系統（`pipeline.analyze()`，跟 `app.py` 主功能完全一樣），
不是新技術——這支模組只負責「在比對結果外面包一層及格判定」，核心分析
邏輯一行都不重寫。

**這次範圍不包含**：多次練習的進度保存（哪些曲子已經過關、使用者上次
練到哪）——那是規劃裡的 Phase 5（介面＋進度保存），這次只處理「這一次
上傳的影片，算不算過關、下一首是什麼」，單次判斷，不跨 session 記憶。

過關標準怎麼定（這是沒有標準答案的判斷，寫在這裡方便之後調整）
----
用 `pipeline.analyze()` 回傳的 `summary["match_rate"]`（符合率，跟使用者
在 `app.py` 看到的「整體符合率」是同一個數字）當主要依據，**不是**
`cost_diff_pct`（負擔差百分比）。理由：負擔差衡量的是「你的指法選擇跟
AI 建議比起來有沒有比較省力」，但使用者自己想出一個一樣省力、但完全
不同的指法，不代表他有照著系統建議的方式練習；對一個「照建議指法練習」
的學習工具來說，符合率（有沒有照著建議的指法彈）比負擔差（彈得順不順）
更貼近「有沒有練對方法」這個目的。

門檻 `PASS_THRESHOLD_MATCH_RATE` 先訂在 0.5（50%）——**沒有實證基礎，
是一個可調整的起始值**，訂太高會很難過關（本專案在 PIG 測試集上，AI
跟專業標註者的一致率也才 69%，要求使用者對上更高不合理），訂太低又
失去練習的意義，之後有真人試用的回饋應該回來調整，不是定案數字。

另外沿用整個專案一路的風格：樣本太少時不直接判定過/不過，因為樣本太少
時這個分數本身就不可靠（呼應 `validate_audio_midi_align.py`／
`pianovam_comparison_report.py` 等既有驗證腳本「樣本太少時不要相信這個
數字」的一貫做法）。

⚠️ 比對基準：用「練習時那份固定指法」，不是重新推論一次
----
原本的做法（還留著當作沒有練習素材時的退路）：`pipeline.analyze()` 內部
對使用者這次演奏的音符序列**重新跑一次**模型推論，拿這次新算出來的
`model_finger` 當比對基準。實測發現這樣會有落差：使用者下載練習的 PDF
是對**量化過的理想節奏**跑模型推論出來的結果，但評分時是對**使用者這次
真實彈奏的節奏**重新跑一次——同一個模型，但輸入的時間相關特徵不一樣，
兩次推論的指法建議可能對不上，就算使用者彈的指法完全照著練習 PDF，也
不保證比對得出來。

改成：比對基準直接讀 `transcribe_notes.py` 產生練習譜時就存好的那份
`{曲名}_reference_fingering.json`（音高＋指法，跟使用者下載的 PDF
內容保證一致，不是另外重新推論），用 `_align_by_pitch()`（標準 LCS
最長共同子序列演算法）把使用者這次彈奏偵測到的音符序列，依照音高＋
先後順序對齊到這份參考序列上——這一步是必要的，因為使用者實際彈奏
可能漏音/多彈/彈錯音，偵測到的音符數不會剛好跟參考序列一樣多，不能直接
逐一按索引比對。對齊不到的音符（參考序列裡使用者沒彈到、或使用者彈了
參考序列沒有的音）不計入比分——這是合理的，沒彈到的音本來就沒有對應的
「使用者指法」可以比。

如果該曲子還沒產生過練習譜（使用者還沒點過「產生正式樂譜」），
`load_or_generate_reference_fingering()` 會自動呼叫
`transcribe_notes.transcribe_pig_piece()` 補產生一份，保證評分一定有
東西可以比對、而且跟之後使用者點開「產生正式樂譜」看到的內容一致
（同一個流程只會跑一次，之後都是讀同一份存好的 JSON）。

用法
----
  python learning_gate.py --piece-id 17 --video xxx.mp4 --midi xxx.mid \\
      --calibration xxx_calib.json
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from pipeline import analyze
from performance_alignment import _align_by_pitch  # 原本定義在這裡，Phase A5 為了
# 避免循環 import（pipeline → performance_alignment → learning_gate → pipeline）
# 搬到 performance_alignment.py，這裡改成反過來 import，呼叫端不用改。
from piece_difficulty import list_all_pieces, piece_output_name

PASS_THRESHOLD_MATCH_RATE = 0.5
NOTE_ACCURACY_PASS_THRESHOLD = 80.0  # 決策 D2：指法符合率過了之外，另外加「音符正確率
# F1 >= 0.8」才算真的過關——`sound_metrics.note_accuracy()` 的 score_0_100 是 0~100，
# 這裡用同一個 0~100 刻度比較。只有 sound_analysis 有算出分數時才檢查這個門檻，
# 沒有這份資料時（sound_analysis=False 或樣本太少）退回只看指法符合率，不因為缺資料
# 就判不過關。
MIN_SAMPLES_TO_JUDGE = 5  # 比對到的音符/轉移數少於這個，不足以判斷過不過關
REFERENCE_DIR = "learning_app_previews"
HAND_NAME_TO_REF_KEY = {"Right": "right", "Left": "left"}


def _load_tiers(tiers_csv: str = "piece_tiers.csv") -> pd.DataFrame:
    return pd.read_csv(tiers_csv)


def _piece_output_name(piece_id: int) -> str | None:
    """跟 `transcribe_notes.transcribe_pig_piece()` 同一套檔名規則，用來
    找到它存的那份固定指法參考檔——兩邊用同一個規則才會對到同一份檔案。
    """
    pieces = list_all_pieces()
    match = next((p for p in pieces if p["piece_id"] == piece_id), None)
    if match is None:
        return None
    return piece_output_name(match["piece_id"], match["composer"], match["title"])


def load_or_generate_reference_fingering(piece_id: int, reference_dir: str = REFERENCE_DIR) -> dict | None:
    name = _piece_output_name(piece_id)
    if name is None:
        return None
    path = os.path.join(reference_dir, f"{name}_reference_fingering.json")
    if not os.path.exists(path):
        from transcribe_notes import transcribe_pig_piece
        transcribe_pig_piece(piece_id, None, reference_dir)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def score_against_reference(detail_df: pd.DataFrame, reference: dict, min_confidence: float) -> dict:
    """拿使用者這次演奏偵測到的逐音符明細（`pipeline.analyze()` 回傳的
    `detail`），對齊到 `reference`（`load_or_generate_reference_fingering()`
    讀出來的固定指法），算出符合率。回傳的 `match_rate` 是 None 代表完全
    沒有可信的配對（例如彈的完全不是這首曲子）。
    """
    total_matched = 0
    total_compared = 0
    per_hand: dict[str, dict] = {}

    for hand_name, ref_key in HAND_NAME_TO_REF_KEY.items():
        ref_notes = reference.get(ref_key) or []
        if not ref_notes:
            continue
        group = detail_df[detail_df["hand"] == hand_name].sort_values("onset").reset_index(drop=True)
        if len(group) == 0:
            continue

        user_pitches = group["midi_note"].astype(int).tolist()
        ref_pitches = [n["pitch"] for n in ref_notes]
        pairs = _align_by_pitch(user_pitches, ref_pitches)

        matched = compared = 0
        for user_idx, ref_idx in pairs:
            row = group.iloc[user_idx]
            if row["confidence"] < min_confidence:
                continue
            compared += 1
            if int(row["real_finger"]) == int(ref_notes[ref_idx]["finger"]):
                matched += 1

        per_hand[hand_name] = {
            "n_user_notes": len(user_pitches), "n_ref_notes": len(ref_pitches),
            "n_aligned": len(pairs), "n_compared": compared, "n_matched": matched,
        }
        total_matched += matched
        total_compared += compared

    match_rate = (total_matched / total_compared) if total_compared else None
    return {
        "match_rate": match_rate, "n_compared": total_compared, "n_matched": total_matched,
        "per_hand": per_hand,
    }


def recommend_next_piece(tiers_df: pd.DataFrame, piece_id: int) -> dict | None:
    """`piece_tiers.csv` 本身已經是全體依難度排序好的表——過這一首，直接
    往下一列找即可；如果這首是某層的最後一層，下一列自然就是下一層的
    第一首，不用額外寫「跨層」的特殊邏輯。

    ⚠️ 2026-12-29 起：這純粹是「排序表裡的下一首」，跟
    `learning_progress.py` 的整層解鎖機制無關、不吃 `state`——不代表這首
    曲子真的已經解鎖（要那一層過關比例達門檻才會整層解鎖）。`learning_app.py`
    不再用這個欄位顯示「解鎖了什麼」，改成直接比較解鎖前後的難度層
    （見 `describe_tier_unlock()`）；這支函式保留給沒有連 `state` 的獨立
    用法（例如這支檔案自己的 CLI）當一般性的「下一首在哪」資訊。
    """
    from learning_progress import sorted_tiers  # 跟解鎖進度用同一套順序

    sorted_df = sorted_tiers(tiers_df)
    matches = sorted_df.index[sorted_df["piece_id"] == piece_id]
    if len(matches) == 0 or matches[0] + 1 >= len(sorted_df):
        return None
    nxt = sorted_df.iloc[matches[0] + 1]
    return {
        "piece_id": int(nxt["piece_id"]), "tier_label": nxt["tier_label"],
        "composer": nxt["composer"], "title": nxt["title"],
    }


def evaluate_attempt(
    video_path: str, midi_path: str, calibration: dict, piece_id: int | None = None,
    tiers_csv: str = "piece_tiers.csv", reference_dir: str = REFERENCE_DIR,
    min_confidence: float = 0.8, sound_analysis: bool = True, **analyze_kwargs,
) -> dict:
    """`sound_analysis=True`（Phase A5，預設開啟——這裡本來就會載入 `reference`，
    直接轉給 `pipeline.analyze()` 多算聲音表現幾乎不花額外成本）時，`pipeline.analyze()`
    會多算聲音表現（正確性/節奏/力度/奏法），回傳 dict 多一個 `sound` 鍵，過關規則
    依決策 D2：指法符合率（`PASS_THRESHOLD_MATCH_RATE`）過了之外，另外要求音符正確率
    F1 >= `NOTE_ACCURACY_PASS_THRESHOLD`，兩者都過才是 `"pass"`；指法過了但音符正確率
    沒過是新的 `"fail_notes"`。其他聲音分數（節奏/力度/奏法）只當回饋，不影響 `passed`。

    `pipeline.analyze()` 回傳的 `emotion`（Phase B5）原樣轉存進回傳 dict 的 `emotion`
    鍵——依決策 D3，情緒分數**完全不參與**過關判定，只當回饋（跟 `sound` 的節奏/力度/
    奏法子分數一樣，只是情緒連主分數 `overall`/`consistency` 都不影響 `passed`，不像
    `sound["note_accuracy"]` 會影響 `verdict`）。想要目標情緒時用 `target_emotion`
    這個關鍵字參數（透過 `**analyze_kwargs` 轉給 `pipeline.analyze()`）。
    """
    # 優先用「練習時那份固定指法」當比對基準（見檔頭說明）；只有在這首
    # 曲子還沒指定 piece_id，或連自動補產生都失敗時，才退回舊方法——對
    # 使用者這次演奏重新跑一次模型推論的 model_finger。這裡要在呼叫
    # `analyze()` 之前先載入，才能把同一份 `reference` 轉給 `pipeline.analyze()`
    # 的 `sound_analysis` 用，不用載兩次或重新推論一次。
    reference = load_or_generate_reference_fingering(piece_id, reference_dir) if piece_id is not None else None
    result = analyze(
        video_path, midi_path, calibration, min_confidence=min_confidence,
        sound_analysis=sound_analysis, reference=reference, **analyze_kwargs,
    )
    summary = result["summary"]
    sound = result.get("sound")
    emotion = result.get("emotion")  # 決策 D3：情緒分數只放進回傳的 dict，不影響 passed

    if reference is not None:
        ref_score = score_against_reference(result["detail"], reference, min_confidence)
        match_rate = ref_score["match_rate"]
        n_samples = ref_score["n_compared"]
        scoring_basis = "practice_reference"
    else:
        match_rate = summary.get("match_rate")
        n_samples = summary.get("n_transitions", 0)
        scoring_basis = "fresh_model_inference"

    piece_info = {}
    if piece_id is not None:
        tiers_df = _load_tiers(tiers_csv)
        row = tiers_df[tiers_df["piece_id"] == piece_id]
        if len(row):
            r = row.iloc[0]
            piece_info = {"tier_label": r["tier_label"], "composer": r["composer"], "title": r["title"]}

    basis_note = (
        "" if scoring_basis == "practice_reference"
        else "（⚠️ 找不到這首曲子的練習譜固定指法，退回對這次演奏即時重新推論指法比對，結果可能跟練習 PDF 上的指法有落差）"
    )

    note_f1 = sound["note_accuracy"]["score_0_100"] if sound else None

    if n_samples < MIN_SAMPLES_TO_JUDGE:
        verdict = "insufficient_data"
        message = (
            f"比對到的音符數太少（{n_samples} < {MIN_SAMPLES_TO_JUDGE}），"
            f"不足以判斷過不過關——可能是影片太短、彈的不是這首曲子、或信心門檻篩掉太多音符，建議重新錄製。{basis_note}"
        )
        passed = False
    elif match_rate is None:
        verdict = "no_data"
        message = f"完全沒有比對到任何音符，無法判斷。{basis_note}"
        passed = False
    elif match_rate >= PASS_THRESHOLD_MATCH_RATE:
        # 指法符合率過了，依決策 D2 另外檢查音符正確率（有算出來才檢查，沒有這份
        # 資料時——sound_analysis=False 或樣本太少——不因為缺資料就判不過關）。
        if note_f1 is not None and note_f1 < NOTE_ACCURACY_PASS_THRESHOLD:
            verdict = "fail_notes"
            passed = False
            message = (
                f"指法符合率過關了（{match_rate:.1%}），但音符正確率不夠"
                f"（{note_f1:.0f}% < {NOTE_ACCURACY_PASS_THRESHOLD:.0f}%，可能彈錯音或漏彈），"
                f"先把音彈對再練指法。{basis_note}"
            )
        else:
            verdict = "pass"
            passed = True
            message = f"過關！符合率 {match_rate:.1%}（門檻 {PASS_THRESHOLD_MATCH_RATE:.0%}）。{basis_note}"
    else:
        verdict = "fail"
        passed = False
        message = f"還沒到門檻，符合率 {match_rate:.1%}（門檻 {PASS_THRESHOLD_MATCH_RATE:.0%}），建議再練習一次。{basis_note}"

    next_piece = None
    if passed and piece_id is not None:
        tiers_df = _load_tiers(tiers_csv)
        next_piece = recommend_next_piece(tiers_df, piece_id)

    return {
        "piece_id": piece_id, **piece_info,
        "match_rate": match_rate, "n_transitions": n_samples, "scoring_basis": scoring_basis,
        "verdict": verdict, "passed": passed, "message": message,
        "next_piece": next_piece,
        "sound": sound,
        "emotion": emotion,
        "analyze_result": result,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--midi", required=True)
    ap.add_argument("--calibration", required=True, help="keyboard_calibration.py 產出的校正檔")
    ap.add_argument("--piece-id", type=int, default=None)
    ap.add_argument("--tiers-csv", default="piece_tiers.csv")
    ap.add_argument("--hand-size", default="auto")
    ap.add_argument("--min-confidence", type=float, default=0.8)
    args = ap.parse_args()

    with open(args.calibration, encoding="utf-8") as f:
        calib_raw = json.load(f)
    calibration = {k: v for k, v in calib_raw.items() if k.startswith("Point_")}

    result = evaluate_attempt(
        args.video, args.midi, calibration, piece_id=args.piece_id, tiers_csv=args.tiers_csv,
        hand_size_mode=args.hand_size, min_confidence=args.min_confidence,
    )

    print(f"\n=== 結果：{result['verdict']} ===")
    print(result["message"])
    if result.get("sound"):
        sub = result["sound"]["sub"]
        print(f"🔊 聲音表現：總分 {result['sound']['overall']}" if result["sound"]["overall"] is not None else "🔊 聲音表現：（資料不足，沒有總分）")
        for key, score in sub.items():
            print(f"   {key}: {score if score is None else round(score, 1)}")
        for note in result["sound"]["advice_zh"]:
            print(f"   - {note}")
    if result.get("title"):
        print(f"曲目：[{result['piece_id']}] {result['composer']} - {result['title']}（{result['tier_label']}）")
    if result["next_piece"]:
        np_ = result["next_piece"]
        print(f"\n👉 排序表上的下一首：[{np_['piece_id']}] {np_['composer']} - {np_['title']}（{np_['tier_label']}）"
              "（這裡沒有接進度檔，不代表這首已經解鎖）")
    elif result["passed"]:
        print("\n🎉 已經是清單裡最後一首了，恭喜練完全部曲目！")


if __name__ == "__main__":
    main()
