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

另外沿用整個專案一路的風格：`n_transitions`（這次比對到的轉移數）太少
時不直接判定過/不過，因為樣本太少時這個分數本身就不可靠（呼應
`validate_audio_midi_align.py`／`pianovam_comparison_report.py` 等既有
驗證腳本「樣本太少時不要相信這個數字」的一貫做法）。

用法
----
  python learning_gate.py --piece-id 17 --video xxx.mp4 --midi xxx.mid \\
      --calibration xxx_calib.json
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from pipeline import analyze

PASS_THRESHOLD_MATCH_RATE = 0.5
MIN_TRANSITIONS_TO_JUDGE = 5  # 比對到的轉移數少於這個，不足以判斷過不過關


def _load_tiers(tiers_csv: str = "piece_tiers.csv") -> pd.DataFrame:
    return pd.read_csv(tiers_csv)


def recommend_next_piece(tiers_df: pd.DataFrame, piece_id: int) -> dict | None:
    """`piece_tiers.csv` 本身已經是全體依難度排序好的表——過這一首，直接
    往下一列找即可；如果這首是某層的最後一首，下一列自然就是下一層的
    第一首，不用額外寫「跨層」的特殊邏輯。
    """
    sorted_df = tiers_df.sort_values("difficulty_score").reset_index(drop=True)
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
    tiers_csv: str = "piece_tiers.csv", **analyze_kwargs,
) -> dict:
    result = analyze(video_path, midi_path, calibration, **analyze_kwargs)
    summary = result["summary"]
    n_transitions = summary.get("n_transitions", 0)
    match_rate = summary.get("match_rate")

    piece_info = {}
    if piece_id is not None:
        tiers_df = _load_tiers(tiers_csv)
        row = tiers_df[tiers_df["piece_id"] == piece_id]
        if len(row):
            r = row.iloc[0]
            piece_info = {"tier_label": r["tier_label"], "composer": r["composer"], "title": r["title"]}

    if n_transitions < MIN_TRANSITIONS_TO_JUDGE:
        verdict = "insufficient_data"
        message = (
            f"比對到的轉移數太少（{n_transitions} < {MIN_TRANSITIONS_TO_JUDGE}），"
            "不足以判斷過不過關——可能是影片太短、或信心門檻篩掉太多音符，建議重新錄製。"
        )
        passed = False
    elif match_rate is None:
        verdict = "no_data"
        message = "完全沒有比對到任何音符，無法判斷。"
        passed = False
    elif match_rate >= PASS_THRESHOLD_MATCH_RATE:
        verdict = "pass"
        passed = True
        message = f"過關！符合率 {match_rate:.1%}（門檻 {PASS_THRESHOLD_MATCH_RATE:.0%}）。"
    else:
        verdict = "fail"
        passed = False
        message = f"還沒到門檻，符合率 {match_rate:.1%}（門檻 {PASS_THRESHOLD_MATCH_RATE:.0%}），建議再練習一次。"

    next_piece = None
    if passed and piece_id is not None:
        tiers_df = _load_tiers(tiers_csv)
        next_piece = recommend_next_piece(tiers_df, piece_id)

    return {
        "piece_id": piece_id, **piece_info,
        "match_rate": match_rate, "n_transitions": n_transitions,
        "verdict": verdict, "passed": passed, "message": message,
        "next_piece": next_piece,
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
    if result.get("title"):
        print(f"曲目：[{result['piece_id']}] {result['composer']} - {result['title']}（{result['tier_label']}）")
    if result["next_piece"]:
        np_ = result["next_piece"]
        print(f"\n🎉 解鎖下一首：[{np_['piece_id']}] {np_['composer']} - {np_['title']}（{np_['tier_label']}）")
    elif result["passed"]:
        print("\n🎉 已經是清單裡最後一首了，恭喜練完全部曲目！")


if __name__ == "__main__":
    main()
