"""Phase 9：把 Phase 1、2、4、6、7、8 已經寫好、驗證過的函式串成一條
完整管線——給使用者自己的影片 + MIDI 檔 + 鍵盤校正，跑出完整比對報告。

不是新的研究，純粹是把既有模組接起來：

  影片 --[Phase 6 video_hand_extractor]--> Handskeleton
  MIDI --[Phase 9 midi_note_reader]-------> 音符表格
  Handskeleton + 音符表格 + 校正 --[Phase 2 run_finger_detection]--> 真實指法
  真實指法 --[Phase 1 build_hand_piece/predict_piece]--> + 模型建議指法
  兩者 --[Phase 4 compute_transition_costs, Phase 8 estimate_hf]--> 比對報告

用法
----
  from pipeline import analyze
  report = analyze(
      video_path="my_video.mp4",
      midi_path="my_performance.mid",
      calibration={"Point_LT": "121, 355", "Point_RT": "1839, 345",
                   "Point_RB": "1839, 558", "Point_LB": "120, 564"},
  )
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from combine_v2 import pp_geometric_cost
from hand_span_estimator import estimate_hf, keyboard_px_per_cm
from midi_note_reader import read_midi_as_notes
from pianovam_adapter import build_hand_piece, load_models, predict_piece
from pianovam_comparison_report import _event_from_row, pp_reach_cm
from pianovam_finger_prototype import corners_from_meta, run_finger_detection
from pig_pipeline import hand_size_factor
from video_hand_extractor import extract as extract_handskeleton

VIDEO_W, VIDEO_H = 1920, 1080  # 假設輸入影片跟 PianoVAM 一樣是 1920x1080；
# 非此解析度時，Phase 2/8 的正規化座標運算不受影響（MediaPipe 輸出本來就是
# 0~1 正規化座標），只有這裡的 VIDEO_W/VIDEO_H 需要跟實際影片解析度一致，
# 否則 Phase 8 手掌跨度換算的 px 計算比例會偏移——正式串接時應該從
# `cv2.VideoCapture` 讀實際寬高，這裡先寫死給雛形用。


def analyze(
    video_path: str,
    midi_path: str,
    calibration: dict,
    *,
    checkpoint_dir: str = "checkpoints_bilstm_hybrid",
    hand_size_mode: str = "auto",  # "auto" 用 Phase 8 估計；其餘視為固定尺寸字串（"S"/"M"/"L"...）
    min_confidence: float = 0.8,
    top_n: int = 15,
    work_dir: str | None = None,
) -> dict:
    """跑完整管線，回傳一個 dict：
      summary: 整體符合率、平均成本等摘要數字
      detail: 逐音符明細 DataFrame
      transitions: 逐轉移比對 DataFrame（含負擔差）
      top_divergent: 負擔差最大的前 N 個轉移
    """
    work_dir = work_dir or tempfile.mkdtemp(prefix="pianofinger_")
    os.makedirs(work_dir, exist_ok=True)

    print("[1/5] 讀取 MIDI 音符 ...")
    notes = read_midi_as_notes(midi_path)
    print(f"      共 {len(notes)} 個音符")

    print("[2/5] 對影片跑 MediaPipe Hands 抽取手部關鍵點 ...")
    hs_path = os.path.join(work_dir, "handskeleton.json")
    extract_handskeleton(video_path, hs_path)
    import json
    with open(hs_path, encoding="utf-8") as f:
        hs = json.load(f)

    print("[3/5] 判斷每個音符的左右手與指法 ...")
    corners_px = corners_from_meta(calibration)
    detail = run_finger_detection(notes, hs, corners_px, strong_threshold=min_confidence, swap_hands=False)
    detail["velocity"] = notes["velocity"].values

    print("[4/5] 載入模型、推論建議指法 ...")
    models = load_models(checkpoint_dir)
    detail_valid = detail[detail["hand"].notna()].copy()
    detail_rows = []
    for hand_name in ("Right", "Left"):
        built = build_hand_piece(detail_valid, hand_name, piece_id=0, file_tag="user_video")
        if built is None:
            continue
        piece, confidence, is_ambiguous = built
        y_pred = predict_piece(models[hand_name], piece)
        y_true = piece.y
        for idx, (event, real_f, model_f, conf, amb) in enumerate(
            zip(piece.events, y_true, y_pred, confidence, is_ambiguous)
        ):
            detail_rows.append({
                "hand": hand_name, "idx_in_hand": idx, "onset": event.onset, "midi_note": event.midi,
                "real_finger": int(real_f) + 1, "model_finger": int(model_f) + 1,
                "match": bool(real_f == model_f), "confidence": float(conf), "is_ambiguous": bool(amb),
            })
    detail_df = pd.DataFrame(detail_rows)

    print("[5/5] 算負擔差、產生報告 ...")
    if hand_size_mode == "auto":
        hf_by_hand = {}
        for hand in ("Left", "Right"):
            hf, span_cm = estimate_hf(hs, hand, VIDEO_W, VIDEO_H, corners_px, swap_hands=False)
            hf_by_hand[hand] = hf if hf is not None else hand_size_factor("M")
            print(f"      {hand} 手掌估計 hf={hf_by_hand[hand]:.3f}"
                  + (f"（跨度 {span_cm:.1f}cm）" if span_cm is not None else "（量不到，退回 M 預設）"))
    else:
        default_hf = hand_size_factor(hand_size_mode)
        hf_by_hand = {"Left": default_hf, "Right": default_hf}

    scored = detail_df[detail_df["confidence"] >= min_confidence].copy()
    all_transitions = []
    for hand, group in scored.groupby("hand"):
        if len(group) < 2:
            continue
        hf = hf_by_hand.get(hand, hand_size_factor("M"))
        df_sorted = group.sort_values("onset").reset_index(drop=True)
        events = [_event_from_row(r) for _, r in df_sorted.iterrows()]
        for i in range(1, len(df_sorted)):
            na, nb = events[i - 1], events[i]
            real_cost = pp_geometric_cost(int(df_sorted.loc[i - 1, "real_finger"]), int(df_sorted.loc[i, "real_finger"]), na, nb, hf)
            model_cost = pp_geometric_cost(int(df_sorted.loc[i - 1, "model_finger"]), int(df_sorted.loc[i, "model_finger"]), na, nb, hf)
            reach_real = pp_reach_cm(int(df_sorted.loc[i - 1, "real_finger"]), int(df_sorted.loc[i, "real_finger"]), na, nb, hf)
            reach_model = pp_reach_cm(int(df_sorted.loc[i - 1, "model_finger"]), int(df_sorted.loc[i, "model_finger"]), na, nb, hf)
            all_transitions.append({
                "hand": hand, "onset": df_sorted.loc[i, "onset"], "midi_note": df_sorted.loc[i, "midi_note"],
                "real_finger": int(df_sorted.loc[i, "real_finger"]), "model_finger": int(df_sorted.loc[i, "model_finger"]),
                "match": bool(df_sorted.loc[i, "match"]), "cost_real": real_cost, "cost_model": model_cost,
                "cost_diff": model_cost - real_cost,
                "reach_real_cm": reach_real, "reach_model_cm": reach_model,
                "reach_diff_cm": reach_model - reach_real,
            })
    trans = pd.DataFrame(all_transitions)

    if len(trans) == 0:
        summary = {"match_rate": None, "cost_real_mean": None, "cost_model_mean": None, "n_transitions": 0}
        top_divergent = pd.DataFrame()
    else:
        cost_real_mean = float(trans["cost_real"].mean())
        cost_diff_mean = float(trans["cost_diff"].mean())
        summary = {
            "match_rate": float(trans["match"].mean()),
            "cost_real_mean": cost_real_mean,
            "cost_model_mean": float(trans["cost_model"].mean()),
            "cost_diff_mean": cost_diff_mean,
            "cost_diff_pct": (cost_diff_mean / cost_real_mean * 100) if cost_real_mean else None,
            "reach_real_cm_mean": float(trans["reach_real_cm"].mean()),
            "reach_model_cm_mean": float(trans["reach_model_cm"].mean()),
            "reach_diff_cm_mean": float(trans["reach_diff_cm"].mean()),
            "n_transitions": int(len(trans)),
            "hf_by_hand": hf_by_hand,
        }
        diverging = trans[~trans["match"]].copy()
        diverging["abs_cost_diff"] = diverging["cost_diff"].abs()
        top_divergent = diverging.sort_values("abs_cost_diff", ascending=False).head(top_n)

    return {
        "summary": summary,
        "detail": detail_df,
        "transitions": trans,
        "top_divergent": top_divergent,
        "work_dir": work_dir,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--midi", required=True)
    ap.add_argument("--calibration-file", required=True)
    ap.add_argument("--hand-size", default="auto")
    args = ap.parse_args()

    import json
    with open(args.calibration_file, encoding="utf-8") as f:
        calib = json.load(f)

    result = analyze(args.video, args.midi, calib, hand_size_mode=args.hand_size)
    print("\n=== 摘要 ===")
    for k, v in result["summary"].items():
        print(f"  {k}: {v}")
    print(f"\n=== 前 {len(result['top_divergent'])} 個最偏離的音符 ===")
    print(result["top_divergent"].to_string(index=False))
