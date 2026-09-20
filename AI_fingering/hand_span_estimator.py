"""Phase 8：從影片量出使用者實際的手掌跨度（拇指–小指），換算成
PianoPlayer 的手掌大小參數 `hf`，取代 Phase 4 目前固定套用的預設值 M。

背景
----
`docs/video_fingering_system_plan_2026-09-20.md` §13（Phase 8）規劃。
`advisor_tasks_report_2026-08-28.md` 任務 1 已經考據清楚：PianoPlayer 的
`hf`（hand factor）定義是「拇指–小指最大伸展距離（cm）／21.0」，L 尺寸
（hf=1.0）對應 21cm；同一份報告也建議「把 7 格分類換成連續的 span（cm），
`hf = 量到的 span_cm / 21.0`，影片端可直接從 MediaPipe Hands 的手部關鍵點
量『拇指指尖–小指指尖』最大張開距離，再用已知琴鍵寬度換算 cm」——這支
腳本就是把這個建議做出來。

方法
----
1. 用 Phase 7 的鍵盤校正（四角像素座標）算出鍵盤在畫面裡的像素寬度，除以
   標準 88 鍵鋼琴的實際寬度（A0 到 C8，取業界常見數字 122.5 cm），得到
   「每公分幾個像素」的換算比例。
2. 對整段影片的 Handskeleton，逐格量拇指指尖（landmark 4）跟小指指尖
   （landmark 20）的像素距離，換算成公分。
3. 手掌跨度會隨彈奏內容變化（有時放鬆、有時伸展），我們要的是「最大
   伸展」，但直接取最大值容易被 MediaPipe 單格誤差放大，改取**第 95
   百分位數**當穩健的「接近最大」估計。
4. `hf = 估計跨度 cm / 21.0`，夾在 [0.3, 1.3]（對應 PianoPlayer 定義的
   XXS~XXL 範圍）避免極端雜訊值。

⚠️ 已知簡化：`REAL_KEYBOARD_WIDTH_CM` 用業界標準值，跟 `pig_pipeline.
keypos_midi()` 內部用的簡化 cm 近似（未依八度正確重置，見
`docs/video_fingering_system_plan_2026-09-20.md` §10 限制 3）不是同一把尺；
這裡刻意用真實鋼琴寬度校正手掌跨度（因為 PianoPlayer 的 hf 定義本來就是
用真實手掌 cm 校正的，`HAND_SIZE_FACTORS` 那組數字全部是真實 cm），跟
`pp_geometric_cost` 內部用 key_x 算音符間距離的簡化尺度不是同一件事，
互不衝突——這是沿用既有專案一路以來的近似，不是 Phase 8 新增的問題。

用法（單獨測試）
----
  python hand_span_estimator.py --record 2024-09-04_17-02-04 \\
      --data-dir pianovam_sample --hand Right
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from pianovam_finger_prototype import MEDIAPIPE_HAND_LABEL_SWAP

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REAL_KEYBOARD_WIDTH_CM = 122.5  # 88 鍵鋼琴 A0-C8 的實際案寬（業界常見數字）
THUMB_TIP, PINKY_TIP = 4, 20
HF_MIN, HF_MAX = 0.3, 1.3
L_SIZE_SPAN_CM = 21.0  # PianoPlayer 定義：hf=1.0（L）對應拇指-小指最大伸展 21cm


def keyboard_px_per_cm(corners_px: np.ndarray) -> float:
    """corners_px: [LT, RT, RB, LB]，回傳每公分幾個像素。"""
    top_width = np.linalg.norm(corners_px[1] - corners_px[0])
    bottom_width = np.linalg.norm(corners_px[2] - corners_px[3])
    avg_width_px = (top_width + bottom_width) / 2.0
    return avg_width_px / REAL_KEYBOARD_WIDTH_CM


def estimate_hand_span_cm(
    handskeleton: dict, hand_side: str, video_w: int, video_h: int, px_per_cm: float,
    percentile: float = 95.0, swap_hands: bool = True,
) -> float | None:
    """hand_side 是「彈奏者的」左右手（已校正過的身分）。swap_hands=True
    （預設，PianoVAM 官方 Handskeleton 適用）：先透過
    `MEDIAPIPE_HAND_LABEL_SWAP` 換算回 MediaPipe 原始（鏡像）標籤再查
    `handskeleton`；swap_hands=False（`video_hand_extractor.py` 產出的
    檔案適用）：`handskeleton` 裡的標籤已經是校正過的身分，直接查。
    """
    raw_key = MEDIAPIPE_HAND_LABEL_SWAP[hand_side] if swap_hands else hand_side
    spans_px = []
    for frame in handskeleton.values():
        lm = frame.get(raw_key)
        if not lm:
            continue
        thumb, pinky = lm[THUMB_TIP], lm[PINKY_TIP]
        dx = (thumb[0] - pinky[0]) * video_w
        dy = (thumb[1] - pinky[1]) * video_h
        spans_px.append((dx**2 + dy**2) ** 0.5)
    if not spans_px:
        return None
    span_px = float(np.percentile(spans_px, percentile))
    return span_px / px_per_cm


def estimate_hf(
    handskeleton: dict, hand_side: str, video_w: int, video_h: int, corners_px: np.ndarray,
    percentile: float = 95.0, swap_hands: bool = True,
) -> tuple[float, float] | tuple[None, None]:
    """回傳 (hf, span_cm)，量不到手時回傳 (None, None)。"""
    px_per_cm = keyboard_px_per_cm(corners_px)
    span_cm = estimate_hand_span_cm(handskeleton, hand_side, video_w, video_h, px_per_cm, percentile, swap_hands)
    if span_cm is None:
        return None, None
    hf = float(np.clip(span_cm / L_SIZE_SPAN_CM, HF_MIN, HF_MAX))
    return hf, span_cm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True)
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "pianovam_sample"))
    ap.add_argument("--calibration-file", default=None)
    ap.add_argument("--hand", choices=["Left", "Right"], default=None, help="不指定則兩手都算")
    ap.add_argument("--video-w", type=int, default=1920)
    ap.add_argument("--video-h", type=int, default=1080)
    args = ap.parse_args()

    if args.calibration_file:
        with open(args.calibration_file, encoding="utf-8") as f:
            meta = json.load(f)
    else:
        with open(os.path.join(args.data_dir, "metadata.json"), encoding="utf-8") as f:
            all_meta = json.load(f)
        meta = next(v for v in all_meta.values() if v["record_time"] == args.record)

    def parse_point(s: str) -> tuple[float, float]:
        x, y = s.split(",")
        return float(x.strip()), float(y.strip())

    corners_px = np.array([parse_point(meta[k]) for k in ("Point_LT", "Point_RT", "Point_RB", "Point_LB")])
    with open(os.path.join(args.data_dir, "Handskeleton", f"{args.record}.json"), encoding="utf-8") as f:
        hs = json.load(f)

    px_per_cm = keyboard_px_per_cm(corners_px)
    print(f"鍵盤像素寬度換算：{px_per_cm:.2f} px/cm（假設鍵盤實際寬度 {REAL_KEYBOARD_WIDTH_CM}cm）")

    hands = [args.hand] if args.hand else ["Left", "Right"]
    for side in hands:
        hf, span_cm = estimate_hf(hs, side, args.video_w, args.video_h, corners_px)
        if hf is None:
            print(f"  {side}：完全沒偵測到這隻手，無法估計。")
        else:
            print(f"  {side}：估計拇指-小指跨度 {span_cm:.1f} cm -> hf={hf:.3f}"
                  f"（PianoPlayer 預設 M=0.82／L=1.00）")


if __name__ == "__main__":
    main()
