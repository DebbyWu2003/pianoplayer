"""Phase 6：直接對原始影片跑 MediaPipe Hands，產出跟 PianoVAM 的
`Handskeleton/*.json` 同一種格式的檔案——讓 `pianovam_finger_prototype.py`
不用再依賴別人已經算好的手部關鍵點，可以吃任何影片。

背景
----
`docs/video_fingering_system_plan_2026-09-20.md` §13（Phase 6）規劃的第一步。
輸出格式跟 PianoVAM 的 Handskeleton 完全相同：`{frame_idx: {"Left": [[x,y,z]
x21] 或 null, "Right": 同左}}`，這樣既有的 `pianovam_finger_prototype.py`
不用改資料結構就能直接吃這份輸出。

⚠️ 左右手判斷不採用 MediaPipe 自己的 handedness 分類
----------------------------------------------------
`pianovam_finger_prototype.py` 的檔頭已經記錄一個實測發現：PianoVAM 官方
釋出的 Handskeleton 檔案裡，MediaPipe 標的「Left」「Right」物理位置剛好
相反（MediaPipe 預設把輸入影像當「自拍鏡像」處理）。**我們不知道每一支
新影片、新攝影機設置是否會有一樣方向的鏡像問題**，與其去猜、去校正，
不如從一開始就不信任 MediaPipe 的 handedness 欄位，改成：

  - 一格裡偵測到 2 隻手：直接比較兩隻手的平均 x 座標，較小的（畫面偏左）
    判定為「Left」（彈奏者的左手——正常演奏姿勢下，左手負責鍵盤物理位置
    偏左＝音高偏低的部分），較大的判定為「Right」。
  - 一格裡只偵測到 1 隻手：跟目前為止「兩隻手同時出現」的影格裡，各自的
    平均 x 座標歷史紀錄比較，挑比較接近的那個身分；還沒有歷史紀錄時
    （例如全片開頭），退回用畫面正中央（x=0.5）當分界。

這個判斷法完全不看 MediaPipe 的 handedness 分類，也不需要知道鏡頭是否
左右翻轉——只要彈奏者維持「左手彈鍵盤左側、右手彈鍵盤右側」這個正常演奏
習慣（絕大多數情況成立，除非曲子有交叉手），就能穩定判斷正確。

用法
----
  python video_hand_extractor.py --video pianovam_sample/Video/xxx.mp4 \\
      --output pianovam_sample_ownextract/Handskeleton/xxx.json

需要先跑過 `pip install mediapipe opencv-python`，且
`mediapipe_models/hand_landmarker.task` 已下載（Google 官方模型檔，
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

MODEL_PATH = os.path.join(os.path.dirname(__file__), "mediapipe_models", "hand_landmarker.task")


class HandSideTracker:
    """不信任 MediaPipe 的 handedness——用「跟鍵盤的相對位置」自己判斷左右手，
    見檔頭說明。維護兩個身分（Left/Right）各自的平均 x 座標歷史，供只偵測到
    1 隻手的影格參考。
    """

    def __init__(self) -> None:
        self.mean_x = {"Left": None, "Right": None}

    def assign(self, hands_xy: list[float]) -> dict[str, int | None]:
        """hands_xy：這一格偵測到的每隻手的平均 x 座標（0~1 之間）。
        回傳 {"Left": 對應 hands_xy 的 index 或 None, "Right": 同左}。
        """
        if len(hands_xy) == 0:
            return {"Left": None, "Right": None}

        if len(hands_xy) >= 2:
            # 只取 x 座標最小跟最大的兩隻手（num_hands=2 時通常剛好兩隻）
            order = sorted(range(len(hands_xy)), key=lambda i: hands_xy[i])
            left_idx, right_idx = order[0], order[-1]
            self.mean_x["Left"] = hands_xy[left_idx] if self.mean_x["Left"] is None else 0.9 * self.mean_x["Left"] + 0.1 * hands_xy[left_idx]
            self.mean_x["Right"] = hands_xy[right_idx] if self.mean_x["Right"] is None else 0.9 * self.mean_x["Right"] + 0.1 * hands_xy[right_idx]
            return {"Left": left_idx, "Right": right_idx}

        # 只有 1 隻手：比對歷史平均，或退回畫面正中央
        x = hands_xy[0]
        left_ref = self.mean_x["Left"] if self.mean_x["Left"] is not None else 0.35
        right_ref = self.mean_x["Right"] if self.mean_x["Right"] is not None else 0.65
        if abs(x - left_ref) <= abs(x - right_ref):
            self.mean_x["Left"] = x if self.mean_x["Left"] is None else 0.9 * self.mean_x["Left"] + 0.1 * x
            return {"Left": 0, "Right": None}
        else:
            self.mean_x["Right"] = x if self.mean_x["Right"] is None else 0.9 * self.mean_x["Right"] + 0.1 * x
            return {"Left": None, "Right": 0}


def extract(video_path: str, output_path: str, max_frames: int | None = None) -> None:
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(
            f"找不到 {MODEL_PATH}，請先下載："
            "curl -sL -o mediapipe_models/hand_landmarker.task "
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"打不開影片：{video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"影片 {video_path}：fps={fps:.1f}，共 {total_frames} 影格")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    tracker = HandSideTracker()

    output: dict[str, dict] = {}
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames is not None and frame_idx >= max_frames:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(frame_idx * 1000 / fps)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        hands_xy = [float(np.mean([p.x for p in lm])) for lm in result.hand_landmarks]
        assignment = tracker.assign(hands_xy)

        frame_entry: dict[str, list | None] = {"Left": None, "Right": None}
        for side, idx in assignment.items():
            if idx is None:
                continue
            lm = result.hand_landmarks[idx]
            frame_entry[side] = [[p.x, p.y, p.z] for p in lm]

        if frame_entry["Left"] is not None or frame_entry["Right"] is not None:
            output[str(frame_idx)] = frame_entry

        frame_idx += 1
        if frame_idx % 500 == 0:
            print(f"  已處理 {frame_idx}/{total_frames} 影格...")

    cap.release()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f)

    n_with_hand = len(output)
    print(f"\n完成，共 {frame_idx} 影格，其中 {n_with_hand} 格偵測到至少一隻手"
          f"（{n_with_hand / max(frame_idx, 1):.1%}）")
    print(f"輸出：{output_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-frames", type=int, default=None, help="測試用，只處理前 N 格")
    args = ap.parse_args()
    extract(args.video, args.output, args.max_frames)


if __name__ == "__main__":
    main()
