"""Phase 7：鍵盤校正流程——讓使用者在自己的影片上標一次鍵盤四個角，
存成跟 PianoVAM `metadata.json` 同一種角點格式（`Point_LT/RT/RB/LB`，
"x, y" 像素座標字串），後續 `video_hand_extractor.py` /
`pianovam_finger_prototype.py` 都能直接吃。

背景
----
`docs/video_fingering_system_plan_2026-09-20.md` §13（Phase 7）規劃。
PianoVAM 官方錄製時也是人工標一次鍵盤四角（見 metadata.json 的
`Point_LT/RT/RB/LB` 欄位），不做成自動偵測鍵盤邊界那種更難的版本——這裡
延續同樣的做法，只是換成給任何使用者的影片用。

角點順序（跟 PianoVAM 的慣例一致）：LT（左上）→ RT（右上）→ RB（右下）→
LB（左下），對應鍵盤區域的四個角，順時針。「左」「右」是**畫面上**的左右
（跟彈奏者的左右手身分無關，`video_hand_extractor.py` 的 `HandSideTracker`
才是判斷手部身分的地方）。

兩種模式
--------
1. **互動模式**（`--interactive`，預設）：開啟影片第一格，用滑鼠依序點
   四個角，`Enter`/`y` 確認存檔、`r` 重來、`Esc` 取消。**這個模式需要真人
   坐在螢幕前操作**，沒辦法在自動化腳本/CI 裡跑，只能由使用者自己執行。
2. **非互動模式**（`--points`）：直接用命令列參數給四個角的像素座標
   （`"x1,y1 x2,y2 x3,y3 x4,y4"`，順序 LT RT RB LB），給自動化測試/批次
   處理用，不需要真人點擊。

兩種模式都支援 `--preview`：把校正出來的四邊形疊圖畫在影片第一格上存成
PNG，不管哪種模式輸入的角點，都能用這張圖片肉眼核對「角點是不是真的對齊
鍵盤邊緣」——這是離線驗證校正正確性的方式，不需要即時互動。

用法
----
  # 互動模式（使用者自己在有螢幕的環境執行）：
  python keyboard_calibration.py --video my_video.mp4 --output my_calib.json --interactive

  # 非互動模式（測試/批次用）：
  python keyboard_calibration.py --video my_video.mp4 --output my_calib.json \\
      --points "121,355 1839,345 1839,558 120,564" --preview

輸出的校正檔可以直接餵給 `pianovam_finger_prototype.py`（見該檔新增的
`--calibration-file` 參數，不用再假造一份 metadata.json）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CORNER_NAMES = ["Point_LT", "Point_RT", "Point_RB", "Point_LB"]
CORNER_LABELS = ["LT", "RT", "RB", "LB"]


def read_first_frame(video_path: str) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"打不開影片：{video_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"讀不到第一格影格：{video_path}")
    return frame


def save_calibration(output_path: str, video_path: str, points: list[tuple[float, float]]) -> None:
    data = {
        "video": video_path,
        **{name: f"{x:.0f}, {y:.0f}" for name, (x, y) in zip(CORNER_NAMES, points)},
    }
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"校正結果已存到 {output_path}：{data}")


def draw_preview(frame: np.ndarray, points: list[tuple[float, float]], output_path: str) -> None:
    canvas = frame.copy()
    pts = np.array(points, dtype=np.int32)
    cv2.polylines(canvas, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
    for (x, y), label in zip(points, CORNER_LABELS):
        cv2.circle(canvas, (int(x), int(y)), 8, (0, 0, 255), -1)
        cv2.putText(canvas, label, (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print(f"校正疊圖已存到 {output_path}（肉眼核對角點是否對齊鍵盤邊緣用）")


def calibrate_interactive(video_path: str) -> list[tuple[float, float]]:
    """需要真人操作：開視窗、依序點 LT/RT/RB/LB 四個角。"""
    frame = read_first_frame(video_path)
    clicked: list[tuple[float, float]] = []
    window = "Keyboard Calibration - click LT, RT, RB, LB in order (r=reset, Enter=confirm, Esc=cancel)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append((float(x), float(y)))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        canvas = frame.copy()
        for i, (x, y) in enumerate(clicked):
            cv2.circle(canvas, (int(x), int(y)), 8, (0, 0, 255), -1)
            cv2.putText(canvas, CORNER_LABELS[i], (int(x) + 12, int(y) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        if len(clicked) >= 2:
            pts = np.array(clicked, dtype=np.int32)
            cv2.polylines(canvas, [pts], isClosed=len(clicked) == 4, color=(0, 255, 0), thickness=2)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            clicked.clear()
        elif key in (13, ord("y")) and len(clicked) == 4:
            break
        elif key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("使用者取消校正。")

    cv2.destroyAllWindows()
    return clicked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--interactive", action="store_true", help="開視窗讓使用者點擊四個角（需要真人操作）")
    ap.add_argument("--points", default=None,
                     help='非互動模式：LT RT RB LB 四個角的像素座標，例如 "121,355 1839,345 1839,558 120,564"')
    ap.add_argument("--preview", action="store_true", help="額外存一張疊圖 PNG，肉眼核對角點對不對")
    args = ap.parse_args()

    if args.interactive:
        points = calibrate_interactive(args.video)
    elif args.points:
        points = [tuple(map(float, pair.split(","))) for pair in args.points.split()]
        if len(points) != 4:
            raise SystemExit(f"--points 需要剛好 4 組座標（LT RT RB LB），收到 {len(points)} 組。")
    else:
        raise SystemExit("需要指定 --interactive 或 --points 其中一種模式。")

    save_calibration(args.output, args.video, points)

    if args.preview:
        frame = read_first_frame(args.video)
        preview_path = os.path.splitext(args.output)[0] + "_preview.png"
        draw_preview(frame, points, preview_path)


if __name__ == "__main__":
    main()
