"""驗證 `keyboard_auto_detect.py` 的鍵盤角點自動偵測準不準。

驗證設計
----
跟 `validate_key_grid_refine.py`／`validate_audio_midi_align.py` 同一個
模式：拿「已知正確答案」跟系統估計值比，不是憑感覺判斷。這裡的正確答案
是 PianoVAM 官方在 `pianovam_sample/metadata.json` 裡已經標好的
`Point_LT/RT/RB/LB`（錄製時人工標定，`docs/video_fingering_system_plan_2026-09-20.md`
§4 已經確認可以直接當 ground truth 用）。

目前只用本機已有的 4 筆錄音（`pianovam_sample/Video/*.mp4`）——這 4 筆
都是 PianoVAM 同一套拍攝環境（固定機位/鏡頭），這次驗證只能回答「這個
方法在這種環境下準不準」，還不能回答「換使用者自己的手機角度還準不準」，
跟 `docs/video_fingering_system_plan_2026-09-20.md` §13 Phase 10 Step B
目前卡住的問題性質一樣，不在這次驗證範圍內。

輸出
----
1. `keyboard_auto_detect_validation.csv`：逐筆錄音的角點誤差明細。
2. `keyboard_auto_detect_preview_<record>.png`：每筆錄音一張疊圖（綠色＝
   官方正確答案、紅色＝自動偵測結果），信心不足沒有偵測結果的錄音不畫。
3. 終端機印出整體統計跟每筆錄音的信心分數／誤差，一次看到「這個方法
   在哪些情況下可信、哪些情況下正確地知道自己不可信」。
"""

from __future__ import annotations

import glob
import json
import os

import cv2
import numpy as np
import pandas as pd

from keyboard_auto_detect import CORNER_LABELS, detect_keyboard_corners
from keyboard_calibration import CORNER_NAMES
from visualize_key_grid import find_first_usable_frame


def find_local_records(sample_dir: str = "pianovam_sample") -> list[tuple[str, str, dict]]:
    with open(os.path.join(sample_dir, "metadata.json"), encoding="utf-8") as f:
        meta_all = json.load(f)
    pairs = []
    for video_path in sorted(glob.glob(os.path.join(sample_dir, "Video", "*.mp4"))):
        record = os.path.splitext(os.path.basename(video_path))[0]
        entry = next((v for v in meta_all.values() if v.get("record_time") == record), None)
        if entry is not None:
            pairs.append((record, video_path, entry))
    return pairs


def _parse_point(s: str) -> tuple[float, float]:
    x, y = s.split(",")
    return float(x.strip()), float(y.strip())


def official_corners(entry: dict) -> np.ndarray:
    return np.array([_parse_point(entry[name]) for name in CORNER_NAMES], dtype=np.float64)


def keyboard_width_px(corners_px: np.ndarray) -> float:
    """corners_px: [LT, RT, RB, LB]，回傳上下緣寬度的平均值，當誤差正規化
    的量尺（跟像素誤差比，這個量尺才能跨不同解析度/拍攝距離的影片比較）。
    """
    top_width = np.linalg.norm(corners_px[1] - corners_px[0])
    bottom_width = np.linalg.norm(corners_px[2] - corners_px[3])
    return float((top_width + bottom_width) / 2.0)


def quad_iou(corners_a: np.ndarray, corners_b: np.ndarray, canvas_shape: tuple[int, int]) -> float:
    """用 rasterize 的方式算兩個四邊形的 IoU，不額外依賴 shapely。"""
    h, w = canvas_shape
    mask_a = np.zeros((h, w), dtype=np.uint8)
    mask_b = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask_a, [corners_a.astype(np.int32)], 1)
    cv2.fillPoly(mask_b, [corners_b.astype(np.int32)], 1)
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(intersection / union) if union > 0 else 0.0


def draw_comparison_preview(frame: np.ndarray, official: np.ndarray, detected: np.ndarray | None, output_path: str) -> None:
    canvas = frame.copy()
    cv2.polylines(canvas, [official.astype(np.int32)], isClosed=True, color=(0, 255, 0), thickness=3)
    for (x, y), label in zip(official, CORNER_LABELS):
        cv2.putText(canvas, f"official_{label}", (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if detected is not None:
        cv2.polylines(canvas, [detected.astype(np.int32)], isClosed=True, color=(0, 0, 255), thickness=2)
        for (x, y), label in zip(detected, CORNER_LABELS):
            cv2.putText(canvas, f"auto_{label}", (int(x) + 10, int(y) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(output_path, canvas)


def validate_one(record: str, video_path: str, entry: dict) -> dict:
    frame = find_first_usable_frame(video_path)
    official = official_corners(entry)
    result = detect_keyboard_corners(frame)

    preview_path = f"keyboard_auto_detect_preview_{record}.png"
    draw_comparison_preview(frame, official, result["corners_px"], preview_path)

    row = {
        "record": record,
        "confidence": result["confidence"],
        "detected": result["corners_px"] is not None,
        "error_message": result["error"],
        "preview": preview_path,
    }
    if result["corners_px"] is None:
        for label in CORNER_LABELS:
            row[f"err_px_{label}"] = None
            row[f"err_pct_{label}"] = None
        row["mean_err_px"] = None
        row["mean_err_pct"] = None
        row["iou"] = None
        return row

    detected = result["corners_px"]
    width_px = keyboard_width_px(official)
    corner_errors_px = np.linalg.norm(detected - official, axis=1)
    for label, err_px in zip(CORNER_LABELS, corner_errors_px):
        row[f"err_px_{label}"] = float(err_px)
        row[f"err_pct_{label}"] = float(err_px / width_px * 100)
    row["mean_err_px"] = float(corner_errors_px.mean())
    row["mean_err_pct"] = float(corner_errors_px.mean() / width_px * 100)
    row["iou"] = quad_iou(official, detected, frame.shape[:2])
    return row


def main() -> None:
    pairs = find_local_records()
    print(f"找到 {len(pairs)} 筆有影片+官方角點標註的本機錄音：{[p[0] for p in pairs]}\n")

    rows = [validate_one(record, video_path, entry) for record, video_path, entry in pairs]
    df = pd.DataFrame(rows)
    df.to_csv("keyboard_auto_detect_validation.csv", index=False)

    for _, r in df.iterrows():
        print(f"=== {r['record']} ===")
        print(f"  信心分數：{r['confidence']:.3f}")
        if r["detected"]:
            print(f"  平均角點誤差：{r['mean_err_px']:.1f} px（{r['mean_err_pct']:.2f}% 鍵盤寬度），IoU={r['iou']:.3f}")
        else:
            print(f"  偵測失敗（信心不足，已正確退回手動校正建議）：{r['error_message']}")
        print(f"  疊圖：{r['preview']}\n")

    detected_df = df[df["detected"]]
    print("=== 整體統計 ===")
    print(f"總錄音數：{len(df)}，成功偵測（信心達標）：{len(detected_df)}")
    if len(detected_df):
        print(f"成功偵測的平均角點誤差：{detected_df['mean_err_pct'].mean():.2f}% 鍵盤寬度")
        print(f"成功偵測的最大角點誤差：{detected_df['mean_err_pct'].max():.2f}% 鍵盤寬度")
        print(f"成功偵測的平均 IoU：{detected_df['iou'].mean():.3f}")
    failed_df = df[~df["detected"]]
    if len(failed_df):
        print(f"信心不足、退回手動校正的錄音：{failed_df['record'].tolist()}")
    print("\n完整逐筆結果已存到 keyboard_auto_detect_validation.csv")


if __name__ == "__main__":
    main()
