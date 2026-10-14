"""研究方向 1-3：驗證 `hand_span_estimator.py` 估出來的手掌跨度/hf，到底
跟「真人實際拿尺量出來的手掌尺寸」差多少。

背景
----
`hand_span_estimator.py` 目前只做過「合理性檢查」（估出來的 hf 有沒有落在
成人合理範圍、換曲子後穩不穩定），從來沒有跟「真實量過的手掌尺寸」比對
過——這支腳本補上這一塊。

⚠️ 資料收集需要真人配合，沒辦法由這支腳本自動完成——使用者要自己（或
找幾位受試者）：
----
1. **實際量手掌**：手掌自然放在平面上，盡量張開（不用勉強伸展到會痛的
   程度，正常彈琴也不會這樣伸），拿尺/卡尺量「拇指尖到小指尖」的直線
   距離，建議重複量 2-3 次取平均，單位公分。
2. **錄一段影片**：維持俯拍角度，光線正常。建議至少錄一段「刻意張開
   手掌」的專門片段（即使最後要驗證的是一般彈奏影片估得準不準，也需要
   這個當比較基準）；如果同一位受試者願意額外錄一段「正常彈奏」的片段，
   可以直接量化 `docs/video_fingering_system_plan_2026-09-20.md` §13
   Phase 8 已經記下、但還沒驗證過的已知限制：「曲子太簡單/太稀疏時會
   低估真實跨度」。
3. **校正比例尺（兩種方式擇一）**：
   - **方式 A（建議）：參考物校正，不用拍到鋼琴**。畫面裡放一個已知
     精確尺寸的參考物（建議 A4 紙，21.0×29.7cm 是國際標準尺寸），跑
     `reference_object_calibration.py --video xxx.mp4 --output xxx_ref.json
     --ref-length-cm 29.7 --label "A4 長邊" --interactive`（或非互動模式
     給已知座標），存出參考物校正檔。跟教授/使用者討論後選這個當預設
     做法，原因見該腳本檔頭說明：參考長度短（例如只拍局部鍵盤的幾個
     白鍵）會放大像素量測誤差，A4 紙又是國際標準尺寸，比鋼琴白鍵寬度
     （不同琴可能有微小差異）更不會有「假設值跟實際值有落差」的疑慮。
   - **方式 B：鍵盤校正，需要完整 88 鍵入鏡**。對這段影片跑一次
     `keyboard_calibration.py --video xxx.mp4 --output xxx_calib.json
     --interactive`，存出校正檔。只有在你本來就有拍到完整鍵盤的影片時
     才建議用這個，不用特地為了這個驗證另外拍一支。
4. **填一份清單檔**（`hand_span_ground_truth.csv`，格式見下方
   `EXAMPLE_CSV_HEADER`），每一列一支「影片+手」的量測記錄，`calibration_file`
   跟 `reference_file` 兩欄擇一填（兩個都填的話，這支腳本優先採用
   `reference_file`）。

CSV 格式
----
| 欄位 | 說明 |
|---|---|
| person | 受試者代號 |
| video_path | 影片路徑 |
| calibration_file | `keyboard_calibration.py` 產出的校正檔路徑（方式 B，可留空） |
| reference_file | `reference_object_calibration.py` 產出的校正檔路徑（方式 A，建議用這個，可留空） |
| hand | `Left` 或 `Right` |
| true_span_cm | 實測的拇指-小指最大伸展距離（公分） |
| capture_mode | `dedicated_stretch`（刻意張開手掌的專門片段）或 `normal_play`（一般彈奏片段） |

用法
----
  python validate_hand_span.py --csv hand_span_ground_truth.csv

這次只負責量「系統估計 vs 真實量測」差多少，**不**把驗證結果接回
`hand_size_mode="auto"` 的任何校正/調整——如果驗證結果顯示系統性偏差，
屬於下一輪的優化工作。
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

from hand_span_estimator import HF_MAX, HF_MIN, L_SIZE_SPAN_CM, estimate_hand_span_cm, estimate_hf
from video_hand_extractor import extract as extract_handskeleton

EXAMPLE_CSV_HEADER = "person,video_path,calibration_file,reference_file,hand,true_span_cm,capture_mode"

REQUIRED_COLUMNS = ["person", "video_path", "hand", "true_span_cm", "capture_mode"]
SCALE_COLUMNS = ["calibration_file", "reference_file"]  # 至少要有一欄非空，見 _get()


def _get(row: pd.Series, col: str) -> str | None:
    """欄位不存在、是 NaN、或是空字串，都當作「沒填」處理——pandas 讀 CSV
    時留空的儲存格會是 NaN，不是空字串，兩種情況都要擋掉。
    """
    if col not in row or pd.isna(row[col]):
        return None
    value = str(row[col]).strip()
    return value or None


def _handskeleton_cache_path(video_path: str) -> str:
    base, _ = os.path.splitext(video_path)
    return f"{base}.own_handskeleton.json"


def _load_calibration_corners(calibration_file: str) -> np.ndarray:
    with open(calibration_file, encoding="utf-8") as f:
        calib = json.load(f)
    return np.array(
        [
            tuple(float(v.strip()) for v in calib[name].split(","))
            for name in ("Point_LT", "Point_RT", "Point_RB", "Point_LB")
        ],
        dtype=np.float64,
    )


def _px_per_cm_from_reference(reference_file: str) -> float:
    """讀 `reference_object_calibration.py` 存的校正檔，現場重算 px_per_cm
    （不直接信任檔案裡存的 `px_per_cm` 欄位，那個只是給人肉眼核對用的）。
    """
    with open(reference_file, encoding="utf-8") as f:
        ref = json.load(f)
    p1 = tuple(float(v.strip()) for v in ref["point1"].split(","))
    p2 = tuple(float(v.strip()) for v in ref["point2"].split(","))
    pixel_distance = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    return pixel_distance / float(ref["ref_length_cm"])


def _video_size(video_path: str) -> tuple[int, int]:
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def validate_row(row: pd.Series) -> dict:
    video_path = row["video_path"]
    handskeleton_path = _handskeleton_cache_path(video_path)
    if not os.path.exists(handskeleton_path):
        print(f"  抽取手部關鍵點（第一次會比較久）：{video_path} -> {handskeleton_path}")
        extract_handskeleton(video_path, handskeleton_path)
    with open(handskeleton_path, encoding="utf-8") as f:
        handskeleton = json.load(f)

    video_w, video_h = _video_size(video_path)

    reference_file = _get(row, "reference_file")
    calibration_file = _get(row, "calibration_file")
    if reference_file:
        scale_method = "reference_object"
        px_per_cm = _px_per_cm_from_reference(reference_file)
        span_cm = estimate_hand_span_cm(handskeleton, row["hand"], video_w, video_h, px_per_cm, swap_hands=False)
        hf = float(np.clip(span_cm / L_SIZE_SPAN_CM, HF_MIN, HF_MAX)) if span_cm is not None else None
    elif calibration_file:
        scale_method = "keyboard"
        corners_px = _load_calibration_corners(calibration_file)
        hf, span_cm = estimate_hf(handskeleton, row["hand"], video_w, video_h, corners_px, swap_hands=False)
    else:
        raise SystemExit(
            f"第 {row.name + 2} 列（{row['person']}/{row['hand']}）的 calibration_file 跟 reference_file 都是空的，"
            "兩個至少要填一個。"
        )

    result = {
        "person": row["person"], "video_path": video_path, "hand": row["hand"],
        "capture_mode": row["capture_mode"], "scale_method": scale_method, "true_span_cm": float(row["true_span_cm"]),
        "estimated_span_cm": span_cm, "estimated_hf": hf,
    }
    if span_cm is None:
        result["abs_error_cm"] = None
        result["pct_error"] = None
        result["note"] = "這支影片這隻手完全沒偵測到，無法估計。"
    else:
        result["abs_error_cm"] = abs(span_cm - result["true_span_cm"])
        result["pct_error"] = result["abs_error_cm"] / result["true_span_cm"] * 100
        result["note"] = None
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="hand_span_ground_truth.csv（格式見檔頭說明）")
    args = ap.parse_args()

    df_in = pd.read_csv(args.csv)
    missing = [c for c in REQUIRED_COLUMNS if c not in df_in.columns]
    if missing:
        raise SystemExit(f"CSV 缺少必要欄位：{missing}。預期表頭：{EXAMPLE_CSV_HEADER}")
    if not any(c in df_in.columns for c in SCALE_COLUMNS):
        raise SystemExit(f"CSV 需要至少有 {SCALE_COLUMNS} 其中一欄（每一列再各自擇一填）。預期表頭：{EXAMPLE_CSV_HEADER}")

    rows = []
    for _, row in df_in.iterrows():
        print(f"=== {row['person']} / {row['hand']} / {row['capture_mode']} ===")
        rows.append(validate_row(row))

    df = pd.DataFrame(rows)
    df.to_csv("hand_span_validation.csv", index=False)

    valid = df[df["abs_error_cm"].notna()]
    print("\n=== 整體統計 ===")
    print(f"總筆數：{len(df)}，成功估計：{len(valid)}")
    if len(valid):
        print(f"平均絕對誤差：{valid['abs_error_cm'].mean():.2f} cm")
        print(f"中位數絕對誤差：{valid['abs_error_cm'].median():.2f} cm")
        print(f"最大絕對誤差：{valid['abs_error_cm'].max():.2f} cm")
        if len(valid) >= 2:
            corr = np.corrcoef(valid["true_span_cm"], valid["estimated_span_cm"])[0, 1]
            print(f"真值 vs 估計值相關係數：{corr:.3f}")

        for (person, hand), group in valid.groupby(["person", "hand"]):
            modes = set(group["capture_mode"])
            if {"dedicated_stretch", "normal_play"} <= modes:
                stretch_err = group.loc[group["capture_mode"] == "dedicated_stretch", "abs_error_cm"].iloc[0]
                play_err = group.loc[group["capture_mode"] == "normal_play", "abs_error_cm"].iloc[0]
                print(
                    f"\n{person}/{hand}：刻意張開手掌誤差 {stretch_err:.2f}cm vs 一般彈奏誤差 "
                    f"{play_err:.2f}cm（差 {play_err - stretch_err:+.2f}cm）"
                )

    failed = df[df["abs_error_cm"].isna()]
    if len(failed):
        print(f"\n無法估計的筆數：{len(failed)}（{failed[['person', 'hand']].to_dict('records')}）")

    print("\n完整逐筆結果已存到 hand_span_validation.csv")


if __name__ == "__main__":
    main()
