"""一次性腳本：把使用者提供的 6 張「手掌平放在琴鍵上」照片，轉成
`hand_scale_validation.py` 的 CSV 格式並寫入。

不手動點兩下（原本工具設計的互動方式），兩組標記點都改成自動偵測，
重用專案裡已經驗證過的程式，不是另外猜座標：
- 物品（這裡是使用者的手掌）兩端＝拇指尖、小指尖，用 MediaPipe Hands
  （`mediapipe_models/hand_landmarker.task`，專案已有的模型）偵測。
- 琴鍵寬度參考線＝`keyboard_auto_detect._find_black_key_scan_row()`
  （專案裡偵測鍵盤左右邊界已經在用的同一支函式）掃出的黑鍵橫列，取
  第一個跟最後一個黑鍵片段的中心當兩個標記點，白鍵數＝(黑鍵數-1)/5*7
  （每個八度剛好 5 個黑鍵、7 個白鍵，這個比例跟哪一段鍵盤無關）。

真值：18.5 cm（使用者 2026-10-14 用尺量過，2026-12-15 確認仍然正確）。
condition：使用者說明這 6 張是分次拍的、角度略有不同，沒有更細的逐張
標籤，因此一律標為「分次拍攝」，不細分成 hand_scale_validation.py
原本設計的那幾種精確條件名稱（俯拍・正常光 / 斜拍15度 等）——這點會讓
①估得準（只篩「俯拍・正常光」）這格抓不到資料，但②估得穩的統計依然
看得出跨照片的一致性，這是目前資料能給的誠實結果。
"""

from __future__ import annotations

import csv
import math
import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

from hand_scale_validation import CSV_COLUMNS, CSV_PATH, convert
from keyboard_auto_detect import _find_black_key_scan_row

PHOTO_DIR = r"C:\pianoplayer\鋼琴手掌照片"
TRUE_LENGTH_CM = 18.5
CONDITION = "分次拍攝（角度略有不同）"

MODEL_PATH = os.path.join(os.path.dirname(__file__), "mediapipe_models", "hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.3,
)
landmarker = vision.HandLandmarker.create_from_options(options)


def imread_unicode(path: str):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def process_one(name: str) -> dict | None:
    path = os.path.join(PHOTO_DIR, f"{name}.jpeg")
    img = imread_unicode(path)
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if not result.hand_landmarks:
        print(f"  {name}: 偵測不到手，跳過")
        return None
    lm = result.hand_landmarks[0]
    thumb = (lm[4].x * w, lm[4].y * h)
    pinky = (lm[20].x * w, lm[20].y * h)

    gray = np.array(Image.open(path).convert("L"))
    y, segs, score = _find_black_key_scan_row(gray)
    if len(segs) < 6:
        print(f"  {name}: 黑鍵掃描列片段太少（{len(segs)}），跳過")
        return None
    centers = [(s + e) / 2.0 for s, e in segs]
    key_p1, key_p2 = (centers[0], y), (centers[-1], y)
    n_white_keys = 7.0 * (len(centers) - 1) / 5.0

    out = convert(key_p1, key_p2, thumb, pinky, n_white_keys, TRUE_LENGTH_CM)
    row = {
        "time": "2026-12-15T00:00:00", "photo": name, "object": "手掌",
        "true_length_cm": TRUE_LENGTH_CM, "condition": CONDITION,
        "n_white_keys": round(n_white_keys, 3),
        "key_x1": key_p1[0], "key_y1": key_p1[1], "key_x2": key_p2[0], "key_y2": key_p2[1],
        "obj_x1": thumb[0], "obj_y1": thumb[1], "obj_x2": pinky[0], "obj_y2": pinky[1],
        "measured_octave_cm": "",
        **out,
    }
    print(f"  {name}: scan_row_score={score:.3f} n_black_keys={len(centers)} "
          f"est={out['est_length_cm']:.2f}cm error={out['error_pct']:+.1f}%")
    return row


def main() -> None:
    names = ["IMG_2219", "IMG_2220", "IMG_2221", "IMG_2222", "IMG_2223", "IMG_2224"]
    rows = [r for n in names if (r := process_one(n)) is not None]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"\n已寫入 {len(rows)} 筆到 {CSV_PATH}")


if __name__ == "__main__":
    main()
