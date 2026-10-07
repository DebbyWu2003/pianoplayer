"""Phase 11 驗證：把系統預測的鍵位格線疊畫在真實影片截圖上，肉眼檢查鍵盤
幾何模型（homography + 52 白鍵等間距簡化模型，見 `pianovam_finger_prototype.
build_key_x_ratio_table`）對不對得上真實琴鍵——不需要另外錄影片，直接
用現有的校正資料跟影片截圖。

畫的東西
----
1. 88 鍵每一鍵的「預測中心位置」：白鍵細綠線、黑鍵細橘線。這是
   `detect_hand_finger_for_note` 實際拿來判斷指尖有沒有落在目標鍵位的
   那個中心點，不是另外發明的東西——疊圖畫的就是演算法真正用的座標。
2. 白鍵跟白鍵之間的「預測邊界」（兩個相鄰白鍵中心的中點）：細青色線，
   51 條。真實琴鍵之間有實際的縫，比「中心點」更容易用肉眼對照照片判斷
   準不準——邊界線沒對到真實琴鍵縫，中心點也不可能對。
3. 每個 C 鍵額外加粗、標文字（C1~C8），方便定位、不用自己數 88 條線。
4. 校正用的四角點 + 連線（洋紅色），確認這次疊圖用的是哪組校正值。

用法
----
  python visualize_key_grid.py --video pianovam_sample/Video/2024-09-04_17-02-04.mp4 \\
      --calibration-file <json> --out out.png

  # 或直接用 pianovam_sample/metadata.json 裡現成的四角座標：
  python visualize_key_grid.py --video pianovam_sample/Video/2024-09-04_17-02-04.mp4 \\
      --metadata pianovam_sample/metadata.json --out out.png

沒有 --calibration-file / --metadata 時，會嘗試用 `app.py` 裡同一套
「自動跳過黑畫面」邏輯抓第一個可用影格；有指定其中一個時，仍然用該影格
（第一個不是黑畫面的影格）來畫。
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from pianovam_finger_prototype import (
    HIT_TOLERANCE_KEYS,
    KEY_WIDTH_NORM,
    KEY_X_RATIO,
    apply_homography,
    compute_homography,
    corners_from_meta,
)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
WHITE_PITCH_CLASSES = {0, 2, 4, 5, 7, 9, 11}


def note_name(midi_note: int) -> str:
    octave = midi_note // 12 - 1
    return f"{NOTE_NAMES[midi_note % 12]}{octave}"


def find_first_usable_frame(video_path: str, max_scan_seconds: float = 5.0, brightness_threshold: float = 15.0):
    """跟 `app.py` 的 `find_first_usable_frame` 同一套邏輯（避免抓到黑畫面），
    這裡重寫一份輕量版本，不去 import app.py（app.py 載入會連帶跑 gradio
    的 UI 建置，這支純驗證腳本不需要那些依賴）。
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    max_frames = max(1, int(max_scan_seconds * fps))
    first_frame = None
    for _ in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if first_frame is None:
            first_frame = frame
        if frame.mean() > brightness_threshold:
            cap.release()
            return frame
    cap.release()
    return first_frame


def load_corners(args) -> np.ndarray:
    if args.calibration_file:
        with open(args.calibration_file, encoding="utf-8") as f:
            meta = json.load(f)
        return corners_from_meta(meta)
    if args.metadata:
        with open(args.metadata, encoding="utf-8") as f:
            all_meta = json.load(f)
        for entry in all_meta.values():
            if entry.get("record_time") == args.record:
                return corners_from_meta(entry)
        raise KeyError(f"metadata 裡找不到 record_time={args.record}")
    raise ValueError("要指定 --calibration-file 或 --metadata + --record 其中一種")


ALL_ELEMENTS = {"white_centers", "black_centers", "boundaries", "c_markers", "tolerance", "corners"}


def draw_key_grid_overlay(
    frame_bgr: np.ndarray, corners_px: np.ndarray, key_x_ratio: dict[int, float] | None = None,
    elements: set[str] | None = None,
) -> np.ndarray:
    """`key_x_ratio` 不傳時用理論模型 `KEY_X_RATIO`；傳入
    `key_grid_refine.refine_calibration_for_frame(...)["refined_key_x_ratio"]`
    時畫修正後的格線，方便兩者視覺對照。

    `elements` 控制要畫哪些圖層（不傳＝全畫，等於舊版行為）：
      white_centers → 綠線（白鍵中心）　black_centers → 橘線（黑鍵中心）
      boundaries    → 青線（白鍵邊界，只有 E-F/B-C 這種沒夾黑鍵的）
      c_markers     → 黃線＋文字標籤（每個 C 鍵）
      tolerance     → 洋紅細線（命中容忍帶）　corners → 洋紅四角＋連線
    三色一起畫容易互相干擾判斷，分開畫（例如只給 {"boundaries","c_markers",
    "corners"}）方便單獨檢查某一種線準不準，不被其他顏色影響視覺判斷。
    """
    elements = elements if elements is not None else ALL_ELEMENTS
    key_x_ratio = key_x_ratio if key_x_ratio is not None else KEY_X_RATIO
    canonical = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    H = compute_homography(corners_px, canonical)
    H_inv = np.linalg.inv(H)

    def u_to_pixels(u: float) -> tuple[tuple[int, int], tuple[int, int]]:
        top = apply_homography(H_inv, np.array([[u, 0.0]]))[0]
        bot = apply_homography(H_inv, np.array([[u, 1.0]]))[0]
        return (int(round(top[0])), int(round(top[1]))), (int(round(bot[0])), int(round(bot[1])))

    canvas = frame_bgr.copy()

    # 1. 白鍵-白鍵邊界線（相鄰白鍵中心的中點）——只畫「中間沒有黑鍵」的那種
    #    （E-F、B-C 這兩種，每個八度各一次）。中間夾黑鍵的白鍵對，中點數學上
    #    剛好等於黑鍵中心（模型定義：黑鍵中心＝左右白鍵中心的中點），畫出來會
    #    跟下面的黑鍵中心線完全疊在同一個像素上，而且後畫的線會蓋掉先畫的，
    #    之前的版本就是因為在這裡畫了這些重複線、又排在黑鍵線後面畫，才會把
    #    全部黑鍵中心線蓋掉、整張圖看不到橘線。
    if "boundaries" in elements:
        white_notes = sorted(m for m in range(21, 109) if m % 12 in WHITE_PITCH_CLASSES)
        for a, b in zip(white_notes[:-1], white_notes[1:]):
            if b - a != 1:  # 中間隔著黑鍵，不是真正的白鍵-白鍵邊界，跳過
                continue
            u = (key_x_ratio[a] + key_x_ratio[b]) / 2.0
            top_px, bot_px = u_to_pixels(u)
            cv2.line(canvas, top_px, bot_px, (255, 255, 0), 1, cv2.LINE_AA)  # 青色

    # 2. 88 鍵中心線（白鍵綠、黑鍵橘）——排在邊界線之後畫，確保不會被蓋掉
    if "white_centers" in elements or "black_centers" in elements:
        for midi_note in range(21, 109):
            is_white = midi_note % 12 in WHITE_PITCH_CLASSES
            if is_white and "white_centers" not in elements:
                continue
            if not is_white and "black_centers" not in elements:
                continue
            u = key_x_ratio[midi_note]
            top_px, bot_px = u_to_pixels(u)
            color = (0, 180, 0) if is_white else (0, 120, 255)  # BGR：綠／橘
            cv2.line(canvas, top_px, bot_px, color, 1, cv2.LINE_AA)

    # 3. 每個 C 鍵加粗 + 標籤
    if "c_markers" in elements:
        for midi_note in range(21, 109):
            if midi_note % 12 != 0:
                continue
            u = key_x_ratio[midi_note]
            top_px, bot_px = u_to_pixels(u)
            cv2.line(canvas, top_px, bot_px, (0, 255, 255), 2, cv2.LINE_AA)  # 黃色加粗
            label = note_name(midi_note)
            cv2.putText(canvas, label, (top_px[0] - 12, max(0, top_px[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

    # 4. 容忍帶：在中央 C 附近額外畫出 ±HIT_TOLERANCE_KEYS 的範圍，具體看一下
    #    「命中門檻」在真實畫面上覆蓋多寬的範圍
    if "tolerance" in elements:
        tol = HIT_TOLERANCE_KEYS * KEY_WIDTH_NORM
        center_c_u = key_x_ratio[60]  # C4
        for u in (center_c_u - tol, center_c_u + tol):
            top_px, bot_px = u_to_pixels(u)
            cv2.line(canvas, top_px, bot_px, (255, 0, 255), 1, cv2.LINE_AA)

    # 5. 校正四角 + 連線
    if "corners" in elements:
        pts = corners_px.astype(int)
        cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], isClosed=True, color=(255, 0, 255), thickness=2)
        for p in pts:
            cv2.circle(canvas, tuple(p), 6, (255, 0, 255), -1)

    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--calibration-file")
    ap.add_argument("--metadata")
    ap.add_argument("--record", help="配合 --metadata 使用，指定 record_time")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    corners_px = load_corners(args)
    frame = find_first_usable_frame(args.video)
    if frame is None:
        raise RuntimeError(f"讀不到影片的任何一格：{args.video}")

    overlay = draw_key_grid_overlay(frame, corners_px)
    cv2.imwrite(args.out, overlay)
    print(f"已輸出：{args.out}")
    print("圖例：綠=白鍵中心、橘=黑鍵中心、黃(粗)=C鍵、青=白鍵邊界、洋紅=校正四角/容忍帶")


if __name__ == "__main__":
    main()
