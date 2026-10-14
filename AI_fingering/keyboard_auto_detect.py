"""研究方向 3：鍵盤位置自動偵測——不用使用者手動點「左上→右上→右下→左下」
四個角，改成純影像處理從影格像素自動抓出鍵盤的四個角。

背景
----
`keyboard_calibration.py` 當初的設計決策是「不做成自動偵測鍵盤邊界那種
更難的版本」，沿用 PianoVAM 官方人工標一次的做法。這支模組重新評估這個
決策，先做出一個偵測器＋用 PianoVAM 現成的官方角點（`metadata.json` 的
`Point_LT/RT/RB/LB`）當正確答案驗證準不準（見 `validate_keyboard_auto_detect.py`），
再決定要不要接進 `app.py` 取代/輔助手動點擊——這支檔案本身**只做偵測，
不碰任何現有的 UI 或 pipeline 程式碼**。

方法演進（實測踩過的坑，留下來避免之後重踩）
----
第一版嘗試「Canny 邊緣密度的列/欄 plateau」+「Hough 找水平線」，實測發現
兩個問題：(1) 邊緣密度的列 plateau 門檻用「全局最大值的固定比例」不穩，
改用 Otsu 自動二值化才找得到合理的鍵盤垂直範圍，但即使如此，水平方向
（左右邊界）的欄密度在真實畫面裡常常有局部低谷（光線/對比不均），用
「最長連續區段」找左右邊界不可靠。(2) 直接對整張影格跑 Hough 找「最長
水平線」來定上下緣，常常找到跟鍵盤無關但更長/更密的線（例如琴身紋路、
反光），比真正的鍵盤邊界線還顯著，不能用「最長」當判斷依據。

改用這支專案已經驗證過可靠的訊號：**黑鍵本身的亮度特徵**
（`key_grid_refine.detect_black_key_segments` 用的「亮度 < 70 門檻」，
這支模組重新實作一份不依賴已知角點的版本）。具體步驟：

1. **掃全部候選列，找「最像黑鍵橫列」的那一列**：對每個候選 y，用亮度
   門檻切出深色片段，過濾寬度離群值，再用「片段寬度的變異係數」跟「片段
   間距的變異係數」幫這一列打分（黑鍵排列寬度跟間距都很規律，真正掃到
   黑鍵橫列的變異係數會很小；掃到雜訊/其他紋路的列變異係數會大很多）、
   片段數量越接近 36（88 鍵鋼琴的黑鍵數）分數越高。分數最高的列視為
   「黑鍵掃描列」。
2. **左右邊界：用黑鍵的已知理論位置反推整個鍵盤的左右緣**。假設掃描列
   找到的最左/最右黑鍵片段，分別對應理論上第一個黑鍵（A#0, MIDI 22）
   跟最後一個黑鍵（A#7, MIDI 106）——重用
   `pianovam_finger_prototype.KEY_X_RATIO` 查這兩個黑鍵的理論正規化位置
   `u`，配上量到的像素位置，解一條線性映射（像素↔u），外推 u=0／u=1
   （鍵盤最左／最右緣）對應的像素座標。
3. **上下緣：在左右邊界範圍內看邊緣密度的列分布**。限制在已知的左右範圍
   內（排除範圍外的無關內容）之後，「下緣」（白鍵前緣跟琴身的交界）
   穩定對應整段影格裡邊緣密度最高的那一列，直接取 argmax；「上緣」則
   限制只在掃描列附近一個合理範圍內找局部最高密度（避免被下方另一條
   更強、但跟鍵盤上緣無關的黑鍵/白鍵交界線搶走——這條線在部分測試影片
   裡密度甚至比真正的鍵盤上緣還高，是實測才發現的陷阱，所以上緣**不能**
   用全域搜尋，只能限制在掃描列附近）。
4. 角點：`(x_left, y_top), (x_right, y_top), (x_right, y_bottom), (x_left, y_bottom)`
   ——**這一版刻意不處理上下緣的輕微傾斜**，用平的水平線：實測 PianoVAM
   官方角點的傾斜量很小（同一水平線兩端 y 差距多在 1~15px，相對鍵盤寬度
   微不足道），且嘗試用 Hough 線段去抓這個傾斜角度在實測裡不穩定（常常
   抓到跟傾斜無關的線），省略這一步反而更穩健，留做已知限制。
5. 信心分數＝步驟 1 掃描列打分的分數，分數低於 `MIN_CONFIDENCE` 時直接
   回報偵測失敗，不硬給答案——跟 `audio_midi_align.py`／`key_grid_refine.py`
   一致的設計原則。

⚠️ 已知限制（誠實列出，`validate_keyboard_auto_detect.py` 的結果會
直接印證這些限制）
----
- 鍵盤被大範圍遮擋（例如手機/樂譜擋住中段）時，黑鍵片段數量/間距規律性
  被破壞，掃描列分數會明顯偏低，正確地被信心門檊擋下來退回手動校正——
  但這也代表遮擋嚴重的影片，這支模組目前**完全沒辦法**自動校正，只能
  老實回報「做不到」。
- 上下緣抓取在少數畫面裡會被「黑鍵視覺末端跟白鍵交界」這條競爭邊緣干擾
  （這條線實測在部分影片裡比真正的鍵盤上緣更顯著），已經用「只在掃描列
  附近搜尋」這個限制處理掉大部分情況，但沒辦法保證所有拍攝條件都不會
  踩到。
- 左右邊界依賴「找到的最左/最右黑鍵片段＝理論上第一/最後一個黑鍵」這個
  假設，如果鍵盤最邊緣的黑鍵本身被遮擋/偵測失敗（而不是中段被遮擋），
  這個假設會錯，推出來的左右邊界也會錯——目前沒有額外機制偵測這種
  「邊緣缺漏」的狀況，只能靠整體信心分數間接反映（邊緣缺漏通常也會讓
  片段數量、間距規律性變差，拉低信心分數）。
- 只精修上/下緣，左/右邊界假設垂直——真實攝影機如果左右也有明顯透視
  傾斜，這裡會有系統性誤差。
"""

from __future__ import annotations

import numpy as np
import cv2

from pianovam_finger_prototype import KEY_X_RATIO

CORNER_LABELS = ["LT", "RT", "RB", "LB"]

WHITE_PITCH_CLASSES = {0, 2, 4, 5, 7, 9, 11}

DARK_THRESHOLD = 70.0  # 跟 key_grid_refine.detect_black_key_segments 同一個經驗門檻
WIDTH_RATIO_LO, WIDTH_RATIO_HI = 0.4, 2.2  # 片段寬度離群值過濾（相對中位數）
MIN_SEGMENTS = 8  # 掃描列至少要有這麼多片段才值得評分，太少直接跳過
EXPECTED_BLACK_KEYS = 36

SCAN_Y_START_FRAC, SCAN_Y_END_FRAC = 0.05, 0.95  # 掃描列的搜尋範圍（相對影格高度）
SCAN_Y_STEP_PX = 2

TOP_SEARCH_MARGIN_PX = 150  # 上緣只在「掃描列往上 150px」內搜尋，避免被下方更強的競爭邊緣搶走
TOP_SEARCH_DOWN_PX = 10  # 掃描列往下留一點緩衝，避免剛好卡在掃描列上

MIN_CONFIDENCE = 0.35  # 低於這個信心分數就回報偵測失敗，不硬給答案


def _theoretical_black_notes() -> list[int]:
    return sorted(m for m in range(21, 109) if m % 12 not in WHITE_PITCH_CLASSES)


_BLACK_NOTES = _theoretical_black_notes()
_U_LEFT_BLACK = KEY_X_RATIO[_BLACK_NOTES[0]]
_U_RIGHT_BLACK = KEY_X_RATIO[_BLACK_NOTES[-1]]


def _segments_at_row(gray: np.ndarray, y: int, dark_threshold: float = DARK_THRESHOLD) -> list[tuple[int, int]]:
    row = gray[y, :].astype(np.float64)
    dark = row < dark_threshold
    segments = []
    start = None
    for i, d in enumerate(dark):
        if d and start is None:
            start = i
        elif not d and start is not None:
            segments.append((start, i))
            start = None
    if start is not None:
        segments.append((start, len(dark)))
    return segments


def _score_row(segments: list[tuple[int, int]]) -> tuple[float, list[tuple[int, int]]]:
    """回傳 (分數, 通過寬度離群值過濾後的片段)。分數結合：片段數量接近 36、
    片段寬度變異係數小、片段間距變異係數小——三者都是黑鍵排列規律性的
    獨立面向，任何一個不規律（遮擋、雜訊、非鍵盤內容）都會拉低分數。
    """
    if len(segments) < MIN_SEGMENTS:
        return -1.0, segments
    widths = np.array([e - s for s, e in segments], dtype=np.float64)
    median_w = np.median(widths)
    kept = [(s, e) for (s, e), w in zip(segments, widths) if median_w * WIDTH_RATIO_LO <= w <= median_w * WIDTH_RATIO_HI]
    if len(kept) < MIN_SEGMENTS:
        return -1.0, kept

    kept_widths = np.array([e - s for s, e in kept], dtype=np.float64)
    cv_width = kept_widths.std() / kept_widths.mean()

    centers = np.array([(s + e) / 2.0 for s, e in kept])
    gaps = np.diff(centers)
    cv_gap = gaps.std() / gaps.mean() if len(gaps) > 1 else 1.0

    count_score = min(len(kept), EXPECTED_BLACK_KEYS) / EXPECTED_BLACK_KEYS
    score = count_score * max(0.0, 1.0 - cv_width) * max(0.0, 1.0 - min(cv_gap, 1.0))
    return float(score), kept


def _find_black_key_scan_row(gray: np.ndarray) -> tuple[int, list[tuple[int, int]], float]:
    """掃候選列找分數最高的「黑鍵橫列」，回傳 (y, 通過過濾的片段, 分數)。"""
    h = gray.shape[0]
    y_lo, y_hi = int(h * SCAN_Y_START_FRAC), int(h * SCAN_Y_END_FRAC)
    best_score, best_y, best_segments = -1.0, y_lo, []
    for y in range(y_lo, y_hi, SCAN_Y_STEP_PX):
        segments = _segments_at_row(gray, y)
        score, kept = _score_row(segments)
        if score > best_score:
            best_score, best_y, best_segments = score, y, kept
    return best_y, best_segments, best_score


def _edge_map(frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(gray, 60, 150)


def detect_keyboard_corners(frame_bgr: np.ndarray) -> dict:
    """主要入口：回傳
      corners_px: np.ndarray(4,2) | None（LT, RT, RB, LB，像素座標）
      confidence: float（0~1，越高越可信）
      error: str | None
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    scan_y, segments, score = _find_black_key_scan_row(gray)
    if score < 0:
        return {"corners_px": None, "confidence": 0.0, "error": "找不到足夠規律的黑鍵排列，無法定位鍵盤。"}

    centers = sorted((s + e) / 2.0 for s, e in segments)
    left_center, right_center = centers[0], centers[-1]
    scale = (right_center - left_center) / (_U_RIGHT_BLACK - _U_LEFT_BLACK)
    x_left = left_center - scale * _U_LEFT_BLACK
    x_right = left_center + scale * (1.0 - _U_LEFT_BLACK)

    confidence = float(np.clip(score, 0.0, 1.0))
    if confidence < MIN_CONFIDENCE:
        return {
            "corners_px": None, "confidence": confidence,
            "error": f"信心分數 {confidence:.2f} 低於門檻 {MIN_CONFIDENCE}（偵測到 {len(segments)} 個黑鍵片段，"
                     f"排列規律性不足，可能被遮擋或對比不夠），建議改用手動校正。",
        }

    x_lo, x_hi = max(0, int(round(x_left))), min(w, int(round(x_right)))
    if x_hi - x_lo < w * 0.1:
        return {"corners_px": None, "confidence": confidence, "error": "推算出的鍵盤左右範圍不合理（太窄），放棄自動偵測。"}

    edges = _edge_map(frame_bgr)
    row_sum = edges[:, x_lo:x_hi].sum(axis=1).astype(np.float64)
    y_bottom = int(np.argmax(row_sum))

    top_y0 = max(0, scan_y - TOP_SEARCH_MARGIN_PX)
    top_y1 = min(h, scan_y + TOP_SEARCH_DOWN_PX)
    y_top = top_y0 + int(np.argmax(row_sum[top_y0:top_y1]))

    if y_bottom - y_top < h * 0.05:
        return {"corners_px": None, "confidence": confidence, "error": "推算出的鍵盤上下範圍不合理（太窄），放棄自動偵測。"}

    corners_px = np.array(
        [[x_left, y_top], [x_right, y_top], [x_right, y_bottom], [x_left, y_bottom]], dtype=np.float64,
    )
    return {"corners_px": corners_px, "confidence": confidence, "error": None}


if __name__ == "__main__":
    import sys

    cap = cv2.VideoCapture(sys.argv[1])
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"讀不到影格：{sys.argv[1]}")
    result = detect_keyboard_corners(frame)
    if result["corners_px"] is not None:
        for label, (x, y) in zip(CORNER_LABELS, result["corners_px"]):
            print(f"  {label}: {x:.1f}, {y:.1f}")
    print(f"信心分數：{result['confidence']:.3f}")
    if result["error"]:
        print(f"錯誤：{result['error']}")
