"""驗證 `key_grid_refine.py` 的修正曲線，到底有沒有真的降低誤差。

驗證設計（避免自己騙自己）
----
`key_grid_refine.refine_calibration_for_frame` 本身已經對黑鍵做 k-fold
held-out 驗證（`cv_error`），但那終究是同一組黑鍵資料切出來的，這裡再加
一層**完全獨立、修正曲線從未看過**的驗證集：D/G/A 這三個左右都緊鄰黑鍵的
白鍵，用自動偵測到的黑鍵邊緣（不是中心，用邊緣夾出白鍵中心）當真值——
整套流程只用黑鍵「中心」資料去擬合修正曲線，白鍵驗證用的是黑鍵「邊緣」
算出來的另一組獨立數字，兩者不是同一份資料的不同切法，是真正獨立的
交叉檢查。

輸出：每筆錄音，分別列出「原始理論模型」vs「修正後模型」在這組獨立白鍵
驗證集上的誤差，直接看修正有沒有用。
"""

from __future__ import annotations

import json

import numpy as np

from key_grid_refine import FLANKED_WHITE_PC, _best_scan_match, refine_calibration_for_frame
from pianovam_finger_prototype import KEY_WIDTH_NORM, KEY_X_RATIO, apply_homography, compute_homography, corners_from_meta
from visualize_key_grid import find_first_usable_frame


def independent_white_key_errors(frame_bgr, corners_px, key_x_ratio_table: dict[int, float]) -> np.ndarray:
    """用黑鍵邊緣（不是中心，`_best_scan_match` 用的是「盡量比對、過濾離群值」
    不要求剛好 36 個的穩健版本）夾出 D/G/A 白鍵中心的獨立真值，算
    `key_x_ratio_table`（可以是原始模型或修正後模型）的誤差，單位是
    「個琴鍵寬」。
    """
    note_to_seg, scan_y = _best_scan_match(frame_bgr, corners_px)
    if not note_to_seg:
        return np.array([])

    canonical = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    H = compute_homography(corners_px, canonical)

    errors = []
    for white_note in range(21, 109):
        if white_note % 12 not in FLANKED_WHITE_PC:
            continue
        left_black, right_black = white_note - 1, white_note + 1
        if left_black not in note_to_seg or right_black not in note_to_seg:
            continue
        left_seg, right_seg = note_to_seg[left_black], note_to_seg[right_black]
        measured_cx = (left_seg[1] + right_seg[0]) / 2.0
        measured_u = apply_homography(H, np.array([[measured_cx, scan_y]]))[0][0]
        predicted_u = key_x_ratio_table[white_note]
        errors.append((measured_u - predicted_u) / KEY_WIDTH_NORM)
    return np.array(errors)


def main() -> None:
    with open("pianovam_sample/metadata.json", encoding="utf-8") as f:
        meta_all = json.load(f)

    records = [
        "2024-03-27_11-49-04", "2024-09-02_18-25-31",
        "2024-09-04_17-02-04", "2024-09-04_22-06-40",
    ]  # 改用穩健比對後，4 筆都能跑（原本只有 2 筆黑鍵偵測嚴格比對能成功）

    for record in records:
        entry = next(e for e in meta_all.values() if e.get("record_time") == record)
        corners_px = corners_from_meta(entry)
        video_path = f"pianovam_sample/Video/{record}.mp4"
        frame = find_first_usable_frame(video_path)

        print(f"=== {record} ===")
        result = refine_calibration_for_frame(frame, corners_px)
        if result["error"]:
            print(f"  修正失敗：{result['error']}\n")
            continue

        print(f"  偵測到黑鍵數：{result['n_black_keys_detected']}／36，可信白鍵邊界數："
              f"{result['n_white_boundaries_used']}／51")
        print(f"  修正曲線次數：{result['degree']}，合併資料 held-out 誤差：{result['cv_error']:.4f}（正規化座標，"
              f"約 {result['cv_error'] / (1/51):.3f} 個琴鍵寬）")

        old_errors = independent_white_key_errors(frame, corners_px, KEY_X_RATIO)
        new_errors = independent_white_key_errors(frame, corners_px, result["refined_key_x_ratio"])

        print(f"\n  獨立驗證（D/G/A 白鍵，從未參與修正曲線擬合，n={len(old_errors)}）：")
        print(f"    修正前：平均絕對誤差 {np.abs(old_errors).mean():.3f} 鍵寬，最大 {np.abs(old_errors).max():.3f} 鍵寬")
        print(f"    修正後：平均絕對誤差 {np.abs(new_errors).mean():.3f} 鍵寬，最大 {np.abs(new_errors).max():.3f} 鍵寬")
        improvement = (np.abs(old_errors).mean() - np.abs(new_errors).mean()) / np.abs(old_errors).mean() * 100
        print(f"    平均誤差改善：{improvement:+.1f}%")
        print()


if __name__ == "__main__":
    main()
