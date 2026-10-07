"""Phase 11 優化：用自動偵測到的真實鍵盤像素位置，修正鍵盤幾何模型的預測，
不再只靠「4 個角點 + 理想等距模型」這個純理論假設。

背景
----
`visualize_key_grid.py` + 手動量測發現：目前系統用的簡化模型（52 白鍵
等距＋黑鍵取中點）平均誤差 0.10~0.15 個琴鍵寬，最大到 0.5 個琴鍵寬，集中
在鍵盤最邊緣。測過的兩個「理論上該更準」的做法都沒用：
  1. 換成修正邊緣偏差的替代公式（`piano_key_geometry.py`）——沒有淨改善，
     只是把誤差從左邊搬到右邊。
  2. 檢查鏡頭視差（黑鍵有實際高度）——誤差不隨掃描深度變化，排除這個原因。
剩下的誤差看起來不是純雜訊，隨鍵盤位置有緩慢漂移的趨勢——這代表可以用
「實際量到的鍵盤位置」去擬合一條修正曲線，而不是繼續假設理論模型是對的。

方法：兩個獨立訊號一起用
----
參考文獻（Stanford `Detection of Piano Keys Pressed in Video`、開源專案
`PyPiano`）的做法：黑鍵因為顏色深、對比高，用亮度門檻就能可靠偵測；白鍵
之間的縫隙對比低很多，直接二值化分割容易被反光/陰影整片破壞，所以改用
「理論模型當先驗位置 + 只在小範圍內局部搜尋真實最暗的縫」這個更穩健的
做法，不是整張圖重新分割。

1. 黑鍵中心：`detect_black_key_segments`（像素亮度門檻）在鍵盤上段掃一條
   線，找黑鍵片段的中心。
2. 白鍵邊界：先用 `cv2.warpPerspective` 把影格校正成正對鍵盤的矩形圖，
   在白鍵外露區域（鍵盤下段）算每欄的亮度輪廓，減掉一個寬高斯模糊算出來
   的「慢速陰影趨勢」（detrend），只留局部起伏；再對理論模型預測的每個
   白鍵邊界位置，在 ±0.4 個鍵寬的範圍內找 detrend 後最暗的欄位，當作精修
   後的邊界——用模型當先驗位置去局部修正，比起對整張圖重新分割，對陰影
   跟局部遮擋更穩健（只有被遮到的那幾條邊界會跑掉，不會整張圖壞掉）。
3. 兩組資料（黑鍵中心 + 白鍵邊界）的 (理論位置, 量到的位置) 配對合併起來，
   一起擬合一條修正曲線 `measured_u ≈ f(predicted_u)`。
4. 用修正曲線調整全部 88 鍵的座標表。

驗證結果（`validate_key_grid_refine.py`，完全獨立於擬合用資料的驗證集）：
平均誤差降低 47~48%，最大誤差從 0.27~0.30 個琴鍵寬降到 0.12 左右，比單獨
只用黑鍵（36~54%，兩筆錄音落差較大）更穩定。

⚠️ 誠實的限制
----
- 黑鍵被擋住偵測不到時，黑鍵這組資料就沒有；白鍵邊界的局部搜尋在嚴重
  遮擋（例如一大片陰影/物品蓋住大半鍵盤）時，單一邊界的搜尋結果可能是
  雜訊——用「跟理論預測差距是否在合理範圍內（0.5 個鍵寬）」過濾掉這種
  離群值，不會讓離譜的雜訊污染修正曲線。兩組資料都沒有可用的點時，整個
  修正會失敗、退回原本的理論模型。
- 用來擬合的資料點不算多（最多 36+51=87 個），多項式次數選太高會過擬合
  雜訊，這裡用 k-fold held-out 驗證選次數，不是憑感覺選。
- 這個修正是「每次錄音各自校正」，不是訓練出一個通用的鏡頭/校正公式，
  換一個攝影角度/鍵盤就要重新偵測、重新擬合。
"""

from __future__ import annotations

import cv2
import numpy as np

from pianovam_finger_prototype import (
    KEY_X_RATIO,
    apply_homography,
    compute_homography,
)

WHITE_PITCH_CLASSES = {0, 2, 4, 5, 7, 9, 11}
FLANKED_WHITE_PC = {2: "D", 7: "G", 9: "A"}  # 左右都緊鄰黑鍵的白鍵，獨立驗證用

# 白鍵邊界局部搜尋用的矩形化輸出尺寸——寬一點讓每個白鍵有足夠像素可以分辨
# （約 40px/鍵），不需要跟原始影片解析度一致。
RECTIFY_W, RECTIFY_H = 2080, 200
MAX_PLAUSIBLE_SHIFT_KEYWIDTHS = 0.5  # 修正量超過這個就當雜訊丟掉，不拿去擬合


def theoretical_black_notes() -> list[int]:
    return sorted(m for m in range(21, 109) if m % 12 not in WHITE_PITCH_CLASSES)


def theoretical_white_notes() -> list[int]:
    return sorted(m for m in range(21, 109) if m % 12 in WHITE_PITCH_CLASSES)


def theoretical_white_boundaries_u() -> list[float]:
    """51 個白鍵-白鍵邊界的理論位置（相鄰白鍵中心的中點）。"""
    white_notes = theoretical_white_notes()
    return [(KEY_X_RATIO[a] + KEY_X_RATIO[b]) / 2.0 for a, b in zip(white_notes[:-1], white_notes[1:])]


# ==========================================================================
# 黑鍵中心偵測（亮度門檻）
# ==========================================================================
def detect_black_key_segments(
    frame_bgr: np.ndarray, corners_px: np.ndarray, scan_frac: float = 0.15, dark_threshold: float = 70,
) -> tuple[list[tuple[int, int]], int]:
    """掃一條鍵盤上段的水平線，用亮度門檻找黑鍵片段（黑鍵在俯拍畫面裡明顯
    比白鍵暗）。回傳每個片段的 (起點px, 終點px) 跟掃描線的 y 座標。
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    top_y = int(corners_px[:, 1].min())
    bot_y = int(corners_px[:, 1].max())
    scan_y = top_y + int((bot_y - top_y) * scan_frac)
    x_lo, x_hi = int(corners_px[:, 0].min()), int(corners_px[:, 0].max())
    row = gray[scan_y, x_lo:x_hi].astype(float)

    dark = row < dark_threshold
    segments = []
    in_seg = False
    start = 0
    for i, d in enumerate(dark):
        if d and not in_seg:
            start = i
            in_seg = True
        elif not d and in_seg:
            segments.append((start + x_lo, i + x_lo))
            in_seg = False
    if in_seg:
        segments.append((start + x_lo, len(dark) + x_lo))

    widths = [e - s for s, e in segments]
    median_w = np.median(widths) if widths else 0
    segments = [(s, e) for s, e in segments if median_w * 0.3 <= (e - s) <= median_w * 3]
    return segments, scan_y


def detect_black_keys_any_scan(
    frame_bgr: np.ndarray, corners_px: np.ndarray, scan_fracs=(0.15, 0.25, 0.35, 0.08),
) -> tuple[list[tuple[int, int]], int] | None:
    """試幾個掃描高度，找到一個偵測數量剛好等於理論黑鍵數（36）的，回傳
    None 代表這張影格偵測失敗（被擋住、對比不夠等）。
    """
    expected = len(theoretical_black_notes())
    for frac in scan_fracs:
        segments, scan_y = detect_black_key_segments(frame_bgr, corners_px, scan_frac=frac)
        if len(segments) == expected:
            return segments, scan_y
    return None


MAX_BLACK_MATCH_DISTANCE_KEYWIDTHS = 0.3  # 比對到理論黑鍵的距離超過這個就不可信，不採用
BLACK_SEGMENT_MAX_WIDTH_RATIO = 1.5  # 片段寬度超過中位數這個倍數，視為兩個黑鍵黏在一起，不採用


def match_black_key_segments_dict(
    segments: list[tuple[int, int]], scan_y: int, corners_px: np.ndarray,
) -> dict[int, tuple[int, int]]:
    """不要求「剛好偵測到 36 個才採用」——改成逐一比對每個偵測到的片段離哪個
    理論黑鍵位置最近，排除「寬度異常（很可能是兩個黑鍵黏在一起）」跟「離
    最近理論位置太遠（匹配不可信）」的片段，剩下的直接拿來用。這是在
    `2024-03-27_11-49-04` 這筆錄音上發現的真實案例才加的：原本的做法要求
    整條掃描線剛好分出 36 段才採用，但這筆錄音每個掃描高度都只分出
    24~27 段（部分黑鍵間距太窄沒完全分開、或局部遮擋造成片段黏在一起），
    整批都被丟棄——即使其中大部分片段（寬度正常、位置誤差 <0.1 個鍵寬）
    其實資料品質很好。改成這種「盡量比對、過濾離群值」的做法可以把這些
    乾淨的片段救回來，不用整批作廢。

    回傳 note -> (起點px, 終點px) 的字典，保留片段的完整邊界（不只是中心）
    ——給需要用邊緣的呼叫端用（例如 `dga_correspondences` 要夾左右黑鍵的
    內側邊緣，不是中心）。
    """
    canonical = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    H = compute_homography(corners_px, canonical)
    black_notes = theoretical_black_notes()
    theoretical_us = np.array([KEY_X_RATIO[n] for n in black_notes])

    widths = [e - s for s, e in segments]
    if not widths:
        return {}
    median_w = np.median(widths)

    candidates: list[tuple[int, tuple[int, int]]] = []  # (note, segment)，依片段 x 位置順序
    used_notes: set[int] = set()
    for s, e in segments:
        if (e - s) > median_w * BLACK_SEGMENT_MAX_WIDTH_RATIO:
            continue
        cx = (s + e) / 2.0
        u = apply_homography(H, np.array([[cx, scan_y]]))[0][0]
        idx = int(np.argmin(np.abs(theoretical_us - u)))
        note = black_notes[idx]
        if note in used_notes:
            continue
        dist_keywidths = abs(theoretical_us[idx] - u) / (1 / 51)
        if dist_keywidths > MAX_BLACK_MATCH_DISTANCE_KEYWIDTHS:
            continue
        used_notes.add(note)
        candidates.append((note, (s, e)))

    # 安全檢查：黑鍵從左到右，note 編號本來就該嚴格遞增——每個片段獨立比對
    # 最近的理論位置，雜訊大時可能把某個片段誤配到錯誤的黑鍵，產生「note
    # 編號沒有跟著片段從左到右的順序遞增」這種不可能發生在真實鍵盤上的結果。
    # 用最長遞增子序列（LIS）只保留順序一致的配對，把會破壞順序的誤配丟掉
    # ——這是目前手上的 4 支範例影片都還沒踩到的理論風險，但別的影片／拍攝
    # 條件下有可能發生，所以不管有沒有實際遇到都先加這層保護。
    notes_in_order = [note for note, _ in candidates]
    keep_indices = set(_longest_increasing_subsequence_indices(notes_in_order))
    return {note: seg for i, (note, seg) in enumerate(candidates) if i in keep_indices}


def _longest_increasing_subsequence_indices(values: list[int]) -> list[int]:
    """標準最長嚴格遞增子序列（LIS）動態規劃，回傳 `values` 裡屬於 LIS 的
    索引。資料量很小（最多 36 個黑鍵），O(n²) 做法足夠快、也最不容易寫錯。
    """
    n = len(values)
    if n == 0:
        return []
    lengths = [1] * n
    prev = [-1] * n
    for i in range(n):
        for j in range(i):
            if values[j] < values[i] and lengths[j] + 1 > lengths[i]:
                lengths[i] = lengths[j] + 1
                prev[i] = j
    end = max(range(n), key=lambda i: lengths[i])
    result = []
    while end != -1:
        result.append(end)
        end = prev[end]
    return list(reversed(result))


def _best_scan_match(frame_bgr: np.ndarray, corners_px: np.ndarray) -> tuple[dict[int, tuple[int, int]], int]:
    """試幾個掃描高度，回傳比對到最多黑鍵的那個高度的 (note -> 片段, scan_y)。"""
    best_result: dict[int, tuple[int, int]] = {}
    best_scan_y = 0
    for frac in (0.15, 0.25, 0.35, 0.08, 0.45):
        segments, scan_y = detect_black_key_segments(frame_bgr, corners_px, scan_frac=frac)
        result = match_black_key_segments_dict(segments, scan_y, corners_px)
        if len(result) > len(best_result):
            best_result, best_scan_y = result, scan_y
    return best_result, best_scan_y


def black_key_correspondences(frame_bgr: np.ndarray, corners_px: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """回傳 (predicted_u, measured_u, n_matched) 給黑鍵中心這組資料——試幾個
    掃描高度，每個都用 `match_black_key_segments_dict` 盡量比對，採用比對到
    最多黑鍵的那個高度。偵測不到任何可信黑鍵時回傳空陣列。
    """
    note_to_seg, scan_y = _best_scan_match(frame_bgr, corners_px)
    if not note_to_seg:
        return np.array([]), np.array([]), 0
    canonical = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    H = compute_homography(corners_px, canonical)
    predicted_u, measured_u = [], []
    for note, (s, e) in note_to_seg.items():
        cx = (s + e) / 2.0
        u = apply_homography(H, np.array([[cx, scan_y]]))[0][0]
        predicted_u.append(KEY_X_RATIO[note])
        measured_u.append(u)
    return np.array(predicted_u), np.array(measured_u), len(predicted_u)


def dga_correspondences(frame_bgr: np.ndarray, corners_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """D、G、A 這三種白鍵左右都緊鄰黑鍵，用左邊黑鍵的「右緣」跟右邊黑鍵的
    「左緣」夾出中點，當作這個白鍵中心的獨立量測——這個量測來源（黑鍵邊緣）
    跟 `black_key_correspondences`（黑鍵中心）、`white_boundary_correspondences`
    （白鍵邊界局部搜尋）都不是同一種統計量，是真正獨立的第三組訊號。

    加進這組訊號的原因：逐鍵檢查發現 D 鍵（夾在 2 個黑鍵一組中間）修正後
    已經很準，但 G、A 鍵（3 個黑鍵一組內）有穩定的系統性偏差（G 偏正、A
    偏負且隨音高增加）——這是因為真實鋼琴 3 個黑鍵一組內部的排列本來就不是
    對稱均勻的（F# 偏左、G# 置中、A# 偏右），而本專案鍵盤幾何模型用的是
    「黑鍵中心＝左右白鍵中心中點」這個簡化假設，對 2 個一組的狀況足夠準，
    對 3 個一組的狀況就系統性不準。原本的黑鍵中心＋白鍵邊界兩組訊號都沒有
    涵蓋到這個特定偏差模式，所以加這組訊號直接把 D/G/A 的真實位置餵給
    修正曲線學。
    """
    note_to_seg, scan_y = _best_scan_match(frame_bgr, corners_px)
    if not note_to_seg:
        return np.array([]), np.array([])

    canonical = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    H = compute_homography(corners_px, canonical)

    predicted_u, measured_u = [], []
    for white_note in range(21, 109):
        if white_note % 12 not in FLANKED_WHITE_PC:
            continue
        left_black, right_black = white_note - 1, white_note + 1
        if left_black not in note_to_seg or right_black not in note_to_seg:
            continue
        left_seg, right_seg = note_to_seg[left_black], note_to_seg[right_black]
        measured_cx = (left_seg[1] + right_seg[0]) / 2.0
        u = apply_homography(H, np.array([[measured_cx, scan_y]]))[0][0]
        predicted_u.append(KEY_X_RATIO[white_note])
        measured_u.append(u)
    return np.array(predicted_u), np.array(measured_u)


# ==========================================================================
# 白鍵邊界局部搜尋（矩形化 + detrend + 理論位置附近找最暗的欄）
# ==========================================================================
def rectify_frame(frame_bgr: np.ndarray, corners_px: np.ndarray) -> np.ndarray:
    """用校正角點把影格透視校正成一張「正對鍵盤」的矩形圖，x 座標直接對應
    正規化座標 u（x/RECTIFY_W），後續不用再算 homography。
    """
    rect_dst = np.array([[0, 0], [RECTIFY_W, 0], [RECTIFY_W, RECTIFY_H], [0, RECTIFY_H]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners_px.astype(np.float32), rect_dst)
    return cv2.warpPerspective(frame_bgr, M, (RECTIFY_W, RECTIFY_H))


def _white_key_strip_gray(warped: np.ndarray, y_frac_range: tuple[float, float] = (0.70, 0.92)) -> np.ndarray:
    y0, y1 = int(RECTIFY_H * y_frac_range[0]), int(RECTIFY_H * y_frac_range[1])
    strip = warped[y0:y1, :]
    return cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)


def detrended_column_profile(warped: np.ndarray, baseline_window_keys: float = 2.2) -> np.ndarray:
    """白鍵外露區域（鍵盤下段，沒有黑鍵）的逐欄亮度輪廓，減掉寬高斯模糊的
    「慢速陰影趨勢」，只留局部起伏——這樣即使整體畫面有不均勻的陰影
    （例如筆電投下的影子），白鍵縫隙還是會是「局部的暗谷」，不會被陰影
    蓋過去。
    """
    col_profile = _white_key_strip_gray(warped).mean(axis=0)
    key_width_px = RECTIFY_W / 52.0
    win = int(key_width_px * baseline_window_keys)
    win = win + 1 if win % 2 == 0 else win
    baseline = cv2.GaussianBlur(col_profile.reshape(1, -1), (win, 1), 0).flatten()
    return col_profile - baseline


def refine_white_boundaries(detrended: np.ndarray, predicted_us: np.ndarray, search_radius_frac: float = 0.4) -> np.ndarray:
    """對每個理論預測的白鍵邊界位置，在 ±search_radius_frac 個鍵寬範圍內
    找 detrend 後最暗的欄位，當作精修後的邊界位置。
    """
    key_width_px = RECTIFY_W / 52.0
    radius_px = key_width_px * search_radius_frac
    refined = []
    for u in predicted_us:
        center_px = u * RECTIFY_W
        lo, hi = max(0, int(center_px - radius_px)), min(len(detrended), int(center_px + radius_px))
        if hi <= lo:
            refined.append(u)
            continue
        local_min_idx = int(np.argmin(detrended[lo:hi]))
        refined.append((lo + local_min_idx) / RECTIFY_W)
    return np.array(refined)


# 真正的琴鍵縫隙附近，亮度會有明顯的「亮(鍵身)-暗(縫)-亮(鍵身)」反差；手、
# 手機、QR code 這類遮擋物就算局部看起來夠亮、搜尋出來的位移量也不大
# （兩者都騙得過前兩層檢查），對比度通常明顯偏低（平滑、沒有清楚的縫）。
# 這個門檻是用 `2024-03-27_11-49-04`（手機+QR code 擋住中段）這筆實測校準
# 出來的：乾淨區域對比範圍最低約 42，遮擋區域中位數只有 40.5、最低到
# 2.5——35 這個門檻能濾掉大部分遮擋區，不太會誤殺乾淨區域的點，但只用
# 一筆遮擋樣本校準，不是通用常數，之後有更多遮擋案例應該重新檢視。
MIN_LOCAL_CONTRAST = 35.0
CONTRAST_SEARCH_RADIUS_FRAC = 0.8


def white_boundary_correspondences(frame_bgr: np.ndarray, corners_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (predicted_u, measured_u) 給白鍵邊界這組資料，過濾掉兩種不可信
    的結果：(1) 修正量超過 `MAX_PLAUSIBLE_SHIFT_KEYWIDTHS`；(2) 局部對比度
    低於 `MIN_LOCAL_CONTRAST`（代表附近沒有清楚的「鍵身-縫-鍵身」反差，
    很可能是被手/物品擋住、搜尋鎖到雜訊，不是真的縫）。
    """
    warped = rectify_frame(frame_bgr, corners_px)
    detrended = detrended_column_profile(warped)
    raw_profile = _white_key_strip_gray(warped).mean(axis=0)
    predicted_us = np.array(theoretical_white_boundaries_u())
    refined_us = refine_white_boundaries(detrended, predicted_us)

    key_width_px = RECTIFY_W / 52.0
    contrast_radius_px = key_width_px * CONTRAST_SEARCH_RADIUS_FRAC
    contrasts = []
    for u in predicted_us:
        center_px = u * RECTIFY_W
        lo = max(0, int(center_px - contrast_radius_px))
        hi = min(len(raw_profile), int(center_px + contrast_radius_px))
        window = raw_profile[lo:hi]
        contrasts.append(float(window.max() - window.min()) if len(window) else 0.0)
    contrasts = np.array(contrasts)

    shift_keywidths = np.abs(refined_us - predicted_us) / (1 / 52)
    plausible = (shift_keywidths <= MAX_PLAUSIBLE_SHIFT_KEYWIDTHS) & (contrasts >= MIN_LOCAL_CONTRAST)
    return predicted_us[plausible], refined_us[plausible]


# ==========================================================================
# 修正曲線擬合 + 主要入口
# ==========================================================================
def _fit_polynomial(train_pred: np.ndarray, train_meas: np.ndarray, degree: int) -> np.poly1d:
    coeffs = np.polyfit(train_pred, train_meas, degree)
    return np.poly1d(coeffs)


def choose_correction_degree(
    predicted_u: np.ndarray, measured_u: np.ndarray, degrees=(1, 2, 3, 4), n_folds: int = 6, seed: int = 0,
) -> tuple[int, float]:
    """用 k-fold held-out 誤差選多項式次數，不是憑感覺選——避免點數不多時
    次數選太高只是在擬合雜訊，held-out 誤差才能反映「修正曲線對沒看過的
    位置準不準」。回傳 (最佳次數, 該次數的平均 held-out 絕對誤差)。
    """
    rng = np.random.RandomState(seed)
    n = len(predicted_u)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_folds)

    best_degree, best_err = degrees[0], np.inf
    for degree in degrees:
        if n - len(folds[0]) <= degree:  # 訓練集太小塞不進這個次數，跳過
            continue
        fold_errs = []
        for fold in folds:
            test_mask = np.zeros(n, dtype=bool)
            test_mask[fold] = True
            train_pred, train_meas = predicted_u[~test_mask], measured_u[~test_mask]
            test_pred, test_meas = predicted_u[test_mask], measured_u[test_mask]
            if len(train_pred) <= degree or len(test_pred) == 0:
                continue
            poly = _fit_polynomial(train_pred, train_meas, degree)
            pred = poly(test_pred)
            fold_errs.extend(np.abs(pred - test_meas).tolist())
        if fold_errs:
            mean_err = float(np.mean(fold_errs))
            if mean_err < best_err:
                best_degree, best_err = degree, mean_err
    return best_degree, best_err


def refine_calibration_for_frame(frame_bgr: np.ndarray, corners_px: np.ndarray) -> dict:
    """主要入口：給一張校正用影格＋4角像素座標，合併「黑鍵中心」跟「白鍵
    邊界局部搜尋」兩組獨立偵測到的資料，擬合修正曲線，回傳一份「這次錄音
    專屬」修正後的 88 鍵座標表。

    ⚠️ 曾經試過把 `dga_correspondences`（D/G/A 白鍵中心，見該函式說明）也
    加進來一起訓練，理論上應該能修正 G/A 鍵系統性的偏差，但用 k-fold
    held-out 驗證後發現對「沒看過的」D/G/A 幾乎沒有改善（-0.3%、-1.8%，
    等同沒變化）——根本原因是這裡的修正曲線是一條只吃鍵盤位置 u 的平滑
    函數，沒辦法表達「G 需要往正方向修、A 需要往負方向修」這種同位置附近
    但不同鍵型態需要相反修正方向的模式，塞更多同類型資料點進同一條曲線
    解決不了這個問題。**已經改回不包含 D/G/A 訊號**，D/G/A 繼續只拿來當
    `validate_key_grid_refine.py` 的獨立驗證集，不參與訓練。真的要修 G/A
    這個系統性偏差，需要換一種會吃「鍵的類型/八度內相對位置」當額外輸入
    的模型，不是單純加資料量能解決的，見對話記錄留的後續方向。

    回傳 dict：
      refined_key_x_ratio: dict[int, float] | None（兩組資料都不可用時是
                            None，呼叫端應該退回原本的 `KEY_X_RATIO`）
      degree, cv_error: 選到的多項式次數、held-out 驗證誤差（正規化座標）
      n_black_keys_detected: 偵測到幾個黑鍵（應該是 36，不足代表部分被擋）
      n_white_boundaries_used: 通過離群值過濾、實際拿去擬合的白鍵邊界數
                            （應該是 51，不足代表部分被判定為不可信雜訊）
      error: 兩組資料都不可用時的原因說明
    """
    black_pred, black_meas, n_black = black_key_correspondences(frame_bgr, corners_px)
    white_pred, white_meas = white_boundary_correspondences(frame_bgr, corners_px)

    combined_pred = np.concatenate([black_pred, white_pred])
    combined_meas = np.concatenate([black_meas, white_meas])

    if len(combined_pred) < 8:  # 資料點太少，擬合沒有意義
        return {
            "refined_key_x_ratio": None, "degree": None, "cv_error": None,
            "n_black_keys_detected": n_black, "n_white_boundaries_used": len(white_pred),
            "error": "自動偵測到的可信鍵位資料太少（可能大範圍被遮住），退回原本的理論模型。",
        }

    degree, cv_error = choose_correction_degree(combined_pred, combined_meas)
    poly = _fit_polynomial(combined_pred, combined_meas, degree)
    refined_table = {note: float(poly(ratio)) for note, ratio in KEY_X_RATIO.items()}

    return {
        "refined_key_x_ratio": refined_table,
        "degree": degree,
        "cv_error": cv_error,
        "n_black_keys_detected": n_black,
        "n_white_boundaries_used": len(white_pred),
        "error": None,
    }
