"""Phase 9：把 `pipeline.py` 包成一個網頁介面，使用者上傳影片＋MIDI 檔、
點四下標鍵盤角、按分析，拿到報告。

⚠️ 這支腳本裡的滑鼠點擊互動（鍵盤校正那步）沒辦法在這次開發過程自動測試
——`gr.Image.select()` 事件需要真人在瀏覽器裡實際點擊，這裡只能保證：
  1. 程式碼邏輯正確（座標累積、繪圖、傳給 `pipeline.analyze` 的參數對得上）。
  2. `pipeline.analyze` 本身已經用真實影片＋MIDI 檔驗證過完整跑得通
     （見 `pianovam_video_2024-09-04_17-02-04` 那組測試，直接呼叫
     `pipeline.py` 的 CLI 版本得到合理結果）。
  3. 這個 Gradio app 啟動不會崩潰（用 `--smoke-test` 模式驗證，見檔尾）。
真正的點擊校正流程，需要使用者自己在瀏覽器裡操作一次才能確認好不好用。

用法
----
  python app.py                  # 啟動網頁介面（http://127.0.0.1:7860）
  python app.py --smoke-test     # 只確認 app 建得起來、啟動得了，不留著跑
"""

from __future__ import annotations

import os
import tempfile

import cv2
import gradio as gr
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # 伺服器端畫圖，不開互動視窗，Phase B5 的 arousal 曲線圖用
import matplotlib.pyplot as plt  # noqa: E402（要先設定好 backend 再 import pyplot）

# matplotlib 預設字型（DejaVu Sans）沒有中文字形，圖上的中文標籤會整個不見
# （實測：字顯示成空白，不是報錯，很容易沒注意到）。這台機器上有「微軟正黑體」
# （Windows 內建），用它當第一優先；留 Noto Sans TC／DejaVu Sans 當退路，換到
# 沒有微軟正黑體的機器時至少還有別的字型可用，不會整個排版爆掉。
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans TC", "Heiti TC", "Arial Unicode MS", "DejaVu Sans"]  # Heiti TC／Arial Unicode MS 是 Mac 內建
plt.rcParams["axes.unicode_minus"] = False  # 中文字型常常沒有負號字形，這裡圖的 y 軸有負值

from emotion_cue_profiles import EMOTION_LABELS_ZH
from fingering_sound_link import link_fingering_to_sound
from key_grid_refine import black_key_correspondences, refine_calibration_for_frame, theoretical_black_notes
from keyboard_auto_detect import detect_keyboard_corners
from pianovam_finger_prototype import corners_from_meta
from pig_pipeline import HAND_SIZE_FACTORS
from advice_cards import build_advice_cards
from pipeline import analyze
from theme import APP_CSS, APP_THEME
from visualize_key_grid import draw_key_grid_overlay

TARGET_EMOTION_CHOICES = ("不指定",) + EMOTION_LABELS_ZH  # Phase B5：③ 分析設定頁下拉選單用

CORNER_LABELS = ["LT", "RT", "RB", "LB"]
# 畫在影格上的提示文字——用中文方位比英文縮寫（LT/RT...）直覺，跟上面的
# 操作說明文字（"左上→右上→右下→左下"）保持一致用詞，減少使用者對照時的困惑。
CORNER_DISPLAY_LABELS = ["左上", "右上", "右下", "左下"]

# PianoPlayer 對手掌大小的定義：hf=1.0（L 尺寸）對應「拇指到小指張開最大
# 距離」21cm（見 hand_span_estimator.py 開頭說明）。用這個換算把 XXS~XXL
# 標籤轉成「大約幾公分」，使用者才知道自己該選哪個，不用死記抽象代號。
HF_TO_CM = 21.0


def hand_size_dropdown_choices() -> list[tuple[str, str]]:
    choices = [("auto（讓系統從影片自動估計手掌大小，新手建議選這個）", "auto")]
    for label in sorted(HAND_SIZE_FACTORS, key=HAND_SIZE_FACTORS.get):
        cm = HAND_SIZE_FACTORS[label] * HF_TO_CM
        choices.append((f"{label}（手掌跨度，拇指到小指張開約 {cm:.0f} cm）", label))
    return choices


def hand_size_radio_choices() -> list[tuple[str, str]]:
    """步驟 3 卡片按鈕版的手掌大小選項，兩行文字（卡片標題＋小字說明）。
    只是另一種顯示文字，`value`（`auto`／`XXS`…）跟 `hand_size_dropdown_choices()`
    完全一樣，`learning_app.py` 還在用的下拉選單版本不受影響。"""
    choices = [("自動估計\n推薦", "auto")]
    for label in sorted(HAND_SIZE_FACTORS, key=HAND_SIZE_FACTORS.get):
        cm = HAND_SIZE_FACTORS[label] * HF_TO_CM
        choices.append((f"{label}\n約 {cm:.0f} cm", label))
    return choices


HAND_SIZE_CHOICES = hand_size_dropdown_choices()
HAND_SIZE_RADIO_CHOICES = hand_size_radio_choices()


def nearest_hand_size_label(hf: float) -> str:
    """給自動估計出來的 hf，找 `HAND_SIZE_FACTORS` 裡最接近的固定尺寸標籤
    （XXS~XXL），方便使用者下次直接選這個尺寸，不用每次都等自動估計。
    """
    return min(HAND_SIZE_FACTORS, key=lambda label: abs(HAND_SIZE_FACTORS[label] - hf))


BLACK_FRAME_BRIGHTNESS = 15.0  # 平均像素值低於這個門檻視為「黑畫面」，略過
BLACK_FRAME_MAX_SCAN_SECONDS = 5.0  # 最多往後找 5 秒，避免黑畫面異常長時卡住


def get_video_duration(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return (frame_count / fps) if fps > 0 else 0.0


def find_first_usable_frame(video_path: str) -> tuple[np.ndarray | None, float]:
    """有些錄影一開始會有幾格全黑（例如鏡頭/錄影軟體啟動延遲），使用者在
    那種畫面上根本點不到鍵盤四個角。這裡自動往後找第一個「不是黑畫面」的
    影格來當校正用的畫面，而不是死板地用第 0 格——這是使用者實際測試時
    發現的問題（`2024-09-04_22-06-40.mp4` 前 3 格平均亮度是 0.0，第 4 格
    才正常）。只在影片開頭掃一小段（預設 5 秒），不是整部影片，避免黑畫面
    異常長時掃太久；真的全黑就退回第 0 格，讓使用者改用下面的時間滑桿手動找。
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    max_frames = max(1, int(BLACK_FRAME_MAX_SCAN_SECONDS * fps))
    first_frame = None
    for idx in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if first_frame is None:
            first_frame = frame
        if frame.mean() > BLACK_FRAME_BRIGHTNESS:
            cap.release()
            return frame, idx / fps
    cap.release()
    return first_frame, 0.0


def auto_detect_initial_points(frame_bgr: np.ndarray) -> tuple[list[tuple[float, float]], str, bool]:
    """研究方向 3（鍵盤自動偵測，`keyboard_auto_detect.py`）接進網頁介面：
    影片載入／換校正畫面時自動跑一次，信心夠的話直接把 4 個角當起始猜測
    畫出來，使用者不用每次都從零點——這是「自動偵測＋手動微調」的折中
    方案，不是全自動取代手動：信心不足時老實回報、退回空白讓使用者從頭
    手動點，不勉強給一個可能錯的猜測（跟 `keyboard_auto_detect.py` 本身
    「偵測失敗就回傳 None」的設計一致）。

    回傳 (起始角點列表，可能是空的；技術說明文字，收進摺疊區；是否偵測成功)。
    `ok` 是 2026-12-17 新增的第 3 個回傳值，只是把本來就算好的「有沒有偵測到」
    多傳一份給介面挑選要顯示綠色還是黃色提示條用，偵測邏輯本身一行沒改。
    """
    result = detect_keyboard_corners(frame_bgr)
    if result["corners_px"] is None:
        return [], f"ℹ️ 自動偵測鍵盤角點信心不足（{result['error']}），請依序手動點擊四個角。", False
    points = [(float(x), float(y)) for x, y in result["corners_px"]]
    return points, (
        f"✨ 已自動偵測鍵盤四角（信心 {result['confidence']:.2f}）。角點標錯的話，"
        "直接在畫面上點一下正確位置，系統會把離你點擊處最近的那個角移過去——"
        "不用全部重點；要整個重來請按「重新標記」。"
    ), True


def render_detect_banner(ok: bool) -> str:
    """步驟 2 最上方的狀態提示條。只讀 `auto_detect_initial_points()` 已經算好的
    `ok`，純顯示，不重新判斷偵測成不成功。"""
    if ok:
        return notice_html(
            "success", "系統已經自動找到鍵盤了",
            "你只要確認綠框有對準琴鍵，對的話直接按「下一步」。",
        )
    return notice_html(
        "warning", "這次沒能自動找到鍵盤",
        "請在畫面上依序點鍵盤的四個角：左上 → 右上 → 右下 → 左下",
    )


# 畫面上 2×2 角點狀態格子的排列順序（照空間位置：左上、右上、左下、右下），
# 跟點擊順序 `CORNER_DISPLAY_LABELS`（左上→右上→右下→左下）不一樣，只是
# 排版用，不影響點擊邏輯。
CORNER_GRID_ORDER = ["左上", "右上", "左下", "右下"]


def render_corner_card(points: list) -> str:
    """步驟 2 右上角「看一下這三件事」／「已點 n/4 個角」狀態卡，純顯示，
    只讀 `len(points)`，不影響角點本身的計算或儲存。"""
    n = len(points)
    if n >= 4:
        items = "".join(
            f"<li>{t}</li>" for t in (
                "綠框有框住一整排 88 鍵", "四個紅點落在鍵盤的四個角上", "下面預覽的格線有對齊琴鍵",
            )
        )
        return (
            '<div><div class="corner-card-title">看一下這三件事</div>'
            f'<ol class="corner-check-list">{items}</ol></div>'
        )
    cells = []
    for label in CORNER_GRID_ORDER:
        idx = CORNER_DISPLAY_LABELS.index(label)
        if idx < n:
            cells.append(f'<div class="corner-cell corner-done">✓ {label}</div>')
        elif idx == n:
            cells.append(f'<div class="corner-cell corner-next">● {label}（下一個）</div>')
        else:
            cells.append(f'<div class="corner-cell corner-todo">○ {label}</div>')
    return (
        f'<div><div class="corner-card-title">已點 {n} / 4 個角</div>'
        f'<div class="corner-grid">{"".join(cells)}</div>'
        '<div class="corner-hint">點完第 4 個角，系統會自動找清楚的畫面並顯示下面的預覽</div></div>'
    )


def _step2_corner_updates(points: list):
    """角點變動後，右上角狀態卡／重新標記按鈕文字／下一步能不能按，三件事
    都只看 `len(points)`，合成一支函式一次更新，不要在四個觸發點各寫一份。"""
    n = len(points)
    return (
        render_corner_card(points),
        gr.update(value="全部重點四個角" if n >= 4 else "清掉重點"),
        gr.update(interactive=n >= 4),
    )


TOTAL_WHITE_BOUNDARIES = 51  # 跟 `describe_key_grid_refine()` 原本寫死的 51 一致，拉成常數給兩處共用


def render_detect_quality_card(detect_quality: dict | None) -> str:
    """步驟 2「偵測得好不好」卡片，純顯示，讀 `preview_key_grid()` 已經算好、
    多回傳的 `detect_quality`，不重新計算任何偵測數字。"""
    if not detect_quality:
        return ""
    if not detect_quality.get("refined"):
        return (
            '<div><div class="quality-title">偵測得好不好</div>'
            '<div class="quality-fallback">使用理論鍵位模型（未修正）</div></div>'
        )
    nb, nb_total = detect_quality["n_black_detected"], detect_quality["n_black_total"]
    nw, nw_total = detect_quality["n_white_detected"], detect_quality["n_white_total"]

    def bar(n, total):
        pct = 0 if total <= 0 else max(0, min(100, round(n / total * 100)))
        return f'<div class="quality-bar-track"><div class="quality-bar-fill" style="width:{pct}%"></div></div>'

    return (
        '<div><div class="quality-title">偵測得好不好</div>'
        f'<div class="quality-row"><span>黑鍵</span><b>{nb} / {nb_total}</b></div>{bar(nb, nb_total)}'
        f'<div class="quality-row"><span>白鍵邊界</span><b>{nw} / {nw_total}</b></div>{bar(nw, nw_total)}'
        '<div class="quality-hint">少幾個沒關係，通常是被手或樂譜擋住了</div></div>'
    )


KEY_GRID_VIEW_CHOICES = ["白鍵中心", "白鍵邊界", "黑鍵中心"]
KEY_GRID_SHORT_LEGEND = {
    "白鍵中心": "● 綠線＝白鍵中心　黃色粗線＝每個 C 鍵的中心",
    "白鍵邊界": "● 藍線＝白鍵邊界　黃色粗線＝每個 C 鍵的中心",
    "黑鍵中心": "● 橘線＝黑鍵中心　黃色粗線＝每個 C 鍵的中心",
}


def _select_key_grid_view(images: dict | None, choice: str):
    """切分預覽的 Radio 切換：純粹換圖＋圖例文字，不重新計算，三張圖已經在
    `images`（`key_grid_images_state`）裡存好了。"""
    images = images or {}
    return images.get(choice), KEY_GRID_SHORT_LEGEND.get(choice, "")


def _step2_results_view(images: dict | None, detect_quality: dict | None, radio_choice: str):
    """切分預覽／偵測品質卡的內容，純顯示邏輯，`images`／`detect_quality` 都是
    `preview_key_grid()` 已經算好的結果。顯示／隱藏哪個區塊另外交給
    `_step2_results_visibility`（拆成兩支函式／兩個 `.then()` 步驟，純粹是
    實測發現兩個 `gr.Group` 的顯示切換擠在同一次回傳裡，有時其中一個不會
    生效，拆開各自獨立觸發比較穩）。"""
    view_img, legend = _select_key_grid_view(images, radio_choice)
    has_images = bool(images)
    return (
        gr.update(value=view_img),
        legend,
        render_detect_quality_card(detect_quality) if has_images else "",
    )


def _step2_results_visibility(images: dict | None):
    has_images = bool(images)
    return gr.update(visible=has_images), gr.update(visible=not has_images)


def load_frame_at(video_path: str | None, seconds: float):
    if not video_path:
        return None, None, [], notice_html("warning", "這次沒能自動找到鍵盤", "請上傳影片。")
    frame = extract_frame_at(video_path, seconds)
    if frame is None:
        return None, None, [], render_detect_banner(False)
    points, _tech_note, ok = auto_detect_initial_points(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    display = draw_points(frame, points) if points else frame
    return display, frame, points, render_detect_banner(ok)


def load_first_frame(video_path: str | None):
    if not video_path:
        return None, None, [], gr.update(maximum=0, value=0), notice_html("warning", "這次沒能自動找到鍵盤", "請上傳影片。")
    frame, t = find_first_usable_frame(video_path)
    if frame is None:
        return None, None, [], gr.update(maximum=0, value=0), render_detect_banner(False)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    points, _tech_note, ok = auto_detect_initial_points(frame)
    display = draw_points(rgb, points) if points else rgb
    duration = get_video_duration(video_path)
    return display, rgb, points, gr.update(maximum=max(duration, t), value=t), render_detect_banner(ok)


def on_image_click(raw_image: np.ndarray, points: list, evt: gr.SelectData):
    """`raw_image` 是 `raw_image_state` 存的乾淨原始影格，不是畫面上目前顯示、
    已經畫過點的 `calib_image`——每次點擊都要在乾淨影格上重畫全部的點，不能
    疊加在上一次畫過的圖上，否則 `reset_points` 清空點列表後，舊的圓點還是
    會留在畫面上（因為畫面顯示的圖本身已經被畫過、回不去乾淨版本）。

    已經有 4 個角時（不管是自動偵測填好的，還是手動點完的），點擊不再是
    「加第 5 個點」，而是「把離點擊處最近的那個角移過去」——這是
    `auto_detect_initial_points` 填好初始猜測後，使用者微調單一角點用的
    互動方式（沒有做拖曳，用「點擊=重新定位最近的角」這個更簡單的手法
    達到類似效果）。
    """
    if raw_image is None:
        return raw_image, points
    click = (float(evt.index[0]), float(evt.index[1]))
    if len(points) >= 4:
        nearest_idx = min(range(4), key=lambda i: (points[i][0] - click[0]) ** 2 + (points[i][1] - click[1]) ** 2)
        points = list(points)
        points[nearest_idx] = click
        return draw_points(raw_image, points), points
    points = points + [click]
    return draw_points(raw_image, points), points


def draw_points(image: np.ndarray, points: list) -> np.ndarray:
    canvas = image.copy()
    for i, (x, y) in enumerate(points):
        cv2.circle(canvas, (int(x), int(y)), 8, (255, 0, 0), -1)
        label = CORNER_DISPLAY_LABELS[i] if i < len(CORNER_DISPLAY_LABELS) else "?"
        cv2.putText(canvas, label, (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    if len(points) >= 2:
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=len(points) == 4, color=(0, 200, 0), thickness=2)
    return canvas


def reset_points(raw_image: np.ndarray | None):
    return raw_image, [], render_detect_banner(False)


CLEAR_FRAME_SCAN_SECONDS = 10.0
CLEAR_FRAME_SCAN_STEP = 0.5


def find_clearest_calibration_frame(video_path: str, corners_px: np.ndarray):
    """有些影片一開始使用者還在擺放手機/樂譜，會大面積擋住鍵盤——這種「畫面
    不是黑的，但鍵盤被擋住」的情況，原本的黑畫面偵測抓不到。這裡固定住使用者
    已經點好的角點座標（假設攝影機是固定機位，整段影片鍵盤在畫面裡的位置
    不會變——這本來就是校正角點只點一次就要撐全片的前提，不是新加的限制），
    在影片開頭掃過幾個時間點，用「這個時間點偵測到幾個黑鍵」當作畫面清不清楚
    的客觀分數（滿分 36），自動挑分數最高的時間點。

    回傳 (最佳時間點秒數, 該畫面 RGB 影格, 偵測到的黑鍵數, 理論黑鍵數)；
    影片讀不到畫面時回傳 (0.0, None, 0, 36)。
    """
    expected = len(theoretical_black_notes())
    best_t, best_frame, best_score = 0.0, None, -1
    t = 0.0
    while t <= CLEAR_FRAME_SCAN_SECONDS:
        frame_rgb = extract_frame_at(video_path, t)
        if frame_rgb is not None:
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            # 用「盡量比對、過濾離群值」的黑鍵比對數當分數，不要求剛好 36 個
            # 才算數——嚴重遮擋的影片可能每個時間點都湊不滿 36 個，但分數還是
            # 能分出「哪個時間點比較清楚」，不會每個候選都卡在同一個下限。
            _, _, score = black_key_correspondences(frame_bgr, corners_px)
            if score > best_score:
                best_t, best_frame, best_score = t, frame_rgb, score
            if score >= expected:
                break
        t += CLEAR_FRAME_SCAN_STEP
    return best_t, best_frame, max(best_score, 0), expected


def auto_calibrate_and_preview(video_path, points: list, auto_refine_keyboard: bool):
    """點完第 4 個角之後自動觸發：先掃描開頭幾秒找一個鍵盤沒被擋住的畫面，
    再直接接著跑鍵盤切分預覽——合成一支函式一起做，而不是兩個獨立的 Gradio
    事件前後觸發，是為了讓兩步驟共用同一則狀態訊息，不會發生「找到清楚畫面」
    的訊息被後面預覽結果的訊息直接覆蓋掉、使用者看不到掃描結果的問題。

    手動按鈕（🔎 自動找更清楚的畫面）也呼叫這支，行為跟自動觸發一致。
    """
    no_change = gr.update()
    if video_path is None:
        return no_change, no_change, no_change, None, None, "請先上傳影片。"
    if len(points) != 4:
        return (
            no_change, no_change, no_change, None, None,
            f"鍵盤校正還沒點完（目前 {len(points)}/4 個角，順序 左上→右上→右下→左下），"
            "點完第 4 個角之後會自動掃描、自動預覽，不用再按按鈕。",
        )

    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}
    corners_px = corners_from_meta(calibration)
    best_t, best_frame, best_score, expected = find_clearest_calibration_frame(video_path, corners_px)
    if best_frame is None:
        return no_change, no_change, no_change, None, None, "掃描失敗，讀不到這支影片的畫面。"

    calib_display = draw_points(best_frame, points)
    scan_note = (
        f"🔎 已自動掃描開頭 {CLEAR_FRAME_SCAN_SECONDS:.0f} 秒內的畫面，跳到 **{best_t:.1f} 秒**"
        f"（偵測到 {best_score}/{expected} 個黑鍵，分數越高代表鍵盤被擋住的程度越低；"
        "四個角點座標維持不變，角點本身沒點準的話要用「重新標記」清掉重點）。\n\n"
    )

    images, detect_quality, preview_status = preview_key_grid(video_path, best_frame, points, auto_refine_keyboard)

    return (
        calib_display, best_frame, gr.update(value=best_t),
        images, detect_quality, scan_note + preview_status,
    )


KEY_GRID_LEGEND = (
    "**圖例**🟢 綠線＝白鍵中心　🟠 橘線＝黑鍵中心　🔵 青線＝白鍵邊界"
    "（只有 E-F、B-C 這種中間沒有黑鍵夾著的縫才會畫出來，其餘白鍵之間的縫"
    "剛好跟旁邊的黑鍵中心是同一個位置，由橘線代表，不重複畫）　"
    "🟡 黃線（粗）＝每個 C 鍵的中心　🟣 洋紅＝你剛剛點的校正四角\n\n"
    "分三張圖是為了方便你一次只檢查一種線準不準，不被其他顏色干擾判斷。"
)


def preview_key_grid(video_path, raw_image: np.ndarray | None, points: list, auto_refine_keyboard: bool):
    """鍵盤校正完之後，不用等整支影片跑完手部追蹤＋模型推論，就能先看一眼
    這次校正算出來的鍵位格線準不準——分成綠/青/橘三張單色圖，跟
    `visualize_key_grid.py` 疊圖驗證工具用的是同一套畫法，只是這裡直接整合
    進網頁介面，不用另外跑腳本。
    """
    if video_path is None or raw_image is None:
        return None, None, "請先上傳影片、完成鍵盤校正。"
    if len(points) != 4:
        return None, None, f"鍵盤校正還沒點完（目前 {len(points)}/4 個角）。"

    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}
    corners_px = corners_from_meta(calibration)
    frame_bgr = cv2.cvtColor(raw_image, cv2.COLOR_RGB2BGR)
    n_black_total = len(theoretical_black_notes())

    key_x_ratio = None
    if auto_refine_keyboard:
        result = refine_calibration_for_frame(frame_bgr, corners_px)
        if result.get("error"):
            status = f"⚠️ 自動修正失敗，以下是未修正的理論模型（原因：{result['error']}）"
            detect_quality = {"refined": False, "error": result["error"]}
        else:
            key_x_ratio = result["refined_key_x_ratio"]
            status = (f"✅ 偵測到 {result['n_black_keys_detected']}/{n_black_total} 個黑鍵、"
                       f"{result['n_white_boundaries_used']}/{TOTAL_WHITE_BOUNDARIES} 個可信白鍵邊界，"
                       "下面是修正後的鍵位格線。")
            detect_quality = {
                "refined": True, "error": None,
                "n_black_detected": result["n_black_keys_detected"], "n_black_total": n_black_total,
                "n_white_detected": result["n_white_boundaries_used"], "n_white_total": TOTAL_WHITE_BOUNDARIES,
            }
    else:
        status = "目前「自動修正鍵盤切分誤差」沒有開啟，以下是未修正的理論模型。"
        detect_quality = {"refined": False, "error": None}

    def render(elements):
        img = draw_key_grid_overlay(frame_bgr, corners_px, key_x_ratio=key_x_ratio, elements=elements)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    images = {
        "白鍵中心": render({"white_centers", "c_markers", "corners"}),
        "白鍵邊界": render({"boundaries", "c_markers", "corners"}),
        "黑鍵中心": render({"black_centers", "c_markers", "corners"}),
    }

    return images, detect_quality, f"{status}\n\n{KEY_GRID_LEGEND}"


def extract_frame_at(video_path: str, seconds: float) -> np.ndarray | None:
    """從影片擷取某個時間點的畫面，用來在表格旁邊直接秀出「那一刻」的樣子，
    使用者不用自己在影片裡慢慢找。cv2 的毫秒定位在某些編碼下只會跳到最近的
    關鍵影格，差個零點幾秒——這裡只是給使用者一個可以辨認的參考畫面，不是
    逐格比對用，誤差可以接受。
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, seconds) * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


_NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_name(n: int) -> str:
    """MIDI 音高數字轉音名，例如 60→C4、62→D4、72→C5。只是給使用者看的顯示
    格式轉換，跟任何分數計算無關。"""
    n = int(n)
    return f"{_NOTE_NAMES_SHARP[n % 12]}{n // 12 - 1}"


def _format_timestamp(onset: float) -> str:
    return f"{int(onset // 60)}:{onset % 60:05.2f}"


def _parse_timestamp(ts: str) -> float:
    """`_format_timestamp()` 的反函式——`advice_cards.classify()` 回傳的
    `card["time"]` 是正規表達式直接從 `sound_metrics.py` 的句子裡擷取出來的
    字串（跟 `_format_timestamp()` 同一種「M:SS.ss」格式，sound_metrics.py
    本來就是用同一個公式格式化），不是秒數——`render_advice_cards()` 要給
    「跳到時間點」按鈕一個真的能拿去 `extract_frame_at()`／影片
    `playback_position` 用的秒數，所以要轉回來，不能直接拿字串當數字用。"""
    minutes, seconds = ts.split(":")
    return int(minutes) * 60 + float(seconds)


def jump_to_row(video_path, row) -> tuple:
    """點一下清單/表格裡的某一列，就讓預覽影片跳到那個時間點、截一張那一刻
    的畫面——`on_divergent_row_select`（表格用，依賴 `gr.SelectData`）和
    「先練這幾個地方」的 `gr.Radio`（不依賴 `gr.SelectData`，只是一個普通的
    選取事件）共用這支函式，兩邊的互動效果才會一致。
    """
    onset = float(row["onset"])
    frame = extract_frame_at(video_path, onset)
    timestamp = _format_timestamp(onset)
    caption = (
        f"**{timestamp}・{row['hand']}手・{midi_to_name(row['midi_note'])}**\n\n"
        f"你用 {int(row['real_finger'])} 指，AI 建議 {int(row['model_finger'])} 指。"
    )
    return gr.update(value=video_path, playback_position=onset), frame, caption


def on_divergent_row_select(video_path, raw_df: pd.DataFrame, evt: gr.SelectData):
    """使用者點「最偏離的音符」表格裡的某一列時，不要只留一個文字時間戳
    讓他自己去影片裡找——直接把那一刻的畫面截出來，並讓下面的預覽影片跳到
    那個時間點播放，點了就看得到，不用自己慢慢滑。
    """
    no_change = gr.update()
    if video_path is None or raw_df is None or len(raw_df) == 0:
        return no_change, None, "先點一下表格裡的某一列，就會顯示那一刻的畫面。"

    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if row_idx is None or row_idx >= len(raw_df):
        return no_change, None, ""

    return jump_to_row(video_path, raw_df.iloc[row_idx])


# `validate_audio_midi_align.py` 在 4 筆錄音、124 組搜尋範圍內的人為位移
# 測試裡，正確對齊的信心分數全部 ≥10.0；8 組故意超出搜尋範圍（必定對不準）
# 的測試，信心分數全部 ≤3.6——兩群之間有乾淨的空隔。原本這裡寫的門檻是
# 隨手選的 3，剛好落在失敗案例的分數範圍內，等於有些錯誤結果不會被標示
# 低信心；改成 8，在兩群之間留出安全margin。樣本只有 4 筆錄音，這個門檻
# 之後有更多錄音可以驗證時應該重新檢視，不是絕對正確的數字。
AUDIO_ALIGN_LOW_CONFIDENCE_THRESHOLD = 8.0


def describe_audio_align(audio_align: dict) -> str:
    """把 `pipeline.analyze()` 回傳的 `audio_align` 診斷資訊換成一般使用者
    看得懂的說明——保留信心分數等技術數字，但補一句白話解釋，跟其他結果
    區塊（手掌大小、省力分數）的呈現原則一致。

    2026-12-17 改版：回傳內容不再帶 `#### 標題`／emoji（結論移到外層
    `gr.Accordion` 的標題，見 `_audio_align_label()`），也不再用巢狀
    `<details>`（外層已經是一個摺疊區，不需要疊兩層）。低信心的警告改由
    呼叫端（`run_analysis`）另外放到總結卡下方，不藏在這裡。
    """
    if audio_align.get("error"):
        return (
            f"⚠️ 沒能自動對齊（原因：{audio_align['error']}），這次分析是用「假設影片跟 MIDI "
            f"本來就同步」算出來的。如果你的影片跟 MIDI 沒有剪到同一個起始點，以下結果可能不準——"
            f"建議重新剪輯對齊，或確認影片真的錄到聲音後再試一次。"
        )
    offset = audio_align["offset_seconds"]
    confidence = audio_align["confidence"]
    if abs(offset) < 0.05:
        offset_sentence = "幾乎完全同步（時間差小於 0.05 秒）"
    else:
        direction = "MIDI 比影片晚開始" if offset > 0 else "MIDI 比影片早開始"
        offset_sentence = f"{direction}，差了 {abs(offset):.2f} 秒，已經自動校正"
    return (
        f"系統比對了影片的聲音跟 MIDI 的音符時間：{offset_sentence}。\n\n"
        f"信心分數 {confidence:.1f}（相對比較用，不是絕對門檻）：分數是「對齊結果比其他候選時間點"
        f"明顯多少」的統計量，數字越大代表這次對齊越明確可信，沒有固定的「及格分數」，只能跟"
        f"同一份分析裡的其他次結果比較。"
    )


def _audio_align_label(audio_align: dict) -> str:
    if audio_align.get("error"):
        return "影片與 MIDI 時間對齊 — 沒能自動對齊，假設兩者已經同步"
    offset = audio_align["offset_seconds"]
    if abs(offset) < 0.05:
        return "影片與 MIDI 時間對齊 — 幾乎完全同步（差 < 0.05 秒）"
    return f"影片與 MIDI 時間對齊 — 已自動校正 {abs(offset):.2f} 秒的時間差"


def describe_key_grid_refine(key_grid_refine: dict) -> str:
    """把 `pipeline.analyze()` 回傳的 `key_grid_refine` 診斷資訊換成一般
    使用者看得懂的說明。驗證數字見 `validate_key_grid_refine.py`：在完全
    獨立、沒參與修正曲線擬合的驗證集上，平均誤差降低 47~48%。
    （同上，2026-12-17 拿掉標題/emoji 跟巢狀 `<details>`。）
    """
    if key_grid_refine.get("error"):
        return (
            f"⚠️ 沒能自動修正（原因：{key_grid_refine['error']}），這次分析用的是原本的理論鍵位模型"
            f"（4 角校正 + 假設白鍵等距排列）。最低音／最高音附近的指法判斷可能略為不準，"
            f"中段鍵位通常不受影響。"
        )
    n_black = key_grid_refine["n_black_keys_detected"]
    n_white = key_grid_refine["n_white_boundaries_used"]
    cv_error_keywidths = key_grid_refine["cv_error"] / (1 / 51)
    return (
        f"系統從校正畫面自動抓到 {n_black}/36 個黑鍵、{n_white}/51 個可信的白鍵邊界位置，"
        f"用來修正理論鍵位模型（原本假設鍵盤是理想的等距排列，跟實際拍攝畫面會有小落差，"
        f"尤其在最低音／最高音附近，或被手/物品局部遮住的地方）。\n\n"
        f"修正後誤差約 {cv_error_keywidths:.2f} 個琴鍵寬（held-out 驗證）：這是用一部分偵測到的"
        f"鍵位資料擬合修正曲線、另一部分沒參與擬合的資料拿來測試算出來的誤差，不是訓練集自己"
        f"評分自己。完整的獨立驗證（跟擬合用資料完全不同的驗證集）顯示修正後平均誤差比修正前"
        f"降低 47~48%，細節見 `validate_key_grid_refine.py`。"
    )


def _key_grid_label(key_grid_refine: dict) -> str:
    if key_grid_refine.get("error"):
        return "鍵盤格線修正 — 沒能自動修正，使用原本的理論模型"
    cv_error_keywidths = key_grid_refine["cv_error"] / (1 / 51)
    return f"鍵盤格線修正 — 修正後誤差約 {cv_error_keywidths:.2f} 個琴鍵寬"


SOUND_SUB_LABELS_ZH = {"note_accuracy": "正確性", "timing": "節奏", "dynamics": "力度", "articulation": "奏法"}


def _progress_bar_line(label: str, score: float | None, width: int = 10) -> str:
    if score is None:
        return f"{label}　（資料不足，無法評分）"
    filled = max(0, min(width, round(score / 100 * width)))
    bar = "█" * filled + "░" * (width - filled)
    return f"{label} {bar} {score:.0f}"


SOUND_METHODOLOGY_NOTE = (
    "正確性需要知道「應該彈什麼」才能算，這個頁面是給任意影片+MIDI 用的，沒有綁定某首曲子的"
    "練習譜、沒有答案可以比對，所以介面上沒有放這一項（不是暫時的「資料不足」，是這個頁面"
    "本來就定義不出這個分數）；想看正確性，從「循序漸進學習」選曲練習就會有。\n\n"
    "節奏、力度、奏法不需要知道「應該彈什麼」，看的是「彈得穩不穩、有沒有自己的強弱層次、"
    "觸鍵一不一致」，所以這個頁面照樣會評分——跟有綁定練習譜時用的不是同一套算法（那邊是"
    "「有沒有照樂譜彈」，這邊是「彈奏本身穩不穩定、一不一致」），問的是不同的問題，分數不能"
    "直接拿來跟「循序漸進學習」的同一首曲子互相比較。"
    "所有門檻都是起始值，還在用真實資料持續校準中，細節見 "
    "`docs/audio_expression_scoring_plan_2026-10-29.md`。"
)


SOUND_BAR_HINT_NO_REFERENCE = (
    "節奏、力度、奏法這裡都是「自己跟自己比」算出來的分數；正確性需要知道「應該彈什麼」"
    "才能評分，這個頁面沒有綁定特定曲子，沒有答案可以比對，所以沒有放這一項——想看正確性，"
    "從「循序漸進學習」選曲練習就會有。"
)


def render_sound_bars(
    sound: dict | None, hint: str = SOUND_BAR_HINT_NO_REFERENCE,
    skip_keys: frozenset[str] = frozenset(),
) -> str:
    """步驟 4「聲音表現」卡片：力度/正確性/節奏/奏法四個圓角進度條（`gr.HTML`）。
    分數讀 `sound["sub"]`（`sound_metrics.py` 已經算好的值），這支函式只負責
    畫成長條圖，不重新計算任何分數。`None` 畫成灰色斜紋空條＋「資料不足」。

    `hint`（2026-12-17 新增參數，純顯示文字，不影響任何分數）：底下那行說明
    文字——這個頁面（`app.py`）沒有綁定特定曲子，正確性/節奏常常是「資料
    不足」，所以預設提示去「循序漸進學習」選曲練習；但 `learning_app.py`
    是「循序漸進學習」自己，一定有練習譜可以當參考，直接沿用這句提示會
    變成自我指涉的廢話，所以讓呼叫端可以換一句（或傳空字串整行不顯示）。

    `skip_keys`（2026-12-18 新增參數）：`app.py` 這個頁面完全沒有綁定練習譜，
    「正確性」沒有「應該彈什麼」的答案可以比，不是「資料不足」會隨時間改善，
    是這個頁面本身就定義不出這個分數——與其一直顯示「資料不足」讓人誤以為
    是暫時性的，不如直接不要放進介面，使用者才不會誤會。`learning_app.py`
    一定有練習譜，正確性在那邊是有意義的分數，不傳這個參數維持顯示全部四項。
    """
    if not sound:
        return ""
    rows = []
    for key, label in SOUND_SUB_LABELS_ZH.items():
        if key in skip_keys:
            continue
        score = (sound.get("sub") or {}).get(key)
        if score is None:
            rows.append(
                f'<div class="sound-bar-row"><span class="sound-bar-label">{label}</span>'
                f'<div class="sound-bar-track sound-bar-empty"></div>'
                f'<span class="sound-bar-value sound-bar-na">資料不足</span></div>'
            )
        else:
            pct = max(0, min(100, round(score)))
            rows.append(
                f'<div class="sound-bar-row"><span class="sound-bar-label">{label}</span>'
                f'<div class="sound-bar-track"><div class="sound-bar-fill" style="width:{pct}%"></div></div>'
                f'<span class="sound-bar-value">{score:.0f} 分</span></div>'
            )
    hint_html = f'<div class="sound-bar-hint">{hint}</div>' if hint else ""
    return f'<div>{"".join(rows)}</div>{hint_html}'


def describe_emotion_analysis(emotion: dict | None, has_reference: bool = False) -> str:
    """把 `pipeline.analyze(sound_analysis=True, target_emotion=...)` 回傳的
    `emotion`（Phase B1~B3/B5）換成使用者看得懂的說明。`target_emotion="不指定"`
    時只看 arousal 曲線跟隨度（§5 Phase B3 設計：這是「不指定」模式的主分數）。

    2026-12-17 改版：拿掉標題/emoji（結論移到 `_emotion_label()`，給外層
    `gr.Accordion` 當標題）、拿掉巢狀 `<details>`（外層已經是摺疊區）。

    `has_reference`（同一天新增參數，純顯示文字，不影響任何分數）：`app.py`
    這個頁面沒有綁定特定曲子，所以 arousal 跟隨度常常是「資料不足」，原文案
    直接寫「這個頁面沒有綁定練習參考」；但 `learning_app.py` 選了某首曲子時
    「一定」有練習譜當目標曲線，這時「資料不足」的真正原因是片段數太少，
    不是沒有參考——照搬原文案會講錯原因，所以讓呼叫端用這個旗標切換成
    正確的說法。"""
    if not emotion:
        return ""
    target = emotion.get("target_emotion") or "不指定"
    consistency = emotion.get("consistency") or {}
    arousal = emotion.get("arousal_following") or {}

    lines = [
        "情緒表現沒有標準答案，這裡評的是你的表情處理有沒有往你選的方向走，不是對錯判斷。",
    ]
    if target != "不指定":
        score = consistency.get("score_0_100")
        lines.append(
            f"跟「{target}」的表情線索一致程度：{score:.0f}/100" if score is not None
            else f"跟「{target}」的一致程度：資料不足，無法評分"
        )
    arousal_score = arousal.get("score_0_100")
    if arousal_score is not None:
        arousal_line = f"激動程度曲線跟隨度（參考用）：{arousal_score:.0f}/100"
    elif has_reference:
        arousal_line = "激動程度曲線跟隨度：這次偵測到的片段數太少，無法評分"
    else:
        arousal_line = "激動程度曲線跟隨度：資料不足，無法評分——這個頁面沒有綁定練習參考，見下方說明"
    lines.append(arousal_line)
    advice = emotion.get("advice_zh") or []
    if advice:
        lines.append("建議：\n" + "\n".join(f"- {a}" for a in advice))
    if has_reference:
        lines.append(
            "激動程度曲線跟隨度需要一份目標曲線，這首曲子的練習譜已經有了，「資料不足」通常是"
            "這次彈奏偵測到的片段數太少；選了目標情緒時，表情線索一致程度不需要參考，照樣會評分。"
            "⚠️ 樂譜端 arousal 的效度只驗證到 r≈0.2（VGMIDI 驗證），這個分數只能看大方向，不代表"
            "精確的對錯。細節見 `docs/audio_expression_scoring_plan_2026-10-29.md`。"
        )
    else:
        lines.append(
            "激動程度曲線跟隨度需要一份目標曲線（樂譜或練習參考），這個頁面沒有綁定某首曲子的"
            "練習譜，所以這一項常常是「資料不足」；選了目標情緒時，表情線索一致程度不需要參考，"
            "照樣會評分。⚠️ 樂譜端 arousal 的效度只驗證到 r≈0.2（VGMIDI 驗證），這個分數只能看"
            "大方向，不代表精確的對錯。細節見 `docs/audio_expression_scoring_plan_2026-10-29.md`。"
        )
    return "\n\n".join(lines)


def _emotion_label(emotion: dict | None) -> str:
    """跟 `plot_arousal_curve()` 用同一套「有沒有曲線可畫」的判斷條件，只是
    這裡只要一個布林值，不用真的畫圖。`cues` 是 DataFrame、`target_arousal`
    可能是 list/array，兩者都不能直接用 `or`/`not` 做真假值判斷（pandas／
    numpy 對「長度 > 1 時的真假值」是不允許的，會丟 ValueError），所以都先
    用 `len()`／`is None` 明確判斷，不要偷懶寫 `x or y`。"""
    if not emotion:
        return "情緒表現 — 這次沒有選目標情緒"
    target = emotion.get("target_emotion") or "不指定"
    cues = emotion.get("cues")
    target_arousal = emotion.get("target_arousal")
    has_curve = (
        cues is not None and len(cues) > 0
        and target_arousal is not None and len(target_arousal) > 0
    )
    if target == "不指定" and not has_curve:
        return "情緒表現 — 這次沒有選目標情緒"
    return "情緒表現"


def plot_arousal_curve(emotion: dict | None) -> np.ndarray | None:
    """畫「目標 vs 演奏」的激動程度（arousal）曲線圖，回傳 RGB 陣列給
    `gr.Image` 顯示。沒有目標曲線（`target_arousal` 是 `None`，例如這個頁面
    沒有綁定練習參考）或片段數太少時回傳 `None`，不畫一張空白/誤導的圖。
    """
    if not emotion:
        return None
    cues = emotion.get("cues")
    target_arousal = emotion.get("target_arousal")
    if cues is None or len(cues) == 0 or not target_arousal:
        return None

    # 2026-12-02：演奏端改用 perf_energy（平均力度＋速度，見 expression_cues 檔頭），
    # 跟 pipeline 的 arousal 曲線跟隨度計分用同一欄。
    perf = cues["perf_energy"].tolist()
    n = min(len(perf), len(target_arousal))
    if n < 2:
        return None
    x = list(range(1, n + 1))

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(x, target_arousal[:n], marker="o", label="樂譜/參考（目標，僅供參考）", color="#9ca3af")
    ax.plot(x, perf[:n], marker="o", label="你的演奏", color="#0ea5e9")
    ax.set_xlabel("小節/片段順序")
    ax.set_ylabel("激動程度 (arousal)")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title("激動程度曲線：目標 vs 你的演奏", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img


def _ring_svg(pct: float | None, size: int = 112, stroke: int = 12) -> str:
    """指法吻合度的圓環圖，純 SVG（`stroke-dasharray` 畫出一段弧），不需要
    額外的圖表套件。`pct` 是 0~1 的比例；`None` 畫一個空的灰圈。"""
    r = (size - stroke) / 2
    circumference = 2 * 3.14159265 * r
    frac = 0.0 if pct is None else max(0.0, min(1.0, pct))
    offset = circumference * (1 - frac)
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        f'<circle cx="{size / 2}" cy="{size / 2}" r="{r:.1f}" fill="none" '
        f'stroke="#E2F2FD" stroke-width="{stroke}"/>'
        f'<circle cx="{size / 2}" cy="{size / 2}" r="{r:.1f}" fill="none" stroke="#2D63A0" '
        f'stroke-width="{stroke}" stroke-linecap="round" stroke-dasharray="{circumference:.2f}" '
        f'stroke-dashoffset="{offset:.2f}" transform="rotate(-90 {size / 2} {size / 2})"/>'
        f"</svg>"
    )


def render_summary_card(pct: float | None, reach_sentence: str, next_practice_line: str, match_rate: float) -> str:
    """總結卡：大標題（依省力方向）＋移動距離＋下一步建議，右邊是指法吻合度
    圓環圖。`pct`／`reach_sentence`／`match_rate` 都是 `run_analysis` 已經從
    `summary` 算好的數字，這支函式只負責排版。"""
    if pct is None:
        headline = "這次的資料不夠判斷省力程度"
    elif abs(pct) < 3:
        headline = "你的指法跟 AI 建議一樣省力"
    elif pct >= 3:
        headline = "你的指法比 AI 建議還省力"
    else:
        headline = "換成 AI 建議的指法可以更省力"
    next_line_html = f'<div class="summary-next">{next_practice_line}</div>' if next_practice_line else ""
    return (
        '<div class="summary-card">'
        '<div class="summary-left">'
        '<div class="summary-eyebrow">這次的總結</div>'
        f'<div class="summary-headline">{headline}</div>'
        f'<div class="summary-sub">{reach_sentence}。</div>'
        f"{next_line_html}"
        "</div>"
        '<div class="summary-ring-wrap">'
        f'{_ring_svg(match_rate)}'
        f'<div class="summary-ring-pct">{match_rate:.1%}</div>'
        '<div class="summary-ring-label">指法吻合度</div>'
        f'<div class="summary-ring-sub">每 10 個音約 {match_rate * 10:.0f} 個跟 AI 用同一指</div>'
        "</div>"
        "</div>"
    )


def _stat_card(title: str, value: str, sub: str) -> str:
    return (
        '<div class="stat-card">'
        f'<div class="stat-title">{title}</div>'
        f'<div class="stat-value">{value}</div>'
        f'<div class="stat-sub">{sub}</div>'
        "</div>"
    )


def render_stat_cards(pct: float | None, sound: dict | None, hand_info: dict, emotion_card: dict | None) -> str:
    """三（或四）張小數字卡：省力程度／聲音表現／你的手／（選填）目標情緒一致程度。
    數字全部沿用 `run_analysis` 已經算好的值。"""
    if pct is None:
        effort_value, effort_sub = "不確定", "資料不足，無法換算百分比"
    elif abs(pct) < 3:
        effort_value, effort_sub = "差不多", f"相差 {abs(pct):.1f}%"
    elif pct > 0:
        effort_value, effort_sub = "你比較省力", f"AI 建議反而多費力 {pct:.1f}%"
    else:
        effort_value, effort_sub = "AI 建議比較省力", f"AI 建議省力 {abs(pct):.1f}%"
    cards = [_stat_card("省力程度", effort_value, effort_sub)]

    overall = (sound or {}).get("overall")
    available = [
        SOUND_SUB_LABELS_ZH[k] for k in ("note_accuracy", "timing", "dynamics", "articulation")
        if (sound or {}).get("sub", {}).get(k) is not None
    ]
    sound_sub = f"目前只有「{'、'.join(available)}」資料足夠" if available else "目前沒有足夠資料"
    sound_value = f"{overall:.0f} / 100" if overall is not None else "—"
    cards.append(_stat_card("聲音表現", sound_value, sound_sub))

    cards.append(_stat_card(
        "你的手（拇指到小指）", hand_info["size_label"],
        f"左手 {hand_info['left_cm']:.1f} cm・右手 {hand_info['right_cm']:.1f} cm",
    ))

    if emotion_card is not None:
        cards.append(_stat_card(
            f"跟「{emotion_card['target']}」的一致程度", emotion_card["value"], emotion_card["sub"],
        ))

    return f'<div class="stat-row">{"".join(cards)}</div>'


def render_advice_cards(cards: dict) -> tuple[str, list[dict]]:
    """「最重要的建議」卡片（最多 3 張），照 `advice_cards.build_advice_cards()`
    已經分類好的結果排版——文案、排序、鼓勵卡邏輯都在 `advice_cards.py`，這裡
    只負責畫成卡片。回傳 (卡片 HTML, 最多 3 筆 {"visible","label","time"})，
    後者給外層的「跳到時間點」按鈕用（`gr.HTML` 裡的純文字連結沒辦法觸發
    Python callback，所以用真的 `gr.Button` 接，按鈕本身用 CSS 偽裝成連結）。
    """
    html_parts = []
    jump_specs = []
    for i, card in enumerate(cards["advice"][:3], start=1):
        if card["kind"] == "praise":
            bg_class, num_html = "card-mint", "✓"
        elif i == 1:
            bg_class, num_html = "card-cream", str(i)
        else:
            bg_class, num_html = "card-white", str(i)
        time_val = card.get("time")
        html_parts.append(
            f'<div class="advice-card {bg_class}">'
            '<div class="advice-card-top">'
            f'<span class="advice-num">{num_html}</span>'
            f'<span class="advice-cat">{card["category"]}</span>'
            "</div>"
            f'<div class="advice-title">{card["title"]}</div>'
            f'<div class="advice-body">{card["body"]}</div>'
            "</div>"
        )
        jump_specs.append({
            "visible": time_val is not None,
            # `time_val` 已經是「M:SS.ss」格式的字串（見 `advice_cards.classify()`），
            # 不是秒數，直接切掉最後 3 碼（小數點＋百分秒）當顯示用的短格式即可，
            # 不能再丟給 `_format_timestamp()`（那支函式要的是秒數，不是字串，
            # 2026-12-18 使用者實測跑到這裡直接噴 TypeError）。
            "label": f"▶ 跳到 {time_val[:-3] if time_val is not None else ''} 看影片",
            "time": _parse_timestamp(time_val) if time_val is not None else None,
        })
    while len(jump_specs) < 3:
        jump_specs.append({"visible": False, "label": "", "time": None})
    return "".join(html_parts), jump_specs


def build_practice_list(flagged_df: pd.DataFrame, top_divergent_df: pd.DataFrame, max_rows: int = 6):
    """步驟 4「先練這幾個地方」的合併清單：
    1. 先放 `flagged`（指法跟建議不同、聲音也比較不穩）。
    2. 再放 `top_divergent` 裡 `cost_diff < 0`（換成建議指法比較省力）的列，依
       省力幅度由大到小。
    3. 依 (onset, hand) 去重，最多 `max_rows` 筆。
    `top_divergent` 裡 `cost_diff > 0`（你的彈法其實比較省力）刻意不放進清單，
    只回傳筆數讓呼叫端另外提一句，不然會變成叫使用者去練比較費力的指法。
    """
    rows, seen = [], set()
    for _, row in flagged_df.iterrows():
        key = (row["onset"], row["hand"])
        if key in seen:
            continue
        seen.add(key)
        d = row.to_dict()
        d["list_reason"] = "指法和聲音同時出狀況，最值得先練"
        rows.append(d)

    if len(top_divergent_df):
        cost_saving = top_divergent_df[top_divergent_df["cost_diff"] < 0].copy()
        cost_saving["abs_cost_diff"] = cost_saving["cost_diff"].abs()
        cost_saving = cost_saving.sort_values("abs_cost_diff", ascending=False)
        for _, row in cost_saving.iterrows():
            key = (row["onset"], row["hand"])
            if key in seen:
                continue
            seen.add(key)
            d = row.to_dict()
            d["list_reason"] = f"換成 {int(row['model_finger'])} 指會比較省力"
            rows.append(d)

    practice_df = pd.DataFrame(rows[:max_rows])
    safe_count = int((top_divergent_df["cost_diff"] > 0).sum()) if len(top_divergent_df) else 0
    return practice_df, safe_count


def _practice_radio_choices(practice_df: pd.DataFrame) -> list[tuple[str, int]]:
    choices = []
    for i in range(len(practice_df)):
        row = practice_df.iloc[i]
        ts = _format_timestamp(float(row["onset"]))
        label = (
            f"{ts}　{row['hand']}手・{midi_to_name(row['midi_note'])}　"
            f"你用 {int(row['real_finger'])} 指 → 建議 {int(row['model_finger'])} 指\n{row['list_reason']}"
        )
        choices.append((label, i))
    return choices


def render_no_data_card() -> str:
    return (
        '<div class="no-data-card">'
        "<div class='no-data-title'>這次沒有足夠清楚的音符可以比對</div>"
        "<div class='no-data-body'>可能的原因：<br>"
        "・影片太短，比對不到幾個換手指的動作<br>"
        "・手部偵測不到（畫面被擋住、角度不對、光線太暗）<br>"
        "・信心門檻設太高，過濾掉太多音符（可以回上一頁調低試試）</div>"
        "</div>"
    )


# `run_analysis()` 的輸出改用「名字 → 值」的 dict 組出來，最後再依這份固定
# 順序攤平成 tuple——步驟 4 要更新的元件太多（30+ 個），用位置對應的 tuple
# 很容易改一個地方就讓後面全部錯位；`build_app()` 接 outputs 時也用同一份
# 名單去查對應的實際元件，兩邊永遠對得上。
RUN_ANALYSIS_OUTPUT_NAMES = [
    "early_warning", "results_group", "no_data_group", "tabs",
    "audio_align_accordion", "audio_align_body",
    "key_grid_accordion", "key_grid_body",
    "low_confidence_banner", "no_data_card",
    "summary_card", "stat_cards", "advice_cards",
    "advice_jump_btn_1", "advice_jump_btn_2", "advice_jump_btn_3",
    "advice_jump_time_1", "advice_jump_time_2", "advice_jump_time_3",
    "more_advice", "sound_bars",
    "emotion_accordion", "emotion_body", "arousal_plot",
    "score_methodology",
    "top_divergent_table", "top_divergent_raw",
    "sound_divergent_table", "sound_divergent_raw", "detail_table",
    "practice_list_state", "practice_radio", "safe_count_note",
    "preview_video", "preview_frame", "preview_caption",
]


def _mismatch_reminder(pct: float | None, reach_diff: float | None) -> str:
    if pct is None or reach_diff is None or (reach_diff > 0) == (pct > 0):
        return ""
    return (
        "💡 小提醒：這兩句話從不同角度算省力程度，方向有時會不一致，是正常的——"
        "「手指移動了多少 cm」只單純看距離；「整體省力/費力 %」還多算了手指力氣強弱跟彈奏速度，"
        "看的東西更全面。兩者本來就評不同的事，資料筆數不多時又容易有統計雜訊，方向對不上"
        "不代表分析有錯，建議多錄幾次一起看，結論會更穩。"
    )


def run_analysis(
    video_path, midi_path, points, hand_size_mode, min_confidence, top_n,
    auto_align_audio, auto_refine_keyboard, target_emotion,
):
    """4 個分頁最後一步：真的跑 `pipeline.analyze()`，再把結果排版成步驟 4
    畫面要的各個區塊。2026-12-17 改版：輸出拆成總結卡／數字卡／建議卡／
    練習清單／聲音表現卡／技術細節幾個獨立區塊（各自是 `gr.HTML` 或
    `gr.Accordion` 的 outputs），取代原本一大段 Markdown——`pipeline.analyze()`
    本身、`sound_metrics.py`、`fingering_sound_link.py` 的計算完全沒有改，
    這裡全部是「把已經算好的數字/文字換個方式呈現」。
    """
    empty_raw = pd.DataFrame()
    n_out = len(RUN_ANALYSIS_OUTPUT_NAMES)

    def _early(message: str):
        out = [gr.update()] * n_out
        out[RUN_ANALYSIS_OUTPUT_NAMES.index("early_warning")] = notice_html("warning", "還不能分析", message)
        out[RUN_ANALYSIS_OUTPUT_NAMES.index("results_group")] = gr.update(visible=False)
        out[RUN_ANALYSIS_OUTPUT_NAMES.index("no_data_group")] = gr.update(visible=False)
        return tuple(out)

    if video_path is None or midi_path is None:
        return _early("請先上傳影片跟 MIDI 檔。")
    if len(points) != 4:
        return _early(f"鍵盤校正還沒點完（目前 {len(points)}/4 個角，順序 左上→右上→右下→左下）。")

    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}

    result = analyze(
        video_path, midi_path, calibration,
        hand_size_mode=hand_size_mode if hand_size_mode != "auto" else "auto",
        min_confidence=min_confidence, top_n=int(top_n),
        auto_align_audio=auto_align_audio,
        auto_refine_keyboard=auto_refine_keyboard,
        sound_analysis=True,  # Phase A5：這個頁面沒有綁定特定曲子的練習參考
        # （reference=None，用預設值），所以正確性/節奏會是「資料不足」，只有
        # 力度/奏法真的算分——跟 `learning_gate.evaluate_attempt()`（有綁定
        # piece_id、會帶 reference 進來）不一樣，那邊四項都會真的計分。
        target_emotion=target_emotion if target_emotion != "不指定" else None,  # Phase B5
    )
    audio_align, key_grid_refine = result["audio_align"], result["key_grid_refine"]
    summary = result["summary"]

    out = dict.fromkeys(RUN_ANALYSIS_OUTPUT_NAMES, gr.update())
    out["early_warning"] = ""
    out["tabs"] = gr.Tabs(selected=3)
    out["audio_align_accordion"] = gr.Accordion(label=_audio_align_label(audio_align))
    out["audio_align_body"] = describe_audio_align(audio_align)
    out["key_grid_accordion"] = gr.Accordion(label=_key_grid_label(key_grid_refine))
    out["key_grid_body"] = describe_key_grid_refine(key_grid_refine)
    low_conf = (
        not audio_align.get("error")
        and audio_align["confidence"] < AUDIO_ALIGN_LOW_CONFIDENCE_THRESHOLD
    )
    out["low_confidence_banner"] = notice_html(
        "warning", "影片與 MIDI 的自動對齊信心偏低",
        "這次自動對齊的結果可能不太可靠（常見原因：影片音量太小、環境噪音大、或曲子重複性高導致"
        "系統找錯對齊點）。建議核對下面的分析結果是否合理，不合理的話可以改回手動剪輯對齊。",
    ) if low_conf else ""

    if summary["n_transitions"] == 0:
        out["results_group"] = gr.update(visible=False)
        out["no_data_group"] = gr.update(visible=True)
        out["no_data_card"] = render_no_data_card()
        return tuple(out[name] for name in RUN_ANALYSIS_OUTPUT_NAMES)

    out["results_group"] = gr.update(visible=True)
    out["no_data_group"] = gr.update(visible=False)

    pct = summary.get("cost_diff_pct")
    reach_diff = summary.get("reach_diff_cm_mean")
    match_rate = summary["match_rate"]

    reach_sentence = (
        f"平均每次換手指，你彈奏時手指移動了 {summary['reach_real_cm_mean']:.2f} cm，"
        f"AI 建議的指法則需要移動 {summary['reach_model_cm_mean']:.2f} cm（差 {reach_diff:+.2f} cm）"
    )

    link = link_fingering_to_sound(result["transitions"], result["detail"])
    sound = result.get("sound")
    cards = build_advice_cards(sound.get("advice_zh") if sound else [])
    if cards["advice"]:
        first = cards["advice"][0]
        next_practice_line = (
            "這次的聲音表現不錯，繼續保持" if first["kind"] == "praise"
            else f"接下來最值得練的是 {first['title']}"
        )
    else:
        next_practice_line = ""

    out["summary_card"] = render_summary_card(pct, reach_sentence, next_practice_line, match_rate)

    left_hf, right_hf = summary["hf_by_hand"]["Left"], summary["hf_by_hand"]["Right"]
    left_size, right_size = nearest_hand_size_label(left_hf), nearest_hand_size_label(right_hf)
    hand_info = {
        "size_label": f"{left_size} 尺寸" if left_size == right_size else f"{left_size}/{right_size} 尺寸",
        "left_cm": left_hf * HF_TO_CM, "right_cm": right_hf * HF_TO_CM,
    }
    emotion = result.get("emotion")
    emotion_card = None
    if emotion and emotion.get("target_emotion") and emotion["target_emotion"] != "不指定":
        score = (emotion.get("consistency") or {}).get("score_0_100")
        emotion_card = {
            "target": emotion["target_emotion"],
            "value": f"{score:.0f} / 100" if score is not None else "—",
            "sub": "" if score is not None else "資料不足，無法評分",
        }
    out["stat_cards"] = render_stat_cards(pct, sound, hand_info, emotion_card)

    advice_html, jump_specs = render_advice_cards(cards)
    out["advice_cards"] = advice_html
    for i, spec in enumerate(jump_specs, start=1):
        out[f"advice_jump_btn_{i}"] = gr.update(visible=spec["visible"], value=spec["label"])
        out[f"advice_jump_time_{i}"] = spec["time"]
    more_items = cards["more"]
    out["more_advice"] = (
        "".join(f'<div class="advice-more-item"><b>{c["title"]}</b>：{c["body"]}</div>' for c in more_items)
        if more_items else "沒有更多建議了。"
    )

    out["sound_bars"] = render_sound_bars(sound, skip_keys=frozenset({"note_accuracy"}))
    out["emotion_accordion"] = gr.Accordion(label=_emotion_label(emotion))
    out["emotion_body"] = describe_emotion_analysis(emotion)
    arousal_plot = plot_arousal_curve(emotion)
    out["arousal_plot"] = gr.update(value=arousal_plot, visible=arousal_plot is not None)

    mismatch_note = _mismatch_reminder(pct, reach_diff)
    out["score_methodology"] = (
        f"{SOUND_METHODOLOGY_NOTE}\n\n"
        f"「省力分數」沒有實際單位（不是公分、也不是秒），只能在同一份分析報告裡互相比大小，"
        f"不能拿來跟別份影片的分析結果比較。原始數字：真實彈法 {summary['cost_real_mean']:.2f}／"
        f"模型建議 {summary['cost_model_mean']:.2f}／差值 {summary['cost_diff_mean']:+.2f}。"
        + (f"\n\n{mismatch_note}" if mismatch_note else "")
    )

    # 留一份沒改過欄位名、保留原始 onset 數字（秒）的版本給「點列表跳轉影片」
    # 用——顯示用的表格會把 onset 換成「分:秒」字串，沒辦法再拿來精確定位
    # 影片時間，所以兩份要分開留。
    top_df_raw = result["top_divergent"].copy()
    top_df_display = top_df_raw.copy()
    if len(top_df_display):
        top_df_display["時間"] = top_df_display["onset"].apply(_format_timestamp)
        top_df_display["MIDI音高"] = top_df_display["midi_note"].apply(midi_to_name)
        top_df_display["負擔差"] = top_df_display["cost_diff"].apply(lambda v: f"{v:+.1f}")
        top_df_display = top_df_display[["時間", "hand", "MIDI音高", "real_finger", "model_finger", "負擔差"]]
        top_df_display.columns = ["影片時間", "手", "MIDI音高", "真實指法", "建議指法", "負擔差"]

    sound_df_raw = link["flagged"].copy()
    sound_df_display = sound_df_raw.copy()
    if len(sound_df_display):
        sound_df_display["時間"] = sound_df_display["onset"].apply(_format_timestamp)
        sound_df_display["MIDI音高"] = sound_df_display["midi_note"].apply(midi_to_name)
        sound_df_display["時間偏差(ms)"] = sound_df_display["timing_residual_abs_ms"].apply(
            lambda v: f"{v:.0f}" if pd.notna(v) else "—"
        )
        sound_df_display["力度突變"] = sound_df_display["velocity_anomaly"].apply(
            lambda v: f"{v:.0f}" if pd.notna(v) else "—"
        )
        sound_df_display = sound_df_display[
            ["時間", "hand", "MIDI音高", "real_finger", "model_finger", "時間偏差(ms)", "力度突變"]
        ]
        sound_df_display.columns = ["影片時間", "手", "MIDI音高", "真實指法", "建議指法", "時間偏差(ms)", "力度突變"]

    out["top_divergent_table"] = top_df_display
    out["top_divergent_raw"] = top_df_raw
    out["sound_divergent_table"] = sound_df_display
    out["sound_divergent_raw"] = sound_df_raw
    out["detail_table"] = result["detail"]

    practice_df, safe_count = build_practice_list(sound_df_raw, top_df_raw)
    out["practice_list_state"] = practice_df
    choices = _practice_radio_choices(practice_df)
    out["practice_radio"] = gr.update(choices=choices, value=(0 if choices else None))
    out["safe_count_note"] = (
        f"✅ 另外有 {safe_count} 個地方你的指法跟建議不同，但你的彈法其實比較省力，不用改。"
        if safe_count > 0 else ""
    )
    if len(practice_df):
        video_update, frame, caption = jump_to_row(video_path, practice_df.iloc[0])
        out["preview_video"], out["preview_frame"], out["preview_caption"] = video_update, frame, caption
    else:
        out["preview_video"], out["preview_frame"], out["preview_caption"] = gr.update(value=None), None, ""

    return tuple(out[name] for name in RUN_ANALYSIS_OUTPUT_NAMES)


# 2026-12-16 改版（第四輪）。使用者提供「前端介面修改範本」三張圖（風格規格／
# 指法小教練上傳頁／循序漸進學習選曲頁），要求照那個「可愛風」改版：天空藍＋
# 薄荷綠＋奶油黃、粉圓體 Huninn 標題、全圓按鈕配軟糖陰影、32px 圓角卡片。
# 只改樣式，解鎖／過關判定邏輯完全沒動。主題/樣式移到 `theme.py`（兩個 app
# 共用同一份，import 已經搬到檔案開頭）。前一輪（圖十～圖十二儀表板風）的
# 設計記錄留在 git 歷史裡，不在這裡重複。


def notice_html(kind: str, title: str, body: str = "") -> str:
    """共用的提示條 HTML（黃色警告／綠色成功／藍色一般提示），純顯示用。
    `kind` 對應 `theme.py` 的 `.notice-warning`／`.notice-success`／`.notice-info`。"""
    body_html = f'<div>{body}</div>' if body else ""
    return f'<div class="notice notice-{kind}"><div class="notice-title">{title}</div>{body_html}</div>'


def _advanced_settings_summary_text(min_confidence, top_n, auto_align_audio, auto_refine_keyboard) -> str:
    align_txt = "開" if auto_align_audio else "關"
    refine_txt = "開" if auto_refine_keyboard else "關"
    return (
        f"進階設定　目前：信心 {min_confidence:.2g}・列出 {int(top_n)} 個・"
        f"自動對齊 {align_txt}・自動修正 {refine_txt}"
    )


def describe_advanced_settings(min_confidence, top_n, auto_align_audio, auto_refine_keyboard):
    """步驟 3「進階設定」摺疊區的標題摘要，純顯示，只是把目前的設定值組成
    一句話放進 `gr.Accordion` 的標題，不影響設定本身的任何計算。"""
    return gr.Accordion(label=_advanced_settings_summary_text(
        min_confidence, top_n, auto_align_audio, auto_refine_keyboard,
    ))


def validate_page1(video_path, midi_path):
    """第 1 頁「下一步」：沒上傳齊影片＋MIDI 就不讓過，顯示提示、留在原頁。"""
    if video_path is None or midi_path is None:
        return gr.update(), notice_html("warning", "還差一步", "請先上傳影片跟 MIDI 檔，才能繼續下一步。")
    return gr.Tabs(selected=1), ""


def validate_page2(points):
    """第 2 頁「下一步」：鍵盤校正沒點完 4 個角就不讓過。
    平常用不到這個提示——`next_btn_2` 在沒點完 4 角時本來就是 `interactive=False`
    （見 `_step2_corner_updates`），這裡留著當保險（例如 state 被別的方式改動）。"""
    if len(points) != 4:
        return gr.update(), notice_html(
            "warning", "還差幾個角",
            f"還差 {4 - len(points)} 個角沒點，點完就可以下一步。",
        )
    return gr.Tabs(selected=2), ""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="🎹 指法小教練") as demo:
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown(
                    "# 🎹 指法小教練\n"
                    "上傳演奏影片，看看你的指法跟 AI 建議差在哪裡",
                    elem_classes="bare-block",
                )
            with gr.Column(scale=1, elem_classes="pill-link-wrap"):
                gr.HTML(
                    '<a class="pill-link" href="http://127.0.0.1:7861" target="_blank" '
                    'title="需要先另外啟動 learning_app.py">前往循序漸進學習 →</a>',
                    elem_classes="bare-block",
                )
        points_state = gr.State([])
        raw_image_state = gr.State(None)  # 沒被畫過點的乾淨原始影格，reset/重畫都從這裡取用
        key_grid_images_state = gr.State({})  # 切分預覽三張圖（白鍵中心/白鍵邊界/黑鍵中心），Radio 切換只從這裡挑圖
        key_grid_quality_state = gr.State(None)  # preview_key_grid() 多回傳的黑鍵/白鍵邊界偵測數量
        top_divergent_raw_state = gr.State(pd.DataFrame())  # 保留原始 onset 秒數，給點列跳轉用
        sound_divergent_raw_state = gr.State(pd.DataFrame())  # 同上，Phase A4「指法造成的聲音問題」清單用
        practice_list_state = gr.State(pd.DataFrame())  # 步驟 4「先練這幾個地方」合併後的清單
        advice_jump_time_1 = gr.State(None)  # 建議卡「跳到時間點」按鈕各自對應的時間（最多 3 張）
        advice_jump_time_2 = gr.State(None)
        advice_jump_time_3 = gr.State(None)

        with gr.Tabs() as tabs:
            with gr.TabItem("① 上傳影片與 MIDI", id=0):
                with gr.Group(elem_classes="step-card"):
                    gr.Markdown("### 放上這次的演奏\n兩個檔案都要，而且要是同一次演奏")
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("**演奏影片**")
                            video_input = gr.Video(show_label=False, elem_classes="upload-video")
                            gr.Markdown("<div style='text-align:center;color:#6B6080;'>mp4、mov・正上方俯拍、看得到完整 88 鍵</div>")
                        with gr.Column():
                            gr.Markdown("**MIDI 檔**")
                            midi_input = gr.File(
                                show_label=False, file_types=[".mid", ".midi"], elem_classes="upload-midi",
                            )
                            gr.Markdown("<div style='text-align:center;color:#6B6080;'>.mid、.midi</div>")
                page1_warning = gr.HTML(elem_classes="bare-block")
                with gr.Row():
                    gr.Markdown("兩個檔案都放好，下一步會自動找出琴鍵位置", elem_classes="bare-block")
                    next_btn_1 = gr.Button("下一步：確認鍵盤位置 →", variant="primary", scale=0, min_width=260)

            with gr.TabItem("② 確認鍵盤位置", id=1):
                with gr.Group(elem_classes="step-card"):
                    detect_banner = gr.HTML()
                    with gr.Row():
                        with gr.Column(scale=3):
                            calib_image = gr.Image(label="鍵盤範圍", interactive=False)
                            gr.Markdown(
                                "<div style='color:#6B6080;'>有一個角不準？直接點畫面上正確的位置，"
                                "最靠近的角會自己移過去。</div>"
                            )
                        with gr.Column(scale=2):
                            corner_card = gr.HTML()
                            reset_btn = gr.Button("清掉重點")
                            quality_card = gr.HTML()
                    with gr.Column(visible=False) as key_grid_card:
                        with gr.Row():
                            gr.Markdown("### 切分預覽")
                            key_grid_radio = gr.Radio(
                                KEY_GRID_VIEW_CHOICES, value="白鍵中心", show_label=False, scale=0, min_width=380,
                            )
                        key_grid_view = gr.Image(show_label=False, interactive=False)
                        key_grid_legend = gr.HTML()
                    with gr.Column(visible=True) as key_grid_placeholder:
                        gr.HTML(
                            '<div class="key-grid-placeholder">'
                            '<span class="placeholder-icon">⌨️</span>'
                            '<span class="placeholder-title">切分預覽</span>'
                            '點完四個角之後，這裡會出現琴鍵格線的預覽和偵測結果</div>'
                        )
                    with gr.Accordion("畫面被手或樂譜擋住？換一個時間點的畫面", open=False):
                        calib_time_slider = gr.Slider(
                            0, 1, value=0, step=0.1, label="用第幾秒的畫面來校正",
                        )
                        find_clear_frame_btn = gr.Button("自動找更清楚的畫面")
                        preview_key_grid_btn = gr.Button("只更新預覽")
                        key_grid_status = gr.Markdown()
                page2_warning = gr.HTML(elem_classes="bare-block")
                with gr.Row():
                    back_btn_2 = gr.Button("← 上一步")
                    next_btn_2 = gr.Button("看起來對，下一步 →", variant="primary", interactive=False)

            with gr.TabItem("③ 分析設定", id=2):
                gr.Markdown(
                    "### 只要決定兩件事，其他交給系統\n不確定的話，保持預設就好",
                    elem_classes="bare-block",
                )
                with gr.Row():
                    with gr.Group(elem_classes="step-card"):
                        gr.Markdown(
                            "**手掌大小**\n拇指到小指張開的距離，用來判斷哪種指法對你比較省力"
                        )
                        hand_size_mode = gr.Radio(
                            HAND_SIZE_RADIO_CHOICES, value="auto", show_label=False,
                            elem_classes="hand-size-radio",
                        )
                    with gr.Group(elem_classes="step-card"):
                        gr.Markdown(
                            "**這次想表達的情緒（選填）**\n選了之後，結果會多看你的強弱、快慢有沒有往這個方向"
                        )
                        target_emotion_dropdown = gr.Radio(
                            list(TARGET_EMOTION_CHOICES), value="不指定", show_label=False,
                            elem_classes="pill-radio",
                        )
                with gr.Accordion(
                    _advanced_settings_summary_text(0.8, 15, True, True), open=False,
                ) as advanced_settings_accordion:
                    with gr.Row():
                        min_confidence = gr.Slider(
                            0.5, 1.0, value=0.8, step=0.05,
                            label="判斷手指的把握度",
                            info="越高越準、但比對的音越少",
                        )
                        top_n = gr.Slider(
                            5, 30, value=15, step=1,
                            label="結果列出幾個重點音",
                            info="跟 AI 建議差最多的前幾個",
                        )
                    with gr.Row():
                        auto_align_audio = gr.Checkbox(
                            value=True,
                            label="自動對齊影片和 MIDI 的時間",
                            info="對不上時會自動退回，不會中斷",
                        )
                        auto_refine_keyboard = gr.Checkbox(
                            value=True,
                            label="自動修正鍵盤格線",
                            info="讓兩端的琴鍵位置更準",
                        )
                with gr.Row():
                    back_btn_3 = gr.Button("← 上一步")
                    analyze_btn = gr.Button("開始分析", variant="primary", scale=0, min_width=200)
                analysis_status = gr.HTML(elem_classes="bare-block")

            with gr.TabItem("④ 看結果", id=3):
                early_warning = gr.HTML(elem_classes="bare-block")

                with gr.Group(visible=False, elem_classes="step-card") as no_data_group:
                    no_data_card = gr.HTML()
                    back_to_step3_btn = gr.Button("← 回到上一步", scale=0, min_width=160)

                with gr.Group(visible=False) as results_group:
                    with gr.Group(elem_classes="step-card"):
                        summary_card = gr.HTML()
                        low_confidence_banner = gr.HTML()
                        stat_cards = gr.HTML()

                    with gr.Group(elem_classes="step-card"):
                        gr.Markdown("### 最重要的建議", elem_classes="bare-block")
                        advice_cards = gr.HTML()
                        with gr.Row():
                            advice_jump_btn_1 = gr.Button(visible=False, elem_classes="link-btn")
                            advice_jump_btn_2 = gr.Button(visible=False, elem_classes="link-btn")
                            advice_jump_btn_3 = gr.Button(visible=False, elem_classes="link-btn")
                        with gr.Accordion("看更多建議", open=False):
                            more_advice = gr.HTML()

                    with gr.Group(elem_classes="step-card"):
                        gr.Markdown(
                            "### 先練這幾個地方\n點一下，右邊會跳到那一刻的畫面", elem_classes="bare-block",
                        )
                        with gr.Row():
                            with gr.Column(scale=3):
                                practice_radio = gr.Radio(
                                    choices=[], show_label=False, elem_classes="practice-radio",
                                )
                                safe_count_note = gr.HTML()
                                with gr.Accordion("看完整表格", open=False):
                                    top_divergent_table = gr.Dataframe(label="最偏離的音符")
                                    sound_divergent_table = gr.Dataframe(
                                        label="指法跟建議不同、聲音也比較不穩的轉移",
                                    )
                            with gr.Column(scale=2):
                                preview_frame = gr.Image(
                                    label="那一刻的畫面", interactive=False, show_label=False,
                                )
                                preview_caption = gr.Markdown()
                                preview_video = gr.Video(
                                    label="預覽", interactive=False, show_label=False,
                                )

                    with gr.Group(elem_classes="step-card"):
                        gr.Markdown("### 聲音表現", elem_classes="bare-block")
                        sound_bars = gr.HTML()

                    with gr.Group(elem_classes="step-card"):
                        gr.Markdown(
                            "### 技術細節（想深入了解再打開）", elem_classes="bare-block",
                        )
                        with gr.Accordion("影片與 MIDI 時間對齊", open=False) as audio_align_accordion:
                            audio_align_body = gr.Markdown()
                        with gr.Accordion("鍵盤格線修正", open=False) as key_grid_accordion:
                            key_grid_body = gr.Markdown()
                        with gr.Accordion("情緒表現", open=False) as emotion_accordion:
                            emotion_body = gr.Markdown()
                            arousal_plot = gr.Image(show_label=False, interactive=False, visible=False)
                        with gr.Accordion("分數怎麼算的？", open=False):
                            score_methodology = gr.Markdown()

                detail_table = gr.Dataframe(label="逐音符明細", visible=False)
                with gr.Row():
                    back_btn_4 = gr.Button("← 改設定重新分析")
                    new_analysis_btn = gr.Button("分析另一段演奏", variant="primary")

        # ---- 分頁導覽 ----
        next_btn_1.click(validate_page1, inputs=[video_input, midi_input], outputs=[tabs, page1_warning]).then(
            # 2026-12-17 發現的真實 Gradio 怪癖：上傳影片當下使用者還在第①頁，
            # 第②頁的分頁內容這時候還沒掛載過，`video_input.change` 那串連鎖
            # 更新裡「切分預覽卡／占位卡」的顯示切換，其中一個會在這種情境下
            # 悄悄失效（兩張卡片同時顯示）。等使用者按「下一步」真的切到第②頁、
            # 畫面掛載好之後，這裡用已經算好的 `key_grid_images_state`（不重新
            # 掃描、不重新計算）再套用一次顯示狀態，確保這時候一定是對的。
            _step2_results_visibility, inputs=key_grid_images_state, outputs=[key_grid_card, key_grid_placeholder],
        )
        back_btn_2.click(lambda: (gr.Tabs(selected=0), ""), outputs=[tabs, page1_warning])
        next_btn_2.click(validate_page2, inputs=points_state, outputs=[tabs, page2_warning])
        back_btn_3.click(lambda: (gr.Tabs(selected=1), ""), outputs=[tabs, page2_warning])

        calib_grid_outputs = [
            calib_image, raw_image_state, calib_time_slider,
            key_grid_images_state, key_grid_quality_state, key_grid_status,
        ]
        corner_update_outputs = [corner_card, reset_btn, next_btn_2]
        key_grid_view_outputs = [key_grid_view, key_grid_legend, quality_card]
        key_grid_visibility_outputs = [key_grid_card, key_grid_placeholder]

        # ---- 第 1 頁：上傳 ----
        video_input.change(
            load_first_frame, inputs=video_input,
            outputs=[calib_image, raw_image_state, points_state, calib_time_slider, detect_banner],
        ).then(
            _step2_corner_updates, inputs=points_state, outputs=corner_update_outputs,
        ).then(
            # 自動偵測如果信心夠、4 個角已經填好了，直接接著掃清楚畫面＋預覽鍵位格線，
            # 不用逼使用者手動點一下才觸發；`auto_calibrate_and_preview` 內部本來就會在
            # 角點不滿 4 個時直接跳過（只顯示提示），所以這裡無條件接上是安全的。
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard],
            outputs=calib_grid_outputs,
        ).then(
            _step2_results_view,
            inputs=[key_grid_images_state, key_grid_quality_state, key_grid_radio],
            outputs=key_grid_view_outputs,
        ).then(
            _step2_results_visibility, inputs=key_grid_images_state, outputs=key_grid_visibility_outputs,
        )

        # ---- 第 2 頁：鍵盤校正 ----
        reset_btn.click(
            reset_points, inputs=raw_image_state, outputs=[calib_image, points_state, detect_banner],
        ).then(
            _step2_corner_updates, inputs=points_state, outputs=corner_update_outputs,
        ).then(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard],
            outputs=calib_grid_outputs,
        ).then(
            _step2_results_view,
            inputs=[key_grid_images_state, key_grid_quality_state, key_grid_radio],
            outputs=key_grid_view_outputs,
        ).then(
            _step2_results_visibility, inputs=key_grid_images_state, outputs=key_grid_visibility_outputs,
        )
        calib_time_slider.release(
            load_frame_at, inputs=[video_input, calib_time_slider],
            outputs=[calib_image, raw_image_state, points_state, detect_banner],
        ).then(
            _step2_corner_updates, inputs=points_state, outputs=corner_update_outputs,
        ).then(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard],
            outputs=calib_grid_outputs,
        ).then(
            _step2_results_view,
            inputs=[key_grid_images_state, key_grid_quality_state, key_grid_radio],
            outputs=key_grid_view_outputs,
        ).then(
            _step2_results_visibility, inputs=key_grid_images_state, outputs=key_grid_visibility_outputs,
        )
        preview_key_grid_btn.click(
            preview_key_grid,
            inputs=[video_input, raw_image_state, points_state, auto_refine_keyboard],
            outputs=[key_grid_images_state, key_grid_quality_state, key_grid_status],
        ).then(
            _step2_results_view,
            inputs=[key_grid_images_state, key_grid_quality_state, key_grid_radio],
            outputs=key_grid_view_outputs,
        ).then(
            _step2_results_visibility, inputs=key_grid_images_state, outputs=key_grid_visibility_outputs,
        )
        key_grid_radio.change(
            _select_key_grid_view, inputs=[key_grid_images_state, key_grid_radio],
            outputs=[key_grid_view, key_grid_legend],
        )
        # 點完第 4 個角自動觸發掃描＋預覽，不用使用者自己按按鈕；前 3 下點擊時
        # points 還沒滿 4 個，auto_calibrate_and_preview 內部會判斷、直接跳過
        # （只顯示「還沒點完」的提示），不會真的跑掃描，成本很低。
        calib_image.select(
            on_image_click, inputs=[raw_image_state, points_state], outputs=[calib_image, points_state],
        ).then(
            _step2_corner_updates, inputs=points_state, outputs=corner_update_outputs,
        ).then(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard],
            outputs=calib_grid_outputs,
        ).then(
            _step2_results_view,
            inputs=[key_grid_images_state, key_grid_quality_state, key_grid_radio],
            outputs=key_grid_view_outputs,
        ).then(
            _step2_results_visibility, inputs=key_grid_images_state, outputs=key_grid_visibility_outputs,
        )
        find_clear_frame_btn.click(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard],
            outputs=calib_grid_outputs,
        ).then(
            _step2_results_view,
            inputs=[key_grid_images_state, key_grid_quality_state, key_grid_radio],
            outputs=key_grid_view_outputs,
        ).then(
            _step2_results_visibility, inputs=key_grid_images_state, outputs=key_grid_visibility_outputs,
        )

        # ---- 第 3 頁：分析設定 → 跑完自動跳到第 4 頁看結果 ----
        # 跳到第 4 頁這個動作直接由 run_analysis 的回傳值驅動（見函式最後一個
        # 回傳值），不透過額外的 .then() 鏈——分析本身可能跑好幾分鐘，鏈越長
        # 越容易中間哪一環沒接上就不會跳頁，直接讓同一次 click 的輸出裡包含
        # 跳頁指令最可靠。
        #
        # analysis_status 這個提示訊息故意放在第 3 頁（分析設定）本身，不是
        # 第 4 頁——run_analysis 的輸出元件（summary_output 等）全部在第 4
        # 頁，使用者按下開始分析的當下人還在第 3 頁，如果沒有任何東西在
        # 「使用者看得到的這一頁」顯示「正在跑」，分析本身（手部追蹤＋模型
        # 推論，實測通常要幾分鐘）就會讓畫面看起來像卡住，即使後端正常在跑。
        #
        # 按下去立刻把 analyze_btn 設成 interactive=False、跑完才恢復：
        # 實測發現沒有這層防呆時，使用者因為看不到任何提示、以為第一次點擊
        # 沒生效而連點好幾次，會讓好幾次 run_analysis 同時在背景搶資源
        # （同時佔用 MediaPipe/模型，互相卡住），比單純「分析本身比較慢」
        # 更難排查——log 裡出現兩組「載入模型」的訊息就是這樣抓到的。
        advanced_settings_inputs = [min_confidence, top_n, auto_align_audio, auto_refine_keyboard]
        for comp in advanced_settings_inputs:
            comp.change(
                describe_advanced_settings, inputs=advanced_settings_inputs,
                outputs=advanced_settings_accordion,
            )

        run_analysis_outputs_map = {
            "early_warning": early_warning, "results_group": results_group, "no_data_group": no_data_group,
            "tabs": tabs, "audio_align_accordion": audio_align_accordion, "audio_align_body": audio_align_body,
            "key_grid_accordion": key_grid_accordion, "key_grid_body": key_grid_body,
            "low_confidence_banner": low_confidence_banner, "no_data_card": no_data_card,
            "summary_card": summary_card, "stat_cards": stat_cards, "advice_cards": advice_cards,
            "advice_jump_btn_1": advice_jump_btn_1, "advice_jump_btn_2": advice_jump_btn_2,
            "advice_jump_btn_3": advice_jump_btn_3,
            "advice_jump_time_1": advice_jump_time_1, "advice_jump_time_2": advice_jump_time_2,
            "advice_jump_time_3": advice_jump_time_3,
            "more_advice": more_advice, "sound_bars": sound_bars,
            "emotion_accordion": emotion_accordion, "emotion_body": emotion_body, "arousal_plot": arousal_plot,
            "score_methodology": score_methodology,
            "top_divergent_table": top_divergent_table, "top_divergent_raw": top_divergent_raw_state,
            "sound_divergent_table": sound_divergent_table, "sound_divergent_raw": sound_divergent_raw_state,
            "detail_table": detail_table,
            "practice_list_state": practice_list_state, "practice_radio": practice_radio,
            "safe_count_note": safe_count_note,
            "preview_video": preview_video, "preview_frame": preview_frame, "preview_caption": preview_caption,
        }
        run_analysis_outputs = [run_analysis_outputs_map[name] for name in RUN_ANALYSIS_OUTPUT_NAMES]

        analyze_btn.click(
            lambda: (
                gr.update(interactive=False),
                notice_html(
                    "info", "分析中，請稍候...",
                    "影片手部追蹤＋模型推論，通常需要幾分鐘，請不要重複點擊、也不要關閉或重新整理頁面，"
                    "跑完會自動跳到「看結果」分頁。",
                ),
            ),
            outputs=[analyze_btn, analysis_status],
        ).then(
            run_analysis,
            inputs=[
                video_input, midi_input, points_state, hand_size_mode, min_confidence, top_n,
                auto_align_audio, auto_refine_keyboard, target_emotion_dropdown,
            ],
            outputs=run_analysis_outputs,
        ).then(
            lambda: (gr.update(interactive=True), ""), outputs=[analyze_btn, analysis_status],
        )

        # ---- 第 4 頁：結果 ----
        back_btn_4.click(lambda: gr.Tabs(selected=2), outputs=tabs)
        new_analysis_btn.click(lambda: gr.Tabs(selected=0), outputs=tabs)
        back_to_step3_btn.click(lambda: gr.Tabs(selected=2), outputs=tabs)

        # 「先練這幾個地方」：選單跟「看完整表格」的兩份舊表格共用同一套
        # 「點一下→跳到那一刻畫面」互動（`jump_to_row` 只需要
        # hand/onset/midi_note/real_finger/model_finger，三邊的 raw 資料都有
        # 這些欄位）。
        def _on_practice_select(idx, practice_df, video_path):
            if idx is None or practice_df is None or len(practice_df) == 0:
                return gr.update(), None, ""
            return jump_to_row(video_path, practice_df.iloc[int(idx)])

        practice_radio.change(
            _on_practice_select, inputs=[practice_radio, practice_list_state, video_input],
            outputs=[preview_video, preview_frame, preview_caption],
        )
        top_divergent_table.select(
            on_divergent_row_select,
            inputs=[video_input, top_divergent_raw_state],
            outputs=[preview_video, preview_frame, preview_caption],
        )
        sound_divergent_table.select(
            on_divergent_row_select,
            inputs=[video_input, sound_divergent_raw_state],
            outputs=[preview_video, preview_frame, preview_caption],
        )

        # 建議卡「▶ 跳到時間點看影片」：`gr.HTML` 裡的純文字連結沒辦法觸發
        # Python callback，用隱藏的 `gr.Button`（CSS 偽裝成連結）接，時間值存在
        # 對應的 `gr.State` 裡，`render_advice_cards()` 已經決定好哪幾個要顯示。
        def _jump_to_time(video_path, t):
            if video_path is None or t is None:
                return gr.update(), None, ""
            frame = extract_frame_at(video_path, t)
            return gr.update(value=video_path, playback_position=t), frame, f"**{_format_timestamp(t)}**"

        advice_jump_btn_1.click(
            _jump_to_time, inputs=[video_input, advice_jump_time_1],
            outputs=[preview_video, preview_frame, preview_caption],
        )
        advice_jump_btn_2.click(
            _jump_to_time, inputs=[video_input, advice_jump_time_2],
            outputs=[preview_video, preview_frame, preview_caption],
        )
        advice_jump_btn_3.click(
            _jump_to_time, inputs=[video_input, advice_jump_time_3],
            outputs=[preview_video, preview_frame, preview_caption],
        )
    return demo


if __name__ == "__main__":
    import sys

    demo = build_app()
    if "--smoke-test" in sys.argv:
        print("Smoke test：確認 app 建得起來、啟動得了...")
        demo.launch(prevent_thread_lock=True, show_error=True, quiet=True, theme=APP_THEME, css=APP_CSS)
        import time

        time.sleep(2)
        demo.close()
        print("Smoke test 通過：app 成功啟動並關閉，沒有拋出例外。")
    else:
        demo.launch(theme=APP_THEME, css=APP_CSS)
