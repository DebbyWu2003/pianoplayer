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
import numpy as np
import pandas as pd

from key_grid_refine import black_key_correspondences, refine_calibration_for_frame, theoretical_black_notes
from keyboard_auto_detect import detect_keyboard_corners
from pianovam_finger_prototype import corners_from_meta
from pig_pipeline import HAND_SIZE_FACTORS
from pipeline import analyze
from visualize_key_grid import draw_key_grid_overlay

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


HAND_SIZE_CHOICES = hand_size_dropdown_choices()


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


def auto_detect_initial_points(frame_bgr: np.ndarray) -> tuple[list[tuple[float, float]], str]:
    """研究方向 3（鍵盤自動偵測，`keyboard_auto_detect.py`）接進網頁介面：
    影片載入／換校正畫面時自動跑一次，信心夠的話直接把 4 個角當起始猜測
    畫出來，使用者不用每次都從零點——這是「自動偵測＋手動微調」的折中
    方案，不是全自動取代手動：信心不足時老實回報、退回空白讓使用者從頭
    手動點，不勉強給一個可能錯的猜測（跟 `keyboard_auto_detect.py` 本身
    「偵測失敗就回傳 None」的設計一致）。

    回傳 (起始角點列表，可能是空的；狀態說明文字)。
    """
    result = detect_keyboard_corners(frame_bgr)
    if result["corners_px"] is None:
        return [], f"ℹ️ 自動偵測鍵盤角點信心不足（{result['error']}），請依序手動點擊四個角。"
    points = [(float(x), float(y)) for x, y in result["corners_px"]]
    return points, (
        f"✨ 已自動偵測鍵盤四角（信心 {result['confidence']:.2f}）。角點標錯的話，"
        "直接在畫面上點一下正確位置，系統會把離你點擊處最近的那個角移過去——"
        "不用全部重點；要整個重來請按「重新標記」。"
    )


def load_frame_at(video_path: str | None, seconds: float):
    if not video_path:
        return None, None, [], ""
    frame = extract_frame_at(video_path, seconds)
    if frame is None:
        return None, None, [], ""
    points, status = auto_detect_initial_points(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    display = draw_points(frame, points) if points else frame
    return display, frame, points, status


def load_first_frame(video_path: str | None):
    if not video_path:
        return None, None, [], gr.update(maximum=0, value=0), ""
    frame, t = find_first_usable_frame(video_path)
    if frame is None:
        return None, None, [], gr.update(maximum=0, value=0), ""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    points, status = auto_detect_initial_points(frame)
    display = draw_points(rgb, points) if points else rgb
    duration = get_video_duration(video_path)
    return display, rgb, points, gr.update(maximum=max(duration, t), value=t), status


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
    return raw_image, [], "🔄 已清空角點，請依序手動點擊「左上→右上→右下→左下」四個角。"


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
    all_no_change = (no_change,) * 6
    if video_path is None:
        return (*all_no_change, "請先上傳影片。")
    if len(points) != 4:
        return (
            *all_no_change,
            f"鍵盤校正還沒點完（目前 {len(points)}/4 個角，順序 左上→右上→右下→左下），"
            "點完第 4 個角之後會自動掃描、自動預覽，不用再按按鈕。",
        )

    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}
    corners_px = corners_from_meta(calibration)
    best_t, best_frame, best_score, expected = find_clearest_calibration_frame(video_path, corners_px)
    if best_frame is None:
        return (*all_no_change, "掃描失敗，讀不到這支影片的畫面。")

    calib_display = draw_points(best_frame, points)
    scan_note = (
        f"🔎 已自動掃描開頭 {CLEAR_FRAME_SCAN_SECONDS:.0f} 秒內的畫面，跳到 **{best_t:.1f} 秒**"
        f"（偵測到 {best_score}/{expected} 個黑鍵，分數越高代表鍵盤被擋住的程度越低；"
        "四個角點座標維持不變，角點本身沒點準的話要用「重新標記」清掉重點）。\n\n"
    )

    green, cyan, orange, preview_status = preview_key_grid(video_path, best_frame, points, auto_refine_keyboard)

    return calib_display, best_frame, gr.update(value=best_t), green, cyan, orange, scan_note + preview_status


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
    no_result = None, None, None, ""
    if video_path is None or raw_image is None:
        return no_result[0], no_result[1], no_result[2], "請先上傳影片、完成鍵盤校正。"
    if len(points) != 4:
        return no_result[0], no_result[1], no_result[2], f"鍵盤校正還沒點完（目前 {len(points)}/4 個角）。"

    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}
    corners_px = corners_from_meta(calibration)
    frame_bgr = cv2.cvtColor(raw_image, cv2.COLOR_RGB2BGR)

    key_x_ratio = None
    if auto_refine_keyboard:
        result = refine_calibration_for_frame(frame_bgr, corners_px)
        if result.get("error"):
            status = f"⚠️ 自動修正失敗，以下是未修正的理論模型（原因：{result['error']}）"
        else:
            key_x_ratio = result["refined_key_x_ratio"]
            status = (f"✅ 偵測到 {result['n_black_keys_detected']}/36 個黑鍵、"
                       f"{result['n_white_boundaries_used']}/51 個可信白鍵邊界，下面是修正後的鍵位格線。")
    else:
        status = "目前「自動修正鍵盤切分誤差」沒有開啟，以下是未修正的理論模型。"

    def render(elements):
        img = draw_key_grid_overlay(frame_bgr, corners_px, key_x_ratio=key_x_ratio, elements=elements)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    green = render({"white_centers", "c_markers", "corners"})
    cyan = render({"boundaries", "c_markers", "corners"})
    orange = render({"black_centers", "c_markers", "corners"})

    return green, cyan, orange, f"{status}\n\n{KEY_GRID_LEGEND}"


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


def on_divergent_row_select(video_path, raw_df: pd.DataFrame, evt: gr.SelectData):
    """使用者點「最偏離的音符」表格裡的某一列時，不要只留一個文字時間戳
    讓他自己去影片裡找——直接把那一刻的畫面截出來，並讓下面的預覽影片跳到
    那個時間點播放，點了就看得到，不用自己慢慢滑。
    """
    no_change = gr.update()
    if video_path is None or raw_df is None or len(raw_df) == 0:
        return no_change, None, "先點一下「最偏離的音符」表格裡的某一列，就會顯示那一刻的畫面。"

    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if row_idx is None or row_idx >= len(raw_df):
        return no_change, None, ""

    row = raw_df.iloc[row_idx]
    onset = float(row["onset"])
    frame = extract_frame_at(video_path, onset)
    timestamp = f"{int(onset // 60)}:{onset % 60:05.2f}"
    caption = (
        f"**🎯 影片時間 {timestamp}**（{row['hand']} 手／MIDI 音高 {row['midi_note']}）\n\n"
        f"你彈的是 **{row['real_finger']}** 指，AI 建議 **{row['model_finger']}** 指"
        f"（負擔差 {row['cost_diff']:+.2f}）。下方預覽影片已經跳到這個時間點。"
    )
    return gr.update(value=video_path, playback_position=onset), frame, caption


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
    """
    if audio_align.get("error"):
        return (
            f"#### 🎧 影片與 MIDI 的時間對齊\n"
            f"⚠️ 沒能自動對齊（原因：{audio_align['error']}），這次分析是用「假設影片跟 MIDI "
            f"本來就同步」算出來的。如果你的影片跟 MIDI 沒有剪到同一個起始點，以下結果可能不準——"
            f"建議重新剪輯對齊，或確認影片真的錄到聲音後再試一次。\n\n"
        )
    offset = audio_align["offset_seconds"]
    confidence = audio_align["confidence"]
    if abs(offset) < 0.05:
        offset_sentence = "幾乎完全同步（時間差小於 0.05 秒）"
    else:
        direction = "MIDI 比影片晚開始" if offset > 0 else "MIDI 比影片早開始"
        offset_sentence = f"{direction}，差了 **{abs(offset):.2f} 秒**，已經自動校正"
    low_confidence_note = (
        "\n> ⚠️ 信心分數偏低，這次自動對齊的結果可能不太可靠（常見原因：影片音量太小、"
        "環境噪音大、或曲子重複性高導致系統找錯對齊點）。建議核對分析結果是否合理，"
        "不合理的話可以改回手動剪輯對齊。\n" if confidence < AUDIO_ALIGN_LOW_CONFIDENCE_THRESHOLD else ""
    )
    return (
        f"#### 🎧 影片與 MIDI 的時間對齊\n"
        f"系統比對了影片的聲音跟 MIDI 的音符時間：{offset_sentence}。\n"
        f"<details><summary>📐 進階：信心分數 {confidence:.1f}（相對比較用，不是絕對門檻）</summary>\n\n"
        f"分數是「對齊結果比其他候選時間點明顯多少」的統計量，數字越大代表這次對齊越明確可信，"
        f"沒有固定的「及格分數」，只能跟同一份分析裡的其他次結果比較。\n\n</details>\n"
        f"{low_confidence_note}\n"
    )


def describe_key_grid_refine(key_grid_refine: dict) -> str:
    """把 `pipeline.analyze()` 回傳的 `key_grid_refine` 診斷資訊換成一般
    使用者看得懂的說明。驗證數字見 `validate_key_grid_refine.py`：在完全
    獨立、沒參與修正曲線擬合的驗證集上，平均誤差降低 47~48%。
    """
    if key_grid_refine.get("error"):
        return (
            f"#### 📐 鍵盤切分修正\n"
            f"⚠️ 沒能自動修正（原因：{key_grid_refine['error']}），這次分析用的是原本的理論鍵位模型"
            f"（4 角校正 + 假設白鍵等距排列）。最低音／最高音附近的指法判斷可能略為不準，"
            f"中段鍵位通常不受影響。\n\n"
        )
    n_black = key_grid_refine["n_black_keys_detected"]
    n_white = key_grid_refine["n_white_boundaries_used"]
    cv_error_keywidths = key_grid_refine["cv_error"] / (1 / 51)
    return (
        f"#### 📐 鍵盤切分修正\n"
        f"系統從校正畫面自動抓到 **{n_black}/36** 個黑鍵、**{n_white}/51** 個可信的白鍵邊界位置，"
        f"用來修正理論鍵位模型（原本假設鍵盤是理想的等距排列，跟實際拍攝畫面會有小落差，"
        f"尤其在最低音／最高音附近，或被手/物品局部遮住的地方）。\n"
        f"<details><summary>📐 進階：修正後誤差約 {cv_error_keywidths:.2f} 個琴鍵寬（held-out 驗證）</summary>\n\n"
        f"這是用一部分偵測到的鍵位資料擬合修正曲線、另一部分沒參與擬合的資料拿來測試算出來的誤差，"
        f"不是訓練集自己評分自己。完整的獨立驗證（跟擬合用資料完全不同的驗證集）顯示修正後平均誤差"
        f"比修正前降低 47~48%，細節見 `validate_key_grid_refine.py`。\n\n</details>\n\n"
    )


def run_analysis(video_path, midi_path, points, hand_size_mode, min_confidence, top_n, auto_align_audio, auto_refine_keyboard):
    empty_raw = pd.DataFrame()
    if video_path is None or midi_path is None:
        return "請先上傳影片跟 MIDI 檔。", None, None, empty_raw, gr.update()
    if len(points) != 4:
        return (
            f"鍵盤校正還沒點完（目前 {len(points)}/4 個角，順序 左上→右上→右下→左下）。",
            None, None, empty_raw, gr.update(),
        )

    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}

    result = analyze(
        video_path, midi_path, calibration,
        hand_size_mode=hand_size_mode if hand_size_mode != "auto" else "auto",
        min_confidence=min_confidence, top_n=int(top_n),
        auto_align_audio=auto_align_audio,
        auto_refine_keyboard=auto_refine_keyboard,
    )
    align_md = describe_audio_align(result["audio_align"])
    key_grid_md = describe_key_grid_refine(result["key_grid_refine"])
    summary = result["summary"]
    if summary["n_transitions"] == 0:
        return (
            f"分析完成，但沒有足夠的高信心音符可以比對（可能是影片太短，或手部偵測不到）。\n\n{align_md}\n{key_grid_md}",
            None, None, empty_raw, gr.Tabs(selected=3),
        )

    pct = summary.get("cost_diff_pct")
    reach_diff = summary.get("reach_diff_cm_mean")
    match_rate = summary["match_rate"]
    n_trans = summary["n_transitions"]

    # 兩個方向詞永遠明講「AI 建議 vs 你的彈法」，不要只留「費力/省力」讓人
    # 猜不出來是在跟誰比——這是使用者實際回報看不懂的地方，之前的版本漏講
    # 了比較對象。
    pct_verdict = (
        f"AI 建議的指法整體上比你的彈法**{'費力' if pct and pct > 0 else '省力'} {abs(pct):.1f}%**"
        if pct is not None else "沒有足夠資料換算省力程度"
    )
    reach_sentence = (
        f"平均每次換手指，你彈奏時手指移動了 {summary['reach_real_cm_mean']:.2f} cm，"
        f"AI 建議的指法則需要移動 {summary['reach_model_cm_mean']:.2f} cm"
        f"（差 {reach_diff:+.2f} cm）"
    )

    headline = f"## 🎹 {pct_verdict}\n\n{reach_sentence}。\n"
    if pct is not None and reach_diff is not None and (reach_diff > 0) != (pct > 0):
        headline += (
            "\n> 💡 **小提醒：這兩句話從不同角度算省力程度，方向有時會不一致，是正常的**\n"
            "> - 「手指移動了多少 cm」只單純看距離。\n"
            "> - 「整體省力/費力 %」還多算了手指力氣強弱跟彈奏速度，看的東西更全面。\n"
            "> - 兩者本來就評不同的事，資料筆數不多時又容易有統計雜訊，方向對不上**不代表分析有錯**——"
            "建議多錄幾次一起看，結論會更穩。\n"
        )

    # 手掌大小：換算成公分讓使用者有具體感，同時給最接近的固定尺寸標籤
    # （XXS~XXL），方便使用者下次直接在上方選單選這個尺寸，不用每次等自動估計。
    left_hf, right_hf = summary["hf_by_hand"]["Left"], summary["hf_by_hand"]["Right"]
    left_size, right_size = nearest_hand_size_label(left_hf), nearest_hand_size_label(right_hf)
    left_cm, right_cm = left_hf * HF_TO_CM, right_hf * HF_TO_CM

    summary_md = (
        f"### 分析結果\n\n"
        f"{headline}\n"
        f"---\n\n"
        f"{align_md}\n"
        f"{key_grid_md}\n"
        f"#### 🖐️ 你彈的手指，跟 AI 建議的手指有多像？\n"
        f"這段影片裡，AI 建議的手指和你實際彈奏用的手指，**完全一樣的比例是 "
        f"{match_rate:.1%}**（每 10 個音符大約有 {match_rate * 10:.0f} 個一樣）。\n"
        f"共比對了 {n_trans} 次「換手指」的動作（信心不夠高、判斷不準的音符不列入計算，避免誤判拉低可信度）。\n\n"
        f"#### ✋ 你的手掌大小\n"
        f"系統從影片量出：你左手拇指到小指張開大約 **{left_cm:.1f} cm**（最接近 **{left_size}** 尺寸）、"
        f"右手大約 **{right_cm:.1f} cm**（最接近 **{right_size}** 尺寸）。\n"
        f"下次分析同一雙手，可以直接在上面「4. 手掌大小」選單選這個尺寸，不用每次都等自動估計。\n\n"
        f"<details><summary>📐 進階：這些「省力分數」是怎麼算出來的？（一般使用者可以忽略，點開看細節）</summary>\n\n"
        f"這個分數是用來比較「哪種指法比較輕鬆」的參考值，同時考慮了距離、手指力氣強弱、彈奏速度，"
        f"所以**沒有實際單位**（不是公分、也不是秒），只能在**同一份分析報告裡**互相比大小，"
        f"不能拿來跟別份影片的分析結果比較。\n\n"
        f"原始數字：真實彈法 {summary['cost_real_mean']:.2f}／"
        f"模型建議 {summary['cost_model_mean']:.2f}／差值 {summary['cost_diff_mean']:+.2f}"
        f"\n\n</details>\n"
    )
    # 留一份沒改過欄位名、保留原始 onset 數字（秒）的版本給「點表格列跳轉
    # 影片」那個互動用——顯示用的 top_df 會把 onset 換成「分:秒」字串、欄位
    # 名換成中文，沒辦法再拿來精確定位影片時間，所以兩份要分開留。
    top_df_raw = result["top_divergent"].copy()
    top_df_display = top_df_raw.copy()
    if len(top_df_display):
        top_df_display["時間"] = top_df_display["onset"].apply(lambda s: f"{int(s // 60)}:{s % 60:05.2f}")
        top_df_display = top_df_display[["時間", "hand", "midi_note", "real_finger", "model_finger", "cost_diff"]]
        top_df_display.columns = ["影片時間", "手", "MIDI音高", "真實指法", "建議指法", "負擔差"]

    return summary_md, top_df_display, result["detail"], top_df_raw, gr.Tabs(selected=3)


# 粉彩、圓角、友善字體——讓介面看起來柔和一點，不是冷冰冰的工程工具。
APP_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.sky,
    secondary_hue=gr.themes.colors.cyan,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Nunito"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    button_large_radius="999px",
    button_small_radius="999px",
    block_radius="20px",
    block_shadow="0 4px 16px rgba(0,0,0,0.06)",
)

APP_CSS = """
.gradio-container {
    background: linear-gradient(135deg, #eafbff 0%, #e4f3ff 100%) !important;
}
.step-card {
    background: white !important;
    border-radius: 20px !important;
    padding: 16px !important;
    margin-bottom: 14px !important;
    box-shadow: 0 4px 16px rgba(0,0,0,0.06) !important;
}
/* 分頁標籤只當「目前在第幾頁」的指示燈，不給使用者直接點擊跳頁——只能用
   頁面裡的「上一步／下一步」按鈕導覽。故意只用 CSS 擋點擊（不是用 Gradio
   TabItem 的 interactive=False），因為 interactive=False 連「上一步／下一步」
   按鈕觸發的 gr.Tabs(selected=...) 程式化跳頁也一起擋掉了（實測發現：按
   下一步沒反應，點完影片卡在第一頁進不去鍵盤校正），CSS 的 pointer-events
   只擋瀏覽器滑鼠事件，不影響 Gradio 自己的狀態更新，兩者不能用同一招。 */
.tab-nav button, [role="tablist"] button {
    pointer-events: none !important;
    cursor: default !important;
}
"""


def validate_page1(video_path, midi_path):
    """第 1 頁「下一步」：沒上傳齊影片＋MIDI 就不讓過，顯示提示、留在原頁。"""
    if video_path is None or midi_path is None:
        return gr.update(), "⚠️ 請先上傳影片跟 MIDI 檔，才能繼續下一步。"
    return gr.Tabs(selected=1), ""


def validate_page2(points):
    """第 2 頁「下一步」：鍵盤校正沒點完 4 個角就不讓過。"""
    if len(points) != 4:
        return gr.update(), f"⚠️ 鍵盤校正還沒點完（目前 {len(points)}/4 個角，順序 左上→右上→右下→左下），請先點完再繼續。"
    return gr.Tabs(selected=2), ""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="🎹 指法小教練") as demo:
        gr.Markdown(
            "# 🎹 指法小教練\n"
            "上傳你彈奏的影片（正上方俯拍、看得到完整 88 鍵）跟對應的 MIDI 檔，"
            "系統會比對「你實際彈的手指」跟「AI 建議的手指」，告訴你兩種彈法誰比較輕鬆、差在哪裡。\n"
            "照著下面 4 個分頁依序做：上傳 → 鍵盤校正 → 分析設定 → 看結果。\n\n"
            "想照難度循序漸進練習？👉 <a href=\"http://127.0.0.1:7861\" target=\"_blank\">前往循序漸進學習系統</a>"
            "（需要先另外啟動 `learning_app.py`）"
        )
        points_state = gr.State([])
        raw_image_state = gr.State(None)  # 沒被畫過點的乾淨原始影格，reset/重畫都從這裡取用
        top_divergent_raw_state = gr.State(pd.DataFrame())  # 保留原始 onset 秒數，給點列跳轉用

        with gr.Tabs() as tabs:
            with gr.TabItem("① 上傳影片與 MIDI", id=0):
                with gr.Group(elem_classes="step-card"):
                    with gr.Row():
                        video_input = gr.Video(label="📹 上傳影片")
                        midi_input = gr.File(label="🎵 上傳 MIDI 檔", file_types=[".mid", ".midi"])
                page1_warning = gr.Markdown()
                next_btn_1 = gr.Button("下一步：鍵盤校正 →", variant="primary")

            with gr.TabItem("② 鍵盤校正", id=1):
                with gr.Group(elem_classes="step-card"):
                    gr.Markdown("### 📍 依序點擊「左上→右上→右下→左下」四個角")
                    with gr.Row():
                        calib_image = gr.Image(label="點擊鍵盤四角", interactive=False)
                        reset_btn = gr.Button("🔄 重新標記")
                    calib_auto_status = gr.Markdown()
                    calib_time_slider = gr.Slider(
                        0, 1, value=0, step=0.1,
                        label="🎞️ 校正畫面的時間點（秒）",
                        info="系統會自動跳過一開始的黑畫面；如果畫面還是看不到鍵盤（手擋住、角度還沒拍好等），"
                        "拖這個滑桿換一個時間點的畫面再校正。",
                    )
                    gr.Markdown(
                        "點完第 4 個角之後，系統會**自動**掃描開頭幾秒找一個鍵盤沒被擋住（例如還在擺手機/"
                        "樂譜）的畫面、並預覽鍵盤切分結果，不用自己按按鈕。下面兩個按鈕是手動重跑用的"
                        "（例如改用滑桿調過畫面之後，想重新掃描/預覽一次）。"
                    )
                    find_clear_frame_btn = gr.Button("🔎 重新掃描更清楚的畫面＋預覽")
                    preview_key_grid_btn = gr.Button("🔍 只重新預覽（不重新掃描）")
                    key_grid_status = gr.Markdown()
                    with gr.Row():
                        key_grid_green = gr.Image(label="🟢 白鍵中心", interactive=False)
                        key_grid_cyan = gr.Image(label="🔵 白鍵邊界", interactive=False)
                        key_grid_orange = gr.Image(label="🟠 黑鍵中心", interactive=False)
                page2_warning = gr.Markdown()
                with gr.Row():
                    back_btn_2 = gr.Button("← 上一步")
                    next_btn_2 = gr.Button("下一步：分析設定 →", variant="primary")

            with gr.TabItem("③ 分析設定", id=2):
                with gr.Group(elem_classes="step-card"):
                    with gr.Row():
                        hand_size_mode = gr.Dropdown(
                            HAND_SIZE_CHOICES, value="auto",
                            label="✋ 手掌大小",
                            info="auto 會自動從影片估計；分析完後下方會告訴你估計出的實際公分跟尺寸，下次可以直接選，不用再等。",
                        )
                        min_confidence = gr.Slider(
                            0.5, 1.0, value=0.8, step=0.05,
                            label="🔍 信心門檻",
                            info="系統判斷『這個音是哪根手指彈的』有多確定，要超過這個門檻才拿來比對。"
                            "調高＝只用很有把握的音符，比對次數變少但更準；調低＝比對次數變多，但可能混入誤判。新手用預設值就好。",
                        )
                        top_n = gr.Slider(
                            5, 30, value=15, step=1,
                            label="📋 列出前 N 個最偏離的音符",
                            info="結果會列出「你跟 AI 建議差最多」的音符，方便你快速找到最值得注意的地方。",
                        )
                    with gr.Row():
                        auto_align_audio = gr.Checkbox(
                            value=True,
                            label="🎧 自動對齊影片音軌與 MIDI 時間",
                            info="開啟後系統會比對影片的聲音跟 MIDI 音符時間，自動抓出兩者的時間差，"
                            "不用自己剪片剪到同一個起始點。影片要錄到聲音才能用；偵測失敗會自動退回"
                            "「假設兩者已經同步」、不會中斷分析，結果裡會說明對齊得好不好。",
                        )
                        auto_refine_keyboard = gr.Checkbox(
                            value=True,
                            label="📐 自動修正鍵盤切分誤差",
                            info="開啟後系統會從校正畫面自動偵測真實黑鍵位置，修正鍵盤幾何模型在最低音/"
                            "最高音附近的系統性誤差（驗證後平均誤差降低約 36~54%）。黑鍵被擋住偵測不到時"
                            "會自動退回原本的模型，不會中斷分析。",
                        )
                with gr.Row():
                    back_btn_3 = gr.Button("← 上一步")
                    analyze_btn = gr.Button("✨ 開始分析", variant="primary")
                analysis_status = gr.Markdown()

            with gr.TabItem("④ 分析結果", id=3):
                with gr.Group(elem_classes="step-card"):
                    summary_output = gr.Markdown()
                    top_divergent_output = gr.Dataframe(label="📊 最偏離的音符")
                    gr.Markdown("👆 **點表格裡任何一列**，下面會直接顯示那一刻的畫面、並把預覽影片跳到那個時間點——不用自己在影片裡慢慢找。")
                    with gr.Row():
                        preview_frame = gr.Image(label="📸 那一刻的畫面", interactive=False)
                        preview_video = gr.Video(label="🎯 預覽（已跳到選中的時間點）", interactive=False)
                    preview_caption = gr.Markdown()
                detail_output = gr.Dataframe(label="逐音符明細", visible=False)
                back_btn_4 = gr.Button("← 回到分析設定")

        # ---- 分頁導覽 ----
        next_btn_1.click(validate_page1, inputs=[video_input, midi_input], outputs=[tabs, page1_warning])
        back_btn_2.click(lambda: (gr.Tabs(selected=0), ""), outputs=[tabs, page1_warning])
        next_btn_2.click(validate_page2, inputs=points_state, outputs=[tabs, page2_warning])
        back_btn_3.click(lambda: (gr.Tabs(selected=1), ""), outputs=[tabs, page2_warning])
        back_btn_4.click(lambda: gr.Tabs(selected=2), outputs=tabs)

        calib_grid_outputs = [
            calib_image, raw_image_state, calib_time_slider,
            key_grid_green, key_grid_cyan, key_grid_orange, key_grid_status,
        ]

        # ---- 第 1 頁：上傳 ----
        video_input.change(
            load_first_frame, inputs=video_input,
            outputs=[calib_image, raw_image_state, points_state, calib_time_slider, calib_auto_status],
        ).then(
            # 自動偵測如果信心夠、4 個角已經填好了，直接接著掃清楚畫面＋預覽鍵位格線，
            # 不用逼使用者手動點一下才觸發；`auto_calibrate_and_preview` 內部本來就會在
            # 角點不滿 4 個時直接跳過（只顯示提示），所以這裡無條件接上是安全的。
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard],
            outputs=calib_grid_outputs,
        )

        # ---- 第 2 頁：鍵盤校正 ----
        reset_btn.click(reset_points, inputs=raw_image_state, outputs=[calib_image, points_state, calib_auto_status])
        calib_time_slider.release(
            load_frame_at, inputs=[video_input, calib_time_slider],
            outputs=[calib_image, raw_image_state, points_state, calib_auto_status],
        ).then(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard],
            outputs=calib_grid_outputs,
        )
        preview_key_grid_btn.click(
            preview_key_grid,
            inputs=[video_input, raw_image_state, points_state, auto_refine_keyboard],
            outputs=[key_grid_green, key_grid_cyan, key_grid_orange, key_grid_status],
        )
        # 點完第 4 個角自動觸發掃描＋預覽，不用使用者自己按按鈕；前 3 下點擊時
        # points 還沒滿 4 個，auto_calibrate_and_preview 內部會判斷、直接跳過
        # （只顯示「還沒點完」的提示），不會真的跑掃描，成本很低。
        calib_image.select(
            on_image_click, inputs=[raw_image_state, points_state], outputs=[calib_image, points_state],
        ).then(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard],
            outputs=calib_grid_outputs,
        )
        find_clear_frame_btn.click(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard],
            outputs=calib_grid_outputs,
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
        analyze_btn.click(
            lambda: (
                gr.update(interactive=False),
                "⏳ **分析中，請稍候...**（影片手部追蹤＋模型推論，通常需要幾分鐘，"
                "請不要重複點擊、也不要關閉或重新整理頁面，跑完會自動跳到「分析結果」分頁）",
            ),
            outputs=[analyze_btn, analysis_status],
        ).then(
            run_analysis,
            inputs=[video_input, midi_input, points_state, hand_size_mode, min_confidence, top_n, auto_align_audio, auto_refine_keyboard],
            outputs=[summary_output, top_divergent_output, detail_output, top_divergent_raw_state, tabs],
        ).then(
            lambda: (gr.update(interactive=True), ""), outputs=[analyze_btn, analysis_status],
        ).then(
            lambda: (None, gr.update(value=None), ""),
            outputs=[preview_frame, preview_video, preview_caption],
        )

        # ---- 第 4 頁：結果 ----
        top_divergent_output.select(
            on_divergent_row_select,
            inputs=[video_input, top_divergent_raw_state],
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
