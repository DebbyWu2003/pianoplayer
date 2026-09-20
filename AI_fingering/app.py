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

from pig_pipeline import HAND_SIZE_FACTORS
from pipeline import analyze

CORNER_LABELS = ["LT", "RT", "RB", "LB"]
HAND_SIZE_CHOICES = ["auto"] + sorted(HAND_SIZE_FACTORS, key=HAND_SIZE_FACTORS.get)


def nearest_hand_size_label(hf: float) -> str:
    """給自動估計出來的 hf，找 `HAND_SIZE_FACTORS` 裡最接近的固定尺寸標籤
    （XXS~XXL），方便使用者下次直接選這個尺寸，不用每次都等自動估計。
    """
    return min(HAND_SIZE_FACTORS, key=lambda label: abs(HAND_SIZE_FACTORS[label] - hf))


def load_first_frame(video_path: str | None):
    if not video_path:
        return None, None, []
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None, None, []
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return rgb, rgb, []


def on_image_click(raw_image: np.ndarray, points: list, evt: gr.SelectData):
    """`raw_image` 是 `raw_image_state` 存的乾淨原始影格，不是畫面上目前顯示、
    已經畫過點的 `calib_image`——每次點擊都要在乾淨影格上重畫全部的點，不能
    疊加在上一次畫過的圖上，否則 `reset_points` 清空點列表後，舊的圓點還是
    會留在畫面上（因為畫面顯示的圖本身已經被畫過、回不去乾淨版本）。
    """
    if raw_image is None:
        return raw_image, points
    if len(points) >= 4:
        return draw_points(raw_image, points), points
    points = points + [(float(evt.index[0]), float(evt.index[1]))]
    return draw_points(raw_image, points), points


def draw_points(image: np.ndarray, points: list) -> np.ndarray:
    canvas = image.copy()
    for i, (x, y) in enumerate(points):
        cv2.circle(canvas, (int(x), int(y)), 8, (255, 0, 0), -1)
        label = CORNER_LABELS[i] if i < len(CORNER_LABELS) else "?"
        cv2.putText(canvas, label, (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    if len(points) >= 2:
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=len(points) == 4, color=(0, 200, 0), thickness=2)
    return canvas


def reset_points(raw_image: np.ndarray | None):
    return raw_image, []


def run_analysis(video_path, midi_path, points, hand_size_mode, min_confidence, top_n):
    if video_path is None or midi_path is None:
        return "請先上傳影片跟 MIDI 檔。", None, None
    if len(points) != 4:
        return f"鍵盤校正還沒點完（目前 {len(points)}/4 個角，順序 LT→RT→RB→LB）。", None, None

    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}

    result = analyze(
        video_path, midi_path, calibration,
        hand_size_mode=hand_size_mode if hand_size_mode != "auto" else "auto",
        min_confidence=min_confidence, top_n=int(top_n),
    )
    summary = result["summary"]
    if summary["n_transitions"] == 0:
        return "分析完成，但沒有足夠的高信心音符可以比對（可能是影片太短，或手部偵測不到）。", None, None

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
            "\n> ⚠️ 這兩個角度的方向剛好不一致：純看「移動距離」是一種說法，"
            "但「省力百分比」還多考慮了手指力量強弱跟彈奏速度，兩者評的是不同東西；"
            "差異本身很小、可比對的次數也不多時，兩種算法對不上是正常的統計雜訊，"
            "不代表分析有錯，建議多看幾筆錄音、别只看單一筆的方向。\n"
        )

    # 手掌大小：除了自動估計出來的 hf 原始值，也換算成最接近的固定尺寸標籤
    # （XXS~XXL），方便使用者下次直接在上方選單選這個尺寸，不用每次等自動估計。
    left_hf, right_hf = summary["hf_by_hand"]["Left"], summary["hf_by_hand"]["Right"]
    left_size, right_size = nearest_hand_size_label(left_hf), nearest_hand_size_label(right_hf)

    summary_md = (
        f"### 分析結果\n\n"
        f"{headline}\n"
        f"---\n\n"
        f"#### 你彈的手指，跟 AI 建議的手指有多像？\n"
        f"這段影片裡，AI 建議的手指和你實際彈奏用的手指，**完全一樣的比例是 "
        f"{match_rate:.1%}**（每 10 個音符大約有 {match_rate * 10:.0f} 個一樣）。\n"
        f"共比對了 {n_trans} 次「換手指」的動作（信心不夠高、判斷不準的音符不列入計算，避免誤判拉低可信度）。\n\n"
        f"#### 你的手掌大小\n"
        f"系統從影片自動估計：左手最接近 **{left_size}** 尺寸（hf={left_hf:.2f}）、"
        f"右手最接近 **{right_size}** 尺寸（hf={right_hf:.2f}）。"
        f"下次分析同一雙手，可以直接在上面的選單選這個尺寸，不用每次都等自動估計。\n\n"
        f"<details><summary>研究用的原始分數（一般使用者可以忽略）</summary>\n\n"
        f"無單位的移動成本分數——真實彈法 {summary['cost_real_mean']:.2f}／"
        f"模型建議 {summary['cost_model_mean']:.2f}／差值 {summary['cost_diff_mean']:+.2f}"
        f"（這個分數同時考慮了距離、手指力量強弱、彈奏速度，數字本身沒有校準單位，只能相對比較）"
        f"\n\n</details>\n"
    )
    top_df = result["top_divergent"].copy()
    if len(top_df):
        top_df["時間"] = top_df["onset"].apply(lambda s: f"{int(s // 60)}:{s % 60:05.2f}")
        top_df = top_df[["時間", "hand", "midi_note", "real_finger", "model_finger", "cost_diff"]]
        top_df.columns = ["影片時間", "手", "MIDI音高", "真實指法", "建議指法", "負擔差"]

    return summary_md, top_df, result["detail"]


def build_app() -> gr.Blocks:
    with gr.Blocks(title="指法比對系統（雛形）") as demo:
        gr.Markdown(
            "# 指法比對系統（Phase 9 雛形）\n"
            "上傳你彈奏的影片（正上方俯拍、看得到完整 88 鍵）跟對應的 MIDI 檔，"
            "標一次鍵盤四個角，就能拿到「你的指法 vs AI 建議指法」的比對報告。"
        )
        points_state = gr.State([])
        raw_image_state = gr.State(None)  # 沒被畫過點的乾淨原始影格，reset/重畫都從這裡取用

        with gr.Row():
            video_input = gr.Video(label="1. 上傳影片")
            midi_input = gr.File(label="2. 上傳 MIDI 檔", file_types=[".mid", ".midi"])

        gr.Markdown("### 3. 鍵盤校正：依序點擊「左上→右上→右下→左下」四個角")
        with gr.Row():
            calib_image = gr.Image(label="點擊鍵盤四角", interactive=False)
            reset_btn = gr.Button("重新標記")

        video_input.change(load_first_frame, inputs=video_input, outputs=[calib_image, raw_image_state, points_state])
        calib_image.select(on_image_click, inputs=[raw_image_state, points_state], outputs=[calib_image, points_state])
        reset_btn.click(reset_points, inputs=raw_image_state, outputs=[calib_image, points_state])

        with gr.Row():
            hand_size_mode = gr.Dropdown(
                HAND_SIZE_CHOICES, value="auto",
                label="4. 手掌大小（auto=從影片自動估計；分析完可以看下方建議尺寸，下次直接選）",
            )
            min_confidence = gr.Slider(0.5, 1.0, value=0.8, step=0.05, label="信心門檻")
            top_n = gr.Slider(5, 30, value=15, step=1, label="列出前 N 個最偏離的音符")

        analyze_btn = gr.Button("5. 開始分析", variant="primary")
        summary_output = gr.Markdown()
        top_divergent_output = gr.Dataframe(label="最偏離的音符")
        detail_output = gr.Dataframe(label="逐音符明細", visible=False)

        analyze_btn.click(
            run_analysis,
            inputs=[video_input, midi_input, points_state, hand_size_mode, min_confidence, top_n],
            outputs=[summary_output, top_divergent_output, detail_output],
        )
    return demo


if __name__ == "__main__":
    import sys

    demo = build_app()
    if "--smoke-test" in sys.argv:
        print("Smoke test：確認 app 建得起來、啟動得了...")
        demo.launch(prevent_thread_lock=True, show_error=True, quiet=True)
        import time

        time.sleep(2)
        demo.close()
        print("Smoke test 通過：app 成功啟動並關閉，沒有拋出例外。")
    else:
        demo.launch()
