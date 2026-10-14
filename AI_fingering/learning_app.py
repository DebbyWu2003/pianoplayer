"""方向 2 Phase 5：把 Phase 1-4（難度分數、分級、練習內容、過關判定）
串成一個使用者能操作的網頁介面，並記住練到哪裡（跨 session 持久化）。

背景
----
`docs/advisor_tasks_report_2026-10-14.md`「方向 2」Phase 5 規劃：獨立的
Gradio app，**不碰 `app.py` 本身一行程式碼**（避免影響它已經測過、使用者
確認過能用的既有 4 頁精靈流程），但鍵盤校正/上傳的互動邏輯**直接 import
`app.py` 已經做好、測過的函式重用**，不重寫一套新的點擊校正邏輯。

用法
----
  python learning_app.py                  # 啟動網頁介面（http://127.0.0.1:7861）
  python learning_app.py --smoke-test     # 只確認 app 建得起來、啟動得了
"""

from __future__ import annotations

import glob
import os
import shutil
import time

import gradio as gr
import pandas as pd

from app import (
    APP_CSS,
    APP_THEME,
    CORNER_LABELS,
    HAND_SIZE_CHOICES,
    auto_detect_initial_points,
    draw_points,
    load_first_frame,
    load_frame_at,
    on_image_click,
    reset_points,
)
from learning_gate import evaluate_attempt
from learning_progress import (
    STATUS_LOCKED,
    load_progress,
    mark_passed,
    piece_status,
    progress_summary,
    save_progress,
)
from piece_difficulty import list_pig_pieces
from piece_practice_view import load_and_annotate, render_piano_roll
from transcribe_notes import transcribe_pig_piece

TIERS_CSV = os.path.join(os.path.dirname(__file__), "piece_tiers.csv")
PREVIEW_DIR = os.path.join(os.path.dirname(__file__), "learning_app_previews")
TABLE_COLUMNS = ["編號", "作曲家", "曲名", "難度層", "狀態"]


def load_tiers() -> pd.DataFrame:
    return pd.read_csv(TIERS_CSV)


def build_piece_table(state: dict | None = None) -> pd.DataFrame:
    state = state or load_progress()
    tiers_df = load_tiers()
    df = tiers_df[["piece_id", "composer", "title", "tier_label"]].copy()
    df["狀態"] = piece_status(tiers_df, state)
    df.columns = TABLE_COLUMNS
    return df


def refresh_piece_list():
    state = load_progress()
    tiers_df = load_tiers()
    return build_piece_table(state), f"### 📊 {progress_summary(tiers_df, state)}"


def on_piece_select(df: pd.DataFrame, evt: gr.SelectData):
    row = df.iloc[evt.index[0]]
    piece_id = int(row["編號"])
    status = row["狀態"]
    info = f"**[{piece_id}] {row['作曲家']} - {row['曲名']}**（{row['難度層']}，{status}）"

    if status == STATUS_LOCKED:
        return piece_id, None, info + "\n\n🔒 還沒解鎖，先完成前面已解鎖的曲子。", gr.update(interactive=False)

    pieces = list_pig_pieces()
    match = next((p for p in pieces if p["piece_id"] == piece_id), None)
    if match is None:
        return piece_id, None, info + "\n\n⚠️ 找不到這首曲子的資料檔。", gr.update(interactive=False)

    os.makedirs(PREVIEW_DIR, exist_ok=True)
    preview_path = os.path.join(PREVIEW_DIR, f"{piece_id}.png")
    hands = load_and_annotate(match["file_path"])
    render_piano_roll(hands, preview_path, title=f"{row['作曲家']} - {row['曲名']}")
    return piece_id, preview_path, info, gr.update(interactive=True)


def on_generate_score(piece_id: int | None):
    if piece_id is None:
        return None, "請先選一首曲子。"
    result = transcribe_pig_piece(piece_id, None, PREVIEW_DIR)
    pdf_path = result["pdf"]

    # 同一首曲子每次重新產生的檔名都一樣（同一個路徑）——Gradio 的 gr.File
    # 元件實測會因為「值跟上次一樣」而不更新下載連結，瀏覽器也可能直接用
    # 快取的舊檔案，導致使用者重新下載卻拿到舊版本。每次都複製成一個帶
    # 時間戳記的新檔名，確保一定是全新的 URL、一定拿到最新內容；舊的
    # 快取檔案順手清掉，避免這個資料夾一直累積。
    stem = os.path.splitext(pdf_path)[0]
    for old in glob.glob(f"{stem}_*.pdf"):
        try:
            os.remove(old)
        except OSError:
            pass
    cache_busted_path = f"{stem}_{int(time.time())}.pdf"
    shutil.copyfile(pdf_path, cache_busted_path)

    return cache_busted_path, f"✅ 已產生標好指法的樂譜 PDF：{os.path.basename(pdf_path)}（可以直接打開，不用另外裝軟體）"


def submit_attempt(piece_id, video_path, midi_path, points, hand_size_mode, min_confidence):
    if piece_id is None:
        return "⚠️ 請先回「① 選曲」分頁選一首曲子。", gr.update()
    if video_path is None or midi_path is None:
        return "⚠️ 請先上傳影片跟 MIDI 檔。", gr.update()
    if len(points) != 4:
        return f"⚠️ 鍵盤校正還沒點完（目前 {len(points)}/4 個角，順序 左上→右上→右下→左下）。", gr.update()

    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}
    result = evaluate_attempt(
        video_path, midi_path, calibration, piece_id=piece_id, tiers_csv=TIERS_CSV,
        hand_size_mode=hand_size_mode, min_confidence=min_confidence,
    )

    message = result["message"]
    table_update = gr.update()
    if result["passed"]:
        state = load_progress()
        tiers_df = load_tiers()
        new_state = mark_passed(piece_id, tiers_df, state)
        save_progress(new_state)
        table_update = build_piece_table(new_state)
        if result["next_piece"]:
            np_ = result["next_piece"]
            message += f"\n\n🎉 解鎖新曲目：[{np_['piece_id']}] {np_['composer']} - {np_['title']}（{np_['tier_label']}）"
        else:
            message += "\n\n🎉 已經是清單裡最後一首了，恭喜練完全部曲目！"

    return message, table_update


def build_app() -> gr.Blocks:
    with gr.Blocks(title="🎹 循序漸進學習", theme=APP_THEME, css=APP_CSS) as demo:
        gr.Markdown(
            "# 🎹 循序漸進學習\n"
            "依難度從簡單到困難練習曲子：選一首已解鎖的曲子看 AI 建議指法的練習畫面，"
            "練完上傳自己彈奏的影片跟 MIDI，符合率達標就解鎖下一首。\n\n"
            "想直接比對任意一段演奏（不限這份曲目清單）？👉 "
            "<a href=\"http://127.0.0.1:7860\" target=\"_blank\">前往指法小教練</a>"
            "（需要先另外啟動 `app.py`）"
        )

        piece_id_state = gr.State(None)
        points_state = gr.State([])
        raw_image_state = gr.State(None)

        with gr.Tabs() as tabs:
            with gr.TabItem("① 選曲", id=0):
                progress_md = gr.Markdown()
                piece_table = gr.Dataframe(interactive=False)
                with gr.Group(elem_classes="step-card"):
                    selected_info = gr.Markdown("👆 點表格裡任何一首已解鎖的曲子，看練習畫面。")
                    with gr.Row():
                        practice_preview = gr.Image(label="🎼 練習畫面（piano-roll，數字是 AI 建議指法）", interactive=False)
                        with gr.Column():
                            generate_score_btn = gr.Button("📄 產生正式樂譜（MusicXML）")
                            score_status = gr.Markdown()
                            score_file = gr.File(label="下載標好指法的樂譜（PDF）")
                    start_test_btn = gr.Button("✨ 開始測驗 →", variant="primary", interactive=False)

            with gr.TabItem("② 上傳與測驗", id=1):
                with gr.Group(elem_classes="step-card"):
                    with gr.Row():
                        video_input = gr.Video(label="📹 上傳影片")
                        midi_input = gr.File(label="🎵 上傳 MIDI 檔", file_types=[".mid", ".midi"])
                with gr.Group(elem_classes="step-card"):
                    gr.Markdown("### 📍 鍵盤校正：依序點擊「左上→右上→右下→左下」四個角（會先自動偵測，不準再點擊微調）")
                    with gr.Row():
                        calib_image = gr.Image(label="點擊鍵盤四角", interactive=False)
                        reset_btn = gr.Button("🔄 重新標記")
                    calib_status = gr.Markdown()
                    calib_time_slider = gr.Slider(0, 1, value=0, step=0.1, label="🎞️ 校正畫面的時間點（秒）")
                with gr.Accordion("進階設定", open=False):
                    hand_size_mode = gr.Dropdown(HAND_SIZE_CHOICES, value="auto", label="✋ 手掌大小")
                    min_confidence = gr.Slider(0.5, 1.0, value=0.8, step=0.05, label="🔍 信心門檻")
                submit_btn = gr.Button("🚀 送出測驗", variant="primary")
                result_md = gr.Markdown()
                back_btn = gr.Button("← 回「選曲」看最新進度")

        # ---- 分頁①：選曲 ----
        demo.load(refresh_piece_list, outputs=[piece_table, progress_md])
        piece_table.select(
            on_piece_select, inputs=piece_table,
            outputs=[piece_id_state, practice_preview, selected_info, start_test_btn],
        )
        generate_score_btn.click(on_generate_score, inputs=piece_id_state, outputs=[score_file, score_status])
        start_test_btn.click(lambda: gr.Tabs(selected=1), outputs=tabs)

        # ---- 分頁②：上傳與測驗（互動邏輯直接重用 app.py）----
        video_input.change(
            load_first_frame, inputs=video_input,
            outputs=[calib_image, raw_image_state, points_state, calib_time_slider, calib_status],
        )
        calib_time_slider.release(
            load_frame_at, inputs=[video_input, calib_time_slider],
            outputs=[calib_image, raw_image_state, points_state, calib_status],
        )
        reset_btn.click(reset_points, inputs=raw_image_state, outputs=[calib_image, points_state])
        calib_image.select(on_image_click, inputs=[raw_image_state, points_state], outputs=[calib_image, points_state])

        submit_btn.click(
            submit_attempt,
            inputs=[piece_id_state, video_input, midi_input, points_state, hand_size_mode, min_confidence],
            outputs=[result_md, piece_table],
        )
        back_btn.click(lambda: gr.Tabs(selected=0), outputs=tabs).then(
            refresh_piece_list, outputs=[piece_table, progress_md]
        )

    return demo


if __name__ == "__main__":
    import sys

    demo = build_app()
    if "--smoke-test" in sys.argv:
        print("Smoke test：確認 app 建得起來、啟動得了...")
        demo.launch(prevent_thread_lock=True, show_error=True, quiet=True, server_port=7861)
        import time

        time.sleep(2)
        demo.close()
        print("Smoke test 通過：app 成功啟動並關閉，沒有拋出例外。")
    else:
        demo.launch(server_port=7861)
