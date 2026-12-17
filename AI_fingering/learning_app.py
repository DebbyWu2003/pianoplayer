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

2026-12-09（碩論範圍第 6 點）
----
- 測驗結果除了過關判定，另外顯示 `evaluate_attempt()` 已經算好的聲音表現（正確性/
  節奏/力度/奏法）與情緒表現（目標情緒一致程度、激動程度曲線跟隨度＋曲線圖）。
  這些分數只當回饋，不影響過關（決策 D2/D3，過關規則在 `learning_gate.py`）。
- 每次送出測驗都存一筆練習紀錄（`learning_progress.record_attempt()`），選曲後
  在兩個分頁都看得到這首曲子的歷次分數。

2026-12-17（`app.py` 四步驟改版「順便」項目）
----
- 「②上傳與測驗」的鍵盤校正區塊換成 `app.py` 步驟②重做過的新元件（偵測成功/
  失敗的提示條、已點幾個角的狀態卡、切分預覽三視圖、偵測品質卡），互動邏輯
  （`_step2_corner_updates`／`auto_calibrate_and_preview`／`preview_key_grid` 等）
  原封不動從 `app.py` import 過來，跟上面一樣不重寫一套新的——只是介面換成新的，
  `submit_attempt()` 本身的計分邏輯、門檻值都沒有改。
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
    KEY_GRID_VIEW_CHOICES,
    SOUND_SUB_LABELS_ZH,
    TARGET_EMOTION_CHOICES,
    _progress_bar_line,
    _select_key_grid_view,
    _step2_corner_updates,
    _step2_results_view,
    _step2_results_visibility,
    auto_calibrate_and_preview,
    load_first_frame,
    load_frame_at,
    on_image_click,
    plot_arousal_curve,
    preview_key_grid,
    reset_points,
)
from learning_gate import evaluate_attempt
from learning_progress import (
    STATUS_LOCKED,
    attempt_record,
    attempts_for_piece,
    load_progress,
    mark_passed,
    piece_status,
    progress_summary,
    sorted_tiers,
    record_attempt,
    save_progress,
)
from piece_difficulty import list_all_pieces
from weakness_selection import MIN_SAMPLES_PER_DIMENSION, recommend_by_weakness
from piece_practice_view import load_and_annotate, render_piano_roll
from transcribe_notes import transcribe_pig_piece

TIERS_CSV = os.path.join(os.path.dirname(__file__), "piece_tiers.csv")
PREVIEW_DIR = os.path.join(os.path.dirname(__file__), "learning_app_previews")
TABLE_COLUMNS = ["編號", "作曲家", "曲名", "難度層", "Henle 等級", "狀態"]
VERDICT_LABELS_ZH = {
    "pass": "✅ 過關", "fail": "❌ 指法未達標", "fail_notes": "❌ 音符正確率未達標",
    "insufficient_data": "⚠️ 資料不足", "no_data": "⚠️ 沒有比對到",
}
HISTORY_COLUMNS = [
    "#", "時間", "結果", "指法符合率", "聲音總分", "正確性", "節奏", "力度", "奏法",
    "目標情緒", "情緒一致程度", "激動曲線跟隨度",
]
# 「依弱點建議練習」卡片裡小標籤用的行內樣式（純顯示，見 _weakness_card）。
_PROGRESS_PILL = "display:inline-block;padding:3px 12px;border-radius:999px;font-weight:700;font-size:13px;"


def load_tiers() -> pd.DataFrame:
    return pd.read_csv(TIERS_CSV)


def build_piece_table(state: dict | None = None) -> pd.DataFrame:
    state = state or load_progress()
    tiers_df = load_tiers()
    tiers_df = sorted_tiers(tiers_df)  # 表格照練習順序排
    df = tiers_df[["piece_id", "composer", "title", "tier_label"]].copy()
    if "henle_level" in tiers_df.columns:
        # 真實 Henle 等級直接顯示；模型預測的加「≈」，讓使用者知道是估計值
        df["henle"] = [
            f"≈{lv}（預測）" if src == "predicted" else str(lv)
            for lv, src in zip(tiers_df["henle_level"], tiers_df["henle_source"])
        ]
    else:
        df["henle"] = "—"
    df["狀態"] = piece_status(tiers_df, state)
    df.columns = TABLE_COLUMNS
    return df


def _fmt_score(value) -> str:
    return "—" if value is None else f"{value:.0f}"


def build_history_table(piece_id: int | None, state: dict | None = None) -> pd.DataFrame:
    """這首曲子的歷次練習紀錄，最新的在最上面。"""
    if piece_id is None:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    state = state or load_progress()
    attempts = attempts_for_piece(state, piece_id)
    rows = []
    for i, a in enumerate(attempts, start=1):
        rate = a.get("match_rate")
        rows.append([
            i, a.get("time", "").replace("T", " "),
            VERDICT_LABELS_ZH.get(a.get("verdict"), a.get("verdict") or "—"),
            "—" if rate is None else f"{rate:.0%}",
            _fmt_score(a.get("sound_overall")), _fmt_score(a.get("note_accuracy")),
            _fmt_score(a.get("timing")), _fmt_score(a.get("dynamics")),
            _fmt_score(a.get("articulation")), a.get("target_emotion") or "不指定",
            _fmt_score(a.get("emotion_consistency")), _fmt_score(a.get("arousal_following")),
        ])
    return pd.DataFrame(rows[::-1], columns=HISTORY_COLUMNS)


def describe_sound_result(sound: dict | None) -> str:
    """測驗結果頁的聲音表現說明。跟 `app.py` 的版本不同：這裡一定有練習譜當參考，
    所以正確性／節奏通常都算得出來；算不出來時是樣本太少。"""
    if not sound:
        return ""
    overall = sound.get("overall")
    overall_line = f"**總分：{overall:.0f}**" if overall is not None else "**總分：（資料不足，無法算總分）**"
    sub_lines = "\n".join(
        _progress_bar_line(label, (sound.get("sub") or {}).get(key)) for key, label in SOUND_SUB_LABELS_ZH.items()
    )
    advice = sound.get("advice_zh") or []
    advice_lines = "\n".join(f"- {note}" for note in advice)
    return (
        "#### 🔊 聲音表現\n"
        f"{overall_line}\n\n```\n{sub_lines}\n```\n\n"
        + (f"**最重要的建議：**\n{advice_lines}\n\n" if advice_lines else "")
        + "> 過關只看指法符合率＋音符正確率；節奏、力度、奏法分數只當練習回饋。\n\n"
    )


def describe_emotion_result(emotion: dict | None) -> str:
    if not emotion:
        return ""
    target = emotion.get("target_emotion") or "不指定"
    lines = [
        "#### 🎭 情緒表現",
        "> 情緒表現沒有標準答案，這裡看的是表情處理有沒有往你選的方向走，不是對錯判斷，也不影響過關。\n",
    ]
    if target != "不指定":
        score = (emotion.get("consistency") or {}).get("score_0_100")
        lines.append(
            f"**跟「{target}」的表情線索一致程度：{score:.0f}/100**\n" if score is not None
            else f"（跟「{target}」的一致程度：資料不足，無法評分）\n"
        )
    arousal_score = (emotion.get("arousal_following") or {}).get("score_0_100")
    lines.append(
        f"**激動程度曲線跟隨度（參考用）：{arousal_score:.0f}/100**\n" if arousal_score is not None
        else "（激動程度曲線跟隨度：片段數太少，無法評分）\n"
    )
    advice = emotion.get("advice_zh") or []
    if advice:
        lines.append("**建議：**\n" + "\n".join(f"- {a}" for a in advice) + "\n")
    lines.append(
        "<details><summary>📐 進階：這些分數怎麼算？</summary>\n\n"
        "激動程度曲線：目標來自這首曲子的練習譜，演奏端用每個片段的平均力度＋速度。"
        "樂譜端 arousal 的效度只驗證到 r≈0.2（VGMIDI），只能看大方向。"
        "細節見 `docs/audio_expression_scoring_plan_2026-10-29.md`。\n\n</details>\n"
    )
    return "\n".join(lines) + "\n"


def _weakness_card(bg: str, border: str, body_html: str) -> str:
    """統一的卡片外框（奶油黃＝有推薦，淺藍＝還沒有推薦可以顯示），
    純粹是顯示用的 HTML 字串，不影響任何判斷邏輯。"""
    return (
        f'<div class="weakness-card" style="background:{bg};border-left:6px solid {border};">'
        f"{body_html}</div>"
    )


def describe_weakness_recommendation(tiers_df: pd.DataFrame, state: dict) -> str:
    """4-3「依弱點安排下一首練習曲」的推薦卡片（HTML，給 `gr.HTML()` 用）。
    純粹是額外提示，不影響既有的線性解鎖／過關判定——候選範圍本身就限定在
    已解鎖、還沒過關的曲子裡（`weakness_selection.candidate_pool()`），不會
    因為被推薦就提早解鎖任何曲子。"""
    n_attempts = len(state.get("attempts", []))
    if n_attempts < MIN_SAMPLES_PER_DIMENSION:
        return _weakness_card(
            "#E2F2FD", "#8ECDF5",
            f'<div style="color:#2D63A0;font-weight:700;">💡 再多練習幾次（目前 {n_attempts} 次）</div>'
            '<div style="color:#6B6080;margin-top:6px;">系統會依你的弱點推薦下一首練習曲。</div>',
        )
    rec = recommend_by_weakness(tiers_df, state)
    if rec is None:
        return _weakness_card(
            "#E2F2FD", "#8ECDF5",
            '<div style="color:#2D63A0;font-weight:700;">💡 目前沒有符合推薦條件的曲子</div>'
            '<div style="color:#6B6080;margin-top:6px;">可能已解鎖的曲子都練完了，或弱點還不夠明顯。</div>',
        )
    return _weakness_card(
        "#FFF6DC", "#FFD84D",
        '<div style="color:#8A6D00;font-weight:700;font-size:15px;">💡 依弱點建議練習</div>'
        f'<div style="color:#3D3350;font-weight:700;font-size:22px;margin-top:4px;">'
        f"{rec['composer']} — {rec['title']}</div>"
        '<div style="margin-top:8px;">'
        f'<span style="{_PROGRESS_PILL}background:#EDEFF3;color:#6B6080;">#{rec["piece_id"]}</span> '
        f'<span style="{_PROGRESS_PILL}background:#E2F2FD;color:#2D63A0;">最近「{rec["dimension_label"]}」偏弱</span>'
        "</div>"
        f'<div style="color:#6B6080;margin-top:10px;">{rec["reason"]}</div>'
        '<div style="color:#8A6D00;margin-top:12px;">👆 到下面的清單點選這首就能開始練習。</div>'
    )


def refresh_piece_list():
    state = load_progress()
    tiers_df = load_tiers()
    return (
        build_piece_table(state),
        f"### 📊 {progress_summary(tiers_df, state)}",
        describe_weakness_recommendation(tiers_df, state),
    )


def on_piece_select(df: pd.DataFrame, evt: gr.SelectData):
    row = df.iloc[evt.index[0]]
    piece_id = int(row["編號"])
    status = row["狀態"]
    info = f"**[{piece_id}] {row['作曲家']} - {row['曲名']}**（{row['難度層']}，{status}）"

    if status == STATUS_LOCKED:
        return (piece_id, None, info + "\n\n🔒 還沒解鎖，先完成前面已解鎖的曲子。",
                gr.update(interactive=False), build_history_table(piece_id))

    pieces = list_all_pieces()
    match = next((p for p in pieces if p["piece_id"] == piece_id), None)
    if match is None:
        return (piece_id, None, info + "\n\n⚠️ 找不到這首曲子的資料檔。",
                gr.update(interactive=False), build_history_table(piece_id))

    os.makedirs(PREVIEW_DIR, exist_ok=True)
    preview_path = os.path.join(PREVIEW_DIR, f"{piece_id}.png")
    hands = load_and_annotate(match["file_path"])
    render_piano_roll(hands, preview_path, title=f"{row['作曲家']} - {row['曲名']}")
    return piece_id, preview_path, info, gr.update(interactive=True), build_history_table(piece_id)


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


def submit_attempt(piece_id, video_path, midi_path, points, hand_size_mode, min_confidence, target_emotion):
    """回傳（過關訊息、聲音＋情緒說明、arousal 曲線圖、選曲表、練習紀錄表）。"""
    def early(msg):
        return msg, "", None, gr.update(), gr.update()

    if piece_id is None:
        return early("⚠️ 請先回「① 選曲」分頁選一首曲子。")
    if video_path is None or midi_path is None:
        return early("⚠️ 請先上傳影片跟 MIDI 檔。")
    if len(points) != 4:
        return early(f"⚠️ 鍵盤校正還沒點完（目前 {len(points)}/4 個角，順序 左上→右上→右下→左下）。")

    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}
    result = evaluate_attempt(
        video_path, midi_path, calibration, piece_id=piece_id, tiers_csv=TIERS_CSV,
        hand_size_mode=hand_size_mode, min_confidence=min_confidence,
        target_emotion=target_emotion if target_emotion != "不指定" else None,
    )

    message = result["message"]
    table_update = gr.update()
    # 不管有沒有過關，每次送出都存一筆練習紀錄（碩論範圍第 6 點）。
    state = record_attempt(load_progress(), attempt_record(result, target_emotion))
    if result["passed"]:
        state = mark_passed(piece_id, load_tiers(), state)
        table_update = build_piece_table(state)
        if result["next_piece"]:
            np_ = result["next_piece"]
            message += f"\n\n🎉 解鎖新曲目：[{np_['piece_id']}] {np_['composer']} - {np_['title']}（{np_['tier_label']}）"
        else:
            message += "\n\n🎉 已經是清單裡最後一首了，恭喜練完全部曲目！"
    save_progress(state)

    n_attempts = len(attempts_for_piece(state, piece_id))
    message = f"### {VERDICT_LABELS_ZH.get(result['verdict'], '')}\n\n{message}\n\n📝 已存成這首曲子的第 {n_attempts} 次練習紀錄。"
    expression_md = describe_sound_result(result.get("sound")) + describe_emotion_result(result.get("emotion"))
    arousal_plot = plot_arousal_curve(result.get("emotion"))
    return message, expression_md, arousal_plot, table_update, build_history_table(piece_id, state)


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
        key_grid_images_state = gr.State({})  # 切分預覽三張圖，Radio 切換只從這裡挑圖，不重新計算
        key_grid_quality_state = gr.State(None)  # preview_key_grid() 多回傳的黑鍵/白鍵邊界偵測數量
        # app.py 步驟③「自動修正鍵盤切分誤差」這個開關在這裡沒有對應的介面（這個分頁
        # 本來就沒有「進階設定」裡的這個選項），固定 True 跟 `evaluate_attempt()`/
        # `pipeline.analyze()` 的預設值一致，不是新加的門檻或邏輯。
        auto_refine_keyboard_state = gr.State(True)

        with gr.Tabs() as tabs:
            with gr.TabItem("① 選曲", id=0):
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Group(elem_classes="step-card"):
                            progress_md = gr.Markdown()
                    with gr.Column(scale=2):
                        weakness_md = gr.HTML()
                piece_table = gr.Dataframe(
                    interactive=False,
                    datatype=["number", "str", "str", "str", "str", "html"],
                )
                with gr.Group(elem_classes="step-card"):
                    selected_info = gr.Markdown("👆 點表格裡任何一首已解鎖的曲子，看練習畫面。")
                    with gr.Row():
                        practice_preview = gr.Image(label="🎼 練習畫面（piano-roll，數字是 AI 建議指法）", interactive=False)
                        with gr.Column():
                            generate_score_btn = gr.Button("📄 產生正式樂譜（MusicXML）")
                            score_status = gr.Markdown()
                            score_file = gr.File(label="下載標好指法的樂譜（PDF）")
                    start_test_btn = gr.Button("✨ 開始測驗 →", variant="primary", interactive=False)
                    gr.Markdown("#### 📝 這首曲子的練習紀錄（最新的在最上面）")
                    history_table_1 = gr.Dataframe(headers=HISTORY_COLUMNS, interactive=False)

            with gr.TabItem("② 上傳與測驗", id=1):
                with gr.Group(elem_classes="step-card"):
                    with gr.Row():
                        video_input = gr.Video(label="📹 上傳影片", elem_classes="upload-video")
                        midi_input = gr.File(label="🎵 上傳 MIDI 檔", file_types=[".mid", ".midi"], elem_classes="upload-midi")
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
                        calib_time_slider = gr.Slider(0, 1, value=0, step=0.1, label="用第幾秒的畫面來校正")
                        find_clear_frame_btn = gr.Button("自動找更清楚的畫面")
                        preview_key_grid_btn = gr.Button("只更新預覽")
                        key_grid_status = gr.Markdown()
                target_emotion_dropdown = gr.Dropdown(
                    list(TARGET_EMOTION_CHOICES), value="不指定",
                    label="🎭 這次想表達的情緒（選填）",
                    info="不影響過關。選了之後會多一項「表情線索一致程度」；不選的話只看激動程度曲線跟隨度。",
                )
                with gr.Accordion("進階設定", open=False):
                    hand_size_mode = gr.Dropdown(HAND_SIZE_CHOICES, value="auto", label="✋ 手掌大小")
                    min_confidence = gr.Slider(0.5, 1.0, value=0.8, step=0.05, label="🔍 信心門檻")
                submit_btn = gr.Button("🚀 送出測驗", variant="primary", interactive=False)
                result_md = gr.Markdown()
                expression_md = gr.Markdown()
                arousal_plot = gr.Image(label="📈 激動程度曲線：目標 vs 你的演奏", interactive=False)
                gr.Markdown("#### 📝 這首曲子的練習紀錄（最新的在最上面）")
                history_table_2 = gr.Dataframe(headers=HISTORY_COLUMNS, interactive=False)
                back_btn = gr.Button("← 回「選曲」看最新進度")

        # ---- 分頁①：選曲 ----
        demo.load(refresh_piece_list, outputs=[piece_table, progress_md, weakness_md])
        piece_table.select(
            on_piece_select, inputs=piece_table,
            outputs=[piece_id_state, practice_preview, selected_info, start_test_btn, history_table_1],
        )
        generate_score_btn.click(on_generate_score, inputs=piece_id_state, outputs=[score_file, score_status])
        start_test_btn.click(lambda: gr.Tabs(selected=1), outputs=tabs).then(
            build_history_table, inputs=piece_id_state, outputs=history_table_2
        )

        # ---- 分頁②：上傳與測驗（鍵盤校正的互動邏輯、元件直接重用 app.py 步驟②）----
        calib_grid_outputs = [
            calib_image, raw_image_state, calib_time_slider,
            key_grid_images_state, key_grid_quality_state, key_grid_status,
        ]
        corner_update_outputs = [corner_card, reset_btn, submit_btn]
        key_grid_view_outputs = [key_grid_view, key_grid_legend, quality_card]
        key_grid_visibility_outputs = [key_grid_card, key_grid_placeholder]

        video_input.change(
            load_first_frame, inputs=video_input,
            outputs=[calib_image, raw_image_state, points_state, calib_time_slider, detect_banner],
        ).then(
            _step2_corner_updates, inputs=points_state, outputs=corner_update_outputs,
        ).then(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard_state],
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
            inputs=[video_input, points_state, auto_refine_keyboard_state],
            outputs=calib_grid_outputs,
        ).then(
            _step2_results_view,
            inputs=[key_grid_images_state, key_grid_quality_state, key_grid_radio],
            outputs=key_grid_view_outputs,
        ).then(
            _step2_results_visibility, inputs=key_grid_images_state, outputs=key_grid_visibility_outputs,
        )
        reset_btn.click(
            reset_points, inputs=raw_image_state, outputs=[calib_image, points_state, detect_banner],
        ).then(
            _step2_corner_updates, inputs=points_state, outputs=corner_update_outputs,
        ).then(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard_state],
            outputs=calib_grid_outputs,
        ).then(
            _step2_results_view,
            inputs=[key_grid_images_state, key_grid_quality_state, key_grid_radio],
            outputs=key_grid_view_outputs,
        ).then(
            _step2_results_visibility, inputs=key_grid_images_state, outputs=key_grid_visibility_outputs,
        )
        calib_image.select(
            on_image_click, inputs=[raw_image_state, points_state], outputs=[calib_image, points_state],
        ).then(
            _step2_corner_updates, inputs=points_state, outputs=corner_update_outputs,
        ).then(
            auto_calibrate_and_preview,
            inputs=[video_input, points_state, auto_refine_keyboard_state],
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
            inputs=[video_input, points_state, auto_refine_keyboard_state],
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
            inputs=[video_input, raw_image_state, points_state, auto_refine_keyboard_state],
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

        submit_btn.click(
            submit_attempt,
            inputs=[piece_id_state, video_input, midi_input, points_state, hand_size_mode, min_confidence,
                    target_emotion_dropdown],
            outputs=[result_md, expression_md, arousal_plot, piece_table, history_table_2],
        )
        back_btn.click(lambda: gr.Tabs(selected=0), outputs=tabs).then(
            refresh_piece_list, outputs=[piece_table, progress_md, weakness_md]
        ).then(build_history_table, inputs=piece_id_state, outputs=history_table_1)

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
