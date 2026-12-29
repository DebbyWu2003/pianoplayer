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
    AUDIO_ALIGN_LOW_CONFIDENCE_THRESHOLD,
    CORNER_LABELS,
    HAND_SIZE_CHOICES,
    HF_TO_CM,
    KEY_GRID_VIEW_CHOICES,
    TARGET_EMOTION_CHOICES,
    _audio_align_label,
    _emotion_label,
    _format_timestamp,
    _key_grid_label,
    _practice_radio_choices,
    _ring_svg,
    _select_key_grid_view,
    _step2_corner_updates,
    _step2_results_view,
    _step2_results_visibility,
    auto_calibrate_and_preview,
    build_practice_list,
    describe_audio_align,
    describe_emotion_analysis,
    describe_key_grid_refine,
    extract_frame_at,
    jump_to_row,
    load_first_frame,
    load_frame_at,
    nearest_hand_size_label,
    notice_html,
    on_image_click,
    plot_arousal_curve,
    preview_key_grid,
    render_advice_cards,
    render_sound_bars,
    render_stat_cards,
    reset_points,
)
from advice_cards import build_advice_cards
from fingering_sound_link import link_fingering_to_sound
from learning_gate import NOTE_ACCURACY_PASS_THRESHOLD, PASS_THRESHOLD_MATCH_RATE, evaluate_attempt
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
    tier_progress,
)
from piece_difficulty import list_all_pieces
from piece_tiers import DEFAULT_TIER_LABELS_3
from weakness_selection import MIN_SAMPLES_PER_DIMENSION, recommend_by_weakness, tier_has_unpassed_non_candidate_pieces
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


def _tier_index_from_label(tier_label: str | None) -> int:
    if tier_label in DEFAULT_TIER_LABELS_3:
        return DEFAULT_TIER_LABELS_3.index(tier_label)
    return 0  # 預設第一層（初級），對應下面 Radio 元件的預設值


def build_piece_table(state: dict | None = None, tier_index: int | None = None) -> pd.DataFrame:
    """`tier_index` 給 None 時回傳全部曲子（舊行為，目前沒有呼叫端在用，保留給
    以後可能需要「不分層看全部」的用法）；給 0/1/2 時只回傳那一層——「① 選曲」
    用一個難度層 Radio（`tier_filter`）切換篩選哪一層，靠這個參數實作。

    2026-12-29 原本想法是拆成三個 `gr.Tabs()` 分頁各放一張表格，實際測試發現
    點擊沒有反應：`theme.py` 的全域 CSS `.tab-nav button, [role="tablist"] button
    { pointer-events: none !important; }` 是專門為最上層「①②③④」那種「只能看、
    不能直接點，要用上一步/下一步按鈕走」的精靈式分頁寫的規則，但它沒有限定
    只套用在最上層的 Tabs，連這次新加的內層分頁也一起被擋掉了——改用一個
    `gr.Radio` 當篩選器，語意上也更貼切（這是「篩選看哪一層」，不是「精靈走到
    第幾步」），不會撞到這條全域規則。"""
    state = state or load_progress()
    tiers_df = load_tiers()
    tiers_df = sorted_tiers(tiers_df)  # 表格照練習順序排
    if tier_index is not None:
        tiers_df = tiers_df[tiers_df["tier_index"] == tier_index]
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


SUBMIT_ATTEMPT_OUTPUT_NAMES = [
    "early_warning", "no_data_group", "results_group",
    "no_data_card",
    "low_confidence_banner",
    "summary_card", "stat_cards",
    "advice_cards", "advice_jump_btn_1", "advice_jump_btn_2", "advice_jump_btn_3",
    "advice_jump_time_1", "advice_jump_time_2", "advice_jump_time_3",
    "more_advice",
    "practice_list_state", "practice_radio", "safe_count_note",
    "preview_video", "preview_frame", "preview_caption",
    "sound_bars",
    "audio_align_accordion", "audio_align_body",
    "key_grid_accordion", "key_grid_body",
    "emotion_accordion", "emotion_body", "arousal_plot",
    "score_methodology",
    "piece_table", "history_table",
]

# 過關判定本身在 learning_gate.py（verdict 的字面意思見那邊 `evaluate_attempt()`
# 的 docstring），這裡只是把 verdict 換成卡片標題用的短句——"insufficient_data"／
# "no_data" 兩種不會走到這份卡片（見 submit_attempt() 裡的分流），所以沒放在這裡。
VERDICT_HEADLINE_ZH = {
    "pass": "過關了！",
    "fail": "還沒到過關門檻，再練一次",
    "fail_notes": "指法對了，音還要再準一點",
}

SOUND_BAR_HINT_LEARNING = (
    "這首曲子的練習譜已經是正確性、節奏的參考基準——顯示「資料不足」通常是這次彈奏"
    "偵測到的音符或轉移太少，不是沒有參考。"
)

LEARNING_SOUND_METHODOLOGY_NOTE = (
    "正確性／節奏／奏法的數字分數都需要這首曲子的練習譜當基準才算得出來——這裡一定有練習譜，"
    "所以三項都會評分；力度不需要參考基準，一樣會評分。四項都要配對到足夠的音符／轉移才算得出"
    "分數，偵測到的太少時會顯示「資料不足」。所有門檻都是起始值，還在用真實資料持續校準中，"
    "細節見 `docs/audio_expression_scoring_plan_2026-10-29.md`。"
)


def render_learning_summary_card(result: dict) -> str:
    """測驗結果頁最上面的總結卡。跟 `app.py` 的 `render_summary_card()` 不是
    同一支——那支問的是「指法省不省力」，這裡問的是「有沒有過關」，標題／
    下一步訊息都要換成過關判定的角度，不能直接套用。圓環圖沿用同一顆
    `_ring_svg()` 畫，`match_rate`（0~1 比例）本來就跟 app.py「指法吻合度」
    是同一份計算、同一個數字，只是這裡多了「及格門檻」的脈絡。"""
    headline = VERDICT_HEADLINE_ZH.get(result["verdict"], result["verdict"])
    match_rate = result.get("match_rate")

    next_line = ""
    if result["passed"]:
        tier_unlock = result.get("tier_unlock")
        if tier_unlock is None:
            next_line = ""
        elif tier_unlock["kind"] == "all_done":
            next_line = "🎉 全部曲目都過關了，恭喜練完整個曲庫！"
        elif tier_unlock["kind"] == "tier_up":
            next_line = f"🎉 這層過關比例達標，解鎖下一個難度層：「{tier_unlock['label']}」（新增 {tier_unlock['n_pieces']} 首可以練習）！"
        else:  # "in_progress"：還在同一層，只回報進度，不用驚嘆號洗版
            next_line = (
                f"🔓 「{tier_unlock['label']}」這層已過關 {tier_unlock['n_passed']}/{tier_unlock['n_total']} 首"
                f"（達 {tier_unlock['threshold']:.0%} 解鎖下一層）"
            )
    next_line_html = f'<div class="summary-next">{next_line}</div>' if next_line else ""

    ring_pct = f"{match_rate:.1%}" if match_rate is not None else "—"
    ring_sub = (
        f"門檻 {PASS_THRESHOLD_MATCH_RATE:.0%}・每 10 個音約 {match_rate * 10:.0f} 個符合"
        if match_rate is not None else "資料不足，無法換算百分比"
    )
    return (
        '<div class="summary-card">'
        '<div class="summary-left">'
        '<div class="summary-eyebrow">這次的結果</div>'
        f'<div class="summary-headline">{headline}</div>'
        f'<div class="summary-sub">{result["message"]}</div>'
        f"{next_line_html}"
        "</div>"
        '<div class="summary-ring-wrap">'
        f"{_ring_svg(match_rate)}"
        f'<div class="summary-ring-pct">{ring_pct}</div>'
        '<div class="summary-ring-label">指法符合率</div>'
        f'<div class="summary-ring-sub">{ring_sub}</div>'
        "</div>"
        "</div>"
    )


def _render_learning_no_data_card(message: str) -> str:
    """資料不夠判斷過不過關時的卡片——借用 app.py 的 `.no-data-card` CSS 樣式，
    但文字是 `evaluate_attempt()` 自己算好的原因（樣本太少／完全沒比對到），
    不是 app.py `render_no_data_card()` 那份針對「沒綁定曲子」寫的固定文案。"""
    return (
        '<div class="no-data-card">'
        '<div class="no-data-title">這次資料不足以判斷過不過關</div>'
        f'<div class="no-data-body">{message}</div>'
        "</div>"
    )


def _weakness_card(bg: str, border: str, body_html: str) -> str:
    """統一的卡片外框（奶油黃＝有推薦，淺藍＝還沒有推薦可以顯示），
    純粹是顯示用的 HTML 字串，不影響任何判斷邏輯。"""
    return (
        f'<div class="weakness-card" style="background:{bg};border-left:6px solid {border};">'
        f"{body_html}</div>"
    )


def describe_tier_unlock(tiers_df: pd.DataFrame, old_tier: int, state: dict) -> dict | None:
    """過關後，`render_learning_summary_card()` 要顯示的「層級進度」事件。
    2026-12-29 改成整層解鎖之後，過一首不保證解鎖任何新東西（要這層過關比例
    達 80% 才會），所以不能再像舊版那樣直接說「解鎖了 XX」——這裡比較
    `mark_passed()` 前後的前緣層，分三種情況：
    - "tier_up"：這次過關剛好讓前緣層往前推進了（可能一次推進不只一層）。
    - "all_done"：已經在最高層，而且這層也全部過關了。
    - "in_progress"：前緣層沒變，只回報這層目前的過關進度。
    """
    new_tier = state.get("unlocked_up_to_tier", 0)
    if new_tier > old_tier:
        rows = tiers_df[tiers_df["tier_index"] == new_tier]
        return {"kind": "tier_up", "label": rows["tier_label"].iloc[0], "n_pieces": len(rows)}
    tp = tier_progress(tiers_df, state)
    if tp["is_max_tier"] and tp["n_passed"] >= tp["n_total"]:
        return {"kind": "all_done"}
    return {"kind": "in_progress", **tp}


def describe_weakness_recommendation(tiers_df: pd.DataFrame, state: dict) -> str:
    """4-3「依弱點安排下一首練習曲」的推薦卡片（HTML，給 `gr.HTML()` 用）。
    純粹是額外提示，不影響既有的整層解鎖／過關判定——候選範圍本身就限定在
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
        if tier_has_unpassed_non_candidate_pieces(tiers_df, state):
            current_label = tier_progress(tiers_df, state)["tier_label"]
            return _weakness_card(
                "#E2F2FD", "#8ECDF5",
                '<div style="color:#2D63A0;font-weight:700;">💡 這層可以推薦的曲子都練完了</div>'
                '<div style="color:#6B6080;margin-top:6px;">這層還有幾首曲子沒過關，但不在弱點推薦的範圍內——'
                '把它們也練完，一樣能解鎖下一層。</div>'
                f'<div style="color:#8A6D00;margin-top:12px;">👆 把下面的難度層切到「{current_label}」，挑還沒過關的曲子繼續練。</div>',
            )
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
        f'<div style="color:#8A6D00;margin-top:12px;">👆 把下面的難度層切到「{rec["tier_label"]}」，點選這首就能開始練習。</div>'
    )


def refresh_piece_list(tier_label: str | None = None):
    state = load_progress()
    tiers_df = load_tiers()
    return (
        build_piece_table(state, tier_index=_tier_index_from_label(tier_label)),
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


def submit_attempt(piece_id, video_path, midi_path, points, hand_size_mode, min_confidence, target_emotion, tier_label):
    """測驗結果頁：重用 `app.py` 步驟 4 已經寫好、測過的卡片排版函式（數字卡／
    建議卡／練習清單＋影片預覽／聲音表現條／技術細節摺疊區），只多寫一支
    `render_learning_summary_card()` 換成「過不過關」的角度（`app.py` 原本的
    `render_summary_card()` 問的是「省不省力」，問題不一樣，不能直接套用）。
    輸出改用「名字 → 值」的 dict 組出來，最後再依 `SUBMIT_ATTEMPT_OUTPUT_NAMES`
    固定順序攤平成 tuple——跟 `app.py` 的 `run_analysis()` 同一套做法，這裡要
    更新的元件一樣多，位置對應的 tuple 太容易改一個地方就全部錯位。
    `evaluate_attempt()` 本身的計分/過關邏輯一行都沒改，這裡全部是「把已經
    算好的數字換個方式呈現」。"""
    out = dict.fromkeys(SUBMIT_ATTEMPT_OUTPUT_NAMES, gr.update())

    def _early(message: str):
        out["early_warning"] = notice_html("warning", "還不能送出測驗", message)
        out["no_data_group"] = gr.update(visible=False)
        out["results_group"] = gr.update(visible=False)
        return tuple(out[name] for name in SUBMIT_ATTEMPT_OUTPUT_NAMES)

    if piece_id is None:
        return _early("請先回「① 選曲」分頁選一首曲子。")
    if video_path is None or midi_path is None:
        return _early("請先上傳影片跟 MIDI 檔。")
    if len(points) != 4:
        return _early(f"鍵盤校正還沒點完（目前 {len(points)}/4 個角，順序 左上→右上→右下→左下）。")

    out["early_warning"] = ""
    calibration = {f"Point_{label}": f"{x:.0f}, {y:.0f}" for label, (x, y) in zip(CORNER_LABELS, points)}
    result = evaluate_attempt(
        video_path, midi_path, calibration, piece_id=piece_id, tiers_csv=TIERS_CSV,
        hand_size_mode=hand_size_mode, min_confidence=min_confidence,
        target_emotion=target_emotion if target_emotion != "不指定" else None,
    )

    # 不管有沒有過關，每次送出都存一筆練習紀錄（碩論範圍第 6 點），跟改版前行為一致。
    state = record_attempt(load_progress(), attempt_record(result, target_emotion))
    result["tier_unlock"] = None
    if result["passed"]:
        tiers_df_now = load_tiers()
        old_tier = state.get("unlocked_up_to_tier", 0)
        state = mark_passed(piece_id, tiers_df_now, state)
        result["tier_unlock"] = describe_tier_unlock(tiers_df_now, old_tier, state)
        out["piece_table"] = build_piece_table(state, tier_index=_tier_index_from_label(tier_label))
    save_progress(state)
    out["history_table"] = build_history_table(piece_id, state)

    if result["verdict"] in ("insufficient_data", "no_data"):
        n_attempts = len(attempts_for_piece(state, piece_id))
        out["no_data_group"] = gr.update(visible=True)
        out["results_group"] = gr.update(visible=False)
        out["no_data_card"] = _render_learning_no_data_card(
            f"{result['message']}\n\n📝 已存成這首曲子的第 {n_attempts} 次練習紀錄。"
        )
        return tuple(out[name] for name in SUBMIT_ATTEMPT_OUTPUT_NAMES)

    out["no_data_group"] = gr.update(visible=False)
    out["results_group"] = gr.update(visible=True)

    analyze_result = result["analyze_result"]
    summary = analyze_result["summary"]
    audio_align = analyze_result["audio_align"]
    key_grid_refine = analyze_result["key_grid_refine"]

    low_conf = (
        not audio_align.get("error")
        and audio_align["confidence"] < AUDIO_ALIGN_LOW_CONFIDENCE_THRESHOLD
    )
    out["low_confidence_banner"] = notice_html(
        "warning", "影片與 MIDI 的自動對齊信心偏低",
        "這次自動對齊的結果可能不太可靠（常見原因：影片音量太小、環境噪音大、或曲子重複性高導致"
        "系統找錯對齊點）。建議核對下面的分析結果是否合理，不合理的話可以改回手動剪輯對齊。",
    ) if low_conf else ""

    out["summary_card"] = render_learning_summary_card(result)

    pct = summary.get("cost_diff_pct")
    sound = result.get("sound")
    emotion = result.get("emotion")

    left_hf, right_hf = summary["hf_by_hand"]["Left"], summary["hf_by_hand"]["Right"]
    left_size, right_size = nearest_hand_size_label(left_hf), nearest_hand_size_label(right_hf)
    hand_info = {
        "size_label": f"{left_size} 尺寸" if left_size == right_size else f"{left_size}/{right_size} 尺寸",
        "left_cm": left_hf * HF_TO_CM, "right_cm": right_hf * HF_TO_CM,
    }
    emotion_card = None
    if emotion and emotion.get("target_emotion") and emotion["target_emotion"] != "不指定":
        score = (emotion.get("consistency") or {}).get("score_0_100")
        emotion_card = {
            "target": emotion["target_emotion"],
            "value": f"{score:.0f} / 100" if score is not None else "—",
            "sub": "" if score is not None else "資料不足，無法評分",
        }
    out["stat_cards"] = render_stat_cards(pct, sound, hand_info, emotion_card)

    cards = build_advice_cards(sound.get("advice_zh") if sound else [])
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

    out["sound_bars"] = render_sound_bars(sound, hint=SOUND_BAR_HINT_LEARNING)
    out["emotion_accordion"] = gr.Accordion(label=_emotion_label(emotion))
    out["emotion_body"] = describe_emotion_analysis(emotion, has_reference=True)
    arousal_plot_img = plot_arousal_curve(emotion)
    out["arousal_plot"] = gr.update(value=arousal_plot_img, visible=arousal_plot_img is not None)

    out["audio_align_accordion"] = gr.Accordion(label=_audio_align_label(audio_align))
    out["audio_align_body"] = describe_audio_align(audio_align)
    out["key_grid_accordion"] = gr.Accordion(label=_key_grid_label(key_grid_refine))
    out["key_grid_body"] = describe_key_grid_refine(key_grid_refine)
    out["score_methodology"] = (
        f"{LEARNING_SOUND_METHODOLOGY_NOTE}\n\n"
        f"指法符合率門檻：{PASS_THRESHOLD_MATCH_RATE:.0%}；音符正確率門檻："
        f"{NOTE_ACCURACY_PASS_THRESHOLD:.0f}%（兩者都要達到才算過關，其餘聲音/情緒分數只當"
        "練習回饋，不影響過關）。"
    )

    link = link_fingering_to_sound(analyze_result["transitions"], analyze_result["detail"])
    sound_df_raw = link["flagged"]
    top_df_raw = analyze_result["top_divergent"]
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

    return tuple(out[name] for name in SUBMIT_ATTEMPT_OUTPUT_NAMES)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="🎹 循序漸進學習", theme=APP_THEME, css=APP_CSS) as demo:
        gr.Markdown(
            "# 🎹 循序漸進學習\n"
            "依難度從簡單到困難練習曲子：選一首已解鎖的曲子看 AI 建議指法的練習畫面，"
            "練完上傳自己彈奏的影片跟 MIDI，符合率達標就解鎖下一首。\n\n"
            "想直接比對任意一段演奏（不限這份曲目清單）？👉 "
            "<a href=\"http://127.0.0.1:7860\" target=\"_blank\">前往指法小教練</a>"
            "（需要先另外啟動 `app.py`）",
            elem_classes="bare-block",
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
        practice_list_state = gr.State(pd.DataFrame())  # 「先練這幾個地方」合併後的清單
        advice_jump_time_1 = gr.State(None)  # 建議卡「跳到時間點」按鈕各自對應的時間（最多 3 張）
        advice_jump_time_2 = gr.State(None)
        advice_jump_time_3 = gr.State(None)

        with gr.Tabs() as tabs:
            with gr.TabItem("① 選曲", id=0):
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Group(elem_classes="step-card"):
                            progress_md = gr.Markdown()
                    with gr.Column(scale=2):
                        weakness_md = gr.HTML(elem_classes="bare-block")
                # 2026-12-29：原本一張 894 列的大表格太笨重，加一個難度層篩選器，
                # 使用者先選難度層、再從小很多的清單裡挑曲子，不用捲一張長表格。
                # 用 Radio 不用 gr.Tabs()：`theme.py` 有一條全域 CSS 把所有
                # `.tab-nav button`/`[role="tablist"] button` 設成
                # `pointer-events: none`（專門給最上層①②③④那種「只能看、要用
                # 上一步/下一步按鈕走」的精靈式分頁用），直接拿 Tabs 做篩選器會
                # 整個點不動。
                tier_filter = gr.Radio(
                    choices=DEFAULT_TIER_LABELS_3, value=DEFAULT_TIER_LABELS_3[0],
                    label="難度層", show_label=False, elem_classes="tier-filter-radio",
                )
                piece_table = gr.Dataframe(
                    interactive=False, datatype=["number", "str", "str", "str", "str", "html"],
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
                analysis_status = gr.HTML(elem_classes="bare-block")
                early_warning = gr.HTML(elem_classes="bare-block")

                with gr.Group(visible=False, elem_classes="step-card") as no_data_group:
                    no_data_card = gr.HTML()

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

                gr.Markdown("#### 📝 這首曲子的練習紀錄（最新的在最上面）", elem_classes="bare-block")
                history_table_2 = gr.Dataframe(headers=HISTORY_COLUMNS, interactive=False)
                back_btn = gr.Button("← 回「選曲」看最新進度")

        # ---- 分頁①：選曲 ----
        demo.load(refresh_piece_list, inputs=tier_filter, outputs=[piece_table, progress_md, weakness_md])
        tier_filter.change(refresh_piece_list, inputs=tier_filter, outputs=[piece_table, progress_md, weakness_md])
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

        submit_attempt_outputs_map = {
            "early_warning": early_warning, "no_data_group": no_data_group, "results_group": results_group,
            "no_data_card": no_data_card,
            "low_confidence_banner": low_confidence_banner,
            "summary_card": summary_card, "stat_cards": stat_cards,
            "advice_cards": advice_cards,
            "advice_jump_btn_1": advice_jump_btn_1, "advice_jump_btn_2": advice_jump_btn_2,
            "advice_jump_btn_3": advice_jump_btn_3,
            "advice_jump_time_1": advice_jump_time_1, "advice_jump_time_2": advice_jump_time_2,
            "advice_jump_time_3": advice_jump_time_3,
            "more_advice": more_advice,
            "practice_list_state": practice_list_state, "practice_radio": practice_radio,
            "safe_count_note": safe_count_note,
            "preview_video": preview_video, "preview_frame": preview_frame, "preview_caption": preview_caption,
            "sound_bars": sound_bars,
            "audio_align_accordion": audio_align_accordion, "audio_align_body": audio_align_body,
            "key_grid_accordion": key_grid_accordion, "key_grid_body": key_grid_body,
            "emotion_accordion": emotion_accordion, "emotion_body": emotion_body, "arousal_plot": arousal_plot,
            "score_methodology": score_methodology,
            "piece_table": piece_table, "history_table": history_table_2,
        }
        submit_attempt_outputs = [submit_attempt_outputs_map[name] for name in SUBMIT_ATTEMPT_OUTPUT_NAMES]

        submit_btn.click(
            lambda: (
                gr.update(interactive=False),
                notice_html(
                    "info", "測驗中，請稍候...",
                    "影片手部追蹤＋模型推論，通常需要幾分鐘，請不要重複點擊、也不要關閉或重新整理頁面，"
                    "跑完就會看到結果。",
                ),
            ),
            outputs=[submit_btn, analysis_status],
        ).then(
            submit_attempt,
            inputs=[piece_id_state, video_input, midi_input, points_state, hand_size_mode, min_confidence,
                    target_emotion_dropdown, tier_filter],
            outputs=submit_attempt_outputs,
        ).then(
            lambda: (gr.update(interactive=True), ""), outputs=[submit_btn, analysis_status],
        )

        def _on_practice_select(idx, practice_df, video_path):
            if idx is None or practice_df is None or len(practice_df) == 0:
                return gr.update(), None, ""
            return jump_to_row(video_path, practice_df.iloc[int(idx)])

        practice_radio.change(
            _on_practice_select, inputs=[practice_radio, practice_list_state, video_input],
            outputs=[preview_video, preview_frame, preview_caption],
        )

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

        back_btn.click(lambda: gr.Tabs(selected=0), outputs=tabs).then(
            refresh_piece_list, inputs=tier_filter, outputs=[piece_table, progress_md, weakness_md]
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
