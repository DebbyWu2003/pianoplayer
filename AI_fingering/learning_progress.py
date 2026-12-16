"""方向 2 Phase 5：單人、本機 JSON 進度檔——記住使用者練到哪裡，跨 session
持久化。不做帳號系統（畢業專題規模，不是正式產品，跟規劃時說的一致）。

背景
----
`docs/advisor_tasks_report_2026-10-14.md`「方向 2」Phase 5 規劃。
`piece_tiers.py`（Phase 2）產出的 `piece_tiers.csv` 本身已經是全體 150 首
曲子依難度排序好的表；這裡的「進度」就是「這個排序裡解鎖到第幾首」這個
單一索引，不用額外設計複雜的狀態機。

練習紀錄（2026-12-09，碩論範圍第 6 點）
----
`attempts` 是一個清單，每送出一次測驗（不管有沒有過關）就加一筆：時間、曲子、
過關判定、指法符合率、聲音四項子分數＋總分、目標情緒與情緒分數。只存數字，
不存影片/MIDI 路徑（Gradio 的暫存檔關掉就不見了，存了也沒用）。之後「進步曲線」
（計畫 5-3）跟「依弱點推薦下一首」（4-3）都從這份紀錄讀。

跟 `learning_gate.recommend_next_piece()` 用同一套排序基準（都呼叫
`sorted_tiers()`），兩邊才不會對不上。
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import pandas as pd

PROGRESS_FILE = os.path.join(os.path.dirname(__file__), "learning_progress.json")

# 2026-12-16：文字內容不變，外面包一層行內樣式的徽章（照「前端介面修改範本」
# 的可愛風格：可以練習／已過關用薄荷綠、鎖定用中性灰）。這三個常數的「值」改了，
# 但只是換包裝——`piece_status()` 的判斷邏輯（誰該回傳哪一個常數）一行沒動，
# `learning_app.py` 裡跟它們做 `==` 比對的地方（`on_piece_select`）比的是同一個
# 常數，不受影響。用行內 style 不用 CSS class，保證不管顯示在表格（Dataframe
# 的 html datatype）還是 Markdown 文字裡都長一樣，不用依賴外部樣式表有沒有套到。
_PILL = 'display:inline-block;padding:4px 14px;border-radius:999px;font-weight:700;font-size:14px;white-space:nowrap;'
STATUS_PASSED = f'<span style="{_PILL}background:#DDF4EC;color:#1F8566;">✅ 已過關</span>'
STATUS_UNLOCKED = f'<span style="{_PILL}background:#DDF4EC;color:#1F8566;">🔓 可以練習</span>'
STATUS_LOCKED = f'<span style="{_PILL}background:#EDEFF3;color:#6B6080;">🔒 鎖定</span>'


def _default_state() -> dict:
    return {"unlocked_up_to_index": 0, "passed_piece_ids": [], "attempts": []}


def load_progress(path: str = PROGRESS_FILE) -> dict:
    if not os.path.exists(path):
        return _default_state()
    with open(path, encoding="utf-8") as f:
        state = json.load(f)
    # 容錯：萬一檔案是手動改壞或舊版格式，缺欄位就補預設值，不要直接炸掉。
    default = _default_state()
    for key, value in default.items():
        state.setdefault(key, value)
    return state


def save_progress(state: dict, path: str = PROGRESS_FILE) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def sorted_tiers(tiers_df: pd.DataFrame) -> pd.DataFrame:
    """練習順序。2026-12-09 起 `piece_tiers.csv` 有 `progression_order`（先依 Henle 等級、
    同級再依預測值），舊版只有 `difficulty_score`。`learning_gate.recommend_next_piece()`
    也用這個函式，兩邊順序才一致。"""
    key = "progression_order" if "progression_order" in tiers_df.columns else "difficulty_score"
    return tiers_df.sort_values(key).reset_index(drop=True)


_sorted_tiers = sorted_tiers  # 舊名稱，檔案內其他地方仍在用


def piece_status(tiers_df: pd.DataFrame, state: dict) -> pd.Series:
    """回傳跟 `tiers_df`（依任意順序排列都可以）同樣長度、同樣索引對齊的
    狀態字串 Series，方便直接 `tiers_df["狀態"] = piece_status(tiers_df, state)`。
    """
    sorted_df = _sorted_tiers(tiers_df)
    rank_by_piece_id = {int(pid): i for i, pid in enumerate(sorted_df["piece_id"])}
    passed = set(state.get("passed_piece_ids", []))
    unlocked_up_to = state.get("unlocked_up_to_index", 0)

    def status_for(piece_id: int) -> str:
        if piece_id in passed:
            return STATUS_PASSED
        rank = rank_by_piece_id.get(piece_id)
        if rank is not None and rank <= unlocked_up_to:
            return STATUS_UNLOCKED
        return STATUS_LOCKED

    return tiers_df["piece_id"].apply(status_for)


def is_unlocked(piece_id: int, tiers_df: pd.DataFrame, state: dict) -> bool:
    sorted_df = _sorted_tiers(tiers_df)
    matches = sorted_df.index[sorted_df["piece_id"] == piece_id]
    if len(matches) == 0:
        return False
    return matches[0] <= state.get("unlocked_up_to_index", 0)


def mark_passed(piece_id: int, tiers_df: pd.DataFrame, state: dict) -> dict:
    """回傳更新後的新 state（不就地修改傳入的 dict，呼叫端自己決定要不要
    存檔），過關的曲子加進 `passed_piece_ids`；如果這首剛好是目前的解鎖
    前緣，往前推進一格解鎖下一首。
    """
    new_state = {
        "unlocked_up_to_index": state.get("unlocked_up_to_index", 0),
        "passed_piece_ids": list(state.get("passed_piece_ids", [])),
        "attempts": list(state.get("attempts", [])),  # 練習紀錄要原樣保留，不能因為過關就被洗掉
    }
    if piece_id not in new_state["passed_piece_ids"]:
        new_state["passed_piece_ids"].append(piece_id)

    sorted_df = _sorted_tiers(tiers_df)
    matches = sorted_df.index[sorted_df["piece_id"] == piece_id]
    if len(matches) and matches[0] == new_state["unlocked_up_to_index"]:
        new_state["unlocked_up_to_index"] = min(matches[0] + 1, len(sorted_df) - 1)
    return new_state


def _num(value) -> float | None:
    """numpy 數值／None 轉成可以存進 JSON 的 float 或 None（NaN 也當 None）。"""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if f != f else round(f, 4)


def attempt_record(result: dict, target_emotion: str | None = None, timestamp: datetime | None = None) -> dict:
    """把 `learning_gate.evaluate_attempt()` 的回傳值濃縮成一筆可以存 JSON 的練習紀錄。"""
    sound = result.get("sound") or {}
    sub = sound.get("sub") or {}
    emotion = result.get("emotion") or {}
    return {
        "time": (timestamp or datetime.now()).isoformat(timespec="seconds"),
        "piece_id": int(result["piece_id"]) if result.get("piece_id") is not None else None,
        "verdict": result.get("verdict"),
        "passed": bool(result.get("passed")),
        "match_rate": _num(result.get("match_rate")),
        "n_compared": int(result.get("n_transitions") or 0),
        "sound_overall": _num(sound.get("overall")),
        "note_accuracy": _num(sub.get("note_accuracy")),
        "timing": _num(sub.get("timing")),
        "dynamics": _num(sub.get("dynamics")),
        "articulation": _num(sub.get("articulation")),
        "target_emotion": target_emotion or "不指定",
        "emotion_consistency": _num((emotion.get("consistency") or {}).get("score_0_100")),
        "arousal_following": _num((emotion.get("arousal_following") or {}).get("score_0_100")),
    }


def record_attempt(state: dict, record: dict) -> dict:
    """回傳加上這筆紀錄的新 state（跟 `mark_passed` 一樣不就地修改）。"""
    new_state = dict(state)
    new_state["attempts"] = list(state.get("attempts", [])) + [record]
    return new_state


def attempts_for_piece(state: dict, piece_id: int) -> list[dict]:
    """這首曲子的所有練習紀錄，依時間先後排列。"""
    return [a for a in state.get("attempts", []) if a.get("piece_id") == piece_id]


def progress_summary(tiers_df: pd.DataFrame, state: dict) -> str:
    total = len(tiers_df)
    n_passed = len(state.get("passed_piece_ids", []))
    sorted_df = _sorted_tiers(tiers_df)
    frontier_idx = min(state.get("unlocked_up_to_index", 0), len(sorted_df) - 1)
    frontier_tier = sorted_df.iloc[frontier_idx]["tier_label"]
    return f"已過關 {n_passed}/{total} 首，目前在「{frontier_tier}」難度層"


if __name__ == "__main__":
    # 簡單的自我檢查：初始狀態、過關後推進、存檔/讀檔往返。
    import tempfile

    from piece_difficulty import list_pig_pieces  # noqa: F401  (僅供人工確認有這個相依，不在此用到)

    tiers_df = pd.read_csv("piece_tiers.csv")
    state = _default_state()
    print("初始：", progress_summary(tiers_df, state))

    sorted_df = _sorted_tiers(tiers_df)
    first_piece_id = int(sorted_df.iloc[0]["piece_id"])
    print(f"第一首 piece_id={first_piece_id} 解鎖了嗎：", is_unlocked(first_piece_id, tiers_df, state))
    second_piece_id = int(sorted_df.iloc[1]["piece_id"])
    print(f"第二首 piece_id={second_piece_id} 解鎖了嗎（應該還沒）：", is_unlocked(second_piece_id, tiers_df, state))

    state = mark_passed(first_piece_id, tiers_df, state)
    print("過第一首後：", progress_summary(tiers_df, state))
    print(f"第二首現在解鎖了嗎（應該要）：", is_unlocked(second_piece_id, tiers_df, state))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, "progress.json")
        save_progress(state, tmp_path)
        reloaded = load_progress(tmp_path)
        print("存檔/讀檔往返一致：", reloaded == state)

    fake_result = {
        "piece_id": first_piece_id, "verdict": "pass", "passed": True, "match_rate": 0.72,
        "n_transitions": 40,
        "sound": {"overall": 75.0, "sub": {"note_accuracy": 90.0, "timing": 70.0, "dynamics": None, "articulation": 60.0}},
        "emotion": {"consistency": {"score_0_100": None}, "arousal_following": {"score_0_100": 55.0}},
    }
    state = record_attempt(state, attempt_record(fake_result))
    state = mark_passed(second_piece_id, tiers_df, state)
    print("過關後練習紀錄還在：", len(state["attempts"]) == 1)
    print("這首的紀錄：", attempts_for_piece(state, first_piece_id))
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, "progress.json")
        save_progress(state, tmp_path)
        print("含紀錄的存檔/讀檔往返一致：", load_progress(tmp_path) == state)

    old_format = {"unlocked_up_to_index": 3, "passed_piece_ids": [1, 2]}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, "progress.json")
        save_progress(old_format, tmp_path)
        print("舊格式檔案讀進來會補上空的 attempts：", load_progress(tmp_path)["attempts"] == [])
