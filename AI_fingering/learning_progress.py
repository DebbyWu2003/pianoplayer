"""方向 2 Phase 5：單人、本機 JSON 進度檔——記住使用者練到哪裡，跨 session
持久化。不做帳號系統（畢業專題規模，不是正式產品，跟規劃時說的一致）。

背景
----
`docs/advisor_tasks_report_2026-10-14.md`「方向 2」Phase 5 規劃。
`piece_tiers.py`（Phase 2）產出的 `piece_tiers.csv` 本身已經是全體 150 首
曲子依難度排序好的表；這裡的「進度」就是「這個排序裡解鎖到第幾首」這個
單一索引，不用額外設計複雜的狀態機。

跟 `learning_gate.recommend_next_piece()` 用同一套排序基準（都是
`sort_values("difficulty_score")`），兩邊才不會對不上。
"""

from __future__ import annotations

import json
import os

import pandas as pd

PROGRESS_FILE = os.path.join(os.path.dirname(__file__), "learning_progress.json")

STATUS_PASSED = "✅ 已過關"
STATUS_UNLOCKED = "🔓 可以練習"
STATUS_LOCKED = "🔒 鎖定"


def _default_state() -> dict:
    return {"unlocked_up_to_index": 0, "passed_piece_ids": []}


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


def _sorted_tiers(tiers_df: pd.DataFrame) -> pd.DataFrame:
    return tiers_df.sort_values("difficulty_score").reset_index(drop=True)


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
    }
    if piece_id not in new_state["passed_piece_ids"]:
        new_state["passed_piece_ids"].append(piece_id)

    sorted_df = _sorted_tiers(tiers_df)
    matches = sorted_df.index[sorted_df["piece_id"] == piece_id]
    if len(matches) and matches[0] == new_state["unlocked_up_to_index"]:
        new_state["unlocked_up_to_index"] = min(matches[0] + 1, len(sorted_df) - 1)
    return new_state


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
