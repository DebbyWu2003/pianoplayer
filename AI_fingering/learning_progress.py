"""方向 2 Phase 5：單人、本機 JSON 進度檔——記住使用者練到哪裡，跨 session
持久化。不做帳號系統（畢業專題規模，不是正式產品，跟規劃時說的一致）。

背景
----
`docs/advisor_tasks_report_2026-10-14.md`「方向 2」Phase 5 規劃。
`piece_tiers.py`（Phase 2）產出的 `piece_tiers.csv` 本身已經是全體曲子
依難度排序好的表。

2026-12-29：解鎖機制改成「整層一起解鎖、過關比例達門檻才晉級」
----
舊做法：單一索引 `unlocked_up_to_index`，一次只解鎖一首，必須先過關目前
最前緣的那一首，下一首才會解鎖——推論下來，任何時刻「已解鎖但還沒過關」
的曲子最多只有 1 首（因為能推進到第 i 格，代表第 i-1 格以前的全部都已經
過關）。這個設計本身沒問題，但跟「依弱點選曲」（4-3）疊在一起時出現落差：
`weakness_selection.candidate_pool()` 設計成要從「好幾個候選曲子裡」依弱點
挑一首最適合的，但舊解鎖機制下候選池同層永遠只有 0～1 首，等於沒有真的
「選」的空間——推薦的東西幾乎永遠等於本來就該練的下一首。

2026-12-29 使用者決定：改成同一難度層一次整層解鎖，這層過關比例達到
`UNLOCK_TIER_PASS_THRESHOLD`（80%）才晉級到下一層。好處：同層內哪一首先
練、先過關都可以自由選，`candidate_pool()` 才會真的有多首候選可以依弱點
挑選。進度狀態因此從「解鎖到第幾首」簡化成「解鎖到第幾層」
（`unlocked_up_to_tier`），曲子本身的過關狀態仍然只看 `passed_piece_ids`
有沒有這個 piece_id，跟哪一首「排序上」在前面無關。

⚠️ 破壞性變更：舊的 `learning_progress.json`（若有）用的是
`unlocked_up_to_index` 這個欄位，這次沒有寫自動轉換——跟 2026-12-09 改用
Henle 分級時同樣的處理方式（當時的結論是「測試用的進度檔案可以直接刪掉
重來」），因為目前沒有累積任何真實學生資料，而且新舊兩種欄位代表的意義
完全不同（排序位置 vs 難度層），強行轉換容易換算錯誤、不如誠實地讓舊檔案
重新從頭開始。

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


UNLOCK_TIER_PASS_THRESHOLD = 0.8  # 這層過關比例達到 80% 才解鎖下一層（2026-12-29，使用者決定）


def _default_state() -> dict:
    return {"unlocked_up_to_tier": 0, "passed_piece_ids": [], "attempts": []}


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
    passed = set(state.get("passed_piece_ids", []))
    frontier_tier = state.get("unlocked_up_to_tier", 0)

    def status_for(row) -> str:
        if int(row["piece_id"]) in passed:
            return STATUS_PASSED
        if int(row["tier_index"]) <= frontier_tier:
            return STATUS_UNLOCKED
        return STATUS_LOCKED

    return tiers_df.apply(status_for, axis=1)


def is_unlocked(piece_id: int, tiers_df: pd.DataFrame, state: dict) -> bool:
    match = tiers_df[tiers_df["piece_id"] == piece_id]
    if match.empty:
        return False
    return int(match.iloc[0]["tier_index"]) <= state.get("unlocked_up_to_tier", 0)


def tier_progress(tiers_df: pd.DataFrame, state: dict) -> dict:
    """目前最前緣難度層的過關進度，給 UI／`mark_passed()` 共用：
    `{"tier_index", "tier_label", "n_passed", "n_total", "threshold", "is_max_tier"}`。
    """
    frontier_tier = state.get("unlocked_up_to_tier", 0)
    passed = set(state.get("passed_piece_ids", []))
    tier_rows = tiers_df[tiers_df["tier_index"] == frontier_tier]
    n_total = len(tier_rows)
    n_passed = int(tier_rows["piece_id"].astype(int).isin(passed).sum())
    label = tier_rows["tier_label"].iloc[0] if n_total else "?"
    max_tier = int(tiers_df["tier_index"].max())
    return {
        "tier_index": frontier_tier, "tier_label": label,
        "n_passed": n_passed, "n_total": n_total,
        "threshold": UNLOCK_TIER_PASS_THRESHOLD, "is_max_tier": frontier_tier >= max_tier,
    }


def mark_passed(piece_id: int, tiers_df: pd.DataFrame, state: dict) -> dict:
    """回傳更新後的新 state（不就地修改傳入的 dict，呼叫端自己決定要不要
    存檔），過關的曲子加進 `passed_piece_ids`；如果這首所在層的過關比例
    達到 `UNLOCK_TIER_PASS_THRESHOLD`，晉級到下一層（用 while 迴圈，萬一
    一次就跨好幾層——例如某層曲子數很少——也能一次晉到該在的層，不會卡在
    中間；沒有達到門檻的話前緣原地不動，不會後退，呼應「不做硬性退級」的
    既有決定）。
    """
    new_state = {
        "unlocked_up_to_tier": state.get("unlocked_up_to_tier", 0),
        "passed_piece_ids": list(state.get("passed_piece_ids", [])),
        "attempts": list(state.get("attempts", [])),  # 練習紀錄要原樣保留，不能因為過關就被洗掉
    }
    if piece_id not in new_state["passed_piece_ids"]:
        new_state["passed_piece_ids"].append(piece_id)

    passed_set = set(new_state["passed_piece_ids"])
    max_tier = int(tiers_df["tier_index"].max())
    frontier = new_state["unlocked_up_to_tier"]
    while frontier < max_tier:
        tier_piece_ids = tiers_df.loc[tiers_df["tier_index"] == frontier, "piece_id"].astype(int)
        n_total = len(tier_piece_ids)
        if n_total == 0:
            break
        n_passed = tier_piece_ids.isin(passed_set).sum()
        if n_passed / n_total >= UNLOCK_TIER_PASS_THRESHOLD:
            frontier += 1
        else:
            break
    new_state["unlocked_up_to_tier"] = frontier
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
    tp = tier_progress(tiers_df, state)
    tier_note = ("（已經是最高層）" if tp["is_max_tier"]
                 else f"（這層過關 {tp['n_passed']}/{tp['n_total']}，達 {tp['threshold']:.0%} 解鎖下一層）")
    return f"已過關 {n_passed}/{total} 首，目前在「{tp['tier_label']}」難度層 {tier_note}"


if __name__ == "__main__":
    # 簡單的自我檢查：初始狀態、整層解鎖、過關比例達門檻晉級、存檔/讀檔往返。
    import math
    import sys
    import tempfile

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    from piece_difficulty import list_pig_pieces  # noqa: F401  (僅供人工確認有這個相依，不在此用到)

    tiers_df = pd.read_csv("piece_tiers.csv")
    state = _default_state()
    print("初始：", progress_summary(tiers_df, state))

    tier0_ids = tiers_df.loc[tiers_df["tier_index"] == 0, "piece_id"].astype(int).tolist()
    tier1_ids = tiers_df.loc[tiers_df["tier_index"] == 1, "piece_id"].astype(int).tolist()
    first_piece_id, second_piece_id = tier0_ids[0], tier0_ids[1]
    tier1_piece_id = tier1_ids[0]

    print(f"初級第 2 首 piece_id={second_piece_id} 一開始就解鎖了嗎（應該要，整層一起解鎖）：",
          is_unlocked(second_piece_id, tiers_df, state))
    print(f"中級第 1 首 piece_id={tier1_piece_id} 一開始解鎖了嗎（應該還沒）：",
          is_unlocked(tier1_piece_id, tiers_df, state))

    state = mark_passed(first_piece_id, tiers_df, state)
    print("只過第一首後，前緣層還是初級嗎（應該是，還沒到 80%）：", state["unlocked_up_to_tier"] == 0)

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
    print("過關後練習紀錄還在：", len(state["attempts"]) == 1)
    print("這首的紀錄：", attempts_for_piece(state, first_piece_id))

    # 把初級剩下的曲子過到門檻（80%），確認會晉級到中級、中級曲子才解鎖。
    n_needed = math.ceil(UNLOCK_TIER_PASS_THRESHOLD * len(tier0_ids))
    for pid in tier0_ids[:n_needed]:
        state = mark_passed(pid, tiers_df, state)
    print(f"過關 {n_needed}/{len(tier0_ids)}（達 {UNLOCK_TIER_PASS_THRESHOLD:.0%}）後晉級到中級了嗎（應該要）：",
          state["unlocked_up_to_tier"] == 1)
    print(f"中級第 1 首現在解鎖了嗎（應該要）：", is_unlocked(tier1_piece_id, tiers_df, state))
    print("晉級後摘要：", progress_summary(tiers_df, state))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, "progress.json")
        save_progress(state, tmp_path)
        print("含紀錄的存檔/讀檔往返一致：", load_progress(tmp_path) == state)

    old_format = {"unlocked_up_to_index": 3, "passed_piece_ids": [1, 2]}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = os.path.join(tmpdir, "progress.json")
        save_progress(old_format, tmp_path)
        reloaded_old = load_progress(tmp_path)
        print("舊格式檔案讀進來會補上空的 attempts：", reloaded_old["attempts"] == [])
        print("舊格式的 unlocked_up_to_index 不會被誤用，重新從第 0 層開始：",
              reloaded_old["unlocked_up_to_tier"] == 0)
