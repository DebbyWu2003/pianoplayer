"""Phase A2（聲音/情緒評分計劃 §4）：把使用者這次演奏偵測到的逐音符明細
（`pipeline.analyze()` 的 `detail`）對齊到練習譜的固定指法參考
（`transcribe_notes.py` 存的 `reference_fingering.json`），供下游的聲音指標
（`sound_metrics.py`，Phase A3）逐音比較節奏/力度/奏法。

背景
----
`learning_gate.score_against_reference()`（Phase 4）已經做過「音高 LCS 對齊＋算指法
符合率」，但只回傳一個 match_rate 數字，不保留逐音配對明細（哪個使用者音符對到哪個
參考音符、對不到的音符是哪些）。這裡重用同一套對齊方法（`learning_gate._align_by_pitch`，
不複製一份），但回傳完整的配對表，給 Phase A3 的節奏/力度指標用。

⚠️ 已知限制
----
- **和弦內部順序**：真實演奏時，同時按下的和弦，MIDI 的 note_on 先後順序會有些微
  差異（手指不是物理上同時落下），`detail_df` 依 onset 排序後，和弦內的音符順序可能
  跟參考序列的和弦內順序不一樣，LCS 逐一比對會對歪。做法：對齊前先把「onset 差在
  `chord_tol_s` 內」的音視為同一組和弦，組內統一依音高由低到高排序，演奏端和參考端
  都做這個處理（細節見 `_chord_grouped_order()`）。
- **參考端的和弦其實不是真的同時**：`reference_fingering.json` 裡的 `time`
  （`pianoplayer.musicxml_io.noteseq_from_part()` 讀回來的）對和弦音符會套用
  `chord_note_stagger_s`（預設 0.05，單位跟 `time` 一樣是量化後的拍數，不是秒數——
  見 `docs/audio_expression_phaseA0_report_2026-10-30.md` §2）人工錯開，讓單聲部的
  指法演算法可以把和弦當成極短的音符序列處理。所以參考端的和弦分組容忍度
  `REF_CHORD_TOL_BEATS` 不能設成 0，要蓋住這個已知的錯開幅度，不是跟使用者端共用
  同一個（以秒為單位的）`chord_tol_s`。
- **LCS 在錯音很多時可能對歪**：這是最長共同子序列，不是真正的音樂對齊演算法
  （不考慮節奏結構），使用者彈得正確率太低時，配對結果可能不符合直覺。如果之後發現
  這是個問題，可以換成 `parangonar`（pip 套件）的 `DualDTWNoteMatcher`——這次沒有換，
  照計劃書規劃先用現成的 LCS。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHORD_TOL_S_DEFAULT = 0.05  # 演奏端（真實秒數）和弦分組容忍度
REF_CHORD_TOL_BEATS = 0.06  # 參考端（量化拍數）和弦分組容忍度，起始值，待 A6 校準——
# 蓋住 transcribe_notes 讀回指法時套用的 chord_note_stagger_s=0.05 和弦錯開幅度，
# 留一點餘裕避免浮點誤差剛好卡在邊界上。
HAND_NAME_TO_REF_KEY = {"Right": "right", "Left": "left"}  # 跟 learning_gate 同一份對照表


def _align_by_pitch(user_pitches: list[int], ref_pitches: list[int]) -> list[tuple[int, int]]:
    """標準 LCS（最長共同子序列）動態規劃。原本定義在 `learning_gate.py`，Phase A5
    把 `performance_alignment` 接進 `pipeline.py` 時發現：`learning_gate.py` 本身會
    `import pipeline`，如果這支函式留在 `learning_gate.py`、`performance_alignment.py`
    又要 `import` 它，會變成 `pipeline → performance_alignment → learning_gate →
    pipeline` 的循環 import，Python 直接噴 `ImportError`。這支函式本身沒有任何依賴，
    搬到這裡（`performance_alignment.py` 比 `pipeline.py` 層級低，`learning_gate.py`
    比 `pipeline.py` 層級高）解決循環，`learning_gate.py` 改成反過來
    `from performance_alignment import _align_by_pitch`，呼叫端完全不用改。
    找出兩條音高序列裡，保持原本先後順序、音高完全相同的最長配對——兩邊各自多出來的
    音符（使用者漏彈/多彈/彈錯音、或這次沒偵測到）自然被跳過，不勉強配對。回傳
    (使用者音符索引, 參考序列索引) 的配對清單。
    """
    n, m = len(user_pitches), len(ref_pitches)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if user_pitches[i - 1] == ref_pitches[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = dp[i - 1][j] if dp[i - 1][j] >= dp[i][j - 1] else dp[i][j - 1]

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        if user_pitches[i - 1] == ref_pitches[j - 1]:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _chord_grouped_order(times: np.ndarray, pitches: np.ndarray, tol: float) -> list[int]:
    """依時間排序後，把『跟同一組裡前一個音的時間差 <= tol』的音視為同一組
    （和弦），組內依音高由低到高重新排序——消除「同時按下的和弦，偵測或量化
    順序被打亂」的問題。回傳一個排列：新順序底下第 k 個是原始陣列的第幾個索引。
    """
    n = len(times)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: (times[i], pitches[i]))
    groups: list[list[int]] = [[order[0]]]
    for idx in order[1:]:
        if times[idx] - times[groups[-1][-1]] <= tol:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    result: list[int] = []
    for g in groups:
        result.extend(sorted(g, key=lambda i: pitches[i]))
    return result


def build_self_alignment(detail_df: pd.DataFrame) -> dict:
    """沒有固定指法參考（`reference`）時的退路（Phase A5）：把每個使用者音符都當成
    『跟自己比』，產生跟 `align_performance_to_reference()` 格式相容的
    `pairs`/`missed`/`extra`/`per_hand`，但 `ref_time`/`ref_beat`/`ref_duration`/
    `ref_finger` 全部是 `None`——沒有參考可以比對正確性/節奏/跟參考的符合度，只能描述
    演奏本身的力度平均度/聲部平衡/奏法（`sound_metrics.dynamics()`/`articulation()`
    不需要 `ref_*` 欄位就能算；`note_accuracy()`/`timing()` 不應該拿這個退路的結果去算，
    呼叫端要跳過，不是這支函式自己判斷要不要跳過）。`missed`/`extra` 永遠是空的
    （沒有「漏彈」或「多彈」的概念，因為沒有參考可以比）。
    """
    rows = []
    for hand_name, group in detail_df.groupby("hand"):
        g = group.sort_values("onset").reset_index(drop=True)
        for i, row in g.iterrows():
            frame_offset = row.get("frame_offset")
            onset = float(row["onset"])
            rows.append({
                "hand": hand_name, "user_idx": int(i), "ref_idx": None,
                "pitch": int(row["midi_note"]), "perf_onset": onset,
                "ref_time": None, "ref_beat": None,
                "velocity": float(row.get("velocity")) if pd.notna(row.get("velocity")) else None,
                "key_offset": float(row.get("key_offset")) if pd.notna(row.get("key_offset")) else None,
                "perf_duration": (float(frame_offset) - onset) if pd.notna(frame_offset) else None,
                "ref_duration": None,
                "real_finger": int(row["real_finger"]) if pd.notna(row.get("real_finger")) else None,
                "ref_finger": None,
            })
    pairs = pd.DataFrame(rows)
    per_hand = {
        hand: {"n_ref": 0, "n_user": int(n), "n_pairs": int(n)}
        for hand, n in (pairs["hand"].value_counts().items() if len(pairs) else [])
    }
    return {"pairs": pairs, "missed": pd.DataFrame(), "extra": pd.DataFrame(), "per_hand": per_hand}


def align_performance_to_reference(
    detail_df: pd.DataFrame, reference: dict, *, chord_tol_s: float = CHORD_TOL_S_DEFAULT,
) -> dict:
    """逐手把 `detail_df`（`pipeline.analyze()` 的 `detail`，需要有
    `hand`/`onset`/`midi_note`/`real_finger` 欄位，`velocity`/`frame_offset` 可選）
    對齊到 `reference`（`load_or_generate_reference_fingering()` 讀出來的固定指法）。

    回傳
    ----
      pairs: DataFrame，欄位 hand/user_idx/ref_idx/pitch/perf_onset/ref_time/ref_beat/
             velocity/key_offset/perf_duration/ref_duration/real_finger/ref_finger
      missed: DataFrame（參考有、使用者沒彈到的音），欄位 hand/ref_idx/pitch/ref_time/
              ref_beat/ref_finger
      extra: DataFrame（使用者多彈、或彈錯而對不到任何參考音的音），欄位
             hand/user_idx/pitch/perf_onset/real_finger
      per_hand: {hand: {n_ref, n_user, n_pairs}}

    `user_idx`／`ref_idx` 是「這隻手」內部的位置索引（不是整個 `detail_df` 的原始
    index），分別對應 `detail_df[detail_df.hand==hand].reset_index(drop=True)` 的列號
    和 `reference[ref_key]` 清單的列號，方便呼叫端直接用 `.iloc[]`／`[]` 取回原始資料。
    """
    pairs_rows: list[dict] = []
    missed_rows: list[dict] = []
    extra_rows: list[dict] = []
    per_hand: dict[str, dict] = {}

    for hand_name, ref_key in HAND_NAME_TO_REF_KEY.items():
        ref_notes = reference.get(ref_key) or []
        user_group = detail_df[detail_df["hand"] == hand_name].reset_index(drop=True)
        n_ref, n_user = len(ref_notes), len(user_group)
        if n_ref == 0 and n_user == 0:
            continue

        user_order = (
            _chord_grouped_order(user_group["onset"].to_numpy(), user_group["midi_note"].to_numpy(), chord_tol_s)
            if n_user else []
        )
        ref_times = np.array([n["time"] for n in ref_notes], dtype=float)
        ref_pitches = np.array([n["pitch"] for n in ref_notes], dtype=float)
        ref_order = _chord_grouped_order(ref_times, ref_pitches, REF_CHORD_TOL_BEATS) if n_ref else []

        user_pitches_grouped = [int(user_group.iloc[i]["midi_note"]) for i in user_order]
        ref_pitches_grouped = [int(ref_notes[i]["pitch"]) for i in ref_order]
        grouped_pairs = _align_by_pitch(user_pitches_grouped, ref_pitches_grouped)

        matched_user: set[int] = set()
        matched_ref: set[int] = set()
        for gu, gr in grouped_pairs:
            user_idx, ref_idx = user_order[gu], ref_order[gr]
            matched_user.add(user_idx)
            matched_ref.add(ref_idx)

            row = user_group.iloc[user_idx]
            ref_note = ref_notes[ref_idx]
            onset = float(row["onset"])
            frame_offset = row.get("frame_offset")
            key_offset = row.get("key_offset")
            pairs_rows.append({
                "hand": hand_name, "user_idx": int(user_idx), "ref_idx": int(ref_idx),
                "pitch": int(row["midi_note"]),
                "perf_onset": onset,
                "ref_time": float(ref_note["time"]),
                "ref_beat": ref_note.get("beat"),
                "velocity": float(row.get("velocity")) if pd.notna(row.get("velocity")) else None,
                # `perf_duration` 用 frame_offset（含踏板延音），`key_offset` 另外保留手指
                # 實際放開琴鍵的時間（跟踏板無關）——Phase A3 的 legato 比例要用 key_offset，
                # 跟踏板覆蓋率/混濁風險分開評，兩者不能混用同一個時間點（Phase A3 開工時
                # 發現 A2 當初漏了這欄，這裡補上，見 Phase A3 報告）。
                "key_offset": float(key_offset) if pd.notna(key_offset) else None,
                "perf_duration": (float(frame_offset) - onset) if pd.notna(frame_offset) else None,
                "ref_duration": ref_note.get("duration"),
                "real_finger": int(row["real_finger"]) if pd.notna(row.get("real_finger")) else None,
                "ref_finger": int(ref_note.get("finger", 0)),
            })

        for i in range(n_user):
            if i in matched_user:
                continue
            row = user_group.iloc[i]
            extra_rows.append({
                "hand": hand_name, "user_idx": int(i), "pitch": int(row["midi_note"]),
                "perf_onset": float(row["onset"]),
                "real_finger": int(row["real_finger"]) if pd.notna(row.get("real_finger")) else None,
            })

        for i in range(n_ref):
            if i in matched_ref:
                continue
            note = ref_notes[i]
            missed_rows.append({
                "hand": hand_name, "ref_idx": int(i), "pitch": int(note["pitch"]),
                "ref_time": float(note["time"]), "ref_beat": note.get("beat"),
                "ref_finger": int(note.get("finger", 0)),
            })

        per_hand[hand_name] = {"n_ref": n_ref, "n_user": n_user, "n_pairs": len(grouped_pairs)}

    return {
        "pairs": pd.DataFrame(pairs_rows),
        "missed": pd.DataFrame(missed_rows),
        "extra": pd.DataFrame(extra_rows),
        "per_hand": per_hand,
    }
