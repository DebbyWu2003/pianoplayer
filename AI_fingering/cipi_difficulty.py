"""CIPI 難度分級 B 部分：對 CIPI 全部 652 首（744 個 MusicXML）算難度特徵。

背景見 `docs/cipi_difficulty_handoff_2026-11-16.md` 第 3 節步驟 3。

做法
----
不另外設計特徵，而是把 MusicXML 轉成**跟 PIG `.txt` 一樣格式**的音符表
（onset_time／offset_time 用秒、channel 0=右手／1=左手），再丟進 PIG 用的同一條
特徵管線（`pig_pipeline._annotate_chords` → `build_note_features` →
`run_pianoplayer_reference_fingering`），最後用 `piece_difficulty.signals_from_features`
算四個訊號。這樣 CIPI 學到的權重才能直接套回 PIG。

為什麼不用 `pianoplayer.core.load_note_sequences`：它的 MusicXML 讀取器時間單位是
「拍（quarter note）」、沒有讀速度標記，但音符密度和跳躍速度都要用秒。所以這裡自己
讀 `<sound tempo>` 建速度表，把拍換成秒。

MusicXML → 音符表的規則
- 左右手：只有 1 個 part 時，staff 1＝右手、staff 2 以上＝左手；有 2 個 part 時
  part 0＝右手、part 1＝左手。
- 速度：`<sound tempo="...">`（每分鐘幾個四分音符），中途換速度會照換。整份樂譜沒有
  速度標記時用 120，並記在 `tempo_missing`，分析時可以分開看。
- 略過：休止符、裝飾音（grace）、cue 音、延音線後半（tie stop），不展開反覆記號。

CIPI 是限制授權資料：特徵表 `cipi_cache/cipi_features.csv` 含 Henle 級數，放在
gitignore 的 `cipi_cache/` 裡，不進 git。

用法
----
  python cipi_difficulty.py            # 算全部（PianoPlayer 結果有快取，可中斷續跑）
  python cipi_difficulty.py --limit 5  # 只算前 5 首，測試用
"""

from __future__ import annotations

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from piece_difficulty import SIGNAL_COLUMNS, signals_from_features
from pig_pipeline import (
    _annotate_chords,
    _pp_aux_columns_to_features,
    build_note_features,
    run_pianoplayer_reference_fingering,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CIPI_DIR = os.path.join(HERE, "..", "..", "CIPI")
CACHE_DIR = os.path.join(HERE, "cipi_cache")
FEATURES_CSV = os.path.join(CACHE_DIR, "cipi_features.csv")
DEFAULT_QPM = 120.0

_STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def cipi_dir() -> str:
    return os.environ.get("CIPI_DIR") or DEFAULT_CIPI_DIR


def load_index() -> dict[str, dict]:
    path = os.path.join(cipi_dir(), "index.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到 CIPI 的 index.json（{path}）。請把 CIPI/ 放在跟 pianoplayer 並排的位置，"
            "或設定環境變數 CIPI_DIR。"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# MusicXML → PIG 格式音符表
# ---------------------------------------------------------------------------

def _midi(note_el: ET.Element) -> int | None:
    pitch = note_el.find("pitch")
    if pitch is None:
        return None
    step = pitch.findtext("step")
    octave = pitch.findtext("octave")
    if step not in _STEP_TO_SEMITONE or octave is None:
        return None
    alter = pitch.findtext("alter")
    alter_val = int(round(float(alter))) if alter else 0
    return _STEP_TO_SEMITONE[step] + alter_val + (int(octave) + 1) * 12


def _int_text(el: ET.Element, tag: str, default: int = 0) -> int:
    txt = el.findtext(tag)
    try:
        return int(float(txt)) if txt else default
    except ValueError:
        return default


def parse_musicxml_notes(path: str) -> tuple[pd.DataFrame, bool]:
    """回傳 (PIG 格式音符表, tempo_missing)。時間單位是秒。"""
    root = ET.parse(path).getroot()
    parts = root.findall("part")
    raw: list[tuple[float, float, int, int]] = []  # (onset_q, dur_q, midi, channel)
    tempo_events: list[tuple[float, float]] = []    # (offset_q, qpm)

    for part_idx, part_el in enumerate(parts):
        divisions = 1
        offset = 0.0
        last_onset = 0.0
        for measure_el in part_el.findall("measure"):
            for child in measure_el:
                tag = child.tag
                if tag == "attributes":
                    d = child.findtext("divisions")
                    if d:
                        divisions = max(1, int(float(d)))
                    continue
                if tag in ("sound", "direction"):
                    snd = child if tag == "sound" else child.find("sound")
                    if snd is not None and snd.get("tempo"):
                        try:
                            qpm = float(snd.get("tempo"))
                            if qpm > 0:
                                tempo_events.append((offset, qpm))
                        except ValueError:
                            pass
                    continue
                if tag == "backup":
                    offset = max(0.0, offset - _int_text(child, "duration") / divisions)
                    continue
                if tag == "forward":
                    offset += _int_text(child, "duration") / divisions
                    continue
                if tag != "note":
                    continue

                if child.find("grace") is not None or child.find("cue") is not None:
                    continue
                dur = _int_text(child, "duration") / divisions
                is_chord_member = child.find("chord") is not None
                onset = last_onset if is_chord_member else offset
                if not is_chord_member:
                    last_onset = offset
                    offset += dur

                if child.find("rest") is not None:
                    continue
                if any(t.get("type") == "stop" for t in child.findall("tie")):
                    continue
                midi = _midi(child)
                if midi is None:
                    continue
                if len(parts) >= 2:
                    channel = 0 if part_idx == 0 else 1
                else:
                    staff = _int_text(child, "staff", 1)
                    channel = 0 if staff <= 1 else 1
                raw.append((onset, dur, midi, channel))

    tempo_missing = not tempo_events
    df = pd.DataFrame(raw, columns=["onset_q", "dur_q", "temp_midi", "channel"])
    if df.empty:
        return df, tempo_missing

    to_sec = _tempo_map(tempo_events)
    df["onset_time"] = to_sec(df["onset_q"].values)
    df["offset_time"] = to_sec((df["onset_q"] + df["dur_q"]).values)
    df["onset_vel"] = 64
    df["finger_number"] = 1  # 不用指法標註，只是讓欄位格式跟 PIG 一樣
    df = df.drop_duplicates(subset=["onset_q", "temp_midi", "channel"])
    df = df.sort_values(["onset_time", "temp_midi"]).reset_index(drop=True)
    return df[["onset_time", "offset_time", "temp_midi", "onset_vel", "channel", "finger_number"]], tempo_missing


def _tempo_map(tempo_events: list[tuple[float, float]]):
    """拍 → 秒。tempo_events 是 (拍位置, 每分鐘四分音符數)，多個 part 重複的會合併。"""
    events = sorted({(round(o, 6), q) for o, q in tempo_events})
    # 同一拍位置有多個值時取最後一個
    dedup: dict[float, float] = {}
    for o, q in events:
        dedup[o] = q
    if not dedup or min(dedup) > 0:
        first_qpm = dedup[min(dedup)] if dedup else DEFAULT_QPM
        dedup[0.0] = dedup.get(0.0, first_qpm)
    starts = np.array(sorted(dedup))
    qpms = np.array([dedup[s] for s in starts])
    sec_per_q = 60.0 / qpms
    seg_sec = np.concatenate([[0.0], np.cumsum(np.diff(starts) * sec_per_q[:-1])])

    def convert(q: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(starts, q, side="right") - 1, 0, len(starts) - 1)
        return seg_sec[idx] + (q - starts[idx]) * sec_per_q[idx]

    return convert


# ---------------------------------------------------------------------------
# 單一樂章 → 四個訊號
# ---------------------------------------------------------------------------

def _pp_cache_path(rel_path: str, channel: int) -> str:
    safe = rel_path.replace("/", "__").replace("\\", "__")
    return os.path.join(CACHE_DIR, "pp", f"{safe}.{channel}.npz")


def movement_signals(rel_path: str) -> dict:
    """單一樂章檔：兩手分別算四個訊號再平均（跟 PIG 的 compute_piece_signals 一致）。"""
    full = os.path.join(cipi_dir(), "scores", rel_path)
    df, tempo_missing = parse_musicxml_notes(full)
    out = {"rel_path": rel_path, "tempo_missing": tempo_missing, "n_notes": len(df)}
    hands = []
    for ch in (0, 1):
        df_hand = df[df["channel"] == ch].copy()
        if len(df_hand) < 2:
            continue
        df_hand = _annotate_chords(df_hand).reset_index(drop=True)
        cache = _pp_cache_path(rel_path, ch)
        if os.path.exists(cache) and len(np.load(cache)["pp_cost"]) == len(df_hand):
            c = np.load(cache)
            df_aux = df_hand.assign(pp_finger=c["pp_finger"], pp_cost=c["pp_cost"])
        else:
            df_aux = run_pianoplayer_reference_fingering(df_hand, "right" if ch == 0 else "left")
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(cache, pp_finger=df_aux["pp_finger"].values.astype(np.int64),
                     pp_cost=df_aux["pp_cost"].values.astype(np.float32))
        X = np.hstack([build_note_features(df_hand), _pp_aux_columns_to_features(df_aux)])
        sig = signals_from_features(df_hand["onset_time"].values.astype(np.float64), X)
        if sig is not None:
            hands.append(sig)
    if hands:
        out.update(dict(zip(SIGNAL_COLUMNS, np.array(hands).mean(axis=0))))
    out["n_hands"] = len(hands)
    return out


def _safe_movement_signals(rel_path: str) -> dict:
    t0 = time.time()
    try:
        out = movement_signals(rel_path)
    except Exception as exc:  # 單一檔失敗不中斷整批
        out = {"rel_path": rel_path, "error": f"{type(exc).__name__}: {exc}"}
    out["seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# 全部作品
# ---------------------------------------------------------------------------

def compute_all(limit: int | None = None, workers: int = 4) -> pd.DataFrame:
    index = load_index()
    keys = sorted(index)[:limit] if limit else sorted(index)
    jobs = [(k, mv, p) for k in keys for mv, p in index[k]["path"].items()]
    print(f"{len(keys)} 首作品、{len(jobs)} 個樂章檔，用 {workers} 個行程計算...")

    results: dict[str, dict] = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_safe_movement_signals, p): p for _, _, p in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results[r["rel_path"]] = r
            if "error" in r:
                print(f"  ⚠️ {r['rel_path']}：{r['error']}")
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}（{time.time() - t0:.0f} 秒）", flush=True)

    rows = []
    for k, mv, p in jobs:
        r = results[p]
        rows.append({"cipi_key": k, "movement": mv, "henle": int(index[k]["henle"]), **r})
    mv_df = pd.DataFrame(rows)
    os.makedirs(CACHE_DIR, exist_ok=True)
    mv_df.to_csv(os.path.join(CACHE_DIR, "cipi_movement_features.csv"), index=False, encoding="utf-8-sig")

    work_df = aggregate_works(mv_df)
    work_df.to_csv(FEATURES_CSV, index=False, encoding="utf-8-sig")
    print(f"\n樂章層級：{len(mv_df)} 筆，作品層級：{len(work_df)} 筆 → {FEATURES_CSV}")
    return work_df


def aggregate_works(mv_df: pd.DataFrame) -> pd.DataFrame:
    """多樂章作品：每個訊號同時存「平均」和「最大值」兩種版本，之後分析兩種都比。"""
    ok = mv_df.dropna(subset=SIGNAL_COLUMNS)
    agg = {}
    for c in SIGNAL_COLUMNS:
        agg[f"{c}_mean"] = (c, "mean")
        agg[f"{c}_max"] = (c, "max")
    work = ok.groupby("cipi_key").agg(
        henle=("henle", "first"), n_movements=("movement", "count"),
        n_notes=("n_notes", "sum"), tempo_missing=("tempo_missing", "mean"), **agg,
    ).reset_index()
    return work


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    compute_all(limit=args.limit, workers=args.workers)


if __name__ == "__main__":
    main()
