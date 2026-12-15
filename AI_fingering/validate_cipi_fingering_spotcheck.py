"""混合曲庫：用 CIPI 本身帶的編者指法（稀疏的 `<fingering>` 標註）抽查模型
生成的指法合不合理——不是嚴謹的驗證（編者指法本身覆蓋率低、也不代表唯一
正確答案，只是「這個人這樣編」），但聊勝於無，寫法比照本專案一貫的抽查
風格（`validate_finger_prototype_against_gt.py` 等）。

背景
----
`docs/windows_handoff_2026-12-09.md` §6／`TODO.md`「混合曲庫」：用 64 個帶
編者指法的 CIPI 檔案抽查模型指法。2026-12-15 這次只在 Henle 1~3（混合曲庫
實際收錄的 109 首）範圍內抽查，找到 32 個樂章檔帶非零 `<fingering>` 標註。

方法
----
1. 直接用 ElementTree 讀原始 MusicXML 的 `<fingering>` 標註（稀疏，只有部分
   音符有標），依跟 `cipi_difficulty.parse_musicxml_notes()` 一致的左右手判斷
   規則（2 個 part 時 part0=右手/part1=左手；1 個 part 時 staff 1=右手、
   staff>=2=左手）取出「有標編者指法的音符」序列（音高＋指法，依文件出現
   順序）。
2. 用 `piece_practice_view.load_and_annotate()` 跑模型推論，拿到同一首曲子
   模型生成的完整指法序列（音高＋AI建議指法，依時間順序）。
3. 編者序列是模型序列的稀疏子集，用 `performance_alignment._align_by_pitch()`
   （標準 LCS，本專案過關判定已經在用的同一套演算法）把兩條音高序列對齊，
   只在對齊得上的位置比較指法是否一致／相鄰一指內。

用法
----
  python validate_cipi_fingering_spotcheck.py
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import pandas as pd

from cipi_difficulty import _midi, cipi_dir
from performance_alignment import _align_by_pitch
from piece_practice_view import load_and_annotate

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cipi_cache")


def editorial_fingering_by_hand(path: str) -> dict[str, list[tuple[int, int]]]:
    """回傳 {"right": [(midi, finger), ...], "left": [...]}，只收有標
    `<fingering>` 的音符，依文件出現順序（同一手內）。"""
    root = ET.parse(path).getroot()
    parts = root.findall("part")
    out: dict[str, list[tuple[int, int]]] = {"right": [], "left": []}
    for part_idx, part_el in enumerate(parts):
        for measure_el in part_el.findall("measure"):
            for note_el in measure_el.findall("note"):
                if note_el.find("rest") is not None:
                    continue
                if note_el.find("grace") is not None or note_el.find("cue") is not None:
                    continue
                fingering_el = note_el.find("./notations/technical/fingering")
                if fingering_el is None or not (fingering_el.text or "").strip():
                    continue
                try:
                    finger = int(fingering_el.text.strip())
                except ValueError:
                    continue
                midi = _midi(note_el)
                if midi is None:
                    continue
                if len(parts) >= 2:
                    hand = "right" if part_idx == 0 else "left"
                else:
                    staff_el = note_el.find("staff")
                    staff = int(staff_el.text) if staff_el is not None and staff_el.text else 1
                    hand = "right" if staff <= 1 else "left"
                out[hand].append((midi, finger))
    return out


def spotcheck_piece(piece_id: int, file_path: str) -> dict | None:
    editorial = editorial_fingering_by_hand(file_path)
    if not editorial["right"] and not editorial["left"]:
        return None
    try:
        model_hands = load_and_annotate(file_path)
    except Exception as exc:
        return {"piece_id": piece_id, "error": f"{type(exc).__name__}: {exc}"}

    n_compared = n_exact = n_within1 = 0
    for hand, ed_notes in editorial.items():
        if not ed_notes or hand not in model_hands:
            continue
        model_notes = model_hands[hand]
        ed_pitches = [m for m, _ in ed_notes]
        model_pitches = [n.pitch for n in model_notes]
        pairs = _align_by_pitch(ed_pitches, model_pitches)
        for ed_idx, model_idx in pairs:
            ed_finger = ed_notes[ed_idx][1]
            model_finger = getattr(model_notes[model_idx], "fingering", 0)
            if not model_finger:
                continue
            n_compared += 1
            if ed_finger == model_finger:
                n_exact += 1
            if abs(ed_finger - model_finger) <= 1:
                n_within1 += 1
    if n_compared == 0:
        return {"piece_id": piece_id, "n_compared": 0}
    return {
        "piece_id": piece_id, "n_compared": n_compared,
        "exact_rate": n_exact / n_compared, "within1_rate": n_within1 / n_compared,
    }


def main() -> None:
    mv_df = pd.read_csv(os.path.join(CACHE_DIR, "cipi_movement_features.csv"))
    sub = mv_df[mv_df["henle"] <= 3].copy()

    tiers = pd.read_csv("piece_tiers.csv")
    cipi_tiers = tiers[tiers["source"] == "CIPI"].copy()
    # rel_path 嵌在 file_path 裡（cipi_dir()/scores/rel_path），用這個對回 piece_id。
    rel_to_piece_id = {}
    for _, r in cipi_tiers.iterrows():
        rel = os.path.relpath(r["file_path"], os.path.join(cipi_dir(), "scores")).replace("\\", "/")
        rel_to_piece_id[rel] = int(r["piece_id"])

    results = []
    for _, r in sub.iterrows():
        rel = r["rel_path"]
        piece_id = rel_to_piece_id.get(rel)
        if piece_id is None:
            continue
        full = os.path.join(cipi_dir(), "scores", rel)
        res = spotcheck_piece(piece_id, full)
        if res is not None:
            res["rel_path"] = rel
            results.append(res)
            label = res.get("error") or (
                f"compared={res['n_compared']} exact={res.get('exact_rate', 0):.0%} "
                f"within1={res.get('within1_rate', 0):.0%}"
            )
            print(f"  [{piece_id}] {rel}: {label}")

    df = pd.DataFrame(results)
    df.to_csv("cipi_fingering_spotcheck_results.csv", index=False)
    ok = df[df["n_compared"].fillna(0) > 0] if "n_compared" in df else df.iloc[0:0]
    if len(ok):
        total_compared = ok["n_compared"].sum()
        weighted_exact = (ok["exact_rate"] * ok["n_compared"]).sum() / total_compared
        weighted_within1 = (ok["within1_rate"] * ok["n_compared"]).sum() / total_compared
        print(f"\n共 {len(ok)} 個樂章檔、{int(total_compared)} 個可比對的音符")
        print(f"  整體完全一致率：{weighted_exact:.1%}")
        print(f"  整體相鄰一指內：{weighted_within1:.1%}")
    print("已存到 cipi_fingering_spotcheck_results.csv")


if __name__ == "__main__":
    main()
