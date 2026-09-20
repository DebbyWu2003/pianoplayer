"""規則式資料擴增（回應 `pitch_difference_model_analysis_2026-09-10.md` §7 建議 1）。

論文（Guan & Zhao 2022 §4.2.1）用 PIG 的指法規則分佈合成音階、琶音、訓練集沒
出現過的和弦組合，加進訓練集：`Mgen` +1.23pt、`Mhigh` +0.9pt。本專案沒有論文
內部那份「PIG 指法規則分佈」，改用本專案既有、`bilstm_pp_aux.py` 也用過的
PianoPlayer 規則引擎（`pianoplayer.hand.Hand.generate()`）幫合成的音階／琶音／
和弦序列標出物理上合理的指法——這是貨真價實的「規則式」標註來源，但跟論文的
方法不同，要注意一個已知落差：PianoPlayer 單獨對真實 PIG 資料的指法準確率只有
~44%（見 `model_comparison_2026-07-31.md`），所以這些合成標籤是「physically
plausible」而非「跟人類標註者一致」。

涵蓋範圍
--------
- 12 個調的大調／自然小調音階，2 個八度，上行+下行
- 12 個調的大調／小調琶音（分解三和絃），2 個八度，上行+下行
- 12 個調 × {大三、小三、屬七、減七} × 所有轉位的 block 和弦練習
  （PIG piece 31–150 以 Bach/Mozart/Chopin 為主，調性與和絃型態分布本來就
  有限，這批刻意覆蓋 12 個調＋七和絃，補訓練集沒出現過的和絃組合）

只在 `pitch_difference.py` 加 "aug" 參數時使用（見該檔案），不影響任何既有腳本
或既有結果。
"""

from __future__ import annotations

import os
import sys

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pianoplayer.hand import Hand  # noqa: E402
from pianoplayer.models import INote  # noqa: E402

from pig_pipeline import NoteEvent, PieceData, is_black_key, keypos_midi  # noqa: E402

NOTE_DUR = 0.4  # 秒／音，中庸速度四分音符
MAJOR_STEPS = [2, 2, 1, 2, 2, 2, 1]
NATURAL_MINOR_STEPS = [2, 1, 2, 2, 1, 2, 2]
MAJOR_TRIAD = [0, 4, 7]
MINOR_TRIAD = [0, 3, 7]
DOM7 = [0, 4, 7, 10]
DIM7 = [0, 3, 6, 9]

RH_BASE = 60  # C4：右手音階/琶音/和弦起始八度
LH_BASE = 36  # C2：左手起始八度


def _scale_midis(root: int, steps: list[int], base: int, octaves: int = 2) -> list[int]:
    seq = [base + root]
    cur = base + root
    for _ in range(octaves):
        for s in steps:
            cur += s
            seq.append(cur)
    return seq


def _arpeggio_midis(root: int, triad: list[int], base: int, octaves: int = 2) -> list[int]:
    seq: list[int] = []
    for octv in range(octaves):
        for iv in triad:
            seq.append(base + root + octv * 12 + iv)
    seq.append(base + root + octaves * 12)
    return seq


def _up_down(seq: list[int]) -> list[int]:
    """上行走完接下行，共用頂端音（不重複），模擬音階/琶音練習的來回彈法。"""
    return seq + seq[-2::-1]


def _events_from_groups(groups: list[list[int]]) -> tuple[list[NoteEvent], list[INote]]:
    """groups：時間序列，每步一個 MIDI 音高列表（len 1=單音、len>1=同時按下的和弦）。"""
    events: list[NoteEvent] = []
    notes: list[INote] = []
    chord_id = 0
    for t, midis in enumerate(groups):
        is_chord = len(midis) > 1
        ordered = sorted(midis)
        cid = chord_id if is_chord else -1
        for k, m in enumerate(ordered):
            black = bool(is_black_key(m))
            x = keypos_midi(m)
            events.append(NoteEvent(
                midi=int(m), onset=float(t) * NOTE_DUR, duration=NOTE_DUR,
                is_black=black, key_x=x, is_chord=is_chord,
                chord_id=cid, chord_nr=k, n_in_chord=len(ordered),
            ))
            notes.append(INote(
                pitch=int(m), time=float(t) * NOTE_DUR, duration=NOTE_DUR,
                isBlack=black, x=x, isChord=is_chord, chordID=cid,
                chordnr=k, NinChord=len(ordered), fingering=0, is_anchor=False,
            ))
        if is_chord:
            chord_id += 1
    return events, notes


def _label_with_pianoplayer(notes: list[INote], hand_side: str) -> list[int]:
    if len(notes) >= 2:
        Hand(notes, side=hand_side, size="M").generate()
    return [max(0, min(4, int(n.fingering) - 1)) for n in notes]


_next_piece_id = [9000]


def _make_piece(groups: list[list[int]], hand_side: str, tag: str) -> PieceData:
    events, notes = _events_from_groups(groups)
    y = _label_with_pianoplayer(notes, hand_side)
    _next_piece_id[0] += 1
    n = len(events)
    return PieceData(
        file_path=f"<synthetic:{tag}>",
        piece_id=_next_piece_id[0],
        X=np.zeros((n, 10), dtype=np.float32),  # 佔位：pitch_difference.py 的
        # to_pdf_pieces() 只用 events/y 重建 X，這個欄位不會被讀到。
        y=np.array(y, dtype=np.int64),
        events=events,
    )


def build_augmentation_pieces(hand_side: str) -> list[PieceData]:
    """回傳合成訓練曲目列表（單手），供直接併入 `collect_piece_sequences` 的輸出。"""
    base = RH_BASE if hand_side == "right" else LH_BASE
    pieces: list[PieceData] = []

    for root in range(12):
        for name, steps in (("major", MAJOR_STEPS), ("minor", NATURAL_MINOR_STEPS)):
            seq = _up_down(_scale_midis(root, steps, base))
            pieces.append(_make_piece([[m] for m in seq], hand_side, f"scale:{name}:{root}"))

        for name, triad in (("major", MAJOR_TRIAD), ("minor", MINOR_TRIAD)):
            seq = _up_down(_arpeggio_midis(root, triad, base))
            pieces.append(_make_piece([[m] for m in seq], hand_side, f"arpeggio:{name}:{root}"))

    # 訓練集沒出現過的和弦組合：12 個調 x {大三/小三/屬七/減七} x 所有轉位
    chord_groups: list[list[int]] = []
    for root in range(12):
        for triad in (MAJOR_TRIAD, MINOR_TRIAD, DOM7, DIM7):
            for inv in range(len(triad)):
                inverted = triad[inv:] + [iv + 12 for iv in triad[:inv]]
                chord_groups.append([base + root + iv for iv in inverted])

    chunk = 16  # 切成多首短「和弦練習」小曲，避免單一超長序列拖慢批次分桶
    for i in range(0, len(chord_groups), chunk):
        seg = chord_groups[i:i + chunk]
        pieces.append(_make_piece(seg, hand_side, f"chords:{i // chunk}"))

    return pieces
