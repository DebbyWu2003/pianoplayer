import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import mido
import pytest

from validate_emotion_scoring import HIGH_AROUSAL_QUADRANTS, LOW_AROUSAL_QUADRANTS, _quadrant_from_filename, compute_piece_arousal

TICKS_PER_BEAT = 480
TEMPO = 480_000  # 1 tick = 1ms，跟 test_midi_note_reader.py 同一個慣例


def _build_midi(path: str, events: list[tuple[int, mido.Message]]) -> None:
    mid = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=TEMPO, time=0))
    last_tick = 0
    for abs_tick, msg in sorted(events, key=lambda e: e[0]):
        track.append(msg.copy(time=abs_tick - last_tick))
        last_tick = abs_tick
    mid.save(path)


@pytest.mark.parametrize("filename,expected", [
    ("Q1_abc123_0.mid", "Q1"), ("Q2_xyz_1.mid", "Q2"),
    ("Q3_foo_2.mid", "Q3"), ("Q4_bar_3.mid", "Q4"),
    ("not_a_quadrant_0.mid", None), ("Q5_bad_0.mid", None),
])
def test_quadrant_from_filename(filename, expected):
    assert _quadrant_from_filename("/some/dir/" + filename) == expected


def test_quadrant_sets_cover_all_four_and_do_not_overlap():
    assert HIGH_AROUSAL_QUADRANTS == {"Q1", "Q2"}
    assert LOW_AROUSAL_QUADRANTS == {"Q3", "Q4"}
    assert HIGH_AROUSAL_QUADRANTS.isdisjoint(LOW_AROUSAL_QUADRANTS)


def test_compute_piece_arousal_higher_for_fast_loud_piece(tmp_path):
    """用合成 MIDI 驗證『高唤醒』特徵（快、大聲、斷奏）確實算出比『低唤醒』
    （慢、小聲、圓滑）更高的 perf_arousal，不用跑整個 EMOPIA 語料庫就能測到
    `compute_piece_arousal()` 本身的欄位轉換邏輯是對的。
    """
    high_path = str(tmp_path / "high.mid")
    _build_midi(high_path, [
        (i * 150, mido.Message("note_on", note=60 + (i % 5), velocity=110))
        for i in range(20)
    ] + [
        (i * 150 + 50, mido.Message("note_off", note=60 + (i % 5), velocity=0))
        for i in range(20)
    ])
    low_path = str(tmp_path / "low.mid")
    _build_midi(low_path, [
        (i * 600, mido.Message("note_on", note=60, velocity=40))
        for i in range(20)
    ] + [
        (i * 600 + 580, mido.Message("note_off", note=60, velocity=0))
        for i in range(20)
    ])

    high_arousal = compute_piece_arousal(high_path)
    low_arousal = compute_piece_arousal(low_path)
    assert high_arousal is not None and low_arousal is not None
    assert high_arousal > low_arousal


def test_compute_piece_arousal_returns_none_for_too_few_notes(tmp_path):
    path = str(tmp_path / "tiny.mid")
    _build_midi(path, [
        (0, mido.Message("note_on", note=60, velocity=80)),
        (500, mido.Message("note_off", note=60, velocity=0)),
    ])
    assert compute_piece_arousal(path) is None
