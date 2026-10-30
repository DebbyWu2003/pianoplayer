import os
import sys

_AI_FINGERING_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _AI_FINGERING_DIR not in sys.path:
    sys.path.insert(0, _AI_FINGERING_DIR)

import mido
import pytest

from midi_note_reader import read_midi_as_notes, read_midi_pedal

TICKS_PER_BEAT = 480
TEMPO = 480_000  # 480000 microsec/beat / 480 ticks/beat = 1000 microsec/tick = 1ms/tick


def _build_midi(path: str, events: list[tuple[int, mido.Message]]) -> None:
    """`events`：[(絕對時間刻度_ms, message), ...]，不用排序，內部會排序。
    因為 TEMPO/TICKS_PER_BEAT 的比例刻意設成 1 tick = 1 ms，每個事件的絕對
    時間（ms）直接當 tick 數用，測試裡的秒數斷言就能用簡單數字核對。
    """
    mid = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=TEMPO, time=0))
    last_tick = 0
    for abs_tick, msg in sorted(events, key=lambda e: e[0]):
        track.append(msg.copy(time=abs_tick - last_tick))
        last_tick = abs_tick
    mid.save(path)


def test_basic_note_onset_offset_velocity(tmp_path):
    path = str(tmp_path / "basic.mid")
    _build_midi(path, [
        (0, mido.Message("note_on", note=60, velocity=80)),
        (500, mido.Message("note_off", note=60, velocity=0)),
    ])
    df = read_midi_as_notes(path)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["note"] == 60
    assert row["velocity"] == 80
    assert row["onset"] == pytest.approx(0.0)
    assert row["key_offset"] == pytest.approx(0.5)
    assert row["frame_offset"] == pytest.approx(0.5)


def test_retrigger_before_note_off_keeps_both_notes(tmp_path):
    """修正前的 bug：同一音高還沒放開又按下時，前一個音會被 `open_notes`
    的字典賦值直接覆蓋，整筆憑空消失。這裡驗證修正後兩個音都保留。"""
    path = str(tmp_path / "retrigger.mid")
    _build_midi(path, [
        (0, mido.Message("note_on", note=60, velocity=80)),
        (300, mido.Message("note_on", note=60, velocity=100)),  # retrigger，中間沒有 note_off
        (600, mido.Message("note_off", note=60, velocity=0)),
    ])
    df = read_midi_as_notes(path)
    assert len(df) == 2
    first, second = df.iloc[0], df.iloc[1]
    assert first["onset"] == pytest.approx(0.0)
    assert first["key_offset"] == pytest.approx(0.3)
    assert first["velocity"] == 80
    assert second["onset"] == pytest.approx(0.3)
    assert second["key_offset"] == pytest.approx(0.6)
    assert second["velocity"] == 100


def test_no_pedal_events_returns_empty_list(tmp_path):
    path = str(tmp_path / "no_pedal.mid")
    _build_midi(path, [
        (0, mido.Message("note_on", note=60, velocity=80)),
        (500, mido.Message("note_off", note=60, velocity=0)),
    ])
    assert read_midi_pedal(path) == []


def test_pedal_down_up_interval(tmp_path):
    path = str(tmp_path / "pedal.mid")
    _build_midi(path, [
        (0, mido.Message("control_change", control=64, value=100)),
        (800, mido.Message("control_change", control=64, value=0)),
    ])
    intervals = read_midi_pedal(path)
    assert len(intervals) == 1
    start, end = intervals[0]
    assert start == pytest.approx(0.0)
    assert end == pytest.approx(0.8)


def test_pedal_half_pedal_below_threshold_not_counted_as_down(tmp_path):
    path = str(tmp_path / "half_pedal.mid")
    _build_midi(path, [
        (0, mido.Message("control_change", control=64, value=40)),  # < 64，不算踩下
        (800, mido.Message("control_change", control=64, value=0)),
    ])
    assert read_midi_pedal(path) == []


def test_pedal_left_down_at_end_of_file_closes_at_last_event(tmp_path):
    path = str(tmp_path / "pedal_hang.mid")
    _build_midi(path, [
        (0, mido.Message("control_change", control=64, value=100)),
        (900, mido.Message("note_off", note=60, velocity=0)),  # 檔案裡最後一個事件，踏板沒放開
    ])
    intervals = read_midi_pedal(path)
    assert len(intervals) == 1
    start, end = intervals[0]
    assert start == pytest.approx(0.0)
    assert end == pytest.approx(0.9)


def test_with_pedal_extends_frame_offset_when_released_during_pedal_down(tmp_path):
    path = str(tmp_path / "extend.mid")
    _build_midi(path, [
        (0, mido.Message("control_change", control=64, value=100)),
        (0, mido.Message("note_on", note=60, velocity=80)),
        (200, mido.Message("note_off", note=60, velocity=0)),  # 放開時踏板還踩著
        (800, mido.Message("control_change", control=64, value=0)),
    ])
    df_no_pedal = read_midi_as_notes(path)  # with_pedal 預設 False，維持舊行為
    assert df_no_pedal.iloc[0]["frame_offset"] == pytest.approx(0.2)

    df_with_pedal = read_midi_as_notes(path, with_pedal=True)
    row = df_with_pedal.iloc[0]
    assert row["key_offset"] == pytest.approx(0.2)  # 手指離開鍵的時間不變
    assert row["frame_offset"] == pytest.approx(0.8)  # 聲音延到踏板放開


def test_with_pedal_does_not_extend_when_released_after_pedal_already_up(tmp_path):
    path = str(tmp_path / "no_extend.mid")
    _build_midi(path, [
        (0, mido.Message("control_change", control=64, value=100)),
        (0, mido.Message("note_on", note=62, velocity=90)),
        (100, mido.Message("control_change", control=64, value=0)),  # 踏板先放開
        (500, mido.Message("note_off", note=62, velocity=0)),  # 之後才放開手指
    ])
    df = read_midi_as_notes(path, with_pedal=True)
    row = df.iloc[0]
    assert row["key_offset"] == pytest.approx(0.5)
    assert row["frame_offset"] == pytest.approx(0.5)
