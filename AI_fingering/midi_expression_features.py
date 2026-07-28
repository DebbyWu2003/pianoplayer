"""從 MIDI（無 MusicXML 標記）萃取 MeasureFeatures，供 expression_analysis.compute_expression() 使用。

用途：讓 expression_analysis.py 的規則式 valence/arousal 計算可以套用在 VGMIDI 這類只有
MIDI、沒有 MusicXML 調性/速度/力度/演奏法標記的資料集上，以便跟外部標註做相關係數比對。
不會修改 expression_analysis.py 既有的 MusicXML pipeline，純粹是另一條輸入路徑，共用同一套
音符統計（協和度/半音音階外音比例）與 valence/arousal 權重計算。

跟 MusicXML 版的差異（沒有對應標記時的替代方案，皆為新的簡化假設，非精確還原）：
- 調性：改讀 key_signature meta event。VGMIDI 抽樣顯示只有約六成檔案有這個標記，沒有的
  一樣走 expression_analysis 既有的「退回大調預設」fallback，has_key_info=False。
- 速度：改讀 set_tempo meta event（MIDI 幾乎必有，通常比 MusicXML 更可靠）。
- 力度：MIDI 没有 <dynamics> 文字記號，改用小節內音符 velocity 平均值，線性映射到
  DYNAMICS_LEVEL 同一組 1~8 量表，這組映射門檻沒有校準過。
- 圓滑/斷奏：MIDI 沒有 <articulations><staccato/>，改用「音符實際發聲長度 / 到下一個音
  起奏的間隔」的 gate ratio 當斷奏程度的代理指標，比值明顯小於 1 才計入。
- 小節邊界：MIDI 沒有小節編號，依 time_signature meta event 動態切分小節長度（VGMIDI 這類
  遊戲改編常見拍號中途變動，不能假設固定 4/4）。拍號在小節中途變動時，直接在變動點斷開，
  容忍前一小節不滿長。
- 旋律音程：MusicXML 版用 <chord/> 明確分組同時發聲的音，MIDI 沒有這個資訊，這裡把同一個
  tick 起奏的音視為一組和弦、取最高音，相鄰和弦事件的最高音差當作一次旋律跳進。多聲部交錯
  時（例如左右手節奏錯開）會比 MusicXML 版本雜訊更多，是已知限制。
"""

from __future__ import annotations

import bisect
import os
import statistics
import sys
from dataclasses import dataclass

import mido

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from expression_analysis import (
    MeasureFeatures,
    _chromatic_ratio,
    _diatonic_pitch_classes,
    _dissonance_score,
)

# MIDI key_signature meta event 的 key 字串（如 "D"、"F#m"、"Ebm"）-> MusicXML fifths 值。
# 涵蓋所有 15 個大調 / 15 個關係小調（含異名同音），跟 _diatonic_pitch_classes 用的
# fifths 慣例一致。
_MAJOR_KEY_FIFTHS = {
    "Cb": -7, "Gb": -6, "Db": -5, "Ab": -4, "Eb": -3, "Bb": -2, "F": -1,
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
}
_MINOR_KEY_FIFTHS = {
    "Abm": -7, "Ebm": -6, "Bbm": -5, "Fm": -4, "Cm": -3, "Gm": -2, "Dm": -1,
    "Am": 0, "Em": 1, "Bm": 2, "F#m": 3, "C#m": 4, "G#m": 5, "D#m": 6, "A#m": 7,
}

# 小節內平均 velocity（0~127）-> 1~8 力度量表，等分 8 段，沒有經過校準。
_VELOCITY_BIN_WIDTH = 128 / 8

# gate ratio（發聲長度/到下個音的間隔）低於這個門檻才算斷奏，沒有經過校準。
_STACCATO_GATE_RATIO = 0.6


def _velocity_to_dynamics_level(velocity: float) -> float:
    return max(1.0, min(8.0, 1 + velocity / _VELOCITY_BIN_WIDTH))


def _key_string_to_fifths_mode(key: str) -> tuple[int | None, str]:
    if key.endswith("m"):
        fifths = _MINOR_KEY_FIFTHS.get(key)
        if fifths is not None:
            return fifths, "minor"
    fifths = _MAJOR_KEY_FIFTHS.get(key)
    if fifths is not None:
        return fifths, "major"
    return None, "major"


@dataclass
class _NoteEvent:
    onset_tick: int
    off_tick: int
    pitch: int
    velocity: int


def _merged_messages(mid: mido.MidiFile):
    tracks = mid.tracks
    merged = mido.merge_tracks(tracks) if mid.type == 1 and len(tracks) > 1 else (tracks[0] if tracks else [])
    abs_tick = 0
    for msg in merged:
        abs_tick += msg.time
        yield abs_tick, msg


def _collect_meta_and_notes(mid: mido.MidiFile):
    time_sigs: list[tuple[int, int, int]] = []
    tempos: list[tuple[int, float]] = []
    keys: list[tuple[int, str]] = []
    notes: list[_NoteEvent] = []

    active: dict[int, tuple[int, int]] = {}
    for abs_tick, msg in _merged_messages(mid):
        if msg.is_meta:
            if msg.type == "time_signature":
                time_sigs.append((abs_tick, msg.numerator, msg.denominator))
            elif msg.type == "set_tempo":
                tempos.append((abs_tick, mido.tempo2bpm(msg.tempo)))
            elif msg.type == "key_signature":
                keys.append((abs_tick, msg.key))
        elif msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = (abs_tick, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            onset = active.pop(msg.note, None)
            if onset is not None:
                onset_tick, velocity = onset
                notes.append(_NoteEvent(onset_tick, abs_tick, msg.note, velocity))

    if not time_sigs or time_sigs[0][0] != 0:
        time_sigs.insert(0, (0, 4, 4))
    if not tempos or tempos[0][0] != 0:
        tempos.insert(0, (0, 120.0))

    return time_sigs, tempos, keys, notes


def _build_measure_boundaries(time_sigs: list[tuple[int, int, int]], ticks_per_beat: int, end_tick: int) -> list[int]:
    """依拍號事件把整首曲子切成小節邊界（tick），拍號中途變動時在變動點斷開。"""
    boundaries = [0]
    ts_idx = 0
    cur_tick = 0
    while cur_tick < end_tick:
        while ts_idx + 1 < len(time_sigs) and time_sigs[ts_idx + 1][0] <= cur_tick:
            ts_idx += 1
        _, num, den = time_sigs[ts_idx]
        measure_len = max(1, round(ticks_per_beat * 4 * num / den))
        next_change = time_sigs[ts_idx + 1][0] if ts_idx + 1 < len(time_sigs) else None

        next_tick = cur_tick + measure_len
        if next_change is not None and cur_tick < next_change < next_tick:
            next_tick = next_change
        boundaries.append(next_tick)
        cur_tick = next_tick
    return boundaries


def _measure_index(tick: int, boundaries: list[int]) -> int:
    idx = bisect.bisect_right(boundaries, tick) - 1
    return max(0, min(idx, len(boundaries) - 2))


def _value_at(tick: int, events: list[tuple[int, object]], default):
    value = default
    for event_tick, event_value in events:
        if event_tick <= tick:
            value = event_value
        else:
            break
    return value


def build_measure_features_from_midi(midi_path: str) -> list[MeasureFeatures]:
    """從 MIDI 檔案萃取逐小節特徵，回傳與 expression_analysis.compute_expression() 相容的
    MeasureFeatures 列表。"""
    mid = mido.MidiFile(midi_path)
    time_sigs, tempos, keys, notes = _collect_meta_and_notes(mid)

    end_tick = max((n.off_tick for n in notes), default=0)
    if end_tick <= 0:
        return []

    boundaries = _build_measure_boundaries(time_sigs, mid.ticks_per_beat, end_tick)
    num_measures = len(boundaries) - 1

    notes_by_measure: dict[int, list[_NoteEvent]] = {i: [] for i in range(num_measures)}
    for n in notes:
        notes_by_measure[_measure_index(n.onset_tick, boundaries)].append(n)

    # 旋律音程：同一 tick 起奏的音視為一組和弦，取最高音；相鄰和弦事件的最高音差為一次跳進。
    notes_sorted = sorted(notes, key=lambda n: n.onset_tick)
    onset_ticks_sorted = sorted({n.onset_tick for n in notes_sorted})
    chord_groups: list[tuple[int, int]] = []
    i = 0
    while i < len(notes_sorted):
        onset = notes_sorted[i].onset_tick
        top_pitch = notes_sorted[i].pitch
        j = i
        while j < len(notes_sorted) and notes_sorted[j].onset_tick == onset:
            top_pitch = max(top_pitch, notes_sorted[j].pitch)
            j += 1
        chord_groups.append((onset, top_pitch))
        i = j

    intervals_by_measure: dict[int, list[int]] = {i: [] for i in range(num_measures)}
    for k in range(1, len(chord_groups)):
        onset, top_pitch = chord_groups[k]
        _, prev_top = chord_groups[k - 1]
        intervals_by_measure[_measure_index(onset, boundaries)].append(abs(top_pitch - prev_top))

    features: list[MeasureFeatures] = []
    for m_idx in range(num_measures):
        m_start_tick = boundaries[m_idx]
        m_notes = notes_by_measure[m_idx]
        pitches = [n.pitch for n in m_notes]

        tempo_bpm = _value_at(m_start_tick, tempos, 120.0)
        key_str = _value_at(m_start_tick, keys, None)
        has_key_info = key_str is not None
        fifths, mode = _key_string_to_fifths_mode(key_str) if has_key_info else (None, "major")
        if fifths is None:
            has_key_info = False

        if pitches:
            avg_velocity = statistics.fmean(n.velocity for n in m_notes)
            dynamics_level = _velocity_to_dynamics_level(avg_velocity)
            has_dynamics_info = True

            staccato_count = 0
            for n in m_notes:
                idx = bisect.bisect_right(onset_ticks_sorted, n.onset_tick)
                next_onset = onset_ticks_sorted[idx] if idx < len(onset_ticks_sorted) else n.off_tick
                gap = max(next_onset - n.onset_tick, 1)
                if (n.off_tick - n.onset_tick) / gap < _STACCATO_GATE_RATIO:
                    staccato_count += 1
            staccato_ratio = staccato_count / len(m_notes)
        else:
            dynamics_level = None
            has_dynamics_info = False
            staccato_ratio = 0.0

        diatonic = _diatonic_pitch_classes(fifths or 0, mode)

        features.append(
            MeasureFeatures(
                measure=m_idx + 1,
                key_fifths=fifths if has_key_info else None,
                key_mode=mode,
                tempo_bpm=tempo_bpm,
                dynamics_level=dynamics_level,
                note_count=len(pitches),
                avg_pitch=(statistics.fmean(pitches) if pitches else None),
                avg_interval=(statistics.fmean(intervals_by_measure[m_idx]) if intervals_by_measure[m_idx] else 0.0),
                dissonance=_dissonance_score(pitches),
                chromatic_ratio=_chromatic_ratio(pitches, diatonic),
                staccato_ratio=staccato_ratio,
                has_key_info=has_key_info,
                has_tempo_info=True,
                has_dynamics_info=has_dynamics_info,
            )
        )

    return features
