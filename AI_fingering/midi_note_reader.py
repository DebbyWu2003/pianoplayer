"""Phase 9：把一般 MIDI 檔讀成跟 PianoVAM TSV 同樣形狀的音符表格
（`onset, key_offset, frame_offset, note, velocity`），這樣後面的
`run_finger_detection` / 模型推論都不用管音符資料到底是從 PianoVAM 的 TSV
來的還是使用者自己的 MIDI 檔來的。

⚠️ 簡化：一般 MIDI 檔只有 note_on/note_off，沒有 PianoVAM TSV 特別區分的
「手指離開琴鍵時間」(key_offset) 跟「聲音真正結束時間」(frame_offset，
考慮踏板)——預設兩者都用 note_off 時間頂替，不處理踏板延音。`with_pedal=True`
時會額外讀 sustain pedal (CC64) 事件，把在踏板踩下時放開的音符的
`frame_offset` 延到踏板放開的時間；`key_offset`（手指何時離開鍵，跟踏板
無關）不受影響。指法偵測（`run_finger_detection` 只用 onset/key_offset
那段時間窗）不受這個選項影響。

2026-10-30（Phase A1）：修正一個既有 bug——同一個音高還沒放開又再按下時
（retrigger），原本的 `open_notes` 字典會直接被覆蓋，前一個音符的 onset/
velocity 整筆遺失、完全不會出現在輸出裡。現在改成先把前一個音結束掉
（offset = 新 note_on 的時間），兩個音符都會出現在輸出表格中。這是行為
修正，`validate_audio_midi_align.py` 重跑過，數字沒有明顯變化（詳見
`docs/audio_expression_phaseA1_report_2026-10-30.md`）。
"""

from __future__ import annotations

import mido
import pandas as pd

PEDAL_CC = 64
PEDAL_DOWN_THRESHOLD = 64  # CC64 實測是連續值（半踏板），這裡二值化：>= 64 視為踩下


def read_midi_pedal(midi_path: str) -> list[tuple[float, float]]:
    """讀 sustain pedal（CC64）事件，回傳踩下區間列表 `[(start_sec, end_sec), ...]`。

    ⚠️ 已知限制：
    - CC64 值二值化成「踩下／放開」（見 `PEDAL_DOWN_THRESHOLD`），不處理半踏板深度。
    - 如果檔案結束時踏板還踩著（沒有對應的放開事件），用最後讀到的事件時間收尾。
    - 沒有 CC64 事件（曲子沒用踏板）時回傳空列表，不是錯誤。
    """
    mid = mido.MidiFile(midi_path)
    ticks_per_beat = mid.ticks_per_beat
    tempo = 500000  # 預設 120 BPM，讀到 set_tempo 事件會更新

    intervals: list[tuple[float, float]] = []
    pedal_down_at: float | None = None
    last_abs_sec = 0.0

    for track in mid.tracks:
        abs_ticks = 0
        abs_sec = 0.0
        for msg in track:
            abs_ticks += msg.time
            abs_sec += mido.tick2second(msg.time, ticks_per_beat, tempo)
            last_abs_sec = max(last_abs_sec, abs_sec)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "control_change" and msg.control == PEDAL_CC:
                is_down = msg.value >= PEDAL_DOWN_THRESHOLD
                if is_down and pedal_down_at is None:
                    pedal_down_at = abs_sec
                elif not is_down and pedal_down_at is not None:
                    intervals.append((pedal_down_at, abs_sec))
                    pedal_down_at = None

    if pedal_down_at is not None:
        intervals.append((pedal_down_at, last_abs_sec))

    return intervals


def read_midi_pedal_curve(midi_path: str) -> list[tuple[float, int]]:
    """讀 sustain pedal（CC64）的原始連續值，回傳 `[(秒, 0~127), ...]`（依時間排序）。

    2026-12-02 加入：`read_midi_pedal()` 把 CC64 二值化，丟掉了半踏板深度。PercePiano 驗證
    發現深度很重要（`docs/pedal_metric_improvement_2026-12-02.md`、
    `docs/expression_metric_improvement_2026-12-02.md`），`sound_metrics.articulation()`
    用這條曲線算踏板深度與半踏板的聲音延續。時間換算方式跟 `read_midi_pedal()` 相同。
    沒有 CC64 事件時回傳空列表。
    """
    mid = mido.MidiFile(midi_path)
    ticks_per_beat = mid.ticks_per_beat
    tempo = 500000
    events: list[tuple[float, int]] = []
    for track in mid.tracks:
        abs_sec = 0.0
        for msg in track:
            abs_sec += mido.tick2second(msg.time, ticks_per_beat, tempo)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "control_change" and msg.control == PEDAL_CC:
                events.append((abs_sec, int(msg.value)))
    return sorted(events)


def _extend_frame_offset(key_offset: float, pedal_intervals: list[tuple[float, float]]) -> float:
    for start, end in pedal_intervals:
        if start <= key_offset <= end:
            return end
    return key_offset


def read_midi_as_notes(midi_path: str, *, with_pedal: bool = False) -> pd.DataFrame:
    mid = mido.MidiFile(midi_path)
    ticks_per_beat = mid.ticks_per_beat
    tempo = 500000  # 預設 120 BPM，讀到 set_tempo 事件會更新

    rows = []
    open_notes: dict[int, tuple[float, int]] = {}  # note -> (onset_sec, velocity)

    def close_note(note: int, offset_sec: float) -> None:
        onset_sec, vel = open_notes.pop(note)
        rows.append({
            "onset": onset_sec,
            "key_offset": offset_sec,
            "frame_offset": offset_sec,
            "note": note,
            "velocity": vel,
        })

    for track in mid.tracks:
        abs_ticks = 0
        abs_sec = 0.0
        for msg in track:
            abs_ticks += msg.time
            abs_sec += mido.tick2second(msg.time, ticks_per_beat, tempo)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                if msg.note in open_notes:
                    # 同一音高還沒放開就又按下（retrigger）：先把前一個音結束掉，
                    # 不要讓它被下面這行覆蓋、憑空消失。
                    close_note(msg.note, abs_sec)
                open_notes[msg.note] = (abs_sec, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in open_notes:
                    close_note(msg.note, abs_sec)

    df = pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)

    if with_pedal and len(df):
        pedal_intervals = read_midi_pedal(midi_path)
        if pedal_intervals:
            df["frame_offset"] = df["key_offset"].apply(lambda t: _extend_frame_offset(t, pedal_intervals))

    return df


if __name__ == "__main__":
    import sys

    df = read_midi_as_notes(sys.argv[1])
    print(f"讀到 {len(df)} 個音符")
    print(df.head(10))
