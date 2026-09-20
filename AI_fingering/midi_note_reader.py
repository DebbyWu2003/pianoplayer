"""Phase 9：把一般 MIDI 檔讀成跟 PianoVAM TSV 同樣形狀的音符表格
（`onset, key_offset, frame_offset, note, velocity`），這樣後面的
`run_finger_detection` / 模型推論都不用管音符資料到底是從 PianoVAM 的 TSV
來的還是使用者自己的 MIDI 檔來的。

⚠️ 簡化：一般 MIDI 檔只有 note_on/note_off，沒有 PianoVAM TSV 特別區分的
「手指離開琴鍵時間」(key_offset) 跟「聲音真正結束時間」(frame_offset，
考慮踏板)——這裡兩者都用 note_off 時間頂替，不處理踏板延音。之後如果要
更精確，可以另外讀 sustain pedal (CC64) 事件去估計 frame_offset，但
key_offset（手指何時離開鍵）本來就該用 note_off，跟踏板無關，所以指法
偵測（`run_finger_detection` 只用 onset/key_offset 那段時間窗）不受這個
簡化影響。
"""

from __future__ import annotations

import mido
import pandas as pd


def read_midi_as_notes(midi_path: str) -> pd.DataFrame:
    mid = mido.MidiFile(midi_path)
    ticks_per_beat = mid.ticks_per_beat
    tempo = 500000  # 預設 120 BPM，讀到 set_tempo 事件會更新

    rows = []
    open_notes: dict[int, tuple[float, int]] = {}  # note -> (onset_sec, velocity)

    for track in mid.tracks:
        abs_ticks = 0
        abs_sec = 0.0
        for msg in track:
            abs_ticks += msg.time
            abs_sec += mido.tick2second(msg.time, ticks_per_beat, tempo)
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                open_notes[msg.note] = (abs_sec, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in open_notes:
                    onset_sec, vel = open_notes.pop(msg.note)
                    rows.append({
                        "onset": onset_sec,
                        "key_offset": abs_sec,
                        "frame_offset": abs_sec,
                        "note": msg.note,
                        "velocity": vel,
                    })

    df = pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)
    return df


if __name__ == "__main__":
    import sys

    df = read_midi_as_notes(sys.argv[1])
    print(f"讀到 {len(df)} 個音符")
    print(df.head(10))
