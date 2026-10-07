"""Phase 11 驗證：系統性測試 `audio_midi_align.py` 的對時準確度。

背景
----
`estimate_offset_seconds` 只在單一筆錄音、兩個人為位移量上測過（見對話紀錄），
樣本太小，不足以回報一個「準確率」數字。這支腳本把同樣的驗證方法套用到
手邊所有「有音軌」的影片＋MIDI 配對，並對每筆錄音測一整組人為位移量，
算出一個有統計意義的誤差分布。

方法
----
對每筆錄音：
1. 只抽一次音軌、算一次 `librosa.onset.onset_strength` 曲線（這步最貴，
   不能每個位移量都重算一次）。
2. 量出「基準時間差」（不加任何人為位移量時系統量到的時間差——PianoVAM
   的影片跟 MIDI 本來就是同一場演奏同時錄的，基準應該很接近 0，但未必
   剛好是 0，所以後面算誤差要扣掉這個基準，不能假設它一定是 0）。
3. 對 MIDI onset 時間加上一系列已知的人為位移量（`PRIMARY_SHIFTS_S`），
   重新畫 MIDI 曲線、重新跑 cross-correlation，把系統估計的時間差跟
   「預期值＝基準時間差－人為位移量」比較，算誤差。
4. 另外測幾個超出搜尋範圍（`SEARCH_WINDOW_S`）的位移量（`EDGE_SHIFTS_S`），
   確認系統在這種情況下的失敗模式（應該是對不準、不是悄悄給一個看起來
   合理但錯誤的答案）。

這個方法的前提跟 `audio_midi_align.py` 文件開頭一樣：假設影片跟 MIDI 來自
同一場演奏，只有一個固定的時間平移，不是兩段速度不同的錄音。
"""

from __future__ import annotations

import glob
import os
import tempfile
from pathlib import Path

import librosa
import pandas as pd

from audio_midi_align import (
    estimate_offset_from_envelopes,
    extract_audio,
    has_audio_stream,
    midi_onset_envelope,
)
from midi_note_reader import read_midi_as_notes

SR = 22050
HOP_LENGTH = 512
SEARCH_WINDOW_S = 20.0
PRIMARY_SHIFTS_S = list(range(-15, 16, 1))  # 搜尋範圍內，密集測試
EDGE_SHIFTS_S = [-25.0, 25.0]  # 超出搜尋範圍，測失敗模式用


def find_video_midi_pairs(sample_dir: str = "pianovam_sample") -> list[tuple[str, str, str]]:
    pairs = []
    for video_path in sorted(glob.glob(os.path.join(sample_dir, "Video", "*.mp4"))):
        stem = os.path.splitext(os.path.basename(video_path))[0]
        midi_path = os.path.join(sample_dir, "MIDI", f"{stem}.mid")
        if os.path.exists(midi_path):
            pairs.append((stem, video_path, midi_path))
    return pairs


def validate_one(stem: str, video_path: str, midi_path: str) -> tuple[pd.DataFrame | None, str | None]:
    if not has_audio_stream(video_path):
        return None, "沒有偵測到音軌，跳過"

    with tempfile.TemporaryDirectory(prefix="align_validate_") as tmpdir:
        wav_path = str(Path(tmpdir) / "audio.wav")
        extract_audio(video_path, wav_path, sr=SR)
        y, sr = librosa.load(wav_path, sr=SR, mono=True)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
    notes = read_midi_as_notes(midi_path)
    if len(notes) == 0:
        return None, "MIDI 沒有讀到音符，跳過"
    onsets = notes["onset"].to_numpy()
    velocities = notes["velocity"].to_numpy()
    frame_dur = HOP_LENGTH / sr

    baseline_env = midi_onset_envelope(onsets, velocities, len(onset_env), sr=sr, hop_length=HOP_LENGTH)
    baseline = estimate_offset_from_envelopes(onset_env, baseline_env, frame_dur, SEARCH_WINDOW_S)
    baseline_offset = baseline["offset_seconds"]

    rows = []
    for shift in PRIMARY_SHIFTS_S + EDGE_SHIFTS_S:
        in_window = abs(shift) <= SEARCH_WINDOW_S - 1  # 留一點邊界緩衝
        shifted_env = midi_onset_envelope(onsets + shift, velocities, len(onset_env), sr=sr, hop_length=HOP_LENGTH)
        res = estimate_offset_from_envelopes(onset_env, shifted_env, frame_dur, SEARCH_WINDOW_S)
        expected = baseline_offset - shift
        error = res["offset_seconds"] - expected
        rows.append({
            "recording": stem,
            "injected_shift_s": shift,
            "in_search_window": in_window,
            "expected_offset_s": expected,
            "estimated_offset_s": res["offset_seconds"],
            "error_s": error,
            "abs_error_s": abs(error),
            "confidence": res["confidence"],
            "n_midi_onsets": len(notes),
        })
    return pd.DataFrame(rows), None


def main() -> None:
    pairs = find_video_midi_pairs()
    print(f"找到 {len(pairs)} 筆有影片+MIDI的錄音：{[p[0] for p in pairs]}\n")

    all_frames = []
    for stem, video_path, midi_path in pairs:
        print(f"=== {stem} ===")
        df, err = validate_one(stem, video_path, midi_path)
        if err:
            print(f"  {err}\n")
            continue
        all_frames.append(df)
        in_window_df = df[df["in_search_window"]]
        print(f"  搜尋範圍內（{len(in_window_df)} 個位移量）平均絕對誤差："
              f"{in_window_df['abs_error_s'].mean():.4f} 秒，"
              f"最大 {in_window_df['abs_error_s'].max():.4f} 秒")
        edge_df = df[~df["in_search_window"]]
        if len(edge_df):
            print(f"  超出搜尋範圍（邊界測試）：{edge_df[['injected_shift_s', 'abs_error_s', 'confidence']].to_string(index=False)}")
        print()

    if not all_frames:
        print("沒有可驗證的錄音（可能都沒有音軌）。")
        return

    full = pd.concat(all_frames, ignore_index=True)
    out_csv = "audio_midi_align_validation.csv"
    full.to_csv(out_csv, index=False)
    print(f"完整逐筆結果已存到 {out_csv}\n")

    in_window = full[full["in_search_window"]]
    frame_dur = HOP_LENGTH / SR

    print("=== 整體統計（只計搜尋範圍內的位移量） ===")
    print(f"測試組合數：{len(in_window)}（{in_window['recording'].nunique()} 筆錄音 × "
          f"{len(PRIMARY_SHIFTS_S)} 個位移量）")
    print(f"平均絕對誤差：{in_window['abs_error_s'].mean():.4f} 秒")
    print(f"中位數絕對誤差：{in_window['abs_error_s'].median():.4f} 秒")
    print(f"最大絕對誤差：{in_window['abs_error_s'].max():.4f} 秒")
    print(f"誤差在 1 個分析影格（{frame_dur * 1000:.1f}ms）以內的比例："
          f"{(in_window['abs_error_s'] <= frame_dur).mean():.1%}")
    print(f"誤差在 50ms 以內的比例：{(in_window['abs_error_s'] <= 0.05).mean():.1%}")
    print(f"誤差在 200ms 以內的比例：{(in_window['abs_error_s'] <= 0.2).mean():.1%}")

    worst = in_window.sort_values("abs_error_s", ascending=False).head(8)
    print("\n誤差最大的 8 筆（搜尋範圍內）：")
    print(worst[["recording", "injected_shift_s", "expected_offset_s", "estimated_offset_s",
                 "abs_error_s", "confidence"]].to_string(index=False))

    print("\n=== 邊界測試（超出搜尋範圍，預期應該失敗/不可靠） ===")
    edge = full[~full["in_search_window"]]
    print(edge[["recording", "injected_shift_s", "abs_error_s", "confidence"]].to_string(index=False))


if __name__ == "__main__":
    main()
