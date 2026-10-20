"""Phase 11：影片音軌 ↔ MIDI 自動對時。

背景
----
`docs/video_fingering_system_plan_2026-09-20.md` 記錄的已知限制：系統原本
假設「影片第 0 秒」跟「MIDI 第 0 秒」是同一個時間點，使用者要自己剪片剪到
同一個起始點。這支模組補上自動偵測兩者時間差的功能，用的是文獻裡常見的
做法（見 §2「關鍵設計決策」提到的 At Your Fingertips / PianoVAM）：用音訊
對齊，不碰純視覺判斷按鍵時機這個已知難題。

方法
----
這裡要對齊的兩個時間軸來自**同一場演奏**（使用者錄影片的同時用 MIDI 鍵盤/
電鋼琴彈奏），差別只是「使用者剪片/MIDI 檔哪一刻算第 0 秒」不同，不是兩段
速度不同的錄音——也就是只有一個固定的時間平移（offset），不需要處理速度
漂移或局部時間扭曲，用全域的訊號相關性（cross-correlation）找最佳平移量
就夠了，不需要 DTW 那種可以處理變速對齊的做法。

具體步驟：
1. 用 `imageio_ffmpeg` 內建的 ffmpeg 執行檔，把影片的音軌抽成單聲道 wav。
2. 用 `librosa.onset.onset_strength` 算音訊的「攻擊強度」曲線（spectral
   flux，鋼琴這種打擊起音明顯的樂器效果很好）。
3. 把 MIDI 的音符 onset 時間（用音符力度 velocity 加權、搭配高斯脈衝展開，
   讓它跟音訊那條連續曲線形狀接近）畫成同樣長度、同樣取樣頻率的曲線。
4. 兩條曲線做 cross-correlation，在合理搜尋範圍內找相關性最高的平移量，
   換算成秒數，就是影片跟 MIDI 的時間差。

⚠️ 已知限制
----
- 影片完全沒聲音、或聲音被降噪/消音過，偵測不到音軌就沒辦法用這個方法對齊
  （`has_audio_stream` 會先檔掉這種情況，回報清楚的錯誤訊息）。
- 樂曲本身重複性很高（大量反覆的音型/音階）時，相關性曲線可能有多個相近的
  峰值，容易對到錯的位置——`confidence`（z-score）分數低時就該提示使用者
  改用手動校正，不要盲目相信自動偵測結果。
- 這裡假設時間差是固定的（見上面「方法」的說明），如果影片錄製過程中有
  變速（例如剪輯軟體調速），這個方法不適用。
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import librosa
import numpy as np
import scipy.signal

from midi_note_reader import read_midi_as_notes

SR = 22050
HOP_LENGTH = 512
PULSE_SIGMA_FRAMES = 1.5  # 高斯脈衝的標準差（幀數）；數值越大，對齊對時間量化/偵測誤差越容忍

# ffmpeg 子程序逾時秒數——實測發現沒設逾時時，遇到某些影片（損壞檔案、
# 不常見的編碼/容器）ffmpeg 會卡住不回應，`subprocess.run()` 會永遠等下去，
# 導致整個分析流程卡死、使用者停在「分析設定」頁面永遠跳不到結果頁。
# 探測串流資訊（`-i` 本身不解碼，只讀檔頭）給 15 秒夠用；真的抽音軌需要
# 解碼整段音訊，給長一點的 60 秒。
FFMPEG_PROBE_TIMEOUT_S = 15
FFMPEG_EXTRACT_TIMEOUT_S = 60


def _ffmpeg_exe() -> str:
    return imageio_ffmpeg.get_ffmpeg_exe()


def has_audio_stream(video_path: str) -> bool:
    proc = subprocess.run(
        [_ffmpeg_exe(), "-i", video_path], capture_output=True, text=True, timeout=FFMPEG_PROBE_TIMEOUT_S,
    )
    return "Audio:" in proc.stderr


def extract_audio(video_path: str, out_wav_path: str, sr: int = SR) -> None:
    cmd = [_ffmpeg_exe(), "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", str(sr), out_wav_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=FFMPEG_EXTRACT_TIMEOUT_S)
    if proc.returncode != 0 or not Path(out_wav_path).exists():
        raise RuntimeError(f"ffmpeg 擷取音軌失敗：{proc.stderr[-800:]}")


def midi_onset_envelope(
    onsets_sec: np.ndarray,
    velocities: np.ndarray,
    n_frames: int,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    sigma_frames: float = PULSE_SIGMA_FRAMES,
) -> np.ndarray:
    """把 MIDI onset 時間畫成一條跟 `librosa.onset.onset_strength` 同樣取樣
    頻率的曲線——每個音符在它的時間點放一個用力度（velocity）加權的高斯
    脈衝，脈衝寬度（`sigma_frames`）讓曲線形狀跟音訊攻擊強度曲線更像，
    cross-correlation 才容易對出乾淨的峰值。
    """
    env = np.zeros(n_frames, dtype=np.float64)
    frame_dur = hop_length / sr
    for t, v in zip(onsets_sec, velocities):
        center = t / frame_dur
        lo = max(0, int(center - 4 * sigma_frames))
        hi = min(n_frames, int(center + 4 * sigma_frames) + 1)
        if hi <= lo:
            continue
        idx = np.arange(lo, hi)
        env[lo:hi] += (float(v) / 127.0) * np.exp(-0.5 * ((idx - center) / sigma_frames) ** 2)
    return env


def estimate_offset_from_envelopes(
    video_env: np.ndarray,
    midi_env: np.ndarray,
    frame_dur: float,
    search_window_s: float,
) -> dict:
    """純訊號層級的對齊核心，跟「怎麼拿到這兩條曲線」分開，方便單獨用合成
    資料測試正確性（不用每次都真的解碼影片音訊）。

    回傳的 offset_seconds 定義："video_time = midi_time + offset_seconds"，
    也就是要加到 MIDI onset 時間上，才能換算成對應的影片時間。
    """
    a = video_env - video_env.mean()
    b = midi_env - midi_env.mean()
    corr = scipy.signal.correlate(a, b, mode="full")
    lags = scipy.signal.correlation_lags(len(a), len(b), mode="full")

    max_lag_frames = max(1, int(search_window_s / frame_dur))
    mask = np.abs(lags) <= max_lag_frames
    if not mask.any():
        return {"offset_seconds": 0.0, "confidence": 0.0, "error": "搜尋範圍內沒有找到有效的相關性。"}

    windowed_corr = corr[mask]
    windowed_lags = lags[mask]
    peak_idx = int(np.argmax(windowed_corr))
    peak_lag = int(windowed_lags[peak_idx])
    peak_value = float(windowed_corr[peak_idx])

    other = np.delete(windowed_corr, peak_idx)
    confidence = float((peak_value - other.mean()) / (other.std() + 1e-9)) if len(other) else 0.0

    return {"offset_seconds": peak_lag * frame_dur, "confidence": confidence}


def estimate_offset_seconds(
    video_path: str,
    midi_path: str,
    *,
    search_window_s: float = 20.0,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
) -> dict:
    """估計「影片」跟「MIDI」之間的固定時間差（秒），回傳：

      offset_seconds：video_time = midi_time + offset_seconds。
      confidence：對齊結果的信心分數（峰值比其他候選位置高出幾個標準差，
                  沒有絕對標準，相對比較用；太低代表自動偵測不可靠）。
      n_midi_onsets：拿來對齊用的 MIDI 音符數。
      error：偵測失敗時的原因說明（沒有音軌、沒有音符等）；成功時不存在。
    """
    try:
        if not has_audio_stream(video_path):
            return {"offset_seconds": 0.0, "confidence": 0.0, "error": "影片沒有偵測到音軌，無法用聲音自動對齊。"}
    except subprocess.TimeoutExpired:
        return {
            "offset_seconds": 0.0, "confidence": 0.0,
            "error": f"ffmpeg 讀取影片超過 {FFMPEG_PROBE_TIMEOUT_S} 秒沒回應（影片檔案可能損壞或編碼異常），已放棄自動對齊。",
        }

    notes = read_midi_as_notes(midi_path)
    if len(notes) == 0:
        return {"offset_seconds": 0.0, "confidence": 0.0, "error": "MIDI 檔案裡沒有讀到音符。"}

    try:
        with tempfile.TemporaryDirectory(prefix="audio_midi_align_") as tmpdir:
            wav_path = str(Path(tmpdir) / "audio.wav")
            extract_audio(video_path, wav_path, sr=sr)
            y, _ = librosa.load(wav_path, sr=sr, mono=True)
    except subprocess.TimeoutExpired:
        return {
            "offset_seconds": 0.0, "confidence": 0.0,
            "error": f"ffmpeg 擷取音軌超過 {FFMPEG_EXTRACT_TIMEOUT_S} 秒沒回應（影片檔案可能損壞或編碼異常），已放棄自動對齊。",
        }
    except RuntimeError as exc:
        return {"offset_seconds": 0.0, "confidence": 0.0, "error": str(exc)}

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    midi_env = midi_onset_envelope(
        notes["onset"].to_numpy(), notes["velocity"].to_numpy(), len(onset_env),
        sr=sr, hop_length=hop_length,
    )

    result = estimate_offset_from_envelopes(onset_env, midi_env, hop_length / sr, search_window_s)
    result["n_midi_onsets"] = int(len(notes))
    return result


if __name__ == "__main__":
    import sys

    result = estimate_offset_seconds(sys.argv[1], sys.argv[2])
    print(result)
