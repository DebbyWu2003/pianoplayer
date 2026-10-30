"""Phase A6-1/A6-2（聲音/情緒評分計劃 §4）：驗證 `sound_metrics.py` 的四個指標。
仿照 `validate_audio_midi_align.py` 的結構：函式各自可獨立測，`main()` 跑完整套、
存 CSV、印統計摘要。

A6-1：合成擾動測試（一定要做）
----
拿一首有豐富真實力度變化的 PIG 曲子（A0 報告 §1 已經驗證過 onset_vel 分布，這裡選
piece 131「Humoreske Op101-7」，n_unique=52、std=28.2，是抽樣裡變化最大的），
把它的真實音符序列直接當「完美演奏」（跟自己做的參考完全一致），注入已知強度的擾動
（時間抖動、力度抖動、漏音/錯音比例、局部速度變化），檢查：
1. 每種擾動強度增加時，對應的子分數要單調下降（Spearman ρ）。
2. 「交叉影響矩陣」：每種擾動主要只拉低對應的子分數，不該明顯拖累其他子分數
   （例如時間抖動不該明顯影響力度分數）。

A6-2：真實資料分布（校準門檻）
----
⚠️ **範圍比計劃書原文窄**：計劃書寫「在 PianoVAM 所有錄音上跑，畫各指標分布」，
但 `note_accuracy`/`timing` 這兩個指標的核心計算（precision/recall、Theil-Sen 殘差）
**依賴一份獨立的參考樂譜**，而本機的 PianoVAM 錄音沒有對應的參考指法/樂譜
（A0 報告 §4 已經記錄這個資料缺口），沒有辦法算出「這份演奏跟參考比起來準不準」。
這次改成：
- **力度幅度（dynamic range）、平均度（evenness）**：這兩個指標本質上是「自己跟自己比」
  （不需要外部參考），直接用 PIG 150 首曲子自己的 `onset_vel`／`onset_time`／
  `offset_time` 算出真實分布，拿來校準 `DYNAMICS_RANGE_GOOD/BAD`、`EVENNESS_CV_BAD`。
- **奏法（gate ratio）、踏板覆蓋率**：用本機 5 筆 PianoVAM 真實 MIDI 算描述性統計
  （N 太小，只作參考，不更新門檻）。
- **節奏殘差（`TIMING_MS_BAD`）、速度穩定度（`TEMPO_STABILITY_CV_BAD`）這兩個門檻
  這次沒有校準**：它們的定義是「演奏跟參考比起來的殘差」，需要真的「演奏 vs 參考」
  配對，PIG 的 `onset_time` 本身已經是「演奏」，沒有獨立的「參考」可以比——這個資料
  缺口要等 Phase A6-5（使用者自己錄的好/壞版本，會有真的 `transcribe_notes.py` 產生
  的參考樂譜可以比對）才能真正校準，這次維持 A3 的起始值不變，誠實記錄。

用法
----
    python validate_sound_metrics.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from midi_note_reader import read_midi_as_notes, read_midi_pedal
from performance_alignment import align_performance_to_reference
from piece_difficulty import list_pig_pieces
from pig_pipeline import parse_pig_txt
from sound_metrics import articulation, dynamics, note_accuracy, sound_summary, timing

PERTURBATION_PIECE_ID = 131  # Humoreske Op101-7：A0 報告 §1 抽樣裡 onset_vel 變化最大的曲子
TIMING_JITTER_SIGMAS_S = (0.0, 0.010, 0.030, 0.060, 0.100)
VELOCITY_JITTER_SIGMAS = (0.0, 5.0, 10.0, 20.0)
NOTE_ERROR_RATES = (0.0, 0.02, 0.05, 0.10)
LOCAL_TEMPO_FACTORS = (1.0, 1.1, 1.2, 0.9, 0.8)  # IOI 乘這個倍率，>1 變慢、<1 加速

METRIC_NAMES = ("note_accuracy", "timing", "dynamics", "articulation")


# ========================================
# A6-1：建立「完美演奏」+ 注入擾動
# ========================================

def build_reference_from_pig(piece_id: int) -> dict:
    """直接用 PIG 原始資料（不經過 `transcribe_notes.py` 的 MusicXML 量化，避免
    依賴 TensorFlow／music21 的轉譜流程）建一份單手（right）的參考，`time` 直接沿用
    PIG 的 `onset_time`（秒），`duration` = `offset_time - onset_time`。
    """
    pieces = list_pig_pieces()
    match = next(p for p in pieces if p["piece_id"] == piece_id)
    df = parse_pig_txt(match["file_path"])
    notes = [
        {
            "pitch": int(row.temp_midi), "time": float(row.onset_time),
            "finger": int(row.finger_number), "duration": float(row.offset_time - row.onset_time),
        }
        for row in df.itertuples()
    ]
    return {"right": notes, "left": []}, df


def build_perfect_detail(reference: dict, velocities: np.ndarray) -> pd.DataFrame:
    rows = []
    for n, vel in zip(reference["right"], velocities):
        onset = n["time"]
        key_offset = onset + n["duration"]
        rows.append({
            "hand": "Right", "onset": onset, "midi_note": n["pitch"], "real_finger": n["finger"],
            "velocity": float(vel), "key_offset": key_offset, "frame_offset": key_offset,
        })
    return pd.DataFrame(rows)


def inject_timing_jitter(df: pd.DataFrame, sigma_s: float, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    if sigma_s <= 0:
        return out
    shift = rng.normal(0, sigma_s, size=len(out))
    for col in ("onset", "key_offset", "frame_offset"):
        out[col] = out[col] + shift
    return out


def inject_velocity_jitter(df: pd.DataFrame, sigma: float, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    if sigma <= 0:
        return out
    out["velocity"] = np.clip(out["velocity"] + rng.normal(0, sigma, size=len(out)), 1, 127)
    return out


def inject_note_errors(df: pd.DataFrame, rate: float, rng: np.random.Generator) -> pd.DataFrame:
    """一半比例漏彈（整筆刪掉）、一半比例彈錯音高（隨機位移 1~12 個半音）。"""
    out = df.reset_index(drop=True).copy()
    n = len(out)
    n_err = int(round(n * rate))
    if n_err == 0:
        return out
    idx = rng.choice(n, size=n_err, replace=False)
    half = n_err // 2
    wrong_positions = idx[:half]
    drop_positions = idx[half:]
    for pos in wrong_positions:
        out.loc[pos, "midi_note"] = int(out.loc[pos, "midi_note"]) + int(rng.integers(1, 13))
    out = out.drop(index=drop_positions).reset_index(drop=True)
    return out


def inject_local_tempo_shift(df: pd.DataFrame, factor: float, start_frac: float = 0.4, end_frac: float = 0.6) -> pd.DataFrame:
    """把中段（`start_frac`~`end_frac` 之間）的 IOI 乘上 `factor`（局部加速/放慢），
    之後的音符累積位移（模擬真的「這段趕拍/拖拍，後面都跟著提早/延後」）。
    """
    out = df.sort_values("onset").reset_index(drop=True).copy()
    onsets = out["onset"].to_numpy()
    n = len(onsets)
    i0, i1 = int(n * start_frac), int(n * end_frac)
    new_onsets = onsets.copy()
    for i in range(1, n):
        ioi = onsets[i] - onsets[i - 1]
        if i0 <= i < i1:
            ioi = ioi * factor
        new_onsets[i] = new_onsets[i - 1] + ioi
    delta = new_onsets - onsets
    out["onset"] = new_onsets
    out["key_offset"] = out["key_offset"] + delta
    out["frame_offset"] = out["frame_offset"] + delta
    return out


def _score_all(detail: pd.DataFrame, reference: dict) -> dict[str, float | None]:
    alignment = align_performance_to_reference(detail, reference)
    acc = note_accuracy(alignment)
    tim = timing(alignment)
    dyn = dynamics(alignment, reference)
    art = articulation(alignment, pedal=[])
    return {"note_accuracy": acc["score_0_100"], "timing": tim["score_0_100"],
            "dynamics": dyn["score_0_100"], "articulation": art["score_0_100"]}


def run_perturbation_sweep() -> pd.DataFrame:
    reference, pig_df = build_reference_from_pig(PERTURBATION_PIECE_ID)
    velocities = pig_df["onset_vel"].to_numpy(dtype=float)
    baseline = build_perfect_detail(reference, velocities)
    rng = np.random.default_rng(42)

    rows = []
    sweeps = {
        "timing_jitter_s": (TIMING_JITTER_SIGMAS_S, lambda d, s: inject_timing_jitter(d, s, rng)),
        "velocity_jitter": (VELOCITY_JITTER_SIGMAS, lambda d, s: inject_velocity_jitter(d, s, rng)),
        "note_error_rate": (NOTE_ERROR_RATES, lambda d, s: inject_note_errors(d, s, rng)),
        "local_tempo_abs_deviation": (
            [abs(1 - f) for f in LOCAL_TEMPO_FACTORS],
            None,  # 下面特別處理：直接用 LOCAL_TEMPO_FACTORS 本身，不是走統一的 injector 簽章
        ),
    }

    for sweep_name, (strengths, injector) in sweeps.items():
        if sweep_name == "local_tempo_abs_deviation":
            for factor in LOCAL_TEMPO_FACTORS:
                perturbed = inject_local_tempo_shift(baseline, factor)
                scores = _score_all(perturbed, reference)
                rows.append({"perturbation": sweep_name, "strength": abs(1 - factor), "raw_param": factor, **scores})
            continue
        for strength in strengths:
            perturbed = injector(baseline, strength)
            scores = _score_all(perturbed, reference)
            rows.append({"perturbation": sweep_name, "strength": strength, "raw_param": strength, **scores})

    return pd.DataFrame(rows)


def cross_influence_matrix(sweep_df: pd.DataFrame) -> pd.DataFrame:
    """每種擾動（列）對每個指標（欄）的 Spearman ρ（擾動強度 vs 分數，期待負相關）。"""
    rows = []
    for pert, group in sweep_df.groupby("perturbation"):
        row = {"perturbation": pert}
        for metric in METRIC_NAMES:
            valid = group.dropna(subset=[metric])
            if valid["strength"].nunique() < 2 or len(valid) < 3:
                row[metric] = None
                continue
            rho, _ = stats.spearmanr(valid["strength"], valid[metric])
            row[metric] = float(rho) if not np.isnan(rho) else None
        rows.append(row)
    return pd.DataFrame(rows).set_index("perturbation")


# ========================================
# A6-2：真實資料分布（校準門檻，範圍見檔頭說明）
# ========================================

def real_dynamics_distribution() -> pd.DataFrame:
    """150 首 PIG 曲子，各自的 velocity p90-p10（力度幅度）——只用 A0 報告 §1 篩出來
    『有意義變異』的曲子（`n_unique>=6` 且 `std>=8`），排除常數/量化記號式的曲子，
    避免那些曲子把分布拉向 0，失去代表性。
    """
    rows = []
    for p in list_pig_pieces():
        df = parse_pig_txt(p["file_path"])
        if df is None:
            continue
        vel = df["onset_vel"].astype(float).to_numpy()
        if len(np.unique(vel)) < 6 or vel.std() < 8:
            continue
        rows.append({
            "piece_id": p["piece_id"],
            "dynamic_range_p90_p10": float(np.percentile(vel, 90) - np.percentile(vel, 10)),
        })
    return pd.DataFrame(rows)


def real_evenness_distribution() -> pd.DataFrame:
    """150 首 PIG 曲子，各自『時值相同的連續音群』的 IOI 變異係數——完全自我比較
    （演奏 onset 的 IOI vs 自己的音符時值標籤），不需要外部參考，可以直接用真實資料算。
    """
    from sound_metrics import MIN_RUN_FOR_EVENNESS, _group_runs_by_ref_duration

    rows = []
    for p in list_pig_pieces():
        df = parse_pig_txt(p["file_path"])
        if df is None or len(df) < MIN_RUN_FOR_EVENNESS:
            continue
        df = df.sort_values("onset_time").reset_index(drop=True)
        ref_like = pd.DataFrame({
            "ref_time": df["onset_time"], "ref_duration": df["offset_time"] - df["onset_time"],
            "perf_onset": df["onset_time"],
        })
        cvs = []
        for run in _group_runs_by_ref_duration(ref_like):
            iois = np.diff(run["perf_onset"].to_numpy())
            if len(iois) and np.mean(iois) > 0:
                cvs.append(float(np.std(iois) / np.mean(iois)))
        if cvs:
            rows.append({"piece_id": p["piece_id"], "evenness_cv": float(np.mean(cvs))})
    return pd.DataFrame(rows)


def real_pianovam_articulation_pedal() -> pd.DataFrame:
    """本機 5 筆 PianoVAM 真實 MIDI：自我比較的 gate ratio（同手相鄰音，不需要參考）
    跟踏板覆蓋率的描述性統計。N 太小，只作參考，不更新門檻。
    """
    rows = []
    midi_dir = os.path.join(os.path.dirname(__file__), "pianovam_sample", "MIDI")
    if not os.path.isdir(midi_dir):
        return pd.DataFrame(rows)
    for fname in sorted(os.listdir(midi_dir)):
        if not fname.endswith(".mid"):
            continue
        path = os.path.join(midi_dir, fname)
        notes = read_midi_as_notes(path)
        pedal = read_midi_pedal(path)
        if len(notes) < 2:
            continue
        notes_sorted = notes.sort_values("onset").reset_index(drop=True)
        gates = []
        for i in range(1, len(notes_sorted)):
            prev, curr = notes_sorted.iloc[i - 1], notes_sorted.iloc[i]
            ioi = curr["onset"] - prev["onset"]
            if ioi > 0:
                gates.append((prev["key_offset"] - curr["onset"]) / ioi)
        span = notes_sorted["onset"].max() - notes_sorted["onset"].min()
        pedal_coverage = (sum(e - s for s, e in pedal) / span) if pedal and span > 0 else 0.0
        rows.append({
            "recording": fname, "n_notes": len(notes_sorted),
            "mean_gate": float(np.mean(gates)) if gates else None,
            "legato_fraction": float(np.mean([g > 0 for g in gates])) if gates else None,
            "pedal_coverage": pedal_coverage,
        })
    return pd.DataFrame(rows)


def main() -> None:
    print("=== A6-1：合成擾動測試（piece_id=%d） ===" % PERTURBATION_PIECE_ID)
    sweep_df = run_perturbation_sweep()
    sweep_df.to_csv("sound_metrics_perturbation_sweep.csv", index=False)
    print(f"逐筆結果已存到 sound_metrics_perturbation_sweep.csv（{len(sweep_df)} 筆）\n")

    matrix = cross_influence_matrix(sweep_df)
    matrix.to_csv("sound_metrics_cross_influence_matrix.csv")
    print("交叉影響矩陣（Spearman ρ，擾動強度 vs 分數，預期對角線接近 -1，非對角線接近 0）：")
    print(matrix.round(3).to_string())
    print()

    print("=== A6-2：真實資料分布（範圍見檔頭說明） ===")
    dyn_dist = real_dynamics_distribution()
    print(f"力度幅度（p90-p10）分布，n={len(dyn_dist)} 首（已篩掉常數/量化記號式曲子）：")
    if len(dyn_dist):
        q = dyn_dist["dynamic_range_p90_p10"].quantile([0.10, 0.25, 0.50, 0.75, 0.90])
        print(q.to_string())
    dyn_dist.to_csv("sound_metrics_real_dynamic_range.csv", index=False)

    print("\n顆粒均勻度（IOI 變異係數）分布：")
    even_dist = real_evenness_distribution()
    print(f"n={len(even_dist)} 首：")
    if len(even_dist):
        q = even_dist["evenness_cv"].quantile([0.10, 0.25, 0.50, 0.75, 0.90])
        print(q.to_string())
    even_dist.to_csv("sound_metrics_real_evenness.csv", index=False)

    print("\n本機 PianoVAM 奏法/踏板描述性統計（N 太小，只作參考）：")
    art_df = real_pianovam_articulation_pedal()
    print(art_df.to_string(index=False))
    art_df.to_csv("sound_metrics_real_pianovam_articulation.csv", index=False)


if __name__ == "__main__":
    main()
