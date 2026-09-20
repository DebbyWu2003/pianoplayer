"""補充消融實驗（2026-09-15，第二輪）：連續特徵版的「絕對音高 vs 相對音高差」對照。

動機
----
`raw_pitch_baseline.py` / `pitch_difference.py` 的 PdF、RawPitch 都是「詞表 id
→ Embedding」的類別型輸入，兩者跟本專案 baseline（`bilstm_new.py`，10 維連續
特徵、`build_full_sequence_bilstm` 骨幹）在編碼方式上並不一致，多了一個混淆
變數。這支腳本改用**連續正規化特徵**，直接套用 `bilstm_new.py` 同一套骨幹
（`build_full_sequence_bilstm`）、同一套 PianoPlayer hybrid 解碼方法學
（`tune_hand_decode_config` / `evaluate_with_policy`，MIN_HYBRID_GM_MARGIN 門檻
判斷），跟 66.44%（10 維特徵）、`lstm.py` 的 64.15%（1 維連續音高、窗口式單向
LSTM）放在同一條產品線上比較，把「類別 embedding vs 連續特徵」這個變數也控制住。

兩個變體
--------
RawPitchCont  x(t) = (midi - 60) / 12（沿用 pig_pipeline.build_note_features
              對音高的正規化方式），1 維連續特徵。
PdFCont       同一份 pitch-difference 公式（見 `pitch_difference.py` 的
              `pitch_difference_sequence`，這裡原樣重製一份純函式，避免 import
              該檔會觸發它的訓練主流程），d(t) 正規化為 d(t)/100，1 維連續特徵。

⚠️ 兩個變體實際餵進模型的都是 **2 維**（[正規化值, 1.0]），不是 1 維：
`build_full_sequence_bilstm` 用 `Masking(mask_value=0.0)`，若只給 1 維且該維度
剛好等於 0（RawPitchCont 在 MIDI 60／PdFCont 在同音重複 d(t)=0 時都會發生，
後者尤其常見），那個真實時間步會被誤判成 padding 而被 LSTM 跳過。第二維固定
填 1.0（真實時間步）/ 0.0（padding），保證只有 padding 才會兩維同時為 0，
避免真實資料被誤遮罩。

用法
----
  python single_feature_ablation.py

輸出 `outputs_single_feature_ablation/`、checkpoint `checkpoints_single_feature_ablation/`。
"""

from __future__ import annotations

import glob
import os
import random
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.utils import class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from bilstm_common import (
    DecodePolicy,
    PieceBatchGenerator,
    build_full_sequence_bilstm,
    evaluate_with_policy,
    predict_with_policy,
    save_and_analyze_results,
    save_csv_safe,
    tune_hand_decode_config,
)
from pig_pipeline import PieceData, build_transition_prior, collect_piece_sequences, split_train_val_by_piece

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles",
    ),
)

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_single_feature_ablation")
output_dir = os.path.join(os.getcwd(), "outputs_single_feature_ablation")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

HAND_SIZE = "M"
VAL_RATIO, VAL_SEED, MIN_HYBRID_GM_MARGIN, PIECE_BATCH_SIZE = 0.15, 42, 0.002, 8
NUM_FEATURES_1D = 2  # [正規化值, 1.0]，見檔案開頭說明
random.seed(VAL_SEED)
np.random.seed(VAL_SEED)
tf.random.set_seed(VAL_SEED)

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}


# ==========================================================================
# 特徵：兩個變體共用同一個 (T,2) 產生框架，差異只在「正規化值」怎麼算
# ==========================================================================
def _pack(values: np.ndarray) -> np.ndarray:
    presence = np.ones_like(values, dtype=np.float32)
    return np.stack([values.astype(np.float32), presence], axis=1)


def rawpitch_cont_values(events) -> np.ndarray:
    return np.array([(int(e.midi) - 60.0) / 12.0 for e in events], dtype=np.float32)


def pdf_cont_values(events) -> np.ndarray:
    """`pitch_difference.py` 的 `pitch_difference_sequence`（論文公式 1）原樣重製，
    只多做最後的 /100 正規化。不 import 該檔，避免觸發它的訓練主流程。
    """
    n = len(events)
    d = np.zeros(n, dtype=np.float64)
    for t, e in enumerate(events):
        poly = e.n_in_chord if e.is_chord else 0
        if t == 0:
            d[t] = poly * 100
            continue
        diff = int(e.midi) - int(events[t - 1].midi)
        if abs(diff) >= 12:
            d[t] = 80 * (1 if diff > 0 else -1)
        else:
            d[t] = diff + poly * 100
    return (d / 100.0).astype(np.float32)


VARIANTS = {
    "RawPitchCont": rawpitch_cont_values,
    "PdFCont": pdf_cont_values,
}


def to_cont_pieces(pieces: list[PieceData], value_fn) -> list[PieceData]:
    out: list[PieceData] = []
    for p in pieces:
        X = _pack(value_fn(p.events))
        out.append(PieceData(file_path=p.file_path, piece_id=p.piece_id, X=X, y=p.y, events=p.events))
    return out


# ==========================================================================
# 主流程（架構/訓練/解碼/評測方法學與 bilstm_new.py 逐行一致）
# ==========================================================================
all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
if not all_files:
    raise SystemExit(f"找不到資料集：{folder_path}（可設環境變數 PIANO_FINGERING_DATASET_DIR）")

train_files_all, test_files_map = [], {k: [] for k in test_ids_map}
for fp in all_files:
    try:
        pid = int(os.path.basename(fp).split("-")[0])
    except (ValueError, IndexError):
        continue
    if pid in train_ids:
        train_files_all.append(fp)
    else:
        for comp, ids in test_ids_map.items():
            if pid in ids:
                test_files_map[comp].append(fp)
                break
train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=VAL_SEED)
print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)} | 變體 {list(VARIANTS)}")
print("對照：bilstm_new.py 10 維特徵 baseline raw=66.44%；lstm.py 1 維連續音高（窗口式單向 LSTM）=64.15%")

rows: list[dict] = []

for variant_name, value_fn in VARIANTS.items():
    for hand_name, cfg in hand_map.items():
        side, channel = cfg["side"], cfg["channel"]
        print(f"\n===== {variant_name} / {hand_name} =====")

        base_train = collect_piece_sequences(train_files, channel)
        base_val = collect_piece_sequences(val_files, channel)
        base_test = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

        train_pieces = to_cont_pieces(base_train, value_fn)
        val_pieces = to_cont_pieces(base_val, value_fn)
        test_pieces = {c: to_cont_pieces(v, value_fn) for c, v in base_test.items()}

        labels = np.concatenate([p.y for p in train_pieces])
        cw = class_weight.compute_class_weight("balanced", classes=np.unique(labels), y=labels)
        cw_map = {int(c): float(w) for c, w in zip(np.unique(labels), cw)}
        train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
        val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False) if val_pieces else None

        model = build_full_sequence_bilstm(NUM_FEATURES_1D)
        checkpoint_path = os.path.join(checkpoint_dir, f"{variant_name}_{hand_name.lower()}.weights.h5")
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
            ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss", save_best_only=True,
                            save_weights_only=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1),
        ]
        if val_gen is None:
            for cb in callbacks:
                if hasattr(cb, "monitor"):
                    cb.monitor = "loss"

        model.fit(train_gen, epochs=80, validation_data=val_gen, callbacks=callbacks, verbose=2)
        if os.path.exists(checkpoint_path):
            model.load_weights(checkpoint_path)

        prior = build_transition_prior(train_pieces)
        best_cfg, sweep_df = tune_hand_decode_config(model, val_pieces, side, prior)
        save_csv_safe(sweep_df, os.path.join(output_dir, f"{variant_name}_{hand_name.lower()}_decode_sweep.csv"))
        hybrid_policy = DecodePolicy(use_hybrid=True, soft_log_penalty=best_cfg.soft_log_penalty,
                                     apply_soft_rules=best_cfg.apply_soft_rules,
                                     transition_weight=best_cfg.transition_weight)
        raw_policy = DecodePolicy(use_hybrid=False)
        val_raw = evaluate_with_policy(model, val_pieces, side, raw_policy)
        val_hybrid = evaluate_with_policy(model, val_pieces, side, hybrid_policy, prior)
        chosen_policy = hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy
        print(f"  驗證集 GM  raw={val_raw['gm']:.4f}  hybrid={val_hybrid['gm']:.4f}  -> 採用 {chosen_policy.label()}")

        for comp, tp in test_pieces.items():
            if not tp:
                continue
            raw_metrics = evaluate_with_policy(model, tp, side, DecodePolicy(use_hybrid=False))
            adaptive_metrics = evaluate_with_policy(model, tp, side, chosen_policy, prior)
            print(f"  {comp}: raw={raw_metrics['gm']:.4f} adaptive={adaptive_metrics['gm']:.4f} "
                  f"(n={adaptive_metrics['samples']})")

            for mode, metrics_pair in (("raw", raw_metrics), ("adaptive", adaptive_metrics)):
                policy_for_plot = DecodePolicy(use_hybrid=False) if mode == "raw" else chosen_policy
                prior_for_plot = None if mode == "raw" else prior
                y_true, y_pred = predict_with_policy(model, tp, side, policy_for_plot, prior_for_plot)
                cm_path = os.path.join(output_dir, f"{variant_name}_{hand_name.lower()}_{comp.lower()}_{mode}_cm.png")
                save_and_analyze_results(y_true, y_pred, hand_name, comp, cm_path, f"{variant_name}-{mode}")
                rows.append({
                    "model": variant_name, "hand": hand_name, "composer": comp, "decode": mode,
                    "gm": float(metrics_pair["gm"]), "tol1": float(metrics_pair["tol1"]),
                    "samples": int(metrics_pair["samples"]),
                    "hard_violations": int(metrics_pair["hard_violations"]),
                    "soft_violations": int(metrics_pair["soft_violations"]),
                    "strategy": metrics_pair["strategy"],
                })

        model.save(os.path.join(checkpoint_dir, f"{variant_name}_{hand_name.lower()}_full.keras"))

    df = pd.DataFrame(rows)
    save_csv_safe(df, os.path.join(output_dir, "single_feature_ablation_results.csv"))
    print("\n=== 目前加權平均 GM（依樣本數） ===")
    for (mdl, dec), sub in df.groupby(["model", "decode"]):
        wgm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"  {mdl:>13s} [{dec:>8s}] : {wgm:.4%}  (n={int(sub['samples'].sum())})")

print("\n完成。結果 CSV 見 outputs_single_feature_ablation/。")
