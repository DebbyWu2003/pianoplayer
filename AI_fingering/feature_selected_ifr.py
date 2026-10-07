"""任務 1 後續（2026-09-27）：把消融實驗建議拿掉的特徵，真的從主力模型拿掉，
重新訓練「10 維特徵 + IFR hybrid 解碼」這個目前最佳版本，看正式 GM 會不會提升。

背景（見 docs/advisor_tasks_report_2026-09-23.md 任務一）
----
leave-one-feature-out 消融（`feature_ablation.py` / `feature_ablation_multiseed.py`）
找到兩類「建議拿掉」的特徵：
  1. `is_chord`、`chord_nr_norm`：兩手方向一致，拿掉後 GM 反而上升（可能跟
     `n_in_chord_norm`/`key_x_norm` 重疊，或對這個架構是雜訊）。
  2. `pitch_norm`：僅左手，3 個種子驗證後穩健地有害（右手則是噪訊，不拿掉）。

所以這次實驗兩手用不同的精簡特徵集：
  RH: 10 維 → 拿掉 is_chord, chord_nr_norm → 8 維
  LH: 10 維 → 拿掉 is_chord, chord_nr_norm, pitch_norm → 7 維

方法學跟 `bilstm_new.py` 完全一致（train 31-150 / test 1-30 依作曲家、
VAL_SEED=42 固定切分、同模型骨幹、同批次邏輯），解碼統一用論文 IFR 規則
（`ifr_rules.py`，跟 `bilstm_ifr_hybrid.py` 08-12 報告記錄的「10 維+IFR
hybrid = 68.0%」是同一種解碼）。baseline（10 維全特徵）在同一次執行裡
重新訓練一次，確保跟精簡特徵版本用完全相同的隨機種子/資料切分做公平對照，
不是直接引用舊文件數字。

用法
----
  python feature_selected_ifr.py

輸出 `outputs_feature_selected_ifr/test_results.csv`，
checkpoint 存 `checkpoints_feature_selected_ifr/`。
"""

from __future__ import annotations

import glob
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils import class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from bilstm_common import DecodePolicy, PieceBatchGenerator, build_full_sequence_bilstm, save_csv_safe
from ifr_rules import ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
    FEATURE_NAMES,
    NUM_FEATURES,
    PieceData,
    build_transition_prior,
    collect_piece_sequences,
    general_match_rate,
    split_train_val_by_piece,
    tolerance_match_rate,
)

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

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_feature_selected_ifr")
output_dir = os.path.join(os.getcwd(), "outputs_feature_selected_ifr")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, VAL_SEED, PIECE_BATCH_SIZE = 0.15, 42, 8
MIN_HYBRID_GM_MARGIN = 0.002

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}

# 每手要拿掉的特徵（依 docs/advisor_tasks_report_2026-09-23.md 任務一結論）
DROP_FEATURES = {
    "RH": ["is_chord", "chord_nr_norm"],
    "LH": ["is_chord", "chord_nr_norm", "pitch_norm"],
}


def drop_features(pieces: list[PieceData], feature_idxs: list[int]) -> list[PieceData]:
    if not feature_idxs:
        return pieces
    out = []
    for p in pieces:
        X = np.delete(p.X, feature_idxs, axis=1)
        out.append(PieceData(file_path=p.file_path, piece_id=p.piece_id, X=X, y=p.y, events=p.events))
    return out


def ifr_predict_piece_probs(model, piece: PieceData) -> np.ndarray:
    probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0]
    return probs[: len(piece.y)]


def ifr_decode_piece(probs, piece, hand_side, policy: DecodePolicy, transition_log_prior=None):
    if policy.use_hybrid:
        from bilstm_common import policy_to_config

        return ifr_viterbi_hybrid_decode(
            probs, piece.events, hand_side=hand_side,
            decode_config=policy_to_config(policy), transition_log_prior=transition_log_prior,
        )
    return np.argmax(probs, axis=1)


def ifr_evaluate_with_policy(model, pieces, hand_side, policy, transition_log_prior=None) -> dict:
    if not pieces:
        return {"gm": 0.0, "tol1": 0.0, "samples": 0, "strategy": policy.label()}
    all_y, all_pred = [], []
    for piece in pieces:
        probs = ifr_predict_piece_probs(model, piece)
        pred = ifr_decode_piece(probs, piece, hand_side, policy, transition_log_prior)
        all_y.append(piece.y)
        all_pred.append(pred)
    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_pred)
    return {
        "gm": general_match_rate(y_true, y_pred),
        "tol1": tolerance_match_rate(y_true, y_pred, tolerance=1),
        "samples": int(len(y_true)),
        "strategy": policy.label(),
    }


def train_one(train_pieces, val_pieces, num_features: int, tag: str):
    """訓練一個全序列 BiLSTM，回傳訓練好的模型。"""
    random.seed(VAL_SEED)
    np.random.seed(VAL_SEED)
    tf.random.set_seed(VAL_SEED)

    all_train_labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(all_train_labels), y=all_train_labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(all_train_labels), cw)}

    model = build_full_sequence_bilstm(num_features)
    train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
    val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False) if val_pieces else None

    checkpoint_path = os.path.join(checkpoint_dir, f"{tag}.weights.h5")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=0),
        ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss", save_best_only=True,
                         save_weights_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=0),
    ]
    if val_gen is None:
        for cb in callbacks:
            if hasattr(cb, "monitor"):
                cb.monitor = "loss"

    model.fit(train_gen, epochs=80, validation_data=val_gen, callbacks=callbacks, verbose=0)
    if os.path.exists(checkpoint_path):
        model.load_weights(checkpoint_path)
    return model


def run_variant(variant_name: str, hand_name: str, hand_side: str, feature_idxs: list[int],
                 train_files, val_files, test_files_map, channel: int, t_start: float) -> list[dict]:
    base_train = collect_piece_sequences(train_files, channel)
    base_val = collect_piece_sequences(val_files, channel)
    base_test = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

    train_pieces = drop_features(base_train, feature_idxs)
    val_pieces = drop_features(base_val, feature_idxs)
    test_pieces_map = {c: drop_features(v, feature_idxs) for c, v in base_test.items()}
    num_features = NUM_FEATURES - len(feature_idxs)

    t0 = time.time()
    model = train_one(train_pieces, val_pieces, num_features, f"{variant_name}_{hand_name.lower()}")
    print(f"[{variant_name}/{hand_name}] 訓練完成（{num_features} 維特徵），"
          f"耗時 {time.time() - t0:.0f}s，累計 {time.time() - t_start:.0f}s")

    train_transition_prior = build_transition_prior(train_pieces)
    raw_policy = DecodePolicy(use_hybrid=False)
    ifr_best_config, _ = ifr_recommend_decode_config(
        model, val_pieces, hand_side=hand_side, transition_log_prior=train_transition_prior,
        predict_fn=ifr_predict_piece_probs,
    )
    ifr_hybrid_policy = DecodePolicy(
        use_hybrid=True,
        soft_log_penalty=ifr_best_config.soft_log_penalty,
        apply_soft_rules=ifr_best_config.apply_soft_rules,
        transition_weight=ifr_best_config.transition_weight,
    )
    val_raw = ifr_evaluate_with_policy(model, val_pieces, hand_side, raw_policy)
    val_hybrid = ifr_evaluate_with_policy(model, val_pieces, hand_side, ifr_hybrid_policy, train_transition_prior)
    chosen = ifr_hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy
    print(f"[{variant_name}/{hand_name}] 驗證集 raw GM={val_raw['gm']:.4f} "
          f"IFR-hybrid GM={val_hybrid['gm']:.4f}（選用={chosen.label()}）")

    rows = []
    for composer, tp in test_pieces_map.items():
        if not tp:
            continue
        raw_metrics = ifr_evaluate_with_policy(model, tp, hand_side, raw_policy)
        ifr_metrics = ifr_evaluate_with_policy(model, tp, hand_side, chosen, train_transition_prior)
        print(f"[{variant_name}/{hand_name}] {composer}: raw GM={raw_metrics['gm']:.4f} "
              f"IFR-hybrid GM={ifr_metrics['gm']:.4f} (Δ{ifr_metrics['gm'] - raw_metrics['gm']:+.4f}) "
              f"samples={ifr_metrics['samples']}")
        rows.append({
            "variant": variant_name, "hand": hand_name, "composer": composer,
            "num_features": num_features, "raw_gm": raw_metrics["gm"],
            "ifr_hybrid_gm": ifr_metrics["gm"], "samples": ifr_metrics["samples"],
            "strategy": chosen.label(),
        })
    return rows


def main() -> None:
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
    print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)}")
    print(f"10 個特徵：{FEATURE_NAMES}")
    print(f"本次每手拿掉的特徵：{DROP_FEATURES}")
    print("解碼統一用論文 IFR hybrid 規則（跟 bilstm_ifr_hybrid.py 08-12 報告的 68.0% 同一種解碼）\n")

    t_start = time.time()
    all_rows: list[dict] = []

    for hand_name, cfg in hand_map.items():
        channel, hand_side = cfg["channel"], cfg["side"]

        # baseline：10 維全特徵，同一次執行重新訓練，確保公平對照
        all_rows += run_variant("baseline_10feat", hand_name, hand_side, [],
                                 train_files, val_files, test_files_map, channel, t_start)

        # 精簡特徵版本
        drop_names = DROP_FEATURES[hand_name]
        drop_idxs = [FEATURE_NAMES.index(n) for n in drop_names]
        all_rows += run_variant("reduced_feat", hand_name, hand_side, drop_idxs,
                                 train_files, val_files, test_files_map, channel, t_start)

        df = pd.DataFrame(all_rows)
        save_csv_safe(df, os.path.join(output_dir, "test_results.csv"))

    df = pd.DataFrame(all_rows)
    results_csv = save_csv_safe(df, os.path.join(output_dir, "test_results.csv"))
    print(f"\n結果已存檔: {results_csv}")

    print("\n=== 加權平均 GM（依 variant） ===")
    for variant_name, sub in df.groupby("variant"):
        weighted_raw = float((sub["raw_gm"] * sub["samples"]).sum() / sub["samples"].sum())
        weighted_ifr = float((sub["ifr_hybrid_gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"{variant_name}: raw GM={weighted_raw:.4%} | IFR-hybrid GM={weighted_ifr:.4%}")

    print(f"\n總耗時 {time.time() - t_start:.0f}s。完成。")


if __name__ == "__main__":
    main()
