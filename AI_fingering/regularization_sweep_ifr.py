"""Task C（2026-10-01 follow-up v2 追加）：保留全部 10 維特徵，改用更強的模型
正則化（更高 dropout / L2 / 縮小 LSTM 單元數）對抗過擬合，而不是做特徵選擇。

背景
----
`docs/feature_search_and_augmentation_v2_2026-10-01.md` 任務A發現：驗證集
raw GM 對特徵數的曲線在兩手都在4維時達到最高點，之後普遍走低，10維全特徵
反而比4維低（RH -0.44pt、LH -4.71pt）。該報告的解讀：「在這個只有134首
訓練曲目的資料集上，10維輸入對這個BiLSTM架構（128+64單元雙向LSTM）可能
確實偏大，存在輕微過擬合」。

這裡做任務A報告「後續可能的方向」第3點：如果真的是過擬合（而不是那幾個
特徵本身是雜訊），直接加強正則化、保留全部10維特徵，應該也能達到類似
「更穩定」甚至更好的效果——跟特徵選擇是對同一個根因的兩條不同路線，
值得對照。

方法學：跟 `feature_forward_selection_ifr.py` / `aug_markov_nofilter_ifr.py`
一致（train 31-150 / test 1-30 依作曲家、split_train_val_by_piece(seed=42)、
不用35-fold）。單種子（42）先做探索性比較（4個模型變體 x 2手，只看驗證集
raw GM），挑出最有希望的1個變體，再補跑3個種子（42/43/44）+ IFR hybrid
解碼在測試集上正式驗證，跟同一次執行重新訓練的全10維基準（無額外正則化）
做公平對照。

不修改 `bilstm_common.build_full_sequence_bilstm`（production 路徑
`bilstm_new.py` 等腳本共用，改了會悄悄影響正式 checkpoint）。這裡自己另寫
`build_variant_bilstm()`，baseline 分支逐層對照原函式、架構完全相同。

用法
----
  python regularization_sweep_ifr.py

輸出：
  outputs_regularization_sweep/exploratory.csv（單種子4變體 x 2手探索）
  outputs_regularization_sweep/final_multiseed.csv（3種子正式驗證）
  checkpoints_regularization_sweep/（不影響正式 checkpoints_bilstm_hybrid/）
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
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Input, LayerNormalization, LSTM, Masking
from tensorflow.keras.models import Sequential
from tensorflow.keras.regularizers import l2

from bilstm_common import DecodePolicy, PieceBatchGenerator, policy_to_config, save_csv_safe
from ifr_rules import ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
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

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_regularization_sweep")
output_dir = os.path.join(os.getcwd(), "outputs_regularization_sweep")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, PIECE_BATCH_SIZE = 0.15, 8
SPLIT_SEED = 42
EXPLORATORY_SEED = 42
FINAL_SEEDS = [42, 43, 44]
MIN_HYBRID_GM_MARGIN = 0.002

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}

# ---------------------------------------------------------------------------
# 模型變體：baseline 跟 bilstm_common.build_full_sequence_bilstm 逐層對照、
# 架構完全相同；其餘3個變體各改一個正則化槓桿。
# ---------------------------------------------------------------------------
VARIANTS = ["baseline", "higher_dropout", "l2", "smaller_lstm"]


def build_variant_bilstm(num_features: int, variant: str) -> Sequential:
    if variant == "baseline":
        lstm_units, dense_units, drops, reg = (128, 64), 128, (0.4, 0.4, 0.3), None
    elif variant == "higher_dropout":
        lstm_units, dense_units, drops, reg = (128, 64), 128, (0.5, 0.5, 0.4), None
    elif variant == "l2":
        lstm_units, dense_units, drops, reg = (128, 64), 128, (0.4, 0.4, 0.3), l2(1e-4)
    elif variant == "smaller_lstm":
        lstm_units, dense_units, drops, reg = (64, 32), 64, (0.4, 0.4, 0.3), None
    else:
        raise ValueError(f"未知變體: {variant}")

    model = Sequential(
        [
            Input(shape=(None, num_features)),
            Masking(mask_value=0.0),
            Bidirectional(LSTM(lstm_units[0], return_sequences=True, kernel_regularizer=reg, recurrent_regularizer=reg)),
            LayerNormalization(),
            Dropout(drops[0]),
            Bidirectional(LSTM(lstm_units[1], return_sequences=True, kernel_regularizer=reg, recurrent_regularizer=reg)),
            LayerNormalization(),
            Dropout(drops[1]),
            Dense(dense_units, activation="relu", kernel_regularizer=reg),
            LayerNormalization(),
            Dropout(drops[2]),
            Dense(5, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_one(train_pieces, val_pieces, variant: str, tag: str, seed: int):
    set_seeds(seed)
    all_train_labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(all_train_labels), y=all_train_labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(all_train_labels), cw)}

    model = build_variant_bilstm(NUM_FEATURES, variant)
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


def ifr_predict_piece_probs(model, piece: PieceData) -> np.ndarray:
    probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0]
    return probs[: len(piece.y)]


def ifr_decode_piece(probs, piece, hand_side, policy: DecodePolicy, transition_log_prior=None):
    if policy.use_hybrid:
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


def load_split():
    all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
    if not all_files:
        raise SystemExit(f"找不到資料集：{folder_path}")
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
    train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=SPLIT_SEED)
    return train_files, val_files, test_files_map


# ---------------------------------------------------------------------------
# 階段1：探索性（單種子42），4變體 x 2手，只看驗證集 raw GM
# ---------------------------------------------------------------------------
def run_exploratory(train_files, val_files, t_start: float) -> pd.DataFrame:
    rows = []
    for hand_name, cfg in hand_map.items():
        channel, hand_side = cfg["channel"], cfg["side"]
        train_pieces = collect_piece_sequences(train_files, channel)
        val_pieces = collect_piece_sequences(val_files, channel)
        for variant in VARIANTS:
            tag = f"explore_{variant}_{hand_name.lower()}"
            t0 = time.time()
            model = train_one(train_pieces, val_pieces, variant, tag, EXPLORATORY_SEED)
            raw_policy = DecodePolicy(use_hybrid=False)
            val_raw = ifr_evaluate_with_policy(model, val_pieces, hand_side, raw_policy)
            print(f"[explore/{hand_name}/{variant}] 驗證集 raw GM={val_raw['gm']:.4f} "
                  f"耗時{time.time() - t0:.0f}s 累計{time.time() - t_start:.0f}s")
            rows.append({"hand": hand_name, "variant": variant, "val_raw_gm": val_raw["gm"]})
    df = pd.DataFrame(rows)
    save_csv_safe(df, os.path.join(output_dir, "exploratory.csv"))
    return df


# ---------------------------------------------------------------------------
# 階段2：3種子正式驗證（baseline vs 挑出的最佳變體），IFR hybrid解碼，測試集
# ---------------------------------------------------------------------------
def multiseed_variant(variant_name: str, hand_name: str, hand_side: str,
                       train_files, val_files, test_files_map, channel: int, t_start: float) -> list[dict]:
    rows = []
    train_pieces = collect_piece_sequences(train_files, channel)
    val_pieces = collect_piece_sequences(val_files, channel)
    test_pieces_map = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

    for seed in FINAL_SEEDS:
        tag = f"{variant_name}_{hand_name.lower()}_seed{seed}"
        t0 = time.time()
        model = train_one(train_pieces, val_pieces, variant_name, tag, seed)
        print(f"[{variant_name}/{hand_name}/seed{seed}] 訓練完成，耗時{time.time() - t0:.0f}s "
              f"累計{time.time() - t_start:.0f}s")

        train_transition_prior = build_transition_prior(train_pieces)
        raw_policy = DecodePolicy(use_hybrid=False)
        ifr_best_config, _ = ifr_recommend_decode_config(
            model, val_pieces, hand_side=hand_side, transition_log_prior=train_transition_prior,
            predict_fn=ifr_predict_piece_probs,
        )
        ifr_hybrid_policy = DecodePolicy(
            use_hybrid=True, soft_log_penalty=ifr_best_config.soft_log_penalty,
            apply_soft_rules=ifr_best_config.apply_soft_rules, transition_weight=ifr_best_config.transition_weight,
        )
        val_raw = ifr_evaluate_with_policy(model, val_pieces, hand_side, raw_policy)
        val_hybrid = ifr_evaluate_with_policy(model, val_pieces, hand_side, ifr_hybrid_policy, train_transition_prior)
        chosen = ifr_hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy

        for composer, tp in test_pieces_map.items():
            if not tp:
                continue
            raw_metrics = ifr_evaluate_with_policy(model, tp, hand_side, raw_policy)
            ifr_metrics = ifr_evaluate_with_policy(model, tp, hand_side, chosen, train_transition_prior)
            print(f"[{variant_name}/{hand_name}/seed{seed}] {composer}: raw={raw_metrics['gm']:.4f} "
                  f"ifr_hybrid={ifr_metrics['gm']:.4f} samples={ifr_metrics['samples']}")
            rows.append({
                "variant": variant_name, "hand": hand_name, "seed": seed, "composer": composer,
                "raw_gm": raw_metrics["gm"], "ifr_hybrid_gm": ifr_metrics["gm"],
                "samples": ifr_metrics["samples"], "strategy": chosen.label(),
            })
    return rows


def main() -> None:
    train_files, val_files, test_files_map = load_split()
    print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)}")
    print(f"任務C：保留全部{NUM_FEATURES}維特徵，測試正則化變體：{VARIANTS}\n")

    t_start = time.time()

    print("===== 階段1：探索性（單種子42，只看驗證集raw GM） =====")
    explore_df = run_exploratory(train_files, val_files, t_start)
    print("\n探索性結果：")
    print(explore_df.pivot(index="variant", columns="hand", values="val_raw_gm").to_string())

    explore_df["avg_both_hands"] = explore_df.groupby("variant")["val_raw_gm"].transform("mean")
    best_variant = explore_df.loc[explore_df["variant"] != "baseline"].groupby("variant")["val_raw_gm"].mean().idxmax()
    print(f"\n挑出最佳正則化變體（兩手驗證集raw GM平均最高，排除baseline）：{best_variant}")

    print(f"\n===== 階段2：3種子正式驗證（baseline vs {best_variant}），IFR hybrid解碼，測試集 =====")
    all_rows: list[dict] = []
    for hand_name, cfg in hand_map.items():
        channel, hand_side = cfg["channel"], cfg["side"]
        all_rows += multiseed_variant("baseline", hand_name, hand_side,
                                       train_files, val_files, test_files_map, channel, t_start)
        all_rows += multiseed_variant(best_variant, hand_name, hand_side,
                                       train_files, val_files, test_files_map, channel, t_start)
        df = pd.DataFrame(all_rows)
        save_csv_safe(df, os.path.join(output_dir, "final_multiseed.csv"))

    df = pd.DataFrame(all_rows)
    save_csv_safe(df, os.path.join(output_dir, "final_multiseed.csv"))

    print("\n=== 分手 3種子平均±標準差（IFR-hybrid GM） ===")
    for (variant, hand), sub in df.groupby(["variant", "hand"]):
        per_seed = []
        for seed, s in sub.groupby("seed"):
            wifr = float((s["ifr_hybrid_gm"] * s["samples"]).sum() / s["samples"].sum())
            per_seed.append(wifr)
        per_seed = np.array(per_seed)
        print(f"{variant}/{hand}: 平均={per_seed.mean():.4%} 標準差={per_seed.std():.4%} (n={len(per_seed)})")

    print("\n=== 兩手合併 3種子平均±標準差（IFR-hybrid GM，跟歷史68.0%可比較口徑） ===")
    for variant, sub in df.groupby("variant"):
        per_seed = []
        for seed, s in sub.groupby("seed"):
            wifr = float((s["ifr_hybrid_gm"] * s["samples"]).sum() / s["samples"].sum())
            per_seed.append(wifr)
        per_seed = np.array(per_seed)
        print(f"{variant}: 平均={per_seed.mean():.4%} 標準差={per_seed.std():.4%} per_seed={[round(x*100,2) for x in per_seed]}")

    print(f"\n總耗時 {time.time() - t_start:.0f}s。完成。best_variant={best_variant}")


if __name__ == "__main__":
    main()
