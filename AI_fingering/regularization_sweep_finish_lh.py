"""完成 regularization_sweep_ifr.py 被中斷前沒跑完的 LH 部分。

GPU 版本的主跑（regularization_sweep_gpu_run.log）實際上已經跑完探索階段
（兩手4變體）跟RH的3種子正式驗證，只是輸出重新導向檔案時 Python 預設整批
緩衝（不是逐行緩衝），導致進度看起來「卡住」而被誤判中斷——中斷時 LH 的
baseline 3種子還差 seed44、smaller_lstm 3種子完全沒開始。baseline_lh_seed42/43
的 checkpoint 已經存在（checkpoints_regularization_sweep/），這裡直接重用、
只補跑真正缺的4個訓練（baseline_lh_seed44、smaller_lstm_lh_seed42/43/44），
跟原本backup的RH資料（final_multiseed_backup_gpu.csv）合併成完整的
final_multiseed.csv。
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

from bilstm_common import DecodePolicy, PieceBatchGenerator, policy_to_config, save_csv_safe
from ifr_rules import ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
    NUM_FEATURES, PieceData, build_transition_prior, collect_piece_sequences,
    general_match_rate, split_train_val_by_piece, tolerance_match_rate,
)
from regularization_sweep_ifr import build_variant_bilstm, load_split, VAL_RATIO, PIECE_BATCH_SIZE

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_regularization_sweep")
output_dir = os.path.join(os.getcwd(), "outputs_regularization_sweep")

hand_name, hand_side, channel = "LH", "left", 1
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
MIN_HYBRID_GM_MARGIN = 0.002
NEEDED = [("baseline", 44), ("smaller_lstm", 42), ("smaller_lstm", 43), ("smaller_lstm", 44)]
REUSE = [("baseline", 42), ("baseline", 43)]  # 已有checkpoint，直接載入不重訓


def set_seeds(seed):
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


def get_model(variant, seed, train_pieces, val_pieces):
    tag = f"{variant}_{hand_name.lower()}_seed{seed}"
    checkpoint_path = os.path.join(checkpoint_dir, f"{tag}.weights.h5")
    model = build_variant_bilstm(NUM_FEATURES, variant)
    if (variant, seed) in REUSE and os.path.exists(checkpoint_path):
        print(f"[{tag}] 重用既有checkpoint，不重新訓練")
        model.load_weights(checkpoint_path)
        return model

    set_seeds(seed)
    all_train_labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(all_train_labels), y=all_train_labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(all_train_labels), cw)}
    train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
    val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False) if val_pieces else None
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=0),
        ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss", save_best_only=True,
                         save_weights_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=0),
    ]
    t0 = time.time()
    model.fit(train_gen, epochs=80, validation_data=val_gen, callbacks=callbacks, verbose=0)
    if os.path.exists(checkpoint_path):
        model.load_weights(checkpoint_path)
    print(f"[{tag}] 訓練完成，耗時{time.time()-t0:.0f}s", flush=True)
    return model


def predict_probs(model, piece):
    probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0]
    return probs[: len(piece.y)]


def decode(probs, piece, policy, prior=None):
    if policy.use_hybrid:
        return ifr_viterbi_hybrid_decode(probs, piece.events, hand_side=hand_side,
                                          decode_config=policy_to_config(policy), transition_log_prior=prior)
    return np.argmax(probs, axis=1)


def evaluate(model, pieces, policy, prior=None):
    if not pieces:
        return {"gm": 0.0, "samples": 0, "strategy": policy.label()}
    ys, preds = [], []
    for p in pieces:
        probs = predict_probs(model, p)
        preds.append(decode(probs, p, policy, prior))
        ys.append(p.y)
    y, yp = np.concatenate(ys), np.concatenate(preds)
    return {"gm": general_match_rate(y, yp), "samples": int(len(y)), "strategy": policy.label()}


def main():
    train_files, val_files, test_files_map = load_split()
    train_pieces = collect_piece_sequences(train_files, channel)
    val_pieces = collect_piece_sequences(val_files, channel)
    test_pieces_map = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}
    train_prior = build_transition_prior(train_pieces)

    rows = []
    for variant, seed in REUSE + NEEDED:
        model = get_model(variant, seed, train_pieces, val_pieces)
        raw_policy = DecodePolicy(use_hybrid=False)
        best_cfg, _ = ifr_recommend_decode_config(model, val_pieces, hand_side=hand_side,
                                                   transition_log_prior=train_prior, predict_fn=predict_probs)
        hybrid_policy = DecodePolicy(use_hybrid=True, soft_log_penalty=best_cfg.soft_log_penalty,
                                      apply_soft_rules=best_cfg.apply_soft_rules,
                                      transition_weight=best_cfg.transition_weight)
        val_raw = evaluate(model, val_pieces, raw_policy)
        val_hybrid = evaluate(model, val_pieces, hybrid_policy, train_prior)
        chosen = hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy

        for composer, tp in test_pieces_map.items():
            if not tp:
                continue
            raw_m = evaluate(model, tp, raw_policy)
            ifr_m = evaluate(model, tp, chosen, train_prior)
            print(f"[{variant}/LH/seed{seed}] {composer}: raw={raw_m['gm']:.4f} ifr_hybrid={ifr_m['gm']:.4f}", flush=True)
            rows.append({"variant": variant, "hand": "LH", "seed": seed, "composer": composer,
                         "raw_gm": raw_m["gm"], "ifr_hybrid_gm": ifr_m["gm"],
                         "samples": ifr_m["samples"], "strategy": chosen.label()})

    lh_df = pd.DataFrame(rows)
    rh_df = pd.read_csv(os.path.join(output_dir, "final_multiseed_backup_gpu.csv"))
    full_df = pd.concat([rh_df, lh_df], ignore_index=True)
    save_csv_safe(full_df, os.path.join(output_dir, "final_multiseed.csv"))
    print("\n合併完成，已存成 final_multiseed.csv，總筆數:", len(full_df), flush=True)


if __name__ == "__main__":
    main()
