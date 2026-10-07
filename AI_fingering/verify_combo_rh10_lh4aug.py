"""獨立驗證任務D §D.4 事後重組出的候選：RH沿用今日production的10維無擴增
ensemble、LH換成新訓練的4維+無篩選擴增ensemble。不重新訓練，只重新載入兩個
已經存好的 `.keras` ensemble 檔案，重新算一次測試集 GM，確認69.04%這個數字
站得住腳（不是recombination算術算錯）。

用法：python verify_combo_rh10_lh4aug.py
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

from bilstm_common import DecodePolicy, policy_to_config, save_csv_safe
from feature_forward_selection_ifr import select_features
from ifr_rules import ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
    build_transition_prior,
    collect_piece_sequences,
    general_match_rate,
    split_train_val_by_piece,
)

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
VAL_RATIO, SPLIT_SEED = 0.15, 42
SEEDS = [42, 43, 44]
MIN_HYBRID_GM_MARGIN = 0.002
train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
LH_FEATURE4 = ["is_black", "interval", "ioi_log", "n_in_chord_norm"]


def load_split():
    all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
    train_files_all, test_files_map = [], {k: [] for k in test_ids_map}
    for fp in all_files:
        pid = int(os.path.basename(fp).split("-")[0])
        if pid in train_ids:
            train_files_all.append(fp)
        else:
            for comp, ids in test_ids_map.items():
                if pid in ids:
                    test_files_map[comp].append(fp); break
    return split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=SPLIT_SEED) + (test_files_map,)


def predict_probs(model, piece):
    return model.predict(piece.X[np.newaxis, ...], verbose=0)[0][: len(piece.y)]


def evaluate(model, pieces, hand_side, policy, prior=None):
    if not pieces:
        return {"gm": 0.0, "samples": 0}
    y, p = [], []
    for piece in pieces:
        probs = predict_probs(model, piece)
        pred = ifr_viterbi_hybrid_decode(probs, piece.events, hand_side=hand_side,
                                          decode_config=policy_to_config(policy), transition_log_prior=prior) \
            if policy.use_hybrid else np.argmax(probs, axis=1)
        y.append(piece.y); p.append(pred)
    y_true, y_pred = np.concatenate(y), np.concatenate(p)
    return {"gm": general_match_rate(y_true, y_pred), "samples": int(len(y_true))}


def main():
    train_files, val_files, test_files_map = load_split()
    rows = []

    # ---- RH：沿用 production ensemble（10維，無擴增）----
    rh_model = tf.keras.models.load_model(os.path.join("checkpoints_bilstm_hybrid", "rh_bilstm_full.keras"))
    rh_train = collect_piece_sequences(train_files, 0)
    rh_val = collect_piece_sequences(val_files, 0)
    rh_test = {c: collect_piece_sequences(f, 0) for c, f in test_files_map.items()}
    rh_prior = build_transition_prior(rh_train)
    raw_policy = DecodePolicy(use_hybrid=False)
    rh_cfg, _ = ifr_recommend_decode_config(rh_model, rh_val, hand_side="right",
                                             transition_log_prior=rh_prior, predict_fn=predict_probs)
    rh_policy = DecodePolicy(use_hybrid=True, soft_log_penalty=rh_cfg.soft_log_penalty,
                              apply_soft_rules=rh_cfg.apply_soft_rules, transition_weight=rh_cfg.transition_weight)
    rh_val_raw = evaluate(rh_model, rh_val, "right", raw_policy)
    rh_val_ifr = evaluate(rh_model, rh_val, "right", rh_policy, rh_prior)
    rh_chosen = rh_policy if rh_val_ifr["gm"] >= rh_val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy
    print(f"[RH] 驗證集 raw={rh_val_raw['gm']:.4f} ifr={rh_val_ifr['gm']:.4f} 選用={rh_chosen.label()}")
    for composer, tp in rh_test.items():
        if not tp: continue
        m = evaluate(rh_model, tp, "right", rh_chosen, rh_prior)
        print(f"[RH] {composer}: GM={m['gm']:.4f} n={m['samples']}")
        rows.append({"hand": "RH", "composer": composer, "gm": m["gm"], "samples": m["samples"]})

    # ---- LH：新的4維+擴增ensemble ----
    lh_model = tf.keras.models.load_model(os.path.join("checkpoints_feature4_aug_combo", "lh_feat4_ensemble3.keras"))
    lh_train_full = collect_piece_sequences(train_files, 1)
    lh_val_full = collect_piece_sequences(val_files, 1)
    lh_test_full = {c: collect_piece_sequences(f, 1) for c, f in test_files_map.items()}
    lh_val = select_features(lh_val_full, LH_FEATURE4)
    lh_test = {c: select_features(tp, LH_FEATURE4) for c, tp in lh_test_full.items()}

    import augment_data_markov
    priors = []
    for seed in SEEDS:
        aug_raw = augment_data_markov.build_augmentation_pieces("left", lh_train_full, min_freq=0.0, seed=seed)
        aug_pieces = augment_data_markov.to_engineered_feature_pieces(aug_raw)
        priors.append(build_transition_prior(lh_train_full + aug_pieces))
    lh_prior = np.mean(priors, axis=0)

    lh_cfg, _ = ifr_recommend_decode_config(lh_model, lh_val, hand_side="left",
                                             transition_log_prior=lh_prior, predict_fn=predict_probs)
    lh_policy = DecodePolicy(use_hybrid=True, soft_log_penalty=lh_cfg.soft_log_penalty,
                              apply_soft_rules=lh_cfg.apply_soft_rules, transition_weight=lh_cfg.transition_weight)
    lh_val_raw = evaluate(lh_model, lh_val, "left", raw_policy)
    lh_val_ifr = evaluate(lh_model, lh_val, "left", lh_policy, lh_prior)
    lh_chosen = lh_policy if lh_val_ifr["gm"] >= lh_val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy
    print(f"[LH] 驗證集 raw={lh_val_raw['gm']:.4f} ifr={lh_val_ifr['gm']:.4f} 選用={lh_chosen.label()}")
    for composer, tp in lh_test.items():
        if not tp: continue
        m = evaluate(lh_model, tp, "left", lh_chosen, lh_prior)
        print(f"[LH] {composer}: GM={m['gm']:.4f} n={m['samples']}")
        rows.append({"hand": "LH", "composer": composer, "gm": m["gm"], "samples": m["samples"]})

    df = pd.DataFrame(rows)
    save_csv_safe(df, os.path.join("outputs_feature4_aug_combo", "verify_rh10_lh4aug.csv"))
    overall = float((df["gm"] * df["samples"]).sum() / df["samples"].sum())
    print(f"\n=== 獨立驗證：RH(10維無擴增production) + LH(4維+擴增) 兩手合併 GM = {overall:.4%} ===")


if __name__ == "__main__":
    main()
