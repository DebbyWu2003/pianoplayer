"""把「混合設定」驗證過最好的配置（RH=無擴增baseline x3種子、LH=無篩選擴增
x3種子）打包成兩個composite ensemble `.keras`模型，取代production checkpoint
（`checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras`）。

為什麼這樣做（而不是直接存一個「平均後的權重」）
----
BiLSTM的3個種子是用不同隨機初始化訓練出來的獨立模型，不能直接把權重數值
平均（那樣會破壞每個模型內部學到的表徵），正確做法是「平均輸出」：3個模型
各自算一次softmax，再把3組機率取算術平均。這支腳本把這個「3個模型+平均」
的計算圖直接存成**一個**單一的`.keras`檔案（用Keras functional API：
共用一個Input，接3個完整的tower，最後用`Average()`合併），這樣下游所有
現有程式碼（`pianovam_adapter.py`等）完全不用改——它們本來就是
`tf.keras.models.load_model(...)` 讀一個檔案、對它`.predict()`，複合模型
對外的輸入/輸出介面跟原本單一模型完全一樣。

⚠️ 重要限制（務必告知使用者）：下游唯一真正在用這個checkpoint的消費者
`pianovam_adapter.py`/`pipeline.py`目前的解碼方式是**直接`argmax`**，不套用
IFR/PianoPlayer的Viterbi hybrid解碼。本次驗證過的「68.29%」是**套用IFR
hybrid解碼之後**的數字；只换掉分類器本身（這支腳本做的事）能提升raw/argmax
的準確度（ensemble通常比單一模型更準更穩），但不會讓video pipeline自動
拿到完整的68.29%——除非之後也把IFR hybrid解碼接進`pianovam_adapter.py`。
這支腳本執行完會同時印出「raw/argmax GM」跟「IFR-hybrid GM」兩個數字，
讓使用者清楚知道「只換checkpoint」實際能拿到的是哪一個。

用法
----
  python build_ensemble_production_checkpoint.py

會先要求`checkpoints_bilstm_hybrid_backup_2026-10-02/`已經存在舊版備份
（由呼叫者先手動`cp`過，這支腳本本身不做備份，避免重複覆蓋）。
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model

from bilstm_common import DecodePolicy, build_full_sequence_bilstm, policy_to_config, save_csv_safe
from ifr_rules import ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
    NUM_FEATURES,
    PieceData,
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
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles",
    ),
)

SOURCE_DIR = os.path.join(os.getcwd(), "checkpoints_aug_markov_nofilter_ifr")
PROD_DIR = os.path.join(os.getcwd(), "checkpoints_bilstm_hybrid")
BACKUP_DIR = os.path.join(os.getcwd(), "checkpoints_bilstm_hybrid_backup_2026-10-02")
SEEDS = [42, 43, 44]
VAL_RATIO, SPLIT_SEED = 0.15, 42
MIN_HYBRID_GM_MARGIN = 0.002

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {
    "RH": {"channel": 0, "side": "right", "variant": "baseline_10feat_noaug"},
    "LH": {"channel": 1, "side": "left", "variant": "aug_markov_nofilter"},
}


def build_ensemble_model(variant: str, hand_name: str) -> Model:
    input_tensor = layers.Input(shape=(None, NUM_FEATURES), name=f"{hand_name.lower()}_ensemble_input")
    tower_outputs = []
    for seed in SEEDS:
        tower = build_full_sequence_bilstm(NUM_FEATURES)
        weight_path = os.path.join(SOURCE_DIR, f"{variant}_{hand_name.lower()}_seed{seed}.weights.h5")
        tower.load_weights(weight_path)
        tower_outputs.append(tower(input_tensor))
    averaged = layers.Average(name=f"{hand_name.lower()}_ensemble_average")(tower_outputs)
    model = Model(inputs=input_tensor, outputs=averaged, name=f"{hand_name.lower()}_ensemble3")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def load_split():
    all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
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


def predict_probs(model, piece: PieceData) -> np.ndarray:
    return model.predict(piece.X[np.newaxis, ...], verbose=0)[0][: len(piece.y)]


def decode(probs, piece, hand_side, policy: DecodePolicy, prior=None):
    if policy.use_hybrid:
        return ifr_viterbi_hybrid_decode(probs, piece.events, hand_side=hand_side,
                                          decode_config=policy_to_config(policy), transition_log_prior=prior)
    return np.argmax(probs, axis=1)


def evaluate(model, pieces, hand_side, policy, prior=None) -> dict:
    if not pieces:
        return {"gm": 0.0, "samples": 0}
    all_y, all_pred = [], []
    for p in pieces:
        probs = predict_probs(model, p)
        all_y.append(p.y)
        all_pred.append(decode(probs, p, hand_side, policy, prior))
    y_true, y_pred = np.concatenate(all_y), np.concatenate(all_pred)
    return {"gm": general_match_rate(y_true, y_pred), "samples": int(len(y_true))}


def main() -> None:
    if not os.path.isdir(BACKUP_DIR):
        raise SystemExit(f"找不到備份 {BACKUP_DIR}，請先手動備份舊的 production checkpoint 再執行。")

    train_files, val_files, test_files_map = load_split()
    rows = []

    for hand_name, cfg in hand_map.items():
        channel, hand_side, variant = cfg["channel"], cfg["side"], cfg["variant"]
        print(f"\n=== {hand_name}（variant={variant}）===")

        model = build_ensemble_model(variant, hand_name)
        out_path = os.path.join(PROD_DIR, f"{hand_name.lower()}_bilstm_full.keras")
        model.save(out_path)
        print(f"已存檔：{out_path}")

        # 重新從硬碟載回來驗證（確保存檔/讀檔之後行為一致，不是用記憶體裡的物件矇混過關）
        reloaded = tf.keras.models.load_model(out_path)

        base_train = collect_piece_sequences(train_files, channel)
        val_pieces = collect_piece_sequences(val_files, channel)
        test_pieces_map = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

        augment = variant == "aug_markov_nofilter"
        if augment:
            import augment_data_markov
            priors = []
            for seed in SEEDS:
                aug_raw = augment_data_markov.build_augmentation_pieces(hand_side, base_train, min_freq=0.0, seed=seed)
                aug_pieces = augment_data_markov.to_engineered_feature_pieces(aug_raw)
                priors.append(build_transition_prior(base_train + aug_pieces))
            transition_prior = np.mean(priors, axis=0)
        else:
            transition_prior = build_transition_prior(base_train)

        raw_policy = DecodePolicy(use_hybrid=False)
        ifr_best_config, _ = ifr_recommend_decode_config(
            reloaded, val_pieces, hand_side=hand_side, transition_log_prior=transition_prior, predict_fn=predict_probs,
        )
        ifr_policy = DecodePolicy(use_hybrid=True, soft_log_penalty=ifr_best_config.soft_log_penalty,
                                   apply_soft_rules=ifr_best_config.apply_soft_rules,
                                   transition_weight=ifr_best_config.transition_weight)
        val_raw = evaluate(reloaded, val_pieces, hand_side, raw_policy)
        val_ifr = evaluate(reloaded, val_pieces, hand_side, ifr_policy, transition_prior)
        chosen = ifr_policy if val_ifr["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy

        for composer, tp in test_pieces_map.items():
            if not tp:
                continue
            raw_m = evaluate(reloaded, tp, hand_side, raw_policy)
            ifr_m = evaluate(reloaded, tp, hand_side, chosen, transition_prior)
            print(f"  {composer}: argmax(raw) GM={raw_m['gm']:.4f} | IFR-hybrid GM={ifr_m['gm']:.4f} samples={ifr_m['samples']}")
            rows.append({"hand": hand_name, "composer": composer, "raw_gm": raw_m["gm"],
                         "ifr_hybrid_gm": ifr_m["gm"], "samples": ifr_m["samples"]})

    df = pd.DataFrame(rows)
    save_csv_safe(df, os.path.join(os.getcwd(), "outputs_ensemble_mixed_setting", "production_checkpoint_verification.csv"))

    print("\n=== 驗證完畢：存進 checkpoints_bilstm_hybrid/ 的複合模型，重新讀檔後的加權平均 ===")
    w_raw = float((df["raw_gm"] * df["samples"]).sum() / df["samples"].sum())
    w_ifr = float((df["ifr_hybrid_gm"] * df["samples"]).sum() / df["samples"].sum())
    print(f"argmax（video pipeline 實際路徑）：{w_raw:.4%}")
    print(f"IFR-hybrid（研究評估腳本路徑）  ：{w_ifr:.4%}")


if __name__ == "__main__":
    main()
