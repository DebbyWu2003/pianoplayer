"""任務 D（2026-10-02 追加）：把任務A的「4維特徵子集」跟任務B/混合設定的
「左手無篩選Markov擴增」疊加測試，看兩個各自驗證過的正向因子疊加起來，
能不能打破目前最佳的 68.29%（RH=10維無擴增、LH=10維+擴增、ensemble）。

背景
----
docs/feature_search_and_augmentation_v2_2026-10-01.md 任務A發現 4維特徵子集
（RH: is_black+interval+duration_log+n_in_chord_norm；LH: is_black+interval+
ioi_log+n_in_chord_norm）比10維基準更穩定；任務B/追加驗證發現「RH無擴增+
LH無篩選擴增」的混合設定（10維特徵）是目前驗證過最好的（3種子平均68.23%，
ensemble 68.29%，已存成production checkpoint）。這兩個正向因子（特徵數、
擴增資料）從未疊加測試過——這支腳本做這件事：

  RH：4維特徵子集，不加擴增（跟任務A的RH 4維設定一致）
  LH：4維特徵子集，加無篩選Markov擴增（新組合，任務A/B都沒測過）

方法學跟系列其他腳本一致：train 31-150／test 1-30依作曲家、
split_train_val_by_piece(val_ratio=0.15, seed=42)，不用35-fold；3個種子
（42/43/44）；IFR hybrid解碼；同次執行重新訓練，不借用舊checkpoint做基準
比較（但會引用 outputs_aug_markov_nofilter_ifr/final_multiseed.csv 跟
outputs_ensemble_mixed_setting/test_results.csv 裡已經驗證過的「10維基準」
數字做對照，不重新訓練那兩組）。

特徵選擇沿用 `feature_forward_selection_ifr.py` 的 `select_features()`
（含「存在旗標」修正，見該檔案 §A.2 的cuDNN遮罩bug說明）；擴增沿用
`aug_markov_nofilter_ifr.py` 的 `min_freq=0.0` 無篩選設定。

用法
----
  python feature4_aug_combo_ifr.py

輸出：
  outputs_feature4_aug_combo/final_multiseed.csv   —— 3種子逐作曲家結果
  outputs_feature4_aug_combo/ensemble_test_results.csv —— 3模型ensemble結果
  checkpoints_feature4_aug_combo/                  —— 本次訓練checkpoint（不影響正式管線）
"""

from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import Model

import augment_data_markov
from bilstm_common import DecodePolicy, policy_to_config
from feature_forward_selection_ifr import (
    GROUPS,
    ifr_decode_piece,
    ifr_evaluate_with_policy,
    ifr_predict_piece_probs,
    num_features_for,
    select_features,
    set_seeds,
    train_one,
)
from ifr_rules import ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
    FEATURE_NAMES,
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

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_feature4_aug_combo")
output_dir = os.path.join(os.getcwd(), "outputs_feature4_aug_combo")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, SPLIT_SEED = 0.15, 42
SEEDS = [42, 43, 44]
MIN_HYBRID_GM_MARGIN = 0.002

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}

# 4維特徵子集：沿用任務A的 core+第一個greedy贏家（n_in_chord_norm）
FEATURE4 = {
    "RH": ["is_black", "interval", "duration_log", "n_in_chord_norm"],
    "LH": ["is_black", "interval", "ioi_log", "n_in_chord_norm"],
}
hand_map = {
    "RH": {"channel": 0, "side": "right", "augment": False},
    "LH": {"channel": 1, "side": "left", "augment": True},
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


def build_transition_prior_for(hand_side, base_train_full, augment, seed):
    if not augment:
        return build_transition_prior(base_train_full)
    aug_raw = augment_data_markov.build_augmentation_pieces(hand_side, base_train_full, min_freq=0.0, seed=seed)
    aug_pieces = augment_data_markov.to_engineered_feature_pieces(aug_raw)
    return build_transition_prior(base_train_full + aug_pieces)


def main() -> None:
    train_files, val_files, test_files_map = load_split()
    print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)}")
    print("任務D：RH=4維特徵(無擴增) + LH=4維特徵(無篩選擴增)，疊加測試\n")

    t_start = time.time()
    rows = []
    # 記住每手每個種子訓練好的模型 + 該種子對應的 transition_prior，供最後 ensemble 使用
    trained = {"RH": {}, "LH": {}}

    for hand_name, cfg in hand_map.items():
        channel, hand_side, augment = cfg["channel"], cfg["side"], cfg["augment"]
        keep_names = FEATURE4[hand_name]
        num_features = num_features_for(keep_names)

        base_train_full = collect_piece_sequences(train_files, channel)
        base_val_full = collect_piece_sequences(val_files, channel)
        test_pieces_map_full = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

        val_pieces = select_features(base_val_full, keep_names)
        test_pieces_map = {c: select_features(tp, keep_names) for c, tp in test_pieces_map_full.items()}

        for seed in SEEDS:
            train_pieces_full = list(base_train_full)
            if augment:
                aug_raw = augment_data_markov.build_augmentation_pieces(
                    hand_side, base_train_full, min_freq=0.0, seed=seed,
                )
                aug_pieces_full = augment_data_markov.to_engineered_feature_pieces(aug_raw)
                train_pieces_full = train_pieces_full + aug_pieces_full
            train_pieces = select_features(train_pieces_full, keep_names)

            tag = f"{hand_name.lower()}_feat4_seed{seed}"
            t0 = time.time()
            model = train_one(train_pieces, val_pieces, num_features, tag, seed)
            print(f"[{hand_name}/seed{seed}] 訓練完成（{num_features}維，含擴增={augment}，"
                  f"訓練曲數={len(train_pieces)}），耗時{time.time() - t0:.0f}s 累計{time.time() - t_start:.0f}s")

            transition_prior = build_transition_prior_for(hand_side, base_train_full, augment, seed)
            trained[hand_name][seed] = {"model": model, "prior": transition_prior}

            raw_policy = DecodePolicy(use_hybrid=False)
            ifr_best_config, _ = ifr_recommend_decode_config(
                model, val_pieces, hand_side=hand_side, transition_log_prior=transition_prior,
                predict_fn=ifr_predict_piece_probs,
            )
            ifr_hybrid_policy = DecodePolicy(
                use_hybrid=True, soft_log_penalty=ifr_best_config.soft_log_penalty,
                apply_soft_rules=ifr_best_config.apply_soft_rules, transition_weight=ifr_best_config.transition_weight,
            )
            val_raw = ifr_evaluate_with_policy(model, val_pieces, hand_side, raw_policy)
            val_hybrid = ifr_evaluate_with_policy(model, val_pieces, hand_side, ifr_hybrid_policy, transition_prior)
            chosen = ifr_hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy

            for composer, tp in test_pieces_map.items():
                if not tp:
                    continue
                metrics = ifr_evaluate_with_policy(model, tp, hand_side, chosen, transition_prior)
                print(f"[{hand_name}/seed{seed}] {composer}: IFR-hybrid GM={metrics['gm']:.4f} "
                      f"samples={metrics['samples']} strategy={metrics['strategy']}")
                rows.append({"hand": hand_name, "seed": seed, "composer": composer,
                             "num_features": num_features, "ifr_hybrid_gm": metrics["gm"],
                             "samples": metrics["samples"], "strategy": metrics["strategy"]})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "final_multiseed.csv"), index=False)

    print("\n=== 3種子逐手加權平均 IFR-hybrid GM ===")
    for hand, sub in df.groupby("hand"):
        for seed, s2 in sub.groupby("seed"):
            w = float((s2["ifr_hybrid_gm"] * s2["samples"]).sum() / s2["samples"].sum())
            print(f"{hand}/seed{seed}: {w:.4%}")

    print("\n=== 兩手合併加權平均（依種子） ===")
    pooled_by_seed = {}
    for seed, sub in df.groupby("seed"):
        w = float((sub["ifr_hybrid_gm"] * sub["samples"]).sum() / sub["samples"].sum())
        pooled_by_seed[seed] = w
        print(f"seed{seed}: {w:.4%}")
    mean_pooled = float(np.mean(list(pooled_by_seed.values())))
    std_pooled = float(np.std(list(pooled_by_seed.values())))
    print(f"3種子平均: {mean_pooled:.4%} ± {std_pooled*100:.2f}pt")

    # ---------------- Ensemble（3模型平均 softmax 再解碼）----------------
    print("\n=== 建立 3 模型 ensemble（跟 build_ensemble_production_checkpoint.py 同技法）===")
    ens_rows = []
    for hand_name, cfg in hand_map.items():
        channel, hand_side, augment = cfg["channel"], cfg["side"], cfg["augment"]
        keep_names = FEATURE4[hand_name]
        num_features = num_features_for(keep_names)

        input_tensor = layers.Input(shape=(None, num_features))
        tower_outputs = [trained[hand_name][seed]["model"](input_tensor) for seed in SEEDS]
        averaged = layers.Average()(tower_outputs)
        ens_model = Model(inputs=input_tensor, outputs=averaged, name=f"{hand_name.lower()}_feat4_ensemble3")
        ens_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        ens_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_feat4_ensemble3.keras")
        ens_model.save(ens_path)
        ens_model = tf.keras.models.load_model(ens_path)  # 驗證存讀檔行為一致

        avg_prior = np.mean([trained[hand_name][seed]["prior"] for seed in SEEDS], axis=0)

        base_val_full = collect_piece_sequences(val_files, channel)
        val_pieces = select_features(base_val_full, keep_names)
        test_pieces_map_full = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}
        test_pieces_map = {c: select_features(tp, keep_names) for c, tp in test_pieces_map_full.items()}

        raw_policy = DecodePolicy(use_hybrid=False)
        ifr_best_config, _ = ifr_recommend_decode_config(
            ens_model, val_pieces, hand_side=hand_side, transition_log_prior=avg_prior,
            predict_fn=ifr_predict_piece_probs,
        )
        ifr_hybrid_policy = DecodePolicy(
            use_hybrid=True, soft_log_penalty=ifr_best_config.soft_log_penalty,
            apply_soft_rules=ifr_best_config.apply_soft_rules, transition_weight=ifr_best_config.transition_weight,
        )
        val_raw = ifr_evaluate_with_policy(ens_model, val_pieces, hand_side, raw_policy)
        val_hybrid = ifr_evaluate_with_policy(ens_model, val_pieces, hand_side, ifr_hybrid_policy, avg_prior)
        chosen = ifr_hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy

        for composer, tp in test_pieces_map.items():
            if not tp:
                continue
            metrics = ifr_evaluate_with_policy(ens_model, tp, hand_side, chosen, avg_prior)
            print(f"[ENSEMBLE/{hand_name}] {composer}: GM={metrics['gm']:.4f} samples={metrics['samples']}")
            ens_rows.append({"hand": hand_name, "composer": composer, "ensemble_gm": metrics["gm"],
                              "samples": metrics["samples"], "strategy": metrics["strategy"]})

    ens_df = pd.DataFrame(ens_rows)
    ens_df.to_csv(os.path.join(output_dir, "ensemble_test_results.csv"), index=False)
    ens_overall = float((ens_df["ensemble_gm"] * ens_df["samples"]).sum() / ens_df["samples"].sum())
    print(f"\n=== Ensemble 兩手合併加權平均 IFR-hybrid GM: {ens_overall:.4%} ===")

    print(f"\n總耗時 {time.time() - t_start:.0f}s。完成。")
    print(f"\n[總結] 3種子平均: {mean_pooled:.4%} ± {std_pooled*100:.2f}pt | Ensemble: {ens_overall:.4%}")
    print("對照：今日production基準 3種子平均 68.23% ± 0.57pt | Ensemble 68.29%")


if __name__ == "__main__":
    main()
