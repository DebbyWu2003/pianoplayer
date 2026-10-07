"""後續建議選項1（2026-10-02）：把「RH無擴增、LH有擴增」混合設定的3個種子，
做成一個 ensemble（平均3個模型的預測機率再解碼），而不是只挑單一種子。

背景
----
`docs/feature_search_and_augmentation_v2_2026-10-01.md` 追加驗證章節已經確認
「混合設定」（RH用`baseline_10feat_noaug`、LH用`aug_markov_nofilter`）是目前
驗證過最好的正式管線候選，3個種子（42/43/44）的兩手合併IFR-hybrid GM分別是
67.46%／68.40%／68.83%，平均68.23%±0.57pt。這支腳本不重新訓練，直接載入
`aug_markov_nofilter_ifr.py`已經存好的6個checkpoint（RH baseline x3 + LH aug
x3），用「平均3個模型的softmax輸出」取代「只挑一個種子」，看能不能把種子
噪訊磨平、甚至小幅提升。

方法
----
- RH：載入`checkpoints_aug_markov_nofilter_ifr/baseline_10feat_noaug_rh_seed{42,43,44}.weights.h5`
  三個模型，對每個測試音符取三者softmax的算術平均，再用IFR hybrid Viterbi解碼。
  transition_prior用真實訓練集（無擴增，三個種子資料相同）算一次即可。
- LH：載入對應的`aug_markov_nofilter_lh_seed{42,43,44}.weights.h5`三個模型，
  同樣平均softmax。因為LH訓練時三個種子各自疊加了不同次隨機生成的合成曲目
  （`build_augmentation_pieces(..., seed=seed)`），transition_prior也依樣重算
  三次後取平均（log機率平均），盡量忠實還原訓練時的解碼情境。
- 解碼超參數（soft_log_penalty/transition_weight）在驗證集上對ensemble重新
  搜尋一次（不是直接套用某個單一種子選到的值），方法跟`ifr_recommend_decode_config`
  一致，只是predict_fn改成「平均3個模型」。

用法
----
  python ensemble_mixed_setting_ifr.py

輸出：outputs_ensemble_mixed_setting/test_results.csv
"""

from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

import augment_data_markov
from bilstm_common import DecodePolicy, build_full_sequence_bilstm, policy_to_config, save_csv_safe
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

source_checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_aug_markov_nofilter_ifr")
output_dir = os.path.join(os.getcwd(), "outputs_ensemble_mixed_setting")
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, SPLIT_SEED = 0.15, 42
SEEDS = [42, 43, 44]
MIN_HYBRID_GM_MARGIN = 0.002

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
# 混合設定：RH 用無擴增 baseline，LH 用無篩選擴增版本。
hand_map = {
    "RH": {"channel": 0, "side": "right", "variant": "baseline_10feat_noaug", "augment": False},
    "LH": {"channel": 1, "side": "left", "variant": "aug_markov_nofilter", "augment": True},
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


def load_ensemble_models(variant: str, hand_name: str) -> list[tf.keras.Model]:
    models = []
    for seed in SEEDS:
        m = build_full_sequence_bilstm(NUM_FEATURES)
        path = os.path.join(source_checkpoint_dir, f"{variant}_{hand_name.lower()}_seed{seed}.weights.h5")
        m.load_weights(path)
        models.append(m)
    return models


def ensemble_predict_piece_probs(models: list, piece: PieceData) -> np.ndarray:
    all_probs = [m.predict(piece.X[np.newaxis, ...], verbose=0)[0][: len(piece.y)] for m in models]
    return np.mean(all_probs, axis=0)


def ifr_decode_piece(probs, piece, hand_side, policy: DecodePolicy, transition_log_prior=None):
    if policy.use_hybrid:
        return ifr_viterbi_hybrid_decode(
            probs, piece.events, hand_side=hand_side,
            decode_config=policy_to_config(policy), transition_log_prior=transition_log_prior,
        )
    return np.argmax(probs, axis=1)


def evaluate_ensemble(models, pieces, hand_side, policy, transition_log_prior=None) -> dict:
    if not pieces:
        return {"gm": 0.0, "tol1": 0.0, "samples": 0, "strategy": policy.label()}
    all_y, all_pred = [], []
    for piece in pieces:
        probs = ensemble_predict_piece_probs(models, piece)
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


def build_mean_transition_prior(hand_side: str, base_train: list[PieceData], augment: bool) -> np.ndarray:
    if not augment:
        return build_transition_prior(base_train)
    priors = []
    for seed in SEEDS:
        aug_raw = augment_data_markov.build_augmentation_pieces(hand_side, base_train, min_freq=0.0, seed=seed)
        aug_pieces = augment_data_markov.to_engineered_feature_pieces(aug_raw)
        priors.append(build_transition_prior(base_train + aug_pieces))
    return np.mean(priors, axis=0)


def main() -> None:
    train_files, val_files, test_files_map = load_split()
    print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)}")
    print("Ensemble 混合設定：RH=baseline_10feat_noaug x3種子平均、LH=aug_markov_nofilter x3種子平均\n")

    rows = []
    for hand_name, cfg in hand_map.items():
        channel, hand_side = cfg["channel"], cfg["side"]
        variant, augment = cfg["variant"], cfg["augment"]

        base_train = collect_piece_sequences(train_files, channel)
        val_pieces = collect_piece_sequences(val_files, channel)
        test_pieces_map = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

        models = load_ensemble_models(variant, hand_name)
        transition_prior = build_mean_transition_prior(hand_side, base_train, augment)

        raw_policy = DecodePolicy(use_hybrid=False)
        ifr_best_config, _ = ifr_recommend_decode_config(
            models, val_pieces, hand_side=hand_side, transition_log_prior=transition_prior,
            predict_fn=ensemble_predict_piece_probs,
        )
        ifr_hybrid_policy = DecodePolicy(
            use_hybrid=True, soft_log_penalty=ifr_best_config.soft_log_penalty,
            apply_soft_rules=ifr_best_config.apply_soft_rules, transition_weight=ifr_best_config.transition_weight,
        )
        val_raw = evaluate_ensemble(models, val_pieces, hand_side, raw_policy)
        val_hybrid = evaluate_ensemble(models, val_pieces, hand_side, ifr_hybrid_policy, transition_prior)
        chosen = ifr_hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy
        print(f"[{hand_name}] 驗證集 raw GM={val_raw['gm']:.4f} IFR-hybrid GM={val_hybrid['gm']:.4f} "
              f"（選用={chosen.label()}）")

        for composer, tp in test_pieces_map.items():
            if not tp:
                continue
            metrics = evaluate_ensemble(models, tp, hand_side, chosen, transition_prior)
            print(f"[{hand_name}] {composer}: ensemble IFR-hybrid GM={metrics['gm']:.4f} "
                  f"samples={metrics['samples']} strategy={metrics['strategy']}")
            rows.append({
                "hand": hand_name, "composer": composer, "variant": variant,
                "ensemble_gm": metrics["gm"], "samples": metrics["samples"], "strategy": metrics["strategy"],
            })

    df = pd.DataFrame(rows)
    results_csv = save_csv_safe(df, os.path.join(output_dir, "test_results.csv"))
    print(f"\n結果已存檔: {results_csv}")

    print("\n=== 加權平均 GM（依手） ===")
    for hand, sub in df.groupby("hand"):
        w = float((sub["ensemble_gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"{hand}: ensemble IFR-hybrid GM={w:.4%}")
    overall = float((df["ensemble_gm"] * df["samples"]).sum() / df["samples"].sum())
    print(f"整體（兩手合併）: ensemble IFR-hybrid GM={overall:.4%}")


if __name__ == "__main__":
    main()
