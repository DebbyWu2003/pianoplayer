"""Task 2：把 hybrid Viterbi 解碼裡 PianoPlayer 的物理規則換成論文 IFR 規則
（見 ifr_rules.py），比較 GM／違規數／IFR 是否比 PianoPlayer 版本（baseline，
bilstm_new.py + pig_pipeline.viterbi_hybrid_decode）更好。

直接載入 bilstm_new.py 已訓練好的 checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras
（BiLSTM 分類器本身跟解碼規則無關，重用同一個已訓練模型可以把「換了哪一種解碼規則」
這個變數完全隔離出來，不受重新訓練的隨機性干擾，也省下重跑訓練的時間），只重做
「驗證集搜尋解碼參數 → 測試集評估」這一段，分別用：
    (a) 原始 PianoPlayer 規則（pig_pipeline，經 bilstm_common 既有函式，等同重現
        bilstm_new.py 當初的 baseline 數字）
    (b) 論文 IFR 規則（ifr_rules.py）
兩者的 raw baseline（未套用任何 hybrid 規則的模型輸出）完全相同，因為用的是同一個
模型，差異只會出現在 hybrid 解碼欄位。額外用論文自己的 IFR 指標（ifr_rules.compute_ifr_for_pieces）
量測兩種規則各自把「不可彈奏比例」壓到多低，這是論文原本最重視的目標，GM 只是
本次比較的次要指標。不修改 pig_pipeline.py / bilstm_common.py / bilstm_new.py。
"""

import glob
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix

from bilstm_common import (
    DecodePolicy,
    evaluate_with_policy,
    policy_to_config,
    predict_with_policy,
    save_and_analyze_results,
    save_csv_safe,
    tune_hand_decode_config,
)
from ifr_rules import compute_ifr_for_pieces, ifr_count_constraint_violations, ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import build_transition_prior, collect_piece_sequences, general_match_rate, split_train_val_by_piece, tolerance_match_rate

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ==========================================
# 設定：train/val 切分需與 bilstm_new.py 完全一致，才能重現同一批已訓練模型
# 當初看到的驗證/測試資料。
# ==========================================
folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
source_checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_bilstm_hybrid")
output_dir = os.path.join(os.getcwd(), "outputs_bilstm_ifr_hybrid")
checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_bilstm_ifr_hybrid")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(checkpoint_dir, exist_ok=True)

VAL_RATIO = 0.15
VAL_SEED = 42
MIN_HYBRID_GM_MARGIN = 0.002

train_ids = set(range(31, 151))
test_ids_map = {
    "Bach": set(range(1, 11)),
    "Mozart": set(range(11, 21)),
    "Chopin": set(range(21, 31)),
}

hand_map = {
    "RH": {"channel": 0, "side": "right"},
    "LH": {"channel": 1, "side": "left"},
}


def ifr_predict_piece_probs(model, piece):
    probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0]
    return probs[: len(piece.y)]


def ifr_decode_piece(probs, piece, hand_side, policy: DecodePolicy, transition_log_prior=None):
    if policy.use_hybrid:
        return ifr_viterbi_hybrid_decode(
            probs,
            piece.events,
            hand_side=hand_side,
            decode_config=policy_to_config(policy),
            transition_log_prior=transition_log_prior,
        )
    return np.argmax(probs, axis=1)


def ifr_predict_with_policy(model, pieces, hand_side, policy, transition_log_prior=None):
    all_y, all_pred = [], []
    for piece in pieces:
        probs = ifr_predict_piece_probs(model, piece)
        all_y.append(piece.y)
        all_pred.append(ifr_decode_piece(probs, piece, hand_side, policy, transition_log_prior))
    if not all_y:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(all_y), np.concatenate(all_pred)


def ifr_evaluate_with_policy(model, pieces, hand_side, policy, transition_log_prior=None):
    if not pieces:
        return {"gm": 0.0, "tol1": 0.0, "violations": 0, "hard_violations": 0, "soft_violations": 0, "samples": 0, "strategy": policy.label()}

    all_y, all_pred = [], []
    violations = hard_violations = soft_violations = 0
    for piece in pieces:
        probs = ifr_predict_piece_probs(model, piece)
        pred = ifr_decode_piece(probs, piece, hand_side, policy, transition_log_prior)
        all_y.append(piece.y)
        all_pred.append(pred)
        violations += ifr_count_constraint_violations(pred, piece.events, hand_side=hand_side)
        hard_violations += ifr_count_constraint_violations(pred, piece.events, hand_side=hand_side, severity="hard")
        soft_violations += ifr_count_constraint_violations(pred, piece.events, hand_side=hand_side, severity="soft")

    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_pred)
    return {
        "gm": general_match_rate(y_true, y_pred),
        "tol1": tolerance_match_rate(y_true, y_pred, tolerance=1),
        "violations": violations,
        "hard_violations": hard_violations,
        "soft_violations": soft_violations,
        "samples": int(len(y_true)),
        "strategy": policy.label(),
    }


def ifr_tune_hand_decode_config(model, val_pieces, hand_side, transition_log_prior):
    if not val_pieces:
        from pig_pipeline import HybridDecodeConfig

        return HybridDecodeConfig(soft_log_penalty=-2.5), pd.DataFrame()
    return ifr_recommend_decode_config(
        model, val_pieces, hand_side=hand_side, transition_log_prior=transition_log_prior, predict_fn=ifr_predict_piece_probs
    )


# ==========================================
# 主程序
# ==========================================
all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
train_files_all: list[str] = []
test_files_map = {k: [] for k in test_ids_map}

for file_path in all_files:
    file_name = os.path.basename(file_path)
    try:
        piece_id = int(file_name.split("-")[0])
    except (ValueError, IndexError):
        continue
    if piece_id in train_ids:
        train_files_all.append(file_path)
    else:
        for composer, ids in test_ids_map.items():
            if piece_id in ids:
                test_files_map[composer].append(file_path)
                break

train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=VAL_SEED)
print(f"訓練曲目檔案: {len(train_files)} | 驗證曲目檔案: {len(val_files)}")
print("Task 2 實驗：重用 bilstm_new.py 已訓練模型，只比較 PianoPlayer 規則 vs 論文 IFR 規則的 hybrid 解碼。")

summary_rows: list[dict] = []
ifr_metric_rows: list[dict] = []

for hand_name, hand_cfg in hand_map.items():
    hand_channel = hand_cfg["channel"]
    hand_side = hand_cfg["side"]

    model_path = os.path.join(source_checkpoint_dir, f"{hand_name.lower()}_bilstm_full.keras")
    if not os.path.exists(model_path):
        print(f"警告: 找不到 {model_path}，請先執行 bilstm_new.py 產生 baseline 模型。略過 {hand_name}。")
        continue

    print("\n==============================")
    print(f"{hand_name}: 載入已訓練模型 {model_path}")
    model = tf.keras.models.load_model(model_path)

    train_pieces = collect_piece_sequences(train_files, hand_channel)
    val_pieces = collect_piece_sequences(val_files, hand_channel)
    train_transition_prior = build_transition_prior(train_pieces)

    # --- (a) PianoPlayer 規則：重現 bilstm_new.py 當初的 baseline 選策略邏輯 ---
    pp_best_config, pp_sweep_df = tune_hand_decode_config(model, val_pieces, hand_side, train_transition_prior)
    pp_hybrid_policy = DecodePolicy(
        use_hybrid=True,
        soft_log_penalty=pp_best_config.soft_log_penalty,
        apply_soft_rules=pp_best_config.apply_soft_rules,
        transition_weight=pp_best_config.transition_weight,
    )
    raw_policy = DecodePolicy(use_hybrid=False)
    pp_val_raw = evaluate_with_policy(model, val_pieces, hand_side, raw_policy)
    pp_val_hybrid = evaluate_with_policy(model, val_pieces, hand_side, pp_hybrid_policy, train_transition_prior)
    pp_chosen = pp_hybrid_policy if pp_val_hybrid["gm"] >= pp_val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy

    # --- (b) 論文 IFR 規則：換 ifr_rules 的搜尋/解碼函式 ---
    ifr_best_config, ifr_sweep_df = ifr_tune_hand_decode_config(model, val_pieces, hand_side, train_transition_prior)
    ifr_hybrid_policy = DecodePolicy(
        use_hybrid=True,
        soft_log_penalty=ifr_best_config.soft_log_penalty,
        apply_soft_rules=ifr_best_config.apply_soft_rules,
        transition_weight=ifr_best_config.transition_weight,
    )
    ifr_val_raw = ifr_evaluate_with_policy(model, val_pieces, hand_side, raw_policy)
    ifr_val_hybrid = ifr_evaluate_with_policy(model, val_pieces, hand_side, ifr_hybrid_policy, train_transition_prior)
    ifr_chosen = ifr_hybrid_policy if ifr_val_hybrid["gm"] >= ifr_val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy

    save_csv_safe(pp_sweep_df, os.path.join(output_dir, f"{hand_name.lower()}_pianoplayer_decode_sweep.csv"))
    save_csv_safe(ifr_sweep_df, os.path.join(output_dir, f"{hand_name.lower()}_ifr_decode_sweep.csv"))

    print(
        f"{hand_name} 驗證集 | raw GM={pp_val_raw['gm']:.4f} "
        f"| PianoPlayer-hybrid GM={pp_val_hybrid['gm']:.4f}（選用={pp_chosen.label()}） "
        f"| IFR-hybrid GM={ifr_val_hybrid['gm']:.4f}（選用={ifr_chosen.label()}）"
    )

    print(f"\n{hand_name} 測試結果 (Bach / Mozart / Chopin)")
    for composer, files in test_files_map.items():
        test_pieces = collect_piece_sequences(files, hand_channel)
        if not test_pieces:
            print(f"{composer}: 無測試資料")
            continue

        raw_metrics = evaluate_with_policy(model, test_pieces, hand_side, raw_policy)
        pp_metrics = evaluate_with_policy(model, test_pieces, hand_side, pp_chosen, train_transition_prior)
        ifr_metrics = ifr_evaluate_with_policy(model, test_pieces, hand_side, ifr_chosen, train_transition_prior)

        # 論文自己的 IFR 指標：分別量測三種解碼輸出各自的「不可彈奏比例」
        _, raw_pred = predict_with_policy(model, test_pieces, hand_side, raw_policy)
        _, pp_pred = predict_with_policy(model, test_pieces, hand_side, pp_chosen, train_transition_prior)
        _, ifr_pred = ifr_predict_with_policy(model, test_pieces, hand_side, ifr_chosen, train_transition_prior)
        # 依曲目切回各自的 y 長度，供 compute_ifr_for_pieces 逐曲比對
        splits = np.cumsum([len(p.y) for p in test_pieces])[:-1]
        raw_pred_by_piece = np.split(raw_pred, splits)
        pp_pred_by_piece = np.split(pp_pred, splits)
        ifr_pred_by_piece = np.split(ifr_pred, splits)

        gt_ifr = compute_ifr_for_pieces(test_pieces, hand_side)
        raw_ifr = compute_ifr_for_pieces(test_pieces, hand_side, fingering_override=raw_pred_by_piece)
        pp_ifr = compute_ifr_for_pieces(test_pieces, hand_side, fingering_override=pp_pred_by_piece)
        ifr_ifr = compute_ifr_for_pieces(test_pieces, hand_side, fingering_override=ifr_pred_by_piece)

        print(
            f"{composer}: raw GM={raw_metrics['gm']:.4f} | PianoPlayer-hybrid GM={pp_metrics['gm']:.4f} "
            f"(Δ{pp_metrics['gm'] - raw_metrics['gm']:+.4f}) | IFR-hybrid GM={ifr_metrics['gm']:.4f} "
            f"(Δ{ifr_metrics['gm'] - raw_metrics['gm']:+.4f}) "
            f"|| IFR%: GT={gt_ifr['ifr']:.4f} raw={raw_ifr['ifr']:.4f} "
            f"PianoPlayer={pp_ifr['ifr']:.4f} IFR規則={ifr_ifr['ifr']:.4f}"
        )

        ifr_metric_rows.append(
            {
                "hand": hand_name,
                "composer": composer,
                "ground_truth_ifr": gt_ifr["ifr"],
                "raw_ifr": raw_ifr["ifr"],
                "pianoplayer_hybrid_ifr": pp_ifr["ifr"],
                "ifr_rule_hybrid_ifr": ifr_ifr["ifr"],
            }
        )

        for rule_name, metrics_pair, y_pred_flat, policy_for_plot, prior_for_plot in (
            ("raw", raw_metrics, raw_pred, raw_policy, None),
            ("pianoplayer_hybrid", pp_metrics, pp_pred, pp_chosen, train_transition_prior),
            ("ifr_hybrid", ifr_metrics, ifr_pred, ifr_chosen, train_transition_prior),
        ):
            cm_path = os.path.join(output_dir, f"{hand_name.lower()}_{composer.lower()}_{rule_name}_confusion_matrix.png")
            save_and_analyze_results(np.concatenate([p.y for p in test_pieces]), y_pred_flat, hand_name, composer, cm_path, rule_name)
            cm = confusion_matrix(np.concatenate([p.y for p in test_pieces]), y_pred_flat)
            acc_by_finger = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
            summary_rows.append(
                {
                    "hand": hand_name,
                    "composer": composer,
                    "rule": rule_name,
                    "strategy": metrics_pair["strategy"],
                    "gm": float(metrics_pair["gm"]),
                    "tol1": float(metrics_pair["tol1"]),
                    "samples": int(metrics_pair["samples"]),
                    "violations": int(metrics_pair["violations"]),
                    "hard_violations": int(metrics_pair["hard_violations"]),
                    "soft_violations": int(metrics_pair["soft_violations"]),
                    "acc_finger_1": float(acc_by_finger[0]) if len(acc_by_finger) > 0 else 0.0,
                    "acc_finger_2": float(acc_by_finger[1]) if len(acc_by_finger) > 1 else 0.0,
                    "acc_finger_3": float(acc_by_finger[2]) if len(acc_by_finger) > 2 else 0.0,
                    "acc_finger_4": float(acc_by_finger[3]) if len(acc_by_finger) > 3 else 0.0,
                    "acc_finger_5": float(acc_by_finger[4]) if len(acc_by_finger) > 4 else 0.0,
                    "confusion_matrix_path": cm_path,
                }
            )

    # 存下這一手最終選用的兩套解碼策略，供後續 infer_fingering.py 之類的腳本重現
    import json

    with open(os.path.join(checkpoint_dir, f"{hand_name.lower()}_decode_policies.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "pianoplayer": {
                    "soft_log_penalty": pp_chosen.soft_log_penalty,
                    "transition_weight": pp_chosen.transition_weight,
                    "use_hybrid": pp_chosen.use_hybrid,
                },
                "ifr": {
                    "soft_log_penalty": ifr_chosen.soft_log_penalty,
                    "transition_weight": ifr_chosen.transition_weight,
                    "use_hybrid": ifr_chosen.use_hybrid,
                },
            },
            f,
            indent=2,
        )

if summary_rows:
    results_df = pd.DataFrame(summary_rows)
    results_csv = save_csv_safe(results_df, os.path.join(output_dir, "test_results_pianoplayer_vs_ifr.csv"))
    print(f"\n結果已存檔: {results_csv}")

    for rule_name in ("raw", "pianoplayer_hybrid", "ifr_hybrid"):
        sub = results_df[results_df["rule"] == rule_name]
        if len(sub):
            weighted_gm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
            total_hard = int(sub["hard_violations"].sum())
            print(f"=== {rule_name} 加權平均 GM: {weighted_gm:.4f} | 總 HARD 違規數: {total_hard} ===")

if ifr_metric_rows:
    ifr_df = pd.DataFrame(ifr_metric_rows)
    ifr_csv = save_csv_safe(ifr_df, os.path.join(output_dir, "ifr_metric_comparison.csv"))
    print(f"IFR 指標比較已存檔: {ifr_csv}")

print("\n所有工作已完成！")
