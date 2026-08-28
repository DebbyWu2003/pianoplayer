"""消融實驗：BiLSTM 分類器不變，只換 hybrid Viterbi 解碼所用的規則來源，比較

    1) 僅 PianoPlayer 物理規則（baseline，`pig_pipeline.transition_rule_severity`）
    2) 僅論文 IFR Table 1 規則（`ifr_rules.ifr_transition_rule_severity`，已於
       2026-08-12 的 `ifr_experiment_report_2026-08-12.md` 驗證過 GM 66.44%→67.97%）
    3) 兩者合併（`combined_rules.combined_transition_rule_severity`：非和弦時取兩份
       規則嚴重度較高者，和弦沿用 PianoPlayer 邏輯，見 combined_rules.py 檔頭）

並在此基礎上嘗試「能否讓 IFR-hybrid 更進一步」：對 IFR-only 與合併規則各自額外跑
一輪更細的解碼超參數搜尋（finegrid：transition_weight 用 0.1 為間距，soft_log_penalty
補上 -0.5/-1.25/-1.75/-3.5 等原本粗網格沒掃到的值）與一份量級感知的方向先驗
（richprior：`combined_rules.direction_bucket_v2`，在原本「左移/同位/右移/同和弦」
之外，多區分「大跳（半音差>=6）」與「小步（半音差1~5）」）。

直接載入 bilstm_new.py 已訓練好的 checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras
（同一顆已訓練模型，不重新訓練，把「規則來源」這個變數完全隔離出來），train/val 切分
與 bilstm_ifr_hybrid.py 完全一致，才能重現同一批驗證/測試資料。不修改
pig_pipeline.py / bilstm_common.py / bilstm_new.py / ifr_rules.py / bilstm_ifr_hybrid.py。
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

from bilstm_common import predict_piece_probs, save_and_analyze_results, save_csv_safe
from combined_rules import (
    N_DIRECTION_BUCKETS_V2,
    build_transition_prior_generic,
    combined_transition_rule_severity,
    direction_bucket_v2,
    generic_count_constraint_violations,
    generic_recommend_decode_config,
    generic_viterbi_hybrid_decode,
)
from ifr_rules import compute_ifr_for_pieces, ifr_transition_rule_severity
from pig_pipeline import (
    HybridDecodeConfig,
    collect_piece_sequences,
    direction_bucket,
    general_match_rate,
    split_train_val_by_piece,
    tolerance_match_rate,
    transition_rule_severity,
)

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ==========================================
# 設定：train/val 切分需與 bilstm_new.py / bilstm_ifr_hybrid.py 完全一致
# ==========================================
folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
source_checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_bilstm_hybrid")
output_dir = os.path.join(os.getcwd(), "outputs_bilstm_rule_ablation")
checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_bilstm_rule_ablation")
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

DEFAULT_SOFT_PENALTIES = (0.0, -1.0, -1.5, -2.0, -2.5, -3.0, -4.0)
DEFAULT_TRANSITION_WEIGHTS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
FINE_SOFT_PENALTIES = (0.0, -0.5, -1.0, -1.25, -1.5, -1.75, -2.0, -2.5, -3.0, -3.5, -4.0)
FINE_TRANSITION_WEIGHTS = tuple(round(x, 2) for x in np.arange(0.0, 1.51, 0.1))

# 每一個 arm：(severity_fn, bucket_fn, n_buckets, soft_penalties, transition_weights)
ARM_SPECS: dict[str, dict] = {
    "pianoplayer": dict(
        severity_fn=transition_rule_severity,
        bucket_fn=direction_bucket,
        n_buckets=4,
        soft_penalties=DEFAULT_SOFT_PENALTIES,
        transition_weights=DEFAULT_TRANSITION_WEIGHTS,
    ),
    "ifr": dict(
        severity_fn=ifr_transition_rule_severity,
        bucket_fn=direction_bucket,
        n_buckets=4,
        soft_penalties=DEFAULT_SOFT_PENALTIES,
        transition_weights=DEFAULT_TRANSITION_WEIGHTS,
    ),
    "combined": dict(
        severity_fn=combined_transition_rule_severity,
        bucket_fn=direction_bucket,
        n_buckets=4,
        soft_penalties=DEFAULT_SOFT_PENALTIES,
        transition_weights=DEFAULT_TRANSITION_WEIGHTS,
    ),
    "ifr_finegrid": dict(
        severity_fn=ifr_transition_rule_severity,
        bucket_fn=direction_bucket,
        n_buckets=4,
        soft_penalties=FINE_SOFT_PENALTIES,
        transition_weights=FINE_TRANSITION_WEIGHTS,
    ),
    "ifr_richprior": dict(
        severity_fn=ifr_transition_rule_severity,
        bucket_fn=direction_bucket_v2,
        n_buckets=N_DIRECTION_BUCKETS_V2,
        soft_penalties=FINE_SOFT_PENALTIES,
        transition_weights=FINE_TRANSITION_WEIGHTS,
    ),
    "combined_finegrid": dict(
        severity_fn=combined_transition_rule_severity,
        bucket_fn=direction_bucket,
        n_buckets=4,
        soft_penalties=FINE_SOFT_PENALTIES,
        transition_weights=FINE_TRANSITION_WEIGHTS,
    ),
    "combined_richprior": dict(
        severity_fn=combined_transition_rule_severity,
        bucket_fn=direction_bucket_v2,
        n_buckets=N_DIRECTION_BUCKETS_V2,
        soft_penalties=FINE_SOFT_PENALTIES,
        transition_weights=FINE_TRANSITION_WEIGHTS,
    ),
}


def decode_arm(probs, piece, hand_side, use_hybrid, config, spec, prior):
    if not use_hybrid:
        return np.argmax(probs, axis=1)
    return generic_viterbi_hybrid_decode(
        probs,
        piece.events,
        hand_side=hand_side,
        decode_config=config,
        severity_fn=spec["severity_fn"],
        transition_log_prior=prior,
        bucket_fn=spec["bucket_fn"],
    )


def evaluate_arm(model, pieces, hand_side, use_hybrid, config, spec, prior):
    if not pieces:
        return {"gm": 0.0, "tol1": 0.0, "violations": 0, "hard_violations": 0, "soft_violations": 0, "samples": 0}, None

    all_y, all_pred = [], []
    violations = hard_violations = soft_violations = 0
    for piece in pieces:
        probs = predict_piece_probs(model, piece)
        pred = decode_arm(probs, piece, hand_side, use_hybrid, config, spec, prior)
        all_y.append(piece.y)
        all_pred.append(pred)
        violations += generic_count_constraint_violations(pred, piece.events, hand_side=hand_side, severity_fn=spec["severity_fn"])
        hard_violations += generic_count_constraint_violations(
            pred, piece.events, hand_side=hand_side, severity_fn=spec["severity_fn"], severity="hard"
        )
        soft_violations += generic_count_constraint_violations(
            pred, piece.events, hand_side=hand_side, severity_fn=spec["severity_fn"], severity="soft"
        )

    y_true = np.concatenate(all_y)
    y_pred = np.concatenate(all_pred)
    metrics = {
        "gm": general_match_rate(y_true, y_pred),
        "tol1": tolerance_match_rate(y_true, y_pred, tolerance=1),
        "violations": violations,
        "hard_violations": hard_violations,
        "soft_violations": soft_violations,
        "samples": int(len(y_true)),
    }
    return metrics, y_pred


def tune_arm(model, val_pieces, hand_side, spec, prior):
    """驗證集搜尋該 arm 的最佳解碼超參數，回傳 (chosen_config_or_None, sweep_df)。
    chosen_config 為 None 表示驗證集判定 hybrid 沒有明顯優勢，退回 raw。"""
    if not val_pieces:
        return None, pd.DataFrame()

    best_config, sweep_df = generic_recommend_decode_config(
        model,
        val_pieces,
        hand_side=hand_side,
        severity_fn=spec["severity_fn"],
        transition_log_prior=prior,
        bucket_fn=spec["bucket_fn"],
        soft_penalties=spec["soft_penalties"],
        transition_weights=spec["transition_weights"],
        predict_fn=predict_piece_probs,
    )
    hybrid_metrics, _ = evaluate_arm(model, val_pieces, hand_side, True, best_config, spec, prior)
    raw_metrics, _ = evaluate_arm(model, val_pieces, hand_side, False, best_config, spec, prior)
    if hybrid_metrics["gm"] >= raw_metrics["gm"] + MIN_HYBRID_GM_MARGIN:
        return best_config, sweep_df
    return None, sweep_df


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
print(f"消融實驗 arms: {list(ARM_SPECS)}")

summary_rows: list[dict] = []
ifr_metric_rows: list[dict] = []
chosen_policies: dict[str, dict] = {}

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

    prior_default = build_transition_prior_generic(train_pieces, bucket_fn=direction_bucket, n_buckets=4)
    prior_v2 = build_transition_prior_generic(train_pieces, bucket_fn=direction_bucket_v2, n_buckets=N_DIRECTION_BUCKETS_V2)
    prior_by_name = {"default": prior_default, "v2": prior_v2}

    hand_policies: dict[str, dict] = {}

    for arm_name, spec in ARM_SPECS.items():
        prior = prior_v2 if spec["bucket_fn"] is direction_bucket_v2 else prior_default
        chosen_config, sweep_df = tune_arm(model, val_pieces, hand_side, spec, prior)
        save_csv_safe(sweep_df, os.path.join(output_dir, f"{hand_name.lower()}_{arm_name}_decode_sweep.csv"))

        use_hybrid = chosen_config is not None
        eval_config = chosen_config if use_hybrid else HybridDecodeConfig(soft_log_penalty=-2.5)
        val_metrics, _ = evaluate_arm(model, val_pieces, hand_side, use_hybrid, eval_config, spec, prior)
        label = "raw" if not use_hybrid else f"hybrid(p={eval_config.soft_log_penalty},tw={eval_config.transition_weight})"
        print(f"{hand_name} [{arm_name}] 驗證集 GM={val_metrics['gm']:.4f} 選用={label}")

        hand_policies[arm_name] = {
            "use_hybrid": use_hybrid,
            "soft_log_penalty": eval_config.soft_log_penalty if use_hybrid else None,
            "transition_weight": eval_config.transition_weight if use_hybrid else None,
            "bucket_fn": "v2" if spec["bucket_fn"] is direction_bucket_v2 else "default",
        }

        print(f"\n{hand_name} [{arm_name}] 測試結果 (Bach / Mozart / Chopin)")
        pred_by_piece_all_composers: dict[str, list[np.ndarray]] = {}
        for composer, files in test_files_map.items():
            test_pieces = collect_piece_sequences(files, hand_channel)
            if not test_pieces:
                print(f"{composer}: 無測試資料")
                continue

            test_metrics, y_pred_flat = evaluate_arm(model, test_pieces, hand_side, use_hybrid, eval_config, spec, prior)
            splits = np.cumsum([len(p.y) for p in test_pieces])[:-1]
            pred_by_piece = np.split(y_pred_flat, splits)
            pred_by_piece_all_composers[composer] = (test_pieces, pred_by_piece)

            gt_ifr = compute_ifr_for_pieces(test_pieces, hand_side)
            pred_ifr = compute_ifr_for_pieces(test_pieces, hand_side, fingering_override=pred_by_piece)

            print(
                f"{composer}: GM={test_metrics['gm']:.4f} | HARD違規={test_metrics['hard_violations']} "
                f"| SOFT違規={test_metrics['soft_violations']} || 論文IFR%: GT={gt_ifr['ifr']:.4f} 預測={pred_ifr['ifr']:.4f}"
            )

            ifr_metric_rows.append(
                {
                    "hand": hand_name,
                    "arm": arm_name,
                    "composer": composer,
                    "ground_truth_ifr": gt_ifr["ifr"],
                    "predicted_ifr": pred_ifr["ifr"],
                }
            )

            y_true_all = np.concatenate([p.y for p in test_pieces])
            cm_path = os.path.join(output_dir, f"{hand_name.lower()}_{composer.lower()}_{arm_name}_confusion_matrix.png")
            save_and_analyze_results(y_true_all, y_pred_flat, hand_name, composer, cm_path, arm_name)

            summary_rows.append(
                {
                    "hand": hand_name,
                    "arm": arm_name,
                    "composer": composer,
                    "strategy": label,
                    "gm": float(test_metrics["gm"]),
                    "tol1": float(test_metrics["tol1"]),
                    "samples": int(test_metrics["samples"]),
                    "violations": int(test_metrics["violations"]),
                    "hard_violations": int(test_metrics["hard_violations"]),
                    "soft_violations": int(test_metrics["soft_violations"]),
                }
            )

    chosen_policies[hand_name] = hand_policies

with open(os.path.join(checkpoint_dir, "decode_policies.json"), "w", encoding="utf-8") as f:
    json.dump(chosen_policies, f, indent=2)

if summary_rows:
    results_df = pd.DataFrame(summary_rows)
    results_csv = save_csv_safe(results_df, os.path.join(output_dir, "test_results_rule_ablation.csv"))
    print(f"\n結果已存檔: {results_csv}")

    print("\n=== 加權平均 GM／總違規數（依 arm）===")
    for arm_name in ARM_SPECS:
        sub = results_df[results_df["arm"] == arm_name]
        if len(sub):
            weighted_gm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
            total_hard = int(sub["hard_violations"].sum())
            total_soft = int(sub["soft_violations"].sum())
            print(f"{arm_name:>20s}: 加權GM={weighted_gm:.4%} | HARD={total_hard} | SOFT={total_soft}")

if ifr_metric_rows:
    ifr_df = pd.DataFrame(ifr_metric_rows)
    ifr_csv = save_csv_safe(ifr_df, os.path.join(output_dir, "ifr_metric_comparison.csv"))
    print(f"論文 IFR 指標比較已存檔: {ifr_csv}")

print("\n所有工作已完成！")
