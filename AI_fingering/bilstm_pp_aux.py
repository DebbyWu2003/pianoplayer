"""bilstm_new.py 的「PianoPlayer 建議指法當輔助特徵」版本。

背景：原本計畫是用 PianoPlayer 自己的規則式演算法對大量無標註樂譜生成弱標籤、
預訓練 BiLSTM 再用 PIG 微調。但 scripts/diagnose_pianoplayer_teacher.py 量測後
發現 PianoPlayer 原始演算法在 PIG 測試集上的 GM，每個 hand/composer 組合都比
現有 BiLSTM baseline 低 12-27 個百分點——直接拿它的輸出當預訓練目標等於在模仿
一個比現有模型更弱的教師。

這個版本改成：不把 PianoPlayer 輸出當訓練目標，而是當「輔助輸入特徵」
（NUM_FEATURES_PP_AUX = NUM_FEATURES + 6：5 維建議指法 one-hot + 1 維移動/施力
成本），讓網路自己學什麼時候該相信/忽略這個較弱但物理上有意義的訊號。

跟 bilstm_new.py 的差異只有：
  1. collect_piece_sequences(..., include_pp_aux=True)
  2. 模型輸入維度用 NUM_FEATURES_PP_AUX 而非 NUM_FEATURES
  3. checkpoint/output 目錄用獨立名字，不覆蓋既有實驗產物
其餘訓練迴圈、hybrid Viterbi 解碼、評估、混淆矩陣輸出都直接重用 bilstm_common，
完全比照 bilstm_new.py，方便兩邊的 test_results_raw_vs_adaptive.csv 直接對照。
"""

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
from pig_pipeline import (
    NUM_FEATURES_PP_AUX,
    build_transition_prior,
    collect_piece_sequences,
    split_train_val_by_piece,
)

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ==========================================
# 設定
# ==========================================
folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_bilstm_pp_aux")
output_dir = os.path.join(os.getcwd(), "outputs_bilstm_pp_aux")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

HAND_SIZE = "M"
CONSTRAINT_MODE = "tiered"
VAL_RATIO = 0.15
VAL_SEED = 42
# 每批次取幾首曲子（依長度分桶動態 padding），而非窗口式的逐音樣本數。
PIECE_BATCH_SIZE = 8

# 每次執行都重新訓練模型，若不固定隨機種子，raw baseline 本身就會因初始化不同而漂移，
# 導致無法分辨數據變化是來自解碼策略還是訓練隨機性。固定種子讓不同次實驗可直接比較。
random.seed(VAL_SEED)
np.random.seed(VAL_SEED)
tf.random.set_seed(VAL_SEED)

# hybrid 需在驗證集上比 raw 高出至少此門檻才會被選用，而不是只要不輸就切換。
# 沿用 bilstm_new.py 的理由：驗證集上的些微優勢不一定能類推到風格差異較大的作曲家。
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


def print_policy_table(hand_policy: dict[str, DecodePolicy]) -> None:
    print("\n--- 解碼策略一覽（由驗證集決定，套用至所有作曲家） ---")
    for hand_name in hand_map:
        policy = hand_policy.get(hand_name, DecodePolicy(use_hybrid=False))
        print(f"{hand_name}: {policy.label()}")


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

train_files, val_files = split_train_val_by_piece(
    train_files_all,
    val_ratio=VAL_RATIO,
    seed=VAL_SEED,
)

print(f"訓練曲目檔案: {len(train_files)} | 驗證曲目檔案: {len(val_files)}")
print(f"特徵維度: {NUM_FEATURES_PP_AUX}（原 10 維 + PianoPlayer 建議指法 one-hot(5) + 成本(1)）")
print(f"混合解碼預設: hand_size={HAND_SIZE}, mode={CONSTRAINT_MODE}")
print("解碼策略：於驗證集聯合搜尋 soft_log_penalty × transition_weight（資料驅動指法轉移先驗），")
print("          再與 raw 比較 GM，逐手自動決定是否採用 hybrid，不依作曲家手動切換。")
print("首次載入每首曲子會呼叫 PianoPlayer 算一次建議指法/成本並快取到 pp_aux_cache/，")
print("之後重跑會直接讀快取，不會重算。")

summary_rows: list[dict] = []
hand_policy: dict[str, DecodePolicy] = {}
hand_transition_prior: dict[str, np.ndarray] = {}

for hand_name, hand_cfg in hand_map.items():
    hand_channel = hand_cfg["channel"]
    hand_side = hand_cfg["side"]

    print("\n==============================")
    print(f"開始訓練 {hand_name}")

    train_pieces = collect_piece_sequences(train_files, hand_channel, include_pp_aux=True)
    val_pieces = collect_piece_sequences(val_files, hand_channel, include_pp_aux=True)

    if not train_pieces:
        print(f"警告: {hand_name} 訓練資料不足，略過。")
        continue

    train_notes = sum(len(p.y) for p in train_pieces)
    val_notes = sum(len(p.y) for p in val_pieces)
    print(
        f"{hand_name} 訓練曲數: {len(train_pieces)}（{train_notes} 音符）"
        f" | 驗證曲數: {len(val_pieces)}（{val_notes} 音符）"
    )

    all_train_labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight(
        "balanced", classes=np.unique(all_train_labels), y=all_train_labels
    )
    cw_map = {int(c): float(w) for c, w in zip(np.unique(all_train_labels), cw)}

    model = build_full_sequence_bilstm(NUM_FEATURES_PP_AUX)
    train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
    val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False) if val_pieces else None

    checkpoint_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_bilstm.weights.h5")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1),
    ]
    if val_gen is None:
        # 沒有驗證集時，EarlyStopping/ModelCheckpoint 監控的 val_loss 不存在，改看訓練 loss。
        for cb in callbacks:
            if hasattr(cb, "monitor"):
                cb.monitor = "loss"

    print(f"開始訓練 {hand_name}... 曲目數: {len(train_pieces)}")
    model.fit(
        train_gen,
        epochs=80,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    if os.path.exists(checkpoint_path):
        model.load_weights(checkpoint_path)

    train_transition_prior = build_transition_prior(train_pieces)
    best_config, sweep_df = tune_hand_decode_config(model, val_pieces, hand_side, train_transition_prior)
    sweep_path = save_csv_safe(sweep_df, os.path.join(output_dir, f"{hand_name.lower()}_decode_sweep.csv"))

    hybrid_policy = DecodePolicy(
        use_hybrid=True,
        soft_log_penalty=best_config.soft_log_penalty,
        apply_soft_rules=best_config.apply_soft_rules,
        transition_weight=best_config.transition_weight,
    )
    raw_policy = DecodePolicy(use_hybrid=False)

    val_raw = evaluate_with_policy(model, val_pieces, hand_side, raw_policy)
    val_hybrid = evaluate_with_policy(model, val_pieces, hand_side, hybrid_policy, train_transition_prior)

    # 純用驗證集 GM 決定該手是否採用 hybrid，套用到所有測試作曲家；不參考任何測試集結果。
    chosen_policy = hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy
    hand_policy[hand_name] = chosen_policy
    hand_transition_prior[hand_name] = train_transition_prior

    print(
        f"\n{hand_name} 驗證集 | raw GM={val_raw['gm']:.4f} "
        f"| hybrid GM={val_hybrid['gm']:.4f} "
        f"(Δ{val_hybrid['gm'] - val_raw['gm']:+.4f}, 策略={val_hybrid['strategy']}) "
        f"| 違規 raw→hybrid: {val_raw['violations']}→{val_hybrid['violations']} "
        f"| 掃描結果已存 {sweep_path} | 選用策略: {chosen_policy.label()}"
    )

    print(f"\n{hand_name} 測試結果 (Bach / Mozart / Chopin)")
    policy = hand_policy[hand_name]
    for composer, files in test_files_map.items():
        test_pieces = collect_piece_sequences(files, hand_channel, include_pp_aux=True)
        if not test_pieces:
            print(f"{composer}: 無測試資料")
            continue

        raw_metrics = evaluate_with_policy(model, test_pieces, hand_side, DecodePolicy(use_hybrid=False))
        adaptive_metrics = evaluate_with_policy(model, test_pieces, hand_side, policy, train_transition_prior)

        print(
            f"{composer}: raw={raw_metrics['gm']:.4f} "
            f"adaptive={adaptive_metrics['gm']:.4f} "
            f"(Δ{adaptive_metrics['gm'] - raw_metrics['gm']:+.4f}, "
            f"策略={adaptive_metrics['strategy']}, samples={adaptive_metrics['samples']}, "
            f"violations {raw_metrics['violations']}→{adaptive_metrics['violations']})"
        )

        for decode_mode, metrics_pair in (("raw", raw_metrics), ("adaptive", adaptive_metrics)):
            policy_for_plot = DecodePolicy(use_hybrid=False) if decode_mode == "raw" else policy
            prior_for_plot = None if decode_mode == "raw" else train_transition_prior
            y_true, y_pred = predict_with_policy(model, test_pieces, hand_side, policy_for_plot, prior_for_plot)
            cm_path = os.path.join(
                output_dir,
                f"{hand_name.lower()}_{composer.lower()}_{decode_mode}_confusion_matrix.png",
            )
            save_and_analyze_results(y_true, y_pred, hand_name, composer, cm_path, decode_mode)

            cm = confusion_matrix(y_true, y_pred)
            acc_by_finger = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
            summary_rows.append(
                {
                    "hand": hand_name,
                    "composer": composer,
                    "decode": decode_mode,
                    "strategy": metrics_pair["strategy"],
                    "accuracy": float(metrics_pair["gm"]),
                    "gm": float(metrics_pair["gm"]),
                    "tol1": float(metrics_pair["tol1"]),
                    "samples": int(metrics_pair["samples"]),
                    "violations": int(metrics_pair["violations"]),
                    "hard_violations": int(metrics_pair["hard_violations"]),
                    "soft_violations": int(metrics_pair["soft_violations"]),
                    "gm_delta_vs_raw": float(
                        metrics_pair["gm"] - raw_metrics["gm"] if decode_mode == "adaptive" else 0.0
                    ),
                    "acc_finger_1": float(acc_by_finger[0]) if len(acc_by_finger) > 0 else 0.0,
                    "acc_finger_2": float(acc_by_finger[1]) if len(acc_by_finger) > 1 else 0.0,
                    "acc_finger_3": float(acc_by_finger[2]) if len(acc_by_finger) > 2 else 0.0,
                    "acc_finger_4": float(acc_by_finger[3]) if len(acc_by_finger) > 3 else 0.0,
                    "acc_finger_5": float(acc_by_finger[4]) if len(acc_by_finger) > 4 else 0.0,
                    "confusion_matrix_path": cm_path,
                }
            )

    model_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_bilstm_full.keras")
    model.save(model_path)
    print(f"{hand_name} 模型已存檔: {model_path}")

print_policy_table(hand_policy)

if summary_rows:
    results_df = pd.DataFrame(summary_rows)
    results_csv = save_csv_safe(
        results_df,
        os.path.join(output_dir, "test_results_raw_vs_adaptive.csv"),
    )
    print(f"\n結果已存檔: {results_csv}")

print("\n所有工作已完成！")
