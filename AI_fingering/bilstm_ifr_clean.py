"""Task 1：用論文 IFR 規則（見 ifr_rules.py）清洗 PIG 訓練資料，再訓練 BiLSTM，
比較 GM 是否比未清洗的 baseline（bilstm_new.py，加權平均 GM 66.44%，見
model_comparison_2026-07-31.md）更高。

清洗方式：對每首訓練曲、每個相鄰單音音對，用論文 Table 1（方向鏡射＋左手八度內
換手例外，見 ifr_rules.ifr_transition_impossible）判斷 PIG 標註的指法轉移是否
「不可能被彈出來」；被判定不可能的音符位置，訓練時 sample_weight 直接歸零
（視為不可信標籤，不計入 loss，但仍保留在序列裡供 BiLSTM 看上下文），而不是
整首曲子丟棄——這樣才不會因為刪除音符改變樂句的時間鄰接關係。只清洗訓練集，
驗證/測試集完全比照原始 PIG 標註評估，確保 GM 數字可以跟 baseline 直接比較。

除了「訓練資料是否清洗」這一個變數之外，其餘（模型架構、10 維特徵、train/val/test
切分、hybrid 解碼仍用 PianoPlayer 物理規則）都跟 bilstm_new.py 完全相同，才能把
GM 差異單純歸因於資料清洗本身。不修改 pig_pipeline.py / bilstm_common.py /
bilstm_new.py 任何既有檔案。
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
from ifr_rules import compute_ifr_for_pieces, flag_ifr_violations_in_piece
from pig_pipeline import NUM_FEATURES, build_transition_prior, collect_piece_sequences, split_train_val_by_piece

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ==========================================
# 設定（除 checkpoint/output 目錄外，其餘與 bilstm_new.py 逐項相同）
# ==========================================
folder_path = os.environ.get(
    "PIANO_FINGERING_DATASET_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_bilstm_ifr_clean")
output_dir = os.path.join(os.getcwd(), "outputs_bilstm_ifr_clean")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

HAND_SIZE = "M"
VAL_RATIO = 0.15
VAL_SEED = 42
PIECE_BATCH_SIZE = 8
MIN_HYBRID_GM_MARGIN = 0.002

random.seed(VAL_SEED)
np.random.seed(VAL_SEED)
tf.random.set_seed(VAL_SEED)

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


class IFRCleanedPieceBatchGenerator(PieceBatchGenerator):
    """PieceBatchGenerator 的資料清洗版本：IFR 違規音符位置的 sample_weight 歸零。

    只覆寫 __getitem__，在父類別算好的 sample_weight 上再套一層遮罩，其餘（分桶
    padding、批次順序、shuffle）完全比照原版行為，避免重複實作容易出錯的部分。
    """

    def __init__(self, pieces, batch_size, class_weight_map, hand_side, shuffle=True):
        super().__init__(pieces, batch_size, class_weight_map, shuffle=shuffle)
        self._piece_masks = {id(p): flag_ifr_violations_in_piece(p, hand_side) for p in pieces}

    def __getitem__(self, idx: int):
        X, y, sample_weight = super().__getitem__(idx)
        batch = self.batches[self.order[idx]]
        for i, piece in enumerate(batch):
            mask = self._piece_masks[id(piece)]
            t = len(piece.y)
            sample_weight[i, :t][mask] = 0.0
        return X, y, sample_weight


def print_policy_table(hand_policy: dict[str, DecodePolicy]) -> None:
    print("\n--- 解碼策略一覽（由驗證集決定，PianoPlayer 物理規則，套用至所有作曲家） ---")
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

train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=VAL_SEED)

print(f"訓練曲目檔案: {len(train_files)} | 驗證曲目檔案: {len(val_files)}")
print(f"特徵維度: {NUM_FEATURES} | 序列模式: 全曲可變長度（Masking，非固定窗口）")
print("Task 1 實驗：訓練資料先用論文 IFR/Table 1 規則清洗（違規音符 sample_weight=0），")
print("             解碼仍用 PianoPlayer 物理規則的 hybrid Viterbi（與 baseline 相同）。")

summary_rows: list[dict] = []
cleaning_rows: list[dict] = []
hand_policy: dict[str, DecodePolicy] = {}

for hand_name, hand_cfg in hand_map.items():
    hand_channel = hand_cfg["channel"]
    hand_side = hand_cfg["side"]

    print("\n==============================")
    print(f"開始訓練 {hand_name}")

    train_pieces = collect_piece_sequences(train_files, hand_channel)
    val_pieces = collect_piece_sequences(val_files, hand_channel)

    if not train_pieces:
        print(f"警告: {hand_name} 訓練資料不足，略過。")
        continue

    train_notes = sum(len(p.y) for p in train_pieces)
    val_notes = sum(len(p.y) for p in val_pieces)
    print(
        f"{hand_name} 訓練曲數: {len(train_pieces)}（{train_notes} 音符）"
        f" | 驗證曲數: {len(val_pieces)}（{val_notes} 音符）"
    )

    # --- 清洗統計：訓練集 PIG 標註本身的 IFR，以及被歸零的音符數/比例 ---
    train_ifr = compute_ifr_for_pieces(train_pieces, hand_side)
    flagged_total = sum(int(flag_ifr_violations_in_piece(p, hand_side).sum()) for p in train_pieces)
    print(
        f"{hand_name} 訓練集 PIG 標註 IFR（單音相鄰音對）: {train_ifr['ifr']:.4f} "
        f"（{train_ifr['incapable']}/{train_ifr['transitions']} 個轉移）"
    )
    print(
        f"{hand_name} 資料清洗: {flagged_total}/{train_notes} 個音符位置的 sample_weight 歸零 "
        f"（{flagged_total / train_notes:.4%}）"
    )
    cleaning_rows.append(
        {
            "hand": hand_name,
            "train_notes": train_notes,
            "flagged_notes": flagged_total,
            "flagged_ratio": flagged_total / train_notes if train_notes else 0.0,
            "train_label_ifr": train_ifr["ifr"],
            "train_ifr_incapable": train_ifr["incapable"],
            "train_ifr_transitions": train_ifr["transitions"],
        }
    )

    all_train_labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(all_train_labels), y=all_train_labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(all_train_labels), cw)}

    model = build_full_sequence_bilstm(NUM_FEATURES)
    train_gen = IFRCleanedPieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, hand_side, shuffle=True)
    val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False) if val_pieces else None

    checkpoint_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_bilstm.weights.h5")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
        ModelCheckpoint(
            filepath=checkpoint_path, monitor="val_loss", save_best_only=True, save_weights_only=True, verbose=1
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1),
    ]
    if val_gen is None:
        for cb in callbacks:
            if hasattr(cb, "monitor"):
                cb.monitor = "loss"

    print(f"開始訓練 {hand_name}（IFR 清洗後資料）... 曲目數: {len(train_pieces)}")
    model.fit(train_gen, epochs=80, validation_data=val_gen, callbacks=callbacks, verbose=1)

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

    chosen_policy = hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy
    hand_policy[hand_name] = chosen_policy

    print(
        f"\n{hand_name} 驗證集 | raw GM={val_raw['gm']:.4f} | hybrid GM={val_hybrid['gm']:.4f} "
        f"(Δ{val_hybrid['gm'] - val_raw['gm']:+.4f}, 策略={val_hybrid['strategy']}) "
        f"| 掃描結果已存 {sweep_path} | 選用策略: {chosen_policy.label()}"
    )

    print(f"\n{hand_name} 測試結果 (Bach / Mozart / Chopin)")
    policy = hand_policy[hand_name]
    for composer, files in test_files_map.items():
        test_pieces = collect_piece_sequences(files, hand_channel)
        if not test_pieces:
            print(f"{composer}: 無測試資料")
            continue

        raw_metrics = evaluate_with_policy(model, test_pieces, hand_side, DecodePolicy(use_hybrid=False))
        adaptive_metrics = evaluate_with_policy(model, test_pieces, hand_side, policy, train_transition_prior)

        print(
            f"{composer}: raw={raw_metrics['gm']:.4f} adaptive={adaptive_metrics['gm']:.4f} "
            f"(Δ{adaptive_metrics['gm'] - raw_metrics['gm']:+.4f}, 策略={adaptive_metrics['strategy']}, "
            f"samples={adaptive_metrics['samples']})"
        )

        for decode_mode, metrics_pair in (("raw", raw_metrics), ("adaptive", adaptive_metrics)):
            policy_for_plot = DecodePolicy(use_hybrid=False) if decode_mode == "raw" else policy
            prior_for_plot = None if decode_mode == "raw" else train_transition_prior
            y_true, y_pred = predict_with_policy(model, test_pieces, hand_side, policy_for_plot, prior_for_plot)
            cm_path = os.path.join(output_dir, f"{hand_name.lower()}_{composer.lower()}_{decode_mode}_confusion_matrix.png")
            save_and_analyze_results(y_true, y_pred, hand_name, composer, cm_path, decode_mode)

            cm = confusion_matrix(y_true, y_pred)
            acc_by_finger = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
            summary_rows.append(
                {
                    "hand": hand_name,
                    "composer": composer,
                    "decode": decode_mode,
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

    model_path = os.path.join(checkpoint_dir, f"{hand_name.lower()}_bilstm_full.keras")
    model.save(model_path)
    print(f"{hand_name} 模型已存檔: {model_path}")

print_policy_table(hand_policy)

if summary_rows:
    results_df = pd.DataFrame(summary_rows)
    results_csv = save_csv_safe(results_df, os.path.join(output_dir, "test_results_raw_vs_adaptive.csv"))
    print(f"\n結果已存檔: {results_csv}")

    # 依樣本數加權平均 GM（採用策略後的 adaptive 欄位），與 model_comparison 報告的
    # baseline 66.44%（bilstm_new.py，未清洗）算法一致，方便直接對照。
    adaptive_df = results_df[results_df["decode"] == "adaptive"]
    weighted_gm = float((adaptive_df["gm"] * adaptive_df["samples"]).sum() / adaptive_df["samples"].sum())
    print(f"\n=== IFR 清洗後模型加權平均 GM: {weighted_gm:.4f} ===")
    print("=== 對照 baseline（bilstm_new.py，未清洗，model_comparison_2026-07-31.md）: 0.6644 ===")

if cleaning_rows:
    cleaning_df = pd.DataFrame(cleaning_rows)
    cleaning_csv = save_csv_safe(cleaning_df, os.path.join(output_dir, "ifr_cleaning_stats.csv"))
    print(f"清洗統計已存檔: {cleaning_csv}")

print("\n所有工作已完成！")
