"""小驗證（2026-10-02）：IFR hybrid 解碼規則在 PIG 樂譜資料上調好的參數，
套到真實影片（PianoVAM 業餘演奏者）資料上，到底是加分還是扣分？

背景
----
目前的 68.29% 是在 PIG 測試集（樂譜資料）上，用 IFR hybrid Viterbi 解碼
量出來的；而真正會被使用者用到的影片 pipeline（`pianovam_adapter.py` /
`pipeline.py` / `app.py`）目前完全沒有套用任何解碼規則，只是直接 argmax。
使用者問「要不要把 IFR 規則接進影片 pipeline」——這支腳本在接進去之前，
先拿已經有的 107 筆 PianoVAM 真實錄音資料，離線比較「argmax」vs「IFR
hybrid」兩種解碼方式的 GM／生理違規數，不改動任何 production 程式碼，
只是做一次誠實的跨領域驗證。

方法
----
1. 載入 production ensemble（`checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras`，
   就是回答前幾個問題時換上去的那個 3 模型 ensemble）。
2. 用 PIG 訓練集重算一次 transition_prior、並在 PIG 驗證集上重新搜尋一次
   IFR hybrid 的最佳解碼超參數（跟 `build_ensemble_production_checkpoint.py`
   做的事完全一樣）——這組參數就是「如果真的要把 IFR 接進影片 pipeline，
   會拿去用的那組參數」，不是為了這次驗證另外調的，避免在小小的 PianoVAM
   測試集上調參數造成洩漏。
3. 對 `pianovam_sample/outputs/` 底下所有已經跑過偵測的錄音（沿用
   `pianovam_adapter.py` 的 `load_prototype_and_velocity`/`build_hand_piece`，
   不重新跑影片偵測），分別用 argmax 跟 IFR hybrid 兩種方式解碼，用跟
   `pianovam_adapter.py` 完全一樣的方式算 GM（信心 >= 0.8 才列入計分）。
4. 額外算兩種解碼各自的「生理上不可能指法」違規數（IFR 的 HARD 違規），
   這是 IFR 規則原本設計要解決的問題，即使 GM 沒有進步，違規數下降也是
   有意義的訊號。

用法
----
  python validate_ifr_on_pianovam.py [--min-confidence 0.8]

輸出：outputs_ifr_pianovam_validation/comparison.csv
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

import augment_data_markov
from bilstm_common import DecodePolicy, policy_to_config, save_csv_safe
from ifr_rules import ifr_count_constraint_violations, ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pianovam_adapter import (
    DATA_DIR,
    HAND_NAME_TO_SIDE,
    build_hand_piece,
    load_models,
    load_prototype_and_velocity,
)
from pig_pipeline import (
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
VAL_RATIO, SPLIT_SEED = 0.15, 42
train_ids = set(range(31, 151))
hand_map = {"Right": {"channel": 0, "side": "right"}, "Left": {"channel": 1, "side": "left"}}
MIN_HYBRID_GM_MARGIN = 0.002
# LH production 模型是用「無篩選擴增」訓練出來的，重算 transition_prior 時
# 一併納入三個種子的合成曲目，跟 build_ensemble_production_checkpoint.py 一致。
AUG_SEEDS = [42, 43, 44]

output_dir = os.path.join(os.getcwd(), "outputs_ifr_pianovam_validation")
os.makedirs(output_dir, exist_ok=True)


def predict_probs(model, piece) -> np.ndarray:
    return model.predict(piece.X[np.newaxis, ...], verbose=0)[0][: len(piece.y)]


def tune_production_policy(hand_name: str, channel: int, hand_side: str, model) -> tuple[DecodePolicy, np.ndarray]:
    """重現 build_ensemble_production_checkpoint.py 選定的 IFR hybrid 解碼設定。"""
    all_files = glob.glob(os.path.join(folder_path, "*_fingering.txt"))
    train_files_all = [fp for fp in all_files if int(os.path.basename(fp).split("-")[0]) in train_ids]
    train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=SPLIT_SEED)

    base_train = collect_piece_sequences(train_files, channel)
    val_pieces = collect_piece_sequences(val_files, channel)

    if hand_name == "Left":
        priors = []
        for seed in AUG_SEEDS:
            aug_raw = augment_data_markov.build_augmentation_pieces(hand_side, base_train, min_freq=0.0, seed=seed)
            aug_pieces = augment_data_markov.to_engineered_feature_pieces(aug_raw)
            priors.append(build_transition_prior(base_train + aug_pieces))
        transition_prior = np.mean(priors, axis=0)
    else:
        transition_prior = build_transition_prior(base_train)

    raw_policy = DecodePolicy(use_hybrid=False)
    best_config, _ = ifr_recommend_decode_config(
        model, val_pieces, hand_side=hand_side, transition_log_prior=transition_prior, predict_fn=predict_probs,
    )
    ifr_policy = DecodePolicy(use_hybrid=True, soft_log_penalty=best_config.soft_log_penalty,
                               apply_soft_rules=best_config.apply_soft_rules,
                               transition_weight=best_config.transition_weight)

    def ev(pieces, policy):
        if not pieces:
            return 0.0
        y, p = [], []
        for pc in pieces:
            probs = predict_probs(model, pc)
            if policy.use_hybrid:
                pred = ifr_viterbi_hybrid_decode(probs, pc.events, hand_side=hand_side,
                                                  decode_config=policy_to_config(policy),
                                                  transition_log_prior=transition_prior)
            else:
                pred = np.argmax(probs, axis=1)
            y.append(pc.y); p.append(pred)
        return general_match_rate(np.concatenate(y), np.concatenate(p))

    val_raw_gm, val_ifr_gm = ev(val_pieces, raw_policy), ev(val_pieces, ifr_policy)
    chosen = ifr_policy if val_ifr_gm >= val_raw_gm + MIN_HYBRID_GM_MARGIN else raw_policy
    print(f"[{hand_name}] PIG 驗證集：raw GM={val_raw_gm:.4f} IFR-hybrid GM={val_ifr_gm:.4f}（選用={chosen.label()}）")
    return chosen, transition_prior


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--all-downloaded", action="store_true", default=True)
    ap.add_argument("--min-confidence", type=float, default=0.8)
    args = ap.parse_args()

    pattern = os.path.join(DATA_DIR, "outputs", "*_finger_prototype.csv")
    records = sorted(os.path.basename(p).replace("_finger_prototype.csv", "") for p in glob.glob(pattern))
    if args.records:
        records = args.records
    print(f"PianoVAM 錄音數：{len(records)}")

    models = load_models()
    print("已載入 production ensemble（checkpoints_bilstm_hybrid/）")

    policies, priors = {}, {}
    for hand_name, cfg in hand_map.items():
        policies[hand_name], priors[hand_name] = tune_production_policy(
            hand_name, cfg["channel"], cfg["side"], models[hand_name],
        )

    rows = []
    for piece_id, record in enumerate(records):
        df_all = load_prototype_and_velocity(record)
        df_all = df_all[df_all["hand"].notna()].copy()

        for hand_name in ("Right", "Left"):
            built = build_hand_piece(df_all, hand_name, piece_id, record)
            if built is None:
                continue
            piece, confidence, _ = built
            hand_side = HAND_NAME_TO_SIDE[hand_name]
            model = models[hand_name]
            policy, prior = policies[hand_name], priors[hand_name]

            probs = predict_probs(model, piece)
            y_argmax = np.argmax(probs, axis=1)
            y_ifr = ifr_viterbi_hybrid_decode(probs, piece.events, hand_side=hand_side,
                                               decode_config=policy_to_config(policy),
                                               transition_log_prior=prior) if policy.use_hybrid else y_argmax.copy()

            keep = confidence >= args.min_confidence
            y_true = piece.y
            n_total, n_kept = len(y_true), int(keep.sum())
            if n_kept == 0:
                continue

            gm_argmax = general_match_rate(y_true[keep], y_argmax[keep])
            gm_ifr = general_match_rate(y_true[keep], y_ifr[keep])
            tol1_argmax = tolerance_match_rate(y_true[keep], y_argmax[keep], tolerance=1)
            tol1_ifr = tolerance_match_rate(y_true[keep], y_ifr[keep], tolerance=1)
            hard_argmax = ifr_count_constraint_violations(y_argmax, piece.events, hand_side=hand_side, severity="hard")
            hard_ifr = ifr_count_constraint_violations(y_ifr, piece.events, hand_side=hand_side, severity="hard")

            rows.append({
                "record": record, "hand": hand_name, "n_notes_total": n_total, "n_notes_scored": n_kept,
                "gm_argmax": gm_argmax, "gm_ifr_hybrid": gm_ifr,
                "tol1_argmax": tol1_argmax, "tol1_ifr_hybrid": tol1_ifr,
                "hard_violations_argmax": hard_argmax, "hard_violations_ifr_hybrid": hard_ifr,
                "decode_policy": policy.label(),
            })

    if not rows:
        print("沒有任何可評分的錄音/手。")
        return

    df = pd.DataFrame(rows)
    out_path = save_csv_safe(df, os.path.join(output_dir, "comparison.csv"))
    print(f"\n逐錄音結果已存檔：{out_path}")

    print("\n=== 加權平均（依 n_notes_scored） ===")
    for hand_name, sub in df.groupby("hand"):
        n = sub["n_notes_scored"].sum()
        wa = (sub["gm_argmax"] * sub["n_notes_scored"]).sum() / n
        wi = (sub["gm_ifr_hybrid"] * sub["n_notes_scored"]).sum() / n
        ha = int(sub["hard_violations_argmax"].sum())
        hi = int(sub["hard_violations_ifr_hybrid"].sum())
        print(f"{hand_name}: argmax GM={wa:.4%} | IFR-hybrid GM={wi:.4%} (Δ{wi - wa:+.4%}) | "
              f"HARD違規 argmax={ha} → IFR={hi} | n={n}")

    n_all = df["n_notes_scored"].sum()
    wa_all = (df["gm_argmax"] * df["n_notes_scored"]).sum() / n_all
    wi_all = (df["gm_ifr_hybrid"] * df["n_notes_scored"]).sum() / n_all
    ha_all = int(df["hard_violations_argmax"].sum())
    hi_all = int(df["hard_violations_ifr_hybrid"].sum())
    print(f"\n整體（兩手合併）: argmax GM={wa_all:.4%} | IFR-hybrid GM={wi_all:.4%} (Δ{wi_all - wa_all:+.4%}) | "
          f"HARD違規 argmax={ha_all} → IFR={hi_all} | n={n_all}")


if __name__ == "__main__":
    main()
