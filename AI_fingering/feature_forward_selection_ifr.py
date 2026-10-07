"""Task A（2026-10-01 follow-up v2）：比 `feature_selected_ifr.py` 更系統化的多特徵
組合搜尋，目標是找出能超越「10 維全特徵 + 論文 IFR hybrid 解碼」目前最佳版本
（`bilstm_ifr_hybrid.py`，08-12 報告記錄約 68.0%）的特徵子集。

背景與方法學（見 docs/advisor_tasks_report_2026-09-23.md 任務一、
docs/feature_selection_and_augmentation_followup_2026-09-27.md 實驗一）
----
單特徵 leave-one-out 消融（`feature_ablation.py` / `feature_ablation_multiseed.py`）
找到的是「拿掉某一個特徵」的邊際效果，不保證線性疊加；上一版 `feature_selected_ifr.py`
一次拿掉 2~3 個特徵，只跑了 1 個種子，得到負面結果，但不能排除是噪訊或是
「拿的方式剛好不好」。這支腳本改用更系統化、但仍受控（不是 2^10 窮舉）的做法：

1. 依現有消融證據，把 10 個特徵分成三組（每手分開判斷）：
   - **core**（穩健有幫助，強制最先加入，依消融 Δ 由大到小排序）
   - **ambiguous**（消融判定為噪訊等級，順序視為未知）：對這組做真正的
     **逐步貪婪前向選擇（greedy forward selection）**——每一步把所有還沒
     加入的候選個別試一次，選驗證集 raw GM 最高的那個才正式加入，而不是
     沿用消融的單種子排序去瞎猜順序。這是比原本「一次全部拿掉」或「相信
     單種子排序」更系統化的地方：讓資料自己決定這組特徵的最佳加入順序。
   - **harmful**（消融判定兩手方向一致、穩健有害/冗餘，排在最後加入，
     用來確認「加入後 GM 是否真的變差」，完成整條曲線到全特徵為止）
2. 記錄「特徵數 → 驗證集 raw GM」的完整曲線（每步只用 raw GM、不套用 IFR
   hybrid 解碼，避免解碼超參數搜尋的額外雜訊/成本污染特徵選擇本身）。
3. 從曲線挑出 1~2 個最有希望的候選子集（比全特徵基準更好，或用更少特徵
   打平），只對這些候選 + 全特徵基準，用 3 個種子（42/43/44）重新訓練 +
   套用 IFR hybrid 解碼（跟 `feature_selected_ifr.py`／`bilstm_ifr_hybrid.py`
   同一套解碼方法）在測試集上評估，避免「單種子噪訊」重蹈上一版覆轍。

分組依據（docs/advisor_tasks_report_2026-09-23.md §1.2–1.3 的消融 Δ）：
  RH core  = [is_black, interval, duration_log]（兩手一致有幫助 + RH 3種子穩健有幫助）
  RH ambiguous = [onset_vel_norm, pitch_norm, key_x_norm, ioi_log, n_in_chord_norm]
  RH harmful = [chord_nr_norm, is_chord]（兩手一致、拿掉反而更好）
  LH core  = [is_black, interval]（duration_log 對LH是噪訊，不強制）
  LH ambiguous = [duration_log, key_x_norm, ioi_log, onset_vel_norm, n_in_chord_norm]
  LH harmful = [pitch_norm, chord_nr_norm, is_chord]（pitch_norm 對LH是3種子穩健有害）

用法
----
  python feature_forward_selection_ifr.py

輸出：
  outputs_feature_forward_selection/curve.csv            —— 每手每步的特徵曲線
  outputs_feature_forward_selection/final_multiseed.csv  —— 候選子集 vs 基準的多種子測試集結果
  checkpoints_feature_forward_selection/                 —— 本次訓練用的 checkpoint（不影響正式管線）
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

from bilstm_common import DecodePolicy, PieceBatchGenerator, build_full_sequence_bilstm, policy_to_config, save_csv_safe
from ifr_rules import ifr_recommend_decode_config, ifr_viterbi_hybrid_decode
from pig_pipeline import (
    FEATURE_NAMES,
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

checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_feature_forward_selection")
output_dir = os.path.join(os.getcwd(), "outputs_feature_forward_selection")
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO, PIECE_BATCH_SIZE = 0.15, 8
SEARCH_SEED = 42  # 貪婪搜尋曲線用單一種子（跟 feature_selected_ifr.py 的做法一致）
FINAL_SEEDS = [42, 43, 44]
MIN_HYBRID_GM_MARGIN = 0.002
# 候選子集要比同次重訓的全特徵基準高出這個門檻（raw GM），才值得花多種子驗證
PROMOTE_MARGIN = 0.003

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}

GROUPS = {
    "RH": {
        "core": ["is_black", "interval", "duration_log"],
        "ambiguous": ["onset_vel_norm", "pitch_norm", "key_x_norm", "ioi_log", "n_in_chord_norm"],
        "harmful": ["chord_nr_norm", "is_chord"],
    },
    "LH": {
        "core": ["is_black", "interval"],
        "ambiguous": ["duration_log", "key_x_norm", "ioi_log", "onset_vel_norm", "n_in_chord_norm"],
        "harmful": ["pitch_norm", "chord_nr_norm", "is_chord"],
    },
}
for _hand, _g in GROUPS.items():
    _all = _g["core"] + _g["ambiguous"] + _g["harmful"]
    assert sorted(_all) == sorted(FEATURE_NAMES), f"{_hand} 分組沒有涵蓋全部10個特徵: {_all}"


def select_features(pieces: list[PieceData], keep_names: list[str]) -> list[PieceData]:
    """取出指定子集的欄位，並多加一欄全 1 的「存在旗標」。

    背景（2026-10-01 除錯發現）：`build_full_sequence_bilstm` 用
    `Masking(mask_value=0.0)`，靠「整個時間步全部是0」判斷是不是padding。
    當特徵子集很小（例如只剩 is_black+interval 兩維）時，一個真實音符剛好
    兩個值都是0（白鍵、音程=0即重複同音高）完全可能發生，會被Masking誤判
    成padding，產生「非連續右padding」的mask，直接讓cuDNN LSTM丟出
    `InvalidArgumentError`（看到的崩潰就是這個：LH的2維core特徵組訓練時
    觸發）。10維全特徵因為有`duration_log`（真實音符時值不可能是0）幾乎不會
    撞到這個問題，但特徵選擇實驗刻意要測小特徵子集，不能依賴這個巧合。
    修法：額外附加一欄恆為1的「存在旗標」，padding時一樣補0，這樣真實時間步
    保證至少一欄非0，Masking只會抓到真正的padding，不影響特徵子集本身的
    資訊量（這一欄是常數，不帶特徵資訊，純粹修正遮罩判斷）。
    """
    keep_idxs = sorted(FEATURE_NAMES.index(n) for n in keep_names)
    out = []
    for p in pieces:
        X = p.X[:, keep_idxs]
        presence = np.ones((X.shape[0], 1), dtype=X.dtype)
        X = np.concatenate([X, presence], axis=1)
        out.append(PieceData(file_path=p.file_path, piece_id=p.piece_id, X=X, y=p.y, events=p.events))
    return out


def num_features_for(keep_names: list[str]) -> int:
    return len(keep_names) + 1  # +1 for the presence flag appended by select_features


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_one(train_pieces, val_pieces, num_features: int, tag: str, seed: int):
    set_seeds(seed)
    all_train_labels = np.concatenate([p.y for p in train_pieces])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(all_train_labels), y=all_train_labels)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(all_train_labels), cw)}

    model = build_full_sequence_bilstm(num_features)
    train_gen = PieceBatchGenerator(train_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=True)
    val_gen = PieceBatchGenerator(val_pieces, PIECE_BATCH_SIZE, cw_map, shuffle=False) if val_pieces else None

    checkpoint_path = os.path.join(checkpoint_dir, f"{tag}.weights.h5")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=0),
        ModelCheckpoint(filepath=checkpoint_path, monitor="val_loss", save_best_only=True,
                         save_weights_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=0),
    ]
    if val_gen is None:
        for cb in callbacks:
            if hasattr(cb, "monitor"):
                cb.monitor = "loss"

    model.fit(train_gen, epochs=80, validation_data=val_gen, callbacks=callbacks, verbose=0)
    if os.path.exists(checkpoint_path):
        model.load_weights(checkpoint_path)
    return model


def val_raw_gm(model, val_pieces) -> float:
    if not val_pieces:
        return 0.0
    all_y, all_pred = [], []
    for piece in val_pieces:
        probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0][: len(piece.y)]
        all_pred.append(np.argmax(probs, axis=1))
        all_y.append(piece.y)
    return general_match_rate(np.concatenate(all_y), np.concatenate(all_pred))


def ifr_predict_piece_probs(model, piece: PieceData) -> np.ndarray:
    probs = model.predict(piece.X[np.newaxis, ...], verbose=0)[0]
    return probs[: len(piece.y)]


def ifr_decode_piece(probs, piece, hand_side, policy: DecodePolicy, transition_log_prior=None):
    if policy.use_hybrid:
        return ifr_viterbi_hybrid_decode(
            probs, piece.events, hand_side=hand_side,
            decode_config=policy_to_config(policy), transition_log_prior=transition_log_prior,
        )
    return np.argmax(probs, axis=1)


def ifr_evaluate_with_policy(model, pieces, hand_side, policy, transition_log_prior=None) -> dict:
    if not pieces:
        return {"gm": 0.0, "tol1": 0.0, "samples": 0, "strategy": policy.label()}
    all_y, all_pred = [], []
    for piece in pieces:
        probs = ifr_predict_piece_probs(model, piece)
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
    train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=SEARCH_SEED)
    return train_files, val_files, test_files_map


def greedy_curve(hand_name: str, hand_side: str, channel: int, train_files, val_files, t_start: float) -> tuple[pd.DataFrame, list[str]]:
    """回傳 (曲線 DataFrame, 搜尋過程中 val raw GM 最高的特徵子集)。"""
    base_train = collect_piece_sequences(train_files, channel)
    base_val = collect_piece_sequences(val_files, channel)

    groups = GROUPS[hand_name]
    rows = []
    best_set, best_gm = None, -1.0

    def eval_set(keep_names: list[str], step_label: str, phase: str, added: str):
        nonlocal best_set, best_gm
        tp = select_features(base_train, keep_names)
        vp = select_features(base_val, keep_names)
        tag = f"{hand_name.lower()}_{step_label}"
        t0 = time.time()
        model = train_one(tp, vp, num_features_for(keep_names), tag, SEARCH_SEED)
        dt = time.time() - t0
        gm = val_raw_gm(model, vp)
        print(f"[{hand_name}/{step_label}] n={len(keep_names)} +{added}: val raw GM={gm:.4f} "
              f"耗時{dt:.0f}s 累計{time.time() - t_start:.0f}s")
        rows.append({"hand": hand_name, "step": step_label, "phase": phase, "added_feature": added,
                     "num_features": len(keep_names), "feature_set": ",".join(keep_names), "val_raw_gm": gm})
        if gm > best_gm:
            best_gm, best_set = gm, list(keep_names)
        return gm

    # phase 0：只有 core
    current = list(groups["core"])
    eval_set(current, "core", "core", "+".join(groups["core"]))

    # phase 1：貪婪前向選擇 ambiguous 候選
    remaining = list(groups["ambiguous"])
    step_i = 0
    while remaining:
        step_i += 1
        scores = {}
        for cand in remaining:
            trial = current + [cand]
            tp = select_features(base_train, trial)
            vp = select_features(base_val, trial)
            tag = f"{hand_name.lower()}_greedy{step_i}_{cand}"
            t0 = time.time()
            model = train_one(tp, vp, num_features_for(trial), tag, SEARCH_SEED)
            dt = time.time() - t0
            gm = val_raw_gm(model, vp)
            print(f"[{hand_name}/greedy{step_i}] 試加入 {cand}: val raw GM={gm:.4f} "
                  f"耗時{dt:.0f}s 累計{time.time() - t_start:.0f}s")
            scores[cand] = gm
        winner = max(scores, key=scores.get)
        current = current + [winner]
        remaining.remove(winner)
        gm = scores[winner]
        print(f"[{hand_name}/greedy{step_i}] ==> 選擇加入 {winner}（val raw GM={gm:.4f}）")
        rows.append({"hand": hand_name, "step": f"greedy{step_i}", "phase": "ambiguous_greedy",
                     "added_feature": winner, "num_features": len(current),
                     "feature_set": ",".join(current), "val_raw_gm": gm})
        if gm > best_gm:
            best_gm, best_set = gm, list(current)

    # phase 2：依序加入已知有害特徵，把曲線補到全特徵，確認是否真的變差
    for harmful_feat in groups["harmful"]:
        current = current + [harmful_feat]
        eval_set(current, f"harmful_{harmful_feat}", "harmful_add", harmful_feat)

    df = pd.DataFrame(rows)
    return df, best_set


def multiseed_variant(variant_name: str, hand_name: str, hand_side: str, keep_names: list[str],
                       train_files, val_files, test_files_map, channel: int, t_start: float) -> list[dict]:
    rows = []
    base_train = collect_piece_sequences(train_files, channel)
    base_val = collect_piece_sequences(val_files, channel)
    base_test = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

    train_pieces = select_features(base_train, keep_names)
    val_pieces = select_features(base_val, keep_names)
    test_pieces_map = {c: select_features(v, keep_names) for c, v in base_test.items()}
    model_num_features = num_features_for(keep_names)
    report_num_features = len(keep_names)

    for seed in FINAL_SEEDS:
        tag = f"{variant_name}_{hand_name.lower()}_seed{seed}"
        t0 = time.time()
        model = train_one(train_pieces, val_pieces, model_num_features, tag, seed)
        print(f"[{variant_name}/{hand_name}/seed{seed}] 訓練完成（{report_num_features}維），"
              f"耗時{time.time() - t0:.0f}s 累計{time.time() - t_start:.0f}s")

        train_transition_prior = build_transition_prior(train_pieces)
        raw_policy = DecodePolicy(use_hybrid=False)
        ifr_best_config, _ = ifr_recommend_decode_config(
            model, val_pieces, hand_side=hand_side, transition_log_prior=train_transition_prior,
            predict_fn=ifr_predict_piece_probs,
        )
        ifr_hybrid_policy = DecodePolicy(
            use_hybrid=True, soft_log_penalty=ifr_best_config.soft_log_penalty,
            apply_soft_rules=ifr_best_config.apply_soft_rules, transition_weight=ifr_best_config.transition_weight,
        )
        val_raw = ifr_evaluate_with_policy(model, val_pieces, hand_side, raw_policy)
        val_hybrid = ifr_evaluate_with_policy(model, val_pieces, hand_side, ifr_hybrid_policy, train_transition_prior)
        chosen = ifr_hybrid_policy if val_hybrid["gm"] >= val_raw["gm"] + MIN_HYBRID_GM_MARGIN else raw_policy

        for composer, tp in test_pieces_map.items():
            if not tp:
                continue
            raw_metrics = ifr_evaluate_with_policy(model, tp, hand_side, raw_policy)
            ifr_metrics = ifr_evaluate_with_policy(model, tp, hand_side, chosen, train_transition_prior)
            print(f"[{variant_name}/{hand_name}/seed{seed}] {composer}: raw={raw_metrics['gm']:.4f} "
                  f"ifr_hybrid={ifr_metrics['gm']:.4f} samples={ifr_metrics['samples']}")
            rows.append({
                "variant": variant_name, "hand": hand_name, "seed": seed, "composer": composer,
                "num_features": report_num_features, "raw_gm": raw_metrics["gm"],
                "ifr_hybrid_gm": ifr_metrics["gm"], "samples": ifr_metrics["samples"], "strategy": chosen.label(),
            })
    return rows


def main() -> None:
    train_files, val_files, test_files_map = load_split()
    print(f"訓練曲檔 {len(train_files)} | 驗證曲檔 {len(val_files)}")
    print(f"10 個特徵：{FEATURE_NAMES}")
    for hand_name, g in GROUPS.items():
        print(f"{hand_name} 分組: core={g['core']} ambiguous={g['ambiguous']} harmful={g['harmful']}")

    t_start = time.time()
    all_curve_rows = []
    promote: dict[str, list[str]] = {}

    # 續跑支援：若 curve.csv 已經有某隻手完整跑到10維（harmful階段跑完），
    # 直接重用，不重新訓練——2026-10-01 debug 過程中 RH 曾經完整跑完後，
    # LH 才因為遮罩bug崩潰，不應該讓RH已經跑完的18次訓練浪費掉。
    existing_curve_path = os.path.join(output_dir, "curve.csv")
    existing_curve = pd.read_csv(existing_curve_path) if os.path.exists(existing_curve_path) else None

    for hand_name, cfg in hand_map.items():
        channel, hand_side = cfg["channel"], cfg["side"]
        hand_existing = existing_curve[existing_curve["hand"] == hand_name] if existing_curve is not None else None
        if hand_existing is not None and (hand_existing["num_features"] == NUM_FEATURES).any():
            print(f"\n========== {hand_name} 已有完整曲線紀錄，重用（不重新訓練） ==========")
            df = hand_existing.reset_index(drop=True)
            best_row = df.loc[df["val_raw_gm"].idxmax()]
            best_set = best_row["feature_set"].split(",")
        else:
            print(f"\n========== {hand_name} 貪婪前向選擇曲線 ==========")
            df, best_set = greedy_curve(hand_name, hand_side, channel, train_files, val_files, t_start)
        all_curve_rows.append(df)
        save_csv_safe(pd.concat(all_curve_rows, ignore_index=True), os.path.join(output_dir, "curve.csv"))

        full_set_gm = df[df["num_features"] == NUM_FEATURES]["val_raw_gm"].iloc[-1]
        print(f"[{hand_name}] 曲線最佳點: {len(best_set)}維 val raw GM={df['val_raw_gm'].max():.4f} "
              f"| 全特徵(10維) val raw GM={full_set_gm:.4f}")
        if best_set is not None and len(best_set) < NUM_FEATURES and df["val_raw_gm"].max() >= full_set_gm + PROMOTE_MARGIN:
            print(f"[{hand_name}] 候選子集贏過全特徵基準 >= {PROMOTE_MARGIN:.1%}，列入多種子驗證: {best_set}")
            promote[hand_name] = best_set
        else:
            print(f"[{hand_name}] 沒有子集明顯贏過全特徵基準（門檻 {PROMOTE_MARGIN:.1%}），"
                  f"不進行多種子驗證，維持10維全特徵為最佳選擇。")

    curve_df = pd.concat(all_curve_rows, ignore_index=True)
    save_csv_safe(curve_df, os.path.join(output_dir, "curve.csv"))
    print(f"\n曲線已存檔，累計耗時 {time.time() - t_start:.0f}s")

    final_rows = []
    for hand_name, cfg in hand_map.items():
        channel, hand_side = cfg["channel"], cfg["side"]
        final_rows += multiseed_variant("baseline_10feat_multiseed", hand_name, hand_side,
                                         list(FEATURE_NAMES), train_files, val_files, test_files_map, channel, t_start)
        if hand_name in promote:
            final_rows += multiseed_variant("promoted_subset_multiseed", hand_name, hand_side,
                                             promote[hand_name], train_files, val_files, test_files_map, channel, t_start)
        df_final = pd.DataFrame(final_rows)
        save_csv_safe(df_final, os.path.join(output_dir, "final_multiseed.csv"))

    df_final = pd.DataFrame(final_rows)
    save_csv_safe(df_final, os.path.join(output_dir, "final_multiseed.csv"))

    print("\n=== 多種子加權平均 GM（依 variant/hand/seed） ===")
    for (variant, hand, seed), sub in df_final.groupby(["variant", "hand", "seed"]):
        wraw = float((sub["raw_gm"] * sub["samples"]).sum() / sub["samples"].sum())
        wifr = float((sub["ifr_hybrid_gm"] * sub["samples"]).sum() / sub["samples"].sum())
        print(f"{variant}/{hand}/seed{seed}: raw={wraw:.4%} ifr_hybrid={wifr:.4%}")

    print("\n=== 多種子平均±標準差（依 variant/hand，跨3種子） ===")
    for (variant, hand), sub in df_final.groupby(["variant", "hand"]):
        per_seed = []
        for seed, s in sub.groupby("seed"):
            wifr = float((s["ifr_hybrid_gm"] * s["samples"]).sum() / s["samples"].sum())
            per_seed.append(wifr)
        per_seed = np.array(per_seed)
        print(f"{variant}/{hand}: ifr_hybrid GM 平均={per_seed.mean():.4%} 標準差={per_seed.std():.4%} (n={len(per_seed)} 種子)")

    print(f"\n總耗時 {time.time() - t_start:.0f}s。完成。")


if __name__ == "__main__":
    main()
