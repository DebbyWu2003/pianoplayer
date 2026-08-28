"""消融實驗補充（2026-08-28）：IFR x PianoPlayer 的更細緻結合 + 消融第 4 項。

重用 bilstm_new.py 已訓練好的 checkpoints_bilstm_hybrid/{rh,lh}_bilstm_full.keras
（同一顆凍結模型，不重新訓練），train/val/test 切分與 bilstm_new.py / bilstm_ifr_hybrid.py
完全一致。只改『解碼時用哪一套規則組合』，方法學與 rule_ablation 完全相同。

Arms
----
anchor_ifr            : 純 IFR（單音）+ PianoPlayer 和弦規則。重現 rule_ablation 的 arm2。
s2_indep_penalties    : IFR 負責單音 HARD；PianoPlayer 和弦 SOFT 與三條經驗 SOFT
                        各自獨立懲罰、獨立在驗證集調（經驗 SOFT 允許被調成 0）。
s4_hard_union_only    : 只取 IFR 與 PianoPlayer 的 HARD 聯集，完全不用任何 SOFT。
s3_ifr_plus_ppgeom    : IFR 負責 HARD；PianoPlayer 的『連續手掌幾何成本』（唯一參數
                        為手掌大小 hf）當作軟分數 —— 同時是消融第 4 項(c)。
arm4_reach            : IFR 負責 HARD；額外加一條 hf 相依的單音『手掌可及範圍』規則
                        —— 消融第 4 項(b)。
arm4_handsize_sweep   : 拿 anchor_ifr，掃 hand_size ∈ {S,M,L,XL} —— 消融第 4 項(a)，
                        量現有規則裡『唯一真的會用到 hf 的地方（和弦跨度門檻）』影響多大。
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

from bilstm_common import predict_piece_probs, save_csv_safe
from combine_v2 import (
    CombineConfig,
    combine_viterbi_decode,
    rule_hand_span_reach,
    rule_ifr_table1,
    rule_pp_chord,
    rule_pp_crossing,
    rule_pp_empirical_soft,
)
from ifr_rules import compute_ifr_for_pieces
from pig_pipeline import (
    NEG_INF,
    RuleSeverity,
    build_transition_prior,
    collect_piece_sequences,
    general_match_rate,
    hand_size_factor,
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
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles"),
)
source_checkpoint_dir = os.path.join(os.getcwd(), "checkpoints_bilstm_hybrid")
output_dir = os.path.join(os.getcwd(), "outputs_bilstm_combine_v2")
os.makedirs(output_dir, exist_ok=True)

VAL_RATIO = 0.15
VAL_SEED = 42
MIN_HYBRID_GM_MARGIN = 0.002

train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}

SOFT_GRID = (0.0, -1.0, -1.5, -2.0, -2.5, -3.0, -4.0)
PHYS_GRID = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
TW_GRID = (0.0, 0.5, 1.0, 2.0)


# ---- 統一的違規尺規：IFR + PianoPlayer(和弦 + 交叉) 的 severity 聯集 ----
def reference_severity(fa, fb, na, nb, hf, side) -> RuleSeverity:
    s = RuleSeverity.NONE
    for fn in (rule_ifr_table1, rule_pp_crossing, rule_pp_chord):
        s = max(s, fn(fa, fb, na, nb, hf, side))
    return s


def count_violations(pred, events, side, hand_size, which):
    if len(pred) < 2:
        return 0
    hf = hand_size_factor(hand_size)
    c = 0
    for t in range(1, len(pred)):
        sev = reference_severity(int(pred[t - 1]) + 1, int(pred[t]) + 1, events[t - 1], events[t], hf, side)
        if which == "hard" and sev == RuleSeverity.HARD:
            c += 1
        elif which == "soft" and sev == RuleSeverity.SOFT:
            c += 1
    return c


def make_config(arm: str, hand_size: str, params: dict) -> CombineConfig:
    p = params.get("soft", -2.5)
    if arm == "anchor_ifr":
        terms = ((rule_ifr_table1, NEG_INF, 0.0), (rule_pp_chord, NEG_INF, p))
        return CombineConfig(hand_size=hand_size, rule_terms=terms,
                             transition_weight=params.get("tw", 0.0))
    if arm == "s2_indep_penalties":
        terms = (
            (rule_ifr_table1, NEG_INF, 0.0),
            (rule_pp_chord, NEG_INF, p),
            (rule_pp_empirical_soft, NEG_INF, params.get("soft_emp", 0.0)),
        )
        return CombineConfig(hand_size=hand_size, rule_terms=terms,
                             transition_weight=params.get("tw", 0.0))
    if arm == "s4_hard_union_only":
        terms = (
            (rule_ifr_table1, NEG_INF, 0.0),
            (rule_pp_crossing, NEG_INF, 0.0),
            (rule_pp_chord, NEG_INF, 0.0),
        )
        return CombineConfig(hand_size=hand_size, rule_terms=terms)
    if arm == "s3_ifr_plus_ppgeom":
        terms = ((rule_ifr_table1, NEG_INF, 0.0), (rule_pp_chord, NEG_INF, p))
        return CombineConfig(hand_size=hand_size, rule_terms=terms,
                             phys_weight=params.get("phys", 0.0),
                             transition_weight=params.get("tw", 0.0))
    if arm == "arm4_reach":
        terms = (
            (rule_ifr_table1, NEG_INF, 0.0),
            (rule_pp_chord, NEG_INF, p),
            (rule_hand_span_reach, NEG_INF, params.get("soft_reach", -2.0)),
        )
        return CombineConfig(hand_size=hand_size, rule_terms=terms,
                             transition_weight=params.get("tw", 0.0))
    raise ValueError(arm)


def arm_param_grid(arm: str):
    if arm == "anchor_ifr":
        return [{"soft": s, "tw": tw} for s in SOFT_GRID for tw in TW_GRID]
    if arm == "s2_indep_penalties":
        return [{"soft": s, "soft_emp": se, "tw": tw}
                for s in SOFT_GRID for se in (0.0, -1.0, -2.0, -3.0) for tw in (0.0, 1.0)]
    if arm == "s4_hard_union_only":
        return [{}]
    if arm == "s3_ifr_plus_ppgeom":
        return [{"soft": s, "phys": ph, "tw": tw}
                for s in (0.0, -2.0, -3.0) for ph in PHYS_GRID for tw in (0.0, 1.0)]
    if arm == "arm4_reach":
        return [{"soft": s, "soft_reach": sr, "tw": tw}
                for s in (-2.0, -3.0) for sr in (0.0, -1.5, -3.0, NEG_INF) for tw in (0.0, 1.0)]
    raise ValueError(arm)


def decode_pieces(model, pieces, side, config, prior):
    out = []
    for pc in pieces:
        probs = predict_piece_probs(model, pc)
        out.append(combine_viterbi_decode(probs, pc.events, hand_side=side, config=config,
                                          transition_log_prior=prior))
    return out


def gm_of(pieces, preds):
    y = np.concatenate([p.y for p in pieces])
    yp = np.concatenate(preds)
    return general_match_rate(y, yp), tolerance_match_rate(y, yp, 1)


def eval_split(model, pieces, side, config, prior, hand_size):
    preds = decode_pieces(model, pieces, side, config, prior)
    gm, tol1 = gm_of(pieces, preds)
    hard = sum(count_violations(pr, pc.events, side, hand_size, "hard") for pr, pc in zip(preds, pieces))
    soft = sum(count_violations(pr, pc.events, side, hand_size, "soft") for pr, pc in zip(preds, pieces))
    return {"gm": gm, "tol1": tol1, "hard": hard, "soft": soft,
            "samples": int(sum(len(p.y) for p in pieces))}, preds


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

train_files, val_files = split_train_val_by_piece(train_files_all, val_ratio=VAL_RATIO, seed=VAL_SEED)
print(f"訓練 {len(train_files)} | 驗證 {len(val_files)} 檔")

ARMS = ["anchor_ifr", "s2_indep_penalties", "s4_hard_union_only", "s3_ifr_plus_ppgeom", "arm4_reach"]
rows, ifr_rows, chosen = [], [], {}

for hand_name, cfg in hand_map.items():
    side, channel = cfg["side"], cfg["channel"]
    model_path = os.path.join(source_checkpoint_dir, f"{hand_name.lower()}_bilstm_full.keras")
    if not os.path.exists(model_path):
        print(f"跳過 {hand_name}：找不到 {model_path}")
        continue
    print(f"\n==== {hand_name}：載入 {model_path} ====")
    model = tf.keras.models.load_model(model_path)
    train_pieces = collect_piece_sequences(train_files, channel)
    val_pieces = collect_piece_sequences(val_files, channel)
    prior = build_transition_prior(train_pieces)
    test_pieces_map = {c: collect_piece_sequences(f, channel) for c, f in test_files_map.items()}

    raw_val_gm, _ = gm_of(val_pieces, [np.argmax(predict_piece_probs(model, p), axis=1) for p in val_pieces])
    chosen[hand_name] = {}

    for arm in ARMS:
        best = None
        for params in arm_param_grid(arm):
            conf = make_config(arm, "M", params)
            m, _ = eval_split(model, val_pieces, side, conf, prior, "M")
            key = (m["gm"], -m["hard"], -m["soft"])
            if best is None or key > best[0]:
                best = (key, params, m["gm"])
        use_hybrid = best[2] >= raw_val_gm + MIN_HYBRID_GM_MARGIN
        chosen[hand_name][arm] = {"params": best[1], "val_gm": best[2],
                                  "raw_val_gm": raw_val_gm, "use_hybrid": use_hybrid}
        print(f"[{arm}] val GM={best[2]:.4f} (raw {raw_val_gm:.4f}) "
              f"{'採用' if use_hybrid else '退回raw'} params={best[1]}")

        for comp, tp in test_pieces_map.items():
            if not tp:
                continue
            if use_hybrid:
                conf = make_config(arm, "M", best[1])
                m, preds = eval_split(model, tp, side, conf, prior, "M")
            else:
                preds = [np.argmax(predict_piece_probs(model, p), axis=1) for p in tp]
                gm, tol1 = gm_of(tp, preds)
                hard = sum(count_violations(pr, pc.events, side, "M", "hard") for pr, pc in zip(preds, tp))
                soft = sum(count_violations(pr, pc.events, side, "M", "soft") for pr, pc in zip(preds, tp))
                m = {"gm": gm, "tol1": tol1, "hard": hard, "soft": soft,
                     "samples": int(sum(len(p.y) for p in tp))}
            splits = np.cumsum([len(p.y) for p in tp])[:-1]
            pred_ifr = compute_ifr_for_pieces(tp, side, fingering_override=np.split(np.concatenate(preds), splits))
            gt_ifr = compute_ifr_for_pieces(tp, side)
            rows.append({"hand": hand_name, "arm": arm, "composer": comp, "strategy":
                         ("raw" if not use_hybrid else str(best[1])), **m})
            ifr_rows.append({"hand": hand_name, "arm": arm, "composer": comp,
                             "gt_ifr": gt_ifr["ifr"], "pred_ifr": pred_ifr["ifr"]})
            print(f"    {comp}: GM={m['gm']:.4f} HARD={m['hard']} SOFT={m['soft']} predIFR={pred_ifr['ifr']:.4f}")

    # ---- 消融第 4 項(a)：hand_size 掃描（用 anchor_ifr 的最佳 params）----
    a_params = chosen[hand_name]["anchor_ifr"]["params"]
    a_use = chosen[hand_name]["anchor_ifr"]["use_hybrid"]
    for hs in ("S", "M", "L", "XL"):
        for comp, tp in test_pieces_map.items():
            if not tp:
                continue
            if a_use:
                conf = make_config("anchor_ifr", hs, a_params)
                m, preds = eval_split(model, tp, side, conf, prior, hs)
            else:
                preds = [np.argmax(predict_piece_probs(model, p), axis=1) for p in tp]
                gm, tol1 = gm_of(tp, preds)
                m = {"gm": gm, "tol1": tol1,
                     "hard": sum(count_violations(pr, pc.events, side, hs, "hard") for pr, pc in zip(preds, tp)),
                     "soft": sum(count_violations(pr, pc.events, side, hs, "soft") for pr, pc in zip(preds, tp)),
                     "samples": int(sum(len(p.y) for p in tp))}
            rows.append({"hand": hand_name, "arm": f"handsize_{hs}", "composer": comp,
                         "strategy": f"anchor_ifr@{hs}", **m})
        print(f"[handsize {hs}] done")

df = pd.DataFrame(rows)
save_csv_safe(df, os.path.join(output_dir, "combine_v2_test_results.csv"))
save_csv_safe(pd.DataFrame(ifr_rows), os.path.join(output_dir, "combine_v2_ifr.csv"))
with open(os.path.join(output_dir, "combine_v2_chosen.json"), "w", encoding="utf-8") as f:
    json.dump(chosen, f, indent=2, ensure_ascii=False)

print("\n=== 加權平均 GM / 總違規（依 arm）===")
for arm in df["arm"].unique():
    sub = df[df["arm"] == arm]
    wgm = float((sub["gm"] * sub["samples"]).sum() / sub["samples"].sum())
    print(f"{arm:>22s}: 加權GM={wgm:.4%} | HARD={int(sub['hard'].sum())} | SOFT={int(sub['soft'].sum())}")
print("\n完成。")
