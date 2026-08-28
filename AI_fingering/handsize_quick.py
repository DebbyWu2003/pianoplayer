"""消融第 4 項(a) 專用小腳本：拿 IFR-only 解碼，只掃 hand_size ∈ {S,M,L,XL}，
量現有規則裡唯一真的吃 hf 的地方（和弦跨度門檻）對 GM / 違規的影響。凍結 baseline
模型，不重新訓練。"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

from bilstm_common import predict_piece_probs
from combine_v2 import CombineConfig, combine_viterbi_decode, rule_ifr_table1, rule_pp_chord
from pig_pipeline import (
    NEG_INF,
    RuleSeverity,
    build_transition_prior,
    collect_piece_sequences,
    general_match_rate,
    hand_size_factor,
    split_train_val_by_piece,
)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

folder_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "PianoFingeringDataset_v1.2", "PianoFingeringDataset_v1.2", "FingeringFiles")
train_ids = set(range(31, 151))
test_ids_map = {"Bach": set(range(1, 11)), "Mozart": set(range(11, 21)), "Chopin": set(range(21, 31))}
hand_map = {"RH": {"channel": 0, "side": "right"}, "LH": {"channel": 1, "side": "left"}}
# anchor_ifr 在 combine_v2 選到的解碼超參數（RH/LH 都是 soft=-1.0, tw=0.5, 採用 hybrid）
BEST = {"RH": dict(soft=-1.0, tw=0.5), "LH": dict(soft=-1.0, tw=0.5)}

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
train_files, val_files = split_train_val_by_piece(train_files_all, 0.15, 42)


def chord_soft_violations(pred, events, hf, side):
    c = 0
    for t in range(1, len(pred)):
        if rule_pp_chord(int(pred[t - 1]) + 1, int(pred[t]) + 1, events[t - 1], events[t], hf, side) == RuleSeverity.SOFT:
            c += 1
    return c


rows = []
for hand_name, cfg in hand_map.items():
    side, channel = cfg["side"], cfg["channel"]
    model = tf.keras.models.load_model(
        os.path.join(os.getcwd(), "checkpoints_bilstm_hybrid", f"{hand_name.lower()}_bilstm_full.keras"))
    train_pieces = collect_piece_sequences(train_files, channel)
    prior = build_transition_prior(train_pieces)
    b = BEST[hand_name]
    for hs in ("S", "M", "L", "XL"):
        conf = CombineConfig(hand_size=hs, transition_weight=b["tw"],
                             rule_terms=((rule_ifr_table1, NEG_INF, 0.0), (rule_pp_chord, NEG_INF, b["soft"])))
        hf = hand_size_factor(hs)
        for comp, files in test_files_map.items():
            tp = collect_piece_sequences(files, channel)
            preds = [combine_viterbi_decode(predict_piece_probs(model, p), p.events, hand_side=side,
                                            config=conf, transition_log_prior=prior) for p in tp]
            y = np.concatenate([p.y for p in tp]); yp = np.concatenate(preds)
            csoft = sum(chord_soft_violations(pr, pc.events, hf, side) for pr, pc in zip(preds, tp))
            rows.append({"hand": hand_name, "hand_size": hs, "composer": comp,
                         "gm": general_match_rate(y, yp), "samples": len(y), "chord_soft_viol": csoft})
            print(f"{hand_name} {hs} {comp}: GM={general_match_rate(y,yp):.4f} chordSOFT={csoft}")

df = pd.DataFrame(rows)
os.makedirs("outputs_bilstm_combine_v2", exist_ok=True)
df.to_csv("outputs_bilstm_combine_v2/handsize_sweep.csv", index=False)
print("\n=== 依 hand_size 的加權平均 GM ===")
for (h, hs), s in df.groupby(["hand", "hand_size"]):
    print(f"{h} {hs}: wGM={(s.gm*s.samples).sum()/s.samples.sum():.4f} totalChordSOFT={int(s.chord_soft_viol.sum())}")
for hs, s in df.groupby("hand_size"):
    print(f"ALL {hs}: wGM={(s.gm*s.samples).sum()/s.samples.sum():.4f}")
