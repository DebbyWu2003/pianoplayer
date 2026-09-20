"""Phase 4：比對系統——逐音符比對「真實彈奏指法」vs「模型推薦指法」，
並用 PianoPlayer 的移動成本函數算「兩種指法的相對負擔差」。

背景
----
`pianovam_adapter.py` 已經產出 `cross_dataset_detail.csv`：每個音符的
真實指法（來自 `pianovam_finger_prototype.py` 的幾何偵測）跟模型建議指法
（來自 PIG 訓練的 baseline BiLSTM）並排放在一起。這支腳本做
`docs/video_fingering_system_plan_2026-09-20.md` §8 規劃的比對系統：

  1. 逐音符比對相同/不同。
  2. 不同的地方，用 `combine_v2.pp_geometric_cost`（`pianoplayer/hand.py`
     移動成本的無狀態近似，見 §3.2 任務 2 的 `s3_ifr_plus_ppgeom` 消融）
     算「照使用者實際彈的方式」vs「照模型推薦的方式」，這一步移動的相對
     負擔差。
  3. 輸出：整體符合率 + 列出負擔差最大的前 N 個音符位置（附 onset 秒數，
     方便直接跳去影片核對），而不是丟一個籠統分數
     （`advisor_discussion_2026-07-31.md` 已經定調的呈現方式）。

只採信信心 >= `--min-confidence` 的音符（沿用 Phase 1 的門檻），因為負擔
差的計算建立在「真實指法」這個標籤上，標籤不可信，算出來的負擔差也沒有
意義。

手掌大小 `hf` 預設用固定的 "M"；加 `--auto-hand-size` 改成用
`hand_span_estimator.py`（Phase 8）從每筆錄音、每隻手的 Handskeleton
量出來的真實跨度，逐錄音逐手各自算一個 hf，不再是每個人共用同一個預設值。

用法
----
  python pianovam_comparison_report.py --top-n 20
  python pianovam_comparison_report.py --record 2024-02-14_19-10-09 --top-n 10
  python pianovam_comparison_report.py --auto-hand-size --top-n 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from combine_v2 import pp_geometric_cost
from hand_span_estimator import estimate_hf
from pig_pipeline import NoteEvent, hand_size_factor

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

VIDEO_W, VIDEO_H = 1920, 1080

DATA_DIR = os.path.join(os.path.dirname(__file__), "pianovam_sample")


def _event_from_row(row: pd.Series) -> NoteEvent:
    """比對系統只需要 pp_geometric_cost 用到的幾個欄位（midi/onset/key_x/
    is_chord），其餘欄位（duration/chord_id/...）填預設值即可——這裡的
    NoteEvent 只是幾何成本計算的容器，不會拿去跑 Viterbi 解碼。
    """
    from pig_pipeline import is_black_key, keypos_midi

    midi = int(row["midi_note"])
    return NoteEvent(
        midi=midi,
        onset=float(row["onset"]),
        duration=0.0,
        is_black=bool(is_black_key(midi)),
        key_x=keypos_midi(midi),
        is_chord=False,
        chord_id=-1,
        chord_nr=0,
        n_in_chord=1,
    )


def compute_transition_costs(df_hand: pd.DataFrame, hf: float) -> pd.DataFrame:
    """對同一手、依 onset 排序的音符序列，逐步算 real vs model 指法的移動成本。

    回傳的每一列對應「從第 i-1 個音移動到第 i 個音」這個轉移，第 0 個音沒有
    「前一個音」，不產生任何列。
    """
    df = df_hand.sort_values("onset").reset_index(drop=True)
    events = [_event_from_row(r) for _, r in df.iterrows()]

    rows = []
    for i in range(1, len(df)):
        na, nb = events[i - 1], events[i]
        real_cost = pp_geometric_cost(int(df.loc[i - 1, "real_finger"]), int(df.loc[i, "real_finger"]), na, nb, hf)
        model_cost = pp_geometric_cost(
            int(df.loc[i - 1, "model_finger"]), int(df.loc[i, "model_finger"]), na, nb, hf
        )
        rows.append(
            {
                "record": df.loc[i, "record"],
                "hand": df.loc[i, "hand"],
                "idx_in_hand": df.loc[i, "idx_in_hand"],
                "onset": df.loc[i, "onset"],
                "midi_note": df.loc[i, "midi_note"],
                "real_finger": int(df.loc[i, "real_finger"]),
                "model_finger": int(df.loc[i, "model_finger"]),
                "match": bool(df.loc[i, "match"]),
                "confidence": float(df.loc[i, "confidence"]),
                "cost_real": real_cost,
                "cost_model": model_cost,
                "cost_diff": model_cost - real_cost,  # 正值＝模型建議比真人彈法更費力
            }
        )
    return pd.DataFrame(rows)


def build_hf_lookup(records: list[str], data_dir: str) -> dict[tuple[str, str], float]:
    """Phase 8：逐錄音、逐手從 Handskeleton 量真實跨度算 hf，取代固定預設值。"""
    with open(os.path.join(data_dir, "metadata.json"), encoding="utf-8") as f:
        all_meta = json.load(f)
    meta_by_record = {v["record_time"]: v for v in all_meta.values()}

    lookup: dict[tuple[str, str], float] = {}
    for record in records:
        meta = meta_by_record.get(record)
        hs_path = os.path.join(data_dir, "Handskeleton", f"{record}.json")
        if meta is None or not os.path.exists(hs_path):
            continue
        corners_px = np.array([
            tuple(map(float, meta[k].split(","))) for k in ("Point_LT", "Point_RT", "Point_RB", "Point_LB")
        ])
        with open(hs_path, encoding="utf-8") as f:
            hs = json.load(f)
        for hand in ("Left", "Right"):
            hf, span_cm = estimate_hf(hs, hand, VIDEO_W, VIDEO_H, corners_px)
            if hf is not None:
                lookup[(record, hand)] = hf
                print(f"  Phase 8 手掌估計 [{record}/{hand}]：跨度 {span_cm:.1f}cm -> hf={hf:.3f}")
    return lookup


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default=None, help="只跑單一錄音，預設全部")
    ap.add_argument("--min-confidence", type=float, default=0.8)
    ap.add_argument("--hand-size", default="M", help="固定手掌大小（--auto-hand-size 未指定時使用）")
    ap.add_argument("--auto-hand-size", action="store_true",
                     help="改用 Phase 8 從每筆錄音每隻手量出來的真實跨度，取代固定的 --hand-size")
    ap.add_argument("--top-n", type=int, default=15)
    args = ap.parse_args()

    detail_path = os.path.join(DATA_DIR, "outputs", "cross_dataset_detail.csv")
    if not os.path.exists(detail_path):
        raise SystemExit(f"找不到 {detail_path}，請先跑 `python pianovam_adapter.py --all-downloaded`。")

    detail = pd.read_csv(detail_path)
    detail = detail[detail["confidence"] >= args.min_confidence].copy()
    if args.record:
        detail = detail[detail["record"] == args.record]

    default_hf = hand_size_factor(args.hand_size)
    hf_lookup: dict[tuple[str, str], float] = {}
    if args.auto_hand_size:
        print("啟用 --auto-hand-size：逐錄音逐手量測真實跨度（Phase 8）")
        hf_lookup = build_hf_lookup(sorted(detail["record"].unique()), DATA_DIR)
    else:
        print(f"手掌大小 hf={default_hf}（{args.hand_size}，固定預設值，未啟用 --auto-hand-size）")
    print(f"信心門檻 >= {args.min_confidence}，共 {len(detail)} 個音符進入比對")

    all_transitions = []
    for (record, hand), group in detail.groupby(["record", "hand"]):
        if len(group) < 2:
            continue
        hf = hf_lookup.get((record, hand), default_hf)
        all_transitions.append(compute_transition_costs(group, hf))
    if not all_transitions:
        print("沒有足夠的音符可以算轉移成本。")
        return
    trans = pd.concat(all_transitions, ignore_index=True)

    out_path = os.path.join(DATA_DIR, "outputs", "comparison_report.csv")
    trans.to_csv(out_path, index=False)
    print(f"\n逐轉移比對結果已存到 {out_path}")

    # ------------------------------------------------------------------
    # 整體符合率
    # ------------------------------------------------------------------
    match_rate = trans["match"].mean()
    print(f"\n=== 整體符合率（這批轉移） ===")
    print(f"  {match_rate:.1%}（n={len(trans)}）")

    # ------------------------------------------------------------------
    # 平均負擔：模型建議 vs 真實彈法，誰整體上比較省力？
    # ------------------------------------------------------------------
    print("\n=== 平均移動成本（越低越省力，無單位，PianoPlayer 幾何成本近似值） ===")
    print(f"  真實彈法：{trans['cost_real'].mean():.3f}")
    print(f"  模型建議：{trans['cost_model'].mean():.3f}")
    diff_mean = trans["cost_diff"].mean()
    direction = "模型建議平均比真人彈法更費力" if diff_mean > 0 else "模型建議平均比真人彈法更省力"
    print(f"  差值：{diff_mean:+.3f}（{direction}）")

    # ------------------------------------------------------------------
    # 最偏離／最耗費的前 N 個音符（不同指法 + cost_diff 最大，依 |cost_diff| 排序）
    # ------------------------------------------------------------------
    diverging = trans[~trans["match"]].copy()
    diverging["abs_cost_diff"] = diverging["cost_diff"].abs()
    top = diverging.sort_values("abs_cost_diff", ascending=False).head(args.top_n)

    print(f"\n=== 前 {args.top_n} 個最偏離的音符（指法不同，依負擔差排序） ===")
    for _, r in top.iterrows():
        mm, ss = divmod(r["onset"], 60)
        print(
            f"  [{r['record']}] {r['hand']:>5s}  影片第 {int(mm)}:{ss:05.2f}"
            f"  MIDI={int(r['midi_note'])}  真實=指{int(r['real_finger'])} 建議=指{int(r['model_finger'])}"
            f"  負擔差={r['cost_diff']:+.2f}"
        )


if __name__ == "__main__":
    main()
