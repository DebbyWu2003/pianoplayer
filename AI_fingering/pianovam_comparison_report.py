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

from combine_v2 import _FREST_BASE, pp_geometric_cost  # noqa: F401 (借 frest 表算純距離用)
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


def pp_reach_cm(fa: int, fb: int, na: NoteEvent, nb: NoteEvent, hf: float) -> float:
    """給使用者看的直覺版本：跟 `pp_geometric_cost` 用同一套「放鬆手型」假設
    （按 na 時 fa 指落在 na.key_x，fb 指的放鬆位置是 na.key_x + hf*frest 差），
    但只回傳移動到 nb 需要的純距離（公分），不像 `pp_geometric_cost` 那樣
    除以時間、乘上手指力量權重——後者是拿來給模型排序用的抽象「負擔」分數，
    這裡回傳的是使用者看得懂的物理量：「這一步換指，手指要離開原本放鬆的
    位置伸/縮幾公分」。
    """
    if na.is_chord or nb.is_chord:
        return 0.0
    fa_rest, fb_rest = _FREST_BASE[fa], _FREST_BASE[fb]
    if fa_rest is None or fb_rest is None:
        return 0.0
    relaxed_fb = na.key_x + hf * (fb_rest - fa_rest)
    return abs(nb.key_x - relaxed_fb)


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
        reach_real = pp_reach_cm(int(df.loc[i - 1, "real_finger"]), int(df.loc[i, "real_finger"]), na, nb, hf)
        reach_model = pp_reach_cm(int(df.loc[i - 1, "model_finger"]), int(df.loc[i, "model_finger"]), na, nb, hf)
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
                "reach_real_cm": reach_real,
                "reach_model_cm": reach_model,
                "reach_diff_cm": reach_model - reach_real,  # 正值＝模型建議這一步手指要伸得更遠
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

    cost_real_mean = trans["cost_real"].mean()
    pct_diff = (diff_mean / cost_real_mean * 100) if cost_real_mean else float("nan")
    print(f"  換算成相對百分比：模型建議平均比真人彈法{'費力' if pct_diff > 0 else '省力'} "
          f"{abs(pct_diff):.1f}%（相對真人彈法平均負擔的比例，不受無單位分數量表影響）")

    # ------------------------------------------------------------------
    # 使用者看得懂的版本：手指移動距離（公分，真實物理量，不像上面的移動成本
    # 有除以時間、乘手指力量權重那些不好解讀的量表問題）
    # ------------------------------------------------------------------
    print("\n=== 手指移動距離（公分，越小代表手指離開原本放鬆位置越近、越輕鬆） ===")
    print(f"  真實彈法：{trans['reach_real_cm'].mean():.2f} cm")
    print(f"  模型建議：{trans['reach_model_cm'].mean():.2f} cm")
    reach_diff_mean = trans["reach_diff_cm"].mean()
    reach_direction = "模型建議平均要伸得更遠" if reach_diff_mean > 0 else "模型建議平均伸得更近、更省力"
    print(f"  差值：{reach_diff_mean:+.2f} cm（{reach_direction}）")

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
