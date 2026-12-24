"""混合曲庫：把 CIPI Henle 1~3 級曲目併入 piece_tiers.csv，跟原本 PIG 150 首
一起分級、一起給循序漸進學習系統（learning_app.py）用。

背景見 `docs/windows_handoff_2026-12-09.md` §6、`TODO.md`「混合曲庫」項、
`nstc_proposal_plan_2026-11-06.md`「練習曲庫：PIG 片段 vs CIPI 完整曲」一節。

定案做法（2026-11-17，使用者已確認）
----
- **保留 PIG**：150 首原封不動留著（有人工指法，過關判定／驗證都繼續用它）。
- **從 CIPI 加入完整曲目**：Henle 1~3 級、109 首（111 個樂章檔，2 首多樂章）。
- **指法**：CIPI 的 `.musicxml` 本身就是正式樂譜，不像 PIG 只有音符事件
  `.txt`，不需要 `transcribe_notes.transcribe_to_musicxml()` 那一步量化轉譜
  （已經在 `transcribe_notes.transcribe_pig_piece()` 裡加了判斷：輸入副檔名
  是 `.musicxml/.xml/.mxl` 就直接跳過轉譜，交給 `infer_fingering.run_inference()`
  標指法）。同曲與 PIG 重疊時，這次**不**做「片段用人工指法、其餘用模型」
  這種逐音拼接——保留 PIG 原本的人工指法列不動，CIPI 的完整曲子另外新增
  一列（模型指法），兩者在曲庫裡並存，重疊只在報告裡列出來，不影響資料結構。
- **分級**：CIPI henle_level 直接用資料集本身的標籤（ground truth，不用模型
  預測），跟 PIG 85 首「配對到 CIPI」的做法一致，一樣標 `henle_source`。
- **技巧特徵**（為了之後「依弱點選曲」鋪路，2026-12-15 使用者與老師討論後
  定案）：不新建標籤系統，直接重用 Phase 1 已驗證過的四個訊號
  （`note_density`／`interval_velocity`／`chord_complexity`／`finger_cost`，
  `piece_difficulty.SIGNAL_COLUMNS`）當技巧特徵——這四個訊號本來就對應不同
  技巧面向（音群密度／跳躍速度／和弦跨度／整體指法成本），PIG 和 CIPI 用
  同一套定義（`piece_difficulty.signals_from_features`），不用再另外設計。

做法
----
1. CIPI henle<=3 的樂章清單 + 四個難度訊號：直接讀 `cipi_difficulty.py` 已經
   算好、快取在 `cipi_cache/cipi_movement_features.csv` 的結果，不重算。
2. piece_id：CIPI 曲子從 `CIPI_PIECE_ID_BASE`（10000）開始遞增，不會跟 PIG
   的 1~150 衝突。
3. PIG 的 `piece_difficulty_scores.csv` 和新的 CIPI 列合併成一份 raw 表，在
   合併後的全集上重新算 note_density_z 等 4 個 z-score 和 difficulty_score
   （維持跟 `piece_difficulty.score_all_pieces()` 同一個定義：z-score 用
   當下這個集合自己的平均/標準差，PIG-only 和混合版因此不是同一把尺，
   這是預期中的行為，不是 bug）。
4. 呼叫 `piece_tiers.assign_henle_tiers()`（沿用既有函式，不重寫分級邏輯）。
5. 備份舊的 PIG-only `piece_tiers.csv`，寫入新的混合版。

用法
----
  python build_mixed_repertoire.py              # 分級＋寫 piece_tiers.csv
  python build_mixed_repertoire.py --limit 5     # 只處理前 5 首 CIPI 曲子，測試用
  python build_mixed_repertoire.py --no-assets   # 只做分級，不產生指法/PDF/參考檔（快）
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

from cipi_difficulty import CACHE_DIR, cipi_dir, load_index
from piece_difficulty import SIGNAL_COLUMNS
from piece_tiers import WEIGHTS_AGG, WEIGHTS_JSON, assign_henle_tiers, load_henle_reference

HERE = os.path.dirname(os.path.abspath(__file__))
CIPI_PIECE_ID_BASE = 10000
MOVEMENT_FEATURES_CSV = os.path.join(CACHE_DIR, "cipi_movement_features.csv")
PIG_SCORES_CSV = os.path.join(HERE, "piece_difficulty_scores.csv")
TIERS_CSV = os.path.join(HERE, "piece_tiers.csv")

# 常見的西方姓名小品詞，Title Case 後要改回小寫（index.json 的 composer 全部大寫）。
_LOWERCASE_PARTICLES = {"van", "von", "de", "der", "den", "di", "le", "la"}


def _format_composer(raw: str) -> str:
    words = raw.strip().split()
    out = [w.lower() if w.lower() in _LOWERCASE_PARTICLES else w.capitalize() for w in words]
    return " ".join(out)


def build_cipi_rows(henle_max: int = 3, limit: int | None = None) -> pd.DataFrame:
    if not os.path.exists(MOVEMENT_FEATURES_CSV):
        raise SystemExit(f"找不到 {MOVEMENT_FEATURES_CSV}，請先跑過 cipi_difficulty.py。")
    mv_df = pd.read_csv(MOVEMENT_FEATURES_CSV)
    mv_df = mv_df.sort_values(["cipi_key", "movement"]).reset_index(drop=True)
    # piece_id 固定用「全部 744 個樂章」裡的排序位置決定，不受 henle_max 篩選範圍影響
    # （2026-12-23 擴充到 henle_max=9 時改的）——這樣之後再調整 henle_max，henle 較低、
    # 已經產生過指法/PDF 資產的曲子 piece_id 不會跟著變動、不用重做。舊版是「篩選後
    # 再從 0 編號」，henle_max 一變全部 CIPI 曲子的 piece_id 都會跟著洗牌。
    mv_df["piece_id"] = CIPI_PIECE_ID_BASE + mv_df.index

    sub = mv_df[mv_df["henle"] <= henle_max].copy()
    if limit:
        sub = sub.head(limit)

    index = load_index()
    n_movements_by_key = sub.groupby("cipi_key")["movement"].transform("count")

    rows = []
    for _, r in sub.iterrows():
        key = r["cipi_key"]
        entry = index[key]
        composer = _format_composer(entry["composer"])
        work_name = entry["work_name"]
        title = work_name if n_movements_by_key.loc[r.name] == 1 else f"{work_name} 第{int(r['movement'])}樂章"
        rows.append({
            "piece_id": int(r["piece_id"]),
            "file_path": os.path.abspath(os.path.join(cipi_dir(), "scores", r["rel_path"])),
            "composer": composer,
            "title": title,
            "note_density": r["note_density"],
            "interval_velocity": r["interval_velocity"],
            "chord_complexity": r["chord_complexity"],
            "finger_cost": r["finger_cost"],
            "source": "CIPI",
            "cipi_key": key,
            "cipi_henle_true": int(r["henle"]),
        })
    return pd.DataFrame(rows)


def build_combined_raw(cipi_rows: pd.DataFrame) -> pd.DataFrame:
    pig_df = pd.read_csv(PIG_SCORES_CSV)[["piece_id", "file_path", "composer", "title"] + SIGNAL_COLUMNS].copy()
    pig_df["source"] = "PIG"
    pig_df["cipi_key"] = None
    pig_df["cipi_henle_true"] = pd.NA

    combined = pd.concat([pig_df, cipi_rows], ignore_index=True)
    for col in SIGNAL_COLUMNS:
        z = (combined[col] - combined[col].mean()) / combined[col].std()
        combined[f"{col}_z"] = z
    combined["difficulty_score"] = combined[[f"{c}_z" for c in SIGNAL_COLUMNS]].mean(axis=1)
    return combined


def extended_henle_reference(cipi_rows: pd.DataFrame) -> dict[int, tuple[int, str]]:
    ref = load_henle_reference()  # PIG 既有的 85 首配對，key 是 PIG piece_id
    for _, r in cipi_rows.iterrows():
        ref[int(r["piece_id"])] = (int(r["cipi_henle_true"]), "cipi")
    return ref


def report_pig_cipi_overlap(cipi_rows: pd.DataFrame, pig_df: pd.DataFrame) -> list[str]:
    """曲名粗略比對（不影響資料結構，只供報告用）：同作曲家、曲名有重疊字串。"""
    notes = []
    for _, c in cipi_rows.iterrows():
        c_title_words = set(c["title"].lower().split())
        for _, p in pig_df.iterrows():
            if c["composer"].split()[-1].lower() not in p["composer"].lower() and p["composer"].lower() not in c["composer"].lower():
                continue
            p_title_words = set(str(p["title"]).lower().split())
            overlap = c_title_words & p_title_words
            if len(overlap) >= 2:
                notes.append(
                    f"  CIPI [{c['piece_id']}] {c['composer']} - {c['title']}  <->  "
                    f"PIG [{p['piece_id']}] {p['composer']} - {p['title']}"
                )
    return notes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--henle-max", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None, help="只處理前 N 首 CIPI 曲子（測試用）")
    ap.add_argument("--output", default=TIERS_CSV)
    args = ap.parse_args()

    print("讀取 CIPI henle<=%d 的樂章特徵..." % args.henle_max)
    cipi_rows = build_cipi_rows(henle_max=args.henle_max, limit=args.limit)
    print(f"  {cipi_rows['cipi_key'].nunique()} 首作品、{len(cipi_rows)} 個樂章檔")

    combined_raw = build_combined_raw(cipi_rows)
    with open(WEIGHTS_JSON, encoding="utf-8") as f:
        weights = json.load(f)[WEIGHTS_AGG]
    ref = extended_henle_reference(cipi_rows)
    tiered = assign_henle_tiers(combined_raw, weights, ref)

    if os.path.exists(args.output):
        backup = os.path.join(HERE, "piece_tiers_pig_only_backup_2026-12-15.csv")
        if not os.path.exists(backup):
            shutil.copy(args.output, backup)
            print(f"已備份舊的（PIG-only）piece_tiers.csv -> {backup}")
    tiered.to_csv(args.output, index=False)
    print(f"\n已將 {len(tiered)} 首曲子（PIG {len(tiered[tiered['source']=='PIG'])} + "
          f"CIPI {len(tiered[tiered['source']=='CIPI'])}）分級，存到 {args.output}\n")
    print(pd.crosstab(tiered["tier_label"], [tiered["source"], tiered["henle_source"]]).to_string(), "\n")

    pig_df = combined_raw[combined_raw["source"] == "PIG"]
    overlap_notes = report_pig_cipi_overlap(cipi_rows, pig_df)
    if overlap_notes:
        print(f"曲名初步比對：{len(overlap_notes)} 組疑似同曲重疊（PIG 保留人工指法，CIPI 另外新增一列模型指法，不互相覆蓋）：")
        for n in overlap_notes:
            print(n)
    else:
        print("曲名初步比對：沒有發現明顯的 PIG/CIPI 同曲重疊。")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
