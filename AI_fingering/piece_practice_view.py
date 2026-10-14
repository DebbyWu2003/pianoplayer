"""方向 2 Phase 3（選項 B，先做出能動的版本）：不產生正式五線譜，改用
piano-roll 風格的練習畫面——時間軸 × 鍵盤位置，每個音畫一條色塊，標上
AI 建議指法數字。

背景
----
`docs/advisor_tasks_report_2026-10-14.md`「方向 2」規劃：Phase 3 原本想
直接輸出標好指法的正式樂譜（MusicXML），但發現 PIG 的 150 首曲子只有
音符資料（`.txt`），沒有五線譜版面/記譜資訊，`infer_fingering.py` 遇到
這種輸入會自動降級成純文字輸出，產生不出真正的樂譜。

跟使用者討論後決定：**先做這個 piano-roll 版本（選項 B）當能動的第一版**，
之後再做「選項 A：從音符資料轉譜成正式 MusicXML」（這同時也能解決
`app.py` 對任意使用者演奏輸出樂譜那個已經記錄的未來項目，一次解決兩個
任務）——這支檔案只負責選項 B，不是最終版本。

方法：全部重用現有的模型推論邏輯，只有畫圖本身是新的
----
1. 重用 `pianoplayer.core.load_note_sequences`（`infer_fingering.py` 的
   `run_inference()` 也是用這個）讀任意支援格式（PIG `.txt`／MIDI／
   MusicXML）的音符序列，拆成左右手兩組 `INote`。
2. 重用 `infer_fingering.annotate_hand_with_model`（已經做好、訓練好的
   BiLSTM + hybrid 解碼）幫每個音算出 AI 建議指法，直接寫回
   `INote.fingering`。
3. 新的部分：用 matplotlib 畫 piano roll——x 軸是時間（秒），y 軸是鍵盤
   水平位置，每個音畫一條從 onset 到 onset+duration 的橫條，顏色分左右
   手，橫條上標指法數字。

   ⚠️ 實測踩到的坑：`INote.x`（鍵盤水平位置）**只有從 MusicXML 讀譜時
   才會算好**，`pianoplayer.scorereader.reader_PIG`（讀 PIG `.txt` 用的
   reader）完全沒有設定這個欄位，預設值是 `0.0`——如果直接拿 `note.x`
   畫圖，所有音符會疊在同一個 y 位置，圖會變成一堆看不出音高的直條紋。
   改成自己用 `pianoplayer.models.keypos_midi(note.pitch)` 從 MIDI 音高
   現算鍵盤位置（`note.pitch` 這個欄位兩種 reader 都有正確設定），不依賴
   `note.x`。

用法
----
  python piece_practice_view.py --input xxx.txt --output practice.png
  python piece_practice_view.py --piece-id 17 --output practice.png
  （--piece-id 直接用 PIG 曲子編號，自動從 piece_difficulty.py 的
  list_pig_pieces() 找到對應檔案，方便測試/批次處理現有 150 首曲子）
"""

from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf

matplotlib.use("Agg")  # 純存檔用，不需要互動視窗（跟其他本專案的畫圖腳本一致）
matplotlib.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "SimSun"]
matplotlib.rcParams["axes.unicode_minus"] = False  # 中文字體底下負號會變方塊，關掉用 ASCII 減號

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pianoplayer.core import load_note_sequences
from pianoplayer.models import AnnotateOptions, keypos_midi

import infer_fingering
from infer_fingering import HAND_MAP, annotate_hand_with_model
from piece_difficulty import list_pig_pieces

# infer_fingering.py 預設指向 checkpoints_bilstm_hybrid_only/，但這台機器
# （以及一般新 clone 這個 repo 的情況）只有 checkpoints_bilstm_hybrid/ 這個
# 已訓練好、驗證過 69.04% GM 的正式 production checkpoint（見
# docs/thesis_training_summary_2026-10-07.md）——bilstm_hybrid_only 這個
# 變體看起來從沒在這台機器訓練過、也沒有隨 repo 一起發布（checkpoints_*/
# 整個被 gitignore）。這裡只是把路徑導去「現有的、能動的」checkpoint，
# 不去動 infer_fingering.py 本身的預設值，避免影響它既有的呼叫端。
infer_fingering.CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints_bilstm_hybrid")

HAND_COLORS = {"right": "#3B82C4", "left": "#E08E45"}  # 跟 docs/skill 慣用的柔和對比色一致
HAND_LABELS = {"right": "右手", "left": "左手"}


def resolve_piece_input(piece_id: int | None, input_path: str | None) -> str:
    if input_path:
        return input_path
    if piece_id is None:
        raise SystemExit("需要指定 --input 或 --piece-id 其中一個。")
    pieces = list_pig_pieces()
    match = next((p for p in pieces if p["piece_id"] == piece_id), None)
    if match is None:
        raise SystemExit(f"piece_id={piece_id} 不在 PIG 150 首曲子清單裡。")
    return match["file_path"]


def load_and_annotate(input_path: str) -> dict[str, list]:
    """回傳 {"right": [INote,...], "left": [INote,...]}，.fingering 已經是
    AI 建議指法（1-5）。重用 infer_fingering.py 完全相同的載入＋推論邏輯，
    不是重寫一套。
    """
    options = AnnotateOptions(filename=input_path, outputfile="unused.xml", quiet=True)
    ns = options.to_namespace()
    ns._show_progress = False
    _xmlfn, _score_info, rh_noteseq, lh_noteseq = load_note_sequences(ns)

    result: dict[str, list] = {}
    for hand_name, side_key in (("RH", "right"), ("LH", "left")):
        noteseq = rh_noteseq if side_key == "right" else lh_noteseq
        if not noteseq:
            continue
        side = HAND_MAP[hand_name]["side"]
        model = tf.keras.models.load_model(infer_fingering._model_path(hand_name))
        infer_fingering.ensure_decode_artifacts(hand_name, HAND_MAP[hand_name]["channel"], model)
        policy = infer_fingering.load_decode_policy(hand_name)
        prior = infer_fingering.load_transition_prior(hand_name)
        annotate_hand_with_model(noteseq, side, model, policy, prior)
        result[side_key] = noteseq
    return result


def render_piano_roll(hands: dict[str, list], output_path: str, title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(14, 6))

    for side_key, noteseq in hands.items():
        color = HAND_COLORS[side_key]
        for note in noteseq:
            y = keypos_midi(note)  # 鍵盤水平位置（cm），不能用 note.x（PIG txt 讀進來沒設定，見檔頭說明）
            ax.barh(
                y, width=max(note.duration, 0.05), left=note.time, height=1.5,
                color=color, edgecolor="white", linewidth=0.3, alpha=0.9,
            )
            finger = getattr(note, "fingering", 0)
            if finger:
                ax.text(
                    note.time + max(note.duration, 0.05) / 2, y, str(finger),
                    ha="center", va="center", fontsize=6, color="white", fontweight="bold",
                )

    handles = [plt.Rectangle((0, 0), 1, 1, color=HAND_COLORS[k]) for k in hands]
    labels = [HAND_LABELS[k] for k in hands]
    ax.legend(handles, labels, loc="upper right")

    ax.set_xlabel("時間（秒）")
    ax.set_ylabel("鍵盤位置（左→右 = 低音→高音）")
    ax.set_title(title or "練習畫面：音符 + AI 建議指法")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="任意 infer_fingering.py 支援的格式（.txt/.mid/.musicxml...）")
    ap.add_argument("--piece-id", type=int, default=None, help="直接用 PIG 曲子編號（跟 --input 擇一）")
    ap.add_argument("--output", default="practice_view.png")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    input_path = resolve_piece_input(args.piece_id, args.input)
    print(f"讀取：{input_path}")
    hands = load_and_annotate(input_path)
    total_notes = sum(len(ns) for ns in hands.values())
    print(f"已算出 {total_notes} 個音符的 AI 建議指法，畫練習畫面...")
    render_piano_roll(hands, args.output, title=args.title)
    print(f"完成，已存到 {args.output}")


if __name__ == "__main__":
    main()
