"""Phase 9：把 Phase 1、2、4、6、7、8 已經寫好、驗證過的函式串成一條
完整管線——給使用者自己的影片 + MIDI 檔 + 鍵盤校正，跑出完整比對報告。

不是新的研究，純粹是把既有模組接起來：

  影片 --[Phase 6 video_hand_extractor]--> Handskeleton
  MIDI --[Phase 9 midi_note_reader]-------> 音符表格
  Handskeleton + 音符表格 + 校正 --[Phase 2 run_finger_detection]--> 真實指法
  真實指法 --[Phase 1 build_hand_piece/predict_piece]--> + 模型建議指法
  兩者 --[Phase 4 compute_transition_costs, Phase 8 estimate_hf]--> 比對報告

用法
----
  from pipeline import analyze
  report = analyze(
      video_path="my_video.mp4",
      midi_path="my_performance.mid",
      calibration={"Point_LT": "121, 355", "Point_RT": "1839, 345",
                   "Point_RB": "1839, 558", "Point_LB": "120, 564"},
  )
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd

from audio_midi_align import estimate_offset_seconds
from combine_v2 import pp_geometric_cost
from emotion_scoring import arousal_following_score, category_consistency_score, generate_advice, target_arousal_from_reference
from expression_cues import extract_cues
from hand_span_estimator import estimate_hf, keyboard_px_per_cm
from key_grid_refine import refine_calibration_for_frame
from midi_note_reader import read_midi_as_notes, read_midi_pedal, read_midi_pedal_curve
from performance_alignment import align_performance_to_reference, build_self_alignment
from pianovam_adapter import build_hand_piece, load_models, predict_piece
from pianovam_comparison_report import _event_from_row, pp_reach_cm
from pianovam_finger_prototype import corners_from_meta, run_finger_detection
from pig_pipeline import hand_size_factor
from sound_metrics import articulation, dynamics, note_accuracy, sound_summary, timing
from video_hand_extractor import extract as extract_handskeleton
from visualize_key_grid import find_first_usable_frame

VIDEO_W, VIDEO_H = 1920, 1080  # 假設輸入影片跟 PianoVAM 一樣是 1920x1080；
# 非此解析度時，Phase 2/8 的正規化座標運算不受影響（MediaPipe 輸出本來就是
# 0~1 正規化座標），只有這裡的 VIDEO_W/VIDEO_H 需要跟實際影片解析度一致，
# 否則 Phase 8 手掌跨度換算的 px 計算比例會偏移——正式串接時應該從
# `cv2.VideoCapture` 讀實際寬高，這裡先寫死給雛形用。


def _rapid_repeat_match_rate(trans: pd.DataFrame, detail_df: pd.DataFrame) -> float | None:
    """`trans` 每一列是一個音符轉移（用後面那個音符的 hand/onset 代表這次
    判斷），這裡用 (hand, onset) 當 key 配對回 `detail_df` 的 `is_rapid_repeat`
    旗標——用 merge 而不是單看 onset，避免左右手剛好同一個 onset 時間點
    撞在一起被誤判成同一個音符。"""
    if trans.empty:
        return None
    flags = detail_df[["hand", "onset", "is_rapid_repeat"]]
    joined = trans.merge(flags, on=["hand", "onset"], how="left")
    risky = joined[joined["is_rapid_repeat"].fillna(False)]
    return float(risky["match"].mean()) if len(risky) else None


def analyze(
    video_path: str,
    midi_path: str,
    calibration: dict,
    *,
    checkpoint_dir: str = "checkpoints_bilstm_hybrid",
    hand_size_mode: str = "auto",  # "auto" 用 Phase 8 估計；其餘視為固定尺寸字串（"S"/"M"/"L"...）
    min_confidence: float = 0.8,
    top_n: int = 15,
    work_dir: str | None = None,
    auto_align_audio: bool = True,
    align_search_window_s: float = 20.0,
    auto_refine_keyboard: bool = True,
    sound_analysis: bool = False,
    reference: dict | None = None,
    target_emotion: str | None = None,
) -> dict:
    """跑完整管線，回傳一個 dict：
      summary: 整體符合率、平均成本等摘要數字
      detail: 逐音符明細 DataFrame
      transitions: 逐轉移比對 DataFrame（含負擔差）
      top_divergent: 負擔差最大的前 N 個轉移
      audio_align: 影片音軌 ↔ MIDI 自動對時的結果（offset_seconds/confidence/
                   error，見 `audio_midi_align.estimate_offset_seconds`）
      key_grid_refine: 鍵盤幾何自動修正的結果（degree/cv_error/
                   n_black_keys_detected/error，見 `key_grid_refine.
                   refine_calibration_for_frame`）
      pedal: 踏板（CC64）踩下區間列表（秒），已套用跟音符時間軸同樣的 audio-align 位移
      sound: `sound_analysis=True` 時才有（見下方），預設 `None`
      emotion: `sound_analysis=True` 時才有（見下方，Phase B5），預設 `None`

    `sound_analysis=True`（Phase A5，預設 `False` 維持舊行為）時，額外用 Phase A2/A3 的
    `performance_alignment`／`sound_metrics` 算聲音表現（正確性/節奏/力度/奏法 + 加權
    總分），回傳 dict 多一個 `"sound"` 鍵：
      `{"note_accuracy", "timing", "dynamics", "articulation"}`：
          各自是 `sound_metrics.*()` 的完整回傳值（`raw`/`score_0_100`/`n`/`notes_zh`）。
      `"overall"`／`"sub"`／`"advice_zh"`：`sound_metrics.sound_summary()` 的回傳值。
    有給 `reference`（`learning_gate.load_or_generate_reference_fingering()` 讀出來的
    固定指法）時，正確性/節奏才會真的計分；沒給的話這兩項的 `score_0_100` 是 `None`
    （只回饋「沒有參考無法評估」），力度/奏法則不需要參考，照樣能評（只是少了跟參考
    符合度那一部分）。`target_emotion` 轉給 `timing()`/`dynamics()`，目標情緒落在
    `sound_metrics.RUBATO_TOLERANT_EMOTIONS` 時速度穩定度的扣分權重會降低。

    同樣在 `sound_analysis=True` 時，額外用 Phase B1/B2/B3 的
    `expression_cues`／`emotion_scoring` 算情緒表現，回傳 dict 多一個 `"emotion"` 鍵：
      `{"target_emotion", "cues", "target_arousal", "consistency", "arousal_following",
      "advice_zh"}`。`cues` 是 `expression_cues.extract_cues()` 的逐片段 DataFrame
      （含 `perf_arousal` 欄），`target_arousal` 是對齊好的目標曲線（沒有 `reference`
      時是 `None`）——這兩者合起來就是「目標 vs 演奏」曲線圖需要的原始資料。
      `target_emotion` 不是 `None` 也不是「不指定」時，`consistency` 才會真的計分
      （`emotion_scoring.category_consistency_score()` 的完整回傳值）；`arousal_
      following`（`emotion_scoring.arousal_following_score()`）不受 `target_emotion`
      影響，只要有 `reference` 就會算（這是「不指定」模式的主分數，也是所有模式都該
      參考的分數，但效度只驗證到 r≈0.2，`notes_zh` 固定會標示「參考用」）。
      **情緒表現沒有標準答案，這裡評的是演奏的表情處理有沒有往選的方向走**，這個分數
      不影響 `learning_gate` 的過關判定（決策 D3）。

    `auto_align_audio=True`（預設）時，會先用影片音軌跟 MIDI 做 cross-
    correlation 估計兩者的時間差，把 MIDI 的時間戳位移過去再繼續跑——使用者
    不用再自己剪片剪到同一個起始點。影片沒有音軌或偵測失敗時自動退回
    offset=0（維持原來「假設兩者已經對好」的行為），細節寫在 `audio_align`
    裡讓呼叫端（例如 Gradio app）可以顯示給使用者判斷要不要相信這次對齊。

    `auto_refine_keyboard=True`（預設）時，會從校正影格自動偵測真實黑鍵
    像素位置，擬合一條修正曲線校正「4 角點 + 理想等距模型」的系統性偏差
    （驗證結果見 `validate_key_grid_refine.py`：獨立驗證集上平均誤差降低
    36~54%）。黑鍵被擋住偵測不到時自動退回原本的理論模型，不會讓結果
    變差，細節寫在 `key_grid_refine` 裡。
    """
    work_dir = work_dir or tempfile.mkdtemp(prefix="pianofinger_")
    os.makedirs(work_dir, exist_ok=True)

    print("[1/9] 讀取 MIDI 音符 ...")
    notes = read_midi_as_notes(midi_path)
    pedal = read_midi_pedal(midi_path)
    pedal_curve = read_midi_pedal_curve(midi_path)  # 半踏板深度，給 articulation() 用
    print(f"      共 {len(notes)} 個音符、{len(pedal)} 段踏板區間")

    print("[2/9] 對齊影片音軌跟 MIDI 的時間軸 ...")
    audio_align: dict = {"offset_seconds": 0.0, "confidence": 0.0}
    if auto_align_audio:
        audio_align = estimate_offset_seconds(video_path, midi_path, search_window_s=align_search_window_s)
        if audio_align.get("error"):
            print(f"      對齊失敗，沿用 0 秒時間差：{audio_align['error']}")
        else:
            offset = audio_align["offset_seconds"]
            print(f"      偵測到時間差 {offset:+.3f} 秒（信心分數 {audio_align['confidence']:.1f}），已套用到 MIDI 時間戳")
            notes = notes.copy()
            for col in ("onset", "key_offset", "frame_offset"):
                notes[col] = notes[col] + offset
            pedal = [(start + offset, end + offset) for start, end in pedal]
            pedal_curve = [(t + offset, v) for t, v in pedal_curve]

    print("[3/9] 自動修正鍵盤幾何（用偵測到的真實黑鍵位置校正理論模型）...")
    corners_px = corners_from_meta(calibration)
    key_grid_refine: dict = {"refined_key_x_ratio": None, "error": "auto_refine_keyboard=False，未嘗試"}
    key_x_ratio_to_use = None
    if auto_refine_keyboard:
        calib_frame = find_first_usable_frame(video_path)
        key_grid_refine = refine_calibration_for_frame(calib_frame, corners_px)
        if key_grid_refine.get("error"):
            print(f"      修正失敗，沿用理論模型：{key_grid_refine['error']}")
        else:
            key_x_ratio_to_use = key_grid_refine["refined_key_x_ratio"]
            print(f"      偵測到 {key_grid_refine['n_black_keys_detected']}/36 個黑鍵、"
                  f"{key_grid_refine['n_white_boundaries_used']}/51 個可信白鍵邊界，"
                  f"修正曲線次數 {key_grid_refine['degree']}，held-out 誤差 "
                  f"{key_grid_refine['cv_error'] / (1 / 51):.3f} 個琴鍵寬")

    print("[4/9] 對影片跑 MediaPipe Hands 抽取手部關鍵點 ...")
    hs_path = os.path.join(work_dir, "handskeleton.json")
    extract_handskeleton(video_path, hs_path)
    import json
    with open(hs_path, encoding="utf-8") as f:
        hs = json.load(f)

    print("[5/9] 判斷每個音符的左右手與指法 ...")
    detail = run_finger_detection(
        notes, hs, corners_px, strong_threshold=min_confidence, swap_hands=False,
        key_x_ratio=key_x_ratio_to_use,
    )
    detail["velocity"] = notes["velocity"].values
    detail["frame_offset"] = notes["frame_offset"].values

    print("[6/9] 載入模型、推論建議指法 ...")
    models = load_models(checkpoint_dir)
    detail_valid = detail[detail["hand"].notna()].copy()
    detail_rows = []
    for hand_name in ("Right", "Left"):
        built = build_hand_piece(detail_valid, hand_name, piece_id=0, file_tag="user_video")
        if built is None:
            continue
        piece, confidence, is_ambiguous = built
        y_pred = predict_piece(models[hand_name], piece)
        y_true = piece.y
        # `build_hand_piece` 內部做的事就是「取這隻手、依 onset 排序」，順序
        # 跟這裡重新篩選/排序一次的結果逐筆對齊，用來把 is_rapid_repeat 這個
        # `pianovam_adapter.build_hand_piece` 沒有回傳的欄位接回來——不改
        # `build_hand_piece` 本身（其他呼叫端如 validate_ifr_on_pianovam.py
        # 用的是原本 3 個回傳值，不想動共用函式的簽章）。
        hand_rows = detail_valid[detail_valid["hand"] == hand_name].sort_values("onset").reset_index(drop=True)
        rapid_repeat_flags = hand_rows["is_rapid_repeat"].values
        velocities = hand_rows["velocity"].values
        key_offsets = hand_rows["key_offset"].values
        frame_offsets = hand_rows["frame_offset"].values
        for idx, (event, real_f, model_f, conf, amb, rapid, vel, ko, fo) in enumerate(
            zip(piece.events, y_true, y_pred, confidence, is_ambiguous, rapid_repeat_flags,
                velocities, key_offsets, frame_offsets)
        ):
            detail_rows.append({
                "hand": hand_name, "idx_in_hand": idx, "onset": event.onset, "midi_note": event.midi,
                "real_finger": int(real_f) + 1, "model_finger": int(model_f) + 1,
                "match": bool(real_f == model_f), "confidence": float(conf), "is_ambiguous": bool(amb),
                "is_rapid_repeat": bool(rapid),
                "velocity": float(vel), "key_offset": float(ko), "frame_offset": float(fo),
            })
    detail_df = pd.DataFrame(detail_rows)

    print("[7/9] 算負擔差、產生報告 ...")
    if hand_size_mode == "auto":
        hf_by_hand = {}
        for hand in ("Left", "Right"):
            hf, span_cm = estimate_hf(hs, hand, VIDEO_W, VIDEO_H, corners_px, swap_hands=False)
            hf_by_hand[hand] = hf if hf is not None else hand_size_factor("M")
            print(f"      {hand} 手掌估計 hf={hf_by_hand[hand]:.3f}"
                  + (f"（跨度 {span_cm:.1f}cm）" if span_cm is not None else "（量不到，退回 M 預設）"))
    else:
        default_hf = hand_size_factor(hand_size_mode)
        hf_by_hand = {"Left": default_hf, "Right": default_hf}

    scored = detail_df[detail_df["confidence"] >= min_confidence].copy()
    n_low_confidence_excluded = int((detail_df["confidence"] < min_confidence).sum())
    # 2026-10-20：拿 PianoVAM 官方人工標註驗證過，`is_rapid_repeat`
    # （同一個鍵快速反覆敲擊）這類音符即使信心分數滿分也常常判斷錯
    # （`pianovam_finger_prototype.py` 檔頭有完整說明），信心門檻完全
    # 篩不掉這類風險，所以額外獨立統計出來，供報告使用者／後續人工複核
    # 時留意，不是拿來改變 match_rate／cost_diff 這些既有指標的篩選邏輯。
    n_rapid_repeat = int(detail_df["is_rapid_repeat"].sum())
    all_transitions = []
    for hand, group in scored.groupby("hand"):
        if len(group) < 2:
            continue
        hf = hf_by_hand.get(hand, hand_size_factor("M"))
        df_sorted = group.sort_values("onset").reset_index(drop=True)
        events = [_event_from_row(r) for _, r in df_sorted.iterrows()]
        for i in range(1, len(df_sorted)):
            na, nb = events[i - 1], events[i]
            real_cost = pp_geometric_cost(int(df_sorted.loc[i - 1, "real_finger"]), int(df_sorted.loc[i, "real_finger"]), na, nb, hf)
            model_cost = pp_geometric_cost(int(df_sorted.loc[i - 1, "model_finger"]), int(df_sorted.loc[i, "model_finger"]), na, nb, hf)
            reach_real = pp_reach_cm(int(df_sorted.loc[i - 1, "real_finger"]), int(df_sorted.loc[i, "real_finger"]), na, nb, hf)
            reach_model = pp_reach_cm(int(df_sorted.loc[i - 1, "model_finger"]), int(df_sorted.loc[i, "model_finger"]), na, nb, hf)
            all_transitions.append({
                "hand": hand, "onset": df_sorted.loc[i, "onset"], "midi_note": df_sorted.loc[i, "midi_note"],
                "real_finger": int(df_sorted.loc[i, "real_finger"]), "model_finger": int(df_sorted.loc[i, "model_finger"]),
                "match": bool(df_sorted.loc[i, "match"]), "cost_real": real_cost, "cost_model": model_cost,
                "cost_diff": model_cost - real_cost,
                "reach_real_cm": reach_real, "reach_model_cm": reach_model,
                "reach_diff_cm": reach_model - reach_real,
            })
    trans = pd.DataFrame(all_transitions)

    if len(trans) == 0:
        summary = {
            "match_rate": None, "cost_real_mean": None, "cost_model_mean": None, "n_transitions": 0,
            "n_low_confidence_excluded": n_low_confidence_excluded, "n_rapid_repeat_notes": n_rapid_repeat,
        }
        top_divergent = pd.DataFrame()
    else:
        cost_real_mean = float(trans["cost_real"].mean())
        cost_diff_mean = float(trans["cost_diff"].mean())
        summary = {
            "match_rate": float(trans["match"].mean()),
            "cost_real_mean": cost_real_mean,
            "cost_model_mean": float(trans["cost_model"].mean()),
            "cost_diff_mean": cost_diff_mean,
            "cost_diff_pct": (cost_diff_mean / cost_real_mean * 100) if cost_real_mean else None,
            "reach_real_cm_mean": float(trans["reach_real_cm"].mean()),
            "reach_model_cm_mean": float(trans["reach_model_cm"].mean()),
            "reach_diff_cm_mean": float(trans["reach_diff_cm"].mean()),
            "n_transitions": int(len(trans)),
            "hf_by_hand": hf_by_hand,
            # 2026-10-20 新增：原本 `scored` 篩選信心分數時是靜默排除，使用者
            # 看不到「報告其實只算了多少比例的音符」；`n_rapid_repeat_notes`
            # 則是信心分數抓不到的額外風險類別（見上面註解），即使不影響
            # match_rate 的計算方式，也該讓使用者知道這份報告裡有多少音符
            # 屬於這類「即使系統很有信心、也還是建議打折扣看」的情況。
            "n_low_confidence_excluded": n_low_confidence_excluded,
            "n_rapid_repeat_notes": n_rapid_repeat,
            "rapid_repeat_match_rate": _rapid_repeat_match_rate(trans, detail_df),
        }
        diverging = trans[~trans["match"]].copy()
        diverging["abs_cost_diff"] = diverging["cost_diff"].abs()
        top_divergent = diverging.sort_values("abs_cost_diff", ascending=False).head(top_n)

    sound = None
    emotion = None
    if sound_analysis:
        print("[8/9] 評估聲音表現（正確性/節奏/力度/奏法）...")
        if reference is not None:
            alignment = align_performance_to_reference(detail_df, reference)
            acc = note_accuracy(alignment)
        else:
            # 2026-12-18：音符正確性沒有「應該彈什麼」的答案可以比，沒有參考就真的沒辦法
            # 計算，維持固定的說明文字。節奏（`tim`）改成一定呼叫 `timing()`——沒有參考時
            # `timing()` 內部會自己切到「自己跟自己比」的替代算法，不是像這裡一樣直接給
            # 假資料；以前這裡連 `timing()` 都沒呼叫，等於新算法寫了也沒接上去。
            alignment = build_self_alignment(detail_df)
            acc = {
                "raw": {}, "score_0_100": None, "n": 0,
                "notes_zh": ["沒有提供練習參考（reference），只能描述演奏本身，無法評估跟參考的符合度。"],
            }
        tim = timing(alignment, target_emotion=target_emotion)
        dyn = dynamics(alignment, reference or {}, target_emotion=target_emotion)
        art = articulation(alignment, pedal, pedal_curve=pedal_curve)
        sound_overall = sound_summary(acc, tim, dyn, art)
        sound = {
            "note_accuracy": acc, "timing": tim, "dynamics": dyn, "articulation": art,
            "overall": sound_overall["overall"], "sub": sound_overall["sub"],
            "advice_zh": sound_overall["advice_zh"],
        }

        print("[9/9] 評估情緒表現（表情線索一致性/arousal 曲線跟隨度）...")
        cues = extract_cues(alignment, pedal)
        if target_emotion and target_emotion != "不指定":
            consistency = category_consistency_score(cues, target_emotion)
            emotion_advice = generate_advice(cues, target_emotion)
        else:
            consistency = {
                "raw": {}, "score_0_100": None, "n": 0,
                "notes_zh": ["沒有指定目標情緒，只看 arousal 曲線跟隨度。"],
            }
            emotion_advice = []
        target_arousal = None
        if reference is not None:
            target_arousal = target_arousal_from_reference(reference)
            arousal_following = arousal_following_score(cues["perf_energy"], target_arousal)
        else:
            arousal_following = {
                "raw": {}, "score_0_100": None, "n": 0,
                "notes_zh": ["沒有提供練習參考，無法算目標 arousal 曲線。"],
            }
        emotion = {
            # `target_arousal` 保留原始曲線（不只是分數），方便呼叫端（例如 app.py）
            # 畫「目標 vs 演奏」的 arousal 曲線圖；沒有參考時是 None。
            "target_emotion": target_emotion, "cues": cues, "target_arousal": target_arousal,
            "consistency": consistency, "arousal_following": arousal_following,
            "advice_zh": emotion_advice,
        }

    return {
        "summary": summary,
        "detail": detail_df,
        "transitions": trans,
        "top_divergent": top_divergent,
        "work_dir": work_dir,
        "audio_align": audio_align,
        "key_grid_refine": key_grid_refine,
        "pedal": pedal,
        "sound": sound,
        "emotion": emotion,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--midi", required=True)
    ap.add_argument("--calibration-file", required=True)
    ap.add_argument("--hand-size", default="auto")
    args = ap.parse_args()

    import json
    with open(args.calibration_file, encoding="utf-8") as f:
        calib = json.load(f)

    result = analyze(args.video, args.midi, calib, hand_size_mode=args.hand_size)
    print("\n=== 摘要 ===")
    for k, v in result["summary"].items():
        print(f"  {k}: {v}")
    print(f"\n=== 前 {len(result['top_divergent'])} 個最偏離的音符 ===")
    print(result["top_divergent"].to_string(index=False))
