"""樂譜表情建議（規則式、非 ML）。

分析樂譜的調性、速度、力度、和聲協和度、節奏密度等音樂理論特徵，逐小節估計
valence（正負向）/ arousal（激動程度），轉成中文表情建議，輸出成獨立報告
（JSON + CSV）。**不會寫回樂譜本身**。

這不是「情緒偵測模型」——本質上是把譜面上已經隱含的音樂理論線索（調式、速度、
力度記號、和聲張力……）整理成白話文建議，沒有經過任何訓練或標註資料驗證，
可信度取決於樂譜本身有沒有標好調性/速度/力度記號。資料不足的地方會在報告的
`warnings` 欄位裡明講，權重係數都是可調整的音樂理論式假設（見檔案開頭常數），
不是精確校準過的模型參數。

使用方式:
    python expression_analysis.py --input 樂譜.musicxml

僅支援未壓縮/壓縮 MusicXML（.xml / .musicxml / .mxl）。不支援 MIDI/PIG/MuseScore
原生格式，因為這些格式通常沒有調性/力度記號可供分析。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

# pianoplayer 套件位於本檔案的上一層目錄（repo 根目錄），不是透過 pip 安裝，
# 需要手動把它加進 sys.path 才能 import。
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pianoplayer.musicxml_io import PartInfo, ScoreInfo, parse_musicxml

# ========================================
# 樂理常數（可自行調整，都是音樂理論式假設，非訓練所得）
# ========================================

MAJOR_SCALE_INTERVALS = (0, 2, 4, 5, 7, 9, 11)
NATURAL_MINOR_INTERVALS = (0, 2, 3, 5, 7, 8, 10)

# MusicXML <dynamics> 底下的記號名稱 -> 強度等級（約 1~8）
DYNAMICS_LEVEL = {
    "ppp": 1, "pp": 2, "p": 3, "mp": 4, "mf": 5, "f": 6, "ff": 7, "fff": 8,
    "fp": 3, "sf": 6, "sfz": 7, "sfp": 5,
}
NEUTRAL_DYNAMICS_LEVEL = 4.5  # 沒有標記時的中性預設（約 mp~mf 之間）

# 音程協和度（0=極不協和、1=極協和），依音程 class（0~6 半音，取最小反相距離）
INTERVAL_CONSONANCE = {
    0: 1.00,   # 同音／八度
    7: 0.90,   # 完全五度
    5: 0.80,   # 完全四度
    4: 0.70,   # 大三度
    3: 0.65,   # 小三度
    9: 0.65,   # 大六度
    8: 0.60,   # 小六度
    2: 0.35,   # 大二度
    10: 0.35,  # 小七度
    1: 0.15,   # 小二度
    11: 0.15,  # 大七度
    6: 0.20,   # 三全音
}

TEMPO_LOW_BPM = 60.0
TEMPO_HIGH_BPM = 176.0
DEFAULT_TEMPO_BPM = 100.0  # 找不到速度標記時的中性預設

# valence / arousal 加權係數（總和不要求為 1，最後會 clip 到 [-1, 1]）
W_MODE_VALENCE = 0.45
W_DISSONANCE_VALENCE = -0.35
W_CHROMATIC_VALENCE = -0.20
W_DYNAMICS_VALENCE = 0.10

W_TEMPO_AROUSAL = 0.35
W_DENSITY_AROUSAL = 0.25
W_DYNAMICS_AROUSAL = 0.20
W_INTERVAL_AROUSAL = 0.10
W_STACCATO_AROUSAL = 0.10


@dataclass
class MeasureFeatures:
    measure: int
    key_fifths: int | None
    key_mode: str  # "major" / "minor"
    tempo_bpm: float | None
    dynamics_level: float | None
    note_count: int
    avg_pitch: float | None
    avg_interval: float  # 相鄰音（旋律線最高音）平均半音跳進
    dissonance: float  # 0~1，小節內所有音兩兩配對的平均不協和度
    chromatic_ratio: float  # 0~1，譜面音不在調內音階的比例
    staccato_ratio: float  # 0~1
    has_key_info: bool
    has_tempo_info: bool
    has_dynamics_info: bool


@dataclass
class MeasureExpression:
    measure: int
    valence: float
    arousal: float
    tag_en: str
    tag_zh: str
    suggestion_zh: str
    features: MeasureFeatures


# ========================================
# 樂譜 metadata 解析（key / tempo / dynamics / articulation）
#
# pianoplayer.musicxml_io 目前只解析音高/時值/圈連音/小節/聲部，完全沒有解析
# 調性、速度、力度、演奏法標記，這裡直接走訪原始 XML 樹（score_info.tree）
# 另外抓這些資訊，不修改 musicxml_io.py 本身。
# ========================================


def _diatonic_pitch_classes(fifths: int, mode: str) -> set[int]:
    """回傳某調性的自然音階音級集合（0~11 半音）。"""
    major_tonic = (fifths * 7) % 12
    if mode == "minor":
        tonic = (major_tonic - 3) % 12
        intervals = NATURAL_MINOR_INTERVALS
    else:
        tonic = major_tonic
        intervals = MAJOR_SCALE_INTERVALS
    return {(tonic + iv) % 12 for iv in intervals}


def _extract_measure_metadata(root: ET.Element) -> dict[int, dict]:
    """逐小節抓調性/速度/力度/演奏法記號（跨所有聲部合併；未標記的小節沿用前一個
    出現過的值，符合樂譜「標記持續到下一次改變」的慣例）。
    """
    parts_measures: list[list[tuple[int, ET.Element]]] = []
    for part_el in root.findall("part"):
        measures: list[tuple[int, ET.Element]] = []
        seq = 0
        for measure_el in part_el.findall("measure"):
            raw = (measure_el.attrib.get("number", "0") or "0").strip()
            if raw.isdigit():
                measure_no = int(raw)
            else:
                seq += 1
                measure_no = seq
            seq = max(seq, measure_no)
            measures.append((measure_no, measure_el))
        parts_measures.append(measures)

    all_measure_nos = sorted({no for measures in parts_measures for no, _ in measures})

    meta: dict[int, dict] = {}
    current_fifths: int | None = None
    current_mode = "major"
    current_tempo: float | None = None
    current_dynamics: float | None = None

    for measure_no in all_measure_nos:
        staccato = 0
        note_count = 0
        for measures in parts_measures:
            for m_no, measure_el in measures:
                if m_no != measure_no:
                    continue

                key_el = measure_el.find("attributes/key")
                if key_el is not None:
                    fifths_el = key_el.find("fifths")
                    if fifths_el is not None and fifths_el.text:
                        current_fifths = int(fifths_el.text)
                    mode_el = key_el.find("mode")
                    if mode_el is not None and mode_el.text:
                        current_mode = mode_el.text.strip().lower()

                sound_el = measure_el.find(".//sound[@tempo]")
                if sound_el is not None:
                    try:
                        current_tempo = float(sound_el.attrib["tempo"])
                    except ValueError:
                        pass
                else:
                    metronome_bpm = measure_el.find(".//metronome/per-minute")
                    if metronome_bpm is not None and metronome_bpm.text:
                        try:
                            current_tempo = float(metronome_bpm.text)
                        except ValueError:
                            pass

                dyn_el = measure_el.find(".//direction-type/dynamics")
                if dyn_el is not None and len(dyn_el) > 0:
                    tag = dyn_el[0].tag.lower()
                    if tag in DYNAMICS_LEVEL:
                        current_dynamics = float(DYNAMICS_LEVEL[tag])

                for note_el in measure_el.findall("note"):
                    if note_el.find("rest") is not None:
                        continue
                    note_count += 1
                    if note_el.find(".//notations/articulations/staccato") is not None:
                        staccato += 1

        meta[measure_no] = {
            "fifths": current_fifths,
            "mode": current_mode,
            "tempo": current_tempo,
            "dynamics": current_dynamics,
            "staccato_ratio": (staccato / note_count) if note_count else 0.0,
            "has_key_info": current_fifths is not None,
            "has_tempo_info": current_tempo is not None,
            "has_dynamics_info": current_dynamics is not None,
        }

    return meta


# ========================================
# 音符統計（音高 / 密度 / 協和度）—— 重用 parse_musicxml 已解析好的 EventInfo
# ========================================


def _collect_measure_notes(parts: list[PartInfo]) -> dict[int, list[int]]:
    """依小節編號收集所有聲部的 MIDI 音高（含和弦內每一音）。"""
    notes_by_measure: dict[int, list[int]] = {}
    for part in parts:
        for evt in part.events:
            if evt.kind not in ("note", "chord") or not evt.pitches:
                continue
            notes_by_measure.setdefault(evt.measure, []).extend(p.midi for p in evt.pitches)
    return notes_by_measure


def _melodic_intervals(parts: list[PartInfo]) -> dict[int, list[int]]:
    """依小節編號收集旋律線相鄰音的半音跳進（每個聲部各自視為一條旋律線，
    和弦內取最高音代表）。"""
    intervals_by_measure: dict[int, list[int]] = {}
    for part in parts:
        prev_pitch: int | None = None
        for evt in part.events:
            if evt.kind == "rest":
                continue
            if evt.kind not in ("note", "chord") or not evt.pitches:
                continue
            top_pitch = max(p.midi for p in evt.pitches)
            if prev_pitch is not None:
                intervals_by_measure.setdefault(evt.measure, []).append(abs(top_pitch - prev_pitch))
            prev_pitch = top_pitch
    return intervals_by_measure


def _dissonance_score(pitches: list[int]) -> float:
    """同小節內所有相異音級兩兩配對的平均不協和度（0=協和、1=不協和）。
    `sound_metrics.articulation()`（Phase A3）也直接 import 這支函式評估踏板期間的
    混濁風險，不要另外複製一份。

    簡化假設：把整個小節內（不分聲部、不分精確拍點）出現過的音都視為同時發響的
    和聲場，用來估計這一小節整體的緊張感，而非嚴謹的逐拍點和聲分析。
    """
    unique_pcs = sorted({pc % 12 for pc in pitches})
    if len(unique_pcs) < 2:
        return 0.0
    dissonance_sum = 0.0
    pairs = 0
    for i in range(len(unique_pcs)):
        for j in range(i + 1, len(unique_pcs)):
            interval = abs(unique_pcs[j] - unique_pcs[i])
            interval_class = min(interval, 12 - interval)
            consonance = INTERVAL_CONSONANCE.get(interval_class, 0.5)
            dissonance_sum += 1.0 - consonance
            pairs += 1
    return dissonance_sum / pairs if pairs else 0.0


def _chromatic_ratio(pitches: list[int], diatonic_pcs: set[int]) -> float:
    if not pitches:
        return 0.0
    outside = sum(1 for pc in pitches if (pc % 12) not in diatonic_pcs)
    return outside / len(pitches)


# ========================================
# valence / arousal 計算
# ========================================


def _clip(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _tempo_to_arousal(bpm: float) -> float:
    span = TEMPO_HIGH_BPM - TEMPO_LOW_BPM
    return _clip(2.0 * (bpm - TEMPO_LOW_BPM) / span - 1.0)


def _dynamics_to_signal(level: float) -> float:
    return _clip((level - NEUTRAL_DYNAMICS_LEVEL) / 3.5)


def build_measure_features(score_info: ScoreInfo) -> list[MeasureFeatures]:
    root = score_info.tree.getroot()
    meta = _extract_measure_metadata(root)
    notes_by_measure = _collect_measure_notes(score_info.parts)
    intervals_by_measure = _melodic_intervals(score_info.parts)

    features: list[MeasureFeatures] = []
    for measure_no in sorted(meta):
        m = meta[measure_no]
        pitches = notes_by_measure.get(measure_no, [])
        intervals = intervals_by_measure.get(measure_no, [])

        fifths = m["fifths"] if m["fifths"] is not None else 0
        mode = m["mode"] if m["mode"] in ("major", "minor") else "major"
        diatonic = _diatonic_pitch_classes(fifths, mode)

        features.append(
            MeasureFeatures(
                measure=measure_no,
                key_fifths=m["fifths"],
                key_mode=mode,
                tempo_bpm=m["tempo"],
                dynamics_level=m["dynamics"],
                note_count=len(pitches),
                avg_pitch=(statistics.fmean(pitches) if pitches else None),
                avg_interval=(statistics.fmean(intervals) if intervals else 0.0),
                dissonance=_dissonance_score(pitches),
                chromatic_ratio=_chromatic_ratio(pitches, diatonic),
                staccato_ratio=m["staccato_ratio"],
                has_key_info=m["has_key_info"],
                has_tempo_info=m["has_tempo_info"],
                has_dynamics_info=m["has_dynamics_info"],
            )
        )
    return features


# (valence>=0, arousal>=0) -> (英文標籤, 中文標籤, 建議)，依 Russell 的
# valence-arousal 情緒圓環模型四象限簡化而來。
TAG_TABLE = [
    (True, True, "bright", "明亮／振奮", "可以彈得更外放、明亮，音色集中，句子往前推進。"),
    (True, False, "tender", "溫柔／從容", "singing legato，觸鍵放柔，讓旋律線自然歌唱，不用急。"),
    (False, True, "tense", "緊張／激動", "強化力度對比與推進感，張力可以彈得更明顯一些。"),
    (False, False, "melancholic", "低沉／哀傷", "放慢氣息，觸鍵輕柔，可多用踏板延音、讓聲音自然消逝。"),
]


def _tag_from_va(valence: float, arousal: float) -> tuple[str, str, str]:
    if abs(valence) < 0.08 and abs(arousal) < 0.08:
        return "neutral", "平穩", "情緒線索不明顯，維持穩定的音色與速度即可。"
    for pos_v, pos_a, tag_en, tag_zh, suggestion in TAG_TABLE:
        if (valence >= 0) == pos_v and (arousal >= 0) == pos_a:
            return tag_en, tag_zh, suggestion
    return "neutral", "平穩", "情緒線索不明顯，維持穩定的音色與速度即可。"


def compute_expression(features: list[MeasureFeatures]) -> list[MeasureExpression]:
    results: list[MeasureExpression] = []
    for f in features:
        mode_valence = 1.0 if f.key_mode == "major" else -1.0
        dynamics_signal = _dynamics_to_signal(
            f.dynamics_level if f.dynamics_level is not None else NEUTRAL_DYNAMICS_LEVEL
        )
        tempo_bpm = f.tempo_bpm if f.tempo_bpm is not None else DEFAULT_TEMPO_BPM
        tempo_signal = _tempo_to_arousal(tempo_bpm)
        density_signal = _clip((f.note_count / 8.0) - 1.0)  # 概略：一小節 8 顆音當中性基準
        interval_signal = _clip(f.avg_interval / 12.0)  # 一個八度跳進當滿分

        valence = _clip(
            W_MODE_VALENCE * mode_valence
            + W_DISSONANCE_VALENCE * (f.dissonance * 2 - 1)
            + W_CHROMATIC_VALENCE * (f.chromatic_ratio * 2 - 1)
            + W_DYNAMICS_VALENCE * dynamics_signal
        )
        arousal = _clip(
            W_TEMPO_AROUSAL * tempo_signal
            + W_DENSITY_AROUSAL * density_signal
            + W_DYNAMICS_AROUSAL * dynamics_signal
            + W_INTERVAL_AROUSAL * interval_signal
            + W_STACCATO_AROUSAL * (f.staccato_ratio * 2 - 1)
        )

        tag_en, tag_zh, suggestion = _tag_from_va(valence, arousal)
        results.append(
            MeasureExpression(
                measure=f.measure,
                valence=round(valence, 3),
                arousal=round(arousal, 3),
                tag_en=tag_en,
                tag_zh=tag_zh,
                suggestion_zh=suggestion,
                features=f,
            )
        )
    return results


def _group_phrases(expressions: list[MeasureExpression]) -> list[dict]:
    """把連續、標籤相同的小節合併成樂句級摘要，方便閱讀（逐小節細節仍保留在
    report["measures"] 裡）。"""
    phrases: list[dict] = []
    for expr in expressions:
        if phrases and phrases[-1]["tag_en"] == expr.tag_en:
            phrases[-1]["end_measure"] = expr.measure
            phrases[-1]["_valences"].append(expr.valence)
            phrases[-1]["_arousals"].append(expr.arousal)
        else:
            phrases.append(
                {
                    "start_measure": expr.measure,
                    "end_measure": expr.measure,
                    "tag_en": expr.tag_en,
                    "tag_zh": expr.tag_zh,
                    "suggestion_zh": expr.suggestion_zh,
                    "_valences": [expr.valence],
                    "_arousals": [expr.arousal],
                }
            )

    for phrase in phrases:
        phrase["avg_valence"] = round(statistics.fmean(phrase.pop("_valences")), 3)
        phrase["avg_arousal"] = round(statistics.fmean(phrase.pop("_arousals")), 3)

    return phrases


def _data_availability(features: list[MeasureFeatures]) -> dict:
    if not features:
        return {"key_signature": False, "tempo": False, "dynamics": False}
    n = len(features)
    return {
        "key_signature": sum(f.has_key_info for f in features) / n >= 0.5,
        "tempo": sum(f.has_tempo_info for f in features) / n >= 0.5,
        "dynamics": sum(f.has_dynamics_info for f in features) / n > 0.0,
    }


def analyze_expression(input_path: str) -> dict:
    score_info = parse_musicxml(input_path)
    features = build_measure_features(score_info)
    expressions = compute_expression(features)
    phrases = _group_phrases(expressions)
    availability = _data_availability(features)

    warnings: list[str] = []
    if not availability["key_signature"]:
        warnings.append("樂譜缺少調性標記，valence 的調式訊號退回大調預設，可信度較低。")
    if not availability["tempo"]:
        warnings.append(f"樂譜缺少速度標記，arousal 的速度訊號退回預設值（{DEFAULT_TEMPO_BPM:.0f} BPM），可信度較低。")
    if not availability["dynamics"]:
        warnings.append("樂譜缺少力度記號，力度相關訊號完全靠音符密度/音程推估，較不準確。")

    return {
        "input": input_path,
        "disclaimer": (
            "本報告為音樂理論規則推算的表情建議，非情緒偵測模型，僅供演奏參考，"
            "實際詮釋仍以演奏者判斷為主。"
        ),
        "data_availability": availability,
        "warnings": warnings,
        "measures": [
            {
                "measure": e.measure,
                "valence": e.valence,
                "arousal": e.arousal,
                "tag": e.tag_en,
                "tag_zh": e.tag_zh,
                "suggestion_zh": e.suggestion_zh,
                "key_mode": e.features.key_mode,
                "key_fifths": e.features.key_fifths,
                "tempo_bpm": e.features.tempo_bpm,
                "dynamics_level": e.features.dynamics_level,
                "note_count": e.features.note_count,
                "dissonance": round(e.features.dissonance, 3),
                "chromatic_ratio": round(e.features.chromatic_ratio, 3),
                "staccato_ratio": round(e.features.staccato_ratio, 3),
            }
            for e in expressions
        ],
        "phrases": phrases,
    }


def _write_with_fallback(path: str, write_fn) -> str:
    """執行 write_fn(path)；若檔案被其他程式占用（如 Excel 開啟中）則改存時間戳備份檔。"""
    try:
        write_fn(path)
        return path
    except PermissionError:
        base, ext = os.path.splitext(path)
        fallback = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
        write_fn(fallback)
        print(f"警告: 無法寫入 {path}（可能被其他程式占用），已改存 {fallback}")
        return fallback


def save_report(report: dict, output_json: str, output_csv: str | None = None) -> tuple[str, str | None]:
    def _write_json(path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    json_path = _write_with_fallback(output_json, _write_json)

    csv_path: str | None = None
    if output_csv:
        fieldnames = list(report["measures"][0].keys()) if report["measures"] else []

        def _write_csv(path: str) -> None:
            # Excel 在 Windows 上開啟沒有 BOM 的 UTF-8 CSV 時會誤判成系統 ANSI 編碼
            # （繁中 Windows 通常是 Big5），中文欄位因此變亂碼、甚至位元組被誤判成
            # 分隔符號導致欄位錯位。utf-8-sig 會在檔頭加上 BOM，讓 Excel 正確辨識。
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in report["measures"]:
                    writer.writerow(row)

        csv_path = _write_with_fallback(output_csv, _write_csv)

    return json_path, csv_path


def _default_output_paths(input_path: str) -> tuple[str, str]:
    base = os.path.splitext(input_path)[0]
    return f"{base}_expression.json", f"{base}_expression.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="規則式樂譜表情建議分析（獨立報告，不寫回樂譜）。")
    parser.add_argument("--input", required=True, help="輸入樂譜（.xml/.musicxml/.mxl）")
    parser.add_argument("--output", default=None, help="輸出 JSON 路徑，預設 <input>_expression.json")
    parser.add_argument("--csv", default=None, help="輸出 CSV 路徑，預設 <input>_expression.csv")
    args = parser.parse_args()

    default_json, default_csv = _default_output_paths(args.input)
    output_json = args.output or default_json
    output_csv = args.csv or default_csv

    report = analyze_expression(args.input)
    output_json, output_csv = save_report(report, output_json, output_csv)

    print(f"分析完畢：{len(report['measures'])} 個小節，{len(report['phrases'])} 個樂句段落")
    for w in report["warnings"]:
        print(f"警告: {w}")

    print("\n樂句摘要:")
    for p in report["phrases"]:
        rng = (
            f"m.{p['start_measure']}"
            if p["start_measure"] == p["end_measure"]
            else f"m.{p['start_measure']}-{p['end_measure']}"
        )
        print(
            f"  {rng}: {p['tag_zh']}（valence={p['avg_valence']:+.2f}, "
            f"arousal={p['avg_arousal']:+.2f}）— {p['suggestion_zh']}"
        )

    print(f"\n已輸出: {output_json} | {output_csv}")


if __name__ == "__main__":
    main()
