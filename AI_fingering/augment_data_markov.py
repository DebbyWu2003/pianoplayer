"""忠實重現 Guan & Zhao (2022, arXiv:2108.09058) Appendix「Generation method of
augmented set」的資料擴增方法——回應 2026-09-23 指導教授任務 3。

背景
----
論文附錄原文（已用 `pypdf` 從 arXiv PDF 抓下全文核對）：

    "The generation of the augmented set is based on the fingering frequency
    distribution and the pitch-difference corresponding to the fingering in
    PIG. Then, statistics are made on the pitch-difference with a frequency
    of more than 5% when all the scores before and after the fingering
    conversion. Among them, the polyphony is calculated as a whole... After
    obtaining the statistical information of the fingering, the transition
    probability matrix of the front and back fingerings is established...
    this generating model generates a total of 50 cases of data, and the
    length of each case is between 150 and 300."

翻成做法：從 PIG **訓練集**（本專案固定切分的 piece 31–150，跟 `bilstm_new.py`
一致，不碰 val/test）統計「指法轉移」的頻率分佈——依「音高上行/下行/和弦」分桶、
只保留頻率 >5% 的轉移——建出轉移機率表，再用它「隨機生成」50 段長度 150~300
的合成指法序列，加進訓練集。論文報告 `Mgen` +1.23pt、`Mhigh` +0.9pt。

跟本專案先前 `augment_data.py`（09-14）的關鍵差異
--------------------------------------------------
`augment_data.py` 是用音樂理論生成音階/琶音/和弦「練習曲」，指法用 PianoPlayer
規則引擎標註——**不是**從 PIG 真實人工標註取樣，結果是負的（GM 掉 0.4~1.3pt），
很可能是 PianoPlayer 對真實 PIG 資料的指法準確率只有 ~44%（`model_comparison_
2026-07-31.md`）拖累的，不能代表論文方法本身無效。這支腳本改成直接從 PIG 真實
標註統計轉移機率再取樣生成，才是論文方法的忠實重現。

已知簡化（附錄描述簡略，以下是必要的具體化決策，供之後查核/複製時參考）
------------------------------------------------------------------
1. 論文的「上行/下行」只講單音兩類，沒提「同音重複」（pitch-difference=0，
   例如同音反覆彈奏）算哪一類——這裡獨立成第三類 `same`，避免硬塞進上行或
   下行扭曲統計。
2. 論文「和弦視為一個整體」，並依和弦類型（三和絃、七和絃…）分類生成；這裡不
   額外做和弦音程的音樂理論分類，而是直接統計「和弦內部相鄰兩音（依音高由低到
   高排序，跟本專案既有和弦排序慣例一致）之間的指法轉移」——效果等價於「重現
   訓練集裡真實出現過的和弦按法」，只是不依賴額外訂出來的和弦類型規則。和弦的
   第一個音對前一個音（不論是不是同一和弦）的轉移另外歸類為 `chord_start`。
3. 論文「頻率 >5%」沒說明是相對哪個分母；這裡採用「同一個 (前一指法, 轉移類型)
   組合內」的條件機率 >5% 當篩選門檻——這正是「轉移機率表」（transition
   probability matrix）字面上的意思：以前一指法+類型為條件的機率分佈。
4. 每個合成音符的時值固定 0.4 秒/音、和弦內音符共用同一個 onset——跟
   `augment_data.py` 的假設一致，方便直接對照兩者的結果差異只來自「標籤怎麼來」。
5. 起始指法、起始音高從訓練集所有曲子的「第一個音」實際分布中取樣，不是憑空假設。
6. 找不到足夠統計量的轉移組合時（例如訓練集裡幾乎不會出現「小指接下一個和弦」），
   退回「同一種轉移類型、不分前一指法」的全域分布；若還是找不到，退回一個保守的
   預設值（同指法、相鄰半音）。這是論文沒提到、但任何從真實資料統計出來的表都會
   遇到的稀疏問題，必須有 fallback 才能保證生成過程不會卡死。

用法
----
  from augment_data_markov import build_augmentation_pieces
  aug_pieces = build_augmentation_pieces(hand_side, real_train_pieces)
  # real_train_pieces：該手、只用訓練集（不含 val/test）算出來的 PieceData 列表，
  # 即 pitch_difference.py 裡 base_train（加合成資料"之前"）的那份。
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict

import numpy as np

from pig_pipeline import NoteEvent, PieceData, is_black_key, keypos_midi

MIN_COND_FREQ = 0.05  # 論文：頻率 >5% 才保留
N_SEQUENCES = 50
SEQ_LEN_RANGE = (150, 300)
NOTE_DUR = 0.4
MIDI_LOW, MIDI_HIGH = 21, 108

TransitionKey = tuple  # (prev_finger:int, note_type:str)


def _note_type(prev_event: NoteEvent, cur_event: NoteEvent) -> str:
    if cur_event.is_chord and prev_event.is_chord and cur_event.chord_id == prev_event.chord_id \
            and cur_event.chord_nr == prev_event.chord_nr + 1:
        return "chord_member"
    if cur_event.is_chord:
        return "chord_start"
    diff = cur_event.midi - prev_event.midi
    if diff > 0:
        return "rising"
    if diff < 0:
        return "falling"
    return "same"


class TransitionStats:
    def __init__(self) -> None:
        self.type_dist: dict[int, Counter] = defaultdict(Counter)
        self.detail_dist: dict[TransitionKey, Counter] = defaultdict(Counter)
        self.detail_dist_by_type: dict[str, Counter] = defaultdict(Counter)  # fallback：不分前一指法
        self.start_finger_counts: Counter = Counter()
        self.start_midi_pool: list[int] = []

    def filter_min_freq(self, min_freq: float = MIN_COND_FREQ) -> None:
        """只保留同一個 (prev_finger, type) 條件分布裡頻率 >min_freq 的轉移，
        對應論文「頻率 >5% 才納入統計」。min_freq=0 時關閉篩選（保留完整分布，
        含罕見轉移）——2026-09-23 補充實驗：懷疑 adaptive GM 下降是這個篩選
        把合成資料的轉移分布過度集中在常見模式、扭曲了解碼先驗，用這個參數
        驗證拿掉篩選會不會改善。"""
        if min_freq <= 0:
            return
        for key, counter in list(self.detail_dist.items()):
            total = sum(counter.values())
            if total == 0:
                continue
            kept = Counter({k: v for k, v in counter.items() if v / total >= min_freq})
            self.detail_dist[key] = kept if kept else counter  # 全被濾掉就保留原始，避免整組空掉


def fit_transition_stats(pieces: list[PieceData], min_freq: float = MIN_COND_FREQ) -> TransitionStats:
    """從真實 PIG 訓練資料（單手）統計指法轉移頻率分佈。"""
    stats = TransitionStats()
    for piece in pieces:
        events = piece.events
        if len(events) < 2:
            continue
        fingers = [int(f) + 1 for f in piece.y]  # 0-4 -> 1-5

        stats.start_finger_counts[fingers[0]] += 1
        stats.start_midi_pool.append(int(events[0].midi))

        for t in range(1, len(events)):
            prev_e, cur_e = events[t - 1], events[t]
            prev_f, cur_f = fingers[t - 1], fingers[t]
            note_type = _note_type(prev_e, cur_e)
            pitch_diff = int(cur_e.midi) - int(prev_e.midi)

            stats.type_dist[prev_f][note_type] += 1
            stats.detail_dist[(prev_f, note_type)][(cur_f, pitch_diff)] += 1
            stats.detail_dist_by_type[note_type][(cur_f, pitch_diff)] += 1

    stats.filter_min_freq(min_freq)
    return stats


def _weighted_choice(counter: Counter, rng: random.Random):
    items = list(counter.items())
    total = sum(w for _, w in items)
    r = rng.uniform(0, total)
    upto = 0.0
    for item, w in items:
        upto += w
        if upto >= r:
            return item
    return items[-1][0]


_FALLBACK_DETAIL = Counter({(3, 1): 1})  # 保底：同指法系列、鄰半音上行（極端稀疏時才會用到）


def _sample_next(stats: TransitionStats, cur_finger: int, rng: random.Random) -> tuple[str, int, int]:
    types_for_finger = stats.type_dist.get(cur_finger)
    if not types_for_finger:
        # 這個前一指法完全沒見過（訓練集太小或該指法罕用）：退回全域類型分布
        types_for_finger = Counter()
        for c in stats.type_dist.values():
            types_for_finger.update(c)
    note_type = _weighted_choice(types_for_finger, rng)

    candidates = stats.detail_dist.get((cur_finger, note_type))
    if not candidates:
        candidates = stats.detail_dist_by_type.get(note_type, _FALLBACK_DETAIL)
    next_finger, pitch_diff = _weighted_choice(candidates, rng)
    return note_type, next_finger, pitch_diff


def _generate_note_finger_sequence(
    stats: TransitionStats, length: int, rng: random.Random,
) -> list[list[tuple[int, int]]]:
    """回傳 groups：每個元素是同一個時間步的 [(midi, finger0_4), ...] 列表
    （len>1 代表和弦），已經照 midi 由低到高排序，跟本專案既有和弦排序慣例一致。
    """
    if not stats.start_midi_pool:
        raise ValueError("訓練資料裡沒有任何可用的起始音符統計，無法生成合成資料")

    cur_finger = _weighted_choice(stats.start_finger_counts, rng)
    cur_midi = int(rng.choice(stats.start_midi_pool))
    groups: list[list[tuple[int, int]]] = [[(cur_midi, cur_finger - 1)]]

    n_notes = 1
    while n_notes < length:
        note_type, next_finger, pitch_diff = _sample_next(stats, cur_finger, rng)
        next_midi = int(np.clip(cur_midi + pitch_diff, MIDI_LOW, MIDI_HIGH))

        if note_type == "chord_member":
            groups[-1].append((next_midi, next_finger - 1))
        else:
            groups.append([(next_midi, next_finger - 1)])

        cur_finger, cur_midi = next_finger, next_midi
        n_notes += 1

    for g in groups:
        g.sort(key=lambda pair: pair[0])  # 和弦內音符由低到高排序（配對的指法一起排）
    return groups


def _groups_to_piece(groups: list[list[tuple[int, int]]], piece_id: int, tag: str) -> PieceData:
    events: list[NoteEvent] = []
    fingers: list[int] = []
    chord_id = 0
    for t, group in enumerate(groups):
        is_chord = len(group) > 1
        cid = chord_id if is_chord else -1
        for k, (midi, finger0) in enumerate(group):
            black = bool(is_black_key(midi))
            x = keypos_midi(midi)
            events.append(NoteEvent(
                midi=int(midi), onset=float(t) * NOTE_DUR, duration=NOTE_DUR,
                is_black=black, key_x=x, is_chord=is_chord,
                chord_id=cid, chord_nr=k, n_in_chord=len(group),
            ))
            fingers.append(finger0)
        if is_chord:
            chord_id += 1
    return PieceData(
        file_path=f"<synthetic_markov:{tag}>",
        piece_id=piece_id,
        X=np.zeros((len(events), 10), dtype=np.float32),  # 佔位，同 augment_data.py：
        # pitch_difference.py 的 to_pdf_pieces() 只用 events/y 重建 X，不會讀這欄。
        y=np.array(fingers, dtype=np.int64),
        events=events,
    )


_next_piece_id = [9500]


def build_augmentation_pieces(
    hand_side: str,
    real_train_pieces: list[PieceData],
    n_sequences: int = N_SEQUENCES,
    seq_len_range: tuple[int, int] = SEQ_LEN_RANGE,
    seed: int = 42,
    min_freq: float = MIN_COND_FREQ,
) -> list[PieceData]:
    """回傳合成訓練曲目列表（單手），供直接併入訓練集（併入方式與
    `augment_data.build_augmentation_pieces` 相同：`base_train = base_train + aug_pieces`）。

    `real_train_pieces`：該手、只用訓練集（piece 31-150，不含 val/test）算出來的
    PieceData 列表，拿來統計轉移頻率分佈——不能傳全部資料，否則會洩漏 val/test。
    `min_freq`：見 `TransitionStats.filter_min_freq`，傳 0 關閉論文的「頻率>5%」篩選。
    """
    stats = fit_transition_stats(real_train_pieces, min_freq)
    rng = random.Random(seed if hand_side == "right" else seed + 1)  # 左右手用不同種子，序列不重複

    pieces: list[PieceData] = []
    for i in range(n_sequences):
        length = rng.randint(*seq_len_range)
        groups = _generate_note_finger_sequence(stats, length, rng)
        _next_piece_id[0] += 1
        pieces.append(_groups_to_piece(groups, _next_piece_id[0], f"{hand_side}:{i}"))
    return pieces


def to_engineered_feature_pieces(
    pieces: list[PieceData], default_velocity: float = 64.0,
) -> list[PieceData]:
    """把 `build_augmentation_pieces` 產生的合成 PieceData（events/y 有效，X 只是
    zeros佔位）轉成 `bilstm_new.py` 需要的真正10維工程特徵（`pig_pipeline.
    build_note_features`）。

    背景：這支模組原本只給 `pitch_difference.py` 用——那邊的 `to_pdf_pieces()`
    只讀 events/y 重建 pitch-difference 輸入，從來不讀 X，所以 X 放 zeros 佔位
    沒問題。但 `bilstm_new.py`（本專案真正的10維特徵baseline）直接吃
    `collect_piece_sequences()` 算好的 X，沒有這種「事後重建」的步驟——如果直接
    把zeros佔位的合成PieceData塞進去，`Masking(mask_value=0.0)`會把這些全零的
    時間步當成padding整批跳過，等於合成資料完全不會被學到，實驗會靜默失敗
    （看起來像「沒差」，實際上是「根本沒吃到」）。這支函式補上這一步轉換。

    已知簡化：合成音符沒有真實的彈奏力度，這裡指定一個固定中等力度
    （64/127，MIDI velocity的中點）代表「正常力度」——生成演算法本身不建力度
    模型，論文附錄也沒提到要不要連力度一起生成，這是必要但影響很小的簡化
    （`onset_vel_norm`在完整消融裡對兩手影響都不大，見特徵消融報告）。
    """
    import pandas as pd

    from pig_pipeline import build_note_features

    out: list[PieceData] = []
    for p in pieces:
        df = pd.DataFrame({
            "temp_midi": [e.midi for e in p.events],
            "onset_time": [e.onset for e in p.events],
            "duration": [e.duration for e in p.events],
            "is_black": [e.is_black for e in p.events],
            "key_x": [e.key_x for e in p.events],
            "is_chord": [e.is_chord for e in p.events],
            "chord_nr": [e.chord_nr for e in p.events],
            "n_in_chord": [e.n_in_chord for e in p.events],
            "onset_vel": [default_velocity] * len(p.events),
        })
        X = build_note_features(df)
        out.append(PieceData(file_path=p.file_path, piece_id=p.piece_id, X=X, y=p.y, events=p.events))
    return out


if __name__ == "__main__":
    # 自我檢查用：不需要真實 PIG 資料，用假資料跑一次生成流程確認不會拋例外。
    fake_events = [
        NoteEvent(midi=60, onset=0.0, duration=0.4, is_black=False, key_x=keypos_midi(60),
                   is_chord=False, chord_id=-1, chord_nr=0, n_in_chord=1),
        NoteEvent(midi=62, onset=0.4, duration=0.4, is_black=False, key_x=keypos_midi(62),
                   is_chord=False, chord_id=-1, chord_nr=0, n_in_chord=1),
        NoteEvent(midi=64, onset=0.8, duration=0.4, is_black=False, key_x=keypos_midi(64),
                   is_chord=True, chord_id=0, chord_nr=0, n_in_chord=2),
        NoteEvent(midi=67, onset=0.8, duration=0.4, is_black=False, key_x=keypos_midi(67),
                   is_chord=True, chord_id=0, chord_nr=1, n_in_chord=2),
    ]
    fake_piece = PieceData(file_path="<fake>", piece_id=1, X=np.zeros((4, 10), dtype=np.float32),
                            y=np.array([0, 1, 2, 3], dtype=np.int64), events=fake_events)
    out = build_augmentation_pieces("right", [fake_piece] * 5, n_sequences=3, seq_len_range=(20, 30))
    print(f"自我檢查通過：生成 {len(out)} 首合成曲目，長度分別為 {[len(p.y) for p in out]}")
