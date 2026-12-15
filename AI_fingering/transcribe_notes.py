"""方向 2 Phase 3 選項 A：把一串帶音高/時間的音符事件轉成正式樂譜
（MusicXML），再接上既有的 `infer_fingering.py` 標出 AI 建議指法。

背景
----
`docs/advisor_tasks_report_2026-10-14.md`「方向 2」Phase 3：`infer_
fingering.py` 只有輸入本身是樂譜格式才會輸出真正的樂譜，PIG 的 `.txt`
（Phase 1/2 分級用的 150 首曲子）只有音符事件，沒有記譜資訊，輸出會
降級成純文字檔。選項 B（`piece_practice_view.py`，piano-roll 畫面）已經
做出能動的版本；這支檔案是使用者比較偏好的選項 A：自己把音符資料轉成
正式 MusicXML。

**這支模組刻意寫成通用的**（吃任意 `INote` 序列，不綁定 PIG 格式）：
同一個問題（音符事件→正式記譜）也是已經記錄的未來項目「app.py 對任意
使用者演奏輸出樂譜」要解決的，寫一次兩邊都能用。

方法：轉譜用 `music21`，標指法完全交給既有的 infer_fingering.py
----
用 `music21` 把音符事件量化成合理的音符時值、自動分小節、輸出 MusicXML
——這段是新寫的，沒有現成的可以重用（這正是當初評估「選項 A 比選項 B
難」的地方）。但**標指法這一步完全不重寫**：`pianoplayer.core.
load_note_sequences` 讀 MusicXML 時，右手/左手取檔案裡第 0、第 1 個
`<part>`（`AnnotateOptions` 的 `rpart=0`／`lpart=1` 預設值），所以只要
用 `music21.stream.Score([rh_part, lh_part])` 組出「右手 part 在前、
左手 part 在後」的 MusicXML，就能直接餵給 `infer_fingering.
run_inference()`——沿用它完整、已測過的「讀樂譜→BiLSTM 推論→Viterbi
解碼→寫回指法」流程，一行都不用改。

⚠️ 誠實的已知限制
----
- **拍號固定 4/4**：PIG 沒有拍號資料，這是故意接受的簡化，不是每首曲子
  原始拍號都對。
- **時值是量化後的合理猜測，不是精確還原**：真實演奏有 rubato、時間不
  工整，`seconds_per_quarter` 只是一個通用參考值（預設 0.5 秒＝一拍，
  120bpm），量化結果可能跟原曲真正的記譜有出入。
- **沒有表情記號**：強弱、圓滑線、踏板這些 PIG 資料本來就沒有。
- **沒有數字可以驗證轉譜準不準**（不像 Phase 1 有已知難度排序可以對照）
  ——PIG 本來就沒有正確答案樂譜可以比對，只能打開樂譜軟體肉眼核對音符
  時值/小節/指法顯示合不合理，誠實列在驗證腳本的輸出說明裡。

用法
----
  python transcribe_notes.py --piece-id 17 --output-dir transcribed_output/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from fractions import Fraction

import verovio
from music21 import chord, clef, meter, note, stream
from reportlab.graphics import renderPDF
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas as pdf_canvas
from svglib.svglib import svg2rlg

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pianoplayer.scorereader import reader_PIG

import infer_fingering
from piece_difficulty import list_all_pieces, piece_output_name

# 跟 piece_practice_view.py 同一個已知環境限制：infer_fingering.py 預設的
# checkpoint 目錄在這台機器不存在，導去現有的正式 production checkpoint。
infer_fingering.CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints_bilstm_hybrid")

DEFAULT_SECONDS_PER_QUARTER = 0.5  # 120bpm 當通用參考值
MIN_QUARTER_LENGTH = 0.125  # 最短允許的音符時值（32分音符），避免量化出 0 長度的音符
BEATS_PER_MEASURE = 4  # 跟 transcribe_to_musicxml() 的拍號固定 4/4 假設一致（見檔頭已知限制）


def _note_to_reference_entry(n) -> dict:
    """把一個標好指法的 INote 轉成 `reference_fingering.json` 的一筆紀錄。

    ⚠️ `time`／`duration` 是量化後的 quarterLength（拍數），不是秒數——
    `pianoplayer.musicxml_io.noteseq_from_part()` 讀 MusicXML 時沒有做
    拍數→秒數的換算（`seconds_per_quarter` 只在反方向、寫入 MusicXML 時用到），
    詳見 `docs/audio_expression_phaseA0_report_2026-10-30.md` §2。
    `beat` 是小節內的拍點位置（1-indexed），用 `measure` 跟固定 4/4 推算，
    不是另外量出來的。
    """
    measure = int(getattr(n, "measure", 0) or 0)
    time_beats = float(n.time)
    entry = {
        "pitch": int(n.pitch),
        "time": time_beats,
        "finger": int(getattr(n, "fingering", 0) or 0),
        "duration": float(getattr(n, "duration", 0.0) or 0.0),
    }
    if measure > 0:
        entry["measure"] = measure
        entry["beat"] = time_beats - (measure - 1) * BEATS_PER_MEASURE + 1
    return entry


def _group_into_chords(notes: list) -> list[list]:
    """把 reader_PIG 讀出來的 INote 序列（已經依 time 排序）依 chordID 分組
    ——同一組要合併成一個 music21 和弦，不能逐音插入同一個 Stream（那樣會
    變成重疊的獨立聲部，不是和弦）。單音（非和弦）各自成一組。
    """
    groups: list[list] = []
    seen_chord_ids: dict[int, int] = {}  # chordID -> groups 的索引
    for n in notes:
        if getattr(n, "isChord", False):
            idx = seen_chord_ids.get(n.chordID)
            if idx is None:
                seen_chord_ids[n.chordID] = len(groups)
                groups.append([n])
            else:
                groups[idx].append(n)
        else:
            groups.append([n])
    return groups


def notes_to_music21_part(
    notes: list, clef_obj, seconds_per_quarter: float = DEFAULT_SECONDS_PER_QUARTER,
) -> stream.Part:
    """把一手的 INote 序列轉成 music21 Part（尚未量化/分小節，由呼叫端
    對整個 Score 一起做，量化基準才會一致）。
    """
    part = stream.Part()
    part.insert(0, clef_obj)

    ordered = sorted(notes, key=lambda n: (n.time, n.pitch))
    groups = _group_into_chords(ordered)

    # 真實演奏常有「跨指/踏板」造成的音符時值重疊（前一個音還沒放開，
    # 下一個音已經按下）——實測 PIG 資料裡就有這種情況。單聲部的五線譜
    # 沒辦法表示重疊，而且 music21 匯出 MusicXML 時，重疊會讓它自動補的
    # 休止符算出奇怪、無法對應任何音符記號的時值而直接拋例外
    # （MusicXMLExportException: inexpressible durations，實測是補在
    # 休止符上，不是音符本身）。做法：把每個音/和弦的時值裁到不超過下一個
    # 音開始的時間點，消除重疊——這是記譜上常見的簡化（只保留「彈了多久
    # 聽得出來」的時值，捨棄踏板延音的物理長度），不是量化誤差。
    for i, group in enumerate(groups):
        offset_q = group[0].time / seconds_per_quarter
        raw_duration_q = max(n.duration for n in group) / seconds_per_quarter
        if i + 1 < len(groups):
            next_offset_q = groups[i + 1][0].time / seconds_per_quarter
            raw_duration_q = min(raw_duration_q, max(0.0, next_offset_q - offset_q))
        duration_q = max(MIN_QUARTER_LENGTH, raw_duration_q)
        if len(group) == 1:
            el = note.Note(int(group[0].pitch), quarterLength=duration_q)
        else:
            el = chord.Chord([int(n.pitch) for n in group], quarterLength=duration_q)
        part.insert(offset_q, el)
    return part


def _snap_and_declip(score: stream.Score, grid: int = 16) -> None:
    """實測踩到的坑：即使 `notes_to_music21_part()` 已經先裁掉重疊、
    `quantize()` 也跑過，寫出 MusicXML 還是偶爾會在極少數音符上丟
    `MusicXMLExportException: inexpressible durations`——追查後發現是
    浮點數誤差：`quantize()` 內部用浮點數運算，量出來的時值理論上該是
    乾淨的 1/16 分數，但實際存的可能是 `0.4999999999999998` 這種帶誤差
    的浮點數，匯出 MusicXML 判斷「這是哪種音符記號」時沒那麼容忍誤差，
    就被判定成「不存在的音符時值」。這裡用 `fractions.Fraction` 把每個
    音符的 offset／時值強制捨入成精確的 1/`grid` 分數，徹底消除浮點誤差；
    同時再裁一次相鄰音符的重疊（quantize 本身的捨入也可能重新造成一點點
    重疊），兩個問題都是這次實測才發現，不是當初規劃時能預期到的細節。
    """
    for part in score.parts:
        elements = sorted(part.recurse().notesAndRests, key=lambda e: e.offset)
        for i, el in enumerate(elements):
            snapped_off = Fraction(round(float(el.offset) * grid), grid)
            part.setElementOffset(el, snapped_off)
            snapped_dur = Fraction(round(float(el.duration.quarterLength) * grid), grid)
            if i + 1 < len(elements):
                next_off = Fraction(round(float(elements[i + 1].offset) * grid), grid)
                snapped_dur = min(snapped_dur, max(Fraction(1, grid), next_off - snapped_off))
            el.duration.quarterLength = max(Fraction(1, grid), snapped_dur)


def transcribe_to_musicxml(
    rh_notes: list, lh_notes: list, output_path: str,
    time_signature: str = "4/4", seconds_per_quarter: float = DEFAULT_SECONDS_PER_QUARTER,
    title: str | None = None, composer: str | None = None,
) -> str:
    """核心轉譜函式：純粹吃音符事件，不綁定 PIG 或任何特定來源——這是
    之後要接「app.py 對任意使用者演奏輸出樂譜」那個未來項目時，直接
    重用的入口。
    """
    rh_part = notes_to_music21_part(rh_notes, clef.TrebleClef(), seconds_per_quarter)
    lh_part = notes_to_music21_part(lh_notes, clef.BassClef(), seconds_per_quarter)

    # 實測踩到的坑：右手/左手最後一個音不一定同時結束（很正常，真實演奏
    # 兩手收尾本來就不會剛好對齊），`makeMeasures()` 是各自獨立依自己的
    # 總時長切小節，結果兩手的小節數會對不上（複雜曲子例如 Liszt 鐘實測
    # 真的發生過：右手 21 小節、左手 19 小節），打開樂譜時兩手譜表會對不
    # 齊。補一個休止符把較短的那手墊到跟較長的那手一樣長，兩手小節數才會
    # 一致。
    rh_end, lh_end = rh_part.highestTime, lh_part.highestTime
    if rh_end < lh_end:
        rh_part.insert(rh_end, note.Rest(quarterLength=lh_end - rh_end))
    elif lh_end < rh_end:
        lh_part.insert(lh_end, note.Rest(quarterLength=rh_end - lh_end))

    score = stream.Score()
    score.insert(0, rh_part)
    score.insert(0, lh_part)
    # 刻意不設定 score.metadata（title/composer）：實測發現只要 MusicXML
    # 裡有 <movement-title>，verovio 就會在樂譜本身最左上角自動畫一個
    # 很小的標題，而且不會另外留出空間，直接疊在第一行音符上面——這個
    # 自動行為關不掉，唯一的解法是乾脆不要讓 MusicXML 裡出現標題。樂譜
    # 頁面上實際顯示的標題/作曲家，是 `render_musicxml_to_pdf()` 另外用
    # reportlab 直接畫的（見那邊的說明），不靠 verovio 排版。

    # 量化：把真實演奏的時間對齊到 16 分音符網格（暫不混三連音，先求穩定
    # 輸出，三連音之後如果需要可以再加）。
    score.quantize(quarterLengthDivisors=(4,), processOffsets=True, processDurations=True, inPlace=True)
    _snap_and_declip(score)

    for part in score.parts:
        part.insert(0, meter.TimeSignature(time_signature))
    # 量化後有些音符時值沒辦法直接對應到單一音符記號（例如橫跨拍子邊界的
    # 時值），`makeMeasures()` 自己不會處理這種情況、直接丟例外
    # （MusicXMLExportException: inexpressible durations）；`makeNotation()`
    # 是完整流程（分小節＋把跨邊界的時值拆成連結線相連的多個音符＋聲部
    # 梁柱），才能正確處理，不能只呼叫 makeMeasures()。
    score.makeNotation(inPlace=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    score.write("musicxml", fp=output_path)
    return output_path


A4_WIDTH_UNITS = 2100   # A4 寬 21cm，verovio 的單位是 1/10mm
A4_HEIGHT_UNITS = 2970  # A4 高 29.7cm

# ⚠️ 實測踩到的坑（這是「字還是偏小」這個問題真正的根因，花了一輪才
# 抓到）：一開始以為 verovio 的 `scale` 選項就是「放大音符」，但實測
# 發現調大 `scale`（40→100→130）之後，PDF 看起來完全沒變——使用者直接
# 用瀏覽器開 SVG 檔案時有看到變大，但轉成 PDF 就沒有了。追查發現
# `scale` 其實是把「頁面本身＋裡面的內容」一起等比例放大（連 verovio
# 回傳的 SVG 宣告的像素寬高都會跟著 `scale` 變大，例如 scale=130 時
# 頁面會從 2100px 變成 2730px），但音符相對頁面的比例完全沒變（用
# `renderToSVG()` 輸出比對「每行塞幾個小節」，scale=40/100/130 答案都是
# 20 個小節沒有改變）。而我們後面轉 PDF 一定會把整張圖等比例縮放回
# 「真正 A4 紙張大小」（見 `render_musicxml_to_pdf()` 的 `scale_factor`
# 那段）——縮放回固定的真實尺寸時，`scale` 造成的像素膨脹會被完全抵銷，
# 淨效果等於沒做。真正能讓音符「相對頁面」變大的做法，是讓 verovio
# 誤以為頁面比真正的 A4 還要小（`pageWidth`/`pageHeight` 都乘上
# `NOTATION_ZOOM`<1）——音符在 verovio 自己的排版單位裡絕對大小不變，
# 但在這個「變小的頁面」裡佔的比例變大了；最後轉 PDF 時一樣把這個結果
# 等比例拉伸回真正的 A4 尺寸，音符就會跟著一起被拉大。
NOTATION_ZOOM = 0.8  # 實測：這首 Bach 每行塞的小節數從 20 個降到 14 個
# （放大約 1.4 倍），頁數沒有增加（還是 2 頁）；`scale` 改回 100 的
# 標準值即可，它不影響「相對頁面的大小」，加大沒有意義。

VEROVIO_OPTIONS = {
    "pageWidth": round(A4_WIDTH_UNITS * NOTATION_ZOOM),
    "pageHeight": round(A4_HEIGHT_UNITS * NOTATION_ZOOM),
    # 刻意不開 adjustPageHeight：原本開著的時候，verovio 會把頁面高度
    # 縮到剛好符合樂譜內容，樂譜沒塞滿最後一頁時，PDF 那一頁就只有內容
    # 那麼高、沒有多出來的空白——使用者反應列印出來不是一張完整的 A4。
    # 關掉之後頁面高度永遠固定在 A4 高度，內容塞不滿的地方自然留白。
    "scale": 100,
    "header": "none",  # 關掉 verovio 自己會畫的那個小標題佔位文字（沒設標題時
    # 會顯示成 "1 Fragment" 之類的預設字樣）——標題/作曲家這裡改成完全自己用
    # reportlab 畫（見 render_musicxml_to_pdf() 說明），不需要 verovio 再畫一次。
    #
    # ⚠️ spacingLinear/spacingNonLinear 刻意維持 verovio 的預設值（0.25／
    # 0.6），不要調小：中間有一輪試過調小這兩個值讓一行能多塞一點小節
    # （估計的音符間距變緊，casting-off 階段選進比較多小節），實測確實
    # 讓每行塞的小節數變多了——但也連帶讓每一行撐開（justify）不到完整
    # 的可印刷寬度，整個右半邊留下一大段沒填滿的空白（使用者反映「整個
    # A4 的右側、作曲家 Bach 下方都是空白」）。用 `svg2rlg` 直接讀取
    # verovio 吐出的 SVG，比對不同 spacingLinear/NonLinear 值下，每一行
    # 樂譜畫到頁面的哪個位置才找到：調小這兩個值雖然讓「沒撐開前」的
    # 小節更密，但同時也縮小了需要撐開的幅度，而 verovio 的撐開（justify）
    # 演算法在這個情況下沒有把那段差距填滿，淨效果是留白變多、不是變少。
    # 改回預設值後，實測同一份樂譜每一行都确實撐開到完整可印刷寬度，
    # 一行放的小節數（平均約 2.8 個）雖然沒有調小時那麼多（3.2 個），
    # 但沒有留白問題，兩害相權取其輕。
    "spacingLinear": 0.25,
    "spacingNonLinear": 0.6,
    # ⚠️ pageMarginLeft/Right/Top/Bottom 預設值（50）實測換算成 SVG 像素
    # 是「固定的 500px」，跟 pageWidth/pageHeight 設多少完全無關——
    # pageWidth 縮到 1680（NOTATION_ZOOM=0.8）時，500px 的留白就占了快
    # 30% 的頁面寬度。這裡改用合理的小數值，左右上下都設一樣（25/25/
    # 15/10——上面留多一點給標題下方喘息空間），對應約頁寬的 9%，使用者
    # 要求「置中、左右留白距離一樣」，比較接近一般樂譜印刷的留白比例。
    "pageMarginLeft": 25,
    "pageMarginRight": 25,
    "pageMarginTop": 15,
    "pageMarginBottom": 10,
}

# 樂譜第一頁頂端保留給標題/作曲家的高度（point，reportlab 的單位）。
TITLE_HEADER_HEIGHT_PT = 50.0


def render_musicxml_to_pdf(
    musicxml_path: str, pdf_path: str, title: str | None = None, composer: str | None = None,
) -> str:
    """把 MusicXML 轉成使用者可以直接下載、不用另外裝 MuseScore 的 PDF。

    用 `verovio`（樂譜排版引擎）把 MusicXML 畫成 SVG（可能好幾頁），再用
    `svglib` + `reportlab` 把每頁 SVG 轉成 PDF 的一頁——這兩個都是純
    Python 套件，不需要額外安裝 MuseScore 或任何外部程式，使用者下載到
    PDF 後直接能看/列印，不用自己找軟體轉檔。

    ⚠️ 實測踩到的坑：單獨跑這支腳本沒問題，但從 `learning_app.py`（Gradio）
    的按鈕觸發時會失敗，錯誤是「Bravura/Leipzig font could not be
    loaded」——verovio 預設**自動偵測**字型/符號資源的路徑
    （`getResourcePath()`），這個自動偵測在 Gradio 把這支函式丟到背景
    worker thread 執行時會失效（不是檔案真的不見了，`getResourcePath()`
    在一般情況下指到的路徑是存在的），推測是 verovio 這個 C++ 擴充套件的
    資源初始化邏輯跟呼叫它的 thread/working directory context 有關，不是
    單純「有沒有裝」的問題。修法：**不依賴自動偵測，每次都明確指定**
    `verovio` 套件安裝位置底下的 `data/` 資料夾，不管從哪個 thread 呼叫
    結果都一樣。

    ⚠️ 另一個實測踩到的坑：verovio 的 SVG 用「像素」宣告寬高
    （例如 `width="2100px"`），`svglib` 把它轉成 PDF 用的「點」(pt) 時是
    用網頁常用的 96dpi 換算，不是「210mm 就對應 595.27pt 的真正 A4 尺寸」
    ——算出來的點數雖然長寬比例跟 A4 一樣，但數值大了快 2.6 倍（原本直接
    拿這個數字當 PDF 頁面大小，所以頁面比例看起來對，但不是真正的 A4
    紙張尺寸，使用者在螢幕上看會覺得譜偏小、列印出來也不是真的一張 A4）。
    修法：PDF 頁面固定用 `reportlab` 的真正 A4 常數，每一頁的圖都等比例
    縮放成這個尺寸再畫上去。

    ⚠️ 標題/作曲家為什麼是用 reportlab 直接畫上去，不是請 verovio 畫：
    一開始試過 MusicXML 標準的 `<credit-words>` 元素（搭配 `justify`
    對齊，`infer_fingering.run_inference()` 也確認過這段內容會被它的
    重寫步驟保留下來），用程式檢查「SVG 裡有沒有出現這幾個字」也確認過
    標題/作曲家文字真的有被畫出來——但使用者實際打開 PDF 一看，發現它
    疊在第一行樂譜的最左上角，跟譜號/音符擠在一起，幾乎看不清楚。原因
    是 verovio 不會因為頁面上有標題文字，就自動幫忙在樂譜上方多留一段
    空間——標題被畫在頁面最頂端，但樂譜第一行也是從頁面最頂端開始畫，
    兩者直接疊在一起。改成完全不靠 verovio 排版標題：用比 A4 原始高度
    `TITLE_HEADER_HEIGHT_PT` 更小的高度請 verovio 排版樂譜本身（樂譜
    自然只佔頁面下面那一部份，不會延伸到頁面最頂端），再把整張譜的圖
    畫到往下讓出 `TITLE_HEADER_HEIGHT_PT` 的位置，最後在真正空出來的
    頂端這塊用 `reportlab` 自己畫標題（置中）跟作曲家（靠右）——位置
    完全由這裡的程式碼決定，不依賴 verovio 對 `<credit>` 元素的排版
    行為，不會再疊在一起。
    """
    tk = verovio.toolkit()
    resource_path = os.path.join(os.path.dirname(verovio.__file__), "data")
    tk.setResourcePath(resource_path)
    # 2026-12-15 混合曲庫：不用 tk.loadFile(musicxml_path)——verovio 是 C++
    # 擴充套件，實測對含非 ASCII 字元（CIPI 曲名/作曲家常有重音符號，例如
    # Bartók、Dvořák）或某些標點的檔名路徑會讀檔失敗（loadFile 回傳 False，
    # 但同一個檔案內容用 loadData 讀字串完全沒問題）。改成自己讀檔內容用
    # loadData()，完全繞過路徑編碼問題，PIG 曲子（檔名多半是 ASCII）行為不變。
    with open(musicxml_path, encoding="utf-8") as f:
        musicxml_content = f.read()
    if not tk.loadData(musicxml_content):
        raise RuntimeError(f"verovio 讀不懂這份樂譜：{musicxml_path}")

    options = dict(VEROVIO_OPTIONS)
    has_header = bool(title or composer)
    pt_per_unit = A4[0] / options["pageWidth"]  # 寬度跟高度共用同一個等比例換算（verovio 版面是等比例的）
    if has_header:
        options["pageHeight"] -= TITLE_HEADER_HEIGHT_PT / pt_per_unit
    tk.setOptions(options)
    tk.redoLayout()
    n_pages = tk.getPageCount()

    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
    c = pdf_canvas.Canvas(pdf_path, pagesize=A4)
    with tempfile.TemporaryDirectory(prefix="score_pdf_") as tmpdir:
        for i in range(1, n_pages + 1):
            svg_path = os.path.join(tmpdir, f"page_{i}.svg")
            with open(svg_path, "w", encoding="utf-8") as f:
                f.write(tk.renderToSVG(i))
            drawing = svg2rlg(svg_path)
            scale_factor = A4[0] / drawing.width
            drawing.width *= scale_factor
            drawing.height *= scale_factor
            drawing.scale(scale_factor, scale_factor)
            y_offset = (A4[1] - TITLE_HEADER_HEIGHT_PT - drawing.height) if has_header else 0
            renderPDF.draw(drawing, c, 0, y_offset)

            if i == 1 and has_header:
                if composer:
                    c.setFont("Helvetica", 12)
                    c.drawRightString(A4[0] - 40, A4[1] - 32, composer)
                if title:
                    # 2026-12-15 混合曲庫踩到的真 bug：CIPI 曲名常比 PIG 長很多
                    # （例如「Bagatelle (Für Elise) a minor WoO 59」），原本固定
                    # 20pt 置中 + 作曲家靠右的排版，PIG 短曲名從沒出過問題，但長
                    # 曲名置中後的右半段會直接疊到作曲家文字上（肉眼打開 PDF才
                    # 看到，字串存不存在的檢查完全測不出來）。改成動態縮小標題
                    # 字級，縮到置中後的寬度不會跟作曲家保留的區域重疊為止，
                    # PIG 的短曲名跟原本一樣是 20pt，不受影響。
                    gap = 20.0
                    composer_width = c.stringWidth(composer, "Helvetica", 12) if composer else 0.0
                    right_boundary = A4[0] - 40 - (composer_width + gap if composer else 0.0)
                    max_title_width = min(A4[0] - 80, 2 * (right_boundary - A4[0] / 2))
                    font_size = 20
                    while font_size > 9 and c.stringWidth(title, "Helvetica-Bold", font_size) > max_title_width:
                        font_size -= 1
                    c.setFont("Helvetica-Bold", font_size)
                    c.drawCentredString(A4[0] / 2, A4[1] - 32, title)

            c.showPage()
    c.save()
    return pdf_path


_REAL_SCORE_EXTS = (".musicxml", ".xml", ".mxl")  # 本身就是正式樂譜，不用再轉譜量化一次


def transcribe_pig_piece(piece_id: int | None, input_path: str | None, output_dir: str) -> dict:
    """曲名雖然還叫「transcribe_pig_piece」（沿用舊呼叫端的名字，learning_gate.py／
    learning_app.py 都是這樣 import 的，不改名減少改動範圍），但 2026-12-15
    混合曲庫上線後，也要能處理 CIPI 曲子——CIPI 的輸入本身就是正式 MusicXML
    （不像 PIG 只有音符事件 `.txt`），不需要 `transcribe_to_musicxml()` 這一步
    量化轉譜，直接把原始檔案交給 `infer_fingering.run_inference()` 標指法即可。
    """
    title = composer = None
    if input_path is None:
        if piece_id is None:
            raise SystemExit("需要指定 --piece-id 或 --input 其中一個。")
        pieces = list_all_pieces()
        match = next((p for p in pieces if p["piece_id"] == piece_id), None)
        if match is None:
            raise SystemExit(f"piece_id={piece_id} 不在曲庫清單裡（piece_tiers.csv）。")
        input_path = match["file_path"]
        name = piece_output_name(match["piece_id"], match["composer"], match["title"])
        title, composer = match["title"], match["composer"]
    else:
        name = os.path.splitext(os.path.basename(input_path))[0]

    os.makedirs(output_dir, exist_ok=True)
    fingered_path = os.path.join(output_dir, f"{name}_fingered.xml")
    pdf_path = os.path.join(output_dir, f"{name}_fingered.pdf")
    reference_path = os.path.join(output_dir, f"{name}_reference_fingering.json")

    if os.path.splitext(input_path)[1].lower() in _REAL_SCORE_EXTS:
        transcribed_path = input_path
        print(f"輸入本身已是正式樂譜，略過轉譜量化：{transcribed_path}")
    else:
        rh_notes = reader_PIG(input_path, 0)
        lh_notes = reader_PIG(input_path, 1)
        if not rh_notes and not lh_notes:
            raise SystemExit(f"讀不到任何音符：{input_path}")
        transcribed_path = os.path.join(output_dir, f"{name}_transcribed.musicxml")
        transcribe_to_musicxml(rh_notes, lh_notes, transcribed_path, title=title, composer=composer)
        print(f"轉譜完成（尚未標指法）：{transcribed_path}")

    _resolved, rh_fingered, lh_fingered = infer_fingering.run_inference(
        transcribed_path, fingered_path, return_noteseqs=True,
    )
    print(f"已標好 AI 建議指法：{fingered_path}")

    # 存一份固定的「音高＋指法」比對基準，給循序漸進學習系統測驗階段用
    # （`learning_gate.py`）——直接存這裡實際標完指法的 noteseq，保證跟
    # 使用者下載到的 PDF/XML 內容一字不差，不是另外再重新推論一次。
    reference = {
        "right": [_note_to_reference_entry(n) for n in rh_fingered],
        "left": [_note_to_reference_entry(n) for n in lh_fingered],
    }
    with open(reference_path, "w", encoding="utf-8") as f:
        json.dump(reference, f, ensure_ascii=False, indent=2)

    render_musicxml_to_pdf(fingered_path, pdf_path, title=title, composer=composer)
    print(f"已產生可直接下載的 PDF：{pdf_path}")

    return {
        "transcribed": transcribed_path, "fingered": fingered_path, "pdf": pdf_path,
        "reference_fingering": reference_path,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece-id", type=int, default=None)
    ap.add_argument("--input", default=None, help="直接給 PIG .txt 檔路徑（跟 --piece-id 擇一）")
    ap.add_argument("--output-dir", default="transcribed_output")
    args = ap.parse_args()

    result = transcribe_pig_piece(args.piece_id, args.input, args.output_dir)
    print(f"\n完成。可以直接打開 {result['pdf']}（PDF，不用另外裝軟體），"
          f"或用 MuseScore 之類的軟體打開 {result['fingered']}（MusicXML，可編輯）核對結果——"
          "這次沒有數字可以驗證轉譜準不準，需要肉眼檢查音符時值/小節/指法顯示合不合理。")


if __name__ == "__main__":
    main()
