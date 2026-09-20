"""產生 2026-09-16 後續消融實驗報告的簡報（.pptx）。

視覺風格延續 `Pitch_Difference_Model_Analysis.pptx`（2026-09-10 那份）：
米白底、Georgia 大標、Consolas 小標籤、鋼琴鍵裝飾條。色票、字體、座標系統
都是從那份既有簡報反解析出來的，這裡重用同一套 token，讓兩份簡報放在一起
不會突兀。

內容取材自 `AI_fingering/docs/followup_ablation_2026-09-16.md`，所有數字
都對應該報告與對應的 outputs_*/*.csv 結果。

用法：python build_followup_ppt.py
輸出：C:\\pianoplayer\\Followup_Ablation_Report_2026-09-16.pptx
"""

from __future__ import annotations

from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

# ---------------------------------------------------------------------------
# 色票 / 字體（反解析自既有簡報）
# ---------------------------------------------------------------------------
BG = RGBColor(0xEF, 0xEC, 0xE3)
CARD = RGBColor(0xF8, 0xF6, 0xEE)
DARK = RGBColor(0x1E, 0x1A, 0x16)
GOLD = RGBColor(0x8A, 0x65, 0x26)
MUTED = RGBColor(0x5B, 0x56, 0x4C)
FAINT = RGBColor(0x94, 0x8C, 0x7A)
WHITE_KEY = RGBColor(0xF8, 0xF6, 0xEE)
BLACK_KEY = RGBColor(0x1E, 0x1A, 0x16)

F_EYEBROW = "Consolas"
F_TITLE = "Georgia"
F_BODY = "Calibri"

SLIDE_W = Emu(12191695)
SLIDE_H = Emu(6858000)
MARGIN_L = Emu(594360)
NO_GRID_TABLE_STYLE = "{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"

TOTAL_SLIDES = 12


def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_slide(prs: Presentation):
    layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(layout)
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, SLIDE_H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG
    bg.line.fill.background()
    bg.shadow.inherit = False
    return slide


def _set_run(run, font=F_BODY, size=11, bold=False, color=DARK):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_text(slide, left, top, width, height, text, font=F_BODY, size=11, bold=False,
             color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=None):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if line_spacing:
            p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        _set_run(run, font=font, size=size, bold=bold, color=color)
    return box


def add_eyebrow(slide, text, top=Emu(566928), left=MARGIN_L, width=Emu(9000000)):
    return add_text(slide, left, top, width, Emu(274320), text, font=F_EYEBROW, size=12.5,
                     bold=True, color=GOLD)


def add_page_number(slide, n):
    return add_text(slide, Emu(10408615), Emu(585216), Emu(1188720), Emu(274320),
                     f"{n:02d} \u2014 {TOTAL_SLIDES:02d}", font=F_EYEBROW, size=11,
                     color=FAINT, align=PP_ALIGN.RIGHT)


def add_footer(slide, text):
    return add_text(slide, MARGIN_L, Emu(6473952), Emu(9000000), Emu(274320), text,
                     font=F_EYEBROW, size=9.5, color=FAINT)


def add_title(slide, text, top=Emu(841248), size=30, width=Emu(10789920), height=Emu(822960)):
    return add_text(slide, MARGIN_L, top, width, height, text, font=F_TITLE, size=size,
                     bold=True, color=DARK)


def header_block(slide, page_no, eyebrow, title, title_size=30, title_top=Emu(841248)):
    add_eyebrow(slide, eyebrow)
    add_page_number(slide, page_no)
    add_title(slide, title, top=title_top, size=title_size)


def add_card(slide, left, top, width, height, fill=CARD):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    try:
        shp.adjustments[0] = 0.06
    except Exception:
        pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_stat_card(slide, left, top, width, height, big, label, sub=None):
    add_card(slide, left, top, width, height)
    pad = Emu(182880)
    add_text(slide, left + pad, top + Emu(137160), width - 2 * pad, Emu(548640), big,
              font=F_TITLE, size=30, bold=True, color=DARK)
    add_text(slide, left + pad, top + Emu(685800), width - 2 * pad, Emu(365760), label,
              font=F_EYEBROW, size=10, bold=True, color=GOLD)
    if sub:
        add_text(slide, left + pad, top + height - Emu(457200), width - 2 * pad, Emu(411480),
                  sub, font=F_BODY, size=9.5, color=MUTED)
    return None


def add_table(slide, left, top, width, height, headers, rows, col_widths=None,
              header_size=10.5, body_size=11, first_col_bold=True):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    gframe = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = gframe.table
    tbl._tbl.find(qn("a:tblPr")).set("firstRow", "1")
    tbl._tbl.find(qn("a:tblPr")).set("bandRow", "1")
    style_el = tbl._tbl.find(qn("a:tblPr")).find(qn("a:tableStyleId"))
    if style_el is None:
        style_el = tbl._tbl.find(qn("a:tblPr")).makeelement(qn("a:tableStyleId"), {})
        tbl._tbl.find(qn("a:tblPr")).append(style_el)
    style_el.text = NO_GRID_TABLE_STYLE

    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = w

    for ci, htext in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = BG
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        run = p.add_run()
        run.text = htext
        _set_run(run, font=F_EYEBROW, size=header_size, bold=True, color=FAINT)

    for ri, row in enumerate(rows):
        fill = CARD if ri % 2 == 0 else BG
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = str(val)
            bold = first_col_bold and ci == 0
            _set_run(run, font=F_BODY, size=body_size, bold=bold, color=DARK)
    return gframe


def add_bullets(slide, left, top, width, height, items, size=13, gap=Pt(8), color=MUTED, bullet_color=GOLD):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = gap
        r1 = p.add_run()
        r1.text = "\u2014  "
        _set_run(r1, font=F_EYEBROW, size=size, bold=True, color=bullet_color)
        r2 = p.add_run()
        r2.text = item
        _set_run(r2, font=F_BODY, size=size, color=color)
    return box


def add_arrow(slide, left, top):
    return add_text(slide, left, top, Emu(329184), Emu(457200), "\u2192", font=F_BODY,
                     size=22, color=FAINT, align=PP_ALIGN.CENTER)


# ---------------------------------------------------------------------------
# 建立簡報
# ---------------------------------------------------------------------------
prs = new_deck()

# --- Slide 1: 標題 ------------------------------------------------------
s = blank_slide(prs)
add_text(s, MARGIN_L, Emu(1554480), Emu(9144000), Emu(365760),
         "後續消融實驗 \u00b7 FOLLOW-UP ABLATION", font=F_EYEBROW, size=13, bold=True, color=GOLD)
add_text(s, MARGIN_L, Emu(1965960), Emu(10789920), Emu(1828800),
         "找到真正對照組，\n加上完整 35-fold CV", font=F_TITLE, size=44, bold=True, color=DARK)
add_text(s, MARGIN_L, Emu(3429000), Emu(9144000), Emu(731520),
         "回應「10 維特徵是不是把 pitch-difference 的增益吃掉了」這個懷疑；\n"
         "順便把評測協定的 5-fold 代理換成真正的完整 35-fold。",
         font=F_BODY, size=17, color=MUTED, line_spacing=1.25)
# 鋼琴鍵裝飾條（座標沿用既有簡報同一條，維持品牌一致）
key_y = Emu(4297680)
white_w, white_h = Emu(566928), Emu(914400)
for i in range(18):
    x = MARGIN_L + i * white_w
    k = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, key_y, white_w, white_h)
    k.fill.solid(); k.fill.fore_color.rgb = WHITE_KEY; k.line.fill.background(); k.shadow.inherit = False
black_xs = [1060704, 1627632, 2761488, 3328416, 3895344, 5029200, 5596128,
            6729984, 7296912, 7863840, 8997696, 9564624]
for x in black_xs:
    k = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(x), key_y, Emu(201168), Emu(566928))
    k.fill.solid(); k.fill.fore_color.rgb = BLACK_KEY; k.line.fill.background(); k.shadow.inherit = False
add_text(s, MARGIN_L, Emu(5440680), Emu(10000000), Emu(320040),
         "raw_pitch_baseline.py \u00b7 raw_pitch_fullvocab.py \u00b7 single_feature_ablation.py \u00b7 "
         "baseline_kfold35.py \u2014 2026-09-15 / 09-16",
         font=F_EYEBROW, size=11.5, color=FAINT)

# --- Slide 2: 摘要 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 1, "摘要 \u00b7 SUMMARY", "懷疑成立，而且原因比想像的更細")
card_w, card_h, gap = Emu(2668000), Emu(1600200), Emu(160000)
cx = MARGIN_L
cy = Emu(1920240)
stats = [
    ("+20.1pt", "PdF 贏 RawPitch", "同 Embedding 架構，乾淨對照"),
    ("\u221210.2pt", "PdFCont 輸 RawPitchCont", "換成連續特徵，方向整個倒過來"),
    ("66.44%", "10 維特徵 baseline", "目前所有單一特徵版本都還沒贏過"),
    ("+1.64pt", "35-fold 比固定切分寬鬆", "累計自固定切分\u21925-fold\u219235-fold"),
]
for i, (big, label, sub) in enumerate(stats):
    add_stat_card(s, cx + i * (card_w + gap), cy, card_w, card_h, big, label, sub)
add_text(s, MARGIN_L, Emu(3820000), Emu(10800000), Emu(1400000),
         "用真正同架構的對照組重做一次比較後，pitch-difference 輸入確實帶來巨大增益，"
         "完全對應甚至超過論文自報的 +11~13pt——之前「打平」的結論是拿錯了對照組，"
         "不是 pitch-difference 沒用。過程中也發現一個反直覺結果：這個優勢綁在「類別型 "
         "embedding」編碼上，換成連續數值反而讓 pitch-difference 輸給絕對音高。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.3)

# --- Slide 3: 背景 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 2, "背景 \u00b7 BACKGROUND", "上一輪「打平」的結論，比錯了對象")
col_w = Emu(5100000)
col1_x, col2_x = MARGIN_L, MARGIN_L + col_w + Emu(343000)
col_y = Emu(2100000)
add_card(s, col1_x, col_y, col_w, Emu(2400000))
add_text(s, col1_x + Emu(228600), col_y + Emu(182880), col_w - Emu(457200), Emu(365760),
         "論文內部消融", font=F_EYEBROW, size=12, bold=True, color=GOLD)
add_text(s, col1_x + Emu(228600), col_y + Emu(640080), col_w - Emu(457200), Emu(1600000),
         "「換之前」只有 1 個原始 MIDI 音高特徵，BiLSTM 骨幹不變，"
         "只把輸入換成 pitch-difference。\nMgen +11~13pt。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.3)
add_card(s, col2_x, col_y, col_w, Emu(2400000))
add_text(s, col2_x + Emu(228600), col_y + Emu(182880), col_w - Emu(457200), Emu(365760),
         "本專案上一輪重現", font=F_EYEBROW, size=12, bold=True, color=GOLD)
add_text(s, col2_x + Emu(228600), col_y + Emu(640080), col_w - Emu(457200), Emu(1600000),
         "「換之前」是已經疊了 10 維工程特徵的 baseline（66.44%），"
         "遠比論文的單一特徵起點強。\nPdF 64.08~65.30%，看起來打平。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.3)
add_text(s, MARGIN_L, Emu(4750000), Emu(10800000), Emu(700000),
         "兩邊根本不是同一個「換之前」——這輪重做，把對照組換成真正同架構的絕對音高版本。",
         font=F_TITLE, size=17, bold=True, color=DARK)

# --- Slide 4: 實驗設計 -----------------------------------------------------
s = blank_slide(prs)
header_block(s, 3, "實驗設計 \u00b7 SETUP", "四支腳本，控制變因一次到位")
headers = ["腳本", "輸入表示法", "編碼方式", "要回答的問題"]
rows = [
    ["raw_pitch_baseline.py", "絕對音高", "Embedding（訓練集詞表）", "建立真正對照組"],
    ["raw_pitch_fullvocab.py", "絕對音高", "Embedding（88 鍵全音域）", "排除 OOV 假設"],
    ["single_feature_ablation.py", "絕對音高 ／ pitch-difference", "連續正規化", "排除編碼方式的混淆"],
    ["baseline_kfold35.py", "（10 維特徵 baseline）", "\u2014", "完整 35-fold CV"],
]
add_table(s, MARGIN_L, Emu(2050000), Emu(11000232), Emu(2400000), headers, rows,
          col_widths=[Emu(3100000), Emu(3100000), Emu(2600000), Emu(2200232)], body_size=12)
add_text(s, MARGIN_L, Emu(4700000), Emu(10800000), Emu(900000),
         "後三支跟既有 pitch_difference.py / bilstm_new.py 用同一套 PieceBatchGenerator、"
         "類別權重、驗證集決定 raw vs hybrid 的方法學，只換輸入這一個變數。",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.3)

# --- Slide 5: 結果 1（詞表修正沒有用） -------------------------------------
s = blank_slide(prs)
header_block(s, 4, "結果 1 \u00b7 RESULT", "修正 OOV，分數反而更差")
headers = ["模型", "詞表", "raw", "+IFR hybrid"]
rows = [
    ["RawPitch", "訓練集詞表（RH 57／LH 65，音域共 88 鍵）", "43.95%", "58.73%"],
    ["RawPitchFullVocab", "固定涵蓋全部 88 鍵", "38.37%", "56.71%"],
]
add_table(s, MARGIN_L, Emu(2050000), Emu(11000232), Emu(1200000), headers, rows,
          col_widths=[Emu(2600000), Emu(4700000), Emu(1850232), Emu(1850000)], body_size=13)
add_text(s, MARGIN_L, Emu(3550000), Emu(10800000), Emu(2000000),
         "兩版「沒看過的音高」本來就都對應未訓練的 embedding 向量——差別只在於原版把所有 "
         "OOV 音高集中映射到同一個共享 UNK id（至少訊號一致），全音域版則讓每個未見過的音高"
         "各自對應一個獨立、同樣未訓練的隨機向量。等於把「沒有訊息」這個雜訊源從 1 份攤成 "
         "23\u201331 份，預測更不穩定。\n\n\u2192「詞表覆蓋率不足」這個假設被推翻，真正的問題出在別的地方。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.35)

# --- Slide 6: 結果 2（連續特徵找到真正原因） --------------------------------
s = blank_slide(prs)
header_block(s, 5, "結果 2 \u00b7 RESULT", "問題出在 Embedding 這個編碼方式本身")
add_stat_card(s, MARGIN_L, Emu(1980000), Emu(3550000), Emu(1750000),
              "63.93%", "RawPitchCont raw", "連續 1 維絕對音高")
add_arrow(s, Emu(4300000), Emu(2650000))
add_stat_card(s, Emu(4750000), Emu(1980000), Emu(3550000), Emu(1750000),
              "43.95%", "RawPitch（Embedding）", "類別型，訓練集詞表")
add_text(s, Emu(8550000), Emu(2350000), Emu(3050000), Emu(1200000),
         "幾乎追平 lstm.py\n（64.15%，同為連續\n1 維絕對音高，不同\n架構）",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.25)
add_text(s, MARGIN_L, Emu(4150000), Emu(10800000), Emu(2100000),
         "換成連續正規化特徵（同時修正 Masking(mask_value=0.0) 在數值剛好等於 0 時會誤判"
         "成 padding 的風險，實際餵進模型的是 2 維 [正規化值, 1.0]）後，絕對音高從 38\u201344% "
         "跳到 63.93%。\n\n\u2192 真正的問題是「類別型 embedding」這個編碼方式本身，不是"
         "「絕對音高」這個資訊內容——150 首曲子的資料量，不夠讓每個音高值各自累積足夠樣本"
         "學好 embedding；連續特徵讓模型自然學到「鄰近音高相近」的順序關係。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.32)

# --- Slide 7: 反轉 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 6, "結果 3 \u00b7 RESULT", "但 pitch-difference 需要類別型編碼才能發揮")
headers = ["模型", "編碼", "raw", "+hybrid"]
rows = [
    ["PdF", "Embedding（類別型）", "64.08%", "65.30%"],
    ["PdFCont", "連續 1 維", "53.71%", "56.55%"],
    ["RawPitchCont", "連續 1 維（對照）", "63.93%", "62.09%"],
]
add_table(s, MARGIN_L, Emu(2050000), Emu(11000232), Emu(1650000), headers, rows,
          col_widths=[Emu(2600000), Emu(3300000), Emu(2550232), Emu(2550000)], body_size=13)
add_text(s, MARGIN_L, Emu(4050000), Emu(10800000), Emu(2100000),
         "PdFCont 比 PdF 掉了 10pt 以上，甚至輸給連續版的 RawPitchCont（63.93%）——方向"
         "整個倒過來了。原因：d(t) 的定義把同音重複（0）、級進（\u00b11~11）、跳進截斷"
         "（\u00b180）、和弦大小偏移（n\u00d7100）這些性質差異很大的情況硬塞進同一條數值軸，"
         "是高度非線性、非單調的映射，連續 scalar 學不出這種結構，但 embedding table 可以"
         "自由地幫每個離散值學獨立表示。\n\n\u2192 pitch-difference 的優勢綁定在類別型輸出上，"
         "不是任何數值編碼都適用。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.32)

# --- Slide 8: 完整對照表 ----------------------------------------------------
s = blank_slide(prs)
header_block(s, 7, "總表 \u00b7 FULL PICTURE", "同編碼比較才乾淨，Embedding 版真的贏")
headers = ["系列", "模型", "輸入", "raw", "+hybrid"]
rows = [
    ["Embedding", "RawPitch（訓練集詞表）", "絕對音高", "43.95%", "58.73%"],
    ["Embedding", "RawPitchFullVocab（全音域）", "絕對音高", "38.37%", "56.71%"],
    ["Embedding", "PdF", "pitch-difference", "64.08%", "65.30%"],
    ["Embedding", "PdF_WT（+方向轉移層）", "pitch-difference", "66.14%", "65.99%"],
    ["連續", "RawPitchCont", "絕對音高", "63.93%", "62.09%"],
    ["連續", "PdFCont", "pitch-difference", "53.71%", "56.55%"],
    ["10 維特徵", "bilstm_new.py（既有 baseline）", "10 維工程特徵", "66.44%", "\u2014"],
]
add_table(s, MARGIN_L, Emu(1950000), Emu(11000232), Emu(2950000), headers, rows,
          col_widths=[Emu(1750000), Emu(3650000), Emu(2600232), Emu(1500000), Emu(1500000)],
          header_size=10, body_size=10.5, first_col_bold=False)
add_text(s, MARGIN_L, Emu(5150000), Emu(10800000), Emu(1500000),
         "Embedding 內比：PdF 大勝 RawPitch +20.1pt，呼應論文 +11~13pt。連續內比：方向"
         "倒過來，RawPitchCont 反贏 PdFCont +10.2pt。跟本專案 10 維特徵 baseline 比："
         "目前所有單一特徵版本都還沒贏過 66.44%。",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.3)

# --- Slide 9: 35-fold CV ----------------------------------------------------
s = blank_slide(prs)
header_block(s, 8, "評測協定 \u00b7 PROTOCOL", "完整 35-fold，不用代理了")
add_text(s, MARGIN_L, Emu(1900000), Emu(10800000), Emu(500000),
         "原估 17\u201335 小時；實測 5-fold 每折每手只要 4\u20135.5 分鐘後改估 6\u20138 小時，"
         "實際約 6 小時背景跑完（`baseline_kfold35.py`，邏輯與 5-fold 版完全一致，"
         "只把 N_FOLDS 從 5 改成 35）。",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.3)
headers = ["協定", "raw GM", "實際輸出（adaptive）"]
rows = [
    ["固定切分（train 31-150／test 1-30）", "66.44%", "66.44%"],
    ["5-fold CV", "67.19%（+0.75pt）", "67.19%"],
    ["35-fold CV", "68.08%（+1.64pt 累計）", "67.91%"],
]
add_table(s, MARGIN_L, Emu(2550000), Emu(8200000), Emu(1650000), headers, rows,
          col_widths=[Emu(3800000), Emu(2400000), Emu(2000000)], body_size=13)
add_bullets(s, MARGIN_L, Emu(4450000), Emu(10800000), Emu(1800000), [
    "有效訓練資料量：35-fold 每折用 ~97%（145/150 首）訓練，5-fold／固定切分都只有 80%。",
    "測試集組成的運氣成分被平均掉：k-fold 是全部曲子輪流當測試集，35 種切法互相平均，"
    "不會被單一難測試集卡死。",
], size=13)

# --- Slide 10: Step 1（10 特徵 + IFR 解碼 + 35-fold，逼近論文 SOTA） --------
s = blank_slide(prs)
header_block(s, 9, "延伸實驗 \u00b7 STEP 1", "10 維特徵 + IFR 解碼 + 35-fold = 69.67%")
add_stat_card(s, MARGIN_L, Emu(1920000), Emu(3550000), Emu(1900000),
              "69.67%", "35-fold + IFR/PP/raw 三選一", "離論文自報 ~70% 只差約 0.3pt")
headers = ["協定 × 解碼", "加權平均 GM"]
rows = [
    ["固定切分 raw", "66.44%"],
    ["固定切分 +IFR hybrid（08-12 報告）", "68.0%"],
    ["35-fold raw", "68.08%"],
    ["35-fold +PP hybrid", "67.91%"],
    ["35-fold +（raw／PP／IFR 三選一）", "69.67%"],
]
add_table(s, Emu(4750000), Emu(1920000), Emu(6850232), Emu(2450000), headers, rows,
          col_widths=[Emu(4850232), Emu(2000000)], body_size=12.5)
add_text(s, MARGIN_L, Emu(4550000), Emu(10800000), Emu(1500000),
         "70 個折×手的組合裡，IFR 規則被選中 57 次、PianoPlayer 規則 0 次、raw 13 次"
         "——論文自己的 Table 1 規則穩定地比本專案原本用的 PianoPlayer 物理規則更適合"
         "當 hybrid 解碼依據。這個 69.67% 完全沒用到論文的 pitch-difference 輸入或轉移層，"
         "純靠「10 維工程特徵 + 換一種解碼規則 + 換一種評測協定」打到的。",
         font=F_BODY, size=13, color=MUTED, line_spacing=1.3)

# --- Slide 11: Step 2（融合模型，暫無加分） ---------------------------------
s = blank_slide(prs)
header_block(s, 10, "延伸實驗 \u00b7 STEP 2", "pitch-difference 當第 11 維特徵，還沒贏")
headers = ["模型", "raw", "+hybrid"]
rows = [
    ["融合模型（10 特徵 + pitch-difference embedding）", "65.38%", "67.39%（IFR hybrid）"],
    ["對照：純 10 維特徵（固定切分）", "66.44%", "68.0%（IFR hybrid）"],
]
add_table(s, MARGIN_L, Emu(2050000), Emu(11000232), Emu(1350000), headers, rows,
          col_widths=[Emu(5500232), Emu(2750000), Emu(2750000)], body_size=13)
add_text(s, MARGIN_L, Emu(3800000), Emu(10800000), Emu(2100000),
         "同一個固定切分下，融合模型全面略輸純 10 維特徵版本（raw 慢 1.06pt、+hybrid 慢 "
         "0.61pt）。代表把 pitch-difference 硬接進輸入層，目前這個做法沒有讓分類器本身"
         "變準，IFR hybrid 解碼的增益幾乎蓋過了輸入端的改動，看不出截長補短的效果。"
         "\n\n→ 固定切分都贏不了純 10 維特徵 +IFR，沒有把它延伸到 35-fold 的必要——"
         "這條路目前不建議繼續投入，除非改變融合方式（例如降低 embedding 容量、改成"
         "後期融合）再重試。",
         font=F_BODY, size=14, color=DARK, line_spacing=1.32)

# --- Slide 12: 結論 --------------------------------------------------------
s = blank_slide(prs)
header_block(s, 11, "結論 \u00b7 CONCLUSION", "一句話給指導教授")
add_text(s, MARGIN_L, Emu(2050000), Emu(10800000), Emu(3300000),
         "把本專案已知有效的兩個槓桿（IFR hybrid 解碼、35-fold 協定）疊在一起，10 維特徵 "
         "baseline 可以打到 69.67%，離論文自報的 ~70% 只差約 0.3pt，而且完全不需要論文的 "
         "pitch-difference 架構——真正有效的是「解碼規則換成論文的 Table 1 規則」和「評測"
         "協定換成 35-fold」，不是輸入表示法本身。用同架構 embedding 對 embedding 比較，"
         "pitch-difference 輸入本身也確實帶來 +20pt 級的巨大增益，對應甚至超過論文自報的 "
         "+11~13pt，只是本專案 10 維特徵起點已經墊得夠高，它還沒單獨贏過；把它當成第 11 "
         "維特徵疊加（而非取代）的嘗試，目前也還沒有加分。",
         font=F_TITLE, size=17, color=DARK, line_spacing=1.38)
add_card(s, MARGIN_L, Emu(5550000), Emu(11000232), Emu(950000))
add_text(s, MARGIN_L + Emu(228600), Emu(5680000), Emu(10500000), Emu(700000),
         "下一步建議：先把「10 維特徵 + IFR hybrid + 35-fold」的 69.67% 當成正式頭條結果；"
         "特徵融合這條路先不繼續投入，除非改變融合方式再重試。",
         font=F_BODY, size=13, bold=True, color=DARK, line_spacing=1.3)


for s in prs.slides:
    add_footer(s, "Pitch-Difference 後續消融 \u00b7 Follow-up Ablation")

out_path = r"C:\pianoplayer\Followup_Ablation_Report_2026-09-16.pptx"
prs.save(out_path)
print("Saved:", out_path)
