"""兩個 app（app.py、learning_app.py）共用的介面樣式。

2026-12-16：使用者提供「前端介面修改範本」（`前端介面修改範本/` 三張圖：風格規格、
指法小教練上傳頁、循序漸進學習選曲頁），要求照那個「可愛風」風格改版——天空藍＋
薄荷綠＋奶油黃、粉圓體標題、全圓按鈕配軟糖陰影、圓角卡片。

⚠️ 這支檔案只負責「長什麼樣子」：顏色、字體、圓角、陰影、按鈕/卡片/標籤樣式。
不放任何跟解鎖、過關、分數判定有關的程式碼——那些邏輯完全不在這支檔案的討論範圍，
`app.py`／`learning_app.py` 改用這份主題時也只換 `theme=`/`css=` 參數，不動其他邏輯。

用法
----
  from theme import APP_THEME, APP_CSS
  demo.launch(theme=APP_THEME, css=APP_CSS)
"""

from __future__ import annotations

import gradio as gr

# 風格規格的色票（原始 hex 值照抄，顏色名稱也照範本的中文命名）
COLOR_SKY = "#8ECDF5"       # 主色 天空藍：按鈕底色、目前步驟
COLOR_SKY_PALE = "#E2F2FD"  # 淺藍：圖示底、標籤
COLOR_MINT = "#1F8566"      # 薄荷綠：可以練習、MIDI
COLOR_MINT_PALE = "#DDF4EC"  # 淺薄荷：綠色標籤底
COLOR_CREAM = "#FFD84D"     # 奶油黃：建議、推薦
COLOR_PAGE_BG = "#F3F8FD"   # 頁面底色
COLOR_CARD = "#FFFFFF"      # 卡片用純白
COLOR_INK = "#3D3350"       # 文字 葡萄墨：主要文字
COLOR_INK_SOFT = "#6B6080"  # 次要文字：說明、提示
COLOR_SKY_SHADOW = "#4A9AD1"  # 天空藍按鈕的軟糖陰影（比主色深一階）
COLOR_GRAY_PALE = "#EDEFF3"   # 鎖定狀態用的中性灰標籤底

# gr.themes.Color 需要 c50~c950 十階；只有 c400 (=COLOR_SKY) 跟 c500 (=COLOR_MINT)
# 是範本指定的確切色號，其餘階層是以它們為基準內插的淺/深階，給 Gradio 內部
# （hover、邊框等）用，不是另外设计的新颜色决策。
_SKY = gr.themes.Color(
    c50="#F3F8FD", c100="#E2F2FD", c200="#CDE7FA", c300="#B3DBF8",
    c400="#8ECDF5", c500="#6FB8E8", c600="#4A9AD1", c700="#2D63A0",
    c800="#1F4A73", c900="#15344F", c950="#0D2235",
)
_MINT = gr.themes.Color(
    c50="#F3FBF8", c100="#DDF4EC", c200="#B9E8D9", c300="#8ED9C2",
    c400="#52C09E", c500="#1F8566", c600="#17684F", c700="#114F3C",
    c800="#0B3A2C", c900="#07281E", c950="#041911",
)

APP_THEME = gr.themes.Soft(
    primary_hue=_SKY,
    secondary_hue=_MINT,
    neutral_hue=gr.themes.colors.slate,
    # 只放一個 gr.themes.GoogleFont：Gradio 6 的 font 清單裡放第二個 GoogleFont()
    # 物件會丟 AttributeError（'str' object has no attribute 'name'，實測過的雷），
    # 所以 Nunito 用這個官方機制載入，粉圓體 Huninn 改用下面 APP_CSS 的
    # @import 手動載入、CSS 另外指定在標題/按鈕上。
    font=[gr.themes.GoogleFont("Nunito"), "Huninn", "Noto Sans TC", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Nunito"), "ui-monospace", "monospace"],
).set(
    body_background_fill=COLOR_PAGE_BG,
    body_background_fill_dark=COLOR_PAGE_BG,
    body_text_color=COLOR_INK,
    body_text_color_dark=COLOR_INK,
    block_background_fill=COLOR_CARD,
    block_background_fill_dark=COLOR_CARD,
    # Soft 主題的 Row／Group 預設用 panel_background_fill（跟 block_background_fill
    # 是兩個不同的 token），沒蓋掉的話會是偏灰藍的中性色——2026-12-17 發現：
    # `.step-card` 內層那個 Gradio 自動重複渲染出來的 div（見下面 `:not()` 選擇器
    # 的註解）就是吃這個值，沒蓋白色時，卡片內部空隙會透出一塊灰色。
    panel_background_fill=COLOR_CARD,
    panel_background_fill_dark=COLOR_CARD,
    background_fill_primary=COLOR_CARD,
    background_fill_primary_dark=COLOR_CARD,
    background_fill_secondary=COLOR_CARD,
    background_fill_secondary_dark=COLOR_CARD,
    block_radius="28px",
    block_border_width="0px",
    block_shadow="0 10px 26px rgba(61,51,80,0.08)",
    block_label_text_color=COLOR_INK_SOFT,
    block_label_text_color_dark=COLOR_INK_SOFT,
    block_title_text_color=COLOR_INK,
    block_title_text_color_dark=COLOR_INK,
    input_background_fill=COLOR_CARD,
    input_radius="18px",
    input_border_color=COLOR_SKY_PALE,
    table_radius="20px",
    container_radius="24px",
    # 按鈕：全圓角＋軟糖陰影（按下去會往下沉，陰影跟著變薄，模擬「按下去」的感覺）
    button_large_radius="999px",
    button_small_radius="999px",
    button_medium_radius="999px",
    button_large_padding="14px 30px",
    button_transform_hover="translateY(-1px)",
    button_transform_active="translateY(3px)",
    button_transition="all 0.05s ease-out",
    button_border_width="2px",
    button_primary_background_fill=COLOR_SKY,
    button_primary_background_fill_hover="#A7D9F8",
    button_primary_text_color="#234C7C",
    button_primary_text_color_hover="#234C7C",
    button_primary_border_color=COLOR_SKY,
    button_primary_border_color_hover=COLOR_SKY,
    button_primary_shadow=f"0 5px 0 0 {COLOR_SKY_SHADOW}",
    button_primary_shadow_hover=f"0 5px 0 0 {COLOR_SKY_SHADOW}",
    button_primary_shadow_active=f"0 1px 0 0 {COLOR_SKY_SHADOW}",
    button_secondary_background_fill=COLOR_CARD,
    button_secondary_background_fill_hover=COLOR_SKY_PALE,
    button_secondary_text_color="#2D63A0",
    button_secondary_text_color_hover="#2D63A0",
    button_secondary_border_color=COLOR_SKY,
    button_secondary_border_color_hover=COLOR_SKY,
    button_secondary_shadow="none",
    button_secondary_shadow_hover="none",
)

APP_CSS = """
/* 粉圓體 Huninn：Gradio 的 font 清單一次只能放一個 GoogleFont() 物件（放第二個
   會直接讓整個 app 啟動失敗），所以這個字型改用 @import 手動載入樣式表。
   @import 必須是這份 CSS 的第一條規則，放在其他規則後面瀏覽器會忽略它。 */
@import url('https://fonts.googleapis.com/css2?family=Huninn&display=swap');

.gradio-container {
    background: #F3F8FD !important;
}

/* 標題／按鈕／分頁標籤用粉圓體 Huninn，內文維持 Nunito（英數）＋ Huninn（中文退回）。 */
h1, h2, h3, h4,
button, .tab-nav button, [role="tab"] {
    font-family: "Huninn", "Noto Sans TC", sans-serif !important;
}
h1, h2, h3 {
    color: #3D3350 !important;
    font-weight: 700 !important;
}

/* ---- 卡片：20px 圓角、白底、沒有實線邊框，靠陰影分層（範本「圓角與陰影」一節） ----
   2026-12-17 使用者兩次回報，分兩階段調小：
   第一次：步驟 4「看結果」好幾張白卡疊在一起，內縮留白 30px 顯得偏大——
   四個步驟共用同一套 `.step-card`，這裡調小是全站一起變，不是只改步驟 4
   （單獨改步驟 4 會讓前三步跟第四步不一致）。
   第二次：卡片左右直接貼齊版面寬度，看不到 `.gradio-container` 本身的灰藍色
   背景（`COLOR_PAGE_BG`）——只調小內距、圓角還不夠，再加上左右 margin 讓
   卡片本身變窄，四邊都露得出背景色。圓角跟著留白比例一起再收小一點，不是
   留白變小、圓角沒跟著變而顯得頭重腳輕。 ----
   Gradio 把 elem_classes 同時套到外層跟內層兩層 div（同一個 Group 渲染出巢狀的
   兩個 .step-card），直接用 `.step-card` 選會套兩次、卡片疊卡片。用
   `:not(.step-card *)` 只選最外層那一層當真正的卡片外框。
   卡片內部（不管哪一層、哪個子元件）的背景統一蓋成白色：Gradio 的 Markdown／Row
   之類區塊預設背景不是純白（是 neutral 色階的 c200，實測 #E2E8F0），裡面的留白
   縫隙會透出一塊灰色——不逐一猜是哪個元件在吃這個色，直接整張卡片內部都蓋白。
   上傳區自己的淡藍／淡綠色（`.upload-video`／`.upload-midi`）、Radio／Checkbox
   選中狀態（`.selected`，例如切分預覽的膠囊切換）選擇器層級比這裡高或者有
   `:not(.selected)` 排除，不會被蓋掉——2026-12-17 發現：沒排除 `.selected` 時，
   選中的膠囊會被這條規則蓋成白底，配上主題原本給選中狀態的白字，變成
   「白字疊白底」整個看不見。
   同一天又發現第二個案例：步驟 4 自己用 `gr.HTML()` 畫的卡片（建議卡、數字卡、
   總結卡圓環說明…）全部塞在 `.prose`（Gradio 幫 Markdown／HTML 元件的「渲染後
   內容」包的那層 class）裡面，也被這條規則一起蓋成白底——例如建議卡左上角
   的編號圓圈，底色被蓋白、配上原本的白字，一樣變成看不到。`.prose` 底下是
   我們自己寫的 HTML，不是 Gradio 生出來、會透出灰色的那層，所以额外排除
   `.prose` 整層，兩種情況都不會再互相打架。 */
.step-card:not(.step-card *) {
    border: none !important;
    border-radius: 20px !important;
    padding: 18px !important;
    /* 2026-12-17 使用者回報：卡片左右貼齊整個版面寬度，看不到背景的灰藍色——
       加左右 margin 讓卡片比版面窄一點，四邊都露得出背景色，不是只有卡片
       之間的上下縫隙看得到。
       同一天第二次回報：每個分頁第一張卡片的「上面」沒有灰色，直接貼齊分頁
       標籤列——原本只有 margin-bottom，最上面那張卡片沒有「前一張卡片的
       margin-bottom」可以墊出空隙，才會貼齊。改成上下都留 14px（不是只靠
       bottom），不管卡片前面是分頁標籤列、還是另一張卡片，上面都保證有
       一樣的縫隙。 */
    margin: 14px 28px !important;
    box-shadow: 0 10px 26px rgba(61,51,80,0.08) !important;
}
.step-card, .step-card *:not(.selected):not(.selected *):not(.prose):not(.prose *) {
    background-color: #FFFFFF !important;
    background-image: none !important;
}
.step-card .step-card {
    box-shadow: none !important;
    border-radius: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* ---- 上傳區：虛線圓角拖放區，影片用天空藍、MIDI 用薄荷綠（範本實作提示第 2 點） ----
   2026-12-16 使用者回報：空白狀態的拖放框太窄太高——Gradio 內部把「拖放提示」
   （圖示＋文字）放在 `.upload-container` 裡的 `.wrap`，這層預設只貼齊內容寬度、
   不會撐滿卡片，所以看起來窄窄一條還拉得很高。只調整這層的寬／高，不動其他
   地方（例如上傳完影片後顯示播放器用的另一層 `.wrap`，不在 `.upload-container`
   底下，不受這幾條規則影響）。 */
.upload-video .upload-container .wrap {
    border: 2px dashed #8ECDF5 !important;
    background: #F3F8FD !important;
}
.upload-midi .upload-container .wrap {
    border: 2px dashed #1F8566 !important;
    background: #F3FBF8 !important;
}
.upload-video .upload-container .wrap,
.upload-midi .upload-container .wrap {
    border-radius: 24px !important;
    width: 100% !important;
    height: 300px !important;
    min-height: 300px !important;
}
/* 上傳完檔案後，MIDI 檔名／大小那一列下面還有一條 Gradio 原生的灰色空白長條
   （`.upload-container` 旁邊的留白列，原本用來放其他按鈕，這裡沒用到）。
   改成跟上面淡綠色拖放框同一色調，不要是突兀的灰色。 */
.upload-midi > div > div:last-child {
    background: #F3FBF8 !important;
}

/* ---- 提示條：黃色警告／綠色成功／藍色一般提示，三種語氣共用同一個底座 ---- */
.notice {
    border-radius: 18px;
    padding: 16px 22px;
    margin-bottom: 14px;
    font-size: 15px;
    line-height: 1.6;
}
.notice .notice-title { font-weight: 700; font-size: 16px; margin-bottom: 4px; }
.notice.notice-warning { background: #FFF6DC; color: #8A6D00; }
.notice.notice-warning .notice-title { color: #8A6D00; }
.notice.notice-success { background: #DDF4EC; color: #0B3A2C; }
.notice.notice-success .notice-title { color: #0B3A2C; }
.notice.notice-info { background: #E2F2FD; color: #234C7C; }
.notice.notice-info .notice-title { color: #234C7C; }

/* ---- 純文字區塊：不要是卡片 ----
   2026-12-17 使用者回報：步驟 3 最上面那句標題的頭幾個字被「圓弧狀的東西」
   切到——原因是 `APP_THEME` 把 `block_radius`／`block_shadow` 設成全站預設，
   任何沒包在 `.step-card` 裡的裸元件（例如直接放在分頁裡的標題文字）都會
   自動長出一個圓角陰影的白色卡片外框，預設留白不夠多，28px 的圓角會蓋到
   文字開頭。這裡把這種「純文字、不要卡片外框」的元件整個蓋掉：背景、陰影、
   圓角、留白全部歸零，看起來就是貼在頁面底色上的純文字/純提示內容。 */
.bare-block, .bare-block > .block {
    background: transparent !important;
    box-shadow: none !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 0 !important;
}

/* ---- 步驟 2：確認鍵盤位置——角點狀態卡、偵測品質卡、切分預覽占位框 ---- */
.corner-card-title, .quality-title { font-weight: 700; color: #3D3350; font-size: 17px; margin-bottom: 12px; }
.corner-check-list { margin: 0; padding-left: 22px; }
.corner-check-list li { margin-bottom: 8px; color: #3D3350; }
.corner-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 14px;
}
.corner-cell {
    border-radius: 14px;
    padding: 10px 14px;
    font-weight: 600;
    text-align: center;
    border: 2px solid transparent;
}
.corner-cell.corner-done { background: #DDF4EC; color: #17684F; }
.corner-cell.corner-next { background: #E2F2FD; color: #234C7C; border-color: #8ECDF5; }
.corner-cell.corner-todo { background: #F3F4F6; color: #8291A0; }
.corner-hint, .quality-hint { color: #6B6080; font-size: 14px; margin-top: 6px; }

.quality-row { display: flex; justify-content: space-between; font-size: 15px; color: #3D3350; margin-top: 10px; }
.quality-row b { color: #234C7C; }
.quality-bar-track { background: #EDEFF3; border-radius: 999px; height: 10px; overflow: hidden; margin-top: 6px; }
.quality-bar-fill { background: #8ECDF5; height: 100%; border-radius: 999px; }
.quality-fallback { color: #6B6080; margin-top: 8px; }

.key-grid-placeholder {
    border: 2px dashed #CDE7FA;
    border-radius: 24px;
    padding: 56px 24px;
    text-align: center;
    color: #6B6080;
}
.key-grid-placeholder .placeholder-icon { font-size: 32px; display: block; margin-bottom: 10px; }
.key-grid-placeholder .placeholder-title { font-weight: 700; color: #3D3350; font-size: 17px; display: block; margin-bottom: 6px; }

/* ---- 表格：圓角、淺藍表頭、葡萄墨文字（範本第 3 點：影片相關用天空藍） ---- */
table, [role="grid"] {
    border-collapse: separate !important;
    border-spacing: 0 !important;
    border-radius: 20px !important;
    overflow: hidden !important;
}
table thead th, [role="grid"] [role="columnheader"] {
    background: #E2F2FD !important;
    color: #234C7C !important;
    font-weight: 700 !important;
    border: none !important;
}
table td, table th, [role="grid"] [role="gridcell"] {
    border: none !important;
    border-bottom: 1px solid #EDEFF3 !important;
}

/* ---- 分頁標籤改成圓形步驟樣式：選到的那一步是實心天空藍圓角藥丸，
   其他步驟是淺色外框藥丸（現有的「①②③④」文字本身就是帶圈數字，不用另外
   加圖層畫圓圈）。範本第 2 點：Tabs 改成上方的圓形數字步驟樣式。 ---- */
.tab-nav button, [role="tablist"] button, [role="tab"] {
    border-radius: 999px !important;
    font-weight: 700 !important;
    padding: 10px 22px !important;
    margin-right: 10px !important;
    border: 2px solid #CDE7FA !important;
    color: #6B6080 !important;
    background: transparent !important;
}
.tab-nav button.selected, [role="tab"][aria-selected="true"] {
    background: #8ECDF5 !important;
    border-color: #8ECDF5 !important;
    color: #234C7C !important;
}
/* 2026-12-17：已完成的分頁顯示綠色勾勾。流程本身是嚴格依序往前走（不能跳頁），
   所以「完成了」= 「排在目前選到的分頁前面」，純 CSS 就能判斷，不用額外存狀態：
   :has() 挑出「後面兄弟裡有被選到的分頁」的那些分頁，也就是目前分頁之前的全部。 */
[role="tab"]:has(~ [role="tab"][aria-selected="true"]) {
    border-color: #1F8566 !important;
    color: #17684F !important;
}
[role="tab"]:has(~ [role="tab"][aria-selected="true"])::before {
    content: "✓ ";
}
/* 分頁標籤只當「目前在第幾步」的指示燈，不能直接點擊跳頁——導覽只能用頁面裡的
   「上一步／下一步」按鈕（原本就是這樣設計，這裡純粹沿用、只改外觀）。 */
.tab-nav button, [role="tablist"] button {
    pointer-events: none !important;
    cursor: default !important;
}
/* 2026-12-17 使用者回報：①②③④ 藥丸下面那條分隔線貼著藥丸文字——這條線其實是
   Gradio 原生 `.tab-container::after`（`[role="tablist"]` 本身那層）畫出來的，
   固定在該元素框線的最下緣（`bottom: 0`），藥丸本身的 padding 讓文字很貼近那個
   框線底部。往下挪開這條線本身（而不是加藥丸的 padding，藥丸外觀已經調好了），
   讓線跟藥丸文字之間空出一點距離。 */
[role="tablist"]::after {
    bottom: -12px !important;
}

/* ---- 標籤／徽章（可以練習、還沒解鎖、推薦…）：見 learning_progress.py 的
   STATUS_* 常數與 weakness_md 的卡片 HTML，這裡只放共用的徽章基礎樣式。 ---- */
.pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 14px;
    white-space: nowrap;
}

/* ---- 頁首右上角的膠囊連結（例如「前往循序漸進學習系統」） ---- */
.pill-link-wrap { display: flex; justify-content: flex-end; }
.pill-link {
    display: inline-block;
    padding: 10px 20px;
    border-radius: 999px;
    border: 2px solid #8ECDF5;
    color: #2D63A0 !important;
    font-weight: 700;
    text-decoration: none !important;
    background: #FFFFFF;
}
.pill-link:hover { background: #E2F2FD; }

/* ---- 依弱點建議練習：獨立的奶油黃卡片（範本第 4 點） ---- */
.weakness-card {
    border-radius: 28px;
    padding: 24px 28px;
    box-shadow: 0 10px 26px rgba(61,51,80,0.08);
}

/* ---- 步驟 3：分析設定——手掌大小 4×2 卡片按鈕、情緒橫排膠囊 ---- */
.hand-size-radio .wrap {
    display: grid !important;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
}
.hand-size-radio label {
    border: 2px solid #DCE0E6;
    border-radius: 16px;
    padding: 14px 10px;
    text-align: center;
    background: #FFFFFF;
}
.hand-size-radio label span {
    white-space: pre-line;
    line-height: 1.5;
    font-weight: 600;
    color: #3D3350;
}
.hand-size-radio label.selected {
    border-color: #8ECDF5;
    background: #E2F2FD;
}

.pill-radio .wrap { display: flex !important; flex-wrap: wrap; gap: 10px; }
.pill-radio label {
    border: 2px solid #DCE0E6;
    border-radius: 999px;
    padding: 8px 20px;
    background: #FFFFFF;
    color: #3D3350;
}
.pill-radio label.selected {
    border-color: #8ECDF5;
    background: #8ECDF5;
}
.pill-radio label.selected span { color: #234C7C !important; }

/* 卡片／膠囊本身的底色跟框線就是選取狀態，不需要再額外畫一顆原生圓點 */
.hand-size-radio input[type="radio"], .pill-radio input[type="radio"],
.tier-filter-radio input[type="radio"] {
    position: absolute;
    opacity: 0;
    width: 0;
    height: 0;
}

/* 2026-12-29：學習系統「選曲」的難度層篩選器——使用者要求比照「送出測驗」
   那顆主按鈕的糖果感 3D 風格（不是 `.pill-radio` 那種單純扁平膠囊），所以
   直接沿用上面 gr.Theme() 裡 `button_primary_*` 用的同一組數值（天空藍
   COLOR_SKY／陰影 COLOR_SKY_SHADOW、hover 上浮 1px、按下下沉到只剩 1px 陰影），
   選到的那一層長得像「按下去」的按鈕，沒選到的像「還沒按」的按鈕。 */
.tier-filter-radio .wrap { display: flex !important; flex-wrap: wrap; gap: 16px; }
.tier-filter-radio label {
    border: 2px solid #DCE0E6;
    border-radius: 999px;
    padding: 12px 28px;
    background: #FFFFFF;
    color: #3D3350;
    font-weight: 700;
    box-shadow: 0 4px 0 0 #C7CCD4;
    transition: all 0.05s ease-out;
}
.tier-filter-radio label:hover { transform: translateY(-1px); }
.tier-filter-radio label:active { transform: translateY(3px); box-shadow: 0 1px 0 0 #C7CCD4; }
.tier-filter-radio label span { font-size: 18px; }
.tier-filter-radio label.selected {
    border-color: #8ECDF5;
    background: #8ECDF5;
    box-shadow: 0 5px 0 0 #4A9AD1;
}
.tier-filter-radio label.selected:active { box-shadow: 0 1px 0 0 #4A9AD1; }
.tier-filter-radio label.selected span { color: #234C7C !important; }

/* ---- 步驟 4：總結卡 ---- */
.summary-card { display: flex; gap: 32px; align-items: center; justify-content: space-between; }
.summary-left { flex: 1; min-width: 0; }
.summary-eyebrow {
    display: inline-block;
    background: #DDF4EC; color: #17684F;
    font-size: 14px; font-weight: 700;
    padding: 4px 14px; border-radius: 999px;
    margin-bottom: 12px;
}
.summary-headline { font-size: 32px; font-weight: 700; color: #1A3A5E; line-height: 1.3; margin-bottom: 10px; }
.summary-sub { font-size: 17px; color: #52606D; }
.summary-next { font-size: 17px; color: #1A3A5E; font-weight: 600; margin-top: 10px; }
.summary-ring-wrap { flex: none; display: flex; flex-direction: column; align-items: center; width: 180px; }
.summary-ring-pct { font-size: 22px; font-weight: 700; color: #1A3A5E; margin-top: 8px; }
.summary-ring-label { font-size: 14px; color: #52606D; margin-top: 2px; }
.summary-ring-sub { font-size: 13px; color: #8291A0; text-align: center; margin-top: 4px; }

/* ---- 步驟 4：三（四）張小數字卡 ---- */
.stat-row { display: flex; gap: 20px; margin-top: 18px; }
.stat-card {
    flex: 1; background: #F8FAFC; border: 1px solid #E3E7EC; border-radius: 18px;
    padding: 20px 22px;
}
.stat-title { font-size: 15px; color: #52606D; margin-bottom: 8px; }
.stat-value { font-size: 24px; font-weight: 700; color: #1A3A5E; }
.stat-sub { font-size: 14px; color: #8291A0; margin-top: 6px; }

/* ---- 步驟 4：建議卡 ---- */
.advice-card {
    border-radius: 18px;
    padding: 20px 22px;
    margin-bottom: 14px;
}
.advice-card.card-cream { background: #FFF6DC; }
.advice-card.card-white { background: #FFFFFF; border: 1px solid #E3E7EC; }
.advice-card.card-mint { background: #DDF4EC; }
.advice-card-top { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.advice-num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 26px; height: 26px; border-radius: 999px;
    background: #1A3A5E; color: white; font-weight: 700; font-size: 14px; flex: none;
}
.advice-cat {
    font-size: 13px; font-weight: 700; color: #234C7C;
    background: #E2F2FD; padding: 3px 12px; border-radius: 999px;
}
.advice-title { font-size: 19px; font-weight: 700; color: #1A3A5E; margin-bottom: 6px; }
.advice-body { font-size: 16px; color: #52606D; line-height: 1.6; }
.advice-more-item { font-size: 15px; color: #52606D; margin-bottom: 10px; line-height: 1.6; }

/* 隱藏按鈕偽裝成「跳到時間點」文字連結 */
.link-btn, .link-btn.block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #2D63A0 !important;
    text-decoration: underline;
    font-weight: 600 !important;
    padding: 4px 0 !important;
    width: auto !important;
    min-width: 0 !important;
}

/* ---- 步驟 4：先練這幾個地方——卡片清單 Radio ---- */
.practice-radio .wrap { display: flex !important; flex-direction: column; gap: 10px; }
.practice-radio label {
    border: 2px solid #E3E7EC;
    border-radius: 16px;
    padding: 12px 16px;
    background: #FFFFFF;
}
.practice-radio label span { white-space: pre-line; line-height: 1.6; color: #3D3350; }
.practice-radio label.selected { border-color: #8ECDF5; background: #E2F2FD; }

/* ---- 步驟 4：聲音表現圓角進度條 ---- */
.sound-bar-row { display: flex; align-items: center; gap: 14px; margin-bottom: 12px; }
.sound-bar-label { width: 60px; flex: none; font-size: 15px; color: #3D3350; font-weight: 600; }
.sound-bar-track { flex: 1; background: #EDEFF3; border-radius: 999px; height: 14px; overflow: hidden; }
.sound-bar-fill { background: #8ECDF5; height: 100%; border-radius: 999px; }
.sound-bar-empty {
    background: repeating-linear-gradient(45deg, #EDEFF3, #EDEFF3 6px, #E3E7EC 6px, #E3E7EC 12px);
}
.sound-bar-value { width: 70px; flex: none; text-align: right; font-size: 14px; color: #52606D; }
.sound-bar-value.sound-bar-na { color: #8291A0; }
.sound-bar-hint { font-size: 14px; color: #8291A0; margin-top: 4px; }

/* ---- 步驟 4：沒有可比對資料 ---- */
.no-data-card { text-align: center; padding: 24px 12px; }
.no-data-title { font-size: 20px; font-weight: 700; color: #1A3A5E; margin-bottom: 14px; }
.no-data-body { font-size: 16px; color: #52606D; line-height: 1.8; text-align: left; display: inline-block; }
"""
