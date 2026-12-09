"""手掌大小驗證（碩論範圍第 3 點／國科會計畫書定稿 3-3）：
「以琴鍵寬度當比例尺」換算出來的公分數，到底準不準、穩不穩。

背景
----
計畫書定稿（`../nstc_draft/CM03_2_方法_第一年.md`「手掌跨度估測」）的做法：
學習者把手平放在琴鍵上拍一張照片，**以琴鍵寬度為比例尺**換算手掌跨度。
驗證方式也照定稿，不找受試者、不需 IRB：

  ① 估得準：把已知長度的物品放在琴鍵上拍照，比較換算值與實際長度的誤差。
  ② 估得穩：同一個物品換不同角度、光線多拍幾張，換算值應該相近。

這跟 2026-10-14 的做法（`reference_object_calibration.py`，用 A4 紙當比例尺，
n=1 誤差 2.48%）不同：那次刻意避開「從琴鍵推比例尺」這一段，而定稿要驗證的
正是這一段。舊工具保留不刪，論文可以把那筆當成「換成 A4 比例尺時」的對照。

比例尺怎麼算
----
在照片上點兩條白鍵之間的縫，兩點之間跨了 N 個白鍵，標準鋼琴 7 個白鍵（一個
八度）= 16.5 cm（跟 `pig_pipeline.keypos_midi()` 的 `keybsize` 同一個數字），
所以 `px_per_cm = 像素距離 / (N × 16.5 / 7)`。再點物品兩端，像素距離 ÷ px_per_cm
就是換算值。

系統實際使用時，學習者不會先量自己的鋼琴，所以**主要結果用標準值 16.5 cm**；
另外可以填「自己用尺量的 7 個白鍵寬度」，同時算一份用實測鍵寬的換算值，
拆開看誤差有多少是來自「這台鋼琴跟標準尺寸不一樣」、多少是來自點選與拍攝。

拍攝步驟（建議份量）
----
1. 準備 2～3 個長度不同的物品，用尺量好實際長度，例如 30 cm 直尺（約一隻手張開的長度）、
   15 cm 直尺、悠遊卡長邊（約 8.6 cm）。物品平放在白鍵上，跟鍵盤平行。
2. ① 估得準：每個物品用「俯拍・正常光」各拍 3 張（每張稍微挪一下位置再拍）。
3. ② 估得穩：挑一個物品（建議 30 cm 直尺）位置不動，每種拍攝條件各拍 2～3 張：
   斜拍約 15 度、斜拍約 30 度、偏暗、側光／有陰影、從鍵盤側邊斜拍。
4. （選填）用尺量一次這台琴 7 個白鍵（C 到下一個 C 前）的寬度，標記時填進去。
5. 標記：每張照片點 2 條白鍵縫（藍）＋物品兩端（紅），跨的白鍵長度跟物品差不多比較準，
   按「存這筆」。全部標完按「產生統計」。

用法
----
  python hand_scale_validation.py            # 啟動標記介面（http://127.0.0.1:7862）
  python hand_scale_validation.py --report   # 只印統計（讀 hand_scale_validation.csv）
  python hand_scale_validation.py --self-test
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "hand_scale_validation.csv")
PHOTO_DIR = os.path.join(HERE, "hand_scale_photos")
REPORT_PATH = os.path.join(HERE, "hand_scale_validation_report.md")

STANDARD_OCTAVE_CM = 16.5  # 7 個白鍵，跟 pig_pipeline.keypos_midi() 的 keybsize 一致
WHITE_KEYS_PER_OCTAVE = 7
DEFAULT_CONDITION = "俯拍・正常光"
CONDITION_CHOICES = [
    DEFAULT_CONDITION, "斜拍約15度・正常光", "斜拍約30度・正常光",
    "俯拍・偏暗", "俯拍・側光／有陰影", "從鍵盤側邊斜拍",
]
CSV_COLUMNS = [
    "time", "photo", "object", "true_length_cm", "condition", "n_white_keys",
    "key_x1", "key_y1", "key_x2", "key_y2", "obj_x1", "obj_y1", "obj_x2", "obj_y2",
    "measured_octave_cm", "est_length_cm", "error_cm", "error_pct",
    "est_length_measured_keys_cm", "error_measured_keys_pct",
]


# ---------------------------------------------------------------------------
# 換算（純函式，介面與報告共用）
# ---------------------------------------------------------------------------

def _dist(p, q) -> float:
    return math.hypot(q[0] - p[0], q[1] - p[1])


def px_per_cm(key_p1, key_p2, n_white_keys: float, octave_cm: float = STANDARD_OCTAVE_CM) -> float:
    span_cm = n_white_keys * octave_cm / WHITE_KEYS_PER_OCTAVE
    if span_cm <= 0:
        raise ValueError("白鍵數要大於 0")
    return _dist(key_p1, key_p2) / span_cm


def convert(key_p1, key_p2, obj_p1, obj_p2, n_white_keys: float, true_length_cm: float,
            measured_octave_cm: float | None = None) -> dict:
    """回傳換算值與誤差。誤差 = 換算值 − 真值（正的代表高估）。"""
    obj_px = _dist(obj_p1, obj_p2)
    est = obj_px / px_per_cm(key_p1, key_p2, n_white_keys)
    out = {
        "est_length_cm": est,
        "error_cm": est - true_length_cm,
        "error_pct": (est - true_length_cm) / true_length_cm * 100,
        "est_length_measured_keys_cm": None,
        "error_measured_keys_pct": None,
    }
    if measured_octave_cm:
        est_m = obj_px / px_per_cm(key_p1, key_p2, n_white_keys, measured_octave_cm)
        out["est_length_measured_keys_cm"] = est_m
        out["error_measured_keys_pct"] = (est_m - true_length_cm) / true_length_cm * 100
    return out


# ---------------------------------------------------------------------------
# 統計報告
# ---------------------------------------------------------------------------

def load_rows(path: str | None = None) -> pd.DataFrame:
    path = path or CSV_PATH
    if not os.path.exists(path):
        return pd.DataFrame(columns=CSV_COLUMNS)
    return pd.read_csv(path)


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    """① 估得準：只用「俯拍・正常光」的照片（計畫預設的拍攝方式），逐物品統計誤差。"""
    base = df[df["condition"] == DEFAULT_CONDITION]
    if base.empty:
        return pd.DataFrame()
    rows = []
    for obj, g in base.groupby("object"):
        rows.append({
            "物品": obj, "真值(cm)": g["true_length_cm"].iloc[0], "張數": len(g),
            "換算平均(cm)": g["est_length_cm"].mean(),
            "平均絕對誤差(cm)": g["error_cm"].abs().mean(),
            "平均絕對誤差(%)": g["error_pct"].abs().mean(),
            "最大絕對誤差(%)": g["error_pct"].abs().max(),
        })
    rows.append({
        "物品": "全部", "真值(cm)": np.nan, "張數": len(base),
        "換算平均(cm)": np.nan,
        "平均絕對誤差(cm)": base["error_cm"].abs().mean(),
        "平均絕對誤差(%)": base["error_pct"].abs().mean(),
        "最大絕對誤差(%)": base["error_pct"].abs().max(),
    })
    return pd.DataFrame(rows)


def stability_table(df: pd.DataFrame) -> pd.DataFrame:
    """② 估得穩：同一物品在所有拍攝條件下的換算值分散程度。CV = 標準差 ÷ 平均。"""
    rows = []
    for obj, g in df.groupby("object"):
        if g["condition"].nunique() < 2:
            continue
        est = g["est_length_cm"]
        rows.append({
            "物品": obj, "真值(cm)": g["true_length_cm"].iloc[0], "張數": len(g),
            "拍攝條件數": g["condition"].nunique(),
            "換算平均(cm)": est.mean(), "標準差(cm)": est.std(ddof=1),
            "變異係數 CV(%)": est.std(ddof=1) / est.mean() * 100,
            "最小～最大(cm)": f"{est.min():.2f}～{est.max():.2f}",
            "最差條件": g.loc[g["error_pct"].abs().idxmax(), "condition"],
        })
    return pd.DataFrame(rows)


def by_condition_table(df: pd.DataFrame) -> pd.DataFrame:
    """各拍攝條件的平均絕對誤差，看哪種拍法最傷。"""
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("condition")
    return pd.DataFrame({
        "張數": g.size(),
        "平均絕對誤差(%)": g["error_pct"].apply(lambda s: s.abs().mean()),
        "平均誤差(%)（正=高估）": g["error_pct"].mean(),
    }).reset_index().rename(columns={"condition": "拍攝條件"})


def _md_table(df: pd.DataFrame) -> str:
    """不依賴 tabulate 的簡單 markdown 表格（NaN 顯示成空白）。"""
    def cell(v):
        if isinstance(v, float):
            return "" if v != v else f"{v:.2f}"
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def build_report(df: pd.DataFrame) -> str:
    if df.empty:
        return "還沒有任何標記資料。"
    lines = [
        f"# 手掌大小比例尺驗證結果（{datetime.now():%Y-%m-%d}）\n",
        f"共 {len(df)} 張照片、{df['object'].nunique()} 個物品、{df['condition'].nunique()} 種拍攝條件。"
        f"比例尺用標準鍵寬（7 個白鍵 = {STANDARD_OCTAVE_CM} cm）。\n",
        "## ① 估得準（只看「俯拍・正常光」）\n",
    ]
    acc = accuracy_table(df)
    lines.append(_md_table(acc) if not acc.empty else "（還沒有「俯拍・正常光」的照片）")
    lines.append("\n## ② 估得穩（同一物品、不同角度／光線）\n")
    stab = stability_table(df)
    lines.append(_md_table(stab) if not stab.empty else "（還沒有物品拍過 2 種以上條件）")
    lines.append("\n## 各拍攝條件的誤差\n")
    lines.append(_md_table(by_condition_table(df)))
    measured = df.dropna(subset=["error_measured_keys_pct"])
    if not measured.empty:
        lines.append(
            "\n## 標準鍵寬 vs 實測鍵寬\n\n"
            f"有填實測鍵寬的 {len(measured)} 張：標準鍵寬平均絕對誤差 "
            f"{measured['error_pct'].abs().mean():.2f}%，改用實測鍵寬 "
            f"{measured['error_measured_keys_pct'].abs().mean():.2f}%。"
            "兩者的差距就是「這台鋼琴跟標準尺寸不同」造成的部分。"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 標記介面
# ---------------------------------------------------------------------------

POINT_ROLES = ["琴鍵 起點", "琴鍵 終點", "物品 一端", "物品 另一端"]
POINT_COLORS = [(37, 99, 235), (37, 99, 235), (220, 38, 38), (220, 38, 38)]  # RGB：藍＝琴鍵、紅＝物品


def load_photo(path: str) -> np.ndarray:
    """讀照片並依 EXIF 轉正（手機直拍的照片不轉的話，畫面跟點的座標會對不上）。"""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()


def draw_marks(image: np.ndarray, points: list) -> np.ndarray:
    import cv2

    canvas = image.copy()
    scale = max(1.0, max(image.shape[:2]) / 1200)  # 高解析照片上點和線要畫粗一點才看得到
    r, t = int(8 * scale), max(2, int(3 * scale))
    for a, b in ((0, 1), (2, 3)):
        if len(points) > b:
            p, q = points[a], points[b]
            cv2.line(canvas, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), POINT_COLORS[a], t)
    for i, (x, y) in enumerate(points):
        cv2.circle(canvas, (int(x), int(y)), r, POINT_COLORS[i], -1)
    return canvas


def next_step_text(points: list) -> str:
    if len(points) < 4:
        hint = {
            0: "點一條**白鍵之間的縫**（建議選在物品旁邊、同一排）",
            1: "往右數 N 個白鍵，點另一條縫（N 填在右邊，建議跨過的長度跟物品差不多）",
            2: "點**物品的一端**",
            3: "點**物品的另一端**",
        }[len(points)]
        return f"👉 第 {len(points) + 1}/4 點（{POINT_ROLES[len(points)]}）：{hint}"
    return "✅ 4 個點都標好了。再點一下會移動最近的那個點；確認後按「計算」。"


def build_app():
    import gradio as gr

    def on_upload(path):
        if path is None:
            return None, None, [], "請先上傳照片。"
        img = load_photo(path)
        return img, img, [], next_step_text([])

    def on_click(raw, points, evt: gr.SelectData):
        if raw is None:
            return gr.update(), points, "請先上傳照片。"
        click = (float(evt.index[0]), float(evt.index[1]))
        points = list(points)
        if len(points) >= 4:
            nearest = min(range(4), key=lambda i: _dist(points[i], click))
            points[nearest] = click
        else:
            points.append(click)
        return draw_marks(raw, points), points, next_step_text(points)

    def on_reset(raw):
        return raw, [], next_step_text([])

    def on_compute(points, n_keys, true_len, measured_octave):
        if len(points) != 4:
            return "⚠️ 還沒標完 4 個點。"
        if not true_len or true_len <= 0 or not n_keys or n_keys <= 0:
            return "⚠️ 請填物品實際長度和跨過的白鍵數。"
        r = convert(points[0], points[1], points[2], points[3], n_keys, true_len, measured_octave or None)
        msg = (f"換算長度 **{r['est_length_cm']:.2f} cm**（實際 {true_len:.2f} cm），"
               f"誤差 **{r['error_cm']:+.2f} cm（{r['error_pct']:+.2f}%）**")
        if r["est_length_measured_keys_cm"] is not None:
            msg += (f"\n\n用你實測的鍵寬：{r['est_length_measured_keys_cm']:.2f} cm"
                    f"（{r['error_measured_keys_pct']:+.2f}%）")
        return msg

    def on_save(photo_path, points, n_keys, true_len, measured_octave, obj_name, condition):
        if photo_path is None or len(points) != 4 or not obj_name or not true_len:
            return "⚠️ 照片、4 個點、物品名稱、實際長度都要有才能存。", gr.update()
        r = convert(points[0], points[1], points[2], points[3], n_keys, true_len, measured_octave or None)
        os.makedirs(PHOTO_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")  # 含微秒，同一秒存兩筆也不會互相覆蓋
        saved_photo = os.path.join(PHOTO_DIR, f"{stamp}_{os.path.basename(photo_path)}")
        shutil.copyfile(photo_path, saved_photo)
        row = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "photo": os.path.relpath(saved_photo, HERE), "object": obj_name.strip(),
            "true_length_cm": true_len, "condition": condition, "n_white_keys": n_keys,
            "key_x1": points[0][0], "key_y1": points[0][1], "key_x2": points[1][0], "key_y2": points[1][1],
            "obj_x1": points[2][0], "obj_y1": points[2][1], "obj_x2": points[3][0], "obj_y2": points[3][1],
            "measured_octave_cm": measured_octave or None, **r,
        }
        df = pd.concat([load_rows(), pd.DataFrame([row])], ignore_index=True)[CSV_COLUMNS]
        df.to_csv(CSV_PATH, index=False)
        return (f"💾 已存第 {len(df)} 筆（{obj_name}／{condition}，誤差 {r['error_pct']:+.2f}%）。"
                "換下一張照片繼續。"), recent_table(df)

    def recent_table(df=None):
        df = load_rows() if df is None else df
        cols = ["time", "object", "condition", "true_length_cm", "est_length_cm", "error_pct"]
        return df[cols].tail(15).iloc[::-1].round(2) if len(df) else pd.DataFrame(columns=cols)

    def on_report():
        df = load_rows()
        text = build_report(df)
        if not df.empty:
            with open(REPORT_PATH, "w", encoding="utf-8") as f:
                f.write(text)
            text += f"\n\n（已存到 `{os.path.basename(REPORT_PATH)}`）"
        return text

    with gr.Blocks(title="手掌大小比例尺驗證") as demo:
        gr.Markdown(
            "# 📏 手掌大小比例尺驗證（以琴鍵寬度為比例尺）\n"
            "把已知長度的物品放在琴鍵上拍照，標出琴鍵比例尺和物品兩端，看換算出來的長度準不準。"
            "**藍點**＝琴鍵比例尺，**紅點**＝物品。"
        )
        raw_state = gr.State(None)
        points_state = gr.State([])
        with gr.Row():
            with gr.Column(scale=1):
                photo = gr.Image(type="filepath", label="① 上傳照片", sources=["upload"])
                obj_name = gr.Textbox(label="物品名稱（同一個物品每次都用同一個名字）", placeholder="例如：30cm 直尺、悠遊卡長邊")
                true_len = gr.Number(label="物品實際長度（cm，用尺量）", precision=2)
                n_keys = gr.Number(value=7, label="琴鍵兩點之間跨過幾個白鍵", precision=0)
                condition = gr.Dropdown(CONDITION_CHOICES, value=DEFAULT_CONDITION, allow_custom_value=True,
                                        label="拍攝條件")
                measured_octave = gr.Number(label="（選填）你用尺量的 7 個白鍵寬度（cm）", precision=2)
                with gr.Row():
                    reset_btn = gr.Button("🔄 重新標點")
                    compute_btn = gr.Button("🧮 計算", variant="secondary")
                    save_btn = gr.Button("💾 存這筆", variant="primary")
                result_md = gr.Markdown()
                save_md = gr.Markdown()
            with gr.Column(scale=2):
                step_md = gr.Markdown("請先上傳照片。")
                canvas = gr.Image(label="② 在照片上點 4 個點", interactive=False)
        gr.Markdown("### 最近存的紀錄")
        recent = gr.Dataframe(value=recent_table, interactive=False)
        report_btn = gr.Button("📊 產生統計（① 估得準、② 估得穩）")
        report_md = gr.Markdown()

        photo.change(on_upload, inputs=photo, outputs=[canvas, raw_state, points_state, step_md])
        canvas.select(on_click, inputs=[raw_state, points_state], outputs=[canvas, points_state, step_md])
        reset_btn.click(on_reset, inputs=raw_state, outputs=[canvas, points_state, step_md])
        compute_btn.click(on_compute, inputs=[points_state, n_keys, true_len, measured_octave], outputs=result_md)
        save_btn.click(on_save, inputs=[photo, points_state, n_keys, true_len, measured_octave, obj_name, condition],
                       outputs=[save_md, recent])
        report_btn.click(on_report, outputs=report_md)
    return demo


# ---------------------------------------------------------------------------

def self_test() -> None:
    # 一個八度 7 鍵 = 330 px → 20 px/cm；30 cm 物品理論上 600 px。
    r = convert((100, 50), (430, 50), (100, 80), (700, 80), 7, 30.0)
    assert abs(r["est_length_cm"] - 30.0) < 1e-9 and abs(r["error_pct"]) < 1e-9
    # 這台琴實際八度 16.3 cm，用標準 16.5 換算會高估約 1.2%；填實測值後誤差歸零。
    px = 16.3 * 20  # 實際 7 鍵在照片上 326 px
    r = convert((0, 0), (px, 0), (0, 10), (30 * 20, 10), 7, 30.0, measured_octave_cm=16.3)
    assert r["error_pct"] > 1.0 and abs(r["error_measured_keys_pct"]) < 1e-9
    fake = pd.DataFrame([
        {"object": "尺", "true_length_cm": 30, "condition": DEFAULT_CONDITION, "est_length_cm": 30.3, "error_cm": 0.3, "error_pct": 1.0, "error_measured_keys_pct": np.nan},
        {"object": "尺", "true_length_cm": 30, "condition": "斜拍約30度・正常光", "est_length_cm": 29.4, "error_cm": -0.6, "error_pct": -2.0, "error_measured_keys_pct": np.nan},
        {"object": "卡", "true_length_cm": 8.56, "condition": DEFAULT_CONDITION, "est_length_cm": 8.6, "error_cm": 0.04, "error_pct": 0.47, "error_measured_keys_pct": 0.1},
    ])
    print(build_report(fake))
    print("自我檢查通過。")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.report:
        print(build_report(load_rows()))
    else:
        app = build_app()
        if args.smoke_test:
            app.launch(prevent_thread_lock=True, quiet=True, server_port=7862)
            app.close()
            print("Smoke test 通過。")
        else:
            app.launch(server_port=7862)
