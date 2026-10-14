"""研究方向 1-3 手掌大小驗證：簡化版比例尺校正，不用拍整台鋼琴。

背景
----
`hand_span_estimator.py` 原本的比例尺是靠整台鍵盤的已知寬度（122.5cm，
需要完整 88 鍵入鏡＋4 角校正）反推「每公分幾個像素」。跟使用者討論後發現
鍵盤正上方俯拍實際操作有難度，且參考長度越短，像素量測的小誤差換算成
比例尺誤差的百分比就越大——與其拍局部鍵盤（用幾個白鍵的標準寬度當參考，
但不同鋼琴的實際尺寸可能有微小差異），改成在畫面裡放一個**已知精確尺寸
的參考物**（建議用 A4 紙，21.0 × 29.7cm 是國際標準尺寸，比鋼琴白鍵寬度
更不會有「實際尺寸跟假設的理論值有落差」的疑慮），點兩下標出這個參考物
一段已知長度的邊，就能算出比例尺——不用整台鋼琴入鏡，也不用鍵盤 4 角
校正。

跟 `keyboard_calibration.py` 的角色對照：那支是「鍵盤 4 角校正」，這支是
「任意已知長度參考物的 2 點校正」，兩者互不相依，`validate_hand_span.py`
可以吃任何一種（見該檔案說明）。

用法
----
  # 互動模式（需要真人在螢幕前點擊）：
  python reference_object_calibration.py --video my_video.mp4 --output my_ref.json \\
      --ref-length-cm 29.7 --label "A4 紙長邊" --interactive

  # 非互動模式（測試/批次用）：
  python reference_object_calibration.py --video my_video.mp4 --output my_ref.json \\
      --ref-length-cm 29.7 --label "A4 紙長邊" --points "320,210 320,610" --preview

點的兩個點建議是參考物同一條邊的兩端（例如 A4 紙的長邊兩個角），盡量讓
那條邊在畫面裡看起來筆直、不要太斜，量測比較準。
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

POINT_LABELS = ["P1", "P2"]


def read_first_frame(video_path: str) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"打不開影片：{video_path}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"讀不到第一格影格：{video_path}")
    return frame


def save_reference(
    output_path: str, video_path: str, points: list[tuple[float, float]], ref_length_cm: float, label: str,
) -> None:
    pixel_distance = float(np.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]))
    data = {
        "video": video_path,
        "point1": f"{points[0][0]:.0f}, {points[0][1]:.0f}",
        "point2": f"{points[1][0]:.0f}, {points[1][1]:.0f}",
        "ref_length_cm": ref_length_cm,
        "label": label,
        "px_per_cm": pixel_distance / ref_length_cm,  # 存下來方便直接檢查，validate_hand_span.py 會自己重算，不依賴這個欄位
    }
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"參考物校正結果已存到 {output_path}：{data}")


def draw_preview(
    frame: np.ndarray, points: list[tuple[float, float]], ref_length_cm: float, label: str, output_path: str,
) -> None:
    canvas = frame.copy()
    p1, p2 = (int(points[0][0]), int(points[0][1])), (int(points[1][0]), int(points[1][1]))
    cv2.line(canvas, p1, p2, (0, 255, 0), 3)
    for (x, y), point_label in zip(points, POINT_LABELS):
        cv2.circle(canvas, (int(x), int(y)), 8, (0, 0, 255), -1)
        cv2.putText(canvas, point_label, (int(x) + 12, int(y) - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    pixel_distance = np.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    cv2.putText(
        canvas, f"{label}: {ref_length_cm}cm = {pixel_distance:.0f}px",
        (mid[0] + 12, mid[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
    )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print(f"校正疊圖已存到 {output_path}（肉眼核對點的兩個點是不是真的落在參考物邊緣上）")


def calibrate_interactive(video_path: str) -> list[tuple[float, float]]:
    """需要真人操作：開視窗、依序點參考物已知邊的兩個端點。"""
    frame = read_first_frame(video_path)
    clicked: list[tuple[float, float]] = []
    window = "Reference Object Calibration - click P1, P2 (the two ends of a known-length edge; r=reset, Enter=confirm, Esc=cancel)"

    def on_mouse(event, x, y, flags, param):
        # 只印「真的點擊」，不印每一次滑鼠移動（移動事件太頻繁，正常使用
        # 時會洗版）——這行本身是拿來診斷「視窗到底有沒有收到滑鼠事件」用
        # 的，之前完全沒有任何輸出可以確認這件事，真人測試卡住時沒辦法
        # 遠端判斷問題在使用者那邊的螢幕、還是程式收不到事件；保留這行
        # （只記點擊）當作以後還遇到類似問題時的最小診斷信號。
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 2:
            clicked.append((float(x), float(y)))
            print(f"[已點擊第 {len(clicked)} 個點] ({x}, {y})", flush=True)

    # `cv2.WINDOW_NORMAL`（可移動/可調整大小的真視窗）+ 明確搬到畫面左上角
    # + 強制 TOPMOST：單純 `cv2.namedWindow(window)`（預設 AUTOSIZE）在某些
    # 環境下視窗雖然會畫出來，但滑鼠點擊事件沒有正確送到這個視窗（點了沒
    # 反應、不會出現紅點）——實測發現的真實案例，懷疑是視窗沒有真的拿到
    # 作業系統的輸入焦點。這裡用這三個步驟盡量確保視窗真的在最上層、有
    # 明確位置、是一個會接收輸入的正常視窗，不是單純畫面渲染。
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.moveWindow(window, 80, 80)
    try:
        cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass  # 不是所有 OpenCV build 都支援這個屬性，拿不到就算了，不影響其他步驟
    cv2.setMouseCallback(window, on_mouse)
    # 先畫一次、處理一次事件佇列，讓視窗真正建立完成、拿到焦點，再進主迴圈
    # ——只呼叫一次 `cv2.imshow` 後緊接 `cv2.waitKey(1)`，單純讓視窗系統有
    # 機會完成視窗建立／顯示／取得焦點這整個流程，不是為了偵測按鍵。
    cv2.imshow(window, frame)
    cv2.waitKey(1)

    # 燒進畫面本身的操作提示——不要只靠視窗標題（標題列字太小/太長，容易
    # 被忽略或截斷），直接畫在畫面左上角，使用者不用知道英文指令也看得懂。
    instruction = f"請依序點擊已知長度邊的兩個端點（已點 {{n}}/2）"

    while True:
        canvas = frame.copy()
        banner_h = 70
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], banner_h), (0, 0, 0), -1)
        cv2.putText(canvas, instruction.format(n=len(clicked)), (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(canvas, "按 r 重來 / 按 Enter 確認 / 按 Esc 取消", (16, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        for i, (x, y) in enumerate(clicked):
            cv2.circle(canvas, (int(x), int(y)), 8, (0, 0, 255), -1)
            cv2.putText(canvas, POINT_LABELS[i], (int(x) + 12, int(y) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        if len(clicked) == 2:
            cv2.line(canvas, tuple(map(int, clicked[0])), tuple(map(int, clicked[1])), (0, 255, 0), 2)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key != 255:  # 255 是「這 20ms 內沒有按鍵」，其餘都是真的按鍵事件，印出來方便診斷
            print(f"[按鍵事件] key={key}", flush=True)
        if key == ord("r"):
            clicked.clear()
        elif key in (13, ord("y")) and len(clicked) == 2:
            break
        elif key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("使用者取消校正。")

    cv2.destroyAllWindows()
    return clicked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ref-length-cm", type=float, required=True, help="參考物那條邊的實際長度（公分），例如 A4 紙長邊 29.7")
    ap.add_argument("--label", default="參考物", help="這段邊的說明文字，只是給疊圖/校正檔當註解用")
    ap.add_argument("--interactive", action="store_true", help="開視窗讓使用者點擊兩個端點（需要真人操作）")
    ap.add_argument("--points", default=None, help='非互動模式：P1 P2 兩個端點的像素座標，例如 "320,210 320,610"')
    ap.add_argument("--preview", action="store_true", help="額外存一張疊圖 PNG，肉眼核對兩點是不是真的落在參考物邊緣上")
    args = ap.parse_args()

    if args.interactive:
        points = calibrate_interactive(args.video)
    elif args.points:
        points = [tuple(map(float, pair.split(","))) for pair in args.points.split()]
        if len(points) != 2:
            raise SystemExit(f"--points 需要剛好 2 組座標（P1 P2），收到 {len(points)} 組。")
    else:
        raise SystemExit("需要指定 --interactive 或 --points 其中一種模式。")

    save_reference(args.output, args.video, points, args.ref_length_cm, args.label)

    if args.preview:
        frame = read_first_frame(args.video)
        preview_path = os.path.splitext(args.output)[0] + "_preview.png"
        draw_preview(frame, points, args.ref_length_cm, args.label, preview_path)


if __name__ == "__main__":
    main()
