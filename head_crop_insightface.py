#!/usr/bin/env python3
"""
head_crop_insightface.py - InsightFace buffalo_l 頭部偵測與裁切

模型：buffalo_l (RetinaFace + ArcFace)
  - 支援大角度側臉（比 MediaPipe 寬容許多）
  - 自動下載模型到 ~/.insightface/models/buffalo_l/

輸出：
  assets/jpg_insightface/            裁切結果
  assets/jpg_insightface/debug/      debug 圖（骨架 + bbox + 關鍵點 + 裁切框）
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

EXPAND_TOP    = 0.60
EXPAND_BOTTOM = 0.30
EXPAND_SIDE   = 0.22

# 5 個臉部關鍵點顏色（左眼/右眼/鼻/左嘴角/右嘴角）
KP_COLORS = [
    (0, 200, 255),   # 左眼  橙黃
    (0, 200, 255),   # 右眼
    (0, 255, 100),   # 鼻    綠
    (255, 100, 0),   # 左嘴角 藍
    (255, 100, 0),   # 右嘴角
]


def expand_bbox(x1, y1, x2, y2, img_w, img_h,
                top=EXPAND_TOP, bottom=EXPAND_BOTTOM, side=EXPAND_SIDE):
    bw, bh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    return (
        max(0, int(cx - bw / 2 - side * bw)),
        max(0, int(y1 - top * bh)),
        min(img_w, int(cx + bw / 2 + side * bw)),
        min(img_h, int(y2 + bottom * bh)),
    )


def pose_anchor(face):
    """用鼻尖關鍵點作為臉部錨點（kps index 2）。"""
    if face.kps is not None and len(face.kps) >= 3:
        return tuple(face.kps[2].astype(int))
    # fallback: bbox 中心
    b = face.bbox.astype(int)
    return ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)


def pick_best_face(faces, img_w, img_h):
    """
    多張臉時的選擇策略：
    - 優先選位置最靠近「圖片中心上方 1/3」的臉
      （人像照片主角通常居中且稍高）
    - 次要條件：det_score 最高
    """
    if not faces:
        return None
    if len(faces) == 1:
        return faces[0]

    cx_img = img_w / 2
    # 目標 y：圖片上方 1/3
    cy_target = img_h * 0.33

    def score(f):
        b = f.bbox
        cx = (b[0] + b[2]) / 2
        cy = (b[1] + b[3]) / 2
        dist = ((cx - cx_img) ** 2 + (cy - cy_target) ** 2) ** 0.5
        # 距離越近 → 優先；det_score 高 → 加分
        return dist - f.det_score * 200

    return min(faces, key=score)


def draw_debug(img_bgr, faces, selected_face, crop_box):
    out = img_bgr.copy()
    img_h, img_w = out.shape[:2]

    for face in faces:
        b = face.bbox.astype(int)
        is_sel = (face is selected_face)
        box_color  = (0, 220, 0)   if is_sel else (120, 120, 120)
        kp_color   = None          # 每個點用 KP_COLORS
        line_thick = 2             if is_sel else 1

        # 偵測 bbox
        cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), box_color, line_thick)

        # 信心值
        label = f"{face.det_score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (b[0], b[1] - th - 6), (b[0] + tw + 4, b[1]), box_color, -1)
        cv2.putText(out, label, (b[0] + 2, b[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        # 5 個關鍵點
        if face.kps is not None:
            for i, kp in enumerate(face.kps):
                c = KP_COLORS[i] if is_sel else (80, 80, 80)
                cv2.circle(out, tuple(kp.astype(int)), 5 if is_sel else 3, c, -1)

        # 臉部方向線（左眼→右眼，眼睛中點→鼻子）
        if is_sel and face.kps is not None and len(face.kps) >= 5:
            kps = face.kps.astype(int)
            cv2.line(out, tuple(kps[0]), tuple(kps[1]), (0, 180, 255), 2)  # 兩眼連線
            eye_mid = ((kps[0] + kps[1]) / 2).astype(int)
            cv2.line(out, tuple(eye_mid), tuple(kps[2]), (0, 255, 120), 2)  # 鼻線

    # 錨點（鼻尖）
    if selected_face is not None:
        anchor = pose_anchor(selected_face)
        cv2.drawMarker(out, anchor, (0, 255, 255), cv2.MARKER_CROSS, 24, 2)

    # 裁切框
    if crop_box:
        cx1, cy1, cx2, cy2 = crop_box
        cv2.rectangle(out, (cx1, cy1), (cx2, cy2), (0, 255, 0), 3)
        label = f"HEAD CROP {cx2-cx1}x{cy2-cy1}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(out, (cx1, cy1 - th - 10), (cx1 + tw + 6, cy1), (0, 180, 0), -1)
        cv2.putText(out, label, (cx1 + 3, cy1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    return out


def process_image(app, img_path: Path, out_dir: Path, debug_dir: Path) -> bool:
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"  [WARN] 無法讀取: {img_path}")
        return False

    img_h, img_w = img_bgr.shape[:2]

    faces = app.get(img_bgr)

    selected = pick_best_face(faces, img_w, img_h)
    crop_box = None
    source = "none"

    if selected is not None:
        b = selected.bbox.astype(int)
        x1, y1, x2, y2 = b[0], b[1], b[2], b[3]
        crop_box = expand_bbox(x1, y1, x2, y2, img_w, img_h)
        n = len(faces)
        source = f"InsightFace ({n} 張臉, score={selected.det_score:.2f})"

    debug_img = draw_debug(img_bgr, faces, selected, crop_box)
    cv2.imwrite(str(debug_dir / f"{img_path.stem}_debug{img_path.suffix}"), debug_img)

    if crop_box is None:
        print(f"  [MISS] {img_path.name}  (偵測到 {len(faces)} 張臉)")
        return False

    cx1, cy1, cx2, cy2 = crop_box
    cv2.imwrite(str(out_dir / f"{img_path.stem}_head{img_path.suffix}"),
                img_bgr[cy1:cy2, cx1:cx2])
    print(f"  [OK]   {img_path.name}  {cx2-cx1}x{cy2-cy1}  {source}")
    return True


def main():
    parser = argparse.ArgumentParser(description="InsightFace buffalo_l 頭部裁切")
    parser.add_argument("input", help="輸入圖片或資料夾路徑")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--debug-dir", default=None)
    parser.add_argument("--det-size", type=int, default=1280,
                        help="偵測解析度（預設 1280；適合 3496x4656 原圖）")
    parser.add_argument("--det-thresh", type=float, default=0.5,
                        help="偵測信心閾值 0~1（預設 0.5）")
    args = parser.parse_args()

    input_path = Path(args.input)
    if input_path.is_file():
        images = [input_path] if input_path.suffix.lower() in IMAGE_EXTS else []
        base_dir = input_path.parent
    elif input_path.is_dir():
        images = sorted(p for p in input_path.iterdir()
                        if p.suffix.lower() in IMAGE_EXTS)
        base_dir = input_path
    else:
        print(f"錯誤: 找不到 {input_path}")
        sys.exit(1)

    if not images:
        print(f"錯誤: {input_path} 內找不到圖片")
        sys.exit(1)

    out_dir = Path(args.output) if args.output else base_dir.parent / f"{base_dir.name}_insightface"
    debug_dir = Path(args.debug_dir) if args.debug_dir else out_dir / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    print(f"載入 InsightFace buffalo_l 模型...")
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    det_size = (args.det_size, args.det_size)
    app.prepare(ctx_id=0, det_size=det_size)
    if args.det_thresh != 0.5:
        app.det_model.det_thresh = args.det_thresh
    print(f"模型就緒  偵測解析度: {det_size}  閾值: {args.det_thresh}")

    print(f"\n共 {len(images)} 張圖片")
    print(f"裁切: {out_dir}")
    print(f"Debug: {debug_dir}\n")

    ok = sum(process_image(app, p, out_dir, debug_dir) for p in images)
    print(f"\n完成: {ok}/{len(images)} 張頭部裁切成功")


if __name__ == "__main__":
    main()
