#!/usr/bin/env python3
"""
head_crop_yolo.py - YOLOv8-Face 頭部偵測與裁切

模型：arnabdhar/YOLOv8-Face-Detection（HuggingFace 自動下載）
  - 支援多張臉、大角度側臉
  - 純臉部偵測，無骨架 fallback

輸出：
  assets/jpg_yolo/           裁切結果
  assets/jpg_yolo/debug/     debug 圖（偵測框 + 信心值 + 裁切框）
"""

import argparse
import sys
from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

EXPAND_TOP    = 0.60
EXPAND_BOTTOM = 0.30
EXPAND_SIDE   = 0.22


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


def pick_best_face(boxes, img_w, img_h):
    """
    多張臉選擇策略：
    - 優先選最靠近「圖片水平中心、垂直上方 1/3」的臉
    - 次要：conf 越高越優先
    """
    if len(boxes) == 0:
        return None
    if len(boxes) == 1:
        return boxes[0]

    cx_img   = img_w / 2
    cy_target = img_h * 0.33

    def score(b):
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        dist = ((cx - cx_img) ** 2 + (cy - cy_target) ** 2) ** 0.5
        return dist - float(b.conf) * 200

    return min(boxes, key=score)


def draw_debug(img_bgr, boxes, selected_box, crop_box):
    out = img_bgr.copy()

    for b in boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        conf = float(b.conf)
        is_sel = (b is selected_box)

        color = (0, 220, 0) if is_sel else (120, 120, 120)
        thick = 2 if is_sel else 1

        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)

        label = f"{conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

        # 臉部中心錨點
        if is_sel:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.drawMarker(out, (cx, cy), (0, 255, 255),
                           cv2.MARKER_CROSS, 24, 2)

    if crop_box:
        cx1, cy1, cx2, cy2 = crop_box
        cv2.rectangle(out, (cx1, cy1), (cx2, cy2), (0, 255, 0), 3)
        label = f"HEAD CROP {cx2-cx1}x{cy2-cy1}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(out, (cx1, cy1 - th - 10), (cx1 + tw + 6, cy1), (0, 180, 0), -1)
        cv2.putText(out, label, (cx1 + 3, cy1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    return out


def process_image(model, img_path: Path, out_dir: Path, debug_dir: Path,
                  conf_thresh: float, imgsz: int) -> bool:
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"  [WARN] 無法讀取: {img_path}")
        return False

    img_h, img_w = img_bgr.shape[:2]

    results = model(img_bgr, imgsz=imgsz, conf=conf_thresh, verbose=False)
    boxes = results[0].boxes

    selected = pick_best_face(boxes, img_w, img_h)
    crop_box = None
    source = "none"

    if selected is not None:
        x1, y1, x2, y2 = map(int, selected.xyxy[0].tolist())
        crop_box = expand_bbox(x1, y1, x2, y2, img_w, img_h)
        source = f"YOLO ({len(boxes)} 張臉, conf={float(selected.conf):.2f})"

    debug_img = draw_debug(img_bgr, boxes, selected, crop_box)
    cv2.imwrite(str(debug_dir / f"{img_path.stem}_debug{img_path.suffix}"), debug_img)

    if crop_box is None:
        print(f"  [MISS] {img_path.name}  (偵測到 {len(boxes)} 張臉)")
        return False

    cx1, cy1, cx2, cy2 = crop_box
    cv2.imwrite(str(out_dir / f"{img_path.stem}_head{img_path.suffix}"),
                img_bgr[cy1:cy2, cx1:cx2])
    print(f"  [OK]   {img_path.name}  {cx2-cx1}x{cy2-cy1}  {source}")
    return True


def main():
    parser = argparse.ArgumentParser(description="YOLOv8-Face 頭部裁切")
    parser.add_argument("input", help="輸入圖片或資料夾路徑")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--debug-dir", default=None)
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="YOLO 推論解析度（預設 1280）")
    parser.add_argument("--conf", type=float, default=0.4,
                        help="偵測信心閾值（預設 0.4）")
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

    out_dir   = Path(args.output)    if args.output    else base_dir.parent / f"{base_dir.name}_yolo"
    debug_dir = Path(args.debug_dir) if args.debug_dir else out_dir / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    print("載入 YOLOv8-Face 模型...")
    from ultralytics import YOLO
    from huggingface_hub import hf_hub_download
    import warnings
    warnings.filterwarnings("ignore")

    model_path = hf_hub_download("arnabdhar/YOLOv8-Face-Detection", "model.pt")
    model = YOLO(model_path)
    print(f"模型就緒  imgsz={args.imgsz}  conf={args.conf}")

    print(f"\n共 {len(images)} 張圖片")
    print(f"裁切: {out_dir}")
    print(f"Debug: {debug_dir}\n")

    ok = sum(process_image(model, p, out_dir, debug_dir, args.conf, args.imgsz)
             for p in images)
    print(f"\n完成: {ok}/{len(images)} 張頭部裁切成功")


if __name__ == "__main__":
    main()
