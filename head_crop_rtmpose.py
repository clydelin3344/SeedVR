#!/usr/bin/env python3
"""
head_crop_rtmpose.py - RTMO 多人 Pose 頭部偵測與裁切

模型：RTMO-m（rtmlib，one-stage 多人 Pose，自動下載）
  - 一次偵測畫面中所有人的骨架
  - COCO 17 關鍵點：0=鼻、1=左眼、2=右眼、3=左耳、4=右耳
                    5=左肩、6=右肩、7-10=手肘/手腕
                    11-16=臀膝踝

選人策略（由 pick_best_person 決定）：
  1. 肩膀寬度越大 → 在畫面中佔比越大（主角通常更接近鏡頭）
  2. 相同大小時偏好靠近圖片水平中心的人

輸出：
  assets/jpg_rtmpose/           裁切結果
  assets/jpg_rtmpose/debug/     debug 圖（所有骨架 + 選中標示 + 裁切框）
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

EXPAND_TOP    = 0.60
EXPAND_BOTTOM = 0.30
EXPAND_SIDE   = 0.22

# COCO 17 連線（骨架繪製用）
SKELETON_EDGES = [
    (0, 1), (0, 2),           # 鼻→眼
    (1, 3), (2, 4),           # 眼→耳
    (0, 5), (0, 6),           # 鼻→肩（頭頸）
    (5, 6),                   # 肩帶
    (5, 7), (7, 9),           # 左臂
    (6, 8), (8, 10),          # 右臂
    (5, 11), (6, 12),         # 軀幹
    (11, 12),                 # 臀帶
    (11, 13), (13, 15),       # 左腿
    (12, 14), (14, 16),       # 右腿
]

# 關鍵點顏色（頭部=橘、上身=綠、下身=藍）
KP_COLORS = [
    (0, 165, 255),  # 0 鼻
    (0, 165, 255),  # 1 左眼
    (0, 165, 255),  # 2 右眼
    (0, 165, 255),  # 3 左耳
    (0, 165, 255),  # 4 右耳
    (0, 220, 80),   # 5 左肩
    (0, 220, 80),   # 6 右肩
    (0, 220, 80),   # 7 左肘
    (0, 220, 80),   # 8 右肘
    (0, 220, 80),   # 9 左腕
    (0, 220, 80),   # 10 右腕
    (80, 100, 255), # 11 左臀
    (80, 100, 255), # 12 右臀
    (80, 100, 255), # 13 左膝
    (80, 100, 255), # 14 右膝
    (80, 100, 255), # 15 左踝
    (80, 100, 255), # 16 右踝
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


def head_bbox_from_person(kps, scores, min_vis=0.3):
    """
    由 COCO 關鍵點計算頭部 bbox。
    使用點：鼻(0)、眼(1,2)、耳(3,4)、肩(5,6)
    """
    HEAD_IDX = [0, 1, 2, 3, 4, 5, 6]
    pts = [(kps[i], scores[i]) for i in HEAD_IDX if scores[i] >= min_vis]
    if len(pts) < 2:
        return None
    xs = [p[0][0] for p in pts]
    ys = [p[0][1] for p in pts]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def shoulder_span(kps, scores, min_vis=0.3):
    """肩膀寬度（像素），用於判斷人物在畫面中的大小。"""
    l, r = kps[5], kps[6]
    ls, rs = scores[5], scores[6]
    if ls >= min_vis and rs >= min_vis:
        return abs(l[0] - r[0])
    # 只有一側肩膀：用鼻→肩估算
    if ls >= min_vis:
        nose = kps[0]
        if scores[0] >= min_vis:
            return abs(l[0] - nose[0]) * 2
    if rs >= min_vis:
        nose = kps[0]
        if scores[0] >= min_vis:
            return abs(r[0] - nose[0]) * 2
    return 0


def pick_best_person(keypoints, scores, img_w):
    """
    選主角：肩膀最寬（距鏡頭最近）優先；
    同樣大小時偏好靠近水平中心的人。
    """
    if len(keypoints) == 0:
        return None, -1

    cx_img = img_w / 2

    def rank(i):
        kps, sc = keypoints[i], scores[i]
        span = shoulder_span(kps, sc)
        nose_x = kps[0][0] if sc[0] >= 0.3 else img_w / 2
        dist_center = abs(nose_x - cx_img)
        # 主要：span 越大越好（負號轉為最小化）
        # 次要：dist_center 越小越好
        return (-span, dist_center)

    idx = min(range(len(keypoints)), key=rank)
    return keypoints[idx], idx


def draw_debug(img_bgr, keypoints, scores, selected_idx, crop_box):
    out = img_bgr.copy()

    for p_idx, (kps, sc) in enumerate(zip(keypoints, scores)):
        is_sel = (p_idx == selected_idx)
        alpha  = 1.0 if is_sel else 0.4
        thick  = 2   if is_sel else 1
        r_kp   = 6   if is_sel else 3

        # 骨架連線
        for i, j in SKELETON_EDGES:
            if sc[i] >= 0.3 and sc[j] >= 0.3:
                p1 = tuple(kps[i].astype(int))
                p2 = tuple(kps[j].astype(int))
                color = (0, 220, 0) if is_sel else (80, 80, 80)
                cv2.line(out, p1, p2, color, thick, cv2.LINE_AA)

        # 關鍵點圓點
        for k_idx in range(len(kps)):
            if sc[k_idx] >= 0.3:
                pt = tuple(kps[k_idx].astype(int))
                c = KP_COLORS[k_idx] if is_sel else (60, 60, 60)
                cv2.circle(out, pt, r_kp, c, -1, cv2.LINE_AA)

        # 人物編號標籤
        nose = kps[0]
        if sc[0] >= 0.3:
            label = f"P{p_idx}" + (" ★" if is_sel else "")
            cv2.putText(out, label,
                        (int(nose[0]) + 8, int(nose[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2 if is_sel else 0.8,
                        (0, 255, 255) if is_sel else (120, 120, 120),
                        2 if is_sel else 1, cv2.LINE_AA)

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


def process_image(body, img_path, out_dir, debug_dir, min_vis=0.3):
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"  [WARN] 無法讀取: {img_path}")
        return False

    img_h, img_w = img_bgr.shape[:2]

    keypoints, scores = body(img_bgr)   # shape: (N, 17, 2), (N, 17)

    best_kps, sel_idx = pick_best_person(keypoints, scores, img_w)
    crop_box = None
    source = "none"

    if best_kps is not None:
        hbox = head_bbox_from_person(best_kps, scores[sel_idx], min_vis)
        if hbox:
            span = shoulder_span(best_kps, scores[sel_idx])
            nose = best_kps[0]
            crop_box = expand_bbox(*hbox, img_w, img_h)
            source = (f"RTMO ({len(keypoints)} 人, "
                      f"P{sel_idx} nose=({nose[0]:.0f},{nose[1]:.0f}) "
                      f"span={span:.0f}px)")

    debug_img = draw_debug(img_bgr, keypoints, scores, sel_idx, crop_box)
    cv2.imwrite(str(debug_dir / f"{img_path.stem}_debug{img_path.suffix}"), debug_img)

    if crop_box is None:
        print(f"  [MISS] {img_path.name}  ({len(keypoints)} 人偵測)")
        return False

    cx1, cy1, cx2, cy2 = crop_box
    cv2.imwrite(str(out_dir / f"{img_path.stem}_head{img_path.suffix}"),
                img_bgr[cy1:cy2, cx1:cx2])
    print(f"  [OK]   {img_path.name}  {cx2-cx1}x{cy2-cy1}  {source}")
    return True


def main():
    parser = argparse.ArgumentParser(description="RTMO 多人 Pose 頭部裁切")
    parser.add_argument("input", help="輸入圖片或資料夾路徑")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--debug-dir", default=None)
    parser.add_argument("--mode", default="balanced",
                        choices=["lightweight", "balanced", "performance"],
                        help="RTMO 模型大小（預設 balanced=rtmo-m）")
    parser.add_argument("--min-vis", type=float, default=0.3,
                        help="關鍵點最低可見度閾值（預設 0.3）")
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

    out_dir   = Path(args.output)    if args.output    else base_dir.parent / f"{base_dir.name}_rtmpose"
    debug_dir = Path(args.debug_dir) if args.debug_dir else out_dir / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    print("載入 RTMO 多人 Pose 模型...")
    from rtmlib import Body
    body = Body(pose="rtmo", mode=args.mode,
                backend="onnxruntime", device="cpu")
    print(f"模型就緒  mode={args.mode}\n")

    print(f"共 {len(images)} 張圖片")
    print(f"裁切: {out_dir}")
    print(f"Debug: {debug_dir}\n")

    ok = sum(process_image(body, p, out_dir, debug_dir, args.min_vis)
             for p in images)
    print(f"\n完成: {ok}/{len(images)} 張頭部裁切成功")


if __name__ == "__main__":
    main()
