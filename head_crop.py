#!/usr/bin/env python3
"""
head_crop.py - MediaPipe 頭部偵測與裁切工具

偵測優先順序：
  1. FaceMesh（468點網格）→ bbox 由 landmark 計算，debug 圖顯示三角網格
  2. FaceDetection（側臉/遮蔽/FaceMesh 失敗時）→ bbox 直接由偵測框，debug 圖顯示 bbox + 6 關鍵點
  3. Pose 頭部 landmark 推算（FaceDetection 也失敗時）

Pose 骨架只用於：
  a. 多張臉時的選臉錨點（選離鼻子最近的臉）
  b. 骨架 fallback bbox
  c. debug 圖中顯示骨架

用法:
    python head_crop.py <圖片或資料夾>
    python head_crop.py assets/jpg --conf 0.4
    python head_crop.py photo.jpg -o my_crops --debug-dir my_debug
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ───────────────────── JSON 重建用 Wrapper ──────────────────────
# 這些輕量 class 讓 JSON 資料可以直接餵進 draw_debug()，
# 不需要重跑任何 MediaPipe 模型。

class _Lm:
    """相容 mp_drawing 的 landmark wrapper（.x .y .z .visibility）。"""
    __slots__ = ('x', 'y', 'z', 'visibility', 'presence')
    def __init__(self, x, y, z=0.0, visibility=1.0):
        self.x = x; self.y = y; self.z = z
        self.visibility = visibility; self.presence = visibility
    def HasField(self, name):
        return True

class _LmList:
    """相容 mp_drawing 的 landmark list wrapper（.landmark）。"""
    __slots__ = ('landmark',)
    def __init__(self, lms): self.landmark = lms

class _PoseResults:
    __slots__ = ('pose_landmarks',)
    def __init__(self, lm_list): self.pose_landmarks = lm_list

class _BB:
    """FaceDetection bounding box wrapper。"""
    __slots__ = ('xmin', 'ymin', 'width', 'height')
    def __init__(self, xmin, ymin, w, h):
        self.xmin = xmin; self.ymin = ymin; self.width = w; self.height = h

class _KP:
    """FaceDetection keypoint wrapper。"""
    __slots__ = ('x', 'y')
    def __init__(self, x, y): self.x = x; self.y = y

class _LD:
    __slots__ = ('relative_bounding_box', 'relative_keypoints')
    def __init__(self, bb, kps):
        self.relative_bounding_box = bb; self.relative_keypoints = kps

class _Det:
    __slots__ = ('location_data', 'score')
    def __init__(self, d):
        self.location_data = _LD(_BB(*d["bbox"]), [_KP(*kp) for kp in d["keypoints"]])
        self.score = [d["score"]]

class _FaceDetProxy:
    """將 JSON 的 face_detection 包裝成 draw_debug 能接受的形式。"""
    __slots__ = ('detections',)
    def __init__(self, json_faces): self.detections = [_Det(f) for f in json_faces]


# ───────────────────── JSON 序列化 / 重建 ──────────────────────

def _r(v, n=6):
    """四捨五入 n 位小數，減少 JSON 檔案大小。"""
    return round(float(v), n)


def build_json(img_path, img_w, img_h, source, coverage, anchor_pt, crop_box,
               pose_results, mesh_all_faces, mesh_sel_idx,
               face_det_results, face_det_sel_box):
    """將本次偵測所有資料序列化為 dict（可直接 json.dump）。"""
    data = {
        "version": "1.1",
        "image": {
            "original_path": str(img_path),
            "width": img_w,
            "height": img_h,
        },
        "detection_source": source,
        "pose_coverage": _r(coverage, 4),
        "anchor": [_r(anchor_pt[0]), _r(anchor_pt[1])] if anchor_pt else None,
        "crop": list(crop_box) if crop_box else None,
        "pose_landmarks": None,
        "face_mesh": None,
        "face_detection": None,
    }

    # Pose landmarks（33 個，每個 [x, y, z, visibility]）
    if pose_results and pose_results.pose_landmarks:
        data["pose_landmarks"] = [
            [_r(lm.x), _r(lm.y), _r(lm.z), _r(lm.visibility)]
            for lm in pose_results.pose_landmarks.landmark
        ]

    # FaceMesh（每張臉 468 個 landmark，[x, y, z]）
    if mesh_all_faces:
        data["face_mesh"] = {
            "selected_index": int(mesh_sel_idx) if mesh_sel_idx is not None else -1,
            "faces": [
                [[_r(lm.x), _r(lm.y), _r(lm.z)] for lm in fl.landmark]
                for fl in mesh_all_faces
            ],
        }

    # FaceDetection（每張臉含 bbox, score, 6 keypoints, selected 旗標）
    if face_det_results and face_det_results.detections:
        faces_out = []
        for det in face_det_results.detections:
            bb = det.location_data.relative_bounding_box
            fx1 = max(0, int(bb.xmin * img_w))
            fy1 = max(0, int(bb.ymin * img_h))
            is_sel = (face_det_sel_box is not None and
                      abs(fx1 - face_det_sel_box[0]) <= 3 and
                      abs(fy1 - face_det_sel_box[1]) <= 3)
            faces_out.append({
                "bbox": [_r(bb.xmin), _r(bb.ymin), _r(bb.width), _r(bb.height)],
                "score": _r(det.score[0], 4),
                "keypoints": [[_r(kp.x), _r(kp.y)]
                              for kp in det.location_data.relative_keypoints],
                "selected": is_sel,
            })
        data["face_detection"] = {"faces": faces_out}

    return data


def reconstruct_debug(img_bgr, json_data):
    """
    原圖 + JSON → 重建 debug 圖，完全不需要重跑 MediaPipe 模型。
    視覺結果與原始 draw_debug() 一致（使用相同的 Wrapper + 相同的繪製函式）。
    """
    img_h, img_w = img_bgr.shape[:2]

    # 重建 Pose
    pose_obj = None
    if json_data.get("pose_landmarks"):
        pose_obj = _PoseResults(_LmList([_Lm(*d) for d in json_data["pose_landmarks"]]))

    # 重建 FaceMesh
    mesh_all, mesh_sel_idx = None, -1
    if json_data.get("face_mesh"):
        fd = json_data["face_mesh"]
        mesh_all = [_LmList([_Lm(*lm) for lm in face]) for face in fd["faces"]]
        mesh_sel_idx = fd["selected_index"]

    # 重建 FaceDetection
    face_det_proxy, face_det_sel_box = None, None
    fd_json = json_data.get("face_detection")
    if fd_json and not mesh_all:
        face_det_proxy = _FaceDetProxy(fd_json["faces"])
        for face in fd_json["faces"]:
            if face.get("selected"):
                bb = face["bbox"]
                face_det_sel_box = (
                    max(0, int(bb[0] * img_w)),
                    max(0, int(bb[1] * img_h)),
                    min(img_w, int((bb[0] + bb[2]) * img_w)),
                    min(img_h, int((bb[1] + bb[3]) * img_h)),
                )
                break

    anchor = tuple(json_data["anchor"]) if json_data.get("anchor") else None
    crop_box = tuple(json_data["crop"]) if json_data.get("crop") else None

    return draw_debug(
        img_bgr, pose_obj, crop_box, anchor_pt=anchor,
        mesh_all_faces=mesh_all, mesh_selected_idx=mesh_sel_idx,
        face_det_results=face_det_proxy, face_det_selected_box=face_det_sel_box,
    )


# ───────────────────── 裁切展開比例（相對於原始臉部 bbox）──────────────────────
EXPAND_TOP    = 0.60   # 向上（頭髮）
EXPAND_BOTTOM = 0.30   # 向下（下巴/頸）
EXPAND_SIDE   = 0.22   # 左右（以臉部中心對稱展開）


# ───────────────────── 幾何工具 ──────────────────────

def expand_bbox(x1, y1, x2, y2, img_w, img_h,
                top=EXPAND_TOP, bottom=EXPAND_BOTTOM, side=EXPAND_SIDE):
    """以臉部中心為基準對稱展開，涵蓋完整頭部。"""
    bw, bh = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    return (
        max(0, int(cx - bw / 2 - side * bw)),
        max(0, int(y1 - top * bh)),
        min(img_w, int(cx + bw / 2 + side * bw)),
        min(img_h, int(y2 + bottom * bh)),
    )


def face_bbox_from_mesh(face_landmarks, img_w, img_h):
    """從 FaceMesh 468 個 landmark 推算臉部 bbox。"""
    xs = [lm.x * img_w for lm in face_landmarks.landmark]
    ys = [lm.y * img_h for lm in face_landmarks.landmark]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def face_center_from_mesh(face_landmarks, img_w, img_h):
    """FaceMesh 臉部中心（全部 landmark 平均）。"""
    xs = [lm.x * img_w for lm in face_landmarks.landmark]
    ys = [lm.y * img_h for lm in face_landmarks.landmark]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def face_area_from_mesh(face_landmarks):
    """FaceMesh 臉部 bbox 面積（normalized，用於排序）。"""
    xs = [lm.x for lm in face_landmarks.landmark]
    ys = [lm.y for lm in face_landmarks.landmark]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


# ───────────────────── Pose 工具 ──────────────────────

def pose_body_coverage(pose_results, img_w, img_h, min_vis=0.3):
    """骨架 bbox 佔畫面比例，低於門檻視為背景人。"""
    if not pose_results or not pose_results.pose_landmarks:
        return 0.0
    lm = pose_results.pose_landmarks.landmark
    pts = [(l.x * img_w, l.y * img_h) for l in lm if l.visibility >= min_vis]
    if len(pts) < 4:
        return 0.0
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return (max(xs) - min(xs)) * (max(ys) - min(ys)) / (img_w * img_h)


def pose_head_anchor(pose_results, img_w, img_h, min_vis=0.3):
    """
    從 Pose 推算頭部位置作為選臉錨點。
    優先鼻子(0) → 眼/耳/嘴(1-10) → 肩膀中點向上推估。
    """
    if not pose_results or not pose_results.pose_landmarks:
        return None
    lm = pose_results.pose_landmarks.landmark

    if lm[0].visibility > min_vis:
        return lm[0].x * img_w, lm[0].y * img_h

    head_pts = [(lm[i].x * img_w, lm[i].y * img_h)
                for i in range(1, 11) if lm[i].visibility > min_vis]
    if head_pts:
        return (sum(p[0] for p in head_pts) / len(head_pts),
                sum(p[1] for p in head_pts) / len(head_pts))

    l, r = lm[11], lm[12]
    if l.visibility > min_vis and r.visibility > min_vis:
        cx = (l.x + r.x) / 2 * img_w
        cy = (l.y + r.y) / 2 * img_h
        return cx, cy - abs(l.x - r.x) * img_w * 1.2
    elif l.visibility > min_vis:
        return l.x * img_w, l.y * img_h - img_h * 0.1
    elif r.visibility > min_vis:
        return r.x * img_w, r.y * img_h - img_h * 0.1
    return None


def head_bbox_from_pose(landmarks, img_w, img_h, min_vis=0.3):
    """Pose landmarks 0–10 推算頭部 bbox（FaceDetection 也失敗時的最終備援）。"""
    xs = [lm.x * img_w for i, lm in enumerate(landmarks) if i < 11 and lm.visibility >= min_vis]
    ys = [lm.y * img_h for i, lm in enumerate(landmarks) if i < 11 and lm.visibility >= min_vis]
    if not xs:
        return None
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


# ───────────────────── 選臉邏輯 ──────────────────────

def pick_best_mesh_face(multi_face_landmarks, anchor, img_w, img_h):
    """多張 FaceMesh 臉時，選離錨點最近的；無錨點選面積最大的。"""
    if not multi_face_landmarks:
        return None, -1
    if len(multi_face_landmarks) == 1:
        return multi_face_landmarks[0], 0

    if anchor is not None:
        ax, ay = anchor
        def dist(fl):
            cx, cy = face_center_from_mesh(fl, img_w, img_h)
            return (cx - ax) ** 2 + (cy - ay) ** 2
        idx = min(range(len(multi_face_landmarks)),
                  key=lambda i: dist(multi_face_landmarks[i]))
    else:
        idx = max(range(len(multi_face_landmarks)),
                  key=lambda i: face_area_from_mesh(multi_face_landmarks[i]))
    return multi_face_landmarks[idx], idx


def pick_best_face_detection(face_results, anchor, img_w, img_h):
    """多張 FaceDetection 臉時，選離錨點最近的；無錨點選面積最大的。"""
    if not face_results or not face_results.detections:
        return None, None
    dets = face_results.detections

    if anchor is not None:
        ax, ay = anchor
        def dist(det):
            bb = det.location_data.relative_bounding_box
            cx = (bb.xmin + bb.width / 2) * img_w
            cy = (bb.ymin + bb.height / 2) * img_h
            return (cx - ax) ** 2 + (cy - ay) ** 2
        best = min(dets, key=dist)
    else:
        best = max(dets, key=lambda d: d.location_data.relative_bounding_box.width *
                                       d.location_data.relative_bounding_box.height)

    bb = best.location_data.relative_bounding_box
    return best, (
        max(0, int(bb.xmin * img_w)),
        max(0, int(bb.ymin * img_h)),
        min(img_w, int((bb.xmin + bb.width) * img_w)),
        min(img_h, int((bb.ymin + bb.height) * img_h)),
    )


# ───────────────────── Debug 圖 ──────────────────────

def draw_debug(img_bgr, pose_results, crop_box, anchor_pt=None,
               mesh_all_faces=None, mesh_selected_idx=-1,
               face_det_results=None, face_det_selected_box=None):
    """
    疊加層（由下到上）：
      1. Pose 骨架（彩色，全圖單人偵測）
      2a. FaceMesh 網格（FaceMesh 模式：選中者彩色網格，其餘灰色）
      2b. FaceDetection bbox + 6 關鍵點（FaceDetection fallback 模式）
      3. Pose 錨點（黃色十字）
      4. HEAD CROP 裁切框（綠色）
    """
    out = img_bgr.copy()
    h, w = out.shape[:2]

    # 1) Pose 骨架
    if pose_results and pose_results.pose_landmarks:
        mp_drawing.draw_landmarks(
            out, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
        )

    # 2a) FaceMesh 模式
    if mesh_all_faces:
        for i, fl in enumerate(mesh_all_faces):
            selected = (i == mesh_selected_idx)
            if selected:
                tess_spec = mp_drawing_styles.get_default_face_mesh_tesselation_style()
                cont_spec = mp_drawing_styles.get_default_face_mesh_contours_style()
            else:
                tess_spec = mp_drawing.DrawingSpec(color=(70, 70, 70), thickness=1)
                cont_spec = mp_drawing.DrawingSpec(color=(100, 100, 100), thickness=1)

            mp_drawing.draw_landmarks(out, fl, mp_face_mesh.FACEMESH_TESSELATION,
                                      landmark_drawing_spec=None,
                                      connection_drawing_spec=tess_spec)
            mp_drawing.draw_landmarks(out, fl, mp_face_mesh.FACEMESH_CONTOURS,
                                      landmark_drawing_spec=None,
                                      connection_drawing_spec=cont_spec)

            xs = [lm.x * w for lm in fl.landmark]
            ys = [lm.y * h for lm in fl.landmark]
            lx, ly = int(min(xs)), max(int(min(ys)) - 6, 14)
            label_color = (0, 220, 255) if selected else (100, 100, 100)
            cv2.putText(out, f"{'★ ' if selected else ''}FaceMesh {i+1}",
                        (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        label_color, 1, cv2.LINE_AA)

    # 2b) FaceDetection fallback 模式
    elif face_det_results and face_det_results.detections:
        for j, det in enumerate(face_det_results.detections):
            bb = det.location_data.relative_bounding_box
            fx1 = max(0, int(bb.xmin * w))
            fy1 = max(0, int(bb.ymin * h))
            fx2 = min(w, int((bb.xmin + bb.width) * w))
            fy2 = min(h, int((bb.ymin + bb.height) * h))
            sel = (face_det_selected_box is not None and
                   abs(fx1 - face_det_selected_box[0]) <= 3 and
                   abs(fy1 - face_det_selected_box[1]) <= 3)
            color = (255, 220, 0) if sel else (120, 120, 120)
            cv2.rectangle(out, (fx1, fy1), (fx2, fy2), color, 2)
            cv2.putText(out, f"{'★ ' if sel else ''}FaceDet {j+1}  {det.score[0]:.2f}",
                        (fx1, max(fy1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            # 6 個關鍵點
            for kp in det.location_data.relative_keypoints:
                cv2.circle(out, (int(kp.x * w), int(kp.y * h)), 4, color, -1, cv2.LINE_AA)

    # 3) Pose 錨點（黃色十字）
    if anchor_pt:
        cv2.drawMarker(out, (int(anchor_pt[0]), int(anchor_pt[1])),
                       (0, 220, 255), cv2.MARKER_CROSS, 24, 3, cv2.LINE_AA)

    # 4) HEAD CROP 裁切框（綠色）
    if crop_box:
        cx1, cy1, cx2, cy2 = crop_box
        cw, ch = cx2 - cx1, cy2 - cy1
        cv2.rectangle(out, (cx1, cy1), (cx2, cy2), (0, 230, 50), 3)
        label = f"HEAD CROP  {cw} x {ch} px"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        ly = max(cy1 - 10, th + 4)
        cv2.rectangle(out, (cx1, ly - th - 4), (cx1 + tw + 4, ly + 2), (0, 0, 0), -1)
        cv2.putText(out, label, (cx1 + 2, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 50), 2, cv2.LINE_AA)

    return out


# ───────────────────── 主流程 ──────────────────────

def process_image(img_path: Path, out_dir: Path, debug_dir: Path, min_conf: float) -> bool:
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"  [WARN] 無法讀取: {img_path}")
        return False

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_h, img_w = img_bgr.shape[:2]

    # ── Pose（全圖，單人，作為錨點與 fallback）──
    with mp_pose.Pose(static_image_mode=True, model_complexity=2,
                      enable_segmentation=False,
                      min_detection_confidence=min_conf) as pose:
        pose_results = pose.process(img_rgb)

    coverage = pose_body_coverage(pose_results, img_w, img_h)
    anchor = pose_head_anchor(pose_results, img_w, img_h) if coverage >= 0.02 else None
    fallback_ok = coverage >= 0.034

    # ── 優先：FaceMesh ──
    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=4,
                                refine_landmarks=True,
                                min_detection_confidence=min_conf) as fm:
        mesh_results = fm.process(img_rgb)

    crop_box = None
    source = "none"
    mesh_all = mesh_sel_idx = None
    face_det_results = face_det_sel_box = None

    if mesh_results and mesh_results.multi_face_landmarks:
        # FaceMesh 成功
        best_fl, sel_idx = pick_best_mesh_face(
            mesh_results.multi_face_landmarks, anchor, img_w, img_h)
        bbox = face_bbox_from_mesh(best_fl, img_w, img_h)
        crop_box = expand_bbox(*bbox, img_w, img_h)
        n = len(mesh_results.multi_face_landmarks)
        source = f"FaceMesh ({n} 張臉, cov={coverage:.1%})"
        mesh_all = mesh_results.multi_face_landmarks
        mesh_sel_idx = sel_idx

    else:
        # FaceMesh 失敗 → FaceDetection
        with mp_face_detection.FaceDetection(model_selection=1,
                                              min_detection_confidence=min_conf) as fd:
            face_det_results = fd.process(img_rgb)

        best_det, raw_box = pick_best_face_detection(face_det_results, anchor, img_w, img_h)

        if best_det is not None:
            crop_box = expand_bbox(*raw_box, img_w, img_h)
            n = len(face_det_results.detections)
            source = f"FaceDetection ({n} 張臉, cov={coverage:.1%})"
            face_det_sel_box = raw_box

        elif fallback_ok and pose_results and pose_results.pose_landmarks:
            hb = head_bbox_from_pose(pose_results.pose_landmarks.landmark, img_w, img_h)
            if hb:
                crop_box = expand_bbox(*hb, img_w, img_h, top=0.65, bottom=0.35, side=0.40)
                source = f"Pose fallback (cov={coverage:.1%})"

    # ── Debug 圖 + JSON ──
    debug_img = draw_debug(
        img_bgr, pose_results, crop_box, anchor_pt=anchor,
        mesh_all_faces=mesh_all, mesh_selected_idx=mesh_sel_idx,
        face_det_results=face_det_results, face_det_selected_box=face_det_sel_box,
    )
    cv2.imwrite(str(debug_dir / f"{img_path.stem}_debug{img_path.suffix}"), debug_img)

    json_data = build_json(
        img_path, img_w, img_h, source, coverage, anchor, crop_box,
        pose_results, mesh_all, mesh_sel_idx,
        face_det_results, face_det_sel_box,
    )
    json_path = debug_dir / f"{img_path.stem}_data.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    if crop_box is None:
        print(f"  [MISS] {img_path.name}")
        return False

    cx1, cy1, cx2, cy2 = crop_box
    cv2.imwrite(str(out_dir / f"{img_path.stem}_head{img_path.suffix}"),
                img_bgr[cy1:cy2, cx1:cx2])
    print(f"  [OK]   {img_path.name}  {cx2-cx1}x{cy2-cy1}  {source}")
    return True


# ───────────────────── CLI ──────────────────────

def collect_images(input_path: Path):
    if input_path.is_file():
        return ([input_path], input_path.parent) if input_path.suffix.lower() in IMAGE_EXTS \
            else ([], input_path.parent)
    if input_path.is_dir():
        return sorted(p for p in input_path.iterdir()
                      if p.suffix.lower() in IMAGE_EXTS), input_path
    return [], input_path


def replay_from_json(json_path: Path, out_path: Path | None = None):
    """
    讀取 JSON + 原始圖片 → 重建 debug 圖，完全不跑 MediaPipe。
    out_path 預設存在 JSON 同目錄，檔名改為 {stem}_replay_debug.jpg。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    img_path = Path(data["image"]["original_path"])
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"[ERROR] 找不到原始圖片: {img_path}")
        sys.exit(1)

    debug_img = reconstruct_debug(img_bgr, data)

    if out_path is None:
        out_path = json_path.parent / f"{json_path.stem.replace('_data', '')}_replay_debug.jpg"
    cv2.imwrite(str(out_path), debug_img)
    print(f"[Replay] 儲存: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="MediaPipe 頭部偵測與裁切（FaceMesh 優先）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", nargs="?", default=None,
                        help="輸入圖片或資料夾路徑（使用 --replay 時可省略）")
    parser.add_argument("-o", "--output", default=None,
                        help="裁切輸出資料夾（預設: <input>_head_crops）")
    parser.add_argument("--debug-dir", default=None,
                        help="debug 圖輸出資料夾（預設: <output>/debug）")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="MediaPipe 最低偵測信心值 0~1（預設: 0.5）")
    parser.add_argument("--replay", metavar="JSON", default=None,
                        help="從 _data.json 重建 debug 圖，不跑 MediaPipe")
    parser.add_argument("--replay-out", metavar="PATH", default=None,
                        help="--replay 輸出路徑（預設: JSON 同目錄 _replay_debug.jpg）")
    args = parser.parse_args()

    # ── Replay 模式 ──
    if args.replay:
        replay_from_json(Path(args.replay),
                         Path(args.replay_out) if args.replay_out else None)
        return

    # ── 一般偵測模式 ──
    if not args.input:
        parser.error("請提供 input 路徑，或使用 --replay <json>")

    input_path = Path(args.input)
    result = collect_images(input_path)
    if isinstance(result[0], list):
        images, base_dir = result
    else:
        images, base_dir = list(result[0]), result[1]

    if not images:
        print(f"錯誤: 在 {input_path} 找不到圖片")
        sys.exit(1)

    out_dir = Path(args.output) if args.output else base_dir.parent / f"{base_dir.name}_head_crops"
    debug_dir = Path(args.debug_dir) if args.debug_dir else out_dir / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    print(f"共 {len(images)} 張圖片 | 信心值: {args.conf}")
    print(f"裁切: {out_dir}")
    print(f"Debug: {debug_dir}\n")

    ok = sum(process_image(p, out_dir, debug_dir, args.conf) for p in images)
    print(f"\n完成: {ok}/{len(images)} 張頭部裁切成功")


if __name__ == "__main__":
    main()
