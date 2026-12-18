# Assets 資料夾說明

> 新增產出資料夾時，請在對應分類下補上一列說明。

---

## 原始素材

| 資料夾 | 檔案數 | 大小 | 說明 |
|--------|--------|------|------|
| `jpg/` | 70 | 173 MB | 原始輸入人像照片（3496×4656 px JPEG） |
| `Model/` | 3 | 15 MB | 3D 人體參考模型（.obj / .mtl / .jpg） |

---

## 頭部裁切

| 資料夾 | 檔案數 | 大小 | 說明 |
|--------|--------|------|------|
| `jpg_head_crops/` | 51 裁切 + 72 debug | 249 MB | MediaPipe 頭部裁切（FaceMesh → FaceDetection → Pose fallback）；`debug/` 內有骨架疊圖與 `_data.json` |
| `jpg_insightface/` | 42 裁切 + debug | — | InsightFace buffalo_l 頭部裁切（det_size=1280）；側臉偵測比 MediaPipe 強，但無 Pose fallback，成功率 42/70 |
| `jpg_yolo/` | 39 裁切 + debug | — | YOLOv8-Face（arnabdhar/YOLOv8-Face-Detection，imgsz=1280, conf=0.4）；成功率 39/70；三模型完整對比見 `face_detection_comparison.md` |

---

## 放大輸出

| 資料夾 | 檔案數 | 大小 | 說明 |
|--------|--------|------|------|
| `jpg_upscaled/` | 73 | 5.4 GB | SeedVR 主要 2× 放大結果（6992×9312 PNG） |
| `jpg_bicubic_out/` | 19 | 706 MB | Bicubic 插值 2× 放大（6992×9312 PNG），作為畫質對照基準 |
| `jpg_partial_out/` | 103 + debug | 2.4 GB | 分塊放大中間輸出（tile 處理過程），`debug/` 有接縫疊圖 |

---

## Tile 參數測試

| 資料夾 | 檔案數 | 大小 | 說明 |
|--------|--------|------|------|
| `jpg_overlap32_test/` | 5 | 13 MB | overlap=32 測試用原圖樣本（從 `jpg/` 挑選的子集） |
| `jpg_overlap32_out/` | 6 | 393 MB | overlap=32 分塊放大輸出（6992×9312 PNG） |
| `compare/tile256_overlap32/` | 1 | 81 MB | tile=256 overlap=32 全圖放大對照（單張 PNG） |
| `compare/tile256_overlap64/` | 1 | 79 MB | tile=256 overlap=64 全圖放大對照 |
| `compare/tile384_overlap64/` | 1 | 80 MB | tile=384 overlap=64 全圖放大對照 |
| `seam_debug/` | 13 | 4.4 MB | tile 接縫位置 debug 裁圖（x=448，y 每隔 896px 一張） |

---

## 備份

| 資料夾 | 檔案數 | 大小 | 說明 |
|--------|--------|------|------|
| `backup01/jpg_head_crops/` | 52 | 241 MB | 舊版 MediaPipe head_crop 腳本的裁切結果備份 |
| `backup01/jpg_upscaled/` | 73 | 5.4 GB | 舊版 upscale 結果備份 |
| `FBS_01.files/` | 3 | 255 MB | FrameByFrame 專案備份（project.zip） |
