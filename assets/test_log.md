# SeedVR2 批次放大測試紀錄

## 環境

| 項目 | 規格 |
|------|------|
| GPU | NVIDIA GeForce RTX 3080 (11 GB VRAM) |
| 模型 | SeedVR2-3B (fp32 → bfloat16，~6.8 GB) |
| 作業系統 | Windows 10 (WDDM 驅動) |
| Python | 3.10 venv |
| 腳本 | `batch_upscale.py` / `tiled_upscale.py` |

---

## 第一次批次測試結果（2026-12-07）

### 測試資料

- 輸入目錄：`assets/jpg`（70 張，解析度均為 3496×4656，約 16 MP）
- 輸出目錄：`assets/jpg_upscaled`（放大 2x → 6992×9312，約 65 MP）
- 參數：`tile_size=256`、`overlap=64`、`scale=2`、`1-step diffusion`

### 整體時間

| 項目 | 數值 |
|------|------|
| 模型載入 | 28.1s（一次性） |
| **總處理時間** | **1 天 7 小時 22 分（~31.4 小時）** |
| 平均每張 | 1613.5s（約 26.9 分） |
| 最慢一張 | 1.jpg — 3165s（52.7 分）← CUDA 冷啟動 |
| 最快一張 | 56.jpg — 884s（14.7 分） |
| 每張 tile 數 | 18×24 = **432 tiles** |

### 速度三階段分析

| 階段 | 張次 | 每張耗時 | 原因 |
|------|------|---------|------|
| 冷啟動 | 第 1 張 | ~3165s（52.7 min） | CUDA JIT 編譯所有 kernel（首次執行） |
| 暖機中 | 第 2–38 張 | 1700–2800s（28–47 min） | Windows WDDM 記憶體分頁逐漸穩定 |
| 穩定 | 第 39–70 張 | **880–1000s（14.7–16.7 min）** | 完全暖機，最佳速度 |

> 第 39 張（41.jpg）是明顯轉折點，速度從 ~1836s 驟降至 1136s，之後持續穩定在 ~900–1000s。

### VRAM 使用情況

| 狀態 | 用量 |
|------|------|
| 模型載入後（基準） | 7.4 GB |
| 推理過程峰值 | ~15.8 GB（邏輯分配） |
| 實際物理 VRAM | ~9.7 GB（剩餘由 Windows paging 至 RAM） |

---

## 未來批次暖機預測

| 次數 | 第 1 張 | 穩定後 | 備註 |
|------|--------|-------|------|
| 第一次（已完成）| ~3165s | ~900s | CUDA JIT 從零編譯 |
| **之後每次重跑** | **~1500s** | **~900s** | JIT 快取已存磁碟，warmup 更短 |
| 穩定張數 | 約第 10–15 張後達最佳速度 | — | 比第一次（第 39 張）快很多 |

> CUDA kernel 快取位置：`C:\Users\moonshine\AppData\Local\torch\...`

---

## 加速方案選項

### 方案 A：增大 tile_size（最有效，立即可試）

減少 tile 數量是最直接的加速手段。找到 VRAM 能承受的最大 tile_size：

| tile_size | DiT tokens | tiles/張 | 穩定每 tile | 穩定每張圖 | VRAM | 狀態 |
|-----------|-----------|----------|------------|-----------|------|------|
| 256（現行）| 1,024 | 432 | ~2.1s | **~900s（15 min）** | 15.8 GB | ✅ 穩定，速度最快 |
| 384 | 2,304 | 165 | ~9.1s | ~1500s（25 min）| 15.8 GB | ✅ 穩定，但比 256 慢 67% |
| 512 | 4,096 | 88 | — | — | — | ❌ VRAM paging stall |

**測試結論（2026-12-10）**：tile_size=384 實測比 256 慢 ~67%。  
原因：per-tile 時間從 2.1s 暴增到 9.1s（4.4×），因為 DiT Attention 計算量 O(n²) 增加 5.3×，VAE decode 面積增加 2.25×；而 tile 數量只減少 2.6×（432→165），遠不足以抵消。  
**tile_size=256 是此 GPU（RTX 3080）的最佳選擇。**

首次 JIT 開銷：384 只需額外 ~165s（大部分 kernel 已從 tile_size=256 快取），遠少於第一次 tile_size=256 的 ~2265s。

---

### 方案 B：減少 overlap（立即可用，輕微品質取捨）

| overlap | tiles/張 | 節省 | 風險 |
|---------|---------|------|------|
| 64（現行）| 432 | — | 無 |
| 32 | 336 | **~22%** | 高頻紋理邊界可能有微縫 |
| 16 | 300 | **~31%** | 明顯縫的風險較高 |

可與方案 A 疊加使用。

---

### 方案 C：torch.compile（中等難度，+15~30%）

在 `load_runner()` 末尾加兩行：

```python
runner.dit = torch.compile(runner.dit, mode="reduce-overhead")
runner.vae = torch.compile(runner.vae, mode="reduce-overhead")
```

- 第一張圖第一個 tile 多花一次重編譯時間
- 之後每個 tile 推理速度提升 15–30%
- 與方案 A/B 可疊加

---

### 方案 D：安裝 flash_attn（最難，潛在最大效益）

現在使用 PyTorch SDPA fallback，記憶體效率較低。裝上 flash_attn 後：
- VRAM 峰值大幅降低 → 512px tiles 可行
- tiles 從 432 降到 88 → **約 5× 加速**

**路線 1：Windows 社群編譯 wheel**
```bash
pip install flash_attn --find-links https://github.com/bdashore3/flash-attention/releases
# 需確認對應 CUDA 12.6 + Python 3.10 版本
```

**路線 2：WSL2（最穩定）**
- 在 WSL2 Ubuntu 環境重建專案
- Linux 有官方 wheel：`pip install flash_attn`
- 可直接使用 512px tiles

---

## 建議執行順序（更新後）

```
❌ 方案 A (tile_size=384) → 實測比 256 慢 67%，不採用
✅ 方案 B：overlap=32    → 在 tile_size=256 基礎上，tiles 432→336，節省 ~22%（900s → ~700s）
✅ 方案 C：torch.compile → 再疊加 15–30%（~700s → ~490-595s）
🔑 方案 D：flash_attn   → VRAM 大降，可能讓 tile_size=512 可行（88 tiles × faster/tile）
```
