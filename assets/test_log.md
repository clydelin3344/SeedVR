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

### 方案 B：減少 overlap（✅ 實測有效）

**測試結論（2026-12-11）**：overlap=32 實測穩定加速 **~17%**（900s → ~750s/張）。

| overlap | tiles/張 | 預估節省 | 實測穩定速度 | 狀態 |
|---------|---------|---------|------------|------|
| 64（現行）| 432 | — | ~900s/張 | ✅ 基準 |
| **32** | **336** | **~22%** | **~750s/張（實測）** | ✅ 採用 |
| 16 | 300 | ~31% | 未測 | ⚠️ 明顯縫風險 |

**批次測試資料（5 張，2026-12-11）：**

| 張次 | 時間 | 說明 |
|------|------|------|
| 3.jpg（第 1 張）| 926s | JIT warmup（已快取，比首批快 3.4×） |
| 10.jpg（第 2 張）| 914s | 仍在暖機 |
| 15.jpg（第 3 張）| 1624s | WDDM paging stall（異常峰值） |
| 20.jpg（第 4 張）| 761s | 穩定 |
| 25.jpg（第 5 張）| 740s | 穩定 |

預估/實測差異（22% vs 17%）：每張有固定 overhead（圖片讀寫、blending）不隨 tile 數縮放。

**品質確認（2026-12-14）**：overlap=32 與 64 輸出圖視覺比對無差異，縫合不可見，可正式採用。

---

### 方案 C：torch.compile（❌ Windows + WSL 均不可用）

**Windows 測試**（三種 backend 全部失敗）：

| Backend | 結果 | 原因 |
|---------|------|------|
| `inductor`（預設）| ❌ crash | 需要 Triton，Linux only |
| `cudagraphs` | ❌ crash | PyTorch bug（`_schema` AttributeError） |
| `aot_eager` | ❌ 極慢 | 每 tile 重新追蹤 3.4B 參數，40 分鐘未完成 |

**WSL2 測試（2026-12-11）**：inductor 仍然失敗。

根本原因是**模型架構不相容**，而非 OS 問題：
- `models/dit_v2/rope.py`：`self.rope` 被 TorchDynamo 誤判為 `int`，丟出 `InternalTorchDynamoError`
- `models/dit_v2/na.py`：`unflatten`、`repeat_concat` 中有動態形狀操作，造成多次 graph break
- `common/cache.py`：Python 層級的 closure cache 無法被靜態追蹤

**結論：torch.compile 對 SeedVR2 DiT 架構根本不相容，不論 OS。**

---

### 方案 D：安裝 flash_attn（WSL2 路線）

**測試結論（2026-12-11）**：WSL2 + flash_attn + tile_size=512 實測比 Windows tile_size=256 **慢 2.3×**，不採用。

| 對比 | tiles | 每 tile | 總時間（tiles） |
|------|-------|---------|----------------|
| Windows tile_size=256（現行）| 432 | ~2.1s | **~15 min** |
| WSL tile_size=512 + flash_attn | 88 | ~24s | **~35 min** |

**失敗原因分析：**
- flash_attn 確實加速了 DiT Attention（每 tile DiT 推理 ~0.8s，與 256px 相近）
- 但 **VAE encode/decode 才是 512px 的瓶頸**（~23s/tile），處理面積是 256px 的 4×
- flash_attn 不影響 VAE，所以 tile 數減少（432→88）遠不足以抵消 VAE 的開銷增加

**WSL 環境已建立：**
```
Ubuntu 24.04 / Python 3.12 / torch 2.5.1+cu121
flash_attn 2.8.3 / venv: ~/seedvr_venv
啟動: wsl -d Ubuntu -- bash -c 'cd /mnt/y/code/SeedVR && ~/seedvr_venv/bin/python tiled_upscale.py ...'
```

---

## 方案 E：partial_upscale（頭部 AI + 其餘 bicubic）

**測試結論（2026-12-14）**：針對有人物頭部的照片，只對頭部範圍跑 SeedVR2，其餘區域雙三次插值，**70 張合計比全圖 AI 快 ~8.9×**。

### 實測數據

| 類型 | 張數 | 合計時間 | 平均每張 |
|------|------|---------|---------|
| 有 CROP（頭部 AI + 其餘 bicubic） | 51 張 | 1h 56m 32s（6,992s） | **137s（2.3 分）** |
| 無 CROP（純 bicubic） | 19 張 | 117s | 6.2s |
| **70 張合計** | **70 張** | **7,109s（1h 58m）** | **102s** |

### vs 其他方案比較

| 方案 | 70 張總時間 | vs 原始 |
|------|-----------|---------|
| 原始全圖 AI（overlap=64） | ~63,000s（17.5h） | 1× |
| 方案 B：overlap=32 | ~52,500s（14.6h） | 1.2× |
| **方案 E：partial_upscale** | **7,109s（1.98h）** | **8.9×** |

### AI Tiles 節省情況

- 平均 AI tiles：44 / 432（節省 **90%**）
- AI tiles 範圍：12–80（依人物大小而異）
- 平均每 AI tile：2.88s（較全圖跑時的 2.1s 稍慢，因 WDDM 冷啟動分散在各張之間）
- Bicubic 底圖：~970ms / 張（可忽略）

### 輸出目錄

- `assets/jpg_partial_out/`：51 張（頭部 AI + 其餘 bicubic）
- `assets/jpg_bicubic_out/`：19 張（純 bicubic）

---

## 建議執行順序（更新後）

```
❌ 方案 A (tile_size=384)        → 實測比 256 慢 67%，不採用
✅ 方案 B：overlap=32            → tiles 432→336，實測穩定快 17%（~900s → ~750s），品質確認 OK
❌ 方案 C：torch.compile         → Windows + WSL 均失敗，模型架構不相容（見下方說明）
❌ 方案 D：WSL + flash_attn 512px → 實測慢 2.3×，VAE 是瓶頸，不採用
✅ 方案 E：partial_upscale       → 頭部 AI + 其餘 bicubic，70 張實測 1.98h，快 8.9×（最推薦）
```
