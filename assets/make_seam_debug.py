"""
生成接縫 DEBUG 圖：
1. 全圖縮圖 + 紅色 tile 邊界線 + 藍色 overlap 混合帶
2. 12 張邊界特寫（原始解析度，300×300 px，取格線交叉點附近）
輸出到 assets/seam_debug/
"""
from PIL import Image, ImageDraw, ImageFont
import numpy as np, os, itertools

# ── 參數（需與 batch_upscale 一致）────────────────────────────────────────────
TILE   = 256
OVLP   = 32
SCALE  = 2
# 輸出空間
OUT_TILE = TILE * SCALE          # 512
OUT_STEP = (TILE - OVLP) * SCALE # 448
OUT_OVLP = OVLP * SCALE          # 64

# ── 輸入圖（取 overlap=32 與 overlap=64 各一張做對比）──────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
img32_path = os.path.join(BASE, "jpg_overlap32_out", "25.png")
img64_path = os.path.join(BASE, "jpg_upscaled",      "25.png")
OUT_DIR    = os.path.join(BASE, "seam_debug")
os.makedirs(OUT_DIR, exist_ok=True)

img32 = Image.open(img32_path).convert("RGB")
img64 = Image.open(img64_path).convert("RGB")
W, H  = img32.size   # 6992 x 9312

# ── 計算所有 tile 邊界位置（output 空間）─────────────────────────────────────
def get_boundaries(total, step):
    bounds = []
    pos = step
    while pos < total:
        bounds.append(pos)
        pos += step
    return bounds

x_bounds = get_boundaries(W, OUT_STEP)   # 每 448px
y_bounds = get_boundaries(H, OUT_STEP)

print(f"圖尺寸: {W}×{H}")
print(f"X 邊界: {len(x_bounds)} 條 @ {x_bounds[:5]}…")
print(f"Y 邊界: {len(y_bounds)} 條 @ {y_bounds[:5]}…")

# ── 1. 全圖縮圖 + 格線 ────────────────────────────────────────────────────────
PREVIEW_SCALE = 0.10   # 縮到 10% → ~700×930
pW, pH = int(W * PREVIEW_SCALE), int(H * PREVIEW_SCALE)

def make_grid_preview(img, label):
    prev = img.resize((pW, pH), Image.LANCZOS)
    draw = ImageDraw.Draw(prev, "RGBA")

    # overlap 混合帶（半透明藍）
    band = int(OUT_OVLP * PREVIEW_SCALE)
    for x in x_bounds:
        px = int(x * PREVIEW_SCALE)
        draw.rectangle([px - band, 0, px + band, pH], fill=(0, 120, 255, 60))
    for y in y_bounds:
        py = int(y * PREVIEW_SCALE)
        draw.rectangle([0, py - band, pW, py + band], fill=(0, 120, 255, 60))

    # 邊界線（紅）
    for x in x_bounds:
        px = int(x * PREVIEW_SCALE)
        draw.line([(px, 0), (px, pH)], fill=(255, 0, 0, 220), width=1)
    for y in y_bounds:
        py = int(y * PREVIEW_SCALE)
        draw.line([(0, py), (pW, py)], fill=(255, 0, 0, 220), width=1)

    # 標籤
    draw2 = ImageDraw.Draw(prev)
    draw2.rectangle([0, 0, 220, 22], fill=(0, 0, 0))
    draw2.text((4, 4), label, fill=(255, 255, 0))
    return prev

prev32 = make_grid_preview(img32, f"overlap=32  ({len(x_bounds)+1}×{len(y_bounds)+1} tiles)")
prev64 = make_grid_preview(img64, f"overlap=64  ({len(x_bounds)+1}×{len(y_bounds)+1} tiles)")

# 並排輸出
gap = 20
combined = Image.new("RGB", (pW * 2 + gap, pH), (40, 40, 40))
combined.paste(prev32, (0, 0))
combined.paste(prev64, (pW + gap, 0))
combined.save(os.path.join(OUT_DIR, "overview_grid.png"))
print("OK overview_grid.png")

# ── 2. 邊界特寫（原始解析度，300×300）────────────────────────────────────────
CROP = 150   # 中心往外各 150px → 300×300

# 取格線交叉點（挑分散的 12 個）
pairs = list(itertools.product(x_bounds[::2], y_bounds[::2]))[:12]

for i, (cx, cy) in enumerate(pairs):
    x0, y0 = max(0, cx - CROP), max(0, cy - CROP)
    x1, y1 = min(W, cx + CROP), min(H, cy + CROP)

    crop32 = img32.crop((x0, y0, x1, y1)).copy()
    crop64 = img64.crop((x0, y0, x1, y1)).copy()

    # 在裁圖上畫接縫線
    for c, lbl in [(crop32, "32"), (crop64, "64")]:
        d = ImageDraw.Draw(c)
        # 垂直線
        lx = cx - x0
        d.line([(lx, 0), (lx, c.height)], fill=(255, 0, 0), width=1)
        # 水平線
        ly = cy - y0
        d.line([(0, ly), (c.width, ly)], fill=(255, 0, 0), width=1)
        # overlap 帶標記
        d.rectangle([lx - OUT_OVLP, 0, lx + OUT_OVLP, c.height],
                    outline=(0, 180, 255), width=1)
        d.rectangle([0, ly - OUT_OVLP, c.width, ly + OUT_OVLP],
                    outline=(0, 180, 255), width=1)

    # 並排
    gap2 = 6
    out = Image.new("RGB", (crop32.width * 2 + gap2, crop32.height + 20), (30, 30, 30))
    out.paste(crop32, (0, 20))
    out.paste(crop64, (crop32.width + gap2, 20))
    d2 = ImageDraw.Draw(out)
    d2.text((4,  2), f"overlap=32  (crop {i+1}: x={cx} y={cy})", fill=(255,220,0))
    d2.text((crop32.width + gap2 + 4, 2), "overlap=64", fill=(255,220,0))
    out.save(os.path.join(OUT_DIR, f"seam_crop_{i+1:02d}_x{cx}_y{cy}.png"))

print(f"OK {len(pairs)} 張邊界特寫")
print(f"\n輸出目錄: {OUT_DIR}")
print("── 圖例 ──────────────────────────────")
print("  紅線  = tile 邊界（接縫位置）")
print("  藍框  = ±64px overlap 混合帶")
print("  左圖  = overlap=32（新）")
print("  右圖  = overlap=64（舊）")
