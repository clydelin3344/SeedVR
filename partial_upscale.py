#!/usr/bin/env python
"""
partial_upscale.py  -  SeedVR2 partial AI upscaling with bicubic fallback

Upscales images 2× (16MP → 64MP):
  - AI region   : tiles that overlap the head crop area (+ padding) → SeedVR2
  - Everything else : bicubic interpolation

The two results are blended via cosine-feathered weight masks, so the AI/bicubic
boundary is seamless.

Usage:
    python partial_upscale.py
        --head_dir assets/jpg_head_crops
        --src_dir  assets/jpg
        --out_dir  assets/jpg_partial_out

Options:
    --padding   Expand head-crop bounding box by N px each side (default 256)
    --overlap   Tile overlap in px (default 64; use 32 for ~22% speed gain)
    --tile_size Input tile size (default 256)
    --scale     Upscale factor (default 2)
"""

import os, sys, gc, math, argparse, csv, time
from pathlib import Path

os.environ.setdefault("RANK", "0")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")

import torch
import torch.distributed as _dist
import tempfile, atexit, pathlib as _pl

if not _dist.is_initialized():
    _store_path = _pl.Path(tempfile.gettempdir()) / "seedvr_dist_store"
    _store = _dist.FileStore(str(_store_path), 1)
    _dist.init_process_group(backend="gloo", rank=0, world_size=1, store=_store)
    atexit.register(lambda: _store_path.unlink(missing_ok=True))

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision.transforms import Compose, Lambda, Normalize
from omegaconf import OmegaConf

from common.config import load_config
from common.seed import set_seed
from projects.video_diffusion_sr.infer import VideoDiffusionInfer
from data.image.transforms.divisible_crop import DivisibleCrop
from data.image.transforms.na_resize import NaResize
from data.video.transforms.rearrange import Rearrange


# ═══════════════════════════════════════════════════════════════════════════════
# Setup / model loading  (identical to tiled_upscale.py)
# ═══════════════════════════════════════════════════════════════════════════════

def setup_cuda():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(0)
    return torch.device("cuda", 0)


def load_runner(config_path: str, dit_checkpoint: str) -> VideoDiffusionInfer:
    config = load_config(config_path)
    runner = VideoDiffusionInfer(config)
    OmegaConf.set_readonly(runner.config, False)
    device = torch.device("cuda", 0)
    runner.configure_dit_model(device="cpu", checkpoint=dit_checkpoint)
    runner.dit.to(torch.bfloat16)
    runner.dit.to(device)
    runner.dit.eval()
    runner.configure_vae_model()
    if hasattr(runner.vae, "set_memory_limit") and hasattr(runner.config.vae, "memory_limit"):
        runner.vae.set_memory_limit(**runner.config.vae.memory_limit)
    runner.config.diffusion.cfg.scale = 1.0
    runner.config.diffusion.cfg.rescale = 0.0
    runner.config.diffusion.timesteps.sampling.steps = 1
    runner.configure_diffusion()
    vram_used = torch.cuda.memory_allocated() / 1e9
    vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"VRAM after model load: {vram_used:.1f} / {vram_total:.0f} GB")
    return runner


# ═══════════════════════════════════════════════════════════════════════════════
# Tile helpers  (identical to tiled_upscale.py)
# ═══════════════════════════════════════════════════════════════════════════════

def cosine_ramp(n: int) -> torch.Tensor:
    if n <= 1:
        return torch.ones(max(n, 0))
    t = torch.linspace(0.0, 1.0, n)
    return 0.5 * (1.0 - torch.cos(math.pi * t))


def make_weight_mask(h, w, fade, has_left, has_right, has_top, has_bottom) -> torch.Tensor:
    mask = torch.ones(h, w, dtype=torch.float32)
    ramp  = cosine_ramp(fade)
    ramp_r = ramp.flip(0)
    if has_left   and fade > 0: mask[:, :fade]  *= ramp[None, :]
    if has_right  and fade > 0: mask[:, -fade:] *= ramp_r[None, :]
    if has_top    and fade > 0: mask[:fade, :]  *= ramp[:, None]
    if has_bottom and fade > 0: mask[-fade:, :] *= ramp_r[:, None]
    return mask


def infer_tile(runner, tile_pil, target_h, target_w, texts_pos_gpu, texts_neg_gpu, device) -> np.ndarray:
    arr = np.array(tile_pil, dtype=np.float32) / 255.0
    video_cpu = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    transform = Compose([
        NaResize(resolution=(target_h * target_w) ** 0.5, mode="area", downsample_only=False),
        Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),
        DivisibleCrop((16, 16)),
        Normalize(0.5, 0.5),
        Rearrange("t c h w -> c t h w"),
    ])
    video = transform(video_cpu).to(device)
    del video_cpu
    with torch.no_grad():
        cond_latents = runner.vae_encode([video])
    del video
    noises = [torch.randn_like(lat) for lat in cond_latents]
    conditions = [
        runner.get_condition(noise, task="sr", latent_blur=cond_lat)
        for noise, cond_lat in zip(noises, cond_latents)
    ]
    del cond_latents
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=True):
        samples = runner.inference(
            noises=noises, conditions=conditions,
            texts_pos=texts_pos_gpu, texts_neg=texts_neg_gpu,
            dit_offload=False,
        )
    del noises, conditions
    sample = samples[0]; del samples
    if sample.ndim == 4:
        sample = sample[0]
    out = sample.float().cpu().clip(-1.0, 1.0).mul(0.5).add(0.5).mul(255.0).round()
    del sample
    torch.cuda.empty_cache()
    gc.collect()
    return out.permute(1, 2, 0).to(torch.uint8).numpy()


# ═══════════════════════════════════════════════════════════════════════════════
# Head-region detection
# ═══════════════════════════════════════════════════════════════════════════════

def find_head_box(src_path: Path, head_path: Path, padding: int, img_w: int, img_h: int):
    """
    Template-match the head crop inside the full image.
    Returns (x0, y0, x1, y1) expanded by `padding` px and clamped to image bounds.
    Returns None if match confidence < 0.95.
    """
    full_bgr = cv2.imread(str(src_path))
    head_bgr = cv2.imread(str(head_path))
    if full_bgr is None or head_bgr is None:
        print(f"  [warn] could not read images for template matching")
        return None
    result = cv2.matchTemplate(full_bgr, head_bgr, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(result)
    if score < 0.95:
        print(f"  [warn] low template match score ({score:.3f}), skipping AI region")
        return None
    hx, hy = loc
    hw, hh = head_bgr.shape[1], head_bgr.shape[0]
    x0 = max(0, hx - padding)
    y0 = max(0, hy - padding)
    x1 = min(img_w, hx + hw + padding)
    y1 = min(img_h, hy + hh + padding)
    return x0, y0, x1, y1


def _tile_overlaps(ti, tj, step, tile_size, x0, y0, x1, y1) -> bool:
    tx0, ty0 = tj * step, ti * step
    tx1, ty1 = tx0 + tile_size, ty0 + tile_size
    return tx1 > x0 and tx0 < x1 and ty1 > y0 and ty0 < y1


# ═══════════════════════════════════════════════════════════════════════════════
# Main per-image pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def partial_upscale(
    runner,
    src_path: Path,
    head_path: Path,
    out_path: Path,
    scale: int    = 2,
    tile_size: int = 256,
    overlap: int   = 64,
    padding: int   = 256,
    seed: int      = 666,
) -> dict:
    device = torch.device("cuda", 0)
    set_seed(seed, same_across_ranks=False)

    text_pos_emb = torch.load(ROOT / "pos_emb.pt", map_location="cpu")
    text_neg_emb = torch.load(ROOT / "neg_emb.pt", map_location="cpu")
    texts_pos_gpu = [text_pos_emb.to(device)]
    texts_neg_gpu = [text_neg_emb.to(device)]
    del text_pos_emb, text_neg_emb

    img = Image.open(src_path).convert("RGB")
    W, H = img.size
    out_W, out_H = W * scale, H * scale

    # ── 1. Find AI region ─────────────────────────────────────────────────────
    ai_box = find_head_box(src_path, head_path, padding, W, H)
    if ai_box is None:
        ai_x0, ai_y0, ai_x1, ai_y1 = 0, 0, W, H  # fallback: full AI
        print("  [fallback] full image AI upscale")
    else:
        ai_x0, ai_y0, ai_x1, ai_y1 = ai_box
        head_bgr = cv2.imread(str(head_path))
        head_w, head_h = head_bgr.shape[1], head_bgr.shape[0]
        print(f"  Head crop : {head_w}×{head_h}px")
        print(f"  AI region : ({ai_x0},{ai_y0})→({ai_x1},{ai_y1})  "
              f"[{ai_x1-ai_x0}×{ai_y1-ai_y0}px, padding={padding}]")

    # ── 2. Bicubic canvas (full image, 64MP baseline) ─────────────────────────
    t0 = time.perf_counter()
    canvas_np = np.array(img.resize((out_W, out_H), Image.BICUBIC), dtype=np.float32)
    canvas_t  = torch.from_numpy(canvas_np).permute(2, 0, 1)   # [3, out_H, out_W]
    t_bicubic = time.perf_counter() - t0

    # ── 3. Tile grid setup ────────────────────────────────────────────────────
    step      = tile_size - overlap
    out_ovlp  = overlap   * scale
    out_step  = step      * scale

    num_tiles_w = max(1, math.ceil((W - overlap) / step))
    num_tiles_h = max(1, math.ceil((H - overlap) / step))
    pad_W = num_tiles_w * step + overlap
    pad_H = num_tiles_h * step + overlap

    img_pad = Image.new("RGB", (pad_W, pad_H))
    img_pad.paste(img, (0, 0))
    if pad_W > W:
        patch = img.crop((W - (pad_W - W), 0, W, H)).transpose(Image.FLIP_LEFT_RIGHT)
        img_pad.paste(patch, (W, 0))
    if pad_H > H:
        patch = img_pad.crop((0, H - (pad_H - H), pad_W, H)).transpose(Image.FLIP_TOP_BOTTOM)
        img_pad.paste(patch, (0, H))

    # Float accumulator for AI tiles only (CPU, same scheme as tiled_upscale.py)
    out_pad_H, out_pad_W = pad_H * scale, pad_W * scale
    acc = torch.zeros(3, out_pad_H, out_pad_W, dtype=torch.float32)
    wgt = torch.zeros(   out_pad_H, out_pad_W, dtype=torch.float32)

    total_tiles = num_tiles_h * num_tiles_w
    ai_tile_set = {
        (ti, tj)
        for ti in range(num_tiles_h)
        for tj in range(num_tiles_w)
        if _tile_overlaps(ti, tj, step, tile_size, ai_x0, ai_y0, ai_x1, ai_y1)
    }
    n_ai = len(ai_tile_set)
    print(f"  Tile grid : {num_tiles_w}×{num_tiles_h} = {total_tiles} total  "
          f"| AI={n_ai}  bicubic={total_tiles-n_ai}")

    # ── 4. Tiling loop ────────────────────────────────────────────────────────
    t_ai_start   = time.perf_counter()
    ai_tile_times = []

    with tqdm(total=total_tiles, desc=f"{src_path.stem}", unit="tile") as pbar:
        for ti in range(num_tiles_h):
            for tj in range(num_tiles_w):
                in_ai = (ti, tj) in ai_tile_set
                pbar.set_postfix({"mode": "AI " if in_ai else "bic",
                                  "VRAM": f"{torch.cuda.memory_allocated()/1e9:.1f}G"})

                if in_ai:
                    y0_in = ti * step
                    x0_in = tj * step
                    tile_pil = img_pad.crop((x0_in, y0_in,
                                             x0_in + tile_size, y0_in + tile_size))
                    t_tile = time.perf_counter()
                    tile_np = infer_tile(
                        runner, tile_pil,
                        target_h=tile_size * scale,
                        target_w=tile_size * scale,
                        texts_pos_gpu=texts_pos_gpu,
                        texts_neg_gpu=texts_neg_gpu,
                        device=device,
                    )
                    ai_tile_times.append(time.perf_counter() - t_tile)

                    ah, aw = tile_np.shape[:2]
                    tile_t = torch.from_numpy(tile_np).float().permute(2, 0, 1)
                    mask = make_weight_mask(
                        ah, aw, out_ovlp,
                        has_left   = (tj > 0),
                        has_right  = (tj < num_tiles_w - 1),
                        has_top    = (ti > 0),
                        has_bottom = (ti < num_tiles_h - 1),
                    )
                    oy = ti * out_step
                    ox = tj * out_step
                    acc[:, oy:oy+ah, ox:ox+aw] += tile_t * mask[None]
                    wgt[   oy:oy+ah, ox:ox+aw] += mask

                pbar.update(1)

    t_ai_total = time.perf_counter() - t_ai_start

    # ── 5. Composite: blend AI tiles onto bicubic canvas ─────────────────────
    # alpha = wgt clamped to [0,1]
    #   center of AI region  → wgt≥1 → alpha=1 → pure AI
    #   AI/bicubic boundary  → wgt tapers 1→0 → smooth blend
    #   bicubic region       → wgt=0  → alpha=0 → pure bicubic
    wgt_crop = wgt[:out_H, :out_W]                          # [H, W]
    acc_crop = acc[:, :out_H, :out_W]                       # [3, H, W]
    alpha    = wgt_crop.clamp(0.0, 1.0)                     # [H, W]
    ai_norm  = acc_crop / wgt_crop.clamp(min=1e-6)          # [3, H, W]
    blended  = canvas_t * (1.0 - alpha[None]) + ai_norm * alpha[None]
    result   = blended.clamp(0, 255).round().to(torch.uint8)
    out_img  = Image.fromarray(result.permute(1, 2, 0).numpy(), "RGB")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(str(out_path), quality=95)
    print(f"  Saved → {out_path}")

    return {
        "ai_tiles"       : n_ai,
        "total_tiles"    : total_tiles,
        "t_bicubic_s"    : t_bicubic,
        "t_ai_total_s"   : t_ai_total,
        "t_per_ai_tile_s": float(np.mean(ai_tile_times)) if ai_tile_times else 0.0,
        "ai_region"      : f"({ai_x0},{ai_y0})-({ai_x1},{ai_y1})",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="SeedVR2 partial AI upscale — head region AI, rest bicubic"
    )
    parser.add_argument("--head_dir",   default="./assets/jpg_head_crops",
                        help="Directory containing *_head.jpg template files")
    parser.add_argument("--src_dir",    default="./assets/jpg",
                        help="Directory containing full-resolution source images")
    parser.add_argument("--out_dir",    default="./assets/jpg_partial_out",
                        help="Output directory")
    parser.add_argument("--scale",      type=int, default=2)
    parser.add_argument("--tile_size",  type=int, default=256)
    parser.add_argument("--overlap",    type=int, default=64,
                        help="Tile overlap px (64=quality, 32=~22% faster)")
    parser.add_argument("--padding",    type=int, default=256,
                        help="Expand head bounding box by N px each side (default 256)")
    parser.add_argument("--seed",       type=int, default=666)
    parser.add_argument("--checkpoint", default="./ckpts/seedvr2_ema_3b.pth")
    parser.add_argument("--config",     default="./configs_3b/main.yaml")
    parser.add_argument("--overwrite",  action="store_true",
                        help="Write into out_dir even if it already exists (default: auto-suffix)")
    args = parser.parse_args()

    print("=" * 60)
    print("SeedVR2 Partial Upscaler  (head=AI, rest=bicubic)")
    print("=" * 60)

    device = setup_cuda()
    print(f"GPU : {torch.cuda.get_device_name(0)}")

    if not Path(args.checkpoint).exists():
        print(f"\n[ERROR] Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    print(f"\nLoading model …")
    runner = load_runner(args.config, args.checkpoint)
    print("Model loaded.\n")

    head_dir = Path(args.head_dir)
    src_dir  = Path(args.src_dir)
    out_dir  = Path(args.out_dir)

    # Auto-suffix: if the directory already exists and is non-empty, pick _1, _2, …
    if not args.overwrite and out_dir.exists() and any(out_dir.iterdir()):
        base = out_dir
        n = 1
        while True:
            candidate = base.parent / f"{base.name}_{n}"
            if not candidate.exists() or not any(candidate.iterdir()):
                out_dir = candidate
                break
            n += 1
        print(f"[auto] output dir already exists → using {out_dir}\n")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect all *_head.jpg files (skip the debug/ subdir)
    head_files = sorted(f for f in head_dir.glob("*_head.jpg"))
    print(f"Found {len(head_files)} head-crop files in {head_dir}\n")

    timing_rows = []
    total_start = time.perf_counter()

    for head_path in head_files:
        stem     = head_path.stem.replace("_head", "")
        src_path = src_dir  / f"{stem}.jpg"
        out_path = out_dir  / f"{stem}.png"

        if not src_path.exists():
            print(f"[skip] {src_path} not found\n")
            continue

        print(f"── [{stem}] {src_path.name}")
        t_img = time.perf_counter()
        stats  = partial_upscale(
            runner,
            src_path  = src_path,
            head_path = head_path,
            out_path  = out_path,
            scale     = args.scale,
            tile_size = args.tile_size,
            overlap   = args.overlap,
            padding   = args.padding,
            seed      = args.seed,
        )
        t_img_total = time.perf_counter() - t_img

        saved_pct = 100 * (1 - stats["ai_tiles"] / max(stats["total_tiles"], 1))
        print(f"  Time  : {t_img_total:.1f}s total  "
              f"(bicubic {stats['t_bicubic_s']:.2f}s + AI {stats['t_ai_total_s']:.1f}s)\n"
              f"  Speed : {stats['t_per_ai_tile_s']:.2f}s/AI-tile  "
              f"| {saved_pct:.0f}% tiles saved vs full AI\n")

        timing_rows.append({
            "image"          : stem,
            "total_s"        : f"{t_img_total:.2f}",
            "ai_tiles"       : stats["ai_tiles"],
            "total_tiles"    : stats["total_tiles"],
            "bicubic_tiles"  : stats["total_tiles"] - stats["ai_tiles"],
            "pct_tiles_saved": f"{saved_pct:.1f}",
            "bicubic_base_s" : f"{stats['t_bicubic_s']:.3f}",
            "ai_total_s"     : f"{stats['t_ai_total_s']:.2f}",
            "per_ai_tile_s"  : f"{stats['t_per_ai_tile_s']:.3f}",
            "ai_region"      : stats["ai_region"],
        })

    total_elapsed = time.perf_counter() - total_start
    h, m = divmod(int(total_elapsed), 3600)
    m, s = divmod(m, 60)
    print(f"\n{'='*60}")
    print(f"All done : {h}h {m}m {s}s  ({total_elapsed:.0f}s total)")

    if timing_rows:
        avg_total  = np.mean([float(r["total_s"])       for r in timing_rows])
        avg_pertile = np.mean([float(r["per_ai_tile_s"]) for r in timing_rows])
        avg_saved   = np.mean([float(r["pct_tiles_saved"]) for r in timing_rows])
        print(f"Average  : {avg_total:.1f}s/image  |  {avg_pertile:.2f}s/AI-tile  "
              f"|  {avg_saved:.0f}% tiles saved")

        csv_path = out_dir / "timing.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=timing_rows[0].keys())
            writer.writeheader()
            writer.writerows(timing_rows)
        print(f"Timing   : {csv_path}")


if __name__ == "__main__":
    main()
