#!/usr/bin/env python
"""
batch_upscale.py  -  SeedVR2 batch 2x upscaling for a directory of images

Loads the model ONCE and iterates through all images, recording per-image timing.
Supports resume: images whose output file already exists are skipped.

Usage:
    cd y:/code/SeedVR
    python batch_upscale.py --input_dir assets/jpg --output_dir assets/jpg_upscaled

Output:
    assets/jpg_upscaled/<stem>.png  for each input image
    assets/jpg_upscaled/timing.csv  per-image timing log
"""

import os, sys, gc, math, time, csv, argparse
from pathlib import Path
from datetime import datetime, timedelta

# ── Single-GPU env setup (before any project imports) ────────────────────────
os.environ.setdefault("RANK", "0")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")

import torch
import torch.distributed as _dist
import tempfile, atexit, pathlib as _pl

if not _dist.is_initialized():
    _store_path = _pl.Path(tempfile.gettempdir()) / "seedvr_dist_store_batch"
    _store = _dist.FileStore(str(_store_path), 1)
    _dist.init_process_group(backend="gloo", rank=0, world_size=1, store=_store)
    atexit.register(lambda: _store_path.unlink(missing_ok=True))

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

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


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ═══════════════════════════════════════════════════════════════════════════════
# Model setup (same as tiled_upscale.py)
# ═══════════════════════════════════════════════════════════════════════════════

def setup_cuda() -> torch.device:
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

    vram = torch.cuda.memory_allocated() / 1e9
    print(f"VRAM after model load: {vram:.1f} / "
          f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB")
    return runner


# ═══════════════════════════════════════════════════════════════════════════════
# Tile helpers (copied from tiled_upscale.py)
# ═══════════════════════════════════════════════════════════════════════════════

def cosine_ramp(n: int) -> torch.Tensor:
    if n <= 1:
        return torch.ones(max(n, 0))
    t = torch.linspace(0.0, 1.0, n)
    return 0.5 * (1.0 - torch.cos(math.pi * t))


def make_weight_mask(h, w, fade, has_left, has_right, has_top, has_bottom):
    mask = torch.ones(h, w, dtype=torch.float32)
    ramp  = cosine_ramp(fade)
    ramp_r = ramp.flip(0)
    if has_left   and fade > 0: mask[:, :fade]  *= ramp[None, :]
    if has_right  and fade > 0: mask[:, -fade:] *= ramp_r[None, :]
    if has_top    and fade > 0: mask[:fade, :]  *= ramp[:, None]
    if has_bottom and fade > 0: mask[-fade:, :] *= ramp_r[:, None]
    return mask


def infer_tile(runner, tile_pil, target_h, target_w, texts_pos_gpu, texts_neg_gpu, device):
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

    noises = [torch.randn_like(c) for c in cond_latents]
    conditions = [runner.get_condition(n, task="sr", latent_blur=c)
                  for n, c in zip(noises, cond_latents)]
    del cond_latents

    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=True):
        samples = runner.inference(
            noises=noises, conditions=conditions,
            texts_pos=texts_pos_gpu, texts_neg=texts_neg_gpu,
            dit_offload=False,
        )
    del noises, conditions

    sample = samples[0]; del samples
    if sample.ndim == 4: sample = sample[0]
    out = sample.float().cpu().clip(-1.0, 1.0).mul(0.5).add(0.5).mul(255.0).round()
    del sample
    torch.cuda.empty_cache()
    gc.collect()
    return out.permute(1, 2, 0).to(torch.uint8).numpy()


# ═══════════════════════════════════════════════════════════════════════════════
# Per-image tiled upscale
# ═══════════════════════════════════════════════════════════════════════════════

def upscale_image(runner, input_path, output_path, scale, tile_size, overlap,
                  texts_pos_gpu, texts_neg_gpu, seed, device):
    """Run tiled upscale on a single image. Returns (num_tiles, elapsed_seconds)."""
    set_seed(seed, same_across_ranks=False)

    img = Image.open(input_path).convert("RGB")
    W, H = img.size
    out_H, out_W = H * scale, W * scale

    step      = tile_size - overlap
    out_tile  = tile_size * scale
    out_ovlp  = overlap * scale
    out_step  = step * scale

    num_tiles_w = max(1, math.ceil((W - overlap) / step))
    num_tiles_h = max(1, math.ceil((H - overlap) / step))
    pad_W = num_tiles_w * step + overlap
    pad_H = num_tiles_h * step + overlap
    total_tiles = num_tiles_h * num_tiles_w

    img_pad = Image.new("RGB", (pad_W, pad_H))
    img_pad.paste(img, (0, 0))
    if pad_W > W:
        patch = img.crop((W - (pad_W - W), 0, W, H)).transpose(Image.FLIP_LEFT_RIGHT)
        img_pad.paste(patch, (W, 0))
    if pad_H > H:
        patch = img_pad.crop((0, H - (pad_H - H), pad_W, H)).transpose(Image.FLIP_TOP_BOTTOM)
        img_pad.paste(patch, (0, H))

    out_pad_H = pad_H * scale
    out_pad_W = pad_W * scale
    acc = torch.zeros(3, out_pad_H, out_pad_W, dtype=torch.float32)
    wgt = torch.zeros(   out_pad_H, out_pad_W, dtype=torch.float32)

    t_start = time.perf_counter()

    for ti in range(num_tiles_h):
        for tj in range(num_tiles_w):
            y0, x0 = ti * step, tj * step
            tile_pil = img_pad.crop((x0, y0, x0 + tile_size, y0 + tile_size))
            tile_np = infer_tile(runner, tile_pil,
                                 target_h=tile_size * scale,
                                 target_w=tile_size * scale,
                                 texts_pos_gpu=texts_pos_gpu,
                                 texts_neg_gpu=texts_neg_gpu,
                                 device=device)
            ah, aw = tile_np.shape[:2]
            tile_t = torch.from_numpy(tile_np).float().permute(2, 0, 1)
            mask = make_weight_mask(ah, aw, out_ovlp,
                                    has_left=(tj > 0), has_right=(tj < num_tiles_w - 1),
                                    has_top=(ti > 0), has_bottom=(ti < num_tiles_h - 1))
            oy, ox = ti * out_step, tj * out_step
            acc[:, oy:oy + ah, ox:ox + aw] += tile_t * mask[None]
            wgt[   oy:oy + ah, ox:ox + aw] += mask

    elapsed = time.perf_counter() - t_start

    result = (acc / wgt[None].clamp(min=1e-6)).clamp(0, 255).round().to(torch.uint8)
    result = result[:, :out_H, :out_W]
    out_img = Image.fromarray(result.permute(1, 2, 0).numpy(), "RGB")
    out_img.save(str(output_path))

    return total_tiles, elapsed


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def fmt_time(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))


def main():
    parser = argparse.ArgumentParser(
        description="SeedVR2 batch 2x upscaling with per-image timing"
    )
    parser.add_argument("--input_dir",  required=True,
                        help="Directory containing input images")
    parser.add_argument("--output_dir", default=None,
                        help="Output directory (default: <input_dir>_upscaled)")
    parser.add_argument("--scale",      type=int,   default=2)
    parser.add_argument("--tile_size",  type=int,   default=256)
    parser.add_argument("--overlap",    type=int,   default=64)
    parser.add_argument("--seed",       type=int,   default=666)
    parser.add_argument("--checkpoint", default="./ckpts/seedvr2_ema_3b.pth")
    parser.add_argument("--config",     default="./configs_3b/main.yaml")
    parser.add_argument("--resume",     action="store_true", default=True,
                        help="Skip images whose output already exists (default: on)")
    parser.add_argument("--no_resume",  dest="resume", action="store_false",
                        help="Reprocess all images even if output exists")
    args = parser.parse_args()

    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir.parent / (input_dir.name + "_upscaled")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect input images (natural sort by numeric stem)
    images = sorted(
        [p for p in input_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS],
        key=lambda p: (int(p.stem) if p.stem.isdigit() else float("inf"), p.stem)
    )
    if not images:
        print(f"No images found in {input_dir}")
        return

    timing_csv = output_dir / "timing.csv"
    csv_exists = timing_csv.exists()

    print("=" * 65)
    print("SeedVR2 Batch Upscaler")
    print("=" * 65)
    print(f"Input dir  : {input_dir}  ({len(images)} images)")
    print(f"Output dir : {output_dir}")
    print(f"Scale      : {args.scale}x  |  tile_size={args.tile_size}  overlap={args.overlap}")
    print(f"Resume     : {'on (skipping existing outputs)' if args.resume else 'off'}")
    print()

    device = setup_cuda()
    print(f"GPU : {torch.cuda.get_device_name(0)}"
          f"  ({torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)")

    print(f"\nLoading model...")
    model_load_start = time.perf_counter()
    runner = load_runner(args.config, args.checkpoint)
    model_load_time = time.perf_counter() - model_load_start
    print(f"Model loaded in {model_load_time:.1f}s\n")

    # Pre-load text embeddings onto GPU once
    texts_pos_gpu = [torch.load(ROOT / "pos_emb.pt", map_location="cpu").to(device)]
    texts_neg_gpu = [torch.load(ROOT / "neg_emb.pt", map_location="cpu").to(device)]

    # Open CSV (append if resuming, write header if new)
    csv_file = open(timing_csv, "a" if (csv_exists and args.resume) else "w",
                    newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    if not csv_exists or not args.resume:
        writer.writerow(["filename", "input_w", "input_h", "output_w", "output_h",
                         "num_tiles", "time_sec", "time_human", "timestamp"])
        csv_file.flush()

    # Process each image
    total_time = 0.0
    skipped = 0
    processed = 0
    errors = 0

    for idx, img_path in enumerate(images, 1):
        out_path = output_dir / (img_path.stem + ".png")

        if args.resume and out_path.exists():
            skipped += 1
            print(f"[{idx:3d}/{len(images)}] SKIP  {img_path.name}  (output exists)")
            continue

        # Read image dimensions without fully loading
        try:
            with Image.open(img_path) as im:
                W, H = im.size
        except Exception as e:
            print(f"[{idx:3d}/{len(images)}] ERROR {img_path.name}: {e}")
            errors += 1
            continue

        step = args.tile_size - args.overlap
        ntw = max(1, math.ceil((W - args.overlap) / step))
        nth = max(1, math.ceil((H - args.overlap) / step))
        est_tiles = ntw * nth

        print(f"[{idx:3d}/{len(images)}] {img_path.name:12s}  {W}×{H}  →  "
              f"{W*args.scale}×{H*args.scale}  ({ntw}×{nth}={est_tiles} tiles)", end="", flush=True)

        t0 = time.perf_counter()
        try:
            num_tiles, elapsed = upscale_image(
                runner, img_path, out_path,
                scale=args.scale, tile_size=args.tile_size, overlap=args.overlap,
                texts_pos_gpu=texts_pos_gpu, texts_neg_gpu=texts_neg_gpu,
                seed=args.seed, device=device,
            )
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"  ERROR: {e}")
            errors += 1
            continue

        total_time += elapsed
        processed += 1
        avg = total_time / processed
        remaining = avg * (len(images) - skipped - idx)

        print(f"  {elapsed:6.1f}s  (avg {avg:.1f}s  ETA {fmt_time(remaining)})")

        writer.writerow([img_path.name, W, H, W * args.scale, H * args.scale,
                         num_tiles, f"{elapsed:.2f}", fmt_time(elapsed),
                         datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        csv_file.flush()

    csv_file.close()

    print()
    print("=" * 65)
    print(f"Done.  Processed: {processed}  Skipped: {skipped}  Errors: {errors}")
    if processed:
        print(f"Total processing time : {fmt_time(total_time)}  "
              f"(avg {total_time/processed:.1f}s / image)")
    print(f"Timing log : {timing_csv}")
    print(f"Output dir : {output_dir}")


if __name__ == "__main__":
    main()
