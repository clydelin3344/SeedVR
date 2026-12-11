#!/usr/bin/env python
"""
tiled_upscale.py  -  SeedVR2 tiled image upscaling  (Windows / single-GPU)

Inspired by ComfyUI-SeedVR2 community implementation (numz/ComfyUI-SeedVR2_VideoUpscaler).
Key idea: split large image into overlapping tiles, run the FULL SeedVR2 pipeline
(VAE-encode → DiT → VAE-decode) on each tile, then blend with cosine-feathered masks.

This keeps the DiT sequence length to ~4 K tokens (512-px input tile → 1024-px target),
versus ~1 M tokens for a direct 2× pass on a 3496×4656 image → no OOM.

Usage:
    cd y:/code/SeedVR
    python tiled_upscale.py --input <path>

For custom parameters:
    python tiled_upscale.py --input <path> --output ./output/out.png
                            --scale 2 --tile_size 512 --overlap 64 --seed 666
"""

import os, sys, gc, math, argparse
from pathlib import Path

# ── Single-GPU env setup (before any project imports) ────────────────────────
os.environ.setdefault("RANK", "0")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")

import torch
import torch.distributed as _dist
import tempfile, atexit, pathlib as _pl

# Initialize gloo process group via FileStore (no libuv / nccl needed on Windows).
# Must happen before any project import that touches torch.distributed.
if not _dist.is_initialized():
    _store_path = _pl.Path(tempfile.gettempdir()) / "seedvr_dist_store"
    _store = _dist.FileStore(str(_store_path), 1)
    _dist.init_process_group(backend="gloo", rank=0, world_size=1, store=_store)
    atexit.register(lambda: _store_path.unlink(missing_ok=True))

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision.transforms import Compose, Lambda, Normalize
from einops import rearrange
from omegaconf import OmegaConf

# Project imports
from common.config import load_config
from common.seed import set_seed
from projects.video_diffusion_sr.infer import VideoDiffusionInfer
from data.image.transforms.divisible_crop import DivisibleCrop
from data.image.transforms.na_resize import NaResize
from data.video.transforms.rearrange import Rearrange


# ═══════════════════════════════════════════════════════════════════════════════
# Setup
# ═══════════════════════════════════════════════════════════════════════════════

def setup_cuda() -> torch.device:
    """Single-GPU CUDA init (gloo process group already initialized at module load)."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(0)
    return torch.device("cuda", 0)


def load_runner(config_path: str, dit_checkpoint: str) -> VideoDiffusionInfer:
    """
    Load SeedVR2 model onto GPU in bfloat16.

    The checkpoint is fp32 (~13 GB), which exceeds the 10 GB VRAM of a 3080.
    We cast DiT to bfloat16 immediately after loading (~6.8 GB) so it fits.
    Both DiT and VAE are kept on GPU for the entire tiling session to avoid
    expensive per-tile CPU↔GPU transfers.
    """
    config = load_config(config_path)
    runner = VideoDiffusionInfer(config)
    OmegaConf.set_readonly(runner.config, False)

    device = torch.device("cuda", 0)

    # Load DiT on CPU first (mmap), then cast fp32→bfloat16, then move to GPU.
    runner.configure_dit_model(device="cpu", checkpoint=dit_checkpoint)
    runner.dit.to(torch.bfloat16)   # fp32 13 GB → bfloat16 6.8 GB
    runner.dit.to(device)           # move to VRAM once, stays there for all tiles
    runner.dit.eval()

    # Load VAE (already bfloat16 per config), keep on GPU alongside DiT.
    runner.configure_vae_model()    # moves to get_device() = cuda:0
    if hasattr(runner.vae, "set_memory_limit") and hasattr(runner.config.vae, "memory_limit"):
        runner.vae.set_memory_limit(**runner.config.vae.memory_limit)
    # VAE stays on GPU

    # Diffusion scheduler — override to 1-step for SeedVR2
    runner.config.diffusion.cfg.scale = 1.0
    runner.config.diffusion.cfg.rescale = 0.0
    runner.config.diffusion.timesteps.sampling.steps = 1
    runner.configure_diffusion()

    # torch.compile with aot_eager backend (Windows-compatible, no Triton/cudagraphs).
    # Traces the graph ahead-of-time to reduce Python dispatch overhead.
    try:
        runner.dit = torch.compile(runner.dit, backend="aot_eager")
        runner.vae = torch.compile(runner.vae, backend="aot_eager")
        print("torch.compile: aot_eager active")
    except Exception as e:
        print(f"torch.compile unavailable ({e}), using eager mode")

    vram_used = torch.cuda.memory_allocated() / 1e9
    vram_total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"VRAM after model load: {vram_used:.1f} / {vram_total:.0f} GB")
    return runner


# ═══════════════════════════════════════════════════════════════════════════════
# Tile helpers
# ═══════════════════════════════════════════════════════════════════════════════

def cosine_ramp(n: int) -> torch.Tensor:
    """Returns length-n tensor: 0 → 1 (cosine ease-in)."""
    if n <= 1:
        return torch.ones(max(n, 0))
    t = torch.linspace(0.0, 1.0, n)
    return 0.5 * (1.0 - torch.cos(math.pi * t))


def make_weight_mask(h: int, w: int, fade: int,
                     has_left: bool, has_right: bool,
                     has_top: bool, has_bottom: bool) -> torch.Tensor:
    """
    H×W float weight mask: 1.0 everywhere, cosine-tapered in overlap zones.
    Two adjacent tiles' masks sum to 1.0 in their shared overlap region.
    """
    mask = torch.ones(h, w, dtype=torch.float32)
    ramp  = cosine_ramp(fade)
    ramp_r = ramp.flip(0)   # 1 → 0

    if has_left   and fade > 0:  mask[:, :fade]   *= ramp[None, :]
    if has_right  and fade > 0:  mask[:, -fade:]  *= ramp_r[None, :]
    if has_top    and fade > 0:  mask[:fade, :]   *= ramp[:, None]
    if has_bottom and fade > 0:  mask[-fade:, :]  *= ramp_r[:, None]
    return mask


# ═══════════════════════════════════════════════════════════════════════════════
# Per-tile inference
# ═══════════════════════════════════════════════════════════════════════════════

def infer_tile(
    runner: VideoDiffusionInfer,
    tile_pil: Image.Image,
    target_h: int,
    target_w: int,
    texts_pos_gpu: list,
    texts_neg_gpu: list,
    device: torch.device,
) -> np.ndarray:
    """
    Run full SeedVR2 on a single PIL tile.
    DiT and VAE are assumed to be on GPU already (loaded once in load_runner).
    texts_pos_gpu / texts_neg_gpu are pre-moved to GPU (passed in, not created here).
    All intermediate GPU tensors are explicitly deleted after use.
    """
    # PIL → float tensor [T=1, C, H, W]
    arr = np.array(tile_pil, dtype=np.float32) / 255.0
    video_cpu = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # 1 C H W

    transform = Compose([
        NaResize(
            resolution=(target_h * target_w) ** 0.5,
            mode="area",
            downsample_only=False,
        ),
        Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),
        DivisibleCrop((16, 16)),
        Normalize(0.5, 0.5),
        Rearrange("t c h w -> c t h w"),   # → C T H W
    ])
    video = transform(video_cpu).to(device)    # [C, 1, H, W]
    del video_cpu

    # ── VAE encode ───────────────────────────────────────────────────────────
    with torch.no_grad():
        cond_latents = runner.vae_encode([video])   # list of [T, H', W', C_lat]
    del video  # free input tensor; cond_latents is all we need

    # ── DiT inference + VAE decode ───────────────────────────────────────────
    noises = [torch.randn_like(lat) for lat in cond_latents]

    conditions = [
        runner.get_condition(noise, task="sr", latent_blur=cond_lat)
        for noise, cond_lat in zip(noises, cond_latents)
    ]
    del cond_latents

    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=True):
        samples = runner.inference(
            noises=noises,
            conditions=conditions,
            texts_pos=texts_pos_gpu,
            texts_neg=texts_neg_gpu,
            dit_offload=False,  # models stay on GPU for all tiles
        )
    del noises, conditions

    # samples: list of [T, C, H_out, W_out] in [-1, 1]
    sample = samples[0]
    del samples
    if sample.ndim == 4:
        sample = sample[0]   # first (only) frame: [C, H, W]

    # Move to CPU before freeing GPU tensor
    out = sample.float().cpu().clip(-1.0, 1.0).mul(0.5).add(0.5).mul(255.0).round()
    del sample

    torch.cuda.empty_cache()
    gc.collect()

    return out.permute(1, 2, 0).to(torch.uint8).numpy()   # H W C uint8


# ═══════════════════════════════════════════════════════════════════════════════
# Main tiling loop
# ═══════════════════════════════════════════════════════════════════════════════

def tiled_upscale(
    runner: VideoDiffusionInfer,
    input_path: str,
    output_path: str,
    scale: int   = 2,
    tile_size: int = 256,
    overlap: int   = 64,
    seed: int      = 666,
):
    """
    Tiled upscaling pipeline:
    1. Pad input image to fit exact tile grid (mirror-pad at borders)
    2. For each tile: infer_tile → uint8 output tile
    3. Accumulate weighted tiles (cosine-feathered masks)
    4. Divide by weight sum → final image
    5. Crop to true output size and save
    """
    device = torch.device("cuda", 0)
    set_seed(seed, same_across_ranks=False)

    # Pre-load text embeddings onto GPU once (not per tile, to avoid leaking)
    text_pos_emb = torch.load(ROOT / "pos_emb.pt", map_location="cpu")
    text_neg_emb = torch.load(ROOT / "neg_emb.pt", map_location="cpu")
    texts_pos_gpu = [text_pos_emb.to(device)]
    texts_neg_gpu = [text_neg_emb.to(device)]
    del text_pos_emb, text_neg_emb

    img = Image.open(input_path).convert("RGB")
    W, H = img.size
    out_H, out_W = H * scale, W * scale
    print(f"Input  : {W} × {H} px")
    print(f"Output : {out_W} × {out_H} px  (×{scale})")
    print(f"Tile   : {tile_size} px input → {tile_size * scale} px output  |  overlap {overlap} px")

    step      = tile_size - overlap           # stride in input space
    out_tile  = tile_size * scale             # output tile size
    out_ovlp  = overlap   * scale             # overlap in output space
    out_step  = step      * scale             # stride in output space

    # Number of tiles needed in each dimension
    num_tiles_w = max(1, math.ceil((W - overlap) / step))
    num_tiles_h = max(1, math.ceil((H - overlap) / step))
    pad_W = num_tiles_w * step + overlap
    pad_H = num_tiles_h * step + overlap
    print(f"Grid   : {num_tiles_w} × {num_tiles_h} = {num_tiles_w * num_tiles_h} tiles")

    # Mirror-pad input so every tile slot is fully filled
    img_pad = Image.new("RGB", (pad_W, pad_H))
    img_pad.paste(img, (0, 0))
    if pad_W > W:
        patch = img.crop((W - (pad_W - W), 0, W, H)).transpose(Image.FLIP_LEFT_RIGHT)
        img_pad.paste(patch, (W, 0))
    if pad_H > H:
        patch = img_pad.crop((0, H - (pad_H - H), pad_W, H)).transpose(Image.FLIP_TOP_BOTTOM)
        img_pad.paste(patch, (0, H))

    # Float accumulator + weight sum (kept on CPU to save VRAM)
    out_pad_H = pad_H * scale
    out_pad_W = pad_W * scale
    acc = torch.zeros(3, out_pad_H, out_pad_W, dtype=torch.float32)
    wgt = torch.zeros(   out_pad_H, out_pad_W, dtype=torch.float32)

    total_tiles = num_tiles_h * num_tiles_w
    with tqdm(total=total_tiles, desc="Upscaling tiles", unit="tile") as pbar:
        for ti in range(num_tiles_h):
            for tj in range(num_tiles_w):
                y0 = ti * step
                x0 = tj * step
                tile_pil = img_pad.crop((x0, y0, x0 + tile_size, y0 + tile_size))

                tile_np = infer_tile(
                    runner, tile_pil,
                    target_h=tile_size * scale,
                    target_w=tile_size * scale,
                    texts_pos_gpu=texts_pos_gpu,
                    texts_neg_gpu=texts_neg_gpu,
                    device=device,
                )  # uint8 HWC

                # Actual output tile size (DivisibleCrop may trim by up to 15 px)
                ah, aw = tile_np.shape[:2]
                tile_t = torch.from_numpy(tile_np).float().permute(2, 0, 1)   # C H W

                mask = make_weight_mask(
                    ah, aw, out_ovlp,
                    has_left   = (tj > 0),
                    has_right  = (tj < num_tiles_w - 1),
                    has_top    = (ti > 0),
                    has_bottom = (ti < num_tiles_h - 1),
                )

                oy = ti * out_step
                ox = tj * out_step
                acc[:, oy:oy + ah, ox:ox + aw] += tile_t * mask[None]
                wgt[   oy:oy + ah, ox:ox + aw] += mask

                pbar.update(1)
                pbar.set_postfix({"tile": f"({ti},{tj})",
                                  "VRAM": f"{torch.cuda.memory_allocated() / 1e9:.1f}GB"})

    # Normalize, crop to true output size, save
    result = (acc / wgt[None].clamp(min=1e-6)).clamp(0, 255).round().to(torch.uint8)
    result = result[:, :out_H, :out_W]                             # C H W
    out_img = Image.fromarray(result.permute(1, 2, 0).numpy(), "RGB")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out_img.save(output_path, quality=95)
    print(f"\nSaved  → {output_path}")
    print(f"Output size: {out_img.width} × {out_img.height} px")


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="SeedVR2 tiled 2× image upscaling (single-GPU, Windows-compatible)"
    )
    parser.add_argument("--input",      required=True,
                        help="Input image path")
    parser.add_argument("--output",     default="./output/upscaled.png",
                        help="Output image path (default: ./output/upscaled.png)")
    parser.add_argument("--scale",      type=int,   default=2,
                        help="Upscale factor (default: 2)")
    parser.add_argument("--tile_size",  type=int,   default=256,
                        help="Input tile size in pixels (default: 256). "
                             "Use 512 for fewer tiles but higher peak VRAM (~10 GB).")
    parser.add_argument("--overlap",    type=int,   default=64,
                        help="Overlap between adjacent tiles in pixels (default: 64). "
                             "More overlap = smoother seams, more tiles to process.")
    parser.add_argument("--seed",       type=int,   default=666)
    parser.add_argument("--checkpoint", default="./ckpts/seedvr2_ema_3b.pth",
                        help="Path to SeedVR2-3B DiT checkpoint")
    parser.add_argument("--config",     default="./configs_3b/main.yaml",
                        help="Path to model config YAML")
    args = parser.parse_args()

    print("=" * 60)
    print("SeedVR2 Tiled Image Upscaler")
    print("=" * 60)

    device = setup_cuda()
    print(f"GPU    : {torch.cuda.get_device_name(0)}"
          f"  ({torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB)")

    if not Path(args.checkpoint).exists():
        print(f"\n[ERROR] Checkpoint not found: {args.checkpoint}")
        print("Download the model first:")
        print("  python -c \"from huggingface_hub import snapshot_download; "
              "snapshot_download(repo_id='ByteDance-Seed/SeedVR2-3B', "
              "local_dir='ckpts/', local_dir_use_symlinks=False)\"")
        sys.exit(1)

    print(f"\nLoading model from {args.checkpoint} ...")
    runner = load_runner(args.config, args.checkpoint)
    print("Model loaded.\n")

    tiled_upscale(
        runner,
        input_path  = args.input,
        output_path = args.output,
        scale       = args.scale,
        tile_size   = args.tile_size,
        overlap     = args.overlap,
        seed        = args.seed,
    )


if __name__ == "__main__":
    main()
