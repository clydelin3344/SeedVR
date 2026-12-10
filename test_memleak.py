"""Quick 5-tile memory leak test for infer_tile cleanup."""
import os, sys, gc
os.environ.setdefault("RANK", "0")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
sys.path.insert(0, ".")

import torch, torch.distributed as dist, tempfile, pathlib as pl
if not dist.is_initialized():
    sp = pl.Path(tempfile.gettempdir()) / "seedvr_memleak"
    st = dist.FileStore(str(sp), 1)
    dist.init_process_group(backend="gloo", rank=0, world_size=1, store=st)

torch.backends.cuda.matmul.allow_tf32 = True
torch.cuda.set_device(0)
device = torch.device("cuda", 0)

from common.config import load_config
from common.seed import set_seed
from omegaconf import OmegaConf
from projects.video_diffusion_sr.infer import VideoDiffusionInfer
from PIL import Image
import numpy as np
from torchvision.transforms import Compose, Lambda, Normalize
from data.image.transforms.divisible_crop import DivisibleCrop
from data.image.transforms.na_resize import NaResize
from data.video.transforms.rearrange import Rearrange

config = load_config("./configs_3b/main.yaml")
runner = VideoDiffusionInfer(config)
OmegaConf.set_readonly(runner.config, False)
runner.configure_dit_model(device="cpu", checkpoint="./ckpts/seedvr2_ema_3b.pth")
runner.dit.to(torch.bfloat16)
runner.dit.to(device)
runner.dit.eval()
runner.configure_vae_model()
runner.config.diffusion.cfg.scale = 1.0
runner.config.diffusion.cfg.rescale = 0.0
runner.config.diffusion.timesteps.sampling.steps = 1
runner.configure_diffusion()

baseline = torch.cuda.memory_allocated() / 1e9
print(f"Baseline VRAM: {baseline:.3f} GB")

pos = torch.load("./pos_emb.pt", map_location="cpu").to(device)
neg = torch.load("./neg_emb.pt", map_location="cpu").to(device)
texts_pos_gpu = [pos]
texts_neg_gpu = [neg]
set_seed(42, same_across_ranks=False)

for i in range(5):
    tile = Image.new("RGB", (256, 256), color=(100 + i * 10, 150, 200))
    arr = np.array(tile, dtype="float32") / 255.0
    video_cpu = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    transform = Compose([
        NaResize(resolution=512.0, mode="area", downsample_only=False),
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
    sample = samples[0]
    del samples
    if sample.ndim == 4:
        sample = sample[0]
    out = sample.float().cpu()
    del sample
    torch.cuda.empty_cache()
    gc.collect()
    vram = torch.cuda.memory_allocated() / 1e9
    print(f"Tile {i+1}: VRAM={vram:.3f} GB  leak=+{vram-baseline:.3f} GB")

leaked = torch.cuda.memory_allocated() / 1e9 - baseline
print(f"Total leak: {leaked:.3f} GB")
print("=== PASSED ===" if leaked < 0.1 else f"=== WARNING: leaked {leaked:.3f} GB ===")
