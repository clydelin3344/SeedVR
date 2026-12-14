#!/bin/bash
# WSL launcher for tiled_upscale.py — uses flash_attn, supports tile_size=512
# Usage: bash run_wsl.sh --input /mnt/y/path/to/image.jpg [options]

cd /mnt/y/code/SeedVR
source ~/seedvr_venv/bin/activate

python tiled_upscale.py \
    --tile_size 512 \
    --overlap 64 \
    "$@"
