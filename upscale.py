#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from huggingface_hub import hf_hub_download
from kandinsky_image_sr.quantization import load_quantized_pipeline
from PIL import Image

REPO_ID = "kandinskylab/Kandinsky-ImageSR-2.0-GGUF"
WEIGHTS_FILE = "Kandinsky-ImageSR-2.0-x1-Q8_0.gguf"


def load_pipeline(device: str = "cuda", *, cpu_offload: bool | None = None):
    weights = hf_hub_download(REPO_ID, WEIGHTS_FILE)
    if cpu_offload is None and device == "cuda" and torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info()
        # Full GPU residency needs ~7.5 GiB headroom during VAE decode.
        cpu_offload = free_bytes < int(7.5 * 1024**3)
    if cpu_offload and device == "cuda":
        pipe = load_quantized_pipeline(REPO_ID, weights, "cpu")
        pipe.enable_model_cpu_offload()
    else:
        pipe = load_quantized_pipeline(REPO_ID, weights, device)
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    return pipe


def upscale_image(
    pipe,
    image: Image.Image,
    *,
    scale: int = 2,
    creativity: int = 4,
) -> Image.Image:
    rgb = image.convert("RGB")
    with torch.inference_mode():
        result = pipe(rgb, upscale_factor=scale, creativity=creativity)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result.images[0]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upscale or enhance an image with Kandinsky-ImageSR-2.0-GGUF."
    )
    parser.add_argument("input", type=Path, help="Input image path")
    parser.add_argument("-o", "--output", type=Path, help="Output image path")
    parser.add_argument(
        "-s",
        "--scale",
        type=int,
        choices=(1, 2, 4),
        default=2,
        help="Upscale factor: 1 (enhance), 2, or 4 (default: 2)",
    )
    parser.add_argument(
        "-c",
        "--creativity",
        type=int,
        choices=range(0, 9),
        default=4,
        metavar="0..8",
        help="Creativity level 0..8 (default: 4)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device (default: cuda)",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 1

    output = args.output or args.input.with_name(
        f"{args.input.stem}_x{args.scale}.png"
    )

    t0 = time.perf_counter()
    print(f"Loading model ({REPO_ID} / {WEIGHTS_FILE})...", file=sys.stderr)
    pipe = load_pipeline(args.device)
    t_load = time.perf_counter() - t0
    print(f"Loaded in {t_load:.2f}s", file=sys.stderr)

    src = Image.open(args.input)
    t1 = time.perf_counter()
    out = upscale_image(pipe, src, scale=args.scale, creativity=args.creativity)
    t_infer = time.perf_counter() - t1

    out.save(output)
    print(
        f"Done: {src.size[0]}x{src.size[1]} -> {out.size[0]}x{out.size[1]} "
        f"in {t_infer:.2f}s -> {output}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
