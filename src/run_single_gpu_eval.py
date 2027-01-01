"""
Single-GPU Full Benchmark Inference for SpatialSky-Bench (13 tasks x 100 samples = 1,300).

Fixes three issues in upstream `parallel_inference.py`:
1. Single-GPU multiprocessing crash (`invalid device ordinal` when `--num_gpus 1`).
2. `transformers >= 5.x` remote hub kernel lookup (`429 Too Many Requests`) via `use_kernels=False`.
3. Nested list format in `image` field (`function.json`, `multi_image_caption.json`).

Features:
- Loads the model once on cuda:0 instead of reloading 13 times.
- Automatic per-task / every-10-sample checkpointing and resume.
- Logs wall-clock latency, throughput, and peak GPU VRAM.
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
import time
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from utils import BENCHMARK_FILES, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, flatten_image_paths


GEN_ARGS = {
    "max_new_tokens": 1024,
    "repetition_penalty": 1.05,
    "do_sample": False,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-GPU SpatialSky-Bench Evaluator")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Local path to Qwen2.5-VL / Sky-VLM weights")
    parser.add_argument("--spatialsky_root", type=str, required=True, help="Path to cloned SpatialSKy repo (containing benchmark/ and UAVScenes/)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save per-task prediction JSONs")
    parser.add_argument("--model_name", type=str, default=None, help="Tag used in output filenames")
    parser.add_argument("--max_pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--min_pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--save_every", type=int, default=10)
    args = parser.parse_args()

    model_name = args.model_name or Path(args.ckpt_path).name
    root = Path(args.spatialsky_root)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)

    print("=" * 72)
    print(f"Loading model: {args.ckpt_path} -> {device}")
    t_load = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.ckpt_path,
        dtype=torch.bfloat16,
        device_map={"": device},
        use_kernels=False,
        local_files_only=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        args.ckpt_path,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        local_files_only=True,
    )
    print(f"Model loaded in {time.time() - t_load:.1f}s")
    print("=" * 72)

    total_samples = 0
    t_all = time.time()

    for bfile in BENCHMARK_FILES:
        bpath = root / "benchmark" / bfile
        prefix = Path(bfile).stem
        output_file = Path(args.output_dir) / f"{prefix}_{model_name}.json"

        with open(bpath, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        results = []
        if output_file.exists():
            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    results = json.load(f)
            except Exception:
                results = []

        if len(results) >= len(dataset):
            print(f"[Skip] {prefix}: already complete ({len(results)}/{len(dataset)})")
            continue

        start_idx = len(results)
        pbar = tqdm(
            range(start_idx, len(dataset)),
            total=len(dataset),
            initial=start_idx,
            desc=f"[{model_name}][{prefix}]",
            dynamic_ncols=True,
        )
        for idx in pbar:
            sample = dataset[idx]
            raw_imgs = sample.get("images", sample.get("image", ""))
            rel_paths = flatten_image_paths(raw_imgs)
            question = sample.get("question", "")
            ground_truth = sample.get("ground_truth", "")

            loaded_images = []
            skip = False
            for rel_p in rel_paths:
                abs_p = Path(rel_p) if os.path.isabs(rel_p) else (root / rel_p)
                if not abs_p.exists():
                    pbar.write(f"[Warning] Image not found: {abs_p}")
                    skip = True
                    break
                try:
                    loaded_images.append(Image.open(abs_p).convert("RGB"))
                except Exception as exc:
                    pbar.write(f"[Warning] Failed to open {abs_p}: {exc}")
                    skip = True
                    break
            if skip:
                continue

            image_messages = [{"type": "image", "image": im} for im in loaded_images]
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": image_messages + [{"type": "text", "text": question}]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=loaded_images, return_tensors="pt", padding=True).to(device)

            with torch.inference_mode():
                generated_ids = model.generate(**inputs, **GEN_ARGS)

            trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)]
            output_text = processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            results.append({
                "image": rel_paths,
                "question": question,
                "predicted_answer": output_text,
                "ground_truth": ground_truth,
            })
            total_samples += 1

            if (idx + 1) % args.save_every == 0:
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=4)

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)
        print(f"Done {prefix}: {len(results)} samples -> {output_file}")

    elapsed = time.time() - t_all
    peak_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    print("=" * 72)
    print(f"ALL 13 TASKS DONE for {model_name}")
    print(
        f"New samples: {total_samples} | Elapsed: {elapsed / 60:.2f} min | "
        f"Avg: {elapsed / max(1, total_samples):.2f} s/sample | Peak VRAM: {peak_gb:.2f} GB"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
