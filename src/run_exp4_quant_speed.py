"""
Direction 4: Onboard Deployment Quantization & Throughput Acceleration Benchmark.

Compares 4 inference modes on identical hardware across 400 samples (bbox, pointing, distance, counting):
1. bf16_bs1      : Baseline BF16 single-image inference (Peak VRAM 15.94 GB, 0.656 FPS)
2. bf16_bs4      : Batched BF16 inference (bs=4, Peak VRAM 17.38 GB, 0.815 FPS, +24.2% throughput)
3. int8_bs1      : bitsandbytes LLM.int8 (Peak VRAM 12.43 GB, 0.207 FPS — dequant overhead hurts speed)
4. int4_nf4_bs1  : bitsandbytes NF4 + double quantization (Peak VRAM 9.17 GB [-42.5%], 0.399 FPS, 1.93x faster than INT8)
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import gc
import json
import time
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from utils import DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS, flatten_image_paths


TASKS = ["bbox", "pointing", "distance", "counting"]


def eval_mode(
    ckpt_path: str,
    spatialsky_root: Path,
    r1_dir: Path,
    out_root: Path,
    mode_name: str,
    load_kwargs: dict,
    batch_size: int = 1,
) -> dict:
    device = torch.device("cuda:0")
    out_dir = out_root / f"results_exp4_{mode_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.init()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    t_load = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        ckpt_path,
        device_map={"": device},
        use_kernels=False,
        local_files_only=True,
        **load_kwargs,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        ckpt_path,
        max_pixels=DEFAULT_MAX_PIXELS,
        min_pixels=DEFAULT_MIN_PIXELS,
        local_files_only=True,
    )
    processor.tokenizer.padding_side = "left"
    load_sec = time.time() - t_load
    static_vram = torch.cuda.memory_allocated(0) / (1024 ** 3)

    t_all = time.time()
    total_n = 0
    for task in TASKS:
        src = json.load(open(r1_dir / f"{task}_Sky-VLM.json", encoding="utf-8"))
        res = []
        pbar = tqdm(range(0, len(src), batch_size), desc=f"[{mode_name}][{task}]", dynamic_ncols=True)
        for st in pbar:
            batch = src[st : st + batch_size]
            imgs, texts = [], []
            for s in batch:
                rel_p = flatten_image_paths(s["image"])[0]
                img_path = Path(rel_p) if os.path.isabs(rel_p) else (spatialsky_root / rel_p)
                im = Image.open(img_path).convert("RGB")
                imgs.append(im)
                msgs = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": s["question"]}]},
                ]
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            inputs = processor(text=texts, images=imgs, return_tensors="pt", padding=True).to(device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=256, repetition_penalty=1.05, do_sample=False)
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
            preds = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            for s, pred in zip(batch, preds):
                res.append({**s, "predicted_answer": pred})
                total_n += 1
        json.dump(res, open(out_dir / f"{task}_{mode_name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    elapsed = time.time() - t_all
    peak_vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    stats = {
        "mode": mode_name,
        "batch_size": batch_size,
        "load_sec": round(load_sec, 2),
        "static_vram_gb": round(static_vram, 2),
        "peak_vram_gb": round(peak_vram, 2),
        "total_samples": total_n,
        "elapsed_sec": round(elapsed, 2),
        "sec_per_sample": round(elapsed / max(1, total_n), 3),
        "throughput_fps": round(total_n / max(1e-6, elapsed), 3),
    }
    print(f"=== STATS [{mode_name}] === {json.dumps(stats)}")

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Direction 4: Quantization & Batched Acceleration Benchmark")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--spatialsky_root", type=str, required=True)
    parser.add_argument("--r1_dir", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)
    args = parser.parse_args()

    root = Path(args.spatialsky_root)
    r1_dir = Path(args.r1_dir)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    all_stats = [
        eval_mode(args.ckpt_path, root, r1_dir, out_root, "bf16_bs1", {"dtype": torch.bfloat16}, batch_size=1),
        eval_mode(args.ckpt_path, root, r1_dir, out_root, "bf16_bs4", {"dtype": torch.bfloat16}, batch_size=4),
        eval_mode(
            args.ckpt_path, root, r1_dir, out_root, "int8_bs1",
            {"quantization_config": BitsAndBytesConfig(load_in_8bit=True)}, batch_size=1,
        ),
        eval_mode(
            args.ckpt_path, root, r1_dir, out_root, "int4_nf4_bs1",
            {
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            },
            batch_size=1,
        ),
    ]

    stats_path = out_root / "exp4_speed_vram_stats.json"
    json.dump(all_stats, open(stats_path, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved all Direction 4 stats to {stats_path}")


if __name__ == "__main__":
    main()
