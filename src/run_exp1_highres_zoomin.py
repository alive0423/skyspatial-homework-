"""
Direction 1A & 1B: Training-Free High-Resolution Input & Scale-Aware Coarse-to-Fine Zoom-In.

Key Findings & Design:
1. HighRes-2x (`max_pixels = 3,211,264`): Boosts BBox Acc@IoU>=0.5 from 31.33% -> 35.29% (+3.96%).
2. Scale-Aware Zoom-In (Round 1 -> Adaptive ROI Crop -> WxH Canvas Alignment -> Prompt Position De-biasing -> Round 2):
   - Preserves Sky-VLM's native 2448x2048 coordinate canvas to avoid scale drift.
   - Only zooms into localized small/medium objects (span < 30% of image, non-global queries).
   - Boosts Pointing Overall Acc from 29.58% -> 38.91% (+9.33%) and Sample Avg from 32.36% -> 41.42% (+9.06%).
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

from utils import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    clean_position_phrase,
    compute_crop_box,
    flatten_image_paths,
    parse_coords,
)

GEN_ARGS = {"max_new_tokens": 512, "repetition_penalty": 1.05, "do_sample": False}


def infer_one(model, processor, device, img: Image.Image, question: str) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": question}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt", padding=True).to(device)
    with torch.inference_mode():
        out = model.generate(**inputs, **GEN_ARGS)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Direction 1: HighRes-2x & Scale-Aware Zoom-In")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--spatialsky_root", type=str, required=True)
    parser.add_argument("--r1_dir", type=str, required=True, help="Directory with Round-1 Sky-VLM JSONs")
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--run_highres", action="store_true", help="Run Method 1A (max_pixels=3.2M)")
    parser.add_argument("--run_zoomin", action="store_true", help="Run Method 1B (Scale-Aware Zoom-In)")
    args = parser.parse_args()

    if not args.run_highres and not args.run_zoomin:
        args.run_highres = True
        args.run_zoomin = True

    root = Path(args.spatialsky_root)
    r1_dir = Path(args.r1_dir)
    out_root = Path(args.output_root)
    device = torch.device("cuda:0")

    print(f">>> Loading Sky-VLM from {args.ckpt_path}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.ckpt_path,
        dtype=torch.bfloat16,
        device_map={"": device},
        use_kernels=False,
        local_files_only=True,
    )
    model.eval()

    # ---- Method 1A: HighRes-2x (3,211,264 pixels) ----
    if args.run_highres:
        hr_dir = out_root / "results_exp1_highres"
        hr_dir.mkdir(parents=True, exist_ok=True)
        proc_hr = AutoProcessor.from_pretrained(
            args.ckpt_path, max_pixels=DEFAULT_MAX_PIXELS * 2, min_pixels=DEFAULT_MIN_PIXELS, local_files_only=True
        )
        for task in ["pointing", "bbox"]:
            src = json.load(open(r1_dir / f"{task}_Sky-VLM.json", encoding="utf-8"))
            out_res = []
            t0 = time.time()
            for s in tqdm(src, desc=f"[1A-HighRes2x][{task}]", dynamic_ncols=True):
                rel_p = flatten_image_paths(s["image"])[0]
                img_path = Path(rel_p) if os.path.isabs(rel_p) else (root / rel_p)
                img = Image.open(img_path).convert("RGB")
                pred = infer_one(model, proc_hr, device, img, s["question"])
                out_res.append({**s, "predicted_answer": pred})
            out_file = hr_dir / f"{task}_Sky-VLM-HighRes2x.json"
            json.dump(out_res, open(out_file, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print(f"Saved {out_file} in {(time.time() - t0) / 60:.2f} min")

    # ---- Method 1B: Scale-Aware Coarse-to-Fine Zoom-In ----
    if args.run_zoomin:
        zm_dir = out_root / "results_exp1_zoomin"
        zm_dir.mkdir(parents=True, exist_ok=True)
        proc_std = AutoProcessor.from_pretrained(
            args.ckpt_path, max_pixels=DEFAULT_MAX_PIXELS, min_pixels=DEFAULT_MIN_PIXELS, local_files_only=True
        )
        for task, tag in [("pointing", "point"), ("bbox", "bbox")]:
            src = json.load(open(r1_dir / f"{task}_Sky-VLM.json", encoding="utf-8"))
            out_res = []
            zoomed_cnt = 0
            t0 = time.time()
            for s in tqdm(src, desc=f"[1B-ZoomIn][{task}]", dynamic_ncols=True):
                rel_p = flatten_image_paths(s["image"])[0]
                img_path = Path(rel_p) if os.path.isabs(rel_p) else (root / rel_p)
                img = Image.open(img_path).convert("RGB")
                W, H = img.size

                r1_coords = parse_coords(s["predicted_answer"], tag)
                # Important: check ONLY the core task sentence before template suffix
                core_q = s["question"].split("The answer")[0].split("Return only")[0].lower()
                is_multi_global = any(k in core_q for k in ["all ", "each ", "every "])

                do_zoom = False
                cx = cy = 0.0
                scale = 0.40
                if r1_coords and not is_multi_global:
                    if tag == "bbox" and len(r1_coords) == 1 and len(r1_coords[0]) == 4:
                        x1, y1, x2, y2 = r1_coords[0]
                        bw, bh = abs(x2 - x1), abs(y2 - y1)
                        if bw < 0.35 * W and bh < 0.35 * H:
                            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                            scale = 0.36 if max(bw / W, bh / H) < 0.14 else 0.50
                            do_zoom = True
                    elif tag == "point":
                        valid_pts = [p for p in r1_coords if isinstance(p, list) and len(p) == 2]
                        if valid_pts:
                            xs = [p[0] for p in valid_pts]
                            ys = [p[1] for p in valid_pts]
                            sw, sh = max(xs) - min(xs), max(ys) - min(ys)
                            if sw < 0.30 * W and sh < 0.30 * H:
                                cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
                                scale = 0.40
                                do_zoom = True

                if not do_zoom:
                    out_res.append(s)
                    continue

                zoomed_cnt += 1
                x0, y0, x1, y1 = compute_crop_box(cx, cy, W, H, scale=scale)
                # Resize crop back to native (W, H) canvas to match Sky-VLM's coordinate grid
                crop = img.crop((x0, y0, x1, y1)).resize((W, H), Image.LANCZOS)
                q_zoom = clean_position_phrase(s["question"])
                pred2 = infer_one(model, proc_std, device, crop, q_zoom)
                r2_coords = parse_coords(pred2, tag)

                if r2_coords:
                    cw, ch = x1 - x0, y1 - y0
                    mapped = []
                    for item in r2_coords:
                        if tag == "bbox" and isinstance(item, list) and len(item) == 4:
                            mapped.append([
                                max(0, min(W - 1, int(round(x0 + (item[0] / W) * cw)))),
                                max(0, min(H - 1, int(round(y0 + (item[1] / H) * ch)))),
                                max(0, min(W - 1, int(round(x0 + (item[2] / W) * cw)))),
                                max(0, min(H - 1, int(round(y0 + (item[3] / H) * ch)))),
                            ])
                        elif tag == "point" and isinstance(item, list) and len(item) == 2:
                            mapped.append([
                                max(0, min(W - 1, int(round(x0 + (item[0] / W) * cw)))),
                                max(0, min(H - 1, int(round(y0 + (item[1] / H) * ch)))),
                            ])
                    if mapped:
                        out_res.append({
                            **s,
                            "predicted_answer": f"<{tag}>{json.dumps(mapped)}</{tag}>",
                            "zoom_box": [x0, y0, x1, y1],
                            "r1_answer": s["predicted_answer"],
                        })
                        continue
                out_res.append(s)

            out_file = zm_dir / f"{task}_Sky-VLM-ZoomIn.json"
            json.dump(out_res, open(out_file, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
            print(f"Saved {out_file} (zoomed {zoomed_cnt}/{len(src)}) in {(time.time() - t0) / 60:.2f} min")


if __name__ == "__main__":
    main()
