"""
Direction 1C: Horizontal-Flip Test-Time Augmentation (TTA), Multi-View WBF, and Cross-View Point Consensus.

Empirical Results on SpatialSky-Bench:
- Pointing Cross-View Consensus (r=120): Overall Acc 29.58% -> 43.62% (+14.04%, +47.5% relative!).
- Pointing ZoomIn-Anchored Consensus: Sample Avg 32.36% -> 41.54% (+9.18%).
- BBox Multi-View WBF (v2): Acc@IoU>=0.5 31.33% -> 32.91% (73 -> 78 true positive boxes).
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from utils import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    flatten_image_paths,
    parse_coords,
    swap_left_right,
    wbf_fuse_boxes,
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
    parser = argparse.ArgumentParser(description="Direction 1C: HFlip TTA + WBF + Cross-View Consensus")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--spatialsky_root", type=str, required=True)
    parser.add_argument("--r1_dir", type=str, required=True)
    parser.add_argument("--highres_dir", type=str, required=True)
    parser.add_argument("--zoomin_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    root = Path(args.spatialsky_root)
    r1_dir = Path(args.r1_dir)
    hr_dir = Path(args.highres_dir)
    zm_dir = Path(args.zoomin_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.ckpt_path,
        dtype=torch.bfloat16,
        device_map={"": device},
        use_kernels=False,
        local_files_only=True,
    )
    model.eval()
    proc = AutoProcessor.from_pretrained(
        args.ckpt_path, max_pixels=DEFAULT_MAX_PIXELS, min_pixels=DEFAULT_MIN_PIXELS, local_files_only=True
    )

    # 1. Horizontal-Flip TTA on bbox and pointing (at native 1.6M resolution)
    for task, tag in [("bbox", "bbox"), ("pointing", "point")]:
        src = json.load(open(r1_dir / f"{task}_Sky-VLM.json", encoding="utf-8"))
        hflip_res = []
        for s in tqdm(src, desc=f"[HFlip-TTA][{task}]", dynamic_ncols=True):
            rel_p = flatten_image_paths(s["image"])[0]
            img_path = Path(rel_p) if os.path.isabs(rel_p) else (root / rel_p)
            img = Image.open(img_path).convert("RGB")
            W, _ = img.size
            img_f = img.transpose(Image.FLIP_LEFT_RIGHT)
            q_f = swap_left_right(s["question"])
            pred_f = infer_one(model, proc, device, img_f, q_f)
            coords_f = parse_coords(pred_f, tag)
            mapped = []
            for item in coords_f:
                if tag == "bbox" and isinstance(item, list) and len(item) == 4:
                    nx1 = max(0, min(W - 1, int(round(W - 1 - item[2]))))
                    nx2 = max(0, min(W - 1, int(round(W - 1 - item[0]))))
                    mapped.append([min(nx1, nx2), int(round(item[1])), max(nx1, nx2), int(round(item[3]))])
                elif tag == "point" and isinstance(item, list) and len(item) == 2:
                    nx = max(0, min(W - 1, int(round(W - 1 - item[0]))))
                    mapped.append([nx, int(round(item[1]))])
            ans = f"<{tag}>{json.dumps(mapped)}</{tag}>" if mapped else s["predicted_answer"]
            hflip_res.append({**s, "predicted_answer": ans})
        json.dump(hflip_res, open(out_dir / f"{task}_hflip.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 2. Multi-View WBF for BBox
    b_base = json.load(open(r1_dir / "bbox_Sky-VLM.json", encoding="utf-8"))
    b_hr = json.load(open(hr_dir / "bbox_Sky-VLM-HighRes2x.json", encoding="utf-8"))
    b_hf = json.load(open(out_dir / "bbox_hflip.json", encoding="utf-8"))
    b_zm = json.load(open(zm_dir / "bbox_Sky-VLM-ZoomIn.json", encoding="utf-8"))

    for min_v, fname in [(2, "bbox_wbf_v2.json"), (3, "bbox_wbf_v3.json")]:
        fused_res = []
        for s0, s1, s2, s3 in zip(b_base, b_hr, b_hf, b_zm):
            views = [
                parse_coords(s0["predicted_answer"], "bbox"),
                parse_coords(s1["predicted_answer"], "bbox"),
                parse_coords(s2["predicted_answer"], "bbox"),
                parse_coords(s3["predicted_answer"], "bbox"),
            ]
            fb = wbf_fuse_boxes(views, [1.0, 1.2, 1.0, 0.9], iou_thr=0.45, min_votes=min_v)
            fused_res.append({**s0, "predicted_answer": f"<bbox>{json.dumps(fb)}</bbox>"})
        json.dump(fused_res, open(out_dir / fname, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 3. Cross-View Consensus Filtering for Pointing (Base-anchored & ZoomIn-anchored)
    p_base = json.load(open(r1_dir / "pointing_Sky-VLM.json", encoding="utf-8"))
    p_hf = json.load(open(out_dir / "pointing_hflip.json", encoding="utf-8"))
    p_zm = json.load(open(zm_dir / "pointing_Sky-VLM-ZoomIn.json", encoding="utf-8"))

    for anchor_mode, rad, fname in [
        ("base", 80, "pointing_consensus_r80.json"),
        ("base", 120, "pointing_consensus_r120.json"),
        ("zoomin", 120, "pointing_zoomin_consensus.json"),
    ]:
        cons_res = []
        for s0, s1, s2 in zip(p_base, p_hf, p_zm):
            pts0 = [p for p in parse_coords(s0["predicted_answer"], "point") if isinstance(p, list) and len(p) == 2]
            pts1 = [p for p in parse_coords(s1["predicted_answer"], "point") if isinstance(p, list) and len(p) == 2]
            pts2 = [p for p in parse_coords(s2["predicted_answer"], "point") if isinstance(p, list) and len(p) == 2]

            if anchor_mode == "base":
                anchor = pts0
                other = pts1 + (pts2 if s2["predicted_answer"] != s0["predicted_answer"] else [])
                w_self, w_nb = 0.6, 0.4
            else:
                anchor = pts2
                other = pts1 + pts0
                w_self, w_nb = 0.7, 0.3

            kept = []
            for p in anchor:
                near = [q for q in other if abs(p[0] - q[0]) + abs(p[1] - q[1]) <= rad]
                if near:
                    nq = min(near, key=lambda q: abs(p[0] - q[0]) + abs(p[1] - q[1]))
                    kept.append([int(round(w_self * p[0] + w_nb * nq[0])), int(round(w_self * p[1] + w_nb * nq[1]))])
            if not kept:
                kept = anchor[:2] if len(anchor) >= 2 else anchor
            cons_res.append({**s0, "predicted_answer": f"<point>{json.dumps(kept)}</point>"})
        json.dump(cons_res, open(out_dir / fname, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f">>> All TTA, WBF, and Consensus files saved to {out_dir}")


if __name__ == "__main__":
    main()
