"""
Generate publication-grade side-by-side comparison figures (triptychs):
1. Baseline Reproduction: GT vs Qwen2.5-VL-7B vs Sky-VLM (BBox, Pointing, FreeSpace, Tiny Sedan Failure).
2. Direction 1 Improvement: GT vs Baseline Sky-VLM (0%) vs Scale-Aware Zoom-In (100%) with cyan crop ROI.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from PIL import Image, ImageDraw

from utils import box_iou, flatten_image_paths, parse_coords


def draw_triptych(
    img_path: Path,
    panel_specs: list,
    title: str,
    save_path: Path,
    target_size: int = 720,
) -> None:
    """
    panel_specs: list of (banner_text, draw_callback(pil_img))
    """
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    scale = target_size / max(w, h)
    nw, nh = int(w * scale), int(h * scale)

    panels = []
    for label, fn in panel_specs:
        p = im.copy()
        fn(p)
        p = p.resize((nw, nh), Image.LANCZOS)
        canvas = Image.new("RGB", (nw, nh + 42), (11, 37, 69))
        canvas.paste(p, (0, 42))
        ImageDraw.Draw(canvas).text((12, 12), label, fill=(255, 255, 255))
        panels.append(canvas)

    gap = 12
    full = Image.new("RGB", (nw * len(panels) + gap * (len(panels) - 1), nh + 82), (245, 248, 252))
    ImageDraw.Draw(full).text((14, 10), title[:120], fill=(11, 37, 69))
    for i, pan in enumerate(panels):
        full.paste(pan, (i * (nw + gap), 40))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    full.save(save_path, quality=92)
    print(f"Saved: {save_path}")


def _draw_boxes(boxes, color):
    def _fn(im):
        d = ImageDraw.Draw(im)
        for b in boxes:
            if isinstance(b, list) and len(b) == 4:
                d.rectangle(b, outline=color, width=10)
    return _fn


def _draw_points(pts, color, zoom_box=None):
    def _fn(im):
        d = ImageDraw.Draw(im)
        if zoom_box and len(zoom_box) == 4:
            d.rectangle(zoom_box, outline=(0, 210, 255), width=8)
        for pt in pts:
            if isinstance(pt, list) and len(pt) == 2:
                d.ellipse([pt[0] - 24, pt[1] - 24, pt[0] + 24, pt[1] + 24], fill=color, outline=(255, 255, 255), width=5)
    return _fn


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize SpatialSky Reproduction & Optimization Results")
    parser.add_argument("--spatialsky_root", type=str, required=True)
    parser.add_argument("--skyvlm_dir", type=str, required=True)
    parser.add_argument("--qwen_dir", type=str, required=True)
    parser.add_argument("--zoomin_pointing_json", type=str, default=None, help="Optional Zoom-In pointing JSON for 0%->100% plots")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    root = Path(args.spatialsky_root)
    sky_dir = Path(args.skyvlm_dir)
    qwn_dir = Path(args.qwen_dir)
    out_dir = Path(args.output_dir)

    def resolve_img(sample):
        rel = flatten_image_paths(sample["image"])[0]
        return Path(rel) if os.path.isabs(rel) else (root / rel)

    # 1. BBox contrast case
    sky_box = json.load(open(sky_dir / "bbox_Sky-VLM.json", encoding="utf-8"))
    qwn_box = json.load(open(qwn_dir / "bbox_Qwen2.5-VL-7B-Instruct.json", encoding="utf-8"))
    for s, q in zip(sky_box, qwn_box):
        gt = parse_coords(s["ground_truth"], "bbox")
        sp = parse_coords(s["predicted_answer"], "bbox")
        qp = parse_coords(q["predicted_answer"], "bbox")
        if len(gt) == 1 and len(sp) == 1 and box_iou(gt[0], sp[0]) > 0.7 and max([box_iou(gt[0], x) for x in qp], default=0.0) < 0.2:
            q_short = s["question"].split("object:")[-1].split("Return")[0].strip()
            draw_triptych(
                resolve_img(s),
                [
                    ("Ground Truth (Green)", _draw_boxes(gt, (0, 220, 90))),
                    ("Qwen2.5-VL-7B Base (Red)", _draw_boxes(qp, (230, 40, 40))),
                    ("Sky-VLM (Orange)", _draw_boxes(sp, (255, 140, 0))),
                ],
                f"BBox Case | {q_short}",
                out_dir / "vis_bbox_compare.png",
            )
            break

    # 2. Pointing success + Tiny Sedan failure case
    sky_pt = json.load(open(sky_dir / "pointing_Sky-VLM.json", encoding="utf-8"))
    qwn_pt = json.load(open(qwn_dir / "pointing_Qwen2.5-VL-7B-Instruct.json", encoding="utf-8"))
    done_ok, done_fail = False, False
    for s, q in zip(sky_pt, qwn_pt):
        gt = parse_coords(s["ground_truth"], "point")
        sp = parse_coords(s["predicted_answer"], "point")
        qp = parse_coords(q["predicted_answer"], "point")
        ql = s["question"].lower()
        q_short = s["question"].split("object:")[-1].split("The answer")[0].strip()
        if not done_ok and any(k in ql for k in ["airstrip", "river", "road"]) and len(sp) >= 3 and len(gt) >= 3:
            draw_triptych(
                resolve_img(s),
                [
                    ("Ground Truth (Green)", _draw_points(gt, (0, 220, 90))),
                    ("Qwen2.5-VL-7B Base (Red)", _draw_points(qp, (230, 40, 40))),
                    ("Sky-VLM (Orange)", _draw_points(sp, (255, 140, 0))),
                ],
                f"Pointing Success | {q_short}",
                out_dir / "vis_pointing_success.png",
            )
            done_ok = True
        if not done_fail and "sedan" in ql and len(gt) >= 1:
            draw_triptych(
                resolve_img(s),
                [
                    ("Ground Truth (Green)", _draw_points(gt, (0, 220, 90))),
                    ("Qwen2.5-VL-7B Base (Red)", _draw_points(qp, (230, 40, 40))),
                    ("Sky-VLM (Orange)", _draw_points(sp, (255, 140, 0))),
                ],
                f"Failure Case (Tiny Sedan 0%) | {q_short}",
                out_dir / "vis_failure_sedan.png",
            )
            done_fail = True

    # 3. FreeSpace contrast case
    sky_fs = json.load(open(sky_dir / "freespace_Sky-VLM.json", encoding="utf-8"))
    qwn_fs = json.load(open(qwn_dir / "freespace_Qwen2.5-VL-7B-Instruct.json", encoding="utf-8"))
    for s, q in zip(sky_fs, qwn_fs):
        gt = parse_coords(s["ground_truth"], "point")
        sp = parse_coords(s["predicted_answer"], "point")
        qp = parse_coords(q["predicted_answer"], "point")
        if len(sp) >= 3 and len(gt) >= 3:
            draw_triptych(
                resolve_img(s),
                [
                    ("Ground Truth (Green)", _draw_points(gt, (0, 220, 90))),
                    ("Qwen2.5-VL-7B Base (Red)", _draw_points(qp, (230, 40, 40))),
                    ("Sky-VLM (Orange)", _draw_points(sp, (255, 140, 0))),
                ],
                f"FreeSpace Case | {s['question'].split('Return')[0].strip()[-85:]}",
                out_dir / "vis_freespace_compare.png",
            )
            break

    # 4. Optional: Scale-Aware Zoom-In 0% -> 100% win plots
    if args.zoomin_pointing_json and Path(args.zoomin_pointing_json).exists():
        sys.path.insert(0, str(root))
        from metric.point import PointingQAEvaluator

        ev = PointingQAEvaluator(str(root / "UAVScenes" / "interval5_CAM_label"))
        zoom_pt = json.load(open(args.zoomin_pointing_json, encoding="utf-8"))
        wins = []
        for idx, (sb, sz) in enumerate(zip(sky_pt, zoom_pt)):
            if "zoom_box" not in sz:
                continue
            rb = ev.evaluate_single_sample(sb)
            rz = ev.evaluate_single_sample(sz)
            ab = rb.get("accuracy", 0.0) if rb.get("success") else 0.0
            az = rz.get("accuracy", 0.0) if rz.get("success") else 0.0
            if az > ab + 0.35:
                wins.append((az - ab, idx, ab, az, sb, sz))
        wins.sort(key=lambda x: -x[0])
        for rank, (_, idx, ab, az, sb, sz) in enumerate(wins[:2]):
            gt = parse_coords(sb["ground_truth"], "point")
            pb = parse_coords(sb["predicted_answer"], "point")
            pz = parse_coords(sz["predicted_answer"], "point")
            zb = sz["zoom_box"]
            q_short = sb["question"].split("object:")[-1].split("The answer")[0].strip()
            draw_triptych(
                resolve_img(sb),
                [
                    ("Ground Truth (Green)", _draw_points(gt, (0, 215, 90))),
                    (f"Baseline Sky-VLM (Acc: {ab * 100:.0f}%)", _draw_points(pb, (235, 50, 50), zoom_box=zb)),
                    (f"Ours Scale-Aware Zoom-In (Acc: {az * 100:.0f}%)", _draw_points(pz, (255, 145, 0), zoom_box=zb)),
                ],
                f"Zoom-In Win #{rank + 1} | {q_short} (Cyan box = Adaptive Crop ROI)",
                out_dir / f"vis_zoomin_win_{rank + 1}.png",
            )


if __name__ == "__main__":
    main()
