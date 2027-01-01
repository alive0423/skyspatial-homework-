"""Shared utilities for SpatialSky evaluation, coordinate parsing, TTA, and WBF fusion."""

from __future__ import annotations

import json
import re
from typing import Any, List, Sequence, Tuple


BENCHMARK_FILES = [
    "pointing.json",
    "freespace.json",
    "color.json",
    "counting.json",
    "distance.json",
    "height.json",
    "bbox.json",
    "function.json",
    "landing.json",
    "reverse.json",
    "single_image_caption.json",
    "spatial.json",
    "multi_image_caption.json",
]

DEFAULT_MAX_PIXELS = 1605632
DEFAULT_MIN_PIXELS = 256 * 28 * 28


def flatten_image_paths(val: Any) -> List[str]:
    """Safely flatten image path fields that may be str, list[str], or nested lists."""
    if isinstance(val, str):
        return [val] if val else []
    if isinstance(val, list):
        out: List[str] = []
        for item in val:
            out.extend(flatten_image_paths(item))
        return out
    return []


def parse_coords(text: str, tag: str) -> List[List[float]]:
    """Extract coordinate lists wrapped in <bbox>...</bbox> or <point>...</point>."""
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text or "", re.S)
    if not match:
        return []
    try:
        raw = json.loads(match.group(1).replace("'", '"'))
        if isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], (int, float)):
            return [raw]
        return raw if isinstance(raw, list) else []
    except Exception:
        return []


def box_iou(b1: Sequence[float], b2: Sequence[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] axis-aligned bounding boxes."""
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    area2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / (area1 + area2 - inter + 1e-6)


def clean_position_phrase(question: str) -> str:
    """Remove global spatial qualifiers (e.g., 'in the top-right corner') for zoomed-in ROI prompts."""
    patterns = [
        r"\s+located\s+in\s+the\s+[a-z\-\s]+?(area|corner|side|center|middle|part|region)",
        r"\s+in\s+the\s+(top|bottom|left|right|upper|lower|center|middle)[a-z\-\s]*?(area|corner|side|center|middle|part|region)",
        r"\s+on\s+the\s+(left|right|top|bottom)[a-z\-\s]*?(side|area|corner|part)",
        r"\s+at\s+the\s+(top|bottom|left|right|center)[a-z\-\s]*?(center|corner|area|side|part)?",
    ]
    cleaned = question
    for pat in patterns:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def swap_left_right(text: str) -> str:
    """Swap 'left' and 'right' tokens safely for horizontal-flip test-time augmentation."""
    tmp = re.sub(r"\bleft\b", "__TMP_RIGHT__", text, flags=re.IGNORECASE)
    tmp = re.sub(r"\bright\b", "left", tmp, flags=re.IGNORECASE)
    return tmp.replace("__TMP_RIGHT__", "right")


def compute_crop_box(cx: float, cy: float, width: int, height: int, scale: float = 0.40) -> Tuple[int, int, int, int]:
    """Compute an aspect-ratio-preserving crop box [x0, y0, x1, y1] clamped inside [0, W] x [0, H]."""
    cw, ch = int(round(width * scale)), int(round(height * scale))
    x0 = max(0, min(width - cw, int(round(cx - cw / 2.0))))
    y0 = max(0, min(height - ch, int(round(cy - ch / 2.0))))
    return x0, y0, x0 + cw, y0 + ch


def wbf_fuse_boxes(
    view_boxes_list: List[List[List[float]]],
    weights: Sequence[float],
    iou_thr: float = 0.45,
    min_votes: int = 2,
) -> List[List[int]]:
    """Multi-view Weighted Boxes Fusion (WBF) with cross-view consensus voting."""
    clusters = []  # each cluster: list of (box, weight, view_id)
    for vid, (boxes, w) in enumerate(zip(view_boxes_list, weights)):
        for b in boxes:
            if not (isinstance(b, list) and len(b) == 4):
                continue
            norm_b = [min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])]
            best_ci, best_iou = -1, iou_thr
            for ci, cl in enumerate(clusters):
                w_sum = sum(x[1] for x in cl)
                mean_b = [sum(x[0][k] * x[1] for x in cl) / w_sum for k in range(4)]
                ov = box_iou(norm_b, mean_b)
                if ov > best_iou:
                    best_iou, best_ci = ov, ci
            if best_ci >= 0:
                clusters[best_ci].append((norm_b, w, vid))
            else:
                clusters.append([(norm_b, w, vid)])

    fused = []
    for cl in clusters:
        distinct_views = len({x[2] for x in cl})
        if distinct_views >= min_votes:
            w_sum = sum(x[1] for x in cl)
            fb = [int(round(sum(x[0][k] * x[1] for x in cl) / w_sum)) for k in range(4)]
            fused.append((w_sum, fb))

    fused.sort(key=lambda item: -item[0])
    if fused:
        return [item[1] for item in fused]
    # Safe fallback to primary view predictions
    return [[int(round(v)) for v in b] for b in view_boxes_list[0] if isinstance(b, list) and len(b) == 4]
