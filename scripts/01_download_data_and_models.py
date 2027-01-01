"""
Resumable downloader for UAVScenes (interval=5 RGB & labels only) and Qwen2.5-VL / Sky-VLM weights.
Skips unused LIDAR_label and 3D mesh archives to save ~50 GB of disk space.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download minimal UAVScenes subset & VLM checkpoints")
    parser.add_argument("--spatialsky_root", type=str, required=True, help="Cloned SpatialSKy repository path")
    parser.add_argument("--models_dir", type=str, required=True, help="Directory to store downloaded model checkpoints")
    parser.add_argument("--endpoint", type=str, default="https://hf-mirror.com", help="Hugging Face endpoint / mirror")
    parser.add_argument("--skip_qwen_base", action="store_true", help="Only download llxs/Sky-VLM (skip Qwen2.5-VL-7B base)")
    args = parser.parse_args()

    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

    uav_dir = Path(args.spatialsky_root) / "UAVScenes"
    uav_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download ONLY interval5_CAM_label.zip (~1.5GB) & interval5_CAM_LIDAR.zip (~28.7GB)
    for fname in ["interval5_CAM_label.zip", "interval5_CAM_LIDAR.zip"]:
        folder_name = fname.replace(".zip", "")
        if (uav_dir / folder_name).exists():
            print(f"[Skip] {uav_dir / folder_name} already extracted.")
            continue
        print(f">>> Downloading dataset archive: {fname}")
        zip_path = hf_hub_download(
            repo_id="sijieaaa/UAVScenes",
            repo_type="dataset",
            filename=fname,
            local_dir=str(uav_dir),
            endpoint=args.endpoint,
        )
        print(f">>> Extracting {zip_path} and removing archive to save disk...")
        subprocess.run(["unzip", "-q", "-o", zip_path, "-d", str(uav_dir)], check=True)
        os.remove(zip_path)

    # 2. Download Model Checkpoints
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    repos = [("llxs/Sky-VLM", "Sky-VLM")]
    if not args.skip_qwen_base:
        repos.insert(0, ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B-Instruct"))

    for repo_id, local_name in repos:
        target = models_dir / local_name
        print(f">>> Downloading / resuming model: {repo_id} -> {target}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            endpoint=args.endpoint,
            max_workers=8,
        )
        print(f">>> Finished: {local_name}")


if __name__ == "__main__":
    main()
