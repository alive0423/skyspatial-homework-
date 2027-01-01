"""
Patch hardcoded internal server paths in upstream `SpatialSKy/metric/point.py` and `metric/function.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

OLD_PATH = "/e2e-data/evad-tech-vla/lingfeng/UAVScenes/interval5_CAM_label"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix hardcoded label_dir paths in upstream metric scripts")
    parser.add_argument("--spatialsky_root", type=str, required=True)
    args = parser.parse_args()

    root = Path(args.spatialsky_root).resolve()
    new_path = str(root / "UAVScenes" / "interval5_CAM_label")

    for rel in ["metric/point.py", "metric/function.py"]:
        fpath = root / rel
        if not fpath.exists():
            print(f"[Skip] Not found: {fpath}")
            continue
        content = fpath.read_text(encoding="utf-8")
        if OLD_PATH in content:
            fpath.write_text(content.replace(OLD_PATH, new_path), encoding="utf-8")
            print(f"[Patched] {fpath} -> {new_path}")
        else:
            print(f"[OK] Already patched or clean: {fpath}")


if __name__ == "__main__":
    main()
