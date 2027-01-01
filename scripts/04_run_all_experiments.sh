#!/usr/bin/env bash
# End-to-end pipeline: Reproduction + Direction 1 (HighRes / Zoom-In / TTA+Consensus) + Direction 4 (Quantization & Batching)
# Edit the 3 paths below before running!

set -e

SPATIALSKY_ROOT="/root/autodl-tmp/SpatialSKy"
MODELS_DIR="/root/autodl-tmp/models"
OUT_ROOT="/root/autodl-tmp/exp_outputs"

mkdir -p "$OUT_ROOT"

echo "=== [Step 1] Patch upstream metric paths ==="
python3 scripts/02_patch_upstream_paths.py --spatialsky_root "$SPATIALSKY_ROOT"

echo "=== [Step 2] Full Reproduction: Sky-VLM & Qwen2.5-VL-7B (13 tasks x 100) ==="
python3 src/run_single_gpu_eval.py \
    --ckpt_path "$MODELS_DIR/Sky-VLM" \
    --spatialsky_root "$SPATIALSKY_ROOT" \
    --output_dir "$OUT_ROOT/results_skyvlm"

python3 src/run_single_gpu_eval.py \
    --ckpt_path "$MODELS_DIR/Qwen2.5-VL-7B-Instruct" \
    --spatialsky_root "$SPATIALSKY_ROOT" \
    --output_dir "$OUT_ROOT/results_qwen25vl_7b"

bash scripts/03_run_eval_all.sh "$SPATIALSKY_ROOT" "$OUT_ROOT/results_skyvlm" "$OUT_ROOT/eval_skyvlm.log"
bash scripts/03_run_eval_all.sh "$SPATIALSKY_ROOT" "$OUT_ROOT/results_qwen25vl_7b" "$OUT_ROOT/eval_qwen25vl.log"

echo "=== [Step 3] Direction 1: HighRes-2x, Scale-Aware Zoom-In, HFlip TTA & Fusion ==="
python3 src/run_exp1_highres_zoomin.py \
    --ckpt_path "$MODELS_DIR/Sky-VLM" \
    --spatialsky_root "$SPATIALSKY_ROOT" \
    --r1_dir "$OUT_ROOT/results_skyvlm" \
    --output_root "$OUT_ROOT"

python3 src/run_exp1_tta_fusion.py \
    --ckpt_path "$MODELS_DIR/Sky-VLM" \
    --spatialsky_root "$SPATIALSKY_ROOT" \
    --r1_dir "$OUT_ROOT/results_skyvlm" \
    --highres_dir "$OUT_ROOT/results_exp1_highres" \
    --zoomin_dir "$OUT_ROOT/results_exp1_zoomin" \
    --output_dir "$OUT_ROOT/results_exp1_tta"

echo "=== [Step 4] Direction 4: BF16(bs=1/4) vs INT8 vs INT4-NF4 Benchmark ==="
python3 src/run_exp4_quant_speed.py \
    --ckpt_path "$MODELS_DIR/Sky-VLM" \
    --spatialsky_root "$SPATIALSKY_ROOT" \
    --r1_dir "$OUT_ROOT/results_skyvlm" \
    --output_root "$OUT_ROOT"

echo "=== [Step 5] Generate Comparison Figures ==="
python3 src/visualize_results.py \
    --spatialsky_root "$SPATIALSKY_ROOT" \
    --skyvlm_dir "$OUT_ROOT/results_skyvlm" \
    --qwen_dir "$OUT_ROOT/results_qwen25vl_7b" \
    --zoomin_pointing_json "$OUT_ROOT/results_exp1_zoomin/pointing_Sky-VLM-ZoomIn.json" \
    --output_dir "$OUT_ROOT/figures"

echo "ALL EXPERIMENTS FINISHED! Outputs saved in: $OUT_ROOT"
