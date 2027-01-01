#!/usr/bin/env bash
# Fault-tolerant full evaluator for SpatialSky-Bench (12 offline tasks + optional Landing API)
# Usage: bash scripts/03_run_eval_all.sh <SPATIALSKY_ROOT> <RESULTS_DIR> <LOG_FILE>

set -u

SPATIALSKY_ROOT="${1:?Usage: $0 <SPATIALSKY_ROOT> <RESULTS_DIR> <LOG_FILE>}"
RESULTS_DIR="${2:?Missing RESULTS_DIR}"
LOG_FILE="${3:?Missing LOG_FILE}"
LABEL_DIR="${SPATIALSKY_ROOT}/UAVScenes/interval5_CAM_label"

cd "${SPATIALSKY_ROOT}/metric" || exit 1

echo "========================================" | tee "$LOG_FILE"
echo "EVALUATING: $RESULTS_DIR" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

for f in "$RESULTS_DIR"/*.json; do
    fname=$(basename "$f")
    echo "" | tee -a "$LOG_FILE"
    echo ">>> [$fname]" | tee -a "$LOG_FILE"
    case "$fname" in
        color*|distance*|height*|reverse*|spatial*|count*)
            python3 choose.py --file "$f" 2>&1 | tee -a "$LOG_FILE" || true ;;
        single*|multi*)
            python3 txt.py --file "$f" 2>&1 | tee -a "$LOG_FILE" || true ;;
        bbox*)
            python3 box.py --file "$f" 2>&1 | tee -a "$LOG_FILE" || true ;;
        pointing*)
            python3 point.py --file "$f" --label_dir "$LABEL_DIR" 2>&1 | tee -a "$LOG_FILE" || true ;;
        freespace*)
            python3 freespace.py --file "$f" 2>&1 | tee -a "$LOG_FILE" || true ;;
        function*)
            python3 function.py --file "$f" 2>&1 | tee -a "$LOG_FILE" || true ;;
        landing*)
            echo "[Note] landing.py requires API_KEY in metric/landing.py; configure it to run GPT judge." | tee -a "$LOG_FILE" ;;
    esac
done

echo "" | tee -a "$LOG_FILE"
echo "Evaluation complete! Log saved to: $LOG_FILE" | tee -a "$LOG_FILE"
