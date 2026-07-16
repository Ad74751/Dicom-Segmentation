#!/bin/bash
set -e

echo "========================================"
echo "  TMJ SEGMENTATION PIPELINE"
echo "  Attention U-Net 2D + 10 epochs"
echo "========================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"

if [ ! -f "$VENV_PYTHON" ]; then
    echo "ERROR: Virtual environment not found at $VENV_PYTHON"
    echo "Please run: ./setup.sh first."
    exit 1
fi

cd "$SCRIPT_DIR"

# --force flag: full clean re-run
if [ "$1" = "--force" ]; then
    echo ""
    echo "[FORCE] Full clean rebuild..."
    rm -rf data/processed models results stl_files comparison data/_temp_extract __pycache__
fi

mkdir -p data/processed models results

echo ""
echo "========================================"
echo "STEP 1/5: Data Preparation"
echo "========================================"
"$VENV_PYTHON" prepare_data.py

echo ""
echo "========================================"
echo "STEP 2/5: Training (10 epochs)"
echo "========================================"
if [ "$1" = "--force" ]; then
    "$VENV_PYTHON" train.py 10 --force
else
    "$VENV_PYTHON" train.py 10
fi

echo ""
echo "========================================"
echo "STEP 3/5: Prediction and Volume Calculation"
echo "========================================"
"$VENV_PYTHON" predict_and_volume.py

echo ""
echo "========================================"
echo "STEP 4/5: STL File Generation"
echo "========================================"
"$VENV_PYTHON" masks_to_stl.py

echo ""
echo "========================================"
echo "STEP 5/5: Comparison Visuals"
echo "========================================"
"$VENV_PYTHON" compare_visual.py

echo ""
echo "========================================"
echo "  PIPELINE COMPLETED SUCCESSFULLY!"
echo "========================================"
echo "  Results: results/tmj_volumes.csv"
echo "  Model:   models/best_model.pth"
echo "  STLs:    stl_files/"
echo "  Visuals: comparison/"
echo "========================================"
