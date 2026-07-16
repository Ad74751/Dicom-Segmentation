#!/bin/bash
set -e

echo "========================================"
echo "  Setting up TMJ Segmentation Project"
echo "========================================"

# Check for python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed or not in PATH."
    echo "Please install Python 3.10+ and try again."
    exit 1
fi

# Check for uv
if command -v uv &> /dev/null; then
    UV_CMD="uv"
elif [ -f "$HOME/.local/bin/uv" ]; then
    UV_CMD="$HOME/.local/bin/uv"
else
    echo "uv not found. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    if [ -f "$HOME/.local/bin/uv" ]; then
        UV_CMD="$HOME/.local/bin/uv"
    else
        echo "ERROR: uv installation failed."
        exit 1
    fi
fi

echo "Creating virtual environment..."
$UV_CMD venv

echo "Installing PyTorch with CUDA support..."
$UV_CMD pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 || {
    echo "WARNING: Failed to install PyTorch with CUDA. Retrying default/CPU version..."
    $UV_CMD pip install torch torchvision torchaudio
}

echo "Installing other dependencies from requirements.txt..."
if [ -f "requirements.txt" ]; then
    $UV_CMD pip install -r requirements.txt
else
    echo "WARNING: requirements.txt not found, installing key packages..."
    $UV_CMD pip install numpy nibabel SimpleITK scipy scikit-image matplotlib tqdm pandas
fi

echo "Installing GUI and download dependencies..."
$UV_CMD pip install PyQt5 pyqtgraph PyOpenGL gdown


echo "========================================"
echo "  SETUP COMPLETED SUCCESSFULLY!"
echo "========================================"
echo "  To start the GUI app, run: .venv/bin/python gui_app.py"
echo "========================================"
