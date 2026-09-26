#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/net/cremi/abennabi/espaces/travail/trdp/SwinUNETR"
PYTHON_VERSION="3.10"
VENV_DIR="$PROJECT_DIR/.venv310"
DATA_DIR="/net/cremi/abennabi/espaces/travail/trdp/SwinUNETR/data/brats2024"
BOOTSTRAP_DIR=""

cleanup() {
    if [ -n "$BOOTSTRAP_DIR" ] && [ -d "$BOOTSTRAP_DIR" ]; then
        rm -rf -- "$BOOTSTRAP_DIR"
    fi
}
trap cleanup EXIT

echo "=== Project directory ==="
cd "$PROJECT_DIR"
pwd

echo "=== Prepare Python $PYTHON_VERSION ==="
if [ -x "$VENV_DIR/bin/python" ]; then
    EXISTING_VERSION="$($VENV_DIR/bin/python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    if [ "$EXISTING_VERSION" != "$PYTHON_VERSION" ]; then
        echo "Error: $VENV_DIR uses Python $EXISTING_VERSION; expected $PYTHON_VERSION." >&2
        echo "Move or remove that environment, then rerun setup.sh." >&2
        exit 1
    fi
    echo "Reusing compatible environment: $VENV_DIR"
else
    if command -v uv >/dev/null 2>&1; then
        UV_BIN="$(command -v uv)"
    elif [ -x "$PROJECT_DIR/.venv/bin/uv" ]; then
        UV_BIN="$PROJECT_DIR/.venv/bin/uv"
    else
        echo "uv is not installed; installing a temporary bootstrap copy."
        BOOTSTRAP_DIR="$(mktemp -d /tmp/swinunetr-uv.XXXXXX)"
        python3 -m venv "$BOOTSTRAP_DIR"
        "$BOOTSTRAP_DIR/bin/python" -m pip install --upgrade pip uv
        UV_BIN="$BOOTSTRAP_DIR/bin/uv"
    fi

    "$UV_BIN" python install "$PYTHON_VERSION"
    "$UV_BIN" venv --seed --python "$PYTHON_VERSION" "$VENV_DIR"
fi

echo "=== Activate virtual environment ==="
source "$VENV_DIR/bin/activate"
python --version

python - <<'PY'
import sys

if sys.version_info[:2] != (3, 10):
    raise RuntimeError(f"Expected Python 3.10, got {sys.version}")
PY

echo "=== Upgrade pip ==="
python -m pip install --upgrade pip setuptools wheel

echo "=== Install PyTorch with CUDA support ==="
python -m pip install torch torchvision torchaudio

echo "=== Install project dependencies ==="
if [ -f requirements.txt ]; then
    python -m pip install -r requirements.txt
else
    echo "requirements.txt not found." >&2
    exit 1
fi

echo "=== Verify MONAI import ==="
python - <<'PY'
import monai
import torch

print("MONAI version:", monai.__version__)
print("PyTorch version:", torch.__version__)
PY

echo "=== Check GPU ==="
nvidia-smi

echo "=== Verify PyTorch GPU access ==="
python - <<'PY'
import torch

print("PyTorch version:", torch.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("PyTorch cannot access the NVIDIA GPU.")

print("GPU:", torch.cuda.get_device_name(0))
print(
    "VRAM:",
    round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
    "GB"
)

x = torch.randn(1024, 1024, device="cuda")
y = x @ x

print("GPU test passed:", y.device)
PY

echo "=== Install AWS CLI ==="
python -m pip install awscli

echo "=== Create data directory ==="
mkdir -p "$DATA_DIR"

echo
echo "=========================================="
echo "Setup complete."
echo
echo "Project:"
echo "$PROJECT_DIR"
echo
echo "Environment:"
echo "$VENV_DIR"
echo
echo "Data:"
echo "$DATA_DIR"
echo
echo "Activate with:"
echo "source $VENV_DIR/bin/activate"
echo "=========================================="
