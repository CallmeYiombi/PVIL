# Run: source scripts/env.sh
# Set PVIL_DATA, PVIL_CACHE or PVIL_CROP_CACHE beforehand to use other locations.

export PVIL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PVIL_DATA="${PVIL_DATA:-$PVIL_ROOT/data}"
export PVIL_CACHE="${PVIL_CACHE:-$PVIL_DATA/cache}"

export HF_HOME="$PVIL_CACHE"
export HF_HUB_CACHE="$PVIL_CACHE/hub"
export TORCH_HOME="$PVIL_CACHE/torch"
export CELLPOSE_LOCAL_MODELS_PATH="$PVIL_CACHE/cellpose"
export JAX_PLATFORMS=cpu

mkdir -p "$CELLPOSE_LOCAL_MODELS_PATH"

if [ -f "$PVIL_ROOT/.venv/bin/activate" ]; then
  source "$PVIL_ROOT/.venv/bin/activate"
fi
