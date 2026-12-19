set -eu
cd "$(dirname "$0")"
mkdir -p .work/scratch .work/torch .work/cuda
export TMPDIR="$PWD/.work/scratch" HF_HOME="$PWD/.work/hf" HF_HUB_OFFLINE=1
export TORCH_HOME="$PWD/.work/torch" CUDA_CACHE_PATH="$PWD/.work/cuda"
export XDG_CACHE_HOME="$PWD/.work/cache" TORCHINDUCTOR_CACHE_DIR="$PWD/.work/torch"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=114514
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
for dest in results repeat
do
    .venv/bin/python -u finetune.py "$dest"
done
