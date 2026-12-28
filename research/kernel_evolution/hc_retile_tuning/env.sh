source /workspace/musa_env.sh
export MUSA_VISIBLE_DEVICES=0
export MTHREADS_VISIBLE_DEVICES=0
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=1
export TMPDIR=/workspace/tmp/hh_$$
mkdir -p "$TMPDIR"
