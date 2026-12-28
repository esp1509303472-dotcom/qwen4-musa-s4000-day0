#!/usr/bin/env bash
# Base environment for Moore Threads MUSA 5.2.0 (vLLM image v0.32.0-amd64-qy-musa5.2.0).
# Usage: source scripts/musa_env.sh

export MTHREADS_VISIBLE_DEVICES="${MTHREADS_VISIBLE_DEVICES:-0,1,2,3}"
export MUSA_VISIBLE_DEVICES="${MUSA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

export MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
export MPI_DIR="${MPI_DIR:-/usr/local/openmpi}"
export MKLROOT="${MKLROOT:-/opt/intel/oneapi/mkl}"
export PATH="${MUSA_HOME}/bin:${MUSA_HOME}/mudnn/bin:${MUSA_HOME}/mudnn_bench/bin:${MUSA_HOME}/mccl_test:${MPI_DIR}/bin:${PATH}"
export LD_LIBRARY_PATH="${MKLROOT}/lib/intel64:/lib64:/usr/lib:/usr/lib/x86_64-linux-gnu:${MUSA_HOME}/lib:${MPI_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export CPATH="${MKLROOT}/include:${MPI_DIR}/include${CPATH:+:${CPATH}}"
export LIBRARY_PATH="${MKLROOT}/lib/intel64${LIBRARY_PATH:+:${LIBRARY_PATH}}"

export TORCH_MUSA_ARCH_LIST="${TORCH_MUSA_ARCH_LIST:-22}"
export MUSAMAPPING_PATH="${MUSAMAPPING_PATH:-${MUSA_HOME}/tools/musamapping}"
export MUTLASS_PATH="${MUTLASS_PATH:-${MUSA_HOME}/tools/mutlass}"
export VLLM_NCCL_SO_PATH="${VLLM_NCCL_SO_PATH:-${MUSA_HOME}/lib/libmccl.so}"
export VLLM_KEEP_ALIVE_ON_ENGINE_DEATH=0
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_USE_DEEP_GEMM_E8M0=0
export LANG="${LANG:-C.UTF-8}"
