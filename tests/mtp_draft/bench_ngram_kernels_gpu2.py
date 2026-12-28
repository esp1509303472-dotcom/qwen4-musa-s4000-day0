"""GPU2 microbench: vLLM ngram_gpu Triton scan/finalize kernels over
req_states.all_token_ids.gpu (full 40960 context vs L=2048)."""
from __future__ import annotations
import torch
from vllm.triton_utils import triton
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import (
    _ngram_scan_kernel, _ngram_finalize_kernel,
)
DEV = torch.device("musa:0")
def bench(fn, warmup=5, iters=50):
    for _ in range(warmup): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e)/iters
def run(L, R=64, K=3, min_n=2, max_n=5, block_l=256, n_blocks=None):
    torch.manual_seed(0)
    token_ids = torch.randint(0, 248320, (R, L), dtype=torch.int32, device=DEV)
    # make some repeats to trigger matches
    token_ids[:, 100:110] = token_ids[:, L-10:L]
    idx_mapping = torch.arange(R, dtype=torch.int64, device=DEV)
    total_len = torch.full((R,), L, dtype=torch.int32, device=DEV)
    num_sampled = torch.ones(R, dtype=torch.int32, device=DEV)
    last_sampled = token_ids[:, -1].to(torch.int64)
    if n_blocks is None:
        n_blocks = triton.cdiv(L, block_l)
    scratch = torch.zeros((R, n_blocks), dtype=torch.int64, device=DEV)
    drafts = torch.zeros((R, K), dtype=torch.int64, device=DEV)
    def call():
        _ngram_scan_kernel[(R, n_blocks)](
            token_ids, token_ids.stride(0), idx_mapping, total_len, num_sampled,
            scratch, scratch.stride(0), L, min_n, max_n, max(1, triton.next_power_of_2(max_n)), block_l,
            num_warps=4, num_stages=2,
        )
        _ngram_finalize_kernel[(R,)](
            token_ids, token_ids.stride(0), idx_mapping, total_len, num_sampled,
            last_sampled, scratch, scratch.stride(0), drafts, L, n_blocks, K,
            max(1, triton.next_power_of_2(K)), max(1, triton.next_power_of_2(n_blocks)),
            num_warps=2, num_stages=1,
        )
    call(); torch.musa.synchronize()
    ms = bench(call)
    print(f"L={L} R={R} blocks={n_blocks} block_l={block_l} min_n={min_n} max_n={max_n}: {ms:.3f} ms ({ms*1000:.1f} us) drafts0={drafts[0].tolist()}")
if __name__ == "__main__":
    run(40960, block_l=256)
    run(2048, block_l=128)
    run(1024, block_l=128)
    run(512, block_l=64)
