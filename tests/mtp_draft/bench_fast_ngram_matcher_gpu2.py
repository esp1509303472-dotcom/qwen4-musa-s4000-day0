"""Prototype bounded-window GPU Triton n-gram/suffix matcher for hybrid k=3."""
from __future__ import annotations
import torch
from vllm.triton_utils import tl, triton

@triton.jit
def _fast_suffix_next_kernel(
    token_ids_ptr, token_ids_stride,
    idx_mapping_ptr, total_len_ptr, num_sampled_ptr, last_sampled_ptr,
    out_token_ptr, out_valid_ptr,
    MAX_L, WINDOW: tl.constexpr, MIN_N: tl.constexpr, MAX_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0)
    req = tl.load(idx_mapping_ptr + b)
    seq_len = tl.load(total_len_ptr + req)
    num_sampled = tl.load(num_sampled_ptr + b)
    last_tok = tl.load(last_sampled_ptr + req)
    # Default fallback
    best_score = tl.zeros((), dtype=tl.int64)
    # Load suffix tokens (last MAX_N tokens) into scalars
    suf_po2 = 8
    suf = tl.arange(0, 8)
    suf_pos = seq_len - MAX_N + suf
    suf_mask = (suf < MAX_N) & (suf_pos >= 0) & (suf_pos < seq_len)
    suffix = tl.load(token_ids_ptr + req.to(tl.int64) * token_ids_stride + suf_pos,
                     mask=suf_mask, other=-1).to(tl.int32)
    start_pos = tl.maximum(seq_len - WINDOW, 0)
    end_pos = seq_len - MIN_N - 1
    Lp1 = MAX_L + 1
    row = req.to(tl.int64) * token_ids_stride
    pos0 = start_pos
    while pos0 <= end_pos:
        p = pos0 + tl.arange(0, BLOCK_L)
        in_range = p < seq_len
        t0 = tl.load(token_ids_ptr + row + p + 0, mask=in_range & (p + 0 < seq_len), other=-2).to(tl.int32)
        t1 = tl.load(token_ids_ptr + row + p + 1, mask=in_range & (p + 1 < seq_len), other=-2).to(tl.int32)
        t2 = tl.load(token_ids_ptr + row + p + 2, mask=in_range & (p + 2 < seq_len), other=-2).to(tl.int32)
        t3 = tl.load(token_ids_ptr + row + p + 3, mask=in_range & (p + 3 < seq_len), other=-2).to(tl.int32)
        t4 = tl.load(token_ids_ptr + row + p + 4, mask=in_range & (p + 4 < seq_len), other=-2).to(tl.int32)
        s0 = tl.sum(tl.where(tl.arange(0,8)==0, suffix, 0))
        s1 = tl.sum(tl.where(tl.arange(0,8)==1, suffix, 0))
        s2 = tl.sum(tl.where(tl.arange(0,8)==2, suffix, 0))
        s3 = tl.sum(tl.where(tl.arange(0,8)==3, suffix, 0))
        s4 = tl.sum(tl.where(tl.arange(0,8)==4, suffix, 0))
        v5 = p <= seq_len - 6
        v4 = p <= seq_len - 5
        v3 = p <= seq_len - 4
        v2 = p <= seq_len - 3
        m5 = v5 & (t0==s0) & (t1==s1) & (t2==s2) & (t3==s3) & (t4==s4)
        m4 = v4 & (t0==s1) & (t1==s2) & (t2==s3) & (t3==s4)
        m3 = v3 & (t0==s2) & (t1==s3) & (t2==s4)
        m2 = v2 & (t0==s3) & (t1==s4)
        score = tl.zeros((BLOCK_L,), tl.int64)
        score = tl.where(m5, 5*Lp1 + p + 1, score)
        score = tl.where(m4, tl.maximum(score, 4*Lp1 + p + 1), score)
        score = tl.where(m3, tl.maximum(score, 3*Lp1 + p + 1), score)
        score = tl.where(m2, tl.maximum(score, 2*Lp1 + p + 1), score)
        best_score = tl.maximum(best_score, tl.max(score, axis=0))
        pos0 += BLOCK_L
    has_match = best_score > 0
    s1v = best_score - 1
    best_n = s1v // Lp1
    best_pos = s1v - best_n * Lp1
    next_idx = best_pos + best_n
    next_tok = tl.load(token_ids_ptr + row + next_idx, mask=has_match & (next_idx < seq_len), other=0).to(tl.int64)
    valid_out = has_match & (num_sampled > 0) & (seq_len >= MIN_N + 1)
    tok_out = tl.where(valid_out, next_tok, last_tok)
    tl.store(out_token_ptr + b, tok_out)
    tl.store(out_valid_ptr + b, valid_out.to(tl.int32))

def main():
    torch.manual_seed(0)
    R, L, K = 64, 2048, 3
    tok = torch.randint(0, 50000, (R, L), dtype=torch.int32, device="musa")
    # plant a match for every req: last 3 tokens appeared at pos 100
    tok[:, L-200:L-197] = tok[:, L-3:L]
    idx = torch.arange(R, dtype=torch.int64, device="musa")
    tlens = torch.full((R,), L, dtype=torch.int32, device="musa")
    ns = torch.ones(R, dtype=torch.int32, device="musa")
    last = tok[:, -1].to(torch.int64)
    out = torch.empty(R, dtype=torch.int64, device="musa")
    valid = torch.empty(R, dtype=torch.int32, device="musa")
    BLOCK=256
    def run():
        _fast_suffix_next_kernel[(R,)](
            tok, tok.stride(0), idx, tlens, ns, last, out, valid,
            L, WINDOW=1024, MIN_N=2, MAX_N=5, BLOCK_L=BLOCK, num_warps=4,
        )
    run(); torch.musa.synchronize()
    # reference for req0: candidate pos should be 100, n=3 -> next token at 103
    expected = tok[0, L-197].item()
    print("out0", out[0].item(), "expected", expected, "valid", valid[0].item())
    assert out[0].item() == expected and valid[0].item() == 1
    # CPU reference check for all reqs
    tok_c = tok.cpu().tolist()
    out_c = out.cpu().tolist()
    val_c = valid.cpu().tolist()
    for r in range(R):
        row = tok_c[r]
        best = (0, -1, -1)
        for p in range(max(0, L - 1024), L - 2):
            for n in range(2, 6):
                if p + n >= L: continue
                if row[p:p+n] == row[L-n:L]:
                    sc = n * (L + 1) + p + 1
                    if sc > best[0]: best = (sc, n, p)
        exp_valid = 1 if best[0] > 0 else 0
        exp_tok = row[best[2]+best[1]] if exp_valid else row[-1]
        assert val_c[r] == exp_valid, (r, val_c[r], exp_valid)
        assert out_c[r] == exp_tok, (r, out_c[r], exp_tok)
    print("PASS fast suffix matcher matches CPU reference")
    # timing
    for _ in range(5): run()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(100): run()
    e.record(); torch.musa.synchronize()
    print(f"fast suffix matcher R={R} L={L} window=1024: {s.elapsed_time(e)/100*1000:.1f} us")

if __name__ == "__main__":
    main()
