import os, torch, triton, triton.language as tl
os.environ.setdefault("MUSA_VISIBLE_DEVICES","1")
torch.musa.set_device(0)
print("dev", torch.cuda.get_device_name(0), flush=True)
def graph_ev(fn, n=15, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

# Stage1 variants: A = threshold only (no collect), B = threshold+collect chunked cumsum
@triton.jit(do_not_specialize=["stride_logits","stride_vis"])
def stage1_thr(logits_ptr, vis_ptr, prefix_ptr, cnt_ptr, stride_logits, stride_vis,
               KMAX: tl.constexpr, TOPK: tl.constexpr, BITS: tl.constexpr):
    row = tl.program_id(0)
    vis = tl.load(vis_ptr + row * stride_vis)
    ncoll = tl.minimum(vis, KMAX)
    offs = tl.arange(0, KMAX)
    valid = offs < ncoll
    score = tl.load(logits_ptr + row.to(tl.int64)*stride_logits + offs, mask=valid, other=-1.0).to(tl.float32)
    u = score.to(tl.uint32, bitcast=True)
    key = tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
    prefix = tl.zeros((), dtype=tl.uint32)
    krem = TOPK
    for b in tl.static_range(0, BITS):
        sh = 31 - b
        if b == 0 or sh == 31:
            hi_ok = valid
        else:
            hi_ok = valid & ((key >> (sh + 1)) == (prefix >> (sh + 1)))
        ones = hi_ok & (((key >> sh) & 1) == 1)
        c = tl.sum(ones.to(tl.int32), axis=0)
        if c >= krem:
            prefix = prefix | (1 << sh)
        else:
            krem = krem - c
    if BITS < 32:
        prefix = prefix & (tl.full((), 0xFFFFFFFF, dtype=tl.uint32) << (32 - BITS))
    match = valid & (key >= prefix)
    total = tl.sum(match.to(tl.int32), axis=0)
    tl.store(prefix_ptr + row, prefix.to(tl.int64))
    tl.store(cnt_ptr + row, total)

@triton.jit(do_not_specialize=["stride_logits","stride_vis"])
def stage1_chunk(logits_ptr, vis_ptr, cand_ptr, cnt_ptr, stride_logits, stride_vis,
                 KMAX: tl.constexpr, TOPK: tl.constexpr, BITS: tl.constexpr,
                 CAP: tl.constexpr, CHUNK: tl.constexpr, NUM_WARPS: tl.constexpr):
    row = tl.program_id(0)
    vis = tl.load(vis_ptr + row * stride_vis)
    ncoll = tl.minimum(vis, KMAX)
    offs = tl.arange(0, KMAX)
    valid = offs < ncoll
    score = tl.load(logits_ptr + row.to(tl.int64)*stride_logits + offs, mask=valid, other=-1.0).to(tl.float32)
    u = score.to(tl.uint32, bitcast=True)
    key = tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)
    prefix = tl.zeros((), dtype=tl.uint32)
    krem = TOPK
    for b in tl.static_range(0, BITS):
        sh = 31 - b
        if b == 0 or sh == 31:
            hi_ok = valid
        else:
            hi_ok = valid & ((key >> (sh + 1)) == (prefix >> (sh + 1)))
        ones = hi_ok & (((key >> sh) & 1) == 1)
        c = tl.sum(ones.to(tl.int32), axis=0)
        if c >= krem:
            prefix = prefix | (1 << sh)
        else:
            krem = krem - c
    if BITS < 32:
        prefix = prefix & (tl.full((), 0xFFFFFFFF, dtype=tl.uint32) << (32 - BITS))
    match = valid & (key >= prefix)
    NCH: tl.constexpr = KMAX // CHUNK
    mc = tl.reshape(match.to(tl.int32), (NCH, CHUNK))
    kc = tl.reshape(key, (NCH, CHUNK))
    local = tl.cumsum(mc, axis=1) - 1
    cc = tl.sum(mc, axis=1)
    coff = tl.cumsum(cc, axis=0) - cc
    r = tl.arange(0, NCH)[:, None]
    j = tl.arange(0, CHUNK)[None, :]
    cols = r * CHUNK + j
    target = coff[:, None] + local
    low = (0xFFFFFFFF - cols.to(tl.int64))
    centered = kc.to(tl.int64) - 0x80000000
    packed = (centered << 32) | low
    m2 = mc > 0
    tl.store(cand_ptr + row.to(tl.int64)*CAP + target, packed, mask=m2 & (target < CAP))
    total = tl.sum(cc, axis=0)
    tl.store(cnt_ptr + row, total)

@triton.jit
def stage2_sort(cand_ptr, cnt_ptr, out_ptr, CAP: tl.constexpr, TOPK: tl.constexpr):
    row = tl.program_id(0)
    co = tl.arange(0, CAP)
    cnt = tl.load(cnt_ptr + row)
    sentinel = -9223372036854775808
    cand = tl.load(cand_ptr + row.to(tl.int64)*CAP + co)
    cand = tl.where(co < cnt, cand, sentinel)
    srt = tl.sort(cand, descending=True)
    low_s = srt & 0xFFFFFFFF
    idx = 0xFFFFFFFF - low_s
    centered_s = srt >> 32
    key_s = centered_s + 0x80000000
    finite = (key_s > 0x007FFFFF) & (key_s < 0xFF800000)
    ok = (srt != sentinel) & (idx >= 0) & finite
    tl.store(out_ptr + row.to(tl.int64)*TOPK + co.to(tl.int64),
             tl.where(ok, idx.to(tl.int32), -1), mask=co < TOPK)

M,K=192,17408; visible=16384; BLOCK=16384; CAP=1024
torch.manual_seed(0)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
vis=torch.full((M,),visible,device='musa',dtype=torch.int32)
prefix=torch.empty((M,),device='musa',dtype=torch.int64)
cnt=torch.empty((M,),device='musa',dtype=torch.int32)
cand=torch.empty((M,CAP),device='musa',dtype=torch.int64)
out=torch.empty((M,512),device='musa',dtype=torch.int32)
for bits in [12,16,20]:
  for nw in [1,2,4]:
    try:
      t=graph_ev(lambda: stage1_thr[(M,)](logits,vis,prefix,cnt,logits.stride(0),vis.stride(0),KMAX=BLOCK,TOPK=512,BITS=bits,num_warps=nw))
      print(f"stage1_thr bits={bits} nw={nw}: {t:.4f}")
    except Exception as ex: print("FAIL thr",bits,nw,type(ex).__name__,str(ex)[:100])
# test chunk collect with fewer warps / smaller CHUNK
for ch in [32,64,128,256]:
  for nw in [1,2,4]:
    try:
      t=graph_ev(lambda: stage1_chunk[(M,)](logits,vis,cand,cnt,logits.stride(0),vis.stride(0),KMAX=BLOCK,TOPK=512,BITS=16,CAP=CAP,CHUNK=ch,NUM_WARPS=nw,num_warps=nw))
      print(f"stage1_chunk ch={ch} nw={nw}: {t:.4f}")
    except Exception as ex: print(f"FAIL chunk ch={ch} nw={nw}: {type(ex).__name__} {str(ex)[:90]}")
print("stage2 nw4:", graph_ev(lambda: stage2_sort[(M,)](cand,cnt,out,CAP=CAP,TOPK=512,num_warps=4)))
print("stage2 nw2:", graph_ev(lambda: stage2_sort[(M,)](cand,cnt,out,CAP=CAP,TOPK=512,num_warps=2)))
