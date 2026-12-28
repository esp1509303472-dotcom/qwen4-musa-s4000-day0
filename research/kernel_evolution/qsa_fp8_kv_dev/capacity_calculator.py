#!/usr/bin/env python3
"""Exact static vLLM KV-cache capacity model for Qwen4-35B-A3B W4A16 (TP4, S4000).

Validated against the step14 server log (BF16 KV, util=0.78, max_model_len=40960):
  block_size=288, groups=(288,288,288,288,8,288), bytes/block=3,446,784,
  bpr=160, num_blocks=6428, capacity=1,645,568 tokens (40.17x).

Model recap (40 layers = 30 GDN linear_attention + 10 QSA full_attention,
plus 1 MTP draft QSA layer = 11 QSA owners; speculative tokens=2):
  * QSA main KV per layer: 1 local kv head, head_dim=256, K+V -> 512 elems/token.
      BF16: 1024 B/token; fp8_e4m3 uint8: 512 B/token.
  * QSA compressed indexer key per layer: index_head_dim=128, 1 state per 4
    tokens, BF16 default (64 B/token) or fp8 side-cache (32 B/token).
  * QSA raw-key ring (CircularBufferSpec, BF16): block_size=capacity=8,
    width=128 + 3*4 int64-packed-mrope-in-bf16 = 140 bf16 => 2240 B/block.
  * GDN Mamba state (BF16, spec_tokens=2): conv 2048*5 + recurrent 8*128*128
    = 141,312 bf16 = 282,624 B/layer.
  * PLE short-conv Mamba state (BF16): 8192*11 = 90,112 bf16 = 180,224 B
    (smaller than GDN; padded to attention page).
  * Platform._align_hybrid_block_size rounds attention block_size so
    block_size * per_token_bytes >= max_mamba_page (282,624), aligned to 32:
      BF16: 32*ceil(282624/(32*1024)) = 288
      fp8 : 32*ceil(282624/(32*512))  = 576   (page = 294,912 B, same as BF16)
  * Group packing: main FullAttentionSpec + MLAAttentionSpec compressed keys
    share one bucket (MLAAttentionSpec's uniform base is FullAttentionSpec);
    GDN 30 layers split into 3 groups of 10; PLE 1 group; raw rings 1 group.
    BLNHC block-outermost bytes/block = 11*(main_page + comp_page) (dominates
    10*294912 GDN group page, PLE page, ring page).
  * Per-request blocks at max_model_len L:
      ceil(L/block_size) attention blocks
      + 3 GDN groups * (2 + spec_tokens)  = 12
      + PLE group       * (2 + spec_tokens) = 4
      + raw ring group  * 1 = 1
      => bpr = ceil(L/block_size) + 17 (for spec_tokens=2, align mode).

Memory accounting on 4x S4000 48GB (per-card):
  total_gpu_bytes = 51,432,370,176 (47.90 GiB; torch.musa.mem_get_info total)
  baseline min-rank available KV at util 0.78 = 6428 * 3,446,784
      = 22,155,927,552 B (20.634 GiB; floor from num_blocks=6428).
  non_kv_min = int(0.78*total) - baseline_available = 17,961,321,185 B.
  QWEN4_PLE_PINNED=1 removes the pageable-UVA device snapshot of the TP-local
  PLE BF16 table: padded_vocab=160,003,584 rows / TP4 = 40,000,896 rows
  * 128 dim * 2 B = 10,240,229,376 B = 9.53696 GiB per card.
  available_bytes(util, pinned) = int(util*total) - non_kv_min
                                  + (PLE_BYTES if pinned else 0)
"""
from __future__ import annotations
import math

GIB = 2 ** 30
TOTAL_GPU_BYTES = 51_432_370_176  # torch.musa.mem_get_info() total on S4000 GPU1
PLE_SNAPSHOT_BYTES_TP4 = 40_000_896 * 128 * 2  # 10,240,229,376 B = 9.53696 GiB

# exact model/layout constants (config.json + vllm qwen4_exp)
QSA_LAYERS = 11                  # 10 target full-attn layers + 1 MTP draft QSA
QSA_NUM_KV_HEADS = 1             # total 2 / TP4 -> max(1, 2//4)
QSA_HEAD_DIM = 256
QSA_COMPRESS_RATIO = 4
INDEXER_HEAD_DIM = 128
GDN_LAYERS = 30
GDN_GROUPS = 3                   # split by _get_packed_kv_cache_groups (10 layers/group)
GDN_STATE_BYTES_BF16_SPEC2 = (2048 * (4 - 1 + 2) + (32 // 4) * 128 * 128) * 2  # 282,624
PLE_STATE_BYTES_BF16_SPEC2 = 8192 * (10 - 1 + 2) * 2                           # 180,224
INIT_BLOCK_SIZE = 32
BACKEND_MIN_BLOCK = 16
SPEC_TOKENS = 2
MAMBA_MODE_ALIGN = True
MAMBA_PRE_BLOCKS = 0             # num_prefill_checkpoint_blocks in align mode (stock)
RAW_RING_BLOCK = QSA_COMPRESS_RATIO * math.ceil(
    (QSA_COMPRESS_RATIO + SPEC_TOKENS) / QSA_COMPRESS_RATIO
)  # 8
RAW_RING_WIDTH_ELEMS = 128 + 3 * 4  # head 128 + 3 int64 MRoPE axes packed in bf16
RAW_RING_PAGE = RAW_RING_BLOCK * RAW_RING_WIDTH_ELEMS * 2  # 2,240 B
QSA_MAIN_LAYER_BYTES = QSA_LAYERS * (QSA_HEAD_DIM * 2) * 2  # unused helper
PLE_VOCAB_BYTES_PER_RANK = 40_000_896 * INDEXER_HEAD_DIM * 2  # = PLE_SNAPSHOT_BYTES_TP4

# baseline calibration (step14 log)
BASELINE_UTIL = 0.78
BASELINE_L = 40960
BASELINE_NUM_BLOCKS = 6428
BASELINE_BLOCK = 288
BASELINE_BYTES_PER_BLOCK = 11 * (288 * 1024 + (288 // 4) * 128 * 2)  # 3,446,784
BASELINE_AVAIL_LOWER = BASELINE_NUM_BLOCKS * BASELINE_BYTES_PER_BLOCK
NON_KV_MIN_BYTES = int(BASELINE_UTIL * TOTAL_GPU_BYTES) - BASELINE_AVAIL_LOWER


def block_size_for(main_dtype_bytes: int) -> int:
    align = max(BACKEND_MIN_BLOCK, INIT_BLOCK_SIZE)
    blk = align * math.ceil(
        GDN_STATE_BYTES_BF16_SPEC2 / (align * QSA_NUM_KV_HEADS * QSA_HEAD_DIM * 2 * main_dtype_bytes)
    )
    # round up to backend block alignment (lcm of QSA MultipleOf(16) -> 16)
    return max(align, math.ceil(blk / BACKEND_MIN_BLOCK) * BACKEND_MIN_BLOCK)


def compute(
    *,
    main_fp8: bool = True,
    side_fp8: bool = False,
    ple_pinned: bool = False,
    util: float = 0.90,
    max_model_len: int = 69632,
    spec_tokens: int = SPEC_TOKENS,
    mamba_mode_align: bool = MAMBA_MODE_ALIGN,
    total_gpu_bytes: int = TOTAL_GPU_BYTES,
) -> dict:
    """Exact vLLM KV-cache capacity for one S4000 card (TP4)."""
    # Recompute state bytes if spec tokens differs from baseline formula.
    gdn_state = (
        (2048 * (4 - 1 + spec_tokens) + (32 // 4) * 128 * 128) * 2
    )
    ple_state = 8192 * (10 - 1 + spec_tokens) * 2
    mamba_page = max(gdn_state, ple_state)

    main_dtype_bytes = 1 if main_fp8 else 2
    per_token_bytes = QSA_NUM_KV_HEADS * QSA_HEAD_DIM * 2 * main_dtype_bytes  # K+V
    align = max(BACKEND_MIN_BLOCK, INIT_BLOCK_SIZE)
    blk = align * math.ceil(mamba_page / (align * per_token_bytes))
    blk = math.ceil(blk / BACKEND_MIN_BLOCK) * BACKEND_MIN_BLOCK
    main_page = blk * per_token_bytes
    main_page_padded = main_page  # attention page
    mamba_page_padded = main_page_padded  # platform pads mamba state to attention page

    side_dtype_bytes = 1 if side_fp8 else 2
    comp_page = (blk // QSA_COMPRESS_RATIO) * INDEXER_HEAD_DIM * side_dtype_bytes
    raw_page = RAW_RING_PAGE * QSA_LAYERS

    # group pages (BLNHC block-outermost: bytes_per_block = max group page sum)
    group_attn_page = QSA_LAYERS * (main_page + comp_page)
    gdn_group_page = (GDN_LAYERS // GDN_GROUPS) * mamba_page_padded
    ple_group_page = 1 * mamba_page_padded
    bytes_per_block = max(group_attn_page, gdn_group_page, ple_group_page, raw_page)

    # per-request block counts (get_max_concurrency_for_kv_cache_config)
    attn_blocks_per_req = math.ceil(max_model_len / blk)
    if mamba_mode_align:
        blocks_per_mamba_layer = 2 + spec_tokens + MAMBA_PRE_BLOCKS
    else:
        blocks_per_mamba_layer = 1 + spec_tokens + MAMBA_PRE_BLOCKS
    gdn_blocks_per_req = GDN_GROUPS * blocks_per_mamba_layer
    ple_blocks_per_req = 1 * blocks_per_mamba_layer
    ring_blocks_per_req = 1
    bpr = attn_blocks_per_req + gdn_blocks_per_req + ple_blocks_per_req + ring_blocks_per_req

    non_kv = NON_KV_MIN_BYTES - (PLE_SNAPSHOT_BYTES_TP4 if ple_pinned else 0)
    # Scale non-KV baseline if a caller changes total_gpu_bytes? Requested baseline
    # was measured with TOTAL_GPU_BYTES; keep non_kv fixed for same hardware.
    if total_gpu_bytes != TOTAL_GPU_BYTES:
        non_kv = int(BASELINE_UTIL * total_gpu_bytes) - BASELINE_AVAIL_LOWER - (
            PLE_SNAPSHOT_BYTES_TP4 if ple_pinned else 0
        )
    avail = int(util * total_gpu_bytes) - non_kv
    num_blocks = avail // bytes_per_block
    max_conc = num_blocks / bpr
    tokens = int(max_conc * max_model_len)
    return dict(
        main_fp8=main_fp8, side_fp8=side_fp8, ple_pinned=ple_pinned, util=util,
        max_model_len=max_model_len, block_size=blk, per_token_bytes=per_token_bytes,
        main_page=main_page, comp_page=comp_page, raw_page=raw_page,
        group_attn_page=group_attn_page, gdn_group_page=gdn_group_page,
        ple_group_page=ple_group_page, bytes_per_block=bytes_per_block,
        attn_blocks_per_req=attn_blocks_per_req, gdn_blocks_per_req=gdn_blocks_per_req,
        ple_blocks_per_req=ple_blocks_per_req, ring_blocks_per_req=ring_blocks_per_req,
        bpr=bpr, avail_bytes=avail, avail_gib=avail / GIB, num_blocks=num_blocks,
        max_concurrency=max_conc, tokens=tokens,
        non_kv_gib=non_kv / GIB,
    )


def fmt(name: str, r: dict) -> str:
    return (
        f"{name:42s} blk={r['block_size']:3d} B/block={r['bytes_per_block']:,} "
        f"bpr={r['bpr']:3d}({r['attn_blocks_per_req']}+{r['gdn_blocks_per_req']}"
        f"+{r['ple_blocks_per_req']}+{r['ring_blocks_per_req']}) "
        f"avail={r['avail_gib']:5.2f}GiB blocks={r['num_blocks']:5d} "
        f"conc={r['max_concurrency']:5.2f}x tokens={r['tokens']:,}"
    )


def main():
    print("== calibrated constants ==")
    print(f"total_gpu_bytes={TOTAL_GPU_BYTES:,} ({TOTAL_GPU_BYTES/GIB:.4f} GiB)")
    print(f"baseline: BF16 util0.78 L=40960 -> blk={BASELINE_BLOCK} B/block={BASELINE_BYTES_PER_BLOCK:,} "
          f"num_blocks={BASELINE_NUM_BLOCKS} tokens={BASELINE_NUM_BLOCKS/160*40960:,.0f}")
    print(f"non_kv_min={NON_KV_MIN_BYTES:,} B ({NON_KV_MIN_BYTES/GIB:.4f} GiB)")
    print(f"PLE device snapshot TP4={PLE_SNAPSHOT_BYTES_TP4:,} B ({PLE_SNAPSHOT_BYTES_TP4/GIB:.4f} GiB/card)")
    print(f"GDN BF16 state={GDN_STATE_BYTES_BF16_SPEC2:,} B  PLE BF16 state={PLE_STATE_BYTES_BF16_SPEC2:,} B")
    print(f"raw ring page={RAW_RING_PAGE:,} B/layer; QSA_LAYERS={QSA_LAYERS}, GDN_GROUPS={GDN_GROUPS}")

    print("\n== validation against step14 log ==")
    base = compute(main_fp8=False, side_fp8=False, ple_pinned=False, util=0.78, max_model_len=40960)
    print(fmt("baseline_bf16_u078_noPin_L40960", base))
    assert base["block_size"] == BASELINE_BLOCK
    assert base["bytes_per_block"] == BASELINE_BYTES_PER_BLOCK
    assert base["bpr"] == 160
    assert base["num_blocks"] == BASELINE_NUM_BLOCKS
    assert base["tokens"] == 1_645_568

    L68 = 69632
    need_64_67072 = 64 * (65536 + 1536)   # 4,292,608
    need_64_69632 = 64 * 69632            # 4,456,448
    print(f"\n== requirements: 64*(65536+1536)={need_64_67072:,}, 64*69632={need_64_69632:,} ==")
    scenarios = [
        ("bf16_u078_noPin_L40960 (baseline)", dict(main_fp8=False, side_fp8=False, ple_pinned=False, util=0.78, max_model_len=40960)),
        ("fp8main_sidebf16_u090_noPin_L69632", dict(main_fp8=True, side_fp8=False, ple_pinned=False, util=0.90, max_model_len=L68)),
        ("fp8main_sidebf16_u090_PLEPIN_L69632", dict(main_fp8=True, side_fp8=False, ple_pinned=True, util=0.90, max_model_len=L68)),
        ("fp8main_sidebf16_u092_noPin_L69632", dict(main_fp8=True, side_fp8=False, ple_pinned=False, util=0.92, max_model_len=L68)),
        ("fp8main_sidebf16_u092_PLEPIN_L69632", dict(main_fp8=True, side_fp8=False, ple_pinned=True, util=0.92, max_model_len=L68)),
        ("fp8main_sidefp8_u090_noPin_L69632", dict(main_fp8=True, side_fp8=True, ple_pinned=False, util=0.90, max_model_len=L68)),
        ("fp8main_sidefp8_u090_PLEPIN_L69632", dict(main_fp8=True, side_fp8=True, ple_pinned=True, util=0.90, max_model_len=L68)),
        ("bf16main_sidebf16_u090_PLEPIN_L69632", dict(main_fp8=False, side_fp8=False, ple_pinned=True, util=0.90, max_model_len=L68)),
        ("fp8_u090_noPin_L65536", dict(main_fp8=True, side_fp8=False, ple_pinned=False, util=0.90, max_model_len=65536)),
        ("fp8_u090_PLEPIN_L67072", dict(main_fp8=True, side_fp8=False, ple_pinned=True, util=0.90, max_model_len=67072)),
    ]
    out = {}
    for name, kw in scenarios:
        r = compute(**kw)
        out[name] = r
        print(fmt(name, r))
    print("\n== conclusions ==")
    r = out["fp8main_sidebf16_u090_noPin_L69632"]
    print(f"fp8 main + side BF16, util0.90, no PLE_PINNED: conc={r['max_concurrency']:.2f}x, "
          f"tokens={r['tokens']:,} -> SHORT of 64x by {need_64_69632-r['tokens']:,} tokens "
          f"(needs 64x69632={need_64_69632:,}; 64x67072={need_64_67072:,})")
    rp = out["fp8main_sidebf16_u090_PLEPIN_L69632"]
    print(f"fp8 main + side BF16, util0.90, PLE_PINNED=1: conc={rp['max_concurrency']:.2f}x, "
          f"tokens={rp['tokens']:,} -> MEETS 64x69632 ({need_64_69632:,}) and 64x67072 ({need_64_67072:,})")
    r92 = out["fp8main_sidebf16_u092_noPin_L69632"]
    print(f"util0.92 alone (no pin): conc={r92['max_concurrency']:.2f}x tokens={r92['tokens']:,} -> still short")
    rs = out["fp8main_sidefp8_u090_noPin_L69632"]
    print(f"side-cache fp8 alone (no pin): conc={rs['max_concurrency']:.2f}x tokens={rs['tokens']:,} -> still short; "
          f"also MUSA indexer fp8 Triton path fails compile (needs J1 bitwise decode)")
    print(f"block_size fp8={rp['block_size']} (BF16=288); page={rp['main_page']:,} same as BF16; "
          f"comp_page={rp['comp_page']:,}; bytes/block={rp['bytes_per_block']:,}")

if __name__ == "__main__":
    main()
