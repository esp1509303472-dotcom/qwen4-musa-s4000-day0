"""fast top-k integration snippet (standalone; no edits outside track_z_qsa_topk).

Select (drop-in for _qsa_topk_musa / J1 select phase):
    from qsa_topk_fast import qsa_select_blocks_fast, expand_qsa_block_indices_musa
    # logits [M, columns] fp32 (contiguous row-major), visible_blocks [M] int32
    # block_indices [M,512] int32 preallocated output
    qsa_select_blocks_fast(logits, visible_blocks, block_indices, block_topk=512)
    # optional expand to packed [M,2052] int32 (trailing valid count):
    expand_qsa_block_indices_musa(block_indices, query_positions, visible_blocks,
                                  compress_ratio=4, token_topk=2048, out=packed_out)

Score (drop-in for J1 _qsa_score_kernel / decode scoring):
    from qsa_score_wmma import qsa_score_paged_decode_wmma
    qsa_score_paged_decode_wmma(q, compressed_key_cache, block_table,
                                visible_blocks, logits, q_len=decode_query_len)
    # q [M,4,128] bf16, key cache [blocks,page,1,128] bf16 page 544/576,
    # block_table [num_reqs,table_width] int32, logits [M, columns] fp32 preallocated.

Requirements: call once eagerly before MUSA graph capture to compile kernels /
allocate select workspace (M*1024*8 + M*8 bytes ~1.7MB at M=192). No allocations
or host syncs in the steady/captured path; deterministic; GPU1-tested.
"""
