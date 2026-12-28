import sys, traceback, torch, torch_musa
torch.musa.set_device(0)
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_j2_qsa_sparse_attn')
import qsa_sparse_kv as j2
print('=== J2 BF16 page=576 warmup/smoke ===', flush=True)
try:
    j2.warmup_qsa_sparse(1, 4, 1, 256, device='musa:0', num_splits=4, block_n=64,
                         num_warps=2, num_stages=1, en_wmma=True, page_size=576, is_fp8=False)
    print('J2 BF16 page576 warmup OK', flush=True)
except Exception as e:
    print('J2 BF16 page576 warmup FAIL', type(e).__name__, str(e)[:500], flush=True)
    traceback.print_exc()
print('=== J2 FP8 page=576 warmup (expected MUSA fp8 compile failure) ===', flush=True)
try:
    j2.warmup_qsa_sparse(1, 4, 1, 256, device='musa:0', num_splits=4, block_n=64,
                         num_warps=2, num_stages=1, en_wmma=True, page_size=576, is_fp8=True)
    print('J2 FP8 page576 warmup OK', flush=True)
except Exception as e:
    print('J2 FP8 page576 warmup FAIL', type(e).__name__, str(e)[:800], flush=True)
    traceback.print_exc()
