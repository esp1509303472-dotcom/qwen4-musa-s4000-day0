"""Verify QSA epilogue install order with FP8 QSA KV hook and real class patching."""
import os, sys, types
import torch, torch_musa
torch.musa.set_device(0)
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_k_8bit_kv')
sys.path.insert(0, '/workspace/qwen4_moe_plugin/track_fe_qsa_epilogue_fp8')
import qsa_kv8bit as kv8
import patch_qsa_kv8bit as P8
import patch_hc_qsa_fused_fp8 as PF

def sync(): torch.musa.synchronize()

# 1) real install order: FP8 QSA KV hook first, then QSA epilogue (main plugin order)
ok8 = P8.install(force=True)
sys.modules.setdefault('__main__', __import__('__main__'))
okfe_qsa = PF._install_qsa()
okfe_hc = PF._install_hc()
print('install trackk=', ok8, 'trackfe_qsa=', okfe_qsa, 'trackfe_hc=', okfe_hc)
print('ORIG_KV_UPDATE is TrackK hook:', PF._ORIG_QSA_KV_UPDATE is P8._do_kv_cache_update_8bit)
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention, Qwen4ExpQSAFlashAttentionImpl
from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
print('class patched: qsa=', getattr(Qwen4ExpQSAAttention, '_trackf_qsa_patched', False),
      'hc=', getattr(GatedResidual, '_trackf_hc_patched', False),
      'kv_update_is_ours=', Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update is PF._qsa_do_kv_cache_update)

# 2) fast path flag skips FP8 QSA KV hook (kv untouched)
M, D, P_ = 4, 256, 64
key = torch.randn(M, 1, D, dtype=torch.bfloat16, device='musa')
val = torch.randn_like(key)
slot = torch.arange(M, dtype=torch.int64, device='musa')
raw = torch.zeros(2 * P_ * 512, dtype=torch.uint8, device='musa')
kv = torch.as_strided(raw, size=(2, 1, P_, 512), stride=(P_ * 512, 512, 512, 1))
layer = types.SimpleNamespace(_trackf_kv_written=True, _k_scale_float=1.0, _v_scale_float=1.0)
impl = types.SimpleNamespace(kv_cache_dtype='fp8_e4m3', head_size=D)
PF._qsa_do_kv_cache_update(impl, layer, key, val, kv, slot)
sync()
skip_ok = (not layer._trackf_kv_written) and bool((kv == 0).all().item())
print('fast-path flag skips TrackK hook (kv untouched):', skip_ok)

# 3) fallback path (flag False) delegates into FP8 QSA KV hook, writes exact bytes
os.environ['QWEN4_QSA_KV8BIT_STORE'] = 'triton'
layer2 = types.SimpleNamespace(_trackf_kv_written=False, _k_scale_float=1.0, _v_scale_float=1.0)
PF._qsa_do_kv_cache_update(impl, layer2, key, val, kv, slot)
sync()
raw_ref = torch.zeros_like(raw)
kv_ref = torch.as_strided(raw_ref, size=(2, 1, P_, 512), stride=(P_ * 512, 512, 512, 1))
kv8.qsa8_reshape_and_cache_unified(key, val, kv_ref, slot, k_scale=1.0, v_scale=1.0)
sync()
fb_ok = torch.equal(kv, kv_ref)
print('fallback flag=False delegates to TrackK triton store byte-exact:', fb_ok)
print('INTERPLAY_OK' if (ok8 and okfe_qsa and okfe_hc
                         and PF._ORIG_QSA_KV_UPDATE is P8._do_kv_cache_update_8bit
                         and Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update is PF._qsa_do_kv_cache_update
                         and skip_ok and fb_ok) else 'INTERPLAY_DEVIATION')
