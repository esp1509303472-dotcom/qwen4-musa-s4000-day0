"""Single-layer TP4-rank loader using actual W4A16 checkpoint tensors.

Runtime layout matches vLLM CompressedTensorsWNA16MoEMethod.process_weights_after_loading
with the S4000 fp32 scale bridge:
  w13: uint8   [E=256, N=256, K/2=1024]   (rows 0:128 gate, 128:256 up)
  s13: float32 [E=256, N=256, K/64=32]
  w2 : uint8   [E=256, N=2048, K/2=64]
  s2 : float32 [E=256, N=2048, K/64=2]
"""
import json
import torch
from safetensors import safe_open

W4_ROOT = "/workspace/models/Qwen4-35B-A3B-W4A16"
BF_ROOT = "/workspace/models/Qwen4-35B-A3B"
LAYER = 0
E = 256
H = 2048
I_TOTAL = 512
TP = 4
I_TP = I_TOTAL // TP  # 128
N13 = 2 * I_TP      # 256
EARLY_NAMES = (
    "gate_up_proj_packed", "gate_up_proj_scale",
    "down_proj_packed", "down_proj_scale",
)

def _load_tensor(root, wm, key):
    fn = root + "/" + wm[key]
    with safe_open(fn, framework="pt", device="cpu") as f:
        return f.get_tensor(key)

def load_layer_tensors(rank=0, device="musa", layer=LAYER):
    """Return (w13,s13,w2,s2) actual runtime tensors for TP rank (rank 0..3)."""
    wm = json.load(open(W4_ROOT + "/model.safetensors.index.json"))["weight_map"]
    base = f"model.language_model.layers.{layer}.mlp.experts"
    p13 = _load_tensor(W4_ROOT, wm, base + ".gate_up_proj_packed")  # int32 [E,1024,256]
    s13 = _load_tensor(W4_ROOT, wm, base + ".gate_up_proj_scale")   # bf16 [E,1024,32]
    p2 = _load_tensor(W4_ROOT, wm, base + ".down_proj_packed")      # int32 [E,2048,64]
    s2 = _load_tensor(W4_ROOT, wm, base + ".down_proj_scale")       # bf16 [E,2048,8]

    # Per-rank rows for gate + up (each half separately sharded along N)
    g0 = rank * I_TP
    u0 = I_TOTAL + rank * I_TP
    w13 = torch.cat([
        p13[:, g0:g0 + I_TP, :],
        p13[:, u0:u0 + I_TP, :],
    ], dim=1).contiguous().view(torch.uint8).contiguous()  # [E,256,1024] uint8
    s13 = torch.cat([
        s13[:, g0:g0 + I_TP, :],
        s13[:, u0:u0 + I_TP, :],
    ], dim=1).contiguous().to(torch.float32).contiguous()  # [E,256,32] fp32

    # down_proj row-parallel shard on K (packed int32 chunks of 16 per rank)
    k_i32_0 = rank * 16
    w2 = p2[:, :, k_i32_0:k_i32_0 + 16].contiguous().view(torch.uint8).contiguous()
    g0_2 = rank * 2
    s2 = s2[:, :, g0_2:g0_2 + 2].contiguous().to(torch.float32).contiguous()

    if device != "cpu":
        w13, s13, w2, s2 = [t.to(device) for t in (w13, s13, w2, s2)]
    return w13, s13, w2, s2

def dequant_packed_uint8(u8, scale):
    """u8 [..., K/2] uint8 uint4b8 low-nibble first; scale [..., K/64]."""
    lo = (u8 & 0x0F).to(torch.int16) - 8
    hi = ((u8 >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2).to(torch.float32)
    K = q.shape[-1]
    G = scale.shape[-1]
    gs = K // G
    out_shape = q.shape[:-1]
    q = q.reshape(*out_shape, G, gs)
    return (q * scale.to(torch.float32).unsqueeze(-1)).reshape(*out_shape, K)

def make_inputs(M=192, top_k=8, seed=0, device="musa", weights_dtype=torch.float32):
    g = torch.Generator(device="cpu").manual_seed(seed)
    hidden = torch.randn(M, H, generator=g, dtype=torch.float32).to(torch.bfloat16).to(device)
    # uniform random distinct experts per token (realistic sparsity ~6 tokens/expert)
    logits = torch.randn(M, E, generator=g)
    topk_vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1)
    if weights_dtype == torch.bfloat16:
        topk_weights = topk_weights.to(torch.bfloat16)
    topk_ids = topk_ids.to(torch.int32).to(device).contiguous()
    topk_weights = topk_weights.to(weights_dtype).to(device).contiguous()
    return hidden.contiguous(), topk_ids, topk_weights

def naive_moe(hidden, topk_ids, topk_weights, w13, s13, w2, s2):
    """fp32 naive reference, loops experts; memory-light (one expert at a time)."""
    M = hidden.shape[0]
    top_k = topk_ids.shape[1]
    out = torch.zeros(M, H, dtype=torch.float32, device=hidden.device)
    h = hidden.float()
    ids = topk_ids.cpu().tolist()
    tw = topk_weights.float()
    for e in range(E):
        # locate routes for this expert
        routes = [(m, k) for m in range(M) for k in range(top_k) if ids[m][k] == e]
        if not routes:
            continue
        ms = torch.tensor([r[0] for r in routes], device=hidden.device)
        ks = torch.tensor([r[1] for r in routes], device=hidden.device)
        W13 = dequant_packed_uint8(w13[e], s13[e])  # [256,2048] fp32
        W2 = dequant_packed_uint8(w2[e], s2[e])     # [2048,128] fp32
        gu = h[ms] @ W13.t()                       # [r,256]
        act = torch.nn.functional.silu(gu[:, :I_TP]) * gu[:, I_TP:]
        y = act @ W2.t()                           # [r,2048]
        w = tw[ms, ks].unsqueeze(-1)
        out.index_add_(0, ms, y * w)
    return out.to(torch.bfloat16)

def cosine(a, b):
    a = a.float().flatten(); b = b.float().flatten()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))

def rel_err_stats(a, b):
    a = a.float(); b = b.float()
    diff = (a - b).abs()
    rel = diff / (b.abs() + 1e-3)
    return dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                max_rel=float(rel.max()), p999_rel=float(rel.flatten().quantile(0.999)))
