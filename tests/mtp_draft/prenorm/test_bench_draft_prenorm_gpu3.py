"""Wave6 validation + microbenchmark for fused draft prenorm on GPU3.

Loads real MTP fc_embedding/fc_hidden/pre_fc_norm_* weights (~16MB),
compares fused dual-norm+linear vs baseline GemmaRMSNorm+F.linear at
M=3,4,64,192,256, graph capture + 50 replays, and benchmarks.
"""
import json, os, sys, time
import torch
from safetensors import safe_open

torch.set_num_threads(1)
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import patch_draft_fused_prenorm as P
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.config import VllmConfig, set_current_vllm_config

DEV = torch.device("musa:0")
ROOT = "/workspace/models/Qwen4-35B-A3B-W4A16"
WM = json.load(open(ROOT + "/model.safetensors.index.json"))["weight_map"]
CFG = json.load(open(ROOT + "/config.json"))
tc = CFG.get("text_config", CFG)
HC = int(tc.get("hc_count", 4))
H = int(tc.get("hidden_size", 2048))
print(f"hc_count={HC} hidden={H}")

def load(k):
    with safe_open(ROOT + "/" + WM[k], framework="pt", device="cpu") as f:
        return f.get_tensor(k)

Wemb = load("mtp.fc_embedding.weight").to(DEV).contiguous()
Whid = load("mtp.fc_hidden.weight").to(DEV).contiguous()
nw_e = load("mtp.pre_fc_norm_embedding.weight")
nw_h = load("mtp.pre_fc_norm_hidden.weight")
print("norm dtypes", nw_e.dtype, nw_h.dtype, "W", tuple(Wemb.shape), tuple(Whid.shape))
assert tuple(Wemb.shape) == (H, H) and tuple(Whid.shape) == (H, H)

_vc = VllmConfig()
with set_current_vllm_config(_vc):
    norm_e = GemmaRMSNorm(H, eps=float(tc.get("rms_norm_eps", 1e-6))).to(DEV)
    norm_h = GemmaRMSNorm(H * HC, eps=float(tc.get("rms_norm_eps", 1e-6))).to(DEV)
with torch.no_grad():
    norm_e.weight.copy_(nw_e.to(torch.float32).to(DEV))
    norm_h.weight.copy_(nw_h.to(torch.float32).to(DEV))

class FC:
    def __init__(self, w): self.weight = w
fc_e, fc_h = FC(Wemb), FC(Whid)

def baseline(xe, xh):
    ye = torch.nn.functional.linear(norm_e(xe), Wemb)
    yh = torch.nn.functional.linear(norm_h(xh).view(xe.shape[0], HC, H), Whid).flatten(-2)
    return ye, yh

def fused(xe, xh):
    r = P.fused_prenorm_fc(norm_e, norm_h, fc_e, fc_h, xe, xh)
    assert r is not None, "fused path rejected"
    return r

def cos(a, b):
    af, bf = a.float().flatten(), b.float().flatten()
    return torch.dot(af, bf) / (af.norm() * bf.norm() + 1e-12)

def bench(fn, warmup=5, iters=50):
    for _ in range(warmup): fn()
    torch.musa.synchronize()
    s, e = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e) / iters

torch.manual_seed(0)
for M in (3, 4, 64, 192, 256):
    xe = (torch.randn(M, H, device=DEV) * 0.05).to(torch.bfloat16)
    xh = (torch.randn(M, HC * H, device=DEV) * 0.05).to(torch.bfloat16)
    be, bh = baseline(xe, xh)
    fe, fh = fused(xe, xh)
    de = (be.float() - fe.float()).abs()
    dh = (bh.float() - fh.float()).abs()
    print(f"M={M:3d} emb max_abs={de.max().item():.5f} mean_abs={de.mean().item():.6f} "
          f"exact={(de==0).float().mean().item():.4f} cos={cos(be,fe).item():.7f} | "
          f"hid max_abs={dh.max().item():.5f} mean_abs={dh.mean().item():.6f} "
          f"exact={(dh==0).float().mean().item():.4f} cos={cos(bh,fh).item():.7f}")
    assert cos(be, fe).item() > 0.99999 and cos(bh, fh).item() > 0.99999

# Graph capture + 50 replays exactness (M=64, M=192)
for M in (64, 192):
    xe = (torch.randn(M, H, device=DEV) * 0.05).to(torch.bfloat16)
    xh = (torch.randn(M, HC * H, device=DEV) * 0.05).to(torch.bfloat16)
    static_e = torch.empty_like(xe); static_h = torch.empty_like(xh)
    static_e.copy_(xe); static_h.copy_(xh)
    for _ in range(3): fused(static_e, static_h)
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        out = fused(static_e, static_h)
    torch.musa.synchronize()
    g.replay(); torch.musa.synchronize()
    base_e, base_h = fused(static_e, static_h)
    torch.musa.synchronize()
    d0 = max((out[0].float()-base_e.float()).abs().max().item(),
             (out[1].float()-base_h.float()).abs().max().item())
    maxd = 0.0
    for i in range(50):
        ne = (torch.randn(M, H, device=DEV) * 0.05).to(torch.bfloat16)
        nh = (torch.randn(M, HC * H, device=DEV) * 0.05).to(torch.bfloat16)
        static_e.copy_(ne); static_h.copy_(nh)
        g.replay(); torch.musa.synchronize()
        re, rh = fused(ne, nh)
        maxd = max(maxd, (out[0].float()-re.float()).abs().max().item(),
                   (out[1].float()-rh.float()).abs().max().item())
    print(f"graph M={M}: capture_diff={d0:.6f} replay50 max_diff={maxd:.6f}")
    assert d0 == 0.0 and maxd == 0.0

# Benchmarks: isolated norms and full pre-layer, eager + graph50
lib = P._load_lib()
def norm_only_fused(xe, xh):
    oe = torch.empty_like(xe); oh = torch.empty_like(xh)
    T = xe.shape[0]
    stream = torch.musa.current_stream().musa_stream
    P._load_lib().draft_prenorm_launch(
        xe.data_ptr(), norm_e.weight.data_ptr(), oe.data_ptr(),
        xh.data_ptr(), norm_h.weight.data_ptr(), oh.data_ptr(),
        T, HC*H, H, __import__("ctypes").c_float(1e-6), __import__("ctypes").c_void_p(int(stream)))
    return oe, oh
def norm_only_base(xe, xh):
    return norm_e(xe), norm_h(xh)

print("=== eager ms (50 iters) / graph50 ms ===")
for M in (3, 4, 64, 192, 256):
    xe = (torch.randn(M, H, device=DEV) * 0.05).to(torch.bfloat16)
    xh = (torch.randn(M, HC * H, device=DEV) * 0.05).to(torch.bfloat16)
    b_norm = bench(lambda: norm_only_base(xe, xh))
    f_norm = bench(lambda: norm_only_fused(xe, xh))
    b_full = bench(lambda: baseline(xe, xh))
    f_full = bench(lambda: fused(xe, xh))
    # graph50
    def graph_time(fn):
        st_e, st_h = torch.empty_like(xe), torch.empty_like(xh)
        st_e.copy_(xe); st_h.copy_(xh)
        for _ in range(3): fn(st_e, st_h)
        torch.musa.synchronize()
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g): o = fn(st_e, st_h)
        torch.musa.synchronize()
        s, e = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
        s.record()
        for _ in range(50): g.replay()
        e.record(); torch.musa.synchronize()
        return s.elapsed_time(e) / 50.0
    bg_n = graph_time(norm_only_base); fg_n = graph_time(norm_only_fused)
    bg_f = graph_time(baseline); fg_f = graph_time(fused)
    print(f"M={M:3d}: norms eager base={b_norm:.4f} fused={f_norm:.4f} saved={b_norm-f_norm:.4f} | "
          f"graph base={bg_n:.4f} fused={fg_n:.4f} saved={bg_n-fg_n:.4f} || "
          f"prelayer eager base={b_full:.4f} fused={f_full:.4f} saved={b_full-f_full:.4f} | "
          f"graph base={bg_f:.4f} fused={fg_f:.4f} saved={bg_f-fg_f:.4f}")

# installer check (no shared edits)
from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMultiTokenPredictor
before = Qwen4ExpMultiTokenPredictor.forward
print("install():", P.install(), "patched:", Qwen4ExpMultiTokenPredictor.forward is not before)
print("mem allocated MB:", torch.musa.memory_allocated()/1e6)
print("WAVE6 PRENORM TEST DONE")
