import json, torch
from safetensors import safe_open

W4 = "/workspace/models/Qwen4-35B-A3B-W4A16"
BF = "/workspace/models/Qwen4-35B-A3B"

def load_idx(root):
    return json.load(open(root + "/model.safetensors.index.json"))["weight_map"]

def get(root, wm, key):
    fn = root + "/" + wm[key]
    with safe_open(fn, framework="pt", device="cpu") as f:
        return f.get_tensor(key)

wm4 = load_idx(W4); wmb = load_idx(BF)
name = "model.language_model.layers.0.mlp.experts"
p13 = get(W4, wm4, name + ".gate_up_proj_packed")
s13 = get(W4, wm4, name + ".gate_up_proj_scale")
p2  = get(W4, wm4, name + ".down_proj_packed")
s2  = get(W4, wm4, name + ".down_proj_scale")
b13 = get(BF, wmb, name + ".gate_up_proj")
b2  = get(BF, wmb, name + ".down_proj")
print("packed/int32 shapes:", p13.shape, s13.shape, p2.shape, s2.shape)
print("bf16 shapes:", b13.shape, b2.shape)

def dequant_packed(p_int32, scale):
    # p_int32 [E,N,K/8] -> bytes [E,N,K/2] low nibble first, uint4b8
    u = p_int32.contiguous().view(torch.uint8)  # [E,N,K/2]
    lo = (u & 0x0F).to(torch.int8) - 8
    hi = ((u >> 4) & 0x0F).to(torch.int8) - 8
    # K order: byte b contains k=2b (lo), k=2b+1 (hi)
    q = torch.stack([lo, hi], dim=-1).reshape(u.shape[0], u.shape[1], u.shape[2]*2).to(torch.float32)
    # scale [E,N,K/64] fp32/bf16
    K = q.shape[-1]; G = scale.shape[-1]; gs = K // G
    q = q.reshape(q.shape[0], q.shape[1], G, gs)
    return (q * scale.to(torch.float32).unsqueeze(-1)).reshape(q.shape[0], q.shape[1], K)

# Check first 4 experts only
for e in range(2):
    w13_dq = dequant_packed(p13[e:e+1], s13[e:e+1])[0]
    w2_dq  = dequant_packed(p2[e:e+1], s2[e:e+1])[0]
    def cos(a,b):
        a=a.float().flatten(); b=b.float().flatten()
        return float((a*b).sum()/(a.norm()*b.norm()+1e-12))
    print(f"expert {e}: w13 full cos={cos(w13_dq, b13[e]):.6f} relerr={(w13_dq-b13[e].float()).abs().max().item():.4f}")
    print(f"expert {e}: w2  full cos={cos(w2_dq, b2[e]):.6f} relerr={(w2_dq-b2[e].float()).abs().max().item():.4f}")

# Check TP4 rank slices ordering hypotheses
# w13 rank0 per loader: gate = rows 0:128, up = rows 512:640
gu_u8 = p13.view(torch.uint8)  # [E,1024,1024]
print("gu_u8", gu_u8.shape)
for e in range(1):
    w_gate = dequant_packed(p13[e:e+1,0:128,:], s13[e:e+1,0:128,:])[0]
    w_up   = dequant_packed(p13[e:e+1,512:640,:], s13[e:e+1,512:640,:])[0]
    print(f"rank0 w13 gate slice vs bf16[:,0:128] cos={cos(w_gate, b13[e,0:128,:]):.6f}")
    print(f"rank0 w13 up   slice vs bf16[:,512:640] cos={cos(w_up, b13[e,512:640,:]):.6f}")
    print(f"rank0 w13 up   slice vs bf16[:,128:256] cos={cos(w_up, b13[e,128:256,:]):.6f}")
# w2 rank0 K slice: bytes 0:64 => int32 0:16, i.e. K 0:128
w2_r0 = dequant_packed(p2[:1,:,0:16], s2[:1,:,0:2])[0]
print(f"rank0 w2 K0:128 vs bf16 K0:128 cos={cos(w2_r0, b2[0,:,0:128]):.6f}")
