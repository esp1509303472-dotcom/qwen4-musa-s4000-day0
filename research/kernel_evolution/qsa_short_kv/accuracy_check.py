import sys, math, torch
sys.path.insert(0,'/workspace/qwen4_moe_plugin/track_b_fast_qsa')
from test_correct import make_inputs, PAGE, D, HQ
from qsa_shared_kv import qsa_shared_kv_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

def fp32_reference(q, k, v, bt, lp, gate, q_len):
    M, H, Dd = q.shape
    num_reqs = M // q_len
    out = torch.empty((M, H, Dd), dtype=torch.float32, device=q.device)
    scale = Dd ** -0.5
    kc = k[..., 0, :].float()  # wait k shape [B,PAGE,1,D]; index on dim2
    # k shape [B, PAGE, 1, D]
    kflat = k[:, :, 0, :].float()
    vflat = v[:, :, 0, :].float()
    for r in range(num_reqs):
        rows = slice(r*q_len, (r+1)*q_len)
        q_r = q[rows].float().reshape(q_len*H, Dd)
        pos_r = lp[rows].long()
        maxp = int(pos_r.max().item())
        npages = (maxp + 1 + PAGE - 1) // PAGE
        ks = []; vs = []
        for p in range(npages):
            pid = int(bt[r, p].item())
            ks.append(kflat[pid]); vs.append(vflat[pid])
        Kt = torch.cat(ks, 0)[:maxp+1]  # [T, D]
        Vt = torch.cat(vs, 0)[:maxp+1]
        tok = torch.arange(maxp+1, device=q.device)
        pos_rep = pos_r.repeat_interleave(H)  # [q*H]
        scores = (q_r @ Kt.T) * scale
        mask = tok[None, :] <= pos_rep[:, None]
        scores = scores.masked_fill(~mask, float('-inf'))
        probs = torch.softmax(scores, dim=-1)
        o = probs @ Vt
        g = gate[rows].float().reshape(q_len*H, Dd)
        out[rows] = (o * torch.sigmoid(g)).reshape(q_len, H, Dd)
    return out

def stats(name, ref, out, ref_fp32):
    d = (out.float() - ref.float()).abs()
    denom = ref.float().pow(2).sum().sqrt().clamp_min(1e-12)
    rel_l2 = (d.pow(2).sum().sqrt() / denom).item()
    max_abs = d.max().item()
    mean_abs = d.mean().item()
    n_diff = int((out != ref).sum().item())
    # error vs fp32 reference
    d32 = (out.float() - ref_fp32).abs()
    rel_l2_32 = (d32.pow(2).sum().sqrt() / ref_fp32.pow(2).sum().sqrt()).item()
    ref_max = ref.float().abs().max().item()
    # element relative at max diff
    idx = d.argmax()
    ref_at = ref.float().flatten()[idx].item()
    out_at = out.float().flatten()[idx].item()
    print(f"[{name}] vs_baseline max_abs={max_abs:.4e} mean_abs={mean_abs:.4e} rel_l2={rel_l2:.4e} n_diff={n_diff}/{out.numel()} max_ref_abs={ref_max:.4e} at_max(ref={ref_at:.4e},out={out_at:.4e}) | vs_fp32 rel_l2={rel_l2_32:.4e} max_abs={d32.max().item():.4e}", flush=True)

def run(q_len, seqs, label):
    q,k,v,bt,lp,t2r,gate,li = make_inputs(q_len, len(seqs), seqs, seed=7)
    ref = torch.empty_like(q)
    qsa_sparse_paged_attention(q,k,v,li,bt,t2r,False,ref,output_gate=gate)
    out = torch.empty_like(q)
    qsa_shared_kv_attention(q,k,v,bt,lp,gate,out,q_len=q_len,num_splits=8,block_n=32,num_warps=2,num_stages=2,en_wmma=True)
    torch.musa.synchronize()
    fpref = fp32_reference(q,k,v,bt,lp,gate,q_len)
    stats(f"{label}_fast", ref, out, fpref)
    stats(f"{label}_baseline", ref, ref, fpref)

if __name__=='__main__':
    torch.musa.set_device(0)
    seqs_mix = [256 + (i*12)%769 for i in range(64)]
    seq1024 = [1024]*64
    run(3, seqs_mix, 'q3_mix')
    run(4, seqs_mix, 'q4_mix')
    run(3, seq1024, 'q3_1024')
    run(4, seq1024, 'q4_1024')
