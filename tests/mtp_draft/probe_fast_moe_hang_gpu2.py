import sys, torch
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_a_fast_moe")
import qwen4_fast_moe as fm
device = torch.device("musa")
def run(M,E,mode):
    torch.manual_seed(0)
    hid = torch.randn(M, 2048, dtype=torch.bfloat16, device=device) * 0.02
    if mode=="zeros":
        ids = torch.zeros(M, 8, dtype=torch.int32, device=device)
        wts = torch.zeros(M, 8, dtype=torch.float32, device=device)
    else:
        logits = torch.randn(M, E, device=device)
        v,i = torch.topk(logits, 8, dim=-1)
        ids = i.to(torch.int32).contiguous(); wts = torch.softmax(v, dim=-1).contiguous()
    w13 = torch.zeros(E, 256, 1024, dtype=torch.uint8, device=device)
    s13 = torch.zeros(E, 256, 32, dtype=torch.float32, device=device)
    w2 = torch.zeros(E, 2048, 64, dtype=torch.uint8, device=device)
    s2 = torch.zeros(E, 2048, 2, dtype=torch.float32, device=device)
    out = torch.empty_like(hid)
    ws = fm.get_workspace(M, 8, E, 2048, 128, device)
    print(f"START M={M} E={E} {mode} mb={ws['max_blocks']}", flush=True)
    fm.fast_moe(hid, ids, wts, w13, s13, w2, s2, out=out, ws=ws, stream=0)
    torch.musa.synchronize()
    print(f"OK M={M} E={E} {mode}", flush=True)
if __name__=="__main__":
    M=int(sys.argv[1]); E=int(sys.argv[2]); mode=sys.argv[3]
    run(M,E,mode)
