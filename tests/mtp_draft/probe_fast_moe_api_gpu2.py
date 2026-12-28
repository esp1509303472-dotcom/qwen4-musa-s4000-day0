import sys, torch
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_a_fast_moe")
import qwen4_fast_moe as fm
print("module", fm.__file__)
device = torch.device("musa")
for E in (16, 256):
    M = 8
    torch.manual_seed(0)
    hid = torch.randn(M, 2048, dtype=torch.bfloat16, device=device) * 0.02
    ids = torch.zeros(M, 8, dtype=torch.int32, device=device)
    wts = torch.zeros(M, 8, dtype=torch.float32, device=device)
    w13 = torch.zeros(E, 256, 1024, dtype=torch.uint8, device=device)
    s13 = torch.zeros(E, 256, 32, dtype=torch.float32, device=device)
    w2 = torch.zeros(E, 2048, 64, dtype=torch.uint8, device=device)
    s2 = torch.zeros(E, 2048, 2, dtype=torch.float32, device=device)
    out = torch.empty_like(hid)
    ws = fm.get_workspace(M, 8, E, 2048, 128, device)
    print(f"E={E} ws max_blocks={ws['max_blocks']} stream=", torch.musa.current_stream().musa_stream, flush=True)
    try:
        fm.fast_moe(hid, ids, wts, w13, s13, w2, s2, out=out, ws=ws, stream=torch.musa.current_stream().musa_stream)
        torch.musa.synchronize()
        print(f"E={E} launch OK out norm", out.float().abs().max().item(), flush=True)
    except Exception as e:
        print(f"E={E} launch FAIL: {type(e).__name__}: {e}", flush=True)
        break
