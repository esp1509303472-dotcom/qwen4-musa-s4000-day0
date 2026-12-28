import ctypes, os, torch
torch.musa.set_device(0)
dev='musa'
ROOT="/workspace/qwen4_moe_plugin"
def load(path):
    return ctypes.CDLL(path)
orig = load(f"{ROOT}/track_a_fast_moe/libqwen4_fast_moe.so")
cand = load(f"{ROOT}/wave6_moe_sort/build/libqwen4_fast_moe_wave6.so")
A = [ctypes.c_void_p]*13 + [ctypes.c_int]*5 + [ctypes.c_int, ctypes.c_void_p]
for lib in (orig, cand):
    lib.qwen4_fast_moe_launch.argtypes = A
    lib.qwen4_fast_moe_launch.restype = ctypes.c_int
    lib.qwen4_fast_moe_debug.argtypes = [ctypes.c_void_p]*13 + [ctypes.c_int]*5 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.qwen4_fast_moe_debug.restype = ctypes.c_int
AE = [ctypes.c_void_p]*15 + [ctypes.c_int]*5 + [ctypes.c_int, ctypes.c_void_p]
cand.qwen4_fast_moe_launch_epi.argtypes = AE
cand.qwen4_fast_moe_launch_epi.restype = ctypes.c_int
ti = load(f"{ROOT}/track_i_shared_expert_1d/build/libqwen4_track_i_small.so")
ti.qwen4_track_i_epilogue_launch.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
ti.qwen4_track_i_epilogue_launch.restype = ctypes.c_int

def time_fn(fn, n=100, warm=10):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e)/n

E,H,I,topk=256,2048,128,8
torch.manual_seed(0)
w13 = torch.randint(0,256,(E,2*I,H//2),dtype=torch.uint8,device=dev)
s13 = (torch.rand(E,2*I,H//64,dtype=torch.float32,device=dev)*0.1)
w2  = torch.randint(0,256,(E,H,I//2),dtype=torch.uint8,device=dev)
s2  = (torch.rand(E,H,I//64,dtype=torch.float32,device=dev)*0.1)

def workspace(M):
    routes=M*topk; min_e=min(routes,E); max_blocks=(routes+7*min_e)//8
    return dict(sorted_ids=torch.empty(max_blocks*8,dtype=torch.int32,device=dev),
                expert_ids=torch.empty(max_blocks,dtype=torch.int32,device=dev),
                num_padded=torch.empty(1,dtype=torch.int32,device=dev),
                act=torch.empty(routes,I,dtype=torch.bfloat16,device=dev),
                y=torch.empty(routes,H,dtype=torch.bfloat16,device=dev))
def launch(lib, hidden, ids, w, out, ws, epi=None):
    st=torch.musa.current_stream().musa_stream
    wb = 1 if w.dtype==torch.bfloat16 else 0
    if epi is None:
        rc=lib.qwen4_fast_moe_launch(hidden.data_ptr(),ids.data_ptr(),w.data_ptr(),
            w13.data_ptr(),s13.data_ptr(),w2.data_ptr(),s2.data_ptr(),out.data_ptr(),
            ws['sorted_ids'].data_ptr(),ws['expert_ids'].data_ptr(),ws['num_padded'].data_ptr(),
            ws['act'].data_ptr(),ws['y'].data_ptr(),M,8,E,H,I,wb,st)
    else:
        sd, gate = epi
        rc=lib.qwen4_fast_moe_launch_epi(hidden.data_ptr(),ids.data_ptr(),w.data_ptr(),
            w13.data_ptr(),s13.data_ptr(),w2.data_ptr(),s2.data_ptr(),
            sd.data_ptr(),gate.data_ptr(),out.data_ptr(),
            ws['sorted_ids'].data_ptr(),ws['expert_ids'].data_ptr(),ws['num_padded'].data_ptr(),
            ws['act'].data_ptr(),ws['y'].data_ptr(),M,8,E,H,I,wb,st)
    assert rc==0, rc

print("=== BIT-EXACT CHECK: original vs wave6 fast_moe (synthetic) ===")
for M in [1,7,31,64,192]:
    hidden=(torch.randn(M,H,dtype=torch.float32,device=dev)*0.5).to(torch.bfloat16)
    logits=torch.randn(M,E,dtype=torch.float32,device=dev)
    vals,ids=torch.topk(logits,8,dim=-1)
    w=torch.softmax(vals,dim=-1).contiguous()
    ws=workspace(M)
    o1=torch.empty(M,H,dtype=torch.bfloat16,device=dev); o2=torch.empty_like(o1)
    launch(orig,hidden,ids,w,o1,ws); torch.musa.synchronize()
    launch(cand,hidden,ids,w,o2,ws); torch.musa.synchronize()
    eq=torch.equal(o1,o2); neq=(o1.float()-o2.float()).abs().max().item()
    # also align workspace equality
    ws_o=workspace(M)
    launch(orig,hidden,ids,w,o1,ws_o); torch.musa.synchronize()
    np_o=ws_o['num_padded'].item(); nblk=np_o//8
    sorted_o=ws_o['sorted_ids'][:np_o].clone(); exp_o=ws_o['expert_ids'][:nblk].clone()
    launch(cand,hidden,ids,w,o2,ws); torch.musa.synchronize()
    np_c=ws['num_padded'].item()
    al = (np_o==np_c) and torch.equal(sorted_o,ws['sorted_ids'][:np_o]) and torch.equal(exp_o,ws['expert_ids'][:nblk])
    print(f"M={M:3d}: out_bit_exact={eq} maxdiff={neq} align_bit_exact={al}")
    assert eq and al

print("\n=== BIT-EXACT CHECK: fused reduce+epilogue ===")
M=64
hidden=(torch.randn(M,H,dtype=torch.float32,device=dev)*0.5).to(torch.bfloat16)
logits=torch.randn(M,E,dtype=torch.float32,device=dev)
vals,ids=torch.topk(logits,8,dim=-1); w=torch.softmax(vals,dim=-1).contiguous()
ws=workspace(M)
shared_down=(torch.randn(M,H,dtype=torch.float32,device=dev)*0.5).to(torch.bfloat16)
gate=(torch.randn(M,dtype=torch.float32,device=dev)*2).to(torch.bfloat16)
o_ref=torch.empty(M,H,dtype=torch.bfloat16,device=dev)
launch(orig,hidden,ids,w,o_ref,ws)
st=torch.musa.current_stream().musa_stream
rc=ti.qwen4_track_i_epilogue_launch(o_ref.data_ptr(),shared_down.data_ptr(),gate.data_ptr(),M,H,st)
assert rc==0
torch.musa.synchronize()
o_epi=torch.empty_like(o_ref)
launch(cand,hidden,ids,w,o_epi,ws,epi=(shared_down,gate)); torch.musa.synchronize()
print("fused_epi bit-exact:", torch.equal(o_ref,o_epi), "maxdiff:", (o_ref.float()-o_epi.float()).abs().max().item())
assert torch.equal(o_ref,o_epi)

print("\n=== TIMING fast_moe (ms/layer), M=64 and M=192 ===")
for M in [64,192]:
    hidden=(torch.randn(M,H,dtype=torch.float32,device=dev)*0.5).to(torch.bfloat16)
    logits=torch.randn(M,E,dtype=torch.float32,device=dev)
    vals,ids=torch.topk(logits,8,dim=-1); w=torch.softmax(vals,dim=-1).contiguous()
    ws=workspace(M); out=torch.empty(M,H,dtype=torch.bfloat16,device=dev)
    t_orig=time_fn(lambda: launch(orig,hidden,ids,w,out,ws), n=200)
    t_cand=time_fn(lambda: launch(cand,hidden,ids,w,out,ws), n=200)
    stream=torch.musa.current_stream().musa_stream
    def dbg(lib,which):
        return lib.qwen4_fast_moe_debug(hidden.data_ptr(),ids.data_ptr(),w.data_ptr(),
            w13.data_ptr(),s13.data_ptr(),w2.data_ptr(),s2.data_ptr(),out.data_ptr(),
            ws['sorted_ids'].data_ptr(),ws['expert_ids'].data_ptr(),ws['num_padded'].data_ptr(),
            ws['act'].data_ptr(),ws['y'].data_ptr(),M,8,E,H,I,0,stream,which)
    names=['align','w13','w2','reduce']
    tds={}
    for i,nm in enumerate(names):
        tds[nm]=(time_fn(lambda lib=orig,i=i: dbg(lib,i),n=200,warm=20),
                 time_fn(lambda lib=cand,i=i: dbg(lib,i),n=200,warm=20))
    print(f"M={M:3d}: full orig={t_orig*1000:.2f}us cand={t_cand*1000:.2f}us delta={-(t_orig-t_cand)*1000:.2f}us")
    for nm in names:
        a,b=tds[nm]; print(f"   {nm:6s}: orig={a*1000:.2f}us cand={b*1000:.2f}us")
    # fused epilogue end-to-end
    shared_down=(torch.randn(M,H,dtype=torch.float32,device=dev)*0.5).to(torch.bfloat16)
    gate=(torch.randn(M,dtype=torch.float32,device=dev)*2).to(torch.bfloat16)
    out2=torch.empty_like(out)
    def seq_orig():
        launch(orig,hidden,ids,w,out,ws)
        ti.qwen4_track_i_epilogue_launch(out.data_ptr(),shared_down.data_ptr(),gate.data_ptr(),M,H,torch.musa.current_stream().musa_stream)
    t_so=time_fn(seq_orig,n=200)
    t_fe=time_fn(lambda: launch(cand,hidden,ids,w,out2,ws,epi=(shared_down,gate)),n=200)
    print(f"   +epilogue: orig_seq={t_so*1000:.2f}us cand_fused={t_fe*1000:.2f}us delta={-(t_so-t_fe)*1000:.2f}us")
