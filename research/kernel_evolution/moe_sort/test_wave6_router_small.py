import ctypes, torch
torch.musa.set_device(0); dev='musa'
ROOT="/workspace/qwen4_moe_plugin"
def load(p): return ctypes.CDLL(p)
def time_fn(fn,n=200,warm=20):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.musa.synchronize()
    return s.elapsed_time(e)/n*1000.0  # us

# ---- router fusion ----
r_orig=load(f"{ROOT}/track_w_router_fusion/build/libqwen4_track_w_router.so")
r_cand=load(f"{ROOT}/wave6_moe_sort/build/librouter_fusion_wave6.so")
sig_r=[ctypes.c_void_p]*7+[ctypes.c_int]*6+[ctypes.c_void_p]
for lib in (r_orig,r_cand):
    lib.qwen4_track_w_router_post_gemm_launch.argtypes=sig_r
    lib.qwen4_track_w_router_post_gemm_launch.restype=ctypes.c_int
M_list=[64,192]; router_n=256; inter_n=128; stride=520; k=8
print("=== router_fusion bit-exact + timing ===")
for M in M_list:
    torch.manual_seed(M)
    fused=(torch.randn(M,stride,dtype=torch.float32,device=dev)*2).to(torch.bfloat16)
    pad=torch.zeros(M,dtype=torch.uint8,device=dev)
    outs=[]
    for lib in (r_orig,r_cand):
        ro=torch.empty(M,router_n,dtype=torch.bfloat16,device=dev)
        ao=torch.empty(M,inter_n,dtype=torch.bfloat16,device=dev)
        go=torch.empty(M,dtype=torch.bfloat16,device=dev)
        tw=torch.empty(M,k,dtype=torch.float32,device=dev)
        ti_=torch.empty(M,k,dtype=torch.int32,device=dev)
        st=torch.musa.current_stream().musa_stream
        rc=lib.qwen4_track_w_router_post_gemm_launch(fused.data_ptr(),ro.data_ptr(),ao.data_ptr(),go.data_ptr(),tw.data_ptr(),ti_.data_ptr(),pad.data_ptr(),M,router_n,inter_n,stride,k,1,st)
        assert rc==0, rc
        torch.musa.synchronize()
        outs.append((ro.clone(),ao.clone(),go.clone(),tw.clone(),ti_.clone()))
    eq=all(torch.equal(a,b) for a,b in zip(*outs))
    def mk(lib):
        ro=torch.empty(M,router_n,dtype=torch.bfloat16,device=dev)
        ao=torch.empty(M,inter_n,dtype=torch.bfloat16,device=dev)
        go=torch.empty(M,dtype=torch.bfloat16,device=dev)
        tw=torch.empty(M,k,dtype=torch.float32,device=dev)
        ti_=torch.empty(M,k,dtype=torch.int32,device=dev)
        def f():
            st=torch.musa.current_stream().musa_stream
            lib.qwen4_track_w_router_post_gemm_launch(fused.data_ptr(),ro.data_ptr(),ao.data_ptr(),go.data_ptr(),tw.data_ptr(),ti_.data_ptr(),pad.data_ptr(),M,router_n,inter_n,stride,k,1,st)
        return f
    fo,fc=mk(r_orig),mk(r_cand)
    to=time_fn(fo); tc=time_fn(fc)
    print(f"M={M}: bit_exact={eq} isolated orig={to:.2f}us cand={tc:.2f}us delta={to-tc:.2f}us")
    assert eq

# ---- fused small post_gemm ----
s_orig=load(f"{ROOT}/track_i_shared_expert_1d/build/libqwen4_track_i_small.so")
s_cand=load(f"{ROOT}/wave6_moe_sort/build/libfused_small_wave6.so")
sig_s=[ctypes.c_void_p]*4+[ctypes.c_int]*4+[ctypes.c_void_p]
for lib in (s_orig,s_cand):
    lib.qwen4_track_i_post_gemm_launch.argtypes=sig_s
    lib.qwen4_track_i_post_gemm_launch.restype=ctypes.c_int
print("=== fused_small post_gemm bit-exact + timing ===")
for M in M_list:
    torch.manual_seed(M+1)
    fused=(torch.randn(M,stride,dtype=torch.float32,device=dev)*2).to(torch.bfloat16)
    outs=[]
    for lib in (s_orig,s_cand):
        ro=torch.empty(M,router_n,dtype=torch.bfloat16,device=dev)
        ao=torch.empty(M,inter_n,dtype=torch.bfloat16,device=dev)
        go=torch.empty(M,dtype=torch.bfloat16,device=dev)
        st=torch.musa.current_stream().musa_stream
        rc=lib.qwen4_track_i_post_gemm_launch(fused.data_ptr(),ro.data_ptr(),ao.data_ptr(),go.data_ptr(),M,router_n,inter_n,stride,st)
        assert rc==0, rc
        torch.musa.synchronize()
        outs.append((ro.clone(),ao.clone(),go.clone()))
    eq=all(torch.equal(a,b) for a,b in zip(*outs))
    def mk(lib):
        ro=torch.empty(M,router_n,dtype=torch.bfloat16,device=dev)
        ao=torch.empty(M,inter_n,dtype=torch.bfloat16,device=dev)
        go=torch.empty(M,dtype=torch.bfloat16,device=dev)
        def f():
            st=torch.musa.current_stream().musa_stream
            lib.qwen4_track_i_post_gemm_launch(fused.data_ptr(),ro.data_ptr(),ao.data_ptr(),go.data_ptr(),M,router_n,inter_n,stride,st)
        return f
    fo,fc=mk(s_orig),mk(s_cand)
    to=time_fn(fo); tc=time_fn(fc)
    print(f"M={M}: bit_exact={eq} isolated orig={to:.2f}us cand={tc:.2f}us delta={to-tc:.2f}us")
    assert eq

# ---- transition microbench: SMEM kernel (fast_moe align) interleaved with helper ----
print("=== transition penalty microbench: [align(smem) -> helper] loop ===")
fm_orig=load(f"{ROOT}/track_a_fast_moe/libqwen4_fast_moe.so")
fm_cand=load(f"{ROOT}/wave6_moe_sort/build/libqwen4_fast_moe_wave6.so")
for lib in (fm_orig,fm_cand):
    lib.qwen4_fast_moe_debug.argtypes=[ctypes.c_void_p]*13+[ctypes.c_int]*5+[ctypes.c_int,ctypes.c_void_p,ctypes.c_int]
    lib.qwen4_fast_moe_debug.restype=ctypes.c_int
E,H,I,topk=256,2048,128,8
M=64
hidden=(torch.randn(M,H,dtype=torch.float32,device=dev)*0.5).to(torch.bfloat16)
logits=torch.randn(M,E,dtype=torch.float32,device=dev)
vals,ids=torch.topk(logits,8,dim=-1); w=torch.softmax(vals,dim=-1).contiguous()
routes=M*topk; min_e=min(routes,E); mb=(routes+7*min_e)//8
ws=dict(sorted_ids=torch.empty(mb*8,dtype=torch.int32,device=dev),
        expert_ids=torch.empty(mb,dtype=torch.int32,device=dev),
        num_padded=torch.empty(1,dtype=torch.int32,device=dev),
        act=torch.empty(routes,I,dtype=torch.bfloat16,device=dev),
        y=torch.empty(routes,H,dtype=torch.bfloat16,device=dev))
out=torch.empty(M,H,dtype=torch.bfloat16,device=dev)
w13=torch.randint(0,256,(E,2*I,H//2),dtype=torch.uint8,device=dev)
s13=torch.rand(E,2*I,H//64,dtype=torch.float32,device=dev)*0.1
w2=torch.randint(0,256,(E,H,I//2),dtype=torch.uint8,device=dev)
s2=torch.rand(E,H,I//64,dtype=torch.float32,device=dev)*0.1
fused_r=(torch.randn(M,stride,dtype=torch.float32,device=dev)*2).to(torch.bfloat16)
fused_s=(torch.randn(M,stride,dtype=torch.float32,device=dev)*2).to(torch.bfloat16)
pad=torch.zeros(M,dtype=torch.uint8,device=dev)
ro=torch.empty(M,router_n,dtype=torch.bfloat16,device=dev)
ao=torch.empty(M,inter_n,dtype=torch.bfloat16,device=dev)
go=torch.empty(M,dtype=torch.bfloat16,device=dev)
tw=torch.empty(M,k,dtype=torch.float32,device=dev)
ti_=torch.empty(M,k,dtype=torch.int32,device=dev)
def align_fn():
    st=torch.musa.current_stream().musa_stream
    fm_orig.qwen4_fast_moe_debug(hidden.data_ptr(),ids.data_ptr(),w.data_ptr(),w13.data_ptr(),s13.data_ptr(),w2.data_ptr(),s2.data_ptr(),out.data_ptr(),
        ws['sorted_ids'].data_ptr(),ws['expert_ids'].data_ptr(),ws['num_padded'].data_ptr(),ws['act'].data_ptr(),ws['y'].data_ptr(),M,8,E,H,I,0,st,0)
def pair(fn):
    def f():
        align_fn(); fn()
    return f
r_o=lambda: r_orig.qwen4_track_w_router_post_gemm_launch(fused_r.data_ptr(),ro.data_ptr(),ao.data_ptr(),go.data_ptr(),tw.data_ptr(),ti_.data_ptr(),pad.data_ptr(),M,router_n,inter_n,stride,k,1,torch.musa.current_stream().musa_stream)
r_c=lambda: r_cand.qwen4_track_w_router_post_gemm_launch(fused_r.data_ptr(),ro.data_ptr(),ao.data_ptr(),go.data_ptr(),tw.data_ptr(),ti_.data_ptr(),pad.data_ptr(),M,router_n,inter_n,stride,k,1,torch.musa.current_stream().musa_stream)
so=lambda: s_orig.qwen4_track_i_post_gemm_launch(fused_s.data_ptr(),ro.data_ptr(),ao.data_ptr(),go.data_ptr(),M,router_n,inter_n,stride,torch.musa.current_stream().musa_stream)
sc=lambda: s_cand.qwen4_track_i_post_gemm_launch(fused_s.data_ptr(),ro.data_ptr(),ao.data_ptr(),go.data_ptr(),M,router_n,inter_n,stride,torch.musa.current_stream().musa_stream)
for nm,po,pc in [("router_fusion",r_o,r_c),("post_gemm_small",so,sc)]:
    to=time_fn(pair(po)); tc=time_fn(pair(pc))
    print(f"align+{nm}: orig={to:.2f}us cand={tc:.2f}us saved={to-tc:.2f}us/iter")
