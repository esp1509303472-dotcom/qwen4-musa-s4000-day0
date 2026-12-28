import os, sys, torch, triton
os.environ["MUSA_VISIBLE_DEVICES"]="1"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_z_qsa_topk")
torch.musa.set_device(0)
from qsa_topk_fast import qsa_select_blocks_fast, expand_qsa_block_indices_musa, workspace_bytes, _WORKSPACES

def graph_ev(fn, n=30, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

def check(M, K, vis, name, mode="randn"):
    torch.manual_seed(0)
    if mode=="randn":
        logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
    elif mode=="positive":
        logits=torch.relu(torch.randn((M,K),device='musa',dtype=torch.float32))*5.0
    elif mode=="ties":
        # many exact ties including at top
        logits=torch.randint(0,8,(M,K),device='musa',dtype=torch.int32).float()
    elif mode=="equal":
        logits=torch.full((M,K),3.0,device='musa',dtype=torch.float32)
    v=torch.tensor(vis,device='musa',dtype=torch.int32) if isinstance(vis,(list,tuple)) else torch.full((M,),vis,device='musa',dtype=torch.int32)
    out=torch.full((M,512),-7,device='musa',dtype=torch.int32)
    qsa_select_blocks_fast(logits,v,out)
    torch.musa.synchronize()
    # torch reference per row
    vcpu=v.cpu().tolist()
    ref=torch.full((M,512),-1,device='musa',dtype=torch.int32)
    for r in range(M):
        vv=min(vcpu[r],K)
        if vv<=0: continue
        k=min(512,vv)
        vals,idx=torch.topk(logits[r,:vv],k,largest=True,sorted=True)
        ref[r,:k]=idx.to(torch.int32)
    # compare valid sets and scores/order
    set_bad=0; order_bad=0; score_bad=0; max_order_diff=0
    for r in range(M):
        a=out[r]; b=ref[r]
        va=a[a>=0]; vb=b[b>=0]
        if len(va)!=len(vb) or set(va.tolist())!=set(vb.tolist()):
            set_bad+=1
            if set_bad<=2:
                print(f"  SET BAD row {r} ours_n={len(va)} ref_n={len(vb)} ours[:8]={a[:8].tolist()} ref[:8]={b[:8].tolist()}")
        else:
            # scores identical multiset?
            sa=torch.sort(logits[r,va.clamp(min=0)])[0]
            sb=torch.sort(logits[r,vb.clamp(min=0)])[0]
            if not torch.equal(sa,sb): score_bad+=1
            if not torch.equal(a,b):
                # count positional diffs; distinguish tie permutations
                dif=(a!=b).sum().item()
                # compare score sequence
                seq_diff=(torch.sort(logits[r,a.clamp(min=0)])[0]!=torch.sort(logits[r,b.clamp(min=0)])[0]).any().item()
                order_bad+=1
                max_order_diff=max(max_order_diff,dif)
    def fn():
        qsa_select_blocks_fast(logits,v,out)
    t=graph_ev(fn,n=20)
    print(f"{name} M={M} K={K} mode={mode}: {t:.4f} ms set_bad={set_bad} order_diff_rows={order_bad} score_bad={score_bad} max_pos_diffs={max_order_diff} ws={workspace_bytes(M)/1e6:.2f}MB", flush=True)
    return t, out, logits, v

# main cases matches required matrix
for (M,K,page,ptw,vis,q) in [
    (192,17408,544,32,16384,3),
    (192,18432,576,32,16384,3),
    (64,17408,544,32,16384,1),
    (256,17408,544,32,16384,4),
    (192,17408,544,32,375,3),
]:
    check(M,K,vis,f"p{page}_tw{ptw}_q{q}")
# varying visible rows in one batch
M=192; K=17408
torch.manual_seed(1)
vlist=[375,1024,4096,8192,12000,16384]*32
check(M,K,vlist,"mixedvis","randn")
# distributions
check(192,17408,16384,"positive","positive")
check(192,17408,16384,"ties","ties")
check(192,17408,16384,"equal","equal")
# all-zero visible / very small visible
check(192,17408,[0,1,7,511,512,513]*32,"tinyvis","randn")
# graph capture and 50 replays with changing logits
M=192; K=17408
torch.manual_seed(2)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
v=torch.full((M,),16384,device='musa',dtype=torch.int32)
out=torch.empty((M,512),device='musa',dtype=torch.int32)
qsa_select_blocks_fast(logits,v,out); torch.musa.synchronize()
g=torch.musa.MUSAGraph()
with torch.musa.graph(g):
    qsa_select_blocks_fast(logits,v,out)
torch.musa.synchronize()
ok_all=True
for step in range(50):
    torch.manual_seed(100+step)
    logits.copy_(torch.randn_like(logits)*10.0)
    v.copy_(torch.randint(1,16385,(M,),device='musa',dtype=torch.int32))
    g.replay(); torch.musa.synchronize()
    # check row0 and random rows sets vs topk
    vc=v.cpu().tolist()
    for r in [0, step%M, M-1]:
        vv=min(vc[r],K); k=min(512,vv)
        _,ref=torch.topk(logits[r,:vv],k,largest=True,sorted=True)
        a=out[r]; a=a[a>=0].cpu().tolist(); b=ref.cpu().tolist()
        if len(a)!=k or set(a)!=set(b):
            ok_all=False; print("REPLAY FAIL step",step,"row",r,len(a),k); break
    if not ok_all: break
print("graph capture+50 replays ok:", ok_all, flush=True)
# expand check vs reference on one snapshot
pos=torch.full((M,),66560,device='musa',dtype=torch.int64)
packed=torch.full((M,2052),-7,device='musa',dtype=torch.int32)
expand_qsa_block_indices_musa(out,pos,v,4,2048,packed)
torch.musa.synchronize()
print("expand sample row0 head", packed[0,:12].tolist(), "count", int(packed[0,2051]), "tail", packed[0,2048:2052].tolist(), flush=True)
print("expand graph ms:", graph_ev(lambda: expand_qsa_block_indices_musa(out,pos,v,4,2048,packed), n=20), flush=True)
