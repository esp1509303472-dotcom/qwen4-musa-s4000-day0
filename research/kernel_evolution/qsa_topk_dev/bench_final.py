import os, sys, torch
os.environ["MUSA_VISIBLE_DEVICES"]="1"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_z_qsa_topk")
torch.musa.set_device(0)
from qsa_topk_fast import qsa_select_blocks_fast, expand_qsa_block_indices_musa, workspace_bytes, get_workspace
from qsa_score_wmma import qsa_score_paged_decode_wmma

def ev(fn, n=25, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

print("=== SELECT matrix (block_topk=512, KMAX=16384) ===", flush=True)
sel_ms={}
for M,K,vis,name in [(192,17408,16384,"M192_K17408_page544"),(192,18432,16384,"M192_K18432_page576"),(64,17408,16384,"M64_q1_page544"),(256,17408,16384,"M256_q4_page544"),(192,17408,375,"M192_short_vis375")]:
    torch.manual_seed(0)
    logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
    v=torch.full((M,),vis,device='musa',dtype=torch.int32)
    out=torch.empty((M,512),device='musa',dtype=torch.int32)
    qsa_select_blocks_fast(logits,v,out); torch.musa.synchronize()
    ref=torch.full((M,512),-1,device='musa',dtype=torch.int32)
    for r in range(M):
        _,idx=torch.topk(logits[r,:min(vis,K)],min(512,vis),largest=True,sorted=True)
        ref[r,:idx.numel()]=idx.to(torch.int32)
    set_bad=0
    for r in range(M):
        a=out[r]; b=ref[r]
        if set(a[a>=0].tolist())!=set(b[b>=0].tolist()): set_bad+=1
    t=ev(lambda: qsa_select_blocks_fast(logits,v,out))
    sel_ms[name]=t
    print(f"select {name}: {t:.4f} ms set_bad={set_bad} ws={workspace_bytes(M)/1e6:.2f}MB", flush=True)
    del logits,v,out,ref; torch.musa.empty_cache()

# select graph capture + 50 replays
M,K=192,17408
torch.manual_seed(2)
logits=torch.randn((M,K),device='musa',dtype=torch.float32)*10.0
v=torch.full((M,),16384,device='musa',dtype=torch.int32)
out=torch.empty((M,512),device='musa',dtype=torch.int32)
qsa_select_blocks_fast(logits,v,out); torch.musa.synchronize()
g=torch.musa.MUSAGraph()
with torch.musa.graph(g): qsa_select_blocks_fast(logits,v,out)
torch.musa.synchronize()
ok_sel=True
for s in range(50):
    torch.manual_seed(300+s)
    logits.copy_(torch.randn_like(logits)*10.0)
    v.copy_(torch.randint(1,16385,(M,),device='musa',dtype=torch.int32))
    g.replay(); torch.musa.synchronize()
    vc=v.cpu().tolist()
    for r in [0,s%M,M-1]:
        vv=vc[r]; k=min(512,vv)
        _,ref=torch.topk(logits[r,:vv],k,largest=True,sorted=True)
        a=out[r]; a=a[a>=0].cpu().tolist()
        if len(a)!=k or set(a)!=set(ref.cpu().tolist()): ok_sel=False; print("SELECT REPLAY FAIL",s,r); break
    if not ok_sel: break
print("select graph capture+50 replays ok:", ok_sel, flush=True)
# expand + combined M192 10L estimate
pos=torch.full((M,),66560,device='musa',dtype=torch.int64)
packed=torch.empty((M,2052),device='musa',dtype=torch.int32)
t_exp=ev(lambda: expand_qsa_block_indices_musa(out,pos,v,4,2048,packed))
print(f"expand: {t_exp:.4f} ms", flush=True)
del logits,v,out,pos,packed; torch.musa.empty_cache()

print("=== SCORE WMMA matrix (unique physical pages, 268MB key read at 64K) ===", flush=True)
score_ms={}
for q_len,page,tw,vis,M in [(3,544,32,16384,192),(3,576,32,16384,192),(1,544,32,16384,64),(4,544,32,16384,256)]:
    num_reqs=M//q_len; blocks=num_reqs*tw
    torch.manual_seed(0)
    k=torch.randn((blocks,page,1,128),device='musa',dtype=torch.bfloat16)*0.5
    q=torch.randn((M,4,128),device='musa',dtype=torch.bfloat16)*0.3
    bt=torch.arange(blocks,device='musa',dtype=torch.int32).view(num_reqs,tw)
    v=torch.full((M,),vis,device='musa',dtype=torch.int32)
    logits=torch.empty((M,tw*page),device='musa',dtype=torch.float32)
    qsa_score_paged_decode_wmma(q,k,bt,v,logits,q_len,columns=tw*page); torch.musa.synchronize()
    # numeric spot check row0 cols0..127 vs torch
    cols=torch.arange(min(128,tw*page),device='musa'); pg=cols//page; off=cols%page
    phys=bt[0].long().index_select(0,pg)
    keys=k[phys,off,0,:].float()
    ref=torch.relu(keys @ q[0].float().T).sum(dim=1)
    md=(logits[0,:cols.numel()]-ref).abs().max().item()
    t=ev(lambda: qsa_score_paged_decode_wmma(q,k,bt,v,logits,q_len,columns=tw*page))
    name=f"q{q_len}_page{page}"
    score_ms[name]=t
    print(f"score {name} M={M}: {t:.4f} ms maxdiff128={md:.2e} eff_bw={num_reqs*vis*128*2/1e6/t:.0f}GB/s", flush=True)
    del k,q,bt,v,logits; torch.musa.empty_cache()

# score graph capture + 50 replays with changing data
q_len=3;page=544;tw=32;num_reqs=64;M=192;blocks=num_reqs*tw
torch.manual_seed(1)
k=torch.randn((blocks,page,1,128),device='musa',dtype=torch.bfloat16)*0.5
q=torch.randn((M,4,128),device='musa',dtype=torch.bfloat16)*0.3
bt=torch.arange(blocks,device='musa',dtype=torch.int32).view(num_reqs,tw)
v=torch.full((M,),16384,device='musa',dtype=torch.int32)
logits=torch.empty((M,tw*page),device='musa',dtype=torch.float32)
qsa_score_paged_decode_wmma(q,k,bt,v,logits,q_len); torch.musa.synchronize()
gs=torch.musa.MUSAGraph()
with torch.musa.graph(gs): qsa_score_paged_decode_wmma(q,k,bt,v,logits,q_len)
torch.musa.synchronize()
ok_sc=True
for s in range(50):
    torch.manual_seed(500+s)
    k.copy_(torch.randn_like(k)*0.5); q.copy_(torch.randn_like(q)*0.3)
    v.copy_(torch.randint(1,16385,(M,),device='musa',dtype=torch.int32))
    logits.fill_(-7.0)
    gs.replay(); torch.musa.synchronize()
    if s%10==0:
        vv=int(v[0]); cols=torch.arange(min(vv,128),device='musa'); pg=cols//page; off=cols%page
        phys=bt[0].long().index_select(0,pg); keys=k[phys,off,0,:].float()
        ref=torch.relu(keys @ q[0].float().T).sum(dim=1)
        md=(logits[0,:cols.numel()]-ref).abs().max().item()
        print("score replay",s,"maxdiff",md, flush=True)
        if md>2e-5: ok_sc=False
print("score graph capture+50 replays ok:", ok_sc, flush=True)
print("=== SUMMARY ===", flush=True)
print("select M192 64K page544:", f"{sel_ms.get('M192_K17408_page544',0):.4f} ms; 10L select={10*sel_ms.get('M192_K17408_page544',0):.2f} ms", flush=True)
print("score  M192 64K page544:", f"{score_ms.get('q3_page544',0):.4f} ms; 10L score={10*score_ms.get('q3_page544',0):.2f} ms", flush=True)
print("combined select+score+expand 10L:", f"{10*(sel_ms.get('M192_K17408_page544',0)+score_ms.get('q3_page544',0)+t_exp):.2f} ms", flush=True)
