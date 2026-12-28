import os, sys, torch, triton
os.environ["MUSA_VISIBLE_DEVICES"]="1"
sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_z_qsa_topk")
torch.musa.set_device(0)
from qsa_score_wmma import qsa_score_paged_decode_wmma
def graph_ev(fn, n=20, warm=3):
    for _ in range(warm): fn()
    torch.musa.synchronize()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n

try:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _qsa_mqa_paged_uniform_kernel, _decode_tiles_per_program, _qsa_mqa_padded_consts
    HAVE_REF=True
except Exception as e:
    print("no ref", e); HAVE_REF=False

for q_len, num_reqs, page, tw, vis in [(3,64,544,32,16384),(3,64,576,32,16384),(1,64,544,32,16384),(4,64,544,32,16384),(3,64,544,32,375)]:
    dev='musa'; torch.manual_seed(0)
    blocks=num_reqs*tw
    k=torch.randn((blocks,page,1,128),device=dev,dtype=torch.bfloat16)*0.5
    q=torch.randn((num_reqs*q_len,4,128),device=dev,dtype=torch.bfloat16)*0.3
    bt=torch.arange(blocks,device=dev,dtype=torch.int32).view(num_reqs,tw)
    v=torch.full((num_reqs*q_len,),vis,device=dev,dtype=torch.int32)
    columns=tw*page; M=num_reqs*q_len
    logits=torch.full((M,columns),-7.0,device=dev,dtype=torch.float32)
    def fn():
        qsa_score_paged_decode_wmma(q,k,bt,v,logits,q_len)
    fn(); torch.musa.synchronize()
    md=None; exact=None
    if HAVE_REF and vis<=16384:
        logits_ref=torch.full_like(logits,-7.0)
        tpp=_decode_tiles_per_program(num_reqs,columns); dqp,nhp,bd=_qsa_mqa_padded_consts(q_len,4,128)
        grid=(num_reqs,triton.cdiv(columns,64*tpp))
        _qsa_mqa_paged_uniform_kernel[grid](q,k,bt,v,logits_ref,*q.stride()[:-1],*k.stride()[:2],*bt.stride()[:-1],*logits_ref.stride()[:-1],
            PAGE_SIZE=page,PAGE_TABLE_WIDTH=tw,NUM_HEADS=4,HEAD_DIM=128,DECODE_QUERY_LEN=q_len,
            BLOCK_N=64,TILES_PER_PROG=tpp,STAGES=2,NUM_COLUMNS=columns,
            DECODE_QUERY_LEN_PADDED=dqp,NUM_HEADS_PADDED=nhp,BLOCK_D=bd,num_warps=2)
        torch.musa.synchronize()
        mask=v[:,None] > torch.arange(columns,device='musa').unsqueeze(0)
        diff=(logits-logits_ref).abs()
        md=diff[mask].max().item()
        exact=(diff[mask].max().item()==0.0)
    t=graph_ev(fn,n=10)
    nbytes=num_reqs*vis*128*2/1e6
    print(f"WMMA q={q_len} page={page} vis={vis} M={M}: {t:.4f} ms ({nbytes/t:.0f} GB/s eff) maxdiff={md} exact={exact}", flush=True)
    del q,k,bt,v,logits
    if HAVE_REF: del logits_ref
    torch.musa.empty_cache()
# graph replay + changing data sanity
q_len=3;num_reqs=64;page=544;tw=32
blocks=num_reqs*tw
k=torch.randn((blocks,page,1,128),device='musa',dtype=torch.bfloat16)*0.5
q=torch.randn((num_reqs*q_len,4,128),device='musa',dtype=torch.bfloat16)*0.3
bt=torch.arange(blocks,device='musa',dtype=torch.int32).view(num_reqs,tw)
v=torch.full((num_reqs*q_len,),16384,device='musa',dtype=torch.int32)
logits=torch.empty((num_reqs*q_len,tw*page),device='musa',dtype=torch.float32)
qsa_score_paged_decode_wmma(q,k,bt,v,logits,q_len); torch.musa.synchronize()
g=torch.musa.MUSAGraph()
with torch.musa.graph(g):
    qsa_score_paged_decode_wmma(q,k,bt,v,logits,q_len)
torch.musa.synchronize()
ok=True
for s in range(50):
    torch.manual_seed(s)
    k.copy_(torch.randn_like(k)*0.5); q.copy_(torch.randn_like(q)*0.3)
    v.copy_(torch.randint(1,16385,(num_reqs*q_len,),device='musa',dtype=torch.int32))
    logits.fill_(-7.0)
    g.replay(); torch.musa.synchronize()
    if s%10==0:
        # spot check cuda-free torch reference for request 0 token 0 row
        r=0; vv=int(v[0])
        # gather keys for req0 using block table
        cols=torch.arange(vv,device='musa')
        pg=cols//page; off=cols%page
        phys=bt[0].long().index_select(0,pg)
        keys=k[phys,off,0,:].float()
        d=(keys @ q[0].float().T)  # [vv,4]
        ref=torch.relu(d).sum(dim=1)
        md=(logits[0,:vv]-ref).abs().max().item()
        print("replay",s,"row0 maxdiff",md, flush=True)
        if md>1e-4: ok=False
print("graph capture+50 replays score ok:", ok, flush=True)
