import sys, time, torch, torch_musa, numpy as np
sys.path.insert(0,'/workspace/qwen4_moe_plugin/track_j2_qsa_sparse_attn')
sys.path.insert(0,'/workspace/qwen4_moe_plugin/track_aa_sparse_wmma')
from test_correct import make_inputs, metrics
from qsa_sparse_wmma import qsa_sparse_wmma_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
torch.musa.set_device(0)
def sync(): torch.musa.synchronize()
allok=True
def check(label,q,k,v,bt,t2r,gate,idx,seqs,q_len,splits=1,seed_ref=True):
    global allok
    seq=torch.tensor(seqs,dtype=torch.int32,device='musa'); out=torch.empty_like(q); ref=torch.empty_like(q)
    qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,False,ref,output_gate=gate); sync()
    qsa_sparse_wmma_attention(q,k,v,idx,bt,t2r,gate,out,seq_lens=seq,q_len=q_len,num_splits=splits); sync()
    m=metrics(out,ref); ok=(not m['nan']) and m['cos']>=0.999
    allok = allok and ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: max={m['max_abs']:.3e} cos={m['cos']:.6f} nan={m['nan']}", flush=True)
    del seq,out,ref; return m
print("=== BF16 accuracy vs vLLM reference ===",flush=True)
# M192 q3 page544 full seq sweep
for L,mode in [(1500,'dense'),(2048,'dense'),(2049,'correlated'),(3072,'correlated'),(32768,'correlated'),(66560,'correlated')]:
    q,k,v,bt,t2r,gate,idx,meta=make_inputs([3]*64,[L]*64,544,seed=10+L,mode=mode,corr=0.8,return_cpu_meta=True)
    check(f"q3 M192 p544 L{L} {mode}",q,k,v,bt,t2r,gate,idx,[L]*64,3,1)
    del q,k,v,bt,t2r,gate,idx,meta; torch.musa.empty_cache()
# pages 288/576 M192 q3 short+long and M256 q4 and M64 q1 and M3
for page in [288,576]:
    for q_len,reqs,L,mode in [(3,64,1500,'dense'),(3,64,32768,'correlated'),(4,64,1500,'dense'),(1,64,1500,'dense'),(2,16,2049,'correlated'),(3,1,66560,'correlated')]:
        if q_len==3 and reqs==1: M=3
        q,k,v,bt,t2r,gate,idx,meta=make_inputs([q_len]*reqs,[L]*reqs,page,seed=20+L+q_len,mode=mode,corr=0.8,return_cpu_meta=True)
        check(f"q{q_len} M{q_len*reqs} p{page} L{L} {mode}",q,k,v,bt,t2r,gate,idx,[L]*reqs,q_len,1)
        del q,k,v,bt,t2r,gate,idx,meta; torch.musa.empty_cache()
# M256 q4 p544 long; M64 q1 p544 66K; M3 mixed qlens via query_start_loc
for q_len,reqs,L,mode in [(4,64,2049,'correlated'),(4,64,32768,'correlated'),(1,64,66560,'correlated'),(1,64,32768,'correlated')]:
    q,k,v,bt,t2r,gate,idx,meta=make_inputs([q_len]*reqs,[L]*reqs,544,seed=30+L,mode=mode,corr=0.8,return_cpu_meta=True)
    check(f"q{q_len} M{q_len*reqs} p544 L{L} {mode}",q,k,v,bt,t2r,gate,idx,[L]*reqs,q_len,1)
    del q,k,v,bt,t2r,gate,idx,meta; torch.musa.empty_cache()
# splits-K correctness
for splits in [2,4,8,16]:
    q,k,v,bt,t2r,gate,idx,meta=make_inputs([3]*5,[1500,2049,3072,3072,1500],544,seed=41,splits=1) if False else make_inputs([3]*5,[1500,2049,3072,3072,1500],544,seed=41,mode="correlated",corr=0.8,return_cpu_meta=True)
    check(f"q3 M15 p544 mixed sp{splits}",q,k,v,bt,t2r,gate,idx,[1500,2049,3072,3072,1500],3,splits)
    del q,k,v,bt,t2r,gate,idx,meta; torch.musa.empty_cache()
# mixed query_start_loc: query_lens [1,2], M=3
q,k,v,bt,t2r,gate,idx,meta=make_inputs([1,2],[2049,1500],544,seed=45,mode="correlated",corr=0.8,return_cpu_meta=True)
qsl=torch.tensor([0,1,3],dtype=torch.int32,device='musa'); seqm=torch.tensor([2049,1500],dtype=torch.int32,device='musa')
out=torch.empty_like(q); ref=torch.empty_like(q)
qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,False,ref,output_gate=gate); sync()
qsa_sparse_wmma_attention(q,k,v,idx,bt,t2r,gate,out,seq_lens=seqm,query_start_loc=qsl,num_splits=2); sync()
m=metrics(out,ref); ok=(not m['nan']) and m['cos']>=0.999; allok=allok and ok
print(f"  [{'PASS' if ok else 'FAIL'}] qsl mixed qlens[1,2] M3: max={m['max_abs']:.3e} cos={m['cos']:.6f}", flush=True)
print("=== FP8 LUT/decoded accuracy ===",flush=True)
def e4m3_bits(u8):
    u=u8.astype(np.int32); sign=(u>>7)&1; exp=(u>>3)&0xF; mant=u&7
    out=((sign<<15)|((exp+120)<<7)|(mant<<4)).astype(np.uint16)
    sub=np.where(sign!=0,-mant.astype(np.float32)*0.001953125,mant.astype(np.float32)*0.001953125)
    sb=torch.from_numpy(sub).to(torch.bfloat16).view(torch.uint16).numpy().astype(np.uint16)
    out=np.where(exp==0,sb,out).astype(np.uint16)
    out=np.where((exp==15)&(mant==7),np.uint16(0x7FC0),out).astype(np.uint16)
    return out
def decode(flat):
    return torch.from_numpy(e4m3_bits(flat.numpy()).view(np.int16)).view(torch.bfloat16).to('musa')
def fp8_case(page,L,q_len,reqs,mode):
    global allok
    seqs=[L]*reqs
    q,k0,v0,bt,t2r,gate,idx,meta=make_inputs([q_len]*reqs,seqs,page,seed=50+L,mode=mode,corr=0.8,return_cpu_meta=True)
    blocks=k0.shape[0]; kvp=512
    total=blocks*page*kvp
    torch.manual_seed(7+L)
    raw=torch.randint(0,256,(total,),dtype=torch.uint8)
    raw[raw==0x7f]=0x7e; raw[raw==0xff]=0xfe
    u8=torch.empty(total,dtype=torch.uint8,device='musa'); u8.copy_(raw)
    dec=decode(raw)
    strd=(page*kvp,kvp,page*kvp,1)
    u8v=torch.as_strided(u8,size=(blocks,page,1,kvp),stride=strd).split(256,dim=-1)
    dv=torch.as_strided(dec,size=(blocks,page,1,kvp),stride=strd).split(256,dim=-1)
    seq=torch.tensor(seqs,dtype=torch.int32,device='musa'); ofp=torch.empty_like(q); obf=torch.empty_like(q)
    qsa_sparse_wmma_attention(q,u8v[0],u8v[1],idx,bt,t2r,gate,ofp,seq_lens=seq,q_len=q_len,num_splits=1,k_scale=1.0,v_scale=1.0); sync()
    qsa_sparse_wmma_attention(q,dv[0],dv[1],idx,bt,t2r,gate,obf,seq_lens=seq,q_len=q_len,num_splits=1); sync()
    m=metrics(ofp,obf); ok=(not m['nan']) and m['max_abs']==0.0
    allok=allok and ok
    print(f"  [{'PASS' if ok else 'FAIL'}] fp8-vs-decoded q{q_len} p{page} L{L} M{q_len*reqs} {mode}: max={m['max_abs']:.3e} cos={m['cos']:.6f} nan={m['nan']}",flush=True)
    del q,k0,v0,bt,t2r,gate,idx,meta,u8,dec,ofp,obf,seq; torch.musa.empty_cache()
for page in [288,544,576]:
    fp8_case(page,1500,3,8,'dense')
    fp8_case(page,3072,3,8,'correlated')
fp8_case(544,32768,3,4,'correlated')
fp8_case(576,66560,3,1,'correlated')
print("=== Graph capture/replay (50 mutated replays) ===",flush=True)
def graph_test(label,q_len,reqs,L,page,corr=0.95,sparse=True):
    global allok
    q,k,v,bt,t2r,gate,idx,meta=make_inputs([q_len]*reqs,[L]*reqs,page,seed=77,mode="correlated" if sparse else "dense",corr=corr,return_cpu_meta=True)
    out=torch.empty_like(q); seq=torch.tensor([1500 if not sparse else L]*reqs,dtype=torch.int32,device='musa')
    # warm
    qsa_sparse_wmma_attention(q,k,v,idx,bt,t2r,gate,out,seq_lens=seq,q_len=q_len,num_splits=1); sync()
    g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): qsa_sparse_wmma_attention(q,k,v,idx,bt,t2r,gate,out,seq_lens=seq,q_len=q_len,num_splits=1)
    sync()
    ok=True
    for it in range(50):
        if it%5==0:
            new_idx=torch.full_like(idx,-1)
            # mutate indices via meta logical pos generator for long sparse; for dense just valid counts
            seq_list=[L]*reqs
            idx_new=meta['idx_cpu'] if hasattr(meta,'get') else None
            # rebuild mutated via make_sparse_indices from test_correct
            from test_correct import make_sparse_indices, OUTPUT_WIDTH
            new_idx=make_sparse_indices(meta['logical_pos'],torch.tensor(seq_list,dtype=torch.int64),meta['t2r_cpu'],max(seq_list),mode="random",seed=900+it)
            if it%7==0:
                cnt=new_idx[:,OUTPUT_WIDTH].clone(); new_idx[:,OUTPUT_WIDTH]=(cnt*(3+it%4)//8).clamp_min(0)
                col=bt[:,0].clone(); bt[:,0]=bt[:,1]; bt[:,1]=col
            idx.copy_(new_idx.to(idx.device))
            if sparse:
                seq.copy_(torch.full((reqs,), L, dtype=torch.int32, device='musa'))
            sync(); g.replay()
    sync()
    ref=torch.empty_like(q); qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,False,ref,output_gate=gate); sync()
    qsa_sparse_wmma_attention(q,k,v,idx,bt,t2r,gate,out,seq_lens=seq,q_len=q_len,num_splits=1); sync(); eager=out.clone(); sync()
    out.zero_(); sync(); g.replay(); sync(); graph_out=out.clone()
    dg=(graph_out.float()-eager.float()).abs().max().item(); m=metrics(graph_out,ref)
    ok=(dg==0.0 and m['cos']>=0.999 and not m['nan']); allok=allok and ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: graph_vs_eager={dg:.3e} vs_ref cos={m['cos']:.6f} max={m['max_abs']:.3e}",flush=True)
    del g,q,k,v,bt,t2r,gate,idx,meta,out,seq,ref,eager,graph_out; torch.musa.empty_cache()
graph_test("q3 M192 p544 L32768 sparse",3,64,32768,544,corr=0.95)
graph_test("q1 M64 p576 L32768 sparse",1,64,32768,576,corr=0.95)
# graph capture while dense short then replay sparse long: allocate long cache, capture with seq=1500
q,k,v,bt,t2r,gate,idx,meta=make_inputs([3]*16,[32768]*16,544,seed=88,mode="correlated",corr=0.95,return_cpu_meta=True)
out=torch.empty_like(q); seq=torch.tensor([1500]*16,dtype=torch.int32,device='musa')
qsa_sparse_wmma_attention(q,k,v,idx,bt,t2r,gate,out,seq_lens=seq,q_len=3,num_splits=1); sync()
g=torch.musa.MUSAGraph()
with torch.musa.graph(g): qsa_sparse_wmma_attention(q,k,v,idx,bt,t2r,gate,out,seq_lens=seq,q_len=3,num_splits=1)
sync()
seq.fill_(32768)
for it in range(50):
    if it%10==0:
        from test_correct import make_sparse_indices
        new=make_sparse_indices(meta['logical_pos'],torch.tensor([32768]*16,dtype=torch.int64),meta['t2r_cpu'],32768,mode="random",seed=2000+it)
        idx.copy_(new.to(idx.device))
    g.replay()
sync(); ref=torch.empty_like(q); qsa_sparse_paged_attention(q,k,v,idx,bt,t2r,False,ref,output_gate=gate); sync()
qsa_sparse_wmma_attention(q,k,v,idx,bt,t2r,gate,out,seq_lens=seq,q_len=3,num_splits=1); sync(); eager=out.clone()
out.zero_(); sync(); g.replay(); sync(); go=out.clone()
dg=(go.float()-eager.float()).abs().max().item(); m=metrics(go,ref)
ok=(dg==0.0 and m['cos']>=0.999); allok=allok and ok
print(f"  [{'PASS' if ok else 'FAIL'}] capture-dense-replay-sparse q3 M48: graph_vs_eager={dg:.3e} cos={m['cos']:.6f}",flush=True)
del g,q,k,v,bt,t2r,gate,idx,meta,out,seq,ref,eager,go; torch.musa.empty_cache()
print("VALIDATE_AA_OK=",allok, flush=True)
