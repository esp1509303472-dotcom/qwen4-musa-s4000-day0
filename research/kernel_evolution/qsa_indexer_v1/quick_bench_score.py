import os, sys, types, torch, triton
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0"); os.environ["QWEN4_QSA_DYNAMIC_INDEXER"]="1"
sys.path.insert(0,"/workspace/qwen4_moe_plugin/track_j1_qsa_indexer")
import test_qsa_dynamic as T, qsa_dynamic_indexer as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
def ev(fn,n=20,warm=2):
    for _ in range(warm): fn()
    torch.musa.synchronize(); g=torch.musa.MUSAGraph()
    with torch.musa.graph(g): fn()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    s=torch.musa.Event(enable_timing=True); e=torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(n): g.replay()
    e.record(); torch.musa.synchronize(); return s.elapsed_time(e)/n
def main():
    torch.musa.set_device(0)
    for q,seqs in [(3,[66560]*64),(1,[66560]*64),(3,[1500]*64)]:
        s=T.make_setup(q,64,seqs,seed=11)
        args=qdi._eligible(s['fake'],s['attn'],s['raw_meta'],s['comp_meta'],s['projected_qk'],s['positions'],s['out'])
        ws=args['ws']; M=args['M']; reqs=args['num_reqs']; cols=args['columns']
        def score():
            qdi._qsa_score_kernel[(reqs, triton.cdiv(cols, qdi._SELECT_BN*qdi._SELECT_TPP))](
                ws['q_buf'], args['comp_cache'], args['comp_bt'], args['visible'], args['comp_pos'], ws['logits'],
                ws['q_buf'].stride(0), args['comp_cache'].stride(0), args['comp_cache'].stride(1), args['comp_bt'].stride(0),
                ws['logits'].stride(0), args['visible'].stride(0), args['comp_pos'].stride(0),
                K=cols, page_size=args['comp_page'], table_width=int(args['comp_bt'].shape[1]), num_cache_blocks=int(args['comp_cache'].shape[0]),
                QLEN=q, HEADS=4, HEAD_DIM=128, BN=qdi._SELECT_BN, TPP=qdi._SELECT_TPP, SHORT_SEQ=2048,
                num_warps=qdi._SELECT_WARPS, num_stages=1)
        # need q_buf populated once via full forward first
        qdi._dynamic_forward(s['fake'],s['projected_qk'],s['positions'],out=s['out'],attn=s['attn'])
        torch.musa.synchronize()
        print(f"q={q} seq={seqs[0]} score={ev(score):.4f} ms")
        del s; torch.musa.empty_cache()
if __name__=="__main__":
    with set_current_vllm_config(types.SimpleNamespace(compilation_config=CompilationConfig(custom_ops=['all']))):
        main()
