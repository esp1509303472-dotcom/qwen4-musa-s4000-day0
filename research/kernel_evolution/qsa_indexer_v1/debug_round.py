import os, sys, torch, types, triton
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0"); os.environ["QWEN4_QSA_DYNAMIC_INDEXER"]="1"
sys.path.insert(0,"/workspace/qwen4_moe_plugin/track_j1_qsa_indexer")
import test_qsa_dynamic as T
import qsa_dynamic_indexer as qdi
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _qsa_mqa_paged_uniform_kernel, _qsa_mqa_padded_consts
from vllm.models.qwen4_exp.nvidia.indexer_qsa import _gemma_rmsnorm, apply_qsa_rope

def main():
    torch.musa.set_device(0)
    s=T.make_setup(3,64,[66560]*64,seed=160)
    raw_base, comp_base=T.clone_caches(s)
    out_ref, raw_ref, comp_ref=T.run_reference(s, raw_base, comp_base)
    T.reset_caches(s, raw_base, comp_base); s['out'].fill_(-7)
    out_dyn=T.run_dynamic_eager(s)
    # get our logits from workspace
    key=(str(torch.device('musa')), s['M'], 128*136, 64, 3)
    print("ws keys", list(qdi._WORKSPACES.keys()))
    ws=None
    for k,v in qdi._WORKSPACES.items():
        if k[1]==s['M'] and k[2]==128*136: ws=v
    ours=ws['logits'][150]  # careful: workspace overwritten by reference? reference before dynamic; dynamic last wrote
    # compute reference q and logits row150 via uniform kernel on full M=192 q=3 (single request? reference per request)
    fs=s['fake']
    pqk=s['projected_qk'][:s['M'],:512].reshape(-1,4,128)
    q=_gemma_rmsnorm(pqk.reshape(-1,128), fs.q_layernorm).reshape_as(pqk)
    q=apply_qsa_rope(fs.rotary_emb, s['positions'], q).to(torch.bfloat16)
    # use ref comp cache after reference run
    M=s['M']; columns=128*136
    logits_ref=torch.empty((M,columns),device='musa',dtype=torch.float32)
    tpp=1
    grid=(64, triton.cdiv(columns, 64*tpp))
    dqp,nhp,bd=_qsa_mqa_padded_consts(3,4,128)
    _qsa_mqa_paged_uniform_kernel[grid](
        q, comp_ref, s['comp_bt'], s['visible'], logits_ref,
        *q.stride()[:-1], *comp_ref.stride()[:2], *s['comp_bt'].stride()[:-1], *logits_ref.stride()[:-1],
        PAGE_SIZE=136, PAGE_TABLE_WIDTH=128, NUM_HEADS=4, HEAD_DIM=128, DECODE_QUERY_LEN=3,
        BLOCK_N=64, TILES_PER_PROG=tpp, STAGES=2, NUM_COLUMNS=columns,
        DECODE_QUERY_LEN_PADDED=dqp, NUM_HEADS_PADDED=nhp, BLOCK_D=bd, num_warps=2)
    torch.musa.synchronize()
    for blk in [3637,6839]:
        print("blk",blk,"ref",float(logits_ref[150,blk]),repr(float(logits_ref[150,blk])),
              "ours",float(ours[blk]),repr(float(ours[blk])), "diff", float(ours[blk]-logits_ref[150,blk]))
    # also torch manual
    qrow=q[150].float(); req=150//3
    for blk in [3637,6839]:
        pg=blk//136; off=blk%136; phys=int(s['comp_bt'][req,pg].item()); kk=comp_ref[phys,off,0,:].float()
        d=(kk[None,:]*qrow).sum(dim=1)
        print(" torch blk",blk,"score",float(torch.clamp(d,min=0).sum()),"heads",torch.clamp(d,min=0).tolist())

if __name__=="__main__":
    with set_current_vllm_config(types.SimpleNamespace(compilation_config=CompilationConfig(custom_ops=['all']))):
        main()
