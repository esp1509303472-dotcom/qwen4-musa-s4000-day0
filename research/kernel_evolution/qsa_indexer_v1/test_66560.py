import os, sys, torch, types
os.environ.setdefault("MUSA_VISIBLE_DEVICES","0"); os.environ["QWEN4_QSA_DYNAMIC_INDEXER"]="1"
sys.path.insert(0,"/workspace/qwen4_moe_plugin/track_j1_qsa_indexer")
import test_qsa_dynamic as T
from vllm.config import set_current_vllm_config
from vllm.config.compilation import CompilationConfig
def main():
    torch.musa.set_device(0)
    for seq_len in (3072,32768,66560):
        s=T.make_setup(3,64,[seq_len]*64,seed=100+seq_len%100)
        rb,cb=T.clone_caches(s)
        out_ref,raw_ref,comp_ref=T.run_reference(s,rb,cb)
        T.reset_caches(s,rb,cb); s['out'].fill_(-7)
        out_dyn=T.run_dynamic_eager(s)
        T.cmp_results(s,out_ref,raw_ref,comp_ref,out_dyn,s['raw_kv'],s['comp_kv'],f"seq={seq_len}")
        del s; torch.musa.empty_cache()
if __name__=="__main__":
    with set_current_vllm_config(types.SimpleNamespace(compilation_config=CompilationConfig(custom_ops=['all']))):
        main()
