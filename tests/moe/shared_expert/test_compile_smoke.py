import os, sys, torch
TRACK=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,TRACK)
sys.path.insert(0,'/workspace/qwen4_moe_plugin/track_i_shared_expert_1d')
import fused_small_expert_patch as patch
from layer_weights import LayerNonRoutedWeights, H
torch.musa.set_device(0)
os.environ[patch.ENV_ENABLE]='1'
assert patch.install()
lw=LayerNonRoutedWeights(rank=0,device='musa')
w=torch.randn(H,H).to(torch.bfloat16).musa()*0.01
from test_fused_small_patch import _FakeRunner, baseline_forward
runner=_FakeRunner(lw,w,layer_name='compile.layer')
patch.register_runner_for_test(runner)
x=(torch.randn(64,H)*0.5).to(torch.bfloat16).musa()
ref=patch._patched_forward(runner,x,x).clone()
torch.musa.synchronize()
# compile only the custom op node function
def fn(t):
    return torch.ops.vllm.qwen4_track_i_moe_fused_small(t, t, None, 'compile.layer')
try:
    cfn=torch.compile(fn, fullgraph=True, backend='eager')
    out=cfn(x)
    torch.musa.synchronize()
    print('custom op compile fullgraph eager ok', torch.equal(out,ref), out.shape)
except Exception as e:
    import traceback; traceback.print_exc()
    print('custom op compile FAILED', repr(e))

# compile wrapper path called from an nn.Module
class Mod(torch.nn.Module):
    def __init__(self, runner):
        super().__init__()
        self.runner = runner
    def forward(self, t):
        return patch._patched_forward(self.runner, t, t)
m=Mod(runner)
try:
    cm=torch.compile(m, fullgraph=True, backend='eager')
    out2=cm(x)
    torch.musa.synchronize()
    print('wrapper compile fullgraph eager ok', torch.equal(out2,ref), out2.shape)
except Exception as e:
    import traceback; traceback.print_exc()
    print('wrapper compile FAILED', repr(e))
