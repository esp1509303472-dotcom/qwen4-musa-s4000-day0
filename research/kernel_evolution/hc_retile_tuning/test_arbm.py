import os,sys,importlib.util,ctypes,torch,torch_musa
HERE=os.path.dirname(os.path.abspath(__file__))
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
hh=load("hh",os.path.join(HERE,"hc_fused.py"))
os.environ["QWEN4_HC_LANE_PACKED"]="1"
ty=load("ty","/workspace/qwen4_moe_plugin/track_y_hc_lanepacked/hc_fused.py")
torch.musa.set_device(0)
def sync(): torch.musa.synchronize()
torch.manual_seed(0)
dw=(torch.randn(272,8192)*0.02).to(torch.bfloat16).musa()
allok=True
for M in [9,17,63,65,128,130,191,193,257,1024]:
    sp=16 if M<=64 else (8 if M<=192 else 16)
    A=torch.randn(M,8192).to(torch.bfloat16).musa()
    L=hh._get_lib_wmma(); R=ty._get_lib_wmma(); P,I=ctypes.c_void_p,ctypes.c_int
    for lib in (L,R):
        lib.hc_wmma_down_launch.argtypes=[P,P,P,P,P,I,I,I,I,P]; lib.hc_wmma_down_launch.restype=I
    p1=torch.empty(sp*M*272,dtype=torch.float32,device='musa'); p2=torch.empty_like(p1)
    l1=torch.empty(M,256,dtype=torch.bfloat16,device='musa'); l2=torch.empty_like(l1)
    i1=torch.empty(M,4,dtype=torch.bfloat16,device='musa'); i2=torch.empty_like(i1)
    hhfs=lambda: assert_rc(L.hc_wmma_down_launch(A.data_ptr(),dw.data_ptr(),p1.data_ptr(),l1.data_ptr(),i1.data_ptr(),M,272,1,sp,hh._stream_ptr()))
    tyfs=lambda: assert_rc(R.hc_wmma_down_launch(A.data_ptr(),dw.data_ptr(),p2.data_ptr(),l2.data_ptr(),i2.data_ptr(),M,272,1,sp,ty._stream_ptr()))
    def assert_rc(rc):
        if rc!=0: raise RuntimeError(rc)
    hhfs(); tyfs(); sync()
    eqp=torch.equal(p1,p2); eql=torch.equal(l1,l2); eqi=torch.equal(i1,i2)
    print(f"M={M} sp={sp} partial={eqp} lora={eql} inj={eqi}")
    allok &= eqp and eql and eqi
    del A,p1,p2,l1,l2,i1,i2; torch.musa.empty_cache()
print("ARB_M_BITWISE_OK" if allok else "ARB_M_DEVIATION")
sys.exit(0 if allok else 1)
