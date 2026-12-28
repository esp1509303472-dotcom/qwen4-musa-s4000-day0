import os, sys, ctypes, torch, torch_musa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from layer_utils import load_layer_tensors

lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libunpack_check.so"))
lib.unpack_check_launch.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int, ctypes.c_void_p]
lib.unpack_check_launch.restype = ctypes.c_int

torch.manual_seed(0)
print("=== unpack bit-exact verification (FastMoE 0x43004300u bf16x2 SIMD vs fp32-dequant reference) ===")
w13, s13, w2, s2 = load_layer_tensors(0, device='cpu')
scales_actual = torch.cat([s13.flatten(), s2.flatten()])
print("actual scales:", scales_actual.numel(), "unique:", torch.unique(scales_actual).numel(),
      "bf16-exact:", bool(torch.equal(scales_actual, scales_actual.to(torch.bfloat16).to(torch.float32))))

def run_case(name, words, scales):
    words = words.to(torch.int32).contiguous().to('musa')
    # torch int32 bit-pattern transfer
    scales = scales.to(torch.float32).contiguous().to('musa')
    n = words.numel()
    os_ = torch.empty(n * 4, dtype=torch.int32, device='musa')
    orf = torch.empty(n * 4, dtype=torch.int32, device='musa')
    st = torch.musa.current_stream().musa_stream
    rc = lib.unpack_check_launch(words.data_ptr(), scales.data_ptr(), os_.data_ptr(), orf.data_ptr(), n, st)
    torch.musa.synchronize()
    eq = torch.equal(os_, orf)
    mism = (os_ != orf).sum().item()
    print(f"{name}: n={n} rc={rc} bit_exact={eq} mismatches={mism}")
    return eq, mism

# 1) deterministic coverage: every nibble value in every byte position
base = torch.randint(0, 2**31 - 1, (200000,), dtype=torch.int32)
# int32 randint positive; generate full 32-bit via randint uint32 not supported on cpu maybe use int64
base = torch.randint(0, 2**32, (200000,), dtype=torch.int64).to(torch.int32)
words_cov = [base]
for p in range(8):
    sh = p * 4
    vals = []
    for v in range(16):
        seed = torch.randint(0, 2**32, (256,), dtype=torch.int64)
        w = (seed & ~(0xF << sh)) | (v << sh)
        vals.append(w.to(torch.int32))
    words_cov.append(torch.cat(vals))
words_cov = torch.cat(words_cov)
idx = torch.randint(0, scales_actual.numel(), (words_cov.numel(),))
sc_cov = scales_actual[idx]
eq_cov, _ = run_case("actual_scales_exhaustive_nibbles", words_cov, sc_cov)
assert eq_cov

# 2) random large with actual bf16-exact scales
n = 1 << 20
words = torch.randint(0, 2**32, (n,), dtype=torch.int64).to(torch.int32)
idx = torch.randint(0, scales_actual.numel(), (n,))
sc = scales_actual[idx]
eq_rand, _ = run_case("actual_scales_random_1M", words, sc)
assert eq_rand

# 3) special scales from actual (incl zeros/negatives) explicitly
special = torch.tensor([s13[0,0,0].item(), s13[1,0,1].item(), 0.0, -0.0, 1.0, -1.0], dtype=torch.float32)
words_sp = torch.randint(0, 2**32, (special.numel() * 4096,), dtype=torch.int64).to(torch.int32)
sc_sp = special.repeat_interleave(4096)
eq_sp, _ = run_case("special_scales", words_sp, sc_sp)
assert eq_sp

# 4) arbitrary fp32 (non-bf16-exact) scales: quantify expected bf16-scale rounding difference
sc_arb = torch.randn(n, dtype=torch.float32) * 0.05
eq_arb, mism_arb = run_case("arbitrary_fp32_scales", words, sc_arb)
print("note: production checkpoint scales are bf16-exact; arbitrary fp32 scales round to bf16 by design (sc2=__float2bfloat162_rn).")
print("UNPACK VERIFY RESULT:", "PASS" if (eq_cov and eq_rand and eq_sp) else "FAIL")
