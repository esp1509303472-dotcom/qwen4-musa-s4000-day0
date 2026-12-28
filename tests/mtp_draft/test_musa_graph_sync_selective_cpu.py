"""CPU unit test for QWEN4_MUSA_GRAPH_SYNC_MODE=target_only wrapper."""
from __future__ import annotations

import importlib.util
import os
import sys

sys.path.insert(0, "/workspace/qwen4_moe_plugin/track_d2_mtp_debug")

MOD_PATH = "/workspace/qwen4_moe_plugin/track_d2_mtp_debug/patch_musa_graph_sync_selective.py"


class _Desc:
    def __init__(self, cg_mode):
        self.cg_mode = cg_mode

    def __hash__(self):
        return id(self)


class _Graph:
    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


class _Offloader:
    def __init__(self):
        self.syncs = 0

    def sync_prev_onload(self):
        self.syncs += 1


class _Stream:
    def __init__(self):
        self.syncs = 0

    def synchronize(self):
        self.syncs += 1


class _Platform:
    def is_musa(self):
        return True


def _load_fresh(idx):
    spec = importlib.util.spec_from_file_location(f"sync_sel_test_{idx}", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_scenario(idx, legacy_marker, env_mode):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import cudagraph_utils as cg
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.cudagraph_utils import (
        SpeculatorCudaGraphManager,
    )

    if not hasattr(_run_scenario, "orig_base"):
        _run_scenario.orig_base = cg.CudaGraphManager.run_fullgraph
        _run_scenario.off = _Offloader()
        _run_scenario.stream = _Stream()
        _run_scenario.plat = _Platform()
        cg.get_offloader = lambda: _run_scenario.off
        cg.current_stream = lambda: _run_scenario.stream
        cg.current_platform = _run_scenario.plat

    off, stream = _run_scenario.off, _run_scenario.stream
    off.syncs = stream.syncs = 0
    cg.CudaGraphManager.run_fullgraph = _run_scenario.orig_base
    if legacy_marker:
        def legacy_no_sync(self, d):
            assert d.cg_mode == CUDAGraphMode.FULL
            assert d in self.graphs
            cg.get_offloader().sync_prev_onload()
            self.graphs[d].replay()
        legacy_no_sync._qwen4_no_musa_sync = True
        cg.CudaGraphManager.run_fullgraph = legacy_no_sync

    if env_mode is None:
        os.environ.pop("QWEN4_MUSA_GRAPH_SYNC_MODE", None)
    else:
        os.environ["QWEN4_MUSA_GRAPH_SYNC_MODE"] = env_mode
    mod = _load_fresh(idx)
    installed = mod.install()
    if env_mode != "target_only":
        assert installed is False, f"mode={env_mode} should be no-op"
        assert cg.CudaGraphManager.run_fullgraph is (
            legacy_no_sync if legacy_marker else _run_scenario.orig_base
        )
        print(f"PASS mode={env_mode!r} leaves base run_fullgraph untouched")
        return

    assert installed is True
    desc = _Desc(CUDAGraphMode.FULL)
    g = _Graph()
    spec = object.__new__(SpeculatorCudaGraphManager)
    spec.graphs = {desc: g}
    target = object.__new__(cg.ModelCudaGraphManager)
    target.graphs = {desc: g}
    cg.CudaGraphManager.run_fullgraph(spec, desc)
    assert (g.replays, off.syncs, stream.syncs) == (1, 1, 0), (
        g.replays, off.syncs, stream.syncs
    )
    cg.CudaGraphManager.run_fullgraph(target, desc)
    assert (g.replays, off.syncs, stream.syncs) == (2, 2, 1), (
        g.replays, off.syncs, stream.syncs
    )
    print(
        f"PASS target_only (legacy_marker={legacy_marker}): "
        "spec skips sync, target keeps sync"
    )


def main():
    _run_scenario(0, False, "target_only")
    _run_scenario(1, False, "all")
    _run_scenario(2, False, None)
    _run_scenario(3, True, "target_only")
    print("ALL SELECTIVE MUSA GRAPH SYNC TESTS PASSED")


if __name__ == "__main__":
    main()
