#!/usr/bin/env python3
import json, multiprocessing as mp, os, sys, traceback
import torch

MODEL = "/workspace/models/Qwen4-35B-A3B"

def _spawn_child(q):
    try:
        from vllm.plugins import load_general_plugins
        load_general_plugins()
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
        from vllm.model_executor.models.registry import ModelRegistry
        q.put(("ok", type(cfg).__name__, cfg.model_type, cfg.architectures,
               "Qwen4MoeForConditionalGeneration" in ModelRegistry.models))
    except Exception as e:
        q.put(("err", repr(e), traceback.format_exc()))

def section(name):
    print("\n" + "=" * 20, name, "=" * 20, flush=True)

def main():
    from vllm.plugins import load_general_plugins
    load_general_plugins()

    section("1. entry point / registrations")
    import importlib.metadata as md
    eps = [(ep.name, ep.value) for ep in md.entry_points(group="vllm.general_plugins")]
    print("general_plugins:", eps)
    from transformers import AutoConfig
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.model_executor.models import config as models_config
    from vllm.config import engram as engram_config
    print("registry alias present:", "Qwen4MoeForConditionalGeneration" in ModelRegistry.models)
    cls = ModelRegistry._try_load_model_cls("Qwen4MoeForConditionalGeneration")
    print("registry alias resolves to:", cls, cls.__module__ if cls else None, cls.__name__ if cls else None)
    print("MODELS_CONFIG_MAP alias:", models_config.MODELS_CONFIG_MAP.get("Qwen4MoeForConditionalGeneration"))
    print("NGRAM_LAYER_FIELDS alias:", engram_config._NGRAM_LAYER_FIELDS.get("Qwen4MoeForConditionalGeneration"))

    section("2. AutoConfig / weight_map reconciliation")
    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    print("AutoConfig:", type(cfg).__name__, "model_type=", cfg.model_type, "architectures=", cfg.architectures)
    print("text_config:", type(cfg.text_config).__name__, "model_type=", cfg.text_config.model_type,
          "ple_layer_ids=", cfg.text_config.ple_layer_ids, "mtp_num_hidden_layers=", cfg.text_config.mtp_num_hidden_layers)
    print("vision_config:", type(cfg.vision_config).__name__, "model_type=", cfg.vision_config.model_type)

    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    ckpt = set(wm.keys())
    print("index tensors:", len(ckpt), "shards:", len(set(wm.values())), "metadata total_size:", idx.get("metadata", {}).get("total_size"))

    from transformers.models.qwen4_exp import Qwen4ExpForConditionalGeneration
    with torch.device("meta"):
        meta_model = Qwen4ExpForConditionalGeneration(cfg)
    sd = set(meta_model.state_dict().keys())
    ple_shards = {k for k in ckpt if ".ple_embedding.ngram_embedding.shard_" in k}
    mtp_keys = {k for k in ckpt if k.startswith("mtp.")}
    core_ckpt = ckpt - ple_shards - mtp_keys
    ngram_runtime = {k for k in sd if k.endswith("ple_embedding.ngram_embedding.weight")}
    sd_core = sd - ngram_runtime
    print(f"checkpoint groups: core={len(core_ckpt)} ple_shards={len(ple_shards)} mtp={len(mtp_keys)}; model keys={len(sd)}")
    print("core_ckpt - sd_core:", len(core_ckpt - sd_core), sorted(core_ckpt - sd_core)[:20])
    print("sd_core - core_ckpt:", len(sd_core - core_ckpt), sorted(sd_core - core_ckpt)[:20])
    print("PLE shard indices:", sorted(int(k.split("shard_")[1].split(".")[0]) for k in ple_shards)[:5], "...",
          sorted(int(k.split("shard_")[1].split(".")[0]) for k in ple_shards)[-1:])
    print("PLE runtime target:", sorted(ngram_runtime))
    print("core_match_exact:", core_ckpt == sd_core)

    # MTP key check
    print("mtp keys:", len(mtp_keys))
    # predictor-level non-layer keys
    pred_expected = {
        "mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    }
    print("mtp predictor keys present:", pred_expected <= mtp_keys, "missing:", sorted(pred_expected - mtp_keys))
    # compare mtp layer keys with a main full_attention(4th) layer key set
    mtp_layer = {k[len("mtp.layers.0."):] for k in mtp_keys if k.startswith("mtp.layers.0.")}
    main_full = {k[len("model.language_model.layers.3."):] for k in ckpt if k.startswith("model.language_model.layers.3.")}
    print("mtp layer keys:", len(mtp_layer), "main full(3) layer keys:", len(main_full))
    print("mtp_layer - main_full:", sorted(mtp_layer - main_full))
    print("main_full - mtp_layer:", sorted(main_full - mtp_layer))
    print("main embed/lm_head keys for MTP sharing:", "model.language_model.embed_tokens.weight" in ckpt, "lm_head.weight" in ckpt)

    section("3. AutoTokenizer / AutoProcessor")
    from transformers import AutoTokenizer, AutoProcessor
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    print("tokenizer:", type(tok).__name__, "vocab_size:", len(tok), "processor:", type(proc).__name__)
    enc = tok("Hello Qwen4", return_tensors="pt")
    print("tokenizer encode/decode:", enc.input_ids.tolist()[0][:8], tok.decode(enc.input_ids[0][:8].tolist()))

    section("4. thinking off controls")
    msgs = [{"role": "user", "content": "用一句话介绍你自己"}]
    for label, kw in [("reasoning_effort=off", {"reasoning_effort": "off"}),
                      ("enable_thinking=False", {"enable_thinking": False})]:
        try:
            out = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                          return_dict=True, return_tensors="pt", **kw)
            ids = out["input_ids"]
            text = tok.decode(ids[0])
            print(f"[{label}] OK shape={tuple(ids.shape)} has_off_prompt={'Reasoning effort is set to off.' in text}")
            print("   tail:", repr(text[-120:]))
            if label.startswith("reasoning"):
                off_ids = ids
            else:
                print("   equal_to_reasoning_effort_off:", torch.equal(ids, off_ids))
        except Exception as e:
            print(f"[{label}] FAILED: {type(e).__name__}: {e}")

    section("5. VllmConfig dry-run (Engram / Mamba / 1-layer MTP)")
    from vllm.engine.arg_utils import EngineArgs
    try:
        args = EngineArgs(
            model=MODEL,
            trust_remote_code=True,
            tensor_parallel_size=4,
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.9,
            speculative_config={"method": "mtp", "num_speculative_tokens": 1},
            enforce_eager=True,
        )
        vcfg = args.create_engine_config()
        print("VllmConfig created OK")
        print("  architecture:", vcfg.model_config.architecture, "| resolved impl:", vcfg.model_config._model_info.architecture)
        print("  hf_config.model_type:", vcfg.model_config.hf_config.model_type,
              "text:", vcfg.model_config.hf_text_config.model_type,
              "quant:", vcfg.model_config.quantization)
        mc = vcfg.model_config.multimodal_config
        print("  multimodal_config:", type(mc).__name__ if mc else None, "language_model_only:", getattr(mc, "language_model_only", None))
        print("  mamba_cache_mode:", vcfg.cache_config.mamba_cache_mode,
              "prefix_caching:", vcfg.cache_config.enable_prefix_caching,
              "chunked_prefill:", vcfg.scheduler_config.enable_chunked_prefill)
        ec = vcfg.engram_config
        print("  engram_config:", ec, "cpu_offload:", getattr(ec, "cpu_offload", None),
              "dp_shared_memory:", getattr(ec, "dp_shared_memory", None),
              "parallel_size:", ec.get_parallel_size(vcfg.parallel_config) if ec else None)
        sc = vcfg.speculative_config
        print("  speculative:", sc.method, "num_speculative_tokens:", sc.num_speculative_tokens)
        dcfg = sc.draft_model_config
        print("  draft architectures:", dcfg.architectures, "model_type:", dcfg.hf_config.model_type,
              "n_predict:", getattr(dcfg.hf_config, "n_predict", None),
              "hc_mult:", getattr(dcfg.hf_config, "hc_mult", None),
              "resolved_impl:", dcfg._model_info.architecture)
        try:
            mac = dcfg.get_model_arch_config()
            print("  draft num_hidden_layers:", getattr(mac, "total_num_hidden_layers", None))
        except Exception as e:
            print("  draft arch config note:", type(e).__name__, str(e)[:300])
        print("  parallel tp:", vcfg.parallel_config.tensor_parallel_size,
              "pp:", vcfg.parallel_config.pipeline_parallel_size,
              "ep:", vcfg.parallel_config.enable_expert_parallel)
    except Exception as e:
        print("VllmConfig dry-run FAILED:", type(e).__name__, str(e)[:1200])
        traceback.print_exc()

    section("6. spawn child process plugin load")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_spawn_child, args=(q,))
    p.start()
    p.join(timeout=180)
    print("child exitcode:", p.exitcode)
    if not q.empty():
        print("child result:", q.get())
    else:
        print("child result: <no output>")

if __name__ == "__main__":
    main()
