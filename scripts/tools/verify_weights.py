#!/usr/bin/env python3
"""Full integrity verification for Qwen4-35B-A3B safetensors shards."""
import hashlib, json, os, struct, sys

MODEL_DIR = "/workspace/models/Qwen4-35B-A3B"
META_PATH = "/workspace/oci_cache/qwen4_files_meta.json"

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def parse_safetensors_header(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError("file shorter than 8 bytes")
        header_len = struct.unpack("<Q", head)[0]
        if header_len <= 0 or header_len > 100 * 1024 * 1024 or 8 + header_len > size:
            raise ValueError(f"invalid header_len={header_len} for file_size={size}")
        raw = f.read(header_len)
        if len(raw) != header_len:
            raise ValueError("truncated header JSON")
        header = json.loads(raw.decode("utf-8"))
    data_len = size - 8 - header_len
    tensor_keys = []
    max_end = 0
    for k, v in header.items():
        if k == "__metadata__":
            continue
        offs = v.get("data_offsets")
        dtype = v.get("dtype")
        shape = v.get("shape")
        if dtype is None or shape is None or not isinstance(offs, list) or len(offs) != 2:
            raise ValueError(f"malformed tensor entry {k}: {v}")
        start, end = offs
        if not (0 <= start <= end <= data_len):
            raise ValueError(f"tensor {k} offsets {offs} out of range data_len={data_len}")
        max_end = max(max_end, end)
        tensor_keys.append(k)
    return header_len, data_len, tensor_keys, max_end, header.get("__metadata__")

def main():
    meta = {f["Path"]: f for f in json.load(open(META_PATH)) if f.get("Type") == "blob"}
    shards = sorted(p for p in meta if p.endswith(".safetensors"))
    idx = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))
    weight_map = idx["weight_map"]
    ok = True
    all_header_keys = {}
    for name in shards:
        path = os.path.join(MODEL_DIR, name)
        exp_size = meta[name]["Size"]; exp_sha = meta[name]["Sha256"]
        if not os.path.exists(path):
            print(f"MISSING {name}"); ok = False; continue
        size = os.path.getsize(path)
        if size != exp_size:
            print(f"SIZE MISMATCH {name}: {size} != {exp_size}"); ok = False; continue
        sha = sha256_file(path)
        if sha != exp_sha:
            print(f"SHA MISMATCH {name}: {sha} != {exp_sha}"); ok = False; continue
        try:
            hlen, dlen, keys, max_end, md = parse_safetensors_header(path)
        except Exception as e:
            print(f"HEADER FAIL {name}: {e!r}"); ok = False; continue
        expected_keys = sorted(k for k, s in weight_map.items() if s == name)
        if sorted(keys) != expected_keys:
            print(f"KEY MISMATCH {name}: header={len(keys)} index={len(expected_keys)} missing_in_header={sorted(set(expected_keys)-set(keys))[:5]} extra={sorted(set(keys)-set(expected_keys))[:5]}")
            ok = False
        for k in keys:
            if k in all_header_keys:
                print(f"DUPLICATE KEY {k}: {name} and {all_header_keys[k]}"); ok = False
            all_header_keys[k] = name
        print(f"OK {name}: size={size} sha256={sha[:16]}.. header={hlen}B data={dlen}B tensors={len(keys)} max_offset_end={max_end}/{dlen}")
        sys.stdout.flush()
    # index coverage
    missing_from_headers = sorted(set(weight_map) - set(all_header_keys))
    extra_in_headers = sorted(set(all_header_keys) - set(weight_map))
    print(f"INDEX total_keys={len(weight_map)} header_total_keys={len(all_header_keys)} missing={len(missing_from_headers)} extra={len(extra_in_headers)}")
    if missing_from_headers: print("  missing sample:", missing_from_headers[:10]); ok = False
    if extra_in_headers: print("  extra sample:", extra_in_headers[:10]); ok = False
    print("WEIGHT INTEGRITY:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
