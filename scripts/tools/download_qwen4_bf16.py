#!/usr/bin/env python3
"""Concurrent resumable downloader for Qwen/Qwen4-35B-A3B BF16 shards (ModelScope)."""
import concurrent.futures, hashlib, json, multiprocessing as mp, os, sys, threading, time, urllib.request, urllib.error

MODEL_DIR = "/workspace/models/Qwen4-35B-A3B"
META_PATH = "/workspace/oci_cache/qwen4_files_meta.json"
BASE_URL = "https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/resolve/master/"
CHUNK = 64 * 1024 * 1024
PROCS = 12
THREADS_PER_FILE = 4

def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

def state_path(final): return final + ".part.state.json"
def part_path(final): return final + ".part"

def save_state(sp, st):
    tmp = sp + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, sp)

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b: break
            h.update(b)
    return h.hexdigest()

def fetch_chunk(fd, name, idx, size):
    start = idx * CHUNK
    end = min(size, start + CHUNK) - 1
    length = end - start + 1
    url = BASE_URL + name
    last = None
    for attempt in range(10):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0",
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
            })
            with urllib.request.urlopen(req, timeout=180) as r:
                if r.status != 206:
                    raise RuntimeError(f"expected 206, got {r.status}")
                got = 0
                while got < length:
                    b = r.read(min(2 * 1024 * 1024, length - got))
                    if not b:
                        break
                    os.pwrite(fd, b, start + got)
                    got += len(b)
            if got != length:
                raise RuntimeError(f"short read {got}/{length}")
            return length
        except Exception as e:
            last = e
            time.sleep(min(2 ** min(attempt, 4), 12))
    raise RuntimeError(f"chunk {idx} of {name} failed: {last!r}")

def download_shard(job):
    name, size, expected_sha = job
    final = os.path.join(MODEL_DIR, name)
    if os.path.exists(final) and os.path.getsize(final) == size:
        if not expected_sha or sha256_file(final) == expected_sha:
            return (name, "cached", size, 0.0)
    if os.path.exists(final):
        os.remove(final)
    part = part_path(final)
    sp = state_path(final)
    lock = threading.Lock()
    # load/reset resume state
    st = None
    if os.path.exists(sp):
        try:
            st = json.load(open(sp))
        except Exception:
            st = None
    if st is None or st.get("size") != size or st.get("chunk_size") != CHUNK:
        with open(part, "wb") as f:
            f.truncate(size)
        st = {"size": size, "chunk_size": CHUNK, "sha256": expected_sha, "done": []}
        save_state(sp, st)
    elif (not os.path.exists(part)) or os.path.getsize(part) != size:
        with open(part, "wb") as f:
            f.truncate(size)
    done = set(st.get("done", []))
    total_chunks = (size + CHUNK - 1) // CHUNK
    todo = [i for i in range(total_chunks) if i not in done]
    log(f"SHARD START {name}: size={size/1e9:.3f}GB chunks={len(todo)}/{total_chunks} resume_done={len(done)}")
    t0 = time.time()
    fd = os.open(part, os.O_RDWR)
    try:
        def work(idx):
            fetch_chunk(fd, name, idx, size)
            with lock:
                done.add(idx)
                st["done"] = sorted(done)
                save_state(sp, st)
            return idx
        with concurrent.futures.ThreadPoolExecutor(max_workers=THREADS_PER_FILE) as ex:
            futs = [ex.submit(work, i) for i in todo]
            completed = 0
            for fu in concurrent.futures.as_completed(futs):
                fu.result()
                completed += 1
                if completed % 8 == 0 or completed == len(futs):
                    with lock:
                        ndone = len(done)
                    log(f"SHARD PROGRESS {name}: {ndone}/{total_chunks} chunks")
    finally:
        os.close(fd)
    # verify full sha256 before publishing
    got_sha = sha256_file(part)
    if expected_sha and got_sha != expected_sha:
        raise RuntimeError(f"sha256 mismatch for {name}: got {got_sha} expected {expected_sha}")
    os.replace(part, final)
    try: os.remove(sp)
    except FileNotFoundError: pass
    dt = time.time() - t0
    log(f"SHARD DONE {name}: {size/1e9:.3f}GB in {dt/60:.1f}min sha={got_sha[:16]} OK")
    return (name, "downloaded", size, dt)

def progress_thread(total_bytes, stop_evt):
    last_t, last_b, speed = time.time(), 0, 0.0
    while not stop_evt.wait(15):
        done_b = 0
        for f in os.listdir(MODEL_DIR):
            if f.endswith(".safetensors.part.state.json"):
                try:
                    st = json.load(open(os.path.join(MODEL_DIR, f)))
                    done_b += min(st["size"], len(st.get("done", [])) * CHUNK)
                except Exception:
                    pass
            elif f.endswith(".safetensors"):
                try: done_b += os.path.getsize(os.path.join(MODEL_DIR, f))
                except OSError: pass
        now = time.time(); dt = max(now - last_t, 1e-6)
        cur = (done_b - last_b) / dt / 1e6
        speed = cur if cur > 0 else speed * 0.8
        last_t, last_b = now, done_b
        eta = (total_bytes - done_b) / (speed * 1e6) if speed > 1e-3 else 0
        log(f"TOTAL {done_b/1e9:.2f}/{total_bytes/1e9:.2f} GB ({100*done_b/total_bytes:.1f}%) speed={speed:.1f} MB/s eta={eta/60:.1f} min")

def main():
    meta = json.load(open(META_PATH))
    shards = []
    for f in meta:
        if f.get("Type") == "blob" and f["Path"].endswith(".safetensors"):
            shards.append((f["Path"], f["Size"], f.get("Sha256", "")))
    shards.sort()
    total = sum(s[1] for s in shards)
    log(f"starting {len(shards)} shards, total {total/1e9:.2f} GB, procs={PROCS} threads/file={THREADS_PER_FILE} chunk={CHUNK//1024//1024}MB")
    stop = threading.Event()
    pt = threading.Thread(target=progress_thread, args=(total, stop), daemon=True)
    pt.start()
    t0 = time.time()
    errors = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=PROCS) as ex:
        futs = {ex.submit(download_shard, s): s[0] for s in shards}
        for fu in concurrent.futures.as_completed(futs):
            name = futs[fu]
            try:
                res = fu.result()
                log("RESULT", res)
            except Exception as e:
                log("ERROR", name, repr(e))
                errors.append((name, repr(e)))
    stop.set()
    dt = time.time() - t0
    log(f"ALL DONE in {dt/60:.2f} min, errors={len(errors)}")
    if errors:
        for e in errors: log("ERR", e)
        sys.exit(1)

if __name__ == "__main__":
    main()
