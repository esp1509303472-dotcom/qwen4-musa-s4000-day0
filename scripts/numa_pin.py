#!/usr/bin/env python3
"""node0 physical-core isolation launcher/wrapper for vLLM.

Topology observed on this host (Intel Xeon Gold 6430, 2 sockets):
  NUMA node0 = CPUs 0-31 (physical cores 0-31) + 64-95 (their HT siblings)
  NUMA node1 = CPUs 32-63 + 96-127 (unused by the 4 S4000 GPUs)
  Current restore.sh: `taskset -c 0-31,64-95 vllm serve ...` -> every vLLM
  process/thread inherits the full 64-LPU node0 mask, including HT siblings.

This wrapper launches a command (e.g. scripts/launch.sh) and then
continuously pins every process in its process tree and all of its threads
(including newly created threads) to disjoint node0 *physical* cores:

  default map (all masks disjoint, no HT siblings 64-95 used):
    APIServer / main vllm / helpers : 0-3   (4 physical cores)
    EngineCore                      : 4-5   (2 physical cores)
    Worker_TP0                      : 6-11  (6 physical cores)
    Worker_TP1                      : 12-17 (6 physical cores)
    Worker_TP2                      : 18-23 (6 physical cores)
    Worker_TP3                      : 24-29 (6 physical cores)
    pinner + spare/tooling          : 30-31 (2 physical cores)

Why continuous pinning: MCCL sets its own affinity to the GPU's CPU
affinity (all node0 CPUs incl. HT siblings) during communicator init; the
poller re-applies the disjoint masks to every TID after that and catches
newly spawned threads.  Optionally export MCCL_IGNORE_CPU_AFFINITY=1 in the
launched environment if you also want to suppress MCCL's affinity call.

Safety:
  * `--inspect` is read-only and can be run against the live service.
  * Launch mode refuses to start if a live `vllm serve` process or :8000
    listener exists unless `--allow-existing-service` is passed.
  * The live service is never touched by this script unless explicitly
    launched as its child; do not run launch mode while :8000 is live.

Usage:
  python3 numa_pin_vllm.py --inspect
  python3 numa_pin_vllm.py --dry-run
  # stop any running service first: python3 numa_pin_vllm.py -- /workspace/backups/default_686.17/restore.sh
  # keep service logs as usual by redirecting wrapper stdout/stderr:
  python3 numa_pin_vllm.py -- bash /workspace/backups/default_686.17/restore.sh \
    > logs/vllm_numa_pinned.log 2>&1
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import socket
import subprocess
import sys
import time
from typing import Dict, Iterable, List, Optional, Set, Tuple

DEFAULT_API = "0-3"
DEFAULT_ENGINE = "4-5"
DEFAULT_WORKERS = "6-11;12-17;18-23;24-29"
DEFAULT_PINNER = "30-31"


def _parse_cpu_list(spec: str) -> List[int]:
    cpus: Set[int] = set()
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a_i, b_i = int(a), int(b)
            if b_i < a_i:
                raise ValueError(f"descending CPU range: {part}")
            cpus.update(range(a_i, b_i + 1))
        else:
            cpus.add(int(part))
    if not cpus:
        raise ValueError(f"empty CPU list: {spec!r}")
    return sorted(cpus)


def _fmt_cpu_list(cpus: Iterable[int]) -> str:
    vals = sorted(set(int(c) for c in cpus))
    if not vals:
        return ""
    out: List[str] = []
    start = prev = vals[0]
    for c in vals[1:]:
        if c == prev + 1:
            prev = c
            continue
        out.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = c
    out.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(out)


def _node0_cpus() -> List[int]:
    try:
        raw = open("/sys/devices/system/node/node0/cpulist", "r").read().strip()
        return _parse_cpu_list(raw)
    except Exception:
        return list(range(0, 32)) + list(range(64, 96))


def _physical_node0_cpus() -> List[int]:
    node0 = _node0_cpus()
    physical: List[int] = []
    seen_siblings: Set[int] = set()
    for cpu in node0:
        try:
            sib_raw = open(
                f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
            ).read().strip()
            sibs = _parse_cpu_list(sib_raw)
        except Exception:
            sibs = [cpu]
        key = min(sibs)
        if key in seen_siblings:
            continue
        seen_siblings.add(key)
        physical.append(min(sibs))
    return sorted(physical)


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def _read_cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _read_comm(pid: int) -> str:
    try:
        return open(f"/proc/{pid}/comm", "r").read().strip()
    except OSError:
        return ""


def _pid_exists(pid: int) -> bool:
    return os.path.isdir(f"/proc/{pid}")


def _proc_state(pid: int) -> str:
    try:
        data = open(f"/proc/{pid}/stat", "r").read()
        idx = data.rfind(")")
        if idx < 0:
            return "?"
        return data[idx + 2 :].split()[0]
    except Exception:
        return "?"


def _ppid_map() -> Dict[int, int]:
    out: Dict[int, int] = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            data = open(f"/proc/{pid}/stat", "r").read()
            idx = data.rfind(")")
            if idx < 0:
                continue
            fields = data[idx + 2 :].split()
            # fields[0] = state, fields[1] = ppid
            out[pid] = int(fields[1])
        except Exception:
            continue
    return out


def _descendants(root_pid: int) -> List[int]:
    ppid = _ppid_map()
    children: Dict[int, List[int]] = {}
    for pid, parent in ppid.items():
        children.setdefault(parent, []).append(pid)
    result: List[int] = []
    stack = [root_pid]
    seen: Set[int] = set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        if _pid_exists(p):
            result.append(p)
        stack.extend(children.get(p, []))
    return result


def _thread_ids(pid: int) -> List[int]:
    try:
        return sorted(int(x) for x in os.listdir(f"/proc/{pid}/task") if x.isdigit())
    except OSError:
        return []


def _affinity_of_pid(pid: int) -> Set[int]:
    try:
        return set(os.sched_getaffinity(pid))
    except OSError:
        return set()


def _inspect() -> int:
    node0 = _node0_cpus()
    physical = _physical_node0_cpus()
    ht = sorted(set(node0) - set(physical))
    print(
        f"node0 cpus={_fmt_cpu_list(node0)} physical={_fmt_cpu_list(physical)} "
        f"ht_siblings={_fmt_cpu_list(ht)}"
    )
    print(
        f"default plan: API={DEFAULT_API} Engine={DEFAULT_ENGINE} "
        f"Workers={DEFAULT_WORKERS} Pinner={DEFAULT_PINNER}"
    )
    rows: List[Tuple[int, int, str, int, str, str]] = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        comm = _read_comm(pid)
        cmd = _read_cmdline(pid)
        if _proc_state(pid) in ("Z", "X", "?"):
            continue
        if not cmd:
            continue
        match = (
            "vllm serve" in cmd
            or "VLLM::EngineCore" in cmd
            or "VLLM::Worker_TP" in cmd
            or "VLLM::Worker_TP" in comm
            or "VLLM::EngineCor" in comm
            or "APIServer" in comm
        )
        if not match:
            continue
        ppid = _ppid_map().get(pid, 0)
        tids = _thread_ids(pid)
        mask = _affinity_of_pid(pid)
        psrs: List[int] = []
        for tid in tids[:12]:
            try:
                data = open(f"/proc/{pid}/task/{tid}/stat", "r").read()
                idx = data.rfind(")")
                fields = data[idx + 2 :].split()
                psrs.append(int(fields[36]))  # processor field (field 39)
            except Exception:
                pass
        rows.append(
            (
                pid,
                ppid,
                comm,
                len(tids),
                _fmt_cpu_list(mask),
                ",".join(str(x) for x in psrs),
            )
        )
    print("PID\tPPID\tCOMM\tTHREADS\tALLOWED_MASK\tSAMPLE_TID_PSR")
    for row in sorted(rows):
        print("\t".join(str(x) for x in row))
    return 0


def _live_vllm_pids() -> List[int]:
    pids: List[int] = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        comm = _read_comm(pid)
        cmd = _read_cmdline(pid)
        if _proc_state(pid) in ("Z", "X", "?"):
            continue
        if not cmd:
            continue
        if (
            ("vllm" in cmd and "serve" in cmd)
            or "VLLM::EngineCore" in cmd
            or "VLLM::Worker_TP" in cmd
            or comm in ("VLLM::EngineCor", "VLLM::Worker_TP")
        ):
            pids.append(pid)
    return sorted(pids)


def _parse_worker_lists(spec: str) -> List[List[int]]:
    parts = [p.strip() for p in spec.split(";") if p.strip()]
    if not parts:
        raise ValueError("no worker CPU lists provided")
    return [_parse_cpu_list(p) for p in parts]


def _classify(pid: int, root_pid: int, comm: str, cmd: str) -> Tuple[str, Optional[int]]:
    m = re.search(r"Worker_TP(\d+)", cmd) or re.search(r"Worker_TP(\d+)", comm)
    if m:
        return "worker", int(m.group(1))
    if "Worker_TP" in cmd or "Worker_TP" in comm:
        return "worker", None
    if "EngineCore" in cmd or "EngineCore" in comm or "VLLM::EngineCor" in comm:
        return "engine", None
    if pid == root_pid:
        return "api", None
    return "api", None


class _Pinner:
    def __init__(
        self,
        root_pid: int,
        masks: Dict[str, object],
        log=print,
    ):
        self.root_pid = root_pid
        self.api_mask: Set[int] = set(masks["api"])
        self.engine_mask: Set[int] = set(masks["engine"])
        self.worker_masks: List[Set[int]] = [set(x) for x in masks["workers"]]
        self.log = log
        self._last_masks: Dict[Tuple[int, str], Set[int]] = {}
        self._warned_extra_workers = False

    def _target_for(self, pid: int, comm: str, cmd: str, fallback_rank: int) -> Tuple[str, Set[int]]:
        kind, rank = _classify(pid, self.root_pid, comm, cmd)
        if kind == "engine":
            return "engine", self.engine_mask
        if kind == "worker":
            r = rank if rank is not None else fallback_rank
            if r < 0:
                r = 0
            if r >= len(self.worker_masks):
                if not self._warned_extra_workers:
                    self.log(
                        f"numa_pin_vllm: WARN worker rank {r} exceeds configured "
                        f"worker masks ({len(self.worker_masks)}); reusing last mask"
                    )
                    self._warned_extra_workers = True
                r = len(self.worker_masks) - 1
            return f"worker{rank if rank is not None else fallback_rank}", self.worker_masks[r]
        return "api", self.api_mask

    def scan_and_pin(self) -> None:
        pids = _descendants(self.root_pid)
        if not pids:
            return
        # Fallback rank assignment for workers whose argv/comm lacks the rank.
        worker_pids = []
        for pid in pids:
            comm = _read_comm(pid)
            cmd = _read_cmdline(pid)
            kind, rank = _classify(pid, self.root_pid, comm, cmd)
            if kind == "worker" and rank is None:
                worker_pids.append(pid)
        fallback_rank = {pid: i for i, pid in enumerate(sorted(worker_pids))}

        for pid in pids:
            comm = _read_comm(pid)
            cmd = _read_cmdline(pid)
            kind, rank = _classify(pid, self.root_pid, comm, cmd)
            label, target = self._target_for(pid, comm, cmd, fallback_rank.get(pid, -1))
            if not target:
                continue
            changed = 0
            for tid in _thread_ids(pid):
                try:
                    cur = os.sched_getaffinity(tid)
                    if cur != target:
                        os.sched_setaffinity(tid, target)
                        changed += 1
                except (ProcessLookupError, PermissionError, FileNotFoundError, OSError):
                    pass
            key = (pid, label)
            if self._last_masks.get(key) != target:
                self._last_masks[key] = set(target)
                self.log(
                    f"numa_pin_vllm: pid={pid} ppid={_ppid_map().get(pid, 0)} "
                    f"comm={comm or '?'} class={label} -> cpus={_fmt_cpu_list(target)}"
                    + (f" (re-pinned {changed} tids)" if changed else "")
                )
            elif changed:
                self.log(
                    f"numa_pin_vllm: pid={pid} comm={comm or '?'} class={label} "
                    f"re-pinned {changed} drifted tids -> {_fmt_cpu_list(target)}"
                )


def _validate_masks(args: argparse.Namespace):
    node0 = set(_node0_cpus())
    api = _parse_cpu_list(args.api_cpus)
    engine = _parse_cpu_list(args.engine_cpus)
    workers = _parse_worker_lists(args.worker_cpus)
    pinner = _parse_cpu_list(args.pinner_cpus)
    groups = [("api", api), ("engine", engine), ("pinner", pinner)] + [
        (f"worker{i}", w) for i, w in enumerate(workers)
    ]
    used: Dict[int, str] = {}
    for name, cpus in groups:
        for c in cpus:
            if c not in node0:
                raise SystemExit(
                    f"CPU {c} in {name} is not in NUMA node0 ({_fmt_cpu_list(node0)})"
                )
            if c in used:
                raise SystemExit(
                    f"CPU {c} assigned to both {used[c]} and {name}; masks must be disjoint"
                )
            used[c] = name
    return {
        "api": api,
        "engine": engine,
        "workers": workers,
        "pinner": pinner,
        "node0": node0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--inspect", action="store_true", help="read-only current placement dump")
    parser.add_argument("--dry-run", action="store_true", help="print validated plan and exit")
    parser.add_argument("--allow-existing-service", action="store_true")
    parser.add_argument("--service-port", type=int, default=8000)
    parser.add_argument("--api-cpus", default=DEFAULT_API)
    parser.add_argument("--engine-cpus", default=DEFAULT_ENGINE)
    parser.add_argument(
        "--worker-cpus",
        default=DEFAULT_WORKERS,
        help="semicolon-separated per-TP-rank CPU lists, default " + DEFAULT_WORKERS,
    )
    parser.add_argument("--pinner-cpus", default=DEFAULT_PINNER)
    parser.add_argument("--restore-script", default="", help="launch bash <path> instead of trailing command")
    parser.add_argument("--poll-fast-s", type=float, default=0.25)
    parser.add_argument("--poll-slow-s", type=float, default=1.0)
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.inspect:
        return _inspect()

    try:
        masks = _validate_masks(args)
    except ValueError as exc:
        print(f"numa_pin_vllm: invalid CPU map: {exc}", file=sys.stderr)
        return 2

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if args.restore_script:
        cmd = ["/bin/bash", args.restore_script]

    print(
        "numa_pin_vllm: plan "
        f"API={_fmt_cpu_list(masks['api'])} "
        f"Engine={_fmt_cpu_list(masks['engine'])} "
        "Workers="
        + ";".join(_fmt_cpu_list(w) for w in masks["workers"])
        + f" Pinner={_fmt_cpu_list(masks['pinner'])} "
        "(HT siblings 64-95 excluded)",
        flush=True,
    )
    if args.dry_run:
        print("numa_pin_vllm: dry-run complete; not launching.", flush=True)
        return 0
    if not cmd:
        print(
            "numa_pin_vllm: nothing to launch. Use --inspect/--dry-run or pass "
            "`-- <command...>` or --restore-script PATH.",
            file=sys.stderr,
        )
        return 2

    if not args.allow_existing_service:
        live = _live_vllm_pids()
        if live or _port_open(args.service_port):
            print(
                "numa_pin_vllm: REFUSING to launch: live vllm service detected "
                f"(pids={live}, port {args.service_port} open={_port_open(args.service_port)}). "
                "Stop it first or pass --allow-existing-service only for a "
                "non-service test command.",
                file=sys.stderr,
            )
            return 2

    # Keep the pinner off the main process masks.
    try:
        os.sched_setaffinity(0, set(masks["pinner"]))
    except OSError as exc:
        print(f"numa_pin_vllm: WARN could not pin pinner: {exc}", file=sys.stderr)

    all_physical = _physical_node0_cpus()

    def _child_preexec():
        # Restrict the child tree to node0 physical cores before exec; the
        # continuous pinner then applies the disjoint per-process masks.
        os.sched_setaffinity(0, set(all_physical))

    print(f"numa_pin_vllm: launching: {' '.join(cmd)}", flush=True)
    child = subprocess.Popen(
        cmd,
        preexec_fn=_child_preexec,
        start_new_session=True,
    )
    pinner = _Pinner(
        child.pid,
        {
            "api": masks["api"],
            "engine": masks["engine"],
            "workers": masks["workers"],
        },
        log=lambda msg: print(msg, flush=True),
    )
    stop_signal: List[int] = []

    def _handler(signum, frame):
        stop_signal.append(signum)
        try:
            os.killpg(child.pid, signum)
        except OSError:
            pass

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)

    t_start = time.monotonic()
    try:
        while True:
            rc = child.poll()
            if rc is not None:
                break
            try:
                pinner.scan_and_pin()
            except Exception as exc:
                print(f"numa_pin_vllm: scan error: {exc}", flush=True)
            elapsed = time.monotonic() - t_start
            interval = args.poll_fast_s if elapsed < 30.0 else args.poll_slow_s
            time.sleep(max(0.05, interval))
        # Final pass for processes still alive at child exit.
        try:
            pinner.scan_and_pin()
        except Exception:
            pass
        return int(child.returncode if child.returncode is not None else 0)
    finally:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                child.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except OSError:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
