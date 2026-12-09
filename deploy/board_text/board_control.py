#!/usr/bin/env python3
"""Verify board assets and run one text generation event."""
from __future__ import annotations

import argparse
import hashlib
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import struct
import time

_config = json.loads((Path(__file__).resolve().parent / "text_config.json").read_text())
BOARD_ROOT = Path(_config["board_root"])
PACKAGE = Path(_config["package_root"])
RUNTIME = Path(_config["runtime_path"])
RUNTIME_ENV = Path(_config["runtime_env_path"])
BOOT = Path("/proc/sys/kernel/random/boot_id")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_env(path: Path) -> dict[str, str]:
    return {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), **json.loads(path.read_text())}


def identity(pid: int):
    try:
        text = (Path("/proc") / str(pid) / "stat").read_text()
        fields = text[text.rfind(")") + 2:].split()
        return {"pid": pid, "starttime": int(fields[19]),
                "pgrp": int(fields[2]), "sid": int(fields[3])}
    except (OSError, ValueError, IndexError):
        return None


def snapshot() -> dict:
    mem = {}
    for row in Path("/proc/meminfo").read_text().splitlines():
        if ":" in row:
            key, value = row.split(":", 1)
            mem[key] = value.strip()
    policies = {}
    for p in (
        Path("/sys/devices/system/cpu/cpufreq/policy4/scaling_governor"),
        Path("/sys/devices/system/cpu/cpufreq/policy4/scaling_min_freq"),
        Path("/sys/devices/system/cpu/cpufreq/policy4/scaling_max_freq"),
        Path("/sys/devices/system/cpu/cpufreq/policy6/scaling_governor"),
        Path("/sys/devices/system/cpu/cpufreq/policy6/scaling_min_freq"),
        Path("/sys/devices/system/cpu/cpufreq/policy6/scaling_max_freq"),
        Path("/sys/class/devfreq/fdab0000.npu/governor"),
        Path("/sys/class/devfreq/fdab0000.npu/min_freq"),
        Path("/sys/class/devfreq/fdab0000.npu/max_freq"),
    ):
        if p.exists():
            policies[str(p)] = p.read_text().strip()
    return {"boot_id": BOOT.read_text().strip(),
            "mem_available_kib": int(mem.get("MemAvailable", "0 kB").split()[0]),
            "policy": policies, "meminfo": mem}



def external_model_processes():
    """Read-only maintenance-window check; third-party processes do not honor Q11 flock."""
    found=[]
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit(): continue
        try:
            exe=os.path.basename(os.readlink(entry/'exe')).lower()
            if any(key in exe for key in ('qwen35', 'rknn_llm', 'rkllm', 'llama-server')):
                found.append({'pid':int(entry.name),'exe':exe,'identity':identity(int(entry.name))})
        except (OSError,ValueError): continue
    return found

def run(args: argparse.Namespace) -> int:
    event = args.event
    if args.profile:
        raise SystemExit('in-process profile snapshot is not available for this candidate')
    if not event.replace("-", "").replace("_", "").isalnum():
        raise SystemExit("invalid event id")
    event_root = BOARD_ROOT / "events" / event
    if event_root.exists():
        raise SystemExit("refuse to overwrite existing event")
    input_path = Path(args.input).resolve(strict=True)
    data = input_path.read_bytes()
    event_root.mkdir(parents=True)
    def reject(reason):
        atomic(event_root / "DONE.json", {"schema":"Q11_REJECT_V1", "event":event,
            "state":"REJECTED", "reason":reason, "input_sha256":hashlib.sha256(data).hexdigest(),
            "device_initializations":0, "published_ids":[]})
        raise SystemExit(reason)
    if not data or len(data) % 8 or len(data) // 8 > 255:
        reject("input must contain 1..255 little-endian int64 IDs")
    tokens = struct.unpack("<%dq" % (len(data)//8), data)
    if any(token < 0 or token >= 248320 for token in tokens): reject("input token outside vocabulary")
    if not 1 <= args.max_new_tokens <= 255: reject("max-new-tokens must be in 1..255")
    if len(tokens) + args.max_new_tokens - 1 > args.capacity: reject("request exceeds capacity")
    event_input = event_root / "input_ids.i64le.bin"
    event_input.write_bytes(data)
    expected_sha = sha(event_input)
    env = read_env(RUNTIME_ENV)
    env.update({"BQ62_VALIDATE_HEAD": args.validate_head,
                "BQ58_HEAD_POLICY": args.head_policy,
                # Q10 owns the M25 transaction itself.  The legacy BQ63
                # overlap-prefill dispatcher is a different route and must
                # stay disabled even when the VOCAB3 head is parallel.
                "BQ63_PREFILL_HEAD": "OFF",
                "Q10_MAX_NEW_TOKENS": str(args.max_new_tokens),
                "Q10_REQUEST_CAPACITY": str(args.capacity),
                "Q10_PREFILL_WIDTH": args.prefill_width,
                "Q10_PREFILL_VALIDATE_HEAD": args.prefill_validate_head,
                "QWEN_RUNTIME_PATH": str(RUNTIME),
                "LD_LIBRARY_PATH": str(RUNTIME.parent)})
    if args.q11_diag:
        env["Q11_DIAG_TIMING"] = "1"
    if args.q11_parent_diag:
        env["Q11_DIAG_TIMING"] = "1"
        env["Q11_DIAG_PARENT"] = "1"
    if args.q11_sequence_fail_index is not None:
        env["Q11_SEQUENCE_FAIL_AT"] = str(args.q11_sequence_fail_index)
    if args.runner_mode == "q5-sequence":
        env.update({"Q10_MODE": args.mode, "Q10_PREFILL_IDS": str(event_input)})
    else:
        env.update({"BQ54_MODE": "LINEAR_FAULT", "BQ54_R_EVENT_ID": event})
        if args.head_fault_site:
            env["BQ58_SHARD_HEAD_FAULT_SITE"] = args.head_fault_site
    if args.recovery_case:
        env["Q10_RECOVERY_CASE"] = args.recovery_case
    if args.capture_numeric:
        env["Q10_CAPTURE_NUMERIC"] = "1"
    if args.causal_capture:
        causal_dir = event_root / "causal"
        causal_dir.mkdir()
        env["Q10_CAUSAL_DIR"] = str(causal_dir)
    if args.profile:
        env["BQ57_PROFILE_MODE"] = args.profile
    if args.diagnostic_step:
        env["Q10_DIAG_STEP"] = "1"
    if args.cap_only:
        env["Q10_STOP_POLICY"] = "CAP_ONLY"
    if args.pad_fill is not None:
        env["Q10_PAD_FILL_VALUE"] = str(args.pad_fill)
    sequence_inputs = []
    if args.sequence_ids:
        sequence_path = Path(args.sequence_ids).resolve(strict=True)
        env["Q10_SEQUENCE_IDS"] = str(sequence_path)
        for line in sequence_path.read_text().splitlines():
            if line.strip():
                path = Path(line.strip()).resolve(strict=True)
                raw = path.read_bytes()
                size = len(raw)
                if size == 0 or size % 8 or size//8 > 255:
                    reject('invalid sequence input ID stream')
                sequence_tokens = struct.unpack('<%dq' % (size//8), raw)
                if any(v < 0 or v >= 248320 for v in sequence_tokens): reject('sequence token outside vocabulary')
                if len(sequence_tokens) + args.max_new_tokens - 1 > args.capacity: reject('sequence request exceeds capacity')
                sequence_inputs.append({'path':str(path),'count':size//8,'sha256':sha(path)})
        if not sequence_inputs or len(sequence_inputs)>64:
            reject('sequence input count outside 1..64')
    for width in (8, 16):
        directory=getattr(args, f'graph_m{width}_dir')
        digest=getattr(args, f'graph_m{width}_sha')
        layers=getattr(args, f'graph_m{width}_layers')
        if directory:
            if not digest or not layers: raise SystemExit('extra graph directory needs index SHA and layer set')
            env[f'Q10_FFN_M{width}_DIR']=str(Path(directory).resolve(strict=True))
            env[f'Q10_FFN_M{width}_INDEX_SHA256']=digest
            env[f'Q10_FFN_M{width}_LAYERS']=layers
    if args.fixed_feedback_ids:
        values = [int(item) for item in args.fixed_feedback_ids.split(",") if item]
        if len(values) > args.max_new_tokens - 1 or any(v < 0 or v >= 248320 for v in values):
            reject("fixed feedback exceeds cap or vocabulary")
        local = event_root / "fixed_feedback_ids.i64le.bin"
        local.write_bytes(struct.pack("<%dq" % len(values), *values))
        env["Q10_FIXED_FEEDBACK_IDS"] = str(local)
    if args.fault_stage:
        env["Q10_FAIL_STAGE"] = args.fault_stage
    if args.fault_start is not None:
        env["Q10_FAIL_START"] = str(args.fault_start)
    binary = BOARD_ROOT / "bin" / args.build
    try:
        if not binary.is_file() or sha(binary) != args.binary_sha:
            raise SystemExit("candidate binary SHA mismatch")
        if sha(RUNTIME) != args.runtime_sha:
            raise SystemExit("isolated Runtime SHA mismatch")
        cached = {}
        for name, expected in _config["asset_sha256"].items():
            path = Path(name)
            if not path.is_file(): raise SystemExit("missing shared asset: " + name)
            if not path.resolve().is_relative_to(Path(_config["shared_root"]).resolve()): raise SystemExit("shared asset escaped root: " + name)
            st = path.stat(); key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            if key not in cached: cached[key] = sha(path)
            if cached[key] != expected: raise SystemExit("SHA mismatch shared asset: " + name)
    except (OSError, SystemExit) as error:
        done = {"schema": "Q104_BOARD_DONE_V1", "event": event, "state": "FAIL", "phase": "preflight", "error": str(error), "input_sha256": expected_sha, "input_count": len(data)//8, "binary_sha256": args.binary_sha, "runtime_sha256": args.runtime_sha, "process_started": False, "published_ids": [], "feedback_ids": []}
        done["sha256"] = {"input_ids.i64le.bin": sha(event_input)}
        atomic(event_root / "DONE.json", done)
        print(json.dumps(done), flush=True)
        return 1
    inherited_lock = os.environ.get("Q11_LOCK_FD")
    owned_lock = None
    lock_path = Path(_config.get("q11_device_lock", str(BOARD_ROOT.parent / "npu_owner.lock")))
    if inherited_lock:
        descriptor = int(inherited_lock)
        st_fd, st_path = os.fstat(descriptor), lock_path.stat()
        if (st_fd.st_dev, st_fd.st_ino) != (st_path.st_dev, st_path.st_ino): reject("inherited lock is not the Q11 device inode")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not inherited_lock:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        owned_lock = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(owned_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(owned_lock)
            reject("device already owned; zero RKNN initialization")
        inherited_lock = str(owned_lock)
    external = external_model_processes()
    if external:
        if owned_lock is not None: os.close(owned_lock)
        reject("external model process detected: " + json.dumps(external))
    before = snapshot()
    atomic(event_root / "RUNNING.json", {
        "schema": "Q104_BOARD_RUNNING_V1", "event": event,
        "boot_id": before["boot_id"], "input_sha256": expected_sha,
        "input_count": len(data) // 8, "binary_sha256": args.binary_sha,
        "runtime_sha256": args.runtime_sha, "head_policy": args.head_policy,
        "validate_head": args.validate_head, "capacity": args.capacity,
                    "prefill_validate_head": args.prefill_validate_head, "prefill_width": args.prefill_width,
                    "runner_mode": args.runner_mode,
                    "head_fault_site": args.head_fault_site, "sequence_inputs":sequence_inputs})
    stdout = (event_root / "stdout.txt").open("w")
    stderr = (event_root / "stderr.txt").open("w")

    def limits():
        import resource
        resource.setrlimit(resource.RLIMIT_NOFILE, (8192, 8192))
        os.sched_setaffinity(0, {4, 5, 6, 7})

    command = [str(binary), str(PACKAGE), str(PACKAGE / "inputs/CASE_H04_D32"),
               str(event_root / "run"), "H24_GREEDY_MM", args.runner_mode, "0", "resident"]
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=BOARD_ROOT, env=env,
                               stdout=stdout, stderr=stderr,
                               start_new_session=True, preexec_fn=limits,
                               pass_fds=(int(inherited_lock),) if inherited_lock else ())
    if owned_lock is not None: os.close(owned_lock)
    child = identity(process.pid)
    running = json.loads((event_root / "RUNNING.json").read_text())
    running.update({"child": child, "command": command,
                    "ready": str(event_root / "run/Q10_READY.json"),
                    "ready_limit_s": 600, "total_limit_s": 1800})
    atomic(event_root / "RUNNING.json", running)
    ready_observed = None
    resource_sampled = False
    while process.poll() is None:
        if ready_observed is None and (event_root / "run/Q10_READY.json").is_file():
            ready_observed = time.monotonic() - started
        if args.resource_sample and ready_observed is not None and not resource_sampled:
            observed = {'monotonic_ns':time.monotonic_ns(), 'pid':process.pid}
            for name in ('status','smaps_rollup','maps'):
                try: observed[name]=(Path('/proc')/str(process.pid)/name).read_text()
                except OSError as exc: observed[name+'_error']=repr(exc)
            for name,path in [('meminfo','/proc/meminfo'),('dma_bufinfo','/sys/kernel/debug/dma_buf/bufinfo')]:
                try: observed[name]=Path(path).read_text()
                except OSError as exc: observed[name+'_error']=repr(exc)
            atomic(event_root/'resource_ready.json',observed)
            resource_sampled = True
        if time.monotonic() - started > 1800:
            if child and identity(process.pid) == child:
                os.killpg(process.pid, signal.SIGTERM)
            break
        time.sleep(0.2)
    if process.poll() is None:
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if child and identity(process.pid) == child:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
    stdout.close(); stderr.close()
    after = snapshot()
    report_path = event_root / "run/route_report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else None
    done = {"schema": "Q104_BOARD_DONE_V1", "event": event,
            "state": "PASS" if process.returncode == 0 and report else "FAIL",
            "input_sha256": expected_sha, "input_count": len(data) // 8,
            "binary_sha256": args.binary_sha, "runtime_sha256": args.runtime_sha,
            "process": {"pid": process.pid, "starttime": child.get("starttime") if child else None,
                         "exit_code": process.returncode, "ready_observed_s": ready_observed,
                         "elapsed_s": time.monotonic() - started},
            "report": report, "before": before, "after": after,
            "sequence_inputs":sequence_inputs,
            "experiment_options": {"prefill_validate_head": args.prefill_validate_head, "prefill_width": args.prefill_width, "pad_fill": args.pad_fill,
                                   "sequence_ids": args.sequence_ids, "validate_head": args.validate_head,
                                   "head_policy": args.head_policy, "capacity": args.capacity,
                                   "mode": args.mode, "recovery_case": args.recovery_case,
                                   "cap_only": args.cap_only, "capture_numeric": args.capture_numeric,
                                   "causal_capture": args.causal_capture, "profile": args.profile, "diagnostic_step":args.diagnostic_step,
                                   "resource_sample": args.resource_sample,
                                   "graph_m8": [args.graph_m8_dir,args.graph_m8_sha,args.graph_m8_layers],
                                   "graph_m16": [args.graph_m16_dir,args.graph_m16_sha,args.graph_m16_layers]},
            "command": command}
    done["sha256"] = {p.relative_to(event_root).as_posix(): sha(p) for p in sorted(event_root.rglob("*")) if p.is_file() and p.name != "DONE.json"}
    atomic(event_root / "DONE.json", done)
    print(json.dumps(done, ensure_ascii=False), flush=True)
    return 0 if done["state"] == "PASS" else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["run"])
    parser.add_argument("--event", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--build", default="qwen35-text-rk3588-aarch64")
    parser.add_argument("--binary-sha", required=True)
    parser.add_argument("--runtime-sha", default="d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8")
    parser.add_argument("--mode", default="CHECKS", choices=["CHECKS", "TIMING", "QUALITY", "RECOVERY"])
    parser.add_argument("--runner-mode", default="q5-sequence", choices=["q5-sequence", "q56-ffn-fault"])
    parser.add_argument("--head-fault-site", choices=["HEAD_LANE1_P", "HEAD_LANE2_D"])
    parser.add_argument("--recovery-case", choices=["PREFILL_BLOCK", "PREFILL_HEAD", "DECODE_HEAD"])
    parser.add_argument("--capture-numeric", action="store_true")
    parser.add_argument("--causal-capture", action="store_true")
    parser.add_argument("--profile", choices=['COARSE','DETAIL'])
    parser.add_argument("--diagnostic-step", action="store_true")
    parser.add_argument("--q11-diag", action="store_true")
    parser.add_argument("--q11-parent-diag", action="store_true")
    parser.add_argument("--q11-sequence-fail-index", type=int)
    parser.add_argument("--resource-sample", action="store_true")
    parser.add_argument("--cap-only", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--pad-fill", type=float)
    parser.add_argument("--sequence-ids")
    for width in (8, 16):
        parser.add_argument(f'--graph-m{width}-dir')
        parser.add_argument(f'--graph-m{width}-sha')
        parser.add_argument(f'--graph-m{width}-layers', choices=['L0_23','ALL'])
    parser.add_argument("--fixed-feedback-ids")
    parser.add_argument("--fault-stage", choices=["PREFILL_BEFORE_COMMIT", "HEAD_BEFORE_COMMIT", "DECODE_BEFORE_COMMIT"])
    parser.add_argument("--fault-start", type=int)
    parser.add_argument("--head-policy", choices=["VOCAB3_SERIAL", "VOCAB3_PAR"], default="VOCAB3_SERIAL")
    parser.add_argument("--validate-head", choices=["SERIAL", "OVERLAP_D"], default="SERIAL")
    parser.add_argument("--capacity", type=int, choices=[64, 128, 256], default=256)
    parser.add_argument("--prefill-validate-head", choices=["SERIAL", "OVERLAP"], default="SERIAL")
    parser.add_argument("--prefill-width", choices=["M25", "P25PAD", "AUTO20", "M1", "P0", "M8", "M16", "M16_8"], default="M25")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
