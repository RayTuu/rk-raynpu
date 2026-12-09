"""Serial, bounded board event launcher. Run in nohup/setsid on the board."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback

BOOT = Path("/proc/sys/kernel/random/boot_id")
CPU = Path("/sys/devices/system/cpu/cpufreq")
NPU = Path("/sys/class/devfreq/fdab0000.npu")
NPU_LOAD = Path("/sys/kernel/debug/rknpu/load")
EVENTS = {
    "TEXT_BASELINE": (300, 900), "TEXT_CANDIDATE": (300, 900),
    "CHECKS": (300, 1800), "TIMING": (300, 2400),
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return path.read_text().strip()


def load(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def atomic(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def identity(pid):
    try:
        stat = read(Path("/proc") / str(pid) / "stat")
        fields = stat[stat.rfind(")") + 2:].split()
        return {"pid": pid, "starttime": int(fields[19]), "pgrp": int(fields[2]), "sid": int(fields[3])}
    except (OSError, ValueError, IndexError):
        return None


def frequency():
    return {str(path): read(path) for path in [
        *(CPU / f"policy{n}" / f"scaling_{name}" for n in (4, 6) for name in ("governor", "min_freq", "max_freq")),
        *(NPU / name for name in ("governor", "min_freq", "max_freq")),
    ]}


def npu_idle():
    try:
        load = read(NPU_LOAD)
    except PermissionError:
        get = subprocess.run(["sudo", "-n", "cat", str(NPU_LOAD)], capture_output=True, text=True, timeout=5)
        require(get.returncode == 0, "NPU load unreadable: " + get.stderr.strip())
        load = get.stdout.strip()
    return load, re.findall(r"Core\d+:\s*(\d+)%", load) == ["0", "0", "0"]


def board_snapshot(cfg):
    mem = dict((line.split(":", 1)[0], line.split(":")[1].strip())
               for line in Path("/proc/meminfo").read_text().splitlines())
    protected = {}
    cached = {}
    for name, expected in cfg["asset_sha256"].items():
        path = Path(name); real = path.resolve(strict=True)
        require(any(real.is_relative_to(Path(root).resolve()) for root in cfg["allowed_roots"]), "asset escaped allowed roots: " + name)
        st = path.stat(); key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        if key not in cached: cached[key] = sha(path)
        actual = cached[key]
        require(actual == expected, "protected asset drift: " + name)
        protected[name] = actual
    live = []
    for path in Path("/proc").glob("[0-9]*/exe"):
        try:
            name = Path(os.readlink(path)).name
        except OSError:
            continue
        if any(key in name.lower() for key in ("qwen35_", "qwen35-", "rkllm", "llama-server")):
            live.append([path.parent.name, name])
    for p in (Path("/sys/kernel/debug/rknpu/version"), Path("/sys/module/rknpu/version")):
        try:
            driver = read(p)
        except (OSError, PermissionError):
            continue
        if driver:
            break
    else:
        get = subprocess.run(["sudo", "-n", "cat", "/sys/kernel/debug/rknpu/version"],
                             capture_output=True, text=True, timeout=5)
        driver = get.stdout.strip() if get.returncode == 0 else "UNREADABLE " + get.stderr.strip()
    # Take the idle sample after asset hashing. A load-window sample taken
    # immediately after child exit can still include the child's last commands.
    load_samples = []
    for _ in range(7):
        raw_load, idle = npu_idle()
        load_samples.append(raw_load)
        if idle:
            break
        time.sleep(0.5)
    return {
        "boot_id": read(BOOT), "board": Path("/proc/device-tree/model").read_bytes().rstrip(b"\0").decode(),
        "driver": driver, "uname": list(os.uname()), "policy": frequency(),
        "npu_load": raw_load, "npu_load_samples": load_samples, "npu_idle": idle, "protected_sha256": protected,
        "model_processes": live, "mem_available_kib": int(mem["MemAvailable"].split()[0]),
    }


def require_idle(info):
    require(info["npu_idle"] and not info["model_processes"], "board busy: " + repr(info))
    require("rk3588" in info["board"].lower() and "0.9.3" in info["driver"] and info["uname"][-1] == "aarch64",
            "board/driver identity mismatch: " + repr(info))


def wait_for_child(argv, env, directory, ready, limits, expected_runtime=None, affinity=False):
    begin = time.monotonic()
    init_limit, total_limit = limits

    def limit():
        resource.setrlimit(resource.RLIMIT_NOFILE, (8192, 8192))
        if affinity:
            os.sched_setaffinity(0, {4, 5, 6, 7})

    with (directory / "stdout.log").open("xb") as out, (directory / "stderr.log").open("xb") as err:
        inherited_lock=env.get('Q11_LOCK_FD')
        with subprocess.Popen(argv, cwd=directory, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                              start_new_session=True, preexec_fn=limit if affinity else None,
                              pass_fds=(int(inherited_lock),) if inherited_lock else ()) as proc:
            child = identity(proc.pid)
            boot = read(BOOT)
            atomic(directory / "RUNNING.json", {
                "child": child, "controller": identity(os.getpid()), "boot_id": boot,
                "argv": argv, "env": env, "ready": str(ready), "ready_limit_s": init_limit,
                "total_limit_s": total_limit,
            })
            observed_ready = None
            mapped = None
            reason = None
            try:
                while True:
                    elapsed = time.monotonic() - begin
                    if observed_ready is None:
                        if expected_runtime and not mapped:
                            try:
                                lines = Path(f"/proc/{proc.pid}/maps").read_text().splitlines()
                                matches = [line for line in lines if "librknnrt.so" in line]
                                exe = Path(f"/proc/{proc.pid}/exe").resolve(strict=True)
                                if matches and (not affinity or not str(exe).endswith(("/env", "/bash", "/taskset"))):
                                    mapped = {"exe": str(exe), "runtime": matches,
                                              "expected": all(Path(line.split()[-1]).resolve() == Path(expected_runtime)
                                                              for line in matches)}
                                    if not mapped["expected"]:
                                        reason = "MAPPED_RUNTIME_MISMATCH"
                                        break
                            except OSError:
                                pass
                        if ready.is_file():
                            observed_ready = elapsed
                            atomic(directory / "checkpoint_ready.json",
                                   {"child": child, "boot_id": boot, "elapsed_seconds": elapsed, "mapped": mapped})
                    if proc.poll() is not None:
                        break
                    if elapsed >= total_limit:
                        reason = "TOTAL_TIMEOUT"
                        break
                    if observed_ready is None and elapsed >= init_limit:
                        reason = "READY_TIMEOUT"
                        break
                    time.sleep(0.02)
            finally:
                if proc.poll() is None:
                    require(child and identity(proc.pid) == child and child["pgrp"] == proc.pid and
                            child["sid"] == proc.pid and read(BOOT) == boot,
                            "child identity changed during ownership check")
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        require(identity(proc.pid) == child, "changed child after SIGTERM")
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=10)
            return {"exit_code": proc.returncode, "timeout_or_failure": reason,
                    "ready_observed_s": observed_ready, "mapped": mapped,
                    "elapsed_s": time.monotonic() - begin, "child": child}


def event_status(root, event_id):
    event = root / "events" / event_id
    if (event / "DONE.json").is_file():
        return load(event / "DONE.json")
    if (event / "RUNNING.json").is_file():
        data = load(event / "RUNNING.json")
        matches = {k: data[k] is not None and data[k] == identity(data[k]["pid"])
                   for k in ("child", "controller")}
        return {"state": "RUNNING" if any(matches.values()) and data["boot_id"] == read(BOOT)
                else "STALE_CHECKPOINT", "checkpoint": data, "same_process": matches}
    return {"state": "NO_CHECKPOINT", "event_exists": event.exists()}


def argv_env(cfg, event, raw):
    route, mode = "H24_GREEDY_MM", "q5-sequence"
    cli = [cfg["package"], cfg["h04_input"], str(raw), route, mode, "1", "resident"]
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()),
           "BQ55_EVENT_ID": "BQ57-BQ510-Q712-" + raw.parent.name,
           "BQ54R_EVENT_ID": "BQ57-BQ510-Q712-" + raw.parent.name}
    env.update(cfg["runtime_env"])
    if event in ("CHECKS", "TIMING"):
        env.update(BQ63_PREFILL_HEAD="OFF", BQ62_VALIDATE_HEAD="SERIAL",
                   Q712_MODE=event, Q712_FIXTURE=cfg["fixture"])
    return [cfg["candidate"], *cli], env


