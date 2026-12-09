#!/usr/bin/env python3
"""Generate text on RK3588 using a variable-length prompt."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import time
import uuid


HERE = Path(__file__).resolve().parent

def ssh_prefix(tool: str) -> list[str]:
    prefix = [tool, "-o", "StrictHostKeyChecking=accept-new"]
    control = os.environ.get("RK_RAYNPU_SSH_CONTROL_PATH")
    if control:
        prefix += ["-o", "ControlPath=" + control]
    return prefix


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tokenizer_call(cfg: dict, action: str, payload):
    code = r'''
import json, sys
from transformers import AutoTokenizer
model, value = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
if sys.argv[3] == "encode":
    ids = tok.apply_chat_template([{"role":"user", "content": value}], tokenize=True,
                                  add_generation_prompt=True, enable_thinking=False)["input_ids"]
    print(json.dumps(list(ids)))
else:
    print(tok.decode(json.loads(value), skip_special_tokens=True,
                     clean_up_tokenization_spaces=False))
'''
    value = json.dumps(payload, ensure_ascii=False) if action == "decode" else str(payload)
    p = subprocess.run([cfg["tokenizer_python"], "-c", code, cfg["tokenizer_model"], value, action],
                       check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return json.loads(p.stdout) if action == "encode" else p.stdout.rstrip("\n")


def ssh(board: str, command: str) -> None:
    subprocess.run([*ssh_prefix("ssh"), "-tt", board, command], check=True)


def scp(board: str, source: str, target: str, recursive: bool = False) -> None:
    argv = ssh_prefix("scp") + (["-r"] if recursive else [])
    subprocess.run([*argv, source, f"{board}:{target}"], check=True)


def scp_from_board(board: str, source: str, target: str, recursive: bool = False) -> None:
    argv = ssh_prefix("scp") + (["-r"] if recursive else [])
    subprocess.run([*argv, f"{board}:{source}", target], check=True)


def fetch_event(board: str, remote_event: str, local_dir: Path) -> None:
    """Fetch a just-finished event, tolerating the board's DONE/rename race."""
    last = None
    for attempt in range(6):
        try:
            scp_from_board(board, remote_event, str(local_dir), recursive=True)
            return
        except subprocess.CalledProcessError as error:
            last = error
            time.sleep(2.0 * (attempt + 1))
    raise last if last is not None else RuntimeError("event fetch failed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", nargs="?", choices=("start", "status", "stop"))
    ap.add_argument("--resident", action="store_true")
    ap.add_argument("--auto-start", action="store_true")
    ap.add_argument("--idle-timeout", type=int, default=600)
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    ap.add_argument("--precision", choices=("float", "w8a8"), default="float")
    ap.add_argument("--prompt")
    ap.add_argument("--ids-file", type=Path)
    ap.add_argument("--event")
    ap.add_argument("--cap-only", action="store_true", help="continue until max-new-tokens instead of stopping at EOS")
    ap.add_argument("--max-new-tokens", type=int, default=64, help="maximum published IDs (1..255, default 64)")
    ap.add_argument("--prefill-width", choices=("M25", "P25PAD", "M1", "P0", "M8", "M16", "AUTO20"), default="AUTO20")
    ap.add_argument("--capacity", type=int, choices=(64, 128, 256), default=None)
    ap.add_argument("--mode", choices=("CHECKS", "TIMING", "QUALITY"), default="CHECKS")
    args = ap.parse_args()
    cfg_path = args.config.resolve(strict=True); cfg = json.loads(cfg_path.read_text())
    for key in ("tokenizer_model", "events_dir"):
        if not Path(cfg[key]).is_absolute(): cfg[key] = str((cfg_path.parent / cfg[key]).resolve())
    if os.path.dirname(cfg["tokenizer_python"]) and not Path(cfg["tokenizer_python"]).is_absolute():
        cfg["tokenizer_python"] = str((cfg_path.parent / cfg["tokenizer_python"]).resolve())
    if args.action:
        if args.prompt or args.ids_file or args.resident or args.auto_start:
            ap.error("management actions cannot contain a prompt or --resident")
        if not 30 <= args.idle_timeout <= 86400: ap.error("idle timeout must be 30..86400")
        text = cfg["text"]; board = os.environ.get("RK_RAYNPU_BOARD", cfg["board"])
        cmd = ["python3", text["board_root"] + "/q11_daemon.py", args.action]
        if args.action == "start": cmd += ["--binary-sha",text["binary_sha256"],"--runtime-sha",text["runtime_sha256"],"--idle",str(args.idle_timeout)]
        ssh(board,shlex.join(cmd)); return 0
    if args.auto_start and not args.resident: ap.error("--auto-start requires --resident")
    if args.resident and args.prefill_width != "AUTO20": ap.error("resident requires AUTO20")
    if not 1 <= args.max_new_tokens <= 255:
        ap.error("--max-new-tokens must be in 1..255")
    if args.precision != "float":
        print("this release supports only --precision float", file=sys.stderr)
        return 3
    if bool(args.prompt) == bool(args.ids_file):
        ap.error("exactly one of --prompt or --ids-file is required")
    if args.ids_file and not args.ids_file.is_file():
        ap.error("ids file does not exist")
    event = args.event or "Q104-TEXT-" + uuid.uuid4().hex.upper()
    if not re.fullmatch(r"Q104-TEXT-[A-Z0-9_-]+", event):
        ap.error("event must match Q104-TEXT-[A-Z0-9_-]+")
    stage = Path(cfg["events_dir"]) / "text" / event
    stage.mkdir(parents=True, exist_ok=False)
    begin = time.monotonic(); text = cfg["text"]; board = os.environ.get("RK_RAYNPU_BOARD", cfg["board"])
    receipt = {"schema":"Q104_TEXT_RECEIPT_V1","event":event,"board":board,
               "precision":args.precision,"model_revision":cfg["model_revision"],
               "binary_sha256":text["binary_sha256"],"runtime_sha256":text["runtime_sha256"],
               "prompt":args.prompt,"started":datetime.now(timezone.utc).isoformat()}
    try:
        from assets_check import verify_tokenizer
        verify_tokenizer(HERE, cfg["tokenizer_model"])
        if args.ids_file:
            raw = args.ids_file.read_bytes()
            if not raw or len(raw) % 8: raise ValueError("--ids-file must be little-endian int64 IDs")
            ids = list(struct.unpack("<%dq" % (len(raw)//8), raw))
        else:
            ids = tokenizer_call(cfg, "encode", args.prompt)
        if not 1 <= len(ids) <= 255: raise ValueError(f"input has {len(ids)} IDs; supported range is 1..255")
        if any(v < 0 or v >= 248320 for v in ids): raise ValueError("input ID outside vocabulary")
        total = len(ids) + args.max_new_tokens - 1
        if total > 256: raise ValueError("input plus max-new-tokens exceeds 256 slots")
        args.capacity = args.capacity or next(c for c in (64,128,256) if total <= c)
        if total > args.capacity: raise ValueError("explicit capacity is too small")
        data = struct.pack("<%dq" % len(ids), *ids); local_input = stage / "input_ids.i64le.bin"; local_input.write_bytes(data)
        input_sha = sha_bytes(data); receipt.update({"input_ids":ids,"input_count":len(ids),"input_sha256":input_sha})
        remote_dir = f'{text["board_root"]}/inputs/public/{event}'; remote_input = remote_dir + "/input_ids.i64le.bin"
        ssh(board, "mkdir -p " + shlex.quote(remote_dir)); scp(board, str(local_input), remote_input)
        cmd = (f'Q104_BOARD_ROOT={shlex.quote(text["board_root"])} '
               f'Q104_PACKAGE_ROOT={shlex.quote(text["package_root"])} '
               f'python3 {shlex.quote(text["board_root"] + "/board_control.py")} run '
               f'--event {shlex.quote(event)} --input {shlex.quote(remote_input)} '
               f'--build {text["build"]} --binary-sha {text["binary_sha256"]} '
               f'--runtime-sha {text["runtime_sha256"]} --mode {args.mode} --head-policy VOCAB3_PAR '
               f'--prefill-validate-head {text["prefill_validate_head"]} --validate-head {text["validate_head"]} --capacity {args.capacity} --prefill-width {args.prefill_width}'
               + f' --max-new-tokens {args.max_new_tokens}' + (' --cap-only' if args.cap_only else ''))
        if args.resident:
            daemon = ["python3",text["board_root"] + "/q11_daemon.py"]
            if args.auto_start:
                try: ssh(board,shlex.join(daemon+["status"]))
                except subprocess.CalledProcessError:
                    ssh(board,shlex.join(daemon+["start","--binary-sha",text["binary_sha256"],"--runtime-sha",text["runtime_sha256"],"--idle",str(args.idle_timeout)]))
                for attempt in range(600):
                    try:
                        result=subprocess.run([*ssh_prefix("ssh"),board,shlex.join(daemon+["status"])],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                        if result.returncode==0 and json.loads(result.stdout).get("state")=="READY": break
                    except (ValueError,OSError): pass
                    time.sleep(1)
                else: raise RuntimeError("resident instance did not become READY; inspect original owner")
            cmd=shlex.join(daemon+["infer","--event",event,"--input",remote_input,"--cap",str(args.max_new_tokens),"--capacity",str(args.capacity)]+(["--cap-only"] if args.cap_only else []))
        try: ssh(board, cmd)
        except subprocess.CalledProcessError as error: receipt["board_command_rc"] = error.returncode
        board_dir = stage / "board"; board_dir.mkdir()
        fetch_event(board, f'{text["board_root"]}/events/{event}', board_dir)
        done = json.loads((board_dir / event / "DONE.json").read_text())
        for name, expected in done.get("sha256", {}).items():
            path = (board_dir / event / name).resolve()
            if not path.is_relative_to((board_dir / event).resolve()) or sha_bytes(path.read_bytes()) != expected:
                raise RuntimeError("board return SHA mismatch: " + name)
        report_path = board_dir / event / "run" / "route_report.json"
        report = json.loads(report_path.read_text()) if report_path.is_file() else None
        receipt.update({"board_done":done,"route_report":report})
        if done.get("state") != "PASS" or not report or done.get("input_sha256") != input_sha or done.get("binary_sha256") != text["binary_sha256"] or done.get("runtime_sha256") != text["runtime_sha256"]:
            raise RuntimeError("board event failed identity/exit validation")
        if report.get("prefill_validate_head") != text["prefill_validate_head"] or report.get("decode_validate_head") != text["validate_head"] or report.get("binary_sha256") != text["binary_sha256"] or report.get("runtime_sha256") != text["runtime_sha256"]:
            raise RuntimeError("actual runner identity or validation mode mismatch")
        published = report["published_ids"]
        answer = tokenizer_call(cfg, "decode", published)
        receipt.update({"published_ids":published,"feedback_ids":report["feedback_ids"],
                        "stop_reason":report["stop_reason"],"answer":answer,"exit_code":0})
        print(answer); return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, KeyError) as error:
        receipt.update({"error":str(error),"exit_code":3}); print(str(error), file=sys.stderr); return 3
    finally:
        receipt["elapsed_s"] = time.monotonic() - begin
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
        print(f"event={event} receipt={stage/'receipt.json'}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
