#!/usr/bin/env python3
"""Ask the fixed kitchen question about one JPEG on RK3588."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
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


def decode_ids(cfg: dict, ids: list[int]) -> str:
    """Decode only the IDs returned by this event with the frozen tokenizer."""
    code = r'''
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
print(tok.decode(json.loads(sys.argv[2]), skip_special_tokens=True,
                 clean_up_tokenization_spaces=False))
'''
    p = subprocess.run([cfg["tokenizer_python"], "-c", code,
                        cfg["tokenizer_model"], json.dumps(ids)],
                       check=True, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    return p.stdout.rstrip("\n")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ssh(board: str, command: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([*ssh_prefix("ssh"), "-tt", board, command],
                          check=check, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def scp(board: str, source: str, target: str, recursive: bool = False) -> None:
    argv = ssh_prefix("scp") + (["-r"] if recursive else [])
    subprocess.run([*argv, source, f"{board}:{target}"], check=True)


def scp_from_board(board: str, source: str, target: str, recursive: bool = False) -> None:
    argv = ssh_prefix("scp") + (["-r"] if recursive else [])
    subprocess.run([*argv, f"{board}:{source}", target], check=True)


def fetch_event(board: str, remote_event: str, local_dir: Path) -> None:
    last = None
    for attempt in range(6):
        try:
            scp_from_board(board, remote_event, str(local_dir), recursive=True)
            return
        except subprocess.CalledProcessError as error:
            last = error
            time.sleep(2.0 * (attempt + 1))
    raise last if last is not None else RuntimeError("event fetch failed")


def resident_image(args, cfg, visual, events_dir, board):
    root=visual["board_root"]; daemon=root+"/deployments/"+visual["deployment_name"]+"/q11_visual_daemon.py"
    event=args.resume or args.event or "Q11VIS-"+uuid.uuid4().hex.upper()
    if not all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in event) or len(event)>100:
        raise ValueError("invalid visual event ID")
    local=events_dir/"visual"/event
    if args.resume: local.mkdir(parents=True,exist_ok=True)
    else: local.mkdir(parents=True,exist_ok=False)
    receipt={"schema":"Q11_VIS_RECEIPT_V1","event":event,"candidate_sha256":visual["binary_sha256"],"resident":True,"resume":bool(args.resume)}
    begin=time.monotonic()
    try:
        from assets_check import verify_tokenizer
        verify_tokenizer(HERE,cfg["tokenizer_model"])
        if not args.resume:
            image=args.image.resolve(strict=True);size=image.stat().st_size;digest=sha(image)
            if size>8*1024*1024: raise ValueError("JPEG exceeds 8 MiB budget")
            receipt.update({"image":str(image),"size_bytes":size,"sha256":digest})
            remote=root+"/incoming/"+event+".jpg"
            ssh(board,"mkdir -p "+shlex.quote(root+"/incoming"));scp(board,str(image),remote)
            result=ssh(board,shlex.join(["python3",daemon,"infer","--event",event,"--input",remote]),check=False)
            receipt["board_command_rc"]=result.returncode
            ssh(board,"rm -f -- "+shlex.quote(remote),check=False)
        boarddir=local/("resume_board_"+uuid.uuid4().hex if args.resume else "board");boarddir.mkdir()
        fetch_event(board,root+"/events/"+event,boarddir)
        eventdir=boarddir/event;done=json.loads((eventdir/"DONE.json").read_text());receipt["board_done"]=done
        for name,expected in done.get("sha256",{}).items():
            path=(eventdir/name).resolve()
            if not path.is_relative_to(eventdir.resolve()) or sha(path)!=expected:raise RuntimeError("board return SHA mismatch: "+name)
        if args.image and (done["input_sha256"]!=digest or done["input_size"]!=size):raise RuntimeError("board JPEG identity mismatch")
        if args.resume and (local/"receipt.json").exists():
            original=json.loads((local/"receipt.json").read_text())
            if original.get("sha256")!=done["input_sha256"] or original.get("size_bytes")!=done["input_size"]:raise RuntimeError("resume JPEG identity mismatch")
        rec=done.get("record") or {};receipt["requests"]=[rec]
        if done["state"]=="BAD_JPEG":
            if rec.get("encoded") or rec.get("committed") or rec.get("published_ids"):raise RuntimeError("bad JPEG consumed device work")
            receipt["exit_code"]=3;print("bad JPEG rejected by board decoder",file=sys.stderr);return 3
        if done["state"]!="PASS" or rec.get("status")!="ok":raise RuntimeError("visual resident event failed: "+str(done.get("error")))
        ids=rec["published_ids"];answer=decode_ids(cfg,ids);receipt.update({"published_ids":ids,"answer":answer,"exit_code":0});print(answer);return 0
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError,KeyError) as error:
        receipt.update({"error":str(error),"exit_code":3});print(str(error),file=sys.stderr);return 3
    finally:
        receipt["elapsed_s"]=time.monotonic()-begin
        target=local/("resume-"+uuid.uuid4().hex+".json" if args.resume and (local/"receipt.json").exists() else "receipt.json")
        target.write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+"\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", nargs="?", choices=("start","status","stop"))
    ap.add_argument("--resident", action="store_true");ap.add_argument("--auto-start",action="store_true")
    ap.add_argument("--idle-timeout",type=int,default=600);ap.add_argument("--event")
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    req = ap.add_mutually_exclusive_group(required=False)
    req.add_argument("--image", type=Path); req.add_argument("--resume")
    ap.add_argument("--events-dir", type=Path)
    args = ap.parse_args()
    cfg_path = args.config.resolve(strict=True); cfg = json.loads(cfg_path.read_text()); visual = cfg["visual"]
    for key in ("tokenizer_model", "events_dir"):
        if not Path(cfg[key]).is_absolute(): cfg[key] = str((cfg_path.parent / cfg[key]).resolve())
    if os.path.dirname(cfg["tokenizer_python"]) and not Path(cfg["tokenizer_python"]).is_absolute():
        cfg["tokenizer_python"] = str((cfg_path.parent / cfg["tokenizer_python"]).resolve())
    events_dir = args.events_dir.resolve() if args.events_dir else Path(cfg["events_dir"])
    board = os.environ.get("RK_RAYNPU_BOARD", cfg["board"]); root = visual["board_root"]
    daemon=root+"/deployments/"+visual["deployment_name"]+"/q11_visual_daemon.py"
    if args.action:
        if args.image or args.resume or args.resident: ap.error("management action cannot include a request")
        cmd=["python3",daemon,args.action]
        if args.action=="start":cmd += ["--binary-sha",visual["binary_sha256"],"--idle",str(args.idle_timeout)]
        result=ssh(board,shlex.join(cmd),check=False);print(result.stdout,end="");return result.returncode
    if bool(args.image)==bool(args.resume):ap.error("exactly one of --image or --resume is required")
    if args.auto_start and not args.resident:ap.error("--auto-start requires --resident")
    if args.resident:
        if args.auto_start and not args.resume:
            cmd=["python3",daemon];status=ssh(board,shlex.join(cmd+["status"]),check=False)
            if status.returncode: ssh(board,shlex.join(cmd+["start","--binary-sha",visual["binary_sha256"],"--idle",str(args.idle_timeout)]))
            for _ in range(600):
                status=ssh(board,shlex.join(cmd+["status"]),check=False)
                if status.returncode==0 and '"state": "READY"' in status.stdout:break
                time.sleep(1)
            else:raise RuntimeError("visual resident did not reach READY; inspect original instance")
        return resident_image(args,cfg,visual,events_dir,board)
    event = args.resume or args.event or "Q1044V-" + uuid.uuid4().hex.upper()
    if not args.resume and (not args.image or not args.image.is_file()):
        print("local JPEG does not exist", file=sys.stderr); return 3
    local_event = events_dir / "visual" / event
    if args.resume:
        local_event.mkdir(parents=True, exist_ok=True)
    else:
        local_event.mkdir(parents=True, exist_ok=False)
    begin = time.monotonic(); receipt = {"schema":"Q104_VISUAL_RECEIPT_V1","event":event,"board":board,
        "started":datetime.now(timezone.utc).isoformat(),"candidate_sha256":visual["binary_sha256"]}
    try:
        from assets_check import verify_tokenizer
        verify_tokenizer(HERE, cfg["tokenizer_model"])
        if args.image:
            image = args.image.resolve(); size = image.stat().st_size; digest = sha(image)
            receipt.update({"image":str(image),"size_bytes":size,"sha256":digest})
            remote_in = f'{root}/incoming/{event}.jpg'
            ssh(board, "mkdir -p " + shlex.quote(root + "/incoming")); scp(board, str(image), remote_in)
            helper = root + "/visual_submit.py"; deploy = visual["deployment_name"]
            cmd = (f'python3 {shlex.quote(helper)} --root {shlex.quote(root)} --deployment {shlex.quote(deploy)} '
                   f'--event {shlex.quote(event)} --source {shlex.quote(remote_in)} --size {size} --sha256 {digest}')
            ssh(board, cmd)
        else:
            receipt.update({"resume":True})
        # The board-side runner is durable after its event directory exists.
        done = root + "/events/" + event + "/DONE.json"
        wait_cmd = ("end=$(( $(date +%s) + 960 )); "
                    "while [ ! -f " + shlex.quote(done) + " ] && [ $(date +%s) -lt $end ]; do sleep 2; done; "
                    "if [ -f " + shlex.quote(done) + " ]; then cat " + shlex.quote(done) + "; else exit 124; fi")
        wait_result = ssh(board, wait_cmd)
        board_event = local_event / ("resume_board_" + uuid.uuid4().hex if args.resume else "board"); board_event.mkdir(exist_ok=False)
        fetch_event(board, f'{root}/events/{event}', board_event)
        done_path = board_event / event / "DONE.json"; done = json.loads(done_path.read_text())
        receipt["board_done"] = done
        raw = board_event / event / "raw"; report = json.loads((raw / "route_report.json").read_text()) if (raw / "route_report.json").is_file() else {}
        records = [json.loads(x) for x in (raw / "requests.jsonl").read_text().splitlines()] if (raw / "requests.jsonl").is_file() else []
        receipt.update({"route_report":report,"requests":records,"exit_code":0 if done.get("state")=="PASS" else 3})
        for name, expected in done.get("sha256", {}).items():
            path = (board_event / event / name).resolve()
            if not path.is_relative_to((board_event / event).resolve()) or sha(path) != expected: raise RuntimeError("board return SHA mismatch: " + name)
        upload = json.loads((board_event / event / "upload.json").read_text())
        if args.image and (upload["sha256"] != digest or upload["size_bytes"] != size): raise RuntimeError("uploaded image identity mismatch")
        if args.resume and (local_event / "receipt.json").exists():
            original = json.loads((local_event / "receipt.json").read_text())
            if original.get("sha256") != upload["sha256"] or original.get("size_bytes") != upload["size_bytes"]: raise RuntimeError("resume image identity mismatch")
        if done.get("state") != "PASS":
            print(receipt.get("board_done", {}).get("error", "visual event failed"), file=sys.stderr); return 3
        # A malformed JPEG is an expected negative contract: the process may
        # close all resources cleanly and therefore mark the outer event PASS,
        # but the request record must contain bad_jpeg with zero work. Keep
        # the public command non-zero so callers cannot mistake this for an
        # generated answer.
        if any(record.get("status") == "bad_jpeg" for record in records):
            if any(record.get("published_ids") or record.get("encoded") or record.get("committed")
                   for record in records):
                raise RuntimeError("bad JPEG unexpectedly published or committed work")
            receipt["exit_code"] = 3
            print("bad JPEG rejected by board decoder", file=sys.stderr)
            return 3
        # The request record is authoritative.  Do not infer an answer from
        # the image SHA or filename: decode the IDs the board actually
        # published using the same local tokenizer revision.
        record = next((item for item in reversed(records)
                       if item.get("status") == "ok"), None)
        if record is None:
            raise RuntimeError("visual event has no successful request record")
        ids = list(record.get("published_ids", []))
        if not ids:
            raise RuntimeError("successful visual event published no IDs")
        answer_text = decode_ids(cfg, ids)
        answer = answer_text
        receipt.update({"published_ids": ids, "decoded_answer": answer_text,
                        "answer": answer})
        print(answer); return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, KeyError) as error:
        receipt.update({"error":str(error),"exit_code":3}); print(str(error), file=sys.stderr); return 3
    finally:
        receipt["elapsed_s"] = time.monotonic() - begin
        target = local_event / ("resume-" + uuid.uuid4().hex + ".json" if args.resume and (local_event / "receipt.json").exists() else "receipt.json")
        target.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__": raise SystemExit(main())
