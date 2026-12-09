"""Receive, run, and retain one JPEG event on RK3588."""
import argparse
import base64
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

from board_control import (
    BOOT, argv_env, atomic, board_snapshot, event_status, identity, load, read,
    require, require_idle, sha, wait_for_child,
)

DEPLOY = Path(__file__).resolve().parent
ROOT = DEPLOY.parents[1]
CONFIG = DEPLOY / 'event_config.json'


def finish(event, receipt):
    receipt['sha256'] = {
        path.relative_to(event).as_posix(): sha(path)
        for path in sorted(event.rglob('*'))
        if path.is_file() and path.name not in {'input.jpg', 'input.upload', 'DONE.json'}
    }
    atomic(event / 'DONE.json', receipt)


def initial_receipt(event):
    return {'event_id': event.name, 'mode': 'JPEG', 'state': 'FAIL',
            'boot_id': read(BOOT), 'config_sha256': sha(CONFIG), 'deployment': DEPLOY.name}


def submit(event, size, digest):
    event.mkdir(parents=True, exist_ok=False)
    receipt = initial_receipt(event)
    temporary = event / 'input.upload'
    image = event / 'input.jpg'
    try:
        with temporary.open('xb') as stream:
            shutil.copyfileobj(sys.stdin.buffer, stream)
        actual = {'size_bytes': temporary.stat().st_size, 'sha256': sha(temporary), 'path': str(image)}
        atomic(event / 'upload.json', actual)
        require((actual['size_bytes'], actual['sha256']) == (size, digest), 'JPEG upload identity mismatch')
        temporary.rename(image)
        subprocess.Popen([sys.executable, '-B', __file__, 'run', event.name], start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        receipt['error'] = traceback.format_exc()
        finish(event, receipt)
        raise
    return actual


def run(event):
    receipt = initial_receipt(event)
    atomic(event / 'STARTING.json', {'boot_id': receipt['boot_id'], 'controller': identity(os.getpid())})
    raw = event / 'raw'
    boot = receipt['boot_id']
    before = None
    cfg = load(CONFIG)
    with Path(cfg['q11_device_lock']).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raw.mkdir()
            before = board_snapshot(cfg)
            atomic(event / 'G0_START.json', before)
            require_idle(before)
            require(before['boot_id'] == boot, 'RK3588 reboot during setup')
            image = event / 'input.jpg'
            upload = load(event / 'upload.json')
            require(sha(image) == upload['sha256'] and image.stat().st_size == upload['size_bytes'],
                    'enabled JPEG differs from checked upload')
            require(before['mem_available_kib'] >= 6 * 1024**2, 'startup memory floor')
            argv, env = argv_env(cfg, 'TEXT_CANDIDATE', raw)
            env['Q11_LOCK_FD'] = str(lock.fileno())
            env.update(QWEN_RUNTIME_PATH=cfg['runtime'], BQ63_PREFILL_HEAD='OFF', BQ62_VALIDATE_HEAD='SERIAL',
                       Q72_MODE='JPEG', Q72_JPEG=str(image), Q72_INPUT=str(event),
                       Q72_FIXTURE=cfg['fixture'], Q72_VISION=cfg['vision_model'], Q72_EVENT_ID_PATH=str(event))
            process = wait_for_child(argv, env, event, raw / 'Q72_READY.json',
                                     (300, 900), cfg['runtime'], affinity=True)
            receipt['process'] = process
            require(process['exit_code'] == 0 and process['timeout_or_failure'] is None, 'runner failed')
            reject_path = raw / 'Q72_PREINIT_REJECT.json'
            if reject_path.exists():
                reject = load(reject_path)
                records = [json.loads(line) for line in (raw / 'requests.jsonl').read_text().splitlines()]
                resources = load(raw / 'resources_closed.json')
                require(process['ready_observed_s'] is None and not (raw / 'Q72_READY.json').exists(), 'reject had READY')
                require(reject['schema'] == 'Q72_PREINIT_REJECT_V1' and reject['event_id'] == event.name and
                        reject['pid'] == process['child']['pid'] and reject['stage'] == 'jpeg_decode' and
                        reject['binary_sha256'] == sha(Path(cfg['candidate'])) and
                        reject['runtime_sha256'] == sha(Path(cfg['runtime'])) and
                        Path(reject['runtime_path']).resolve() == Path(cfg['runtime']).resolve() and
                        reject['input_sha256'] == upload['sha256'] and read(BOOT) == boot, 'reject identity mismatch')
                if process['mapped']:
                    require(process['mapped']['expected'] and process['mapped']['exe'] == cfg['candidate'], 'reject mapped identity mismatch')
                require(len(records) == 1 and records[0]['status'] == 'bad_jpeg' and
                        records[0]['encoded'] == 0 and records[0]['committed'] == 0 and records[0]['published_ids'] == [] and
                        resources == {'vision_init_attempted': False, 'matmul_created': 0, 'ffn_graphs_created': 0,
                                      'head_graphs_created': 0, 'destroy': 'not_applicable'}, 'reject resource mismatch')
                receipt['terminal'] = 'PREINIT_BAD_JPEG'
            else:
                require(process['ready_observed_s'] is not None and process['mapped'] and
                        process['mapped']['expected'] and process['mapped']['exe'] == cfg['candidate'],
                        'runner READY or mapped identity check failed')
            require(sha(image) == upload['sha256'], 'enabled JPEG changed during execution')
            receipt['state'] = 'PASS'
        except Exception:
            receipt['error'] = traceback.format_exc()
        finally:
            if before is not None:
                try:
                    after = board_snapshot(cfg)
                    atomic(event / 'G0_END.json', after)
                    require_idle(after)
                    require(after['boot_id'] == boot, 'RK3588 reboot during event')
                    receipt['policy_changes'] = {key: [value, after['policy'][key]]
                                                 for key, value in before['policy'].items()
                                                 if value != after['policy'][key]}
                    for key, values in receipt['policy_changes'].items():
                        require(key.endswith('/policy4/scaling_min_freq') and
                                set(values) == {'408000', '1200000'},
                                f'unexpected native frequency policy drift: {key}, {values}')
                except Exception:
                    receipt.update(state='FAIL', closure_error=traceback.format_exc())
            finish(event, receipt)


def status(event):
    result = event_status(ROOT, event.name)
    done = event / 'DONE.json'
    if done.is_file():
        return load(done)
    starting = event / 'STARTING.json'
    if result['state'] == 'NO_CHECKPOINT' and starting.is_file():
        data = load(starting)
        controller = data['controller']
        live = controller is not None and controller == identity(controller['pid']) and data['boot_id'] == read(BOOT)
        if done.is_file():
            return load(done)
        return {'state': 'RUNNING' if live else 'STALE_CHECKPOINT', 'checkpoint': data}
    return result


def fetch(event):
    done = event / 'DONE.json'
    files = ['DONE.json', *load(done)['sha256']]
    return {name: base64.b64encode((event / name).read_bytes()).decode('ascii') for name in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit', 'run', 'status', 'fetch'))
    parser.add_argument('event')
    parser.add_argument('--size', type=int)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    require(re.fullmatch(r'(?:Q73|Q103V|Q104V|Q1042BV|Q1043V|Q1044V)-[A-F0-9]{32}', args.event), 'invalid visual event ID')
    event = ROOT / 'events' / args.event
    if args.action == 'run':
        run(event)
        return
    if args.action == 'submit':
        require(args.size is not None and args.size >= 0 and args.sha256 and
                re.fullmatch(r'[a-f0-9]{64}', args.sha256), 'invalid upload contract')
        result = submit(event, args.size, args.sha256)
    elif args.action == 'status':
        result = status(event)
    else:
        result = fetch(event)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
