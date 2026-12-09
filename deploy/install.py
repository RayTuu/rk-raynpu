#!/usr/bin/env python3
"""Verify the release and install it into an independent board directory."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import uuid

from assets_check import digest, load_manifest, verify_entries, verify_tokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BINARIES = {'text': 'qwen35-text-rk3588-aarch64', 'visual': 'qwen35-vision-rk3588-aarch64'}


def ssh_command(tool):
    command = [tool, '-o', 'StrictHostKeyChecking=accept-new']
    control = os.environ.get('RK_RAYNPU_SSH_CONTROL_PATH')
    if control:
        command.extend(['-o', 'ControlPath=' + control])
    return command


def ssh(board, command, *, check=True, **kwargs):
    return subprocess.run([*ssh_command('ssh'), board, command], check=check, text=True, **kwargs)


def host_path(config_path, value):
    return (config_path.parent / value).resolve(strict=True)


def board_path(value):
    path = PurePosixPath(value)
    if not path.is_absolute() or '..' in path.parts or len(path.parts) < 2 or str(path) != value:
        raise ValueError(f'expected a normalized absolute board directory: {value!r}')
    if any(ord(ch) < 32 for ch in value):
        raise ValueError('board directories must not contain control characters')
    return value


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--verify-only', action='store_true', help='check the complete payload offline')
    parser.add_argument('--local-board-assets', type=Path, help='local copy of the full shared root for offline verification')
    args = parser.parse_args()
    if args.verify_only != (args.local_board_assets is not None):
        parser.error('--verify-only and --local-board-assets are used together')

    config_path = args.config.resolve(strict=True)
    config = json.loads(config_path.read_text())
    manifest = load_manifest(REPO)
    visual = config['visual']
    dump_tensors = visual.get('dump_tensors', False)
    if not isinstance(dump_tensors, bool):
        raise ValueError('visual.dump_tensors must be a JSON boolean')
    if config['model_revision'] != manifest['model_revision']:
        raise ValueError('configuration model revision differs from the release manifest')
    board = os.environ.get('RK_RAYNPU_BOARD', config['board'])
    if not re.fullmatch(r'[A-Za-z0-9_.][A-Za-z0-9_.@:-]*', board) or board.count('@') != 1:
        raise ValueError('board must be a user@host destination')
    shared = board_path(config['board_shared_assets_root'])
    install = board_path(config['board_install_root'])
    if (install == shared or PurePosixPath(install).is_relative_to(shared)
            or PurePosixPath(shared).is_relative_to(install)):
        raise ValueError('installation and shared asset roots must be separate')
    textroot, visroot = install + '/text', install + '/visual'
    if (config['text']['board_root'], visual['board_root'], config['text']['package_root']) != (textroot, visroot, shared + '/h24'):
        raise ValueError('text and visual paths must match the selected install and shared roots')
    deployment = visual['deployment_name']
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', deployment):
        raise ValueError('invalid visual deployment name')
    for mode, filename in BINARIES.items():
        if config[mode]['build'] != filename or config[mode]['binary_sha256'] != manifest[f'{mode}_binary_sha256']:
            raise ValueError(f'{mode} build identity differs from the release manifest')
    if config['text']['runtime_sha256'] != manifest['runtime_sha256']:
        raise ValueError('configured Runtime differs from the release manifest')

    entries = manifest['assets']
    bundle_count = verify_entries(REPO, [entry for entry in entries if entry['kind'] == 'bundled'])
    binary_dir = host_path(config_path, config['binary_dir'])
    binary_count = verify_entries(binary_dir, [entry for entry in entries if entry['kind'] == 'external_release'])
    tokenizer_count = verify_tokenizer(HERE, host_path(config_path, config['tokenizer_model']))
    board_entries = [entry for entry in entries if entry['kind'] == 'external_shared' and entry['host_or_board'] == 'board']
    if args.verify_only:
        board_count = verify_entries(args.local_board_assets, board_entries)
        print(json.dumps({'state': 'VERIFIED_OFFLINE', 'bundled': bundle_count, 'release_binaries': binary_count,
                          'tokenizer': tokenizer_count, 'board_shared': board_count}))
        return 0

    verifier = (HERE / 'assets_check.py').read_text()

    def verify_board(root, files):
        command = shlex.join(['python3', '-c', verifier, root])
        return ssh(board, command, input=json.dumps(files), capture_output=True).stdout.strip()

    shared_check = verify_board(shared, board_entries)
    env = json.loads((HERE / 'runtime_settings.json').read_text())
    env = {key: value.replace('${SHARED}', shared) for key, value in env.items()}
    asset_sha = {shared + '/' + entry['relative_path']: entry['sha256'] for entry in board_entries}
    text_binary = textroot + '/bin/' + BINARIES['text']
    visual_binary = visroot + '/bin/' + BINARIES['visual']
    text_config = {'shared_root': shared, 'board_root': textroot, 'package_root': shared + '/h24',
                   'runtime_path': shared + '/runtime/librknnrt.so', 'runtime_env_path': textroot + '/runtime_env.json',
                   'binary_path': text_binary, 'asset_sha256': asset_sha}
    text_config['q11_device_lock'] = board_path(config.get('q11_device_lock', install + '/npu_owner.lock'))
    visual_config = {'allowed_roots': [shared, visroot], 'candidate': visual_binary,
                     'candidate_sha256': visual['binary_sha256'], 'package': shared + '/h24',
                     'h04_input': shared + '/h24/inputs/CASE_H04_D32', 'runtime': shared + '/runtime/librknnrt.so',
                     'vision_model': shared + '/vision/model.rknn', 'fixture': visroot + '/fixture',
                     'runtime_env': {**env, 'Q72_DUMP_TENSORS': '1' if dump_tensors else '0'},
                     'asset_sha256': {**asset_sha, visual_binary: visual['binary_sha256']},
                     'minimum_free_bytes': 2 * 1024**3}
    visual_config['q11_device_lock'] = board_path(config.get('q11_device_lock', install + '/npu_owner.lock'))
    for entry in entries:
        if entry['relative_path'].startswith('assets/visual/fixture/'):
            visual_config['asset_sha256'][visroot + '/fixture/' + Path(entry['relative_path']).name] = entry['sha256']

    with tempfile.TemporaryDirectory(prefix='rk-raynpu-install-') as temp:
        root = Path(temp)
        text, vision = root / 'text', root / 'visual'
        deployed = vision / 'deployments' / deployment
        for directory in [text / 'bin', vision / 'bin', deployed]:
            directory.mkdir(parents=True)
        shutil.copytree(REPO / 'assets/visual/fixture', vision / 'fixture')
        shutil.copy2(HERE / 'board_text/board_control.py', text / 'board_control.py')
        shutil.copy2(HERE / 'board_text/q11_daemon.py', text / 'q11_daemon.py')
        shutil.copy2(HERE / 'visual_submit.py', vision / 'visual_submit.py')
        for script in ['board_control.py', 'board_image.py', 'q11_visual_daemon.py']:
            shutil.copy2(HERE / 'board_visual' / script, deployed / script)
        for directory, filename in [(text, BINARIES['text']), (vision, BINARIES['visual'])]:
            executable = directory / 'bin' / filename
            shutil.copyfile(binary_dir / filename, executable)
            executable.chmod(0o755)
        write_json(text / 'text_config.json', text_config)
        write_json(text / 'runtime_env.json', env)
        write_json(deployed / 'event_config.json', visual_config)
        installed = [{'relative_path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest(path)}
                     for path in root.rglob('*') if path.is_file()]
        archive = root / 'bundle.tar'
        with tarfile.open(archive, 'w') as bundle:
            bundle.add(text, arcname='text')
            bundle.add(vision, arcname='visual')
        remote = install + '/.bundle-' + uuid.uuid4().hex + '.tar'
        ssh(board, shlex.join(['mkdir', '-p', '--', install]))
        try:
            subprocess.run([*ssh_command('scp'), str(archive), board + ':' + remote], check=True)
            ssh(board, shlex.join(['tar', '-xf', remote, '-C', install]))
        finally:
            ssh(board, shlex.join(['rm', '-f', '--', remote]), check=False)  # use a per-invocation filename
        ssh(board, shlex.join(['mkdir', '-p', '--', textroot + '/events', visroot + '/events']))
        installed_check = verify_board(install, installed)

    receipt = config_path.parent / 'install_receipt.json'
    write_json(receipt, {'schema': 'RK_RAYNPU_INSTALL_V1', 'board': board, 'shared': shared,
                         'install': install, 'board_preflight': shared_check, 'installed_preflight': installed_check,
                         'installed_sha256': installed, 'external_sha256': asset_sha})
    print(json.dumps({'state': 'INSTALLED', 'receipt': str(receipt)}))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError, KeyError) as error:
        raise SystemExit(f'install failed: {error}') from None
