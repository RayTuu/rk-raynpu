"""Verify files by the same path, size and SHA-256 rules on host and board."""

import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def load_manifest(repo_root):
    return json.loads((Path(repo_root) / 'manifests/assets_manifest.json').read_text())


def verify_entries(root, entries):
    root = Path(root).resolve(strict=True)
    checked = {}
    for entry in entries:
        relative_path = entry['relative_path']
        path = (root / relative_path).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'asset missing or outside root: {relative_path}')
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if stat.st_size != entry['bytes']:
            raise ValueError(f'asset size mismatch: {relative_path}')
        if identity not in checked:
            checked[identity] = digest(path)
        if checked[identity] != entry['sha256']:
            raise ValueError(f'asset SHA mismatch: {relative_path}')
    return len(entries)


def verify_tokenizer(deploy_root, tokenizer_root):
    manifest = load_manifest(Path(deploy_root).parent)
    return verify_entries(tokenizer_root, [entry for entry in manifest['assets']
                          if entry['kind'] == 'external_shared' and entry['host_or_board'] == 'host'])


if __name__ == '__main__':
    print('ASSETS_OK', verify_entries(sys.argv[1], json.load(sys.stdin)))
