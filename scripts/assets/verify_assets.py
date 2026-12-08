#!/usr/bin/env python3
"""Verify restored board model assets and host tokenizer against the release manifest."""

import argparse
import json
from pathlib import Path

from download_assets import MANIFEST, RUNTIME_PATH, install_records, safe_path, verify_file


def verify_group(root, entries):
    # Only reuse a verified digest when both paths reference the same inode.
    verified = set()
    for name, identity in entries.items():
        path = safe_path(root, name)
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino, identity)
        if key not in verified:
            verify_file(path, identity)
            verified.add(key)
    return len(entries), len(verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--shared", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--model-only", action="store_true", help="check the board model without Runtime")
    args = parser.parse_args()
    if not (args.shared or args.tokenizer):
        parser.error("provide --shared or --tokenizer")
    if args.model_only and not args.shared:
        parser.error("--model-only requires --shared")
    try:
        groups = install_records(args.manifest)
        result = {}
        if args.shared:
            if args.model_only:
                del groups["board"][RUNTIME_PATH]
            paths, identities = verify_group(args.shared.resolve(strict=True), groups["board"])
            result["board_paths"] = paths
            result["board_inode_identities"] = identities
        if args.tokenizer:
            paths, _ = verify_group(args.tokenizer.resolve(strict=True), groups["host"])
            result["tokenizer_files"] = paths
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"asset verification failed: {error}") from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
