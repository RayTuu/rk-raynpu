#!/usr/bin/env python3
"""Restore the release's verified model assets, tokenizer or RKNN Runtime."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile


MANIFEST = Path(__file__).resolve().parents[2] / "manifests" / "assets_manifest.json"
UPSTREAM_REPO = "Qwen/Qwen3.5-0.8B"
UPSTREAM_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
MODELSCOPE_UPSTREAM_REVISION = "4d58a7b524cd33ed843d5125be8cd8f0a452d9bf"
RUNTIME_PATH = "runtime/librknnrt.so"
RUNTIME_URL = (
    "https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v2.3.2/"
    "rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so"
)
BUNDLE_SCHEMA = "rk-raynpu-model-bundle-v1"
CHUNK_SIZE = 4 * 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.+/-]+", value):
        raise ValueError(f"invalid asset path: {value!r}")
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError(f"invalid asset path: {value!r}")
    return PurePosixPath(value)


def safe_path(root, name):
    path = root.joinpath(relative_name(name))
    if path.resolve() != path:
        raise ValueError(f"asset path contains a symlink: {name}")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def install_records(manifest_path):
    manifest = read_json(manifest_path)
    if manifest["model_revision"] != UPSTREAM_REVISION:
        raise ValueError("install manifest has a different base model revision")
    groups = {"board": {}, "host": {}}
    for record in manifest["assets"]:
        if record["kind"] != "external_shared":
            continue
        path = relative_name(record["relative_path"]).as_posix()
        digest, size = record["sha256"], record["bytes"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid SHA256 for {path}")
        if type(size) is not int or size < 0:
            raise ValueError(f"invalid byte count for {path}")
        group = groups[record["host_or_board"]]
        if path in group:
            raise ValueError(f"duplicate install manifest path: {path}")
        group[path] = (digest, size)
    if RUNTIME_PATH not in groups["board"] or not groups["host"]:
        raise ValueError("install manifest must include the Runtime and tokenizer")
    return groups


def verify_file(path, identity):
    expected_sha, expected_size = identity
    if not path.is_file():
        raise ValueError(f"missing asset: {path}")
    if path.stat().st_size != expected_size:
        raise ValueError(f"size mismatch: {path}")
    if sha256(path) != expected_sha:
        raise ValueError(f"SHA256 mismatch: {path}")


def check_bundle(bundle, expected):
    if bundle["schema"] != BUNDLE_SCHEMA or bundle["base_model_revision"] != UPSTREAM_REVISION:
        raise ValueError("unsupported model bundle schema or base revision")
    paths = {}
    source_ids = {}
    hash_sources = {}
    for row in bundle["assets"]:
        path = relative_name(row["relative_path"]).as_posix()
        canonical = relative_name(row["canonical_path"]).as_posix()
        value = (row["sha256"], row["bytes"])
        if path in paths:
            raise ValueError(f"duplicate bundle target: {path}")
        if path not in expected or value != expected[path]:
            raise ValueError(f"bundle identity differs from install manifest: {path}")
        if canonical not in expected or value != expected[canonical]:
            raise ValueError(f"bundle canonical path has the wrong identity: {canonical}")
        previous = hash_sources.setdefault(value[0], canonical)
        if canonical != previous:
            raise ValueError(f"content has multiple canonical paths: {path}")
        paths[path] = canonical
        source_ids[canonical] = value
    if paths.keys() != expected.keys():
        missing = sorted(expected.keys() - paths.keys())
        raise ValueError(f"bundle path set differs from install manifest: {missing}")
    if any(paths[name] != name for name in source_ids):
        raise ValueError("canonical path must refer to itself")
    return paths, source_ids


def tmp_destination(path):
    return tempfile.TemporaryDirectory(prefix=".asset-", dir=path.parent)


def copy_checked(source, dest, identity):
    if dest.exists():
        verify_file(dest, identity)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tmp_destination(dest) as tmp:
        pending = Path(tmp) / "file"
        shutil.copyfile(source, pending)
        verify_file(pending, identity)
        os.replace(pending, dest)


def link_checked(source, dest, identity):
    if dest.exists():
        if dest.samefile(source):
            return
        verify_file(dest, identity)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tmp_destination(dest) as tmp:
        pending = Path(tmp) / "file"
        try:
            os.link(source, pending)
        except OSError as error:
            raise ValueError(f"cannot hard-link {dest}; use one filesystem for the model root") from error
        os.replace(pending, dest)


def cache_path(args, target):
    default = target.parent / f".{target.name}-downloads"
    cache = (args.cache_dir or default).resolve()
    if cache == target or cache.is_relative_to(target) or target.is_relative_to(cache):
        raise ValueError("download cache and target must be disjoint")
    return cache


def _modelscope_download_file(repo_id, revision, filename, cache):
    try:
        from modelscope_hub import HubApi
    except ImportError:
        try:
            from modelscope.hub.file_download import model_file_download
        except ImportError as error:
            raise ImportError(
                "ModelScope downloads require `modelscope-hub` (`pip install modelscope-hub`) "
                "or `modelscope`; pass `--hub hf` to download from Hugging Face instead."
            ) from error
        return Path(model_file_download(
            model_id=repo_id, file_path=filename, revision=revision, local_dir=str(cache),
        ))
    api = HubApi()
    return Path(api.download_file(
        repo_id=repo_id, repo_type="model", file_path=filename,
        revision=revision, local_dir=cache,
    ))


def _modelscope_download_files(repo_id, revision, expected_files, cache):
    try:
        from modelscope_hub import HubApi
    except ImportError:
        try:
            from modelscope.hub.snapshot_download import snapshot_download
        except ImportError as error:
            raise ImportError(
                "ModelScope downloads require `modelscope-hub` (`pip install modelscope-hub`) "
                "or `modelscope`; pass `--hub hf` to download from Hugging Face instead."
            ) from error
        snapshot_download(
            model_id=repo_id, revision=revision,
            allow_file_pattern=sorted(expected_files), local_dir=str(cache),
        )
        return
    api = HubApi()
    file_list = [
        {"Path": name, "Type": "blob", "Sha256": digest, "Size": size}
        for name, (digest, size) in sorted(expected_files.items())
    ]
    api.download_repo(
        repo_id=repo_id, repo_type="model", revision=revision,
        local_dir=cache, max_workers=8, file_list=file_list,
    )


def model_source(args, target, expected):
    if args.source:
        root = args.source.resolve(strict=True)
        bundle = read_json(safe_path(root, "bundle_manifest.json"))
        paths, sources = check_bundle(bundle, expected)
        return root, paths, sources
    cache = cache_path(args, target)
    if args.hub == "modelscope":
        bundle = read_json(_modelscope_download_file(
            args.repo, args.revision, "bundle_manifest.json", cache,
        ))
        paths, sources = check_bundle(bundle, expected)
        _modelscope_download_files(args.repo, args.revision, sources, cache)
        return cache, paths, sources
    from huggingface_hub import hf_hub_download, snapshot_download

    bundle = read_json(Path(hf_hub_download(
        repo_id=args.repo, revision=args.revision, filename="bundle_manifest.json", local_dir=cache,
        token=False,
    )))
    paths, sources = check_bundle(bundle, expected)
    snapshot_download(
        repo_id=args.repo, revision=args.revision, allow_patterns=sorted(sources),
        local_dir=cache, token=False,
    )
    return cache, paths, sources


def prepare_model(args, target, expected):
    expected = {name: identity for name, identity in expected.items() if name != RUNTIME_PATH}
    source, paths, sources = model_source(args, target, expected)
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("source and target must be disjoint")
    for name, value in sources.items():
        verify_file(safe_path(source, name), value)
    for name, value in sources.items():
        copy_checked(safe_path(source, name), safe_path(target, name), value)
    for name, canonical in paths.items():
        if name != canonical:
            link_checked(safe_path(target, canonical), safe_path(target, name), expected[name])
    return {
        "hub": "local" if args.source else args.hub,
        "restored_paths": len(paths),
        "unique_content": len(sources),
        "logical_bytes": sum(size for _, size in expected.values()),
        "unique_bytes": sum(size for _, size in sources.values()),
    }


def prepare_tokenizer(args, target, expected):
    if args.source:
        source = args.source.resolve(strict=True)
        fetched_revision = UPSTREAM_REVISION
    elif args.hub == "modelscope":
        source = cache_path(args, target)
        fetched_revision = MODELSCOPE_UPSTREAM_REVISION
        _modelscope_download_files(UPSTREAM_REPO, fetched_revision, expected, source)
    else:
        from huggingface_hub import snapshot_download

        source = cache_path(args, target)
        fetched_revision = UPSTREAM_REVISION
        snapshot_download(
            repo_id=UPSTREAM_REPO, revision=fetched_revision, allow_patterns=sorted(expected),
            local_dir=source, token=False,
        )
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("source and target must be disjoint")
    for name, value in expected.items():
        verify_file(safe_path(source, name), value)
    for name, value in expected.items():
        copy_checked(safe_path(source, name), safe_path(target, name), value)
    return {
        "hub": "local" if args.source else args.hub,
        "tokenizer_files": len(expected),
        "revision": fetched_revision,
        "model_revision": UPSTREAM_REVISION,
    }


def prepare_runtime(target, identity):
    dest = safe_path(target, RUNTIME_PATH)
    if dest.exists():
        verify_file(dest, identity)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tmp_destination(dest) as tmp:
            pending = Path(tmp) / "file"
            subprocess.run([
                "curl", "--fail", "--silent", "--show-error", "--location",
                "--proto", "=https", "--retry", "2", "--max-time", "180",
                "--output", str(pending), RUNTIME_URL,
            ], check=True)
            verify_file(pending, identity)
            os.replace(pending, dest)
    return {"runtime": RUNTIME_PATH, "sha256": identity[0]}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    model = commands.add_parser("model", help="restore the pinned preconverted model bundle")
    model_source_args = model.add_mutually_exclusive_group(required=True)
    model_source_args.add_argument("--source", type=Path, help="local deduplicated model bundle")
    model_source_args.add_argument("--repo", help="model bundle repo ID (owner/repo)")
    model.add_argument("--hub", choices=["modelscope", "hf"], default="modelscope",
                       help="model hosting hub (default: modelscope)")
    model.add_argument("--revision", help="40-hex commit of the model asset repo")
    model.add_argument("--cache-dir", type=Path, help="persistent directory for resumable downloads")
    tokenizer = commands.add_parser("tokenizer", help="fetch tokenizer files from the pinned base model")
    tokenizer.add_argument("--source", type=Path, help="local files for an offline install")
    tokenizer.add_argument("--hub", choices=["modelscope", "hf"], default="modelscope",
                           help="upstream model hosting hub (default: modelscope)")
    tokenizer.add_argument("--cache-dir", type=Path, help="persistent directory for resumable downloads")
    runtime = commands.add_parser("runtime", help="fetch the pinned official RKNN Runtime separately")
    for command in (model, tokenizer, runtime):
        command.add_argument("--target", type=Path, required=True)
        command.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    if args.command == "model":
        if args.repo and not re.fullmatch(r"[0-9a-f]{40}", args.revision or ""):
            model.error("--repo requires --revision with a full commit SHA")
        if args.source and args.revision:
            model.error("--revision is used with --repo")
    return args


def main():
    args = parse_args()
    try:
        groups = install_records(args.manifest)
        root = args.target.resolve()
        if args.command == "model":
            result = prepare_model(args, root, groups["board"])
        elif args.command == "tokenizer":
            result = prepare_tokenizer(args, root, groups["host"])
        else:
            result = prepare_runtime(root, groups["board"][RUNTIME_PATH])
    except (OSError, ValueError, KeyError, TypeError, ImportError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"asset preparation failed: {error}") from None
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
