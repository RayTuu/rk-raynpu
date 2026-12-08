"""Source checkpoint identity and export receipts."""

import hashlib
import json
import os
from pathlib import Path
import shutil

MODEL_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
MODELSCOPE_REVISION = "4d58a7b524cd33ed843d5125be8cd8f0a452d9bf"
SOURCE_SHA256 = {
    "model.safetensors": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
}
MODELSCOPE_SOURCE_FILES = {
    "model.safetensors-00001-of-00001.safetensors": (SOURCE_SHA256["model.safetensors"], 1746942600),
    "config.json": (SOURCE_SHA256["config.json"], 2907),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def _download_modelscope_snapshot(cache_dir=None):
    target_dir = (
        Path(cache_dir).resolve() / f"modelscope-{MODELSCOPE_REVISION}"
        if cache_dir is not None
        else Path.home() / ".cache" / "rk-raynpu" / f"modelscope-{MODELSCOPE_REVISION}"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        from modelscope_hub import HubApi
    except ImportError:
        try:
            from modelscope.hub.snapshot_download import snapshot_download
        except ImportError as error:
            raise ImportError(
                "ModelScope checkpoint downloads require `modelscope-hub` (`pip install modelscope-hub`) "
                "or `modelscope`; pass `--hub hf` to download from Hugging Face instead."
            ) from error
        snapshot_download(
            model_id=MODEL_ID, revision=MODELSCOPE_REVISION,
            allow_file_pattern=sorted(MODELSCOPE_SOURCE_FILES), local_dir=str(target_dir),
        )
    else:
        api = HubApi()
        file_list = [
            {"Path": name, "Type": "blob", "Sha256": digest, "Size": size}
            for name, (digest, size) in sorted(MODELSCOPE_SOURCE_FILES.items())
        ]
        api.download_repo(
            repo_id=MODEL_ID, repo_type="model", revision=MODELSCOPE_REVISION,
            local_dir=target_dir, max_workers=4, file_list=file_list,
        )
    sharded = target_dir / "model.safetensors-00001-of-00001.safetensors"
    canonical = target_dir / "model.safetensors"
    if not canonical.exists():
        if sha256(sharded) != SOURCE_SHA256["model.safetensors"]:
            raise ValueError(f"{sharded.name} does not match {MODEL_ID}@{REVISION}")
        try:
            os.link(sharded, canonical)
        except OSError:
            shutil.copyfile(sharded, canonical)
    return target_dir


def model_snapshot(model_dir, cache_dir=None, hub="modelscope"):
    if model_dir is None:
        if hub == "modelscope":
            model_dir = _download_modelscope_snapshot(cache_dir)
        else:
            from huggingface_hub import snapshot_download

            model_dir = Path(snapshot_download(
                MODEL_ID, revision=REVISION, allow_patterns=sorted(SOURCE_SHA256),
                cache_dir=cache_dir, token=False,
            ))
    else:
        model_dir = Path(model_dir)
        canonical = model_dir / "model.safetensors"
        sharded = model_dir / "model.safetensors-00001-of-00001.safetensors"
        if not canonical.is_file() and sharded.is_file():
            if sha256(sharded) != SOURCE_SHA256["model.safetensors"]:
                raise ValueError(f"{sharded.name} does not match {MODEL_ID}@{REVISION}")
            try:
                os.link(sharded, canonical)
            except OSError:
                shutil.copyfile(sharded, canonical)
    for name, digest in SOURCE_SHA256.items():
        if sha256(model_dir / name) != digest:
            raise ValueError(f"{name} does not match {MODEL_ID}@{REVISION}")
    return model_dir.resolve()


def add_source_arguments(parser):
    parser.add_argument("--model-dir", type=Path, help="The locked upstream checkpoint, already downloaded")
    parser.add_argument("--cache-dir", type=Path, help="Cache for a download from the official model repository")
    parser.add_argument("--hub", choices=["modelscope", "hf"], default="modelscope",
                        help="Upstream model hub when --model-dir is omitted (default: modelscope)")


def describe(path, root):
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
