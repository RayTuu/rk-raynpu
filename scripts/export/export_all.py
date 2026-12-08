#!/usr/bin/env python3
"""Run the rk-raynpu weight and graph export stages in separate processes."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from source_model import REVISION, SOURCE_SHA256, add_source_arguments, describe, model_snapshot, write_json

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--toolkit-python", type=Path, required=True, help="Python with RKNN-Toolkit2 2.3.2")
    parser.add_argument("--scope", choices=["representative", "components"], default="representative")
    parser.add_argument("--ffn-input", type=Path, help="Optional layer 0 FP32 [25,1024] activation")
    parser.add_argument("--vision-input", type=Path, help="Optional FP32 normalized RGB [1,3,448,448]")
    args = parser.parse_args()
    output = args.output.resolve()
    scope = args.scope
    model = model_snapshot(args.model_dir, args.cache_dir, hub=args.hub)
    toolkit = args.toolkit_python.absolute()
    if not toolkit.is_file():
        parser.error("Toolkit Python not found")
    output.mkdir(parents=True, exist_ok=False)
    layers = list(range(24)) if scope == "components" else [0]
    shards = list(range(3)) if scope == "components" else [0]
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    receipts_dir = output / "receipts"
    receipts_dir.mkdir()

    def run(script, *argv, python=sys.executable):
        subprocess.run([str(python), "-B", str(HERE / script), *map(str, argv)], env=env, check=True)

    def retain_onnx_receipt(graph, label):
        shutil.copy2(graph.with_suffix(".onnx.json"), receipts_dir / f"{label}.onnx.json")

    def compile_graph(graph, asset, vision=False):
        flags = ["--vision"] if vision else []
        run("convert_rknn.py", "--source", graph, "--target", asset, *flags, python=toolkit)
        asset.with_suffix(".rknn.json").replace(receipts_dir / f"{asset.stem}.rknn.json")

    # Keep the ONNX intermediates only for the current converter invocation.
    with tempfile.TemporaryDirectory(prefix="rk-raynpu-onnx-", dir=output) as working:
        temp = Path(working)
        weight_stage = temp / "weights"
        weight_flags = ["--no-embedding"] if scope == "representative" else []
        run("export_h24_weights.py", "--model-dir", model, "--output", weight_stage,
            "--layers", *layers, *weight_flags)
        (weight_stage / "h24").replace(output / "h24")
        (weight_stage / "h24_weights_receipt.json").replace(receipts_dir / "h24_weights.json")

        ffn_rows = []
        for layer in layers:
            name = f"FFN_L{layer}_M25"
            graph = temp / f"{name}.onnx"
            asset = output / "m25" / f"{name}.rknn"
            input_args = ["--input", args.ffn_input] if layer == 0 and args.ffn_input else []
            run("export_ffn_graphs.py", "--weights", output / "h24/assets", "--layer", layer,
                "--output", graph, *input_args)
            retain_onnx_receipt(graph, name)
            compile_graph(graph, asset)
            ffn_rows.append(describe(asset, output / "m25"))
            graph.unlink()
        with (output / "m25/files.tsv").open("x", encoding="utf-8") as index:
            for row in ffn_rows:
                index.write(f"{row['sha256']} {row['bytes']} {row['path']}\n")

        for shard in shards:
            graph = temp / f"H{shard}.onnx"
            run("export_head_shards.py", "--model-dir", model, "--shard", shard, "--output", graph)
            retain_onnx_receipt(graph, f"H{shard}")
            compile_graph(graph, output / "head" / f"H{shard}.rknn")
            graph.unlink()

        graph = temp / "vision.onnx"
        vision_args = ["--input", args.vision_input] if args.vision_input else []
        run("export_vision_rknn.py", "--model-dir", model, "--onnx", graph, *vision_args)
        retain_onnx_receipt(graph, "vision")
        compile_graph(graph, output / "vision/model.rknn", vision=True)

    weights = json.loads((receipts_dir / "h24_weights.json").read_text())["files"]
    graph_assets = [describe(path, output) for path in output.rglob("*.rknn")]
    write_json(output / "export_manifest.json", {
        "status": "HOST_COMPONENT_EXPORT_PASS",
        "revision": REVISION, "source_sha256": SOURCE_SHA256, "scope": scope, "layers": layers, "shards": shards,
        "files": weights + sorted(graph_assets, key=lambda row: row["path"]) + [describe(output / "m25/files.tsv", output)],
        "deployment_qualified": False,
    })


if __name__ == "__main__":
    main()
