#!/usr/bin/env python3
"""Convert a checked ONNX graph using the pinned Toolkit2 compiler."""

import argparse
from importlib.metadata import version
from pathlib import Path

from source_model import describe, write_json

TOOLKIT_VERSION = "2.3.2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()
    actual_version = version("rknn-toolkit2")
    if actual_version != TOOLKIT_VERSION:
        parser.error(f"expected RKNN-Toolkit2 {TOOLKIT_VERSION}, found {actual_version}")
    if args.target.exists():
        parser.error("target already exists")

    import onnx
    from rknn.api import RKNN

    source = args.source.resolve(strict=True)
    onnx.checker.check_model(str(source))
    args.target.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.target.with_suffix(".partial.rknn")
    if temporary.exists():
        parser.error("partial target already exists")
    converter = RKNN()
    results = {}

    def check(operation, result):
        results[operation] = result
        if result not in (0, None):
            raise RuntimeError(f"RKNN {operation} returned {result}")

    try:
        if args.vision:
            check("config", converter.config(
                target_platform="rk3588", mean_values=[[127.5, 127.5, 127.5]],
                std_values=[[127.5, 127.5, 127.5]],
            ))
            check("load_onnx", converter.load_onnx(
                model=str(source), inputs=["pixel"], input_size_list=[[1, 3, 448, 448]],
            ))
        else:
            check("config", converter.config(
                target_platform="rk3588", float_dtype="float16", optimization_level=3,
            ))
            check("load_onnx", converter.load_onnx(model=str(source)))
        check("build", converter.build(do_quantization=False))
        check("export_rknn", converter.export_rknn(str(temporary)))
        if not temporary.is_file() or not temporary.stat().st_size:
            raise RuntimeError("RKNN export produced no data")
        temporary.replace(args.target)
    finally:
        try:
            check("release", converter.release())
        finally:
            temporary.unlink(missing_ok=True)
    write_json(args.target.with_suffix(".rknn.json"), {
        "toolkit": actual_version, "platform": "rk3588", "do_quantization": False,
        "source": describe(source, source.parent), "target": describe(args.target, args.target.parent),
        "return_codes": results,
    })


if __name__ == "__main__":
    main()
