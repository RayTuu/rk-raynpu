#!/usr/bin/env python3
"""Export a fixed P25 FFN with the deployment RMSNorm and FP16-derived weights."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from source_model import describe, sha256, write_json


class CompleteFFN(nn.Module):
    def __init__(self, weights, layer):
        super().__init__()
        for name, kind, stem, dtype, shape in (
            ("norm", "weights_f32", "post_attention_layernorm.weight.f32le", "<f4", (1024,)),
            ("gate", "weights_fp16_bkn", "FFN_GATE.B_KN.f16le", "<f2", (1024, 3584)),
            ("up", "weights_fp16_bkn", "FFN_UP.B_KN.f16le", "<f2", (1024, 3584)),
            ("down", "weights_fp16_bkn", "FFN_DOWN.B_KN.f16le", "<f2", (3584, 1024)),
        ):
            path = weights / kind / f"L{layer}_{stem}.bin"
            value = np.fromfile(path, dtype=dtype).reshape(shape).astype(np.float32)
            self.register_buffer(name, torch.from_numpy(value))

    def forward(self, hidden):
        normalized = hidden * torch.rsqrt(torch.mean(hidden * hidden, dim=-1, keepdim=True) + 1e-6)
        normalized = normalized * (1.0 + self.norm)
        gate = normalized @ self.gate
        up = normalized @ self.up
        return hidden + (torch.nn.functional.silu(gate) * up) @ self.down


def export_ffn(weights, layer, output, input_path):
    model = CompleteFFN(weights, layer).eval()
    if input_path is None:
        random = np.random.default_rng(3588)
        hidden = random.normal(0.0, 0.1, size=(25, 1024)).astype("<f4")
        probe = {"description": "deterministic host-only probe"}
    else:
        hidden = np.fromfile(input_path, dtype="<f4").reshape((25, 1024))
        probe = {"description": "caller-provided FP32 [25,1024]", "sha256": sha256(input_path)}
    if not np.isfinite(hidden).all():
        raise ValueError("FFN input contains non-finite values")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tensor = torch.from_numpy(hidden)
    with torch.inference_mode():
        reference = model(tensor).numpy()
        torch.onnx.export(
            model, tensor, str(output), input_names=["hidden"], output_names=["output"],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
    onnx.checker.check_model(str(output))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    observed = ort.InferenceSession(str(output), options, providers=["CPUExecutionProvider"]).run(
        ["output"], {"hidden": hidden},
    )[0]
    delta = observed.astype(np.float64) - reference.astype(np.float64)
    relative_l2 = float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-30))
    max_abs = float(np.max(np.abs(delta)))
    limit = 1e-4 * max(1.0, float(np.max(np.abs(reference))))
    passed = bool(np.isfinite(observed).all() and relative_l2 <= 1e-5 and max_abs <= limit)
    write_json(output.with_suffix(".onnx.json"), {
        "layer": layer, "input": probe, "input_shape": [25, 1024], "onnx": describe(output, output.parent),
        "relative_l2": relative_l2, "max_abs": max_abs, "max_abs_limit": limit, "pass": passed,
    })
    if not passed:
        raise RuntimeError("FFN ONNX differs from its PyTorch reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="h24/assets directory")
    parser.add_argument("--layer", type=int, choices=range(24), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Optional real FFN activation, FP32 [25,1024]")
    args = parser.parse_args()
    export_ffn(args.weights, args.layer, args.output, args.input)


if __name__ == "__main__":
    main()
