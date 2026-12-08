#!/usr/bin/env python3
"""Export the fixed 448×448 vision encoder to ONNX and optionally RKNN."""

import argparse
import gc
from pathlib import Path
import subprocess

import numpy as np
import onnx
import onnxruntime as ort
from safetensors import safe_open
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

from source_model import REVISION, add_source_arguments, describe, model_snapshot, sha256, write_json


def load_vision(model_dir):
    config = Qwen3_5Config.from_pretrained(model_dir, local_files_only=True).vision_config
    config._attn_implementation = "eager"
    model = Qwen3_5VisionModel(config).eval()
    prefix = "model.visual."
    with torch.no_grad(), safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        names = {name[len(prefix):] for name in checkpoint.keys() if name.startswith(prefix)}
        parameters = model.state_dict()
        if names != parameters.keys():
            raise ValueError("checkpoint does not exactly match the vision encoder parameters")
        for name, target in parameters.items():
            source = checkpoint.get_tensor(prefix + name)
            if source.shape != target.shape:
                raise ValueError(f"unexpected shape for vision parameter {name}")
            target.copy_(source)
    return model


def flatten_patches(pixel):
    # Two identical frames feed the temporal patch kernel for a still image.
    # Order the 16×16 patches in groups of four consumed by the patch merger.
    frames = pixel.expand(2, 3, 448, 448)
    patches = frames.reshape(2, 3, 14, 2, 16, 14, 2, 16)
    return patches.permute(2, 5, 3, 6, 1, 0, 4, 7).reshape(784, 1536)


class FixedVision(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model
        grid = torch.tensor([[1, 28, 28]], dtype=torch.int64)
        with torch.no_grad():
            self.register_buffer("embedding", model.fast_pos_embed_interpolate(grid))
            doubled = model.rot_pos_emb(grid).repeat(1, 2)
            self.register_buffer("cos", doubled.cos())
            self.register_buffer("sin", doubled.sin())
        self.register_buffer("cu_seqlens", torch.tensor([0, 784], dtype=torch.int64))

    def forward(self, pixel):
        hidden = self.encoder.patch_embed(flatten_patches(pixel)) + self.embedding
        for block in self.encoder.blocks:
            hidden = block(hidden, cu_seqlens=self.cu_seqlens, position_embeddings=(self.cos, self.sin))
        return self.encoder.merger(hidden)


def export_vision(model_dir, output, input_path=None):
    if output.exists():
        raise FileExistsError(output)
    model = load_vision(model_dir)
    pixel_shape = (1, 3, 448, 448)
    if input_path is None:
        pixels = np.random.default_rng(3588).uniform(-1, 1, size=pixel_shape).astype("<f4")
        input_proof = {"description": "deterministic host-only probe"}
    else:
        pixels = np.fromfile(input_path, dtype="<f4").reshape(pixel_shape)
        input_proof = {"description": "caller-provided normalized RGB [1,3,448,448]", "sha256": sha256(input_path)}
    if not np.isfinite(pixels).all() or np.abs(pixels).max() > 1.0:
        raise ValueError("vision input must be normalized to [-1,1]")
    wrapper = FixedVision(model).eval()
    xt = torch.from_numpy(pixels)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        reference = model(flatten_patches(xt), torch.tensor([[1, 28, 28]], dtype=torch.int64)).pooler_output.numpy()
        wrapped = wrapper(xt).numpy()
        np.testing.assert_allclose(reference, wrapped, atol=1e-6, rtol=1e-6)
        torch.onnx.export(
            wrapper, xt, str(output), input_names=["pixel"], output_names=["embedding"],
            opset_version=15, do_constant_folding=True, dynamo=False,
        )
    del model, wrapper
    gc.collect()

    onnx.checker.check_model(str(output))
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(output), session_options, providers=["CPUExecutionProvider"])
    actual = session.run(["embedding"], {"pixel": pixels})[0]
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    max_abs = float(np.max(np.abs(delta)))
    relative_l2 = float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-30))
    passed = bool(
        actual.shape == (196, 1024) and np.isfinite(actual).all() and max_abs <= 0.002 and relative_l2 <= 1e-4
    )
    write_json(output.with_suffix(".onnx.json"), {
        "revision": REVISION, "input_shape": list(pixel_shape), "output_shape": list(actual.shape),
        "input": input_proof, "wrapped_hf_equals_reference": True, "relative_l2": relative_l2,
        "max_abs": max_abs, "onnx": describe(output, output.parent), "pass": passed,
    })
    if not passed:
        raise RuntimeError("vision ONNX differs from its upstream PyTorch reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--toolkit-python", type=Path)
    parser.add_argument("--rknn", type=Path)
    args = parser.parse_args()
    if (args.toolkit_python is None) != (args.rknn is None):
        parser.error("--toolkit-python and --rknn must be used together")
    export_vision(model_snapshot(args.model_dir, args.cache_dir, hub=args.hub), args.onnx, args.input)
    if args.toolkit_python is not None:
        subprocess.run(
            [str(args.toolkit_python.absolute()), "-B", str(Path(__file__).with_name("convert_rknn.py")),
             "--vision", "--source", str(args.onnx), "--target", str(args.rknn)],
            check=True,
        )


if __name__ == "__main__":
    main()
