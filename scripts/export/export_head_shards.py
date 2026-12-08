#!/usr/bin/env python3
"""Export one FP16 vocabulary slice from the checkpoint's tied embedding."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from safetensors import safe_open

from source_model import REVISION, add_source_arguments, describe, model_snapshot, write_json

BOUNDS = (0, 82752, 165504, 248320)
EMBEDDING = "model.language_model.embed_tokens.weight"


def export_head(model_dir, shard, output):
    first, last = BOUNDS[shard:shard + 2]
    columns = last - first
    probe = np.random.default_rng(3588).normal(0.0, 0.1, size=(1, 1024)).astype("<f2")
    probe_f32 = probe.astype(np.float32).reshape(-1)
    expected = np.empty(columns, dtype="<f2")
    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        embedding = checkpoint.get_slice(EMBEDDING)
        if embedding.get_shape() != [BOUNDS[-1], 1024]:
            raise ValueError("unexpected embedding shape")
        # The vocabulary is the N axis in B[K,N], contiguous within each row.
        packed = np.empty((1024, columns), dtype="<f2")
        for start in range(first, last, 4096):
            end = min(start + 4096, last)
            vocab_rows = embedding[start:end].float().numpy().astype("<f2")
            packed[:, start - first:end - first] = vocab_rows.T
            expected[start - first:end - first] = vocab_rows.astype(np.float32) @ probe_f32
    digest = hashlib.sha256(memoryview(packed)).hexdigest()
    weight = TensorProto(name="B", data_type=TensorProto.FLOAT16, dims=[1024, columns])
    weight.raw_data = packed.tobytes(order="C")
    del packed
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["normalized_hidden", "B"], ["logits"])],
        f"Vocabulary_H{shard}",
        [helper.make_tensor_value_info("normalized_hidden", TensorProto.FLOAT16, [1, 1024])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT16, [1, columns])],
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(output))
    del model, graph, weight
    onnx.checker.check_model(str(output))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(output), options, providers=["CPUExecutionProvider"])
    observed = session.run(["logits"], {"normalized_hidden": probe})[0]
    delta = observed.reshape(-1).astype(np.float64) - expected.astype(np.float64)
    relative_l2 = float(np.linalg.norm(delta) / max(np.linalg.norm(expected), 1e-30))
    passed = bool(observed.shape == (1, columns) and np.isfinite(observed).all() and relative_l2 <= 5e-4)
    write_json(output.with_suffix(".onnx.json"), {
        "revision": REVISION, "shard": shard, "embedding_key": EMBEDDING, "range": [first, last],
        "b_shape": [1024, columns], "storage": "fp16 little-endian", "weight_sha256": digest,
        "onnx": describe(output, output.parent), "relative_l2": relative_l2, "pass": passed,
    })
    if not passed:
        raise RuntimeError("word-head ONNX differs from the source embedding projection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--shard", type=int, choices=range(3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_head(model_snapshot(args.model_dir, args.cache_dir, hub=args.hub), args.shard, args.output)


if __name__ == "__main__":
    main()
