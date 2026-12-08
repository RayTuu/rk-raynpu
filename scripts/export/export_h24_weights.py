#!/usr/bin/env python3
"""Export FP32 host weights, ordinary FP16 B[K,N], and the shared embedding."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open

from source_model import REVISION, SOURCE_SHA256, add_source_arguments, describe, model_snapshot, write_json

LANGUAGE = "model.language_model."
EMBEDDING = LANGUAGE + "embed_tokens.weight"
FFN = {
    "FFN_GATE": "mlp.gate_proj.weight",
    "FFN_UP": "mlp.up_proj.weight",
    "FFN_DOWN": "mlp.down_proj.weight",
}
GDN = {
    "GDN_QKV": "linear_attn.in_proj_qkv.weight",
    "GDN_Z": "linear_attn.in_proj_z.weight",
    "GDN_OUT": "linear_attn.out_proj.weight",
}
ATTENTION = {
    "FA_QGATE": "self_attn.q_proj.weight",
    "FA_K": "self_attn.k_proj.weight",
    "FA_V": "self_attn.v_proj.weight",
    "FA_O": "self_attn.o_proj.weight",
}


def export_weights(model_dir, output, layers, include_embedding):
    layer_types = json.loads((model_dir / "config.json").read_text())["text_config"]["layer_types"]
    rows = []
    assets = output / "h24/assets"

    def record(path, key, array):
        rows.append({**describe(path, output), "source": key, "shape": list(array.shape), "dtype": array.dtype.str})

    def export(relative, key, tensor, dtype):
        path = assets / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        array = tensor.float().contiguous().numpy().astype(dtype, copy=False)
        with path.open("xb") as stream:
            array.tofile(stream)
        record(path, key, array)

    with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        for layer in layers:
            prefix = f"{LANGUAGE}layers.{layer}."
            vectors = {
                "input_layernorm.weight": "input_layernorm.weight",
                "post_attention_layernorm.weight": "post_attention_layernorm.weight",
            }
            if layer_types[layer] == "linear_attention":
                projections = {**FFN, **GDN}
                cpu_projections = {
                    "GDN_A": "linear_attn.in_proj_a.weight",
                    "GDN_B": "linear_attn.in_proj_b.weight",
                }
                vectors.update({
                    "GDN_conv.weight": "linear_attn.conv1d.weight",
                    "GDN_A_log": "linear_attn.A_log",
                    "GDN_dt_bias": "linear_attn.dt_bias",
                    "GDN_norm.weight": "linear_attn.norm.weight",
                })
            elif layer_types[layer] == "full_attention":
                projections = {**FFN, **ATTENTION}
                cpu_projections = {}
                vectors.update({
                    "FA_q_norm.weight": "self_attn.q_norm.weight",
                    "FA_k_norm.weight": "self_attn.k_norm.weight",
                })
            else:
                raise ValueError(f"unsupported layer type: {layer_types[layer]}")

            for name, suffix in {**projections, **cpu_projections}.items():
                key = prefix + suffix
                weight = checkpoint.get_tensor(key)
                export(f"weights_f32/L{layer}_{name}.W_NK.f32le.bin", key, weight, "<f4")
                if name in projections:
                    export(f"weights_fp16_bkn/L{layer}_{name}.B_KN.f16le.bin", key, weight.T, "<f2")
            for name, suffix in vectors.items():
                key = prefix + suffix
                weight = checkpoint.get_tensor(key)
                if name == "GDN_conv.weight":
                    weight = weight.squeeze(1)
                export(f"weights_f32/L{layer}_{name}.f32le.bin", key, weight, "<f4")

        if include_embedding:
            key = LANGUAGE + "norm.weight"
            export("weights_f32/final_norm.weight.f32le.bin", key, checkpoint.get_tensor(key), "<f4")
            path = assets / "token_embedding.f32le.bin"
            embed = checkpoint.get_slice(EMBEDDING)
            vocab, hidden_size = embed.get_shape()
            with path.open("xb") as stream:
                for start in range(0, vocab, 4096):
                    embed[start:start + 4096].float().numpy().astype("<f4", copy=False).tofile(stream)
            rows.append({**describe(path, output), "source": EMBEDDING, "shape": [vocab, hidden_size], "dtype": "<f4"})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", choices=range(24), default=list(range(24)))
    parser.add_argument("--no-embedding", action="store_true", help="Skip shared tensors when probing one layer")
    args = parser.parse_args()
    if len(args.layers) != len(set(args.layers)):
        parser.error("select each layer once")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = export_weights(model_snapshot(args.model_dir, args.cache_dir, hub=args.hub), args.output, args.layers, not args.no_embedding)
    write_json(args.output / "h24_weights_receipt.json", {
        "revision": REVISION, "source_sha256": SOURCE_SHA256, "layers": args.layers, "files": rows,
    })


if __name__ == "__main__":
    main()
