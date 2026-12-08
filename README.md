# rk-raynpu

[简体中文](README_CN.md)

`rk-raynpu` is a lightweight C++ runtime for **Rockchip RK3588**. It runs Qwen3.5-0.8B with CPU-managed request state and NPU execution for large matrix projections, prefill FFN graphs, a sharded vocabulary head, and the image encoder. The first release supports floating-point text generation and a fixed single-image demo.

| Entry point | Supported inputs |
| --- | --- |
| Text | One request with 1–241 input IDs after applying the chat template. Generation stops on EOS or after publishing 16 IDs. |
| Image | One local JPEG and the fixed question `Is this a kitchen? Answer yes or no.` |

The model and tokenizer are pinned to `Qwen/Qwen3.5-0.8B` (base provenance revision `2fc06364715b967f1860aea9cf38778875588b17`, byte-identical on ModelScope at `4d58a7b524cd33ed843d5125be8cd8f0a452d9bf`). Release coverage is limited to the floating-point route and fixed question on this platform. [Upstream model (ModelScope)](https://modelscope.cn/models/Qwen/Qwen3.5-0.8B)

## Install and run

Use a Linux AArch64 RK3588 board with SSH access and permission to use the NPU and read its load. Install Python 3.9+, `tar`, and OpenSSH on the host and board. The host tokenizer and asset downloader use Python 3.10+, `modelscope-hub`, and `transformers==5.8.0`. Tests used RKNPU driver `0.9.3` and pinned RKNN Runtime `2.3.2`. [Troubleshooting](docs/TROUBLESHOOTING_CN.md)

Run from the repository root. Place both ARM64 binaries and `SHA256SUMS.txt` from the same Release in `bin/`. The following commands use the model bundle pinned for `v0.1.0`. For other releases, use the revision in the matching Release notes. [ModelScope model bundle](https://modelscope.cn/models/RayTuuu/Qwen3.5-0.8B-RK3588-rk-raynpu)

```bash
(cd bin && sha256sum -c SHA256SUMS.txt)
python3 -m pip install 'modelscope-hub==0.7.3' 'transformers==5.8.0'
MS_REPO='RayTuuu/Qwen3.5-0.8B-RK3588-rk-raynpu'
MS_COMMIT='3369a7892a461f81e691e05bbb789f92211375df'
python3 scripts/assets/download_assets.py model --repo "$MS_REPO" --revision "$MS_COMMIT" --target ./board_shared_assets
python3 scripts/assets/download_assets.py tokenizer --target ./tokenizer
bash scripts/assets/download_runtime.sh ./board_shared_assets
cp deploy/config.example.json ./config.json
```

Set the board's SSH address, shared root, install root, and matching `text` and `visual` subpaths in `config.json`. Use two separate board roots writable by the board account. Host relative paths are relative to the configuration file. These commands read the address and shared root from the config and preserve hard links with `rsync` or `tar`. [Export from upstream weights](scripts/export/README.md)

```bash
BOARD=$(python3 -c 'import json; print(json.load(open("config.json"))["board"])')
SHARED=$(python3 -c 'import json; print(json.load(open("config.json"))["board_shared_assets_root"])')
ssh "$BOARD" "$(printf 'mkdir -p -- %q' "$SHARED")"
if command -v rsync >/dev/null && ssh "$BOARD" 'command -v rsync' >/dev/null; then
  rsync -aHs ./board_shared_assets/ "$BOARD:$SHARED/"
else
  (set -o pipefail; tar -C ./board_shared_assets -cf - . | ssh "$BOARD" "$(printf 'tar -xmf - -C %q' "$SHARED")")
fi
```

Installation verifies the tokenizer, binaries, model assets, graphs, and Runtime.

```bash
python3 deploy/install.py --config ./config.json
python3 deploy/generate.py --config ./config.json --prompt 'What is Earth’s natural satellite? Give a short answer.'
python3 deploy/ask_image.py --config ./config.json --image assets/visual/images/B.jpg
```

Malformed JPEGs are rejected before model initialization. Regular image requests retain their published IDs, stop reason, and resource receipts. To collect diagnostic tensors, set `visual.dump_tensors=true` in a separate install configuration. If SSH disconnects, recover the existing event with `python3 deploy/ask_image.py --config ./config.json --resume EVENT_ID`.

## Execution and performance

Up to 20 input IDs are processed one row at a time. Longer prompts use 25-row blocks, padding the final block when needed and committing state only for real input rows. Image requests decode the JPEG on the CPU, run and close the image encoder, then load the language engine. [Architecture](docs/ARCHITECTURE_CN.md)

On RK3588 with CPU big cores fixed at 2.208 GHz and the NPU at 800 MHz, warm-state median time to first token (TTFT) is **275.63 ms** (21 tokens), **292.32 ms** (24 tokens), and **566.08 ms** (49 tokens). On two 25-token benchmarks, median decode latency (TPOT) is **82.79 ms/token** and **83.07 ms/token** (~**12 tokens/s**). These figures exclude model loading, SSH, and host tokenization. Ten consecutive visual calls passed within a single boot on the parent build, and the default no-dump Release binaries with the included example images passed on-board validation (`No` / `Yes` / exit 3 on malformed JPEG / `No`). See [Benchmarks and scope](docs/BENCHMARKS_CN.md) for full ablations, internal comparisons, and scope limits.

## Build and licensing

The ARM64 build scripts take an external toolchain, OpenCV, and the official RKNN Runtime. See the [build instructions](scripts/build/README.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

The project code and original example illustrations are licensed under [Apache-2.0](LICENSE). [Copyright notice](NOTICE)

<details>
<summary>Pinned assets and SHA-256 checksums</summary>

The exact runner, board asset, and host asset digests are in the [manifest](manifests/assets_manifest.json) and the Release `SHA256SUMS.txt`. Official Linux AArch64 `librknnrt.so` `v2.3.2` has SHA-256 `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`.

</details>
