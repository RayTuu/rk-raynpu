# rk-raynpu

[简体中文](README_CN.md)

`rk-raynpu` is a lightweight C++ runtime for **Rockchip RK3588**. It runs Qwen3.5-0.8B with CPU-managed request state and NPU execution for large matrix projections, prefill FFN graphs, a sharded vocabulary head, and the image encoder. Release `v0.2.0` provides floating-point text generation, a fixed single-image demo, and board-local resident services that eliminate the ~90 s per-request cold start.

| Entry point | Supported inputs |
| --- | --- |
| Text | Cold single request or serial multi-request board resident service. The public CLI defaults to up to 64 published IDs and stops early on EOS (up to 193 templated input IDs at the default cap). Input and output share a 256-slot limit: `input_length + max_new_tokens - 1 <= 256` (`--max-new-tokens` accepts `1–255`). Pass `--max-new-tokens 16` to preserve the `v0.1.0` contract of up to 241 input IDs and 16 published IDs. |
| Image | Cold single-image runner or board visual resident service. Accepts one local JPEG (max 8 MiB, max edge 8192 px, max 16,777,216 pixels) with the fixed question `Is this a kitchen? Answer yes or no.` |

The model and tokenizer are pinned to `Qwen/Qwen3.5-0.8B` (base provenance revision `2fc06364715b967f1860aea9cf38778875588b17`, byte-identical on ModelScope at `4d58a7b524cd33ed843d5125be8cd8f0a452d9bf`). Release coverage is limited to the floating-point route, serial execution, and fixed visual question on this platform. [Upstream model (ModelScope)](https://modelscope.cn/models/Qwen/Qwen3.5-0.8B)

## Install and run

Use a Linux AArch64 RK3588 board with SSH access and permission to use the NPU and read its load. Install Python 3.9+, `tar`, and OpenSSH on the host and board. The host tokenizer and asset downloader use Python 3.10+, `modelscope-hub`, and `transformers==5.8.0`. Tests used RKNPU driver `0.9.3` and pinned RKNN Runtime `2.3.2`. [Troubleshooting](docs/TROUBLESHOOTING_CN.md)

Run from the repository root. Download both ARM64 binaries and `SHA256SUMS.txt` from the matching GitHub Release into `bin/`. Release `v0.2.0` reuses the exact same ModelScope model bundle pinned for `v0.1.0` (no weight re-conversion needed); for other releases, check the matching Release notes. [ModelScope model bundle](https://modelscope.cn/models/RayTuuu/Qwen3.5-0.8B-RK3588-rk-raynpu)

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

Installation verifies the tokenizer, binaries, model assets, graphs, and Runtime. Cold single-request examples:

```bash
python3 deploy/install.py --config ./config.json
python3 deploy/generate.py --config ./config.json --prompt 'What is Earth’s natural satellite? Give a short answer.'
python3 deploy/ask_image.py --config ./config.json --image assets/visual/images/B.jpg
```

### Resident services (amortizing cold start)

Use the same explicit configuration to start, inspect, and stop each board-local service. Text and visual runners (both cold and resident) share one board device lock (`board_install_root/npu_owner.lock` by default) so only one `rk-raynpu` model owner uses the NPU at a time. Older builds and third-party NPU programs do not honor this lock; confirm the NPU is idle before starting.

Services default to a 600-second idle timeout (`--idle-timeout` accepts `30–86400` seconds; `status` does not extend the idle timer). `--resident` does not silently fall back to cold execution; pass `--auto-start` explicitly to launch on demand.

```bash
# Text resident service
python3 deploy/generate.py start --config ./config.json
python3 deploy/generate.py --resident --config ./config.json --prompt 'Explain the difference between a CPU and an NPU in one sentence.'
python3 deploy/generate.py status --config ./config.json
python3 deploy/generate.py stop --config ./config.json

# Visual resident service (stop the text service first; both share the NPU device lock)
python3 deploy/ask_image.py start --config ./config.json
python3 deploy/ask_image.py --resident --config ./config.json --image assets/visual/images/A.jpg
python3 deploy/ask_image.py stop --config ./config.json
```

Malformed JPEGs are rejected before encoding or inference with exit code `3` (zero encode, zero commit, zero publish). Regular image requests retain their published IDs, stop reason, and resource receipts; set `visual.dump_tensors=true` in a separate install configuration only for diagnostics. If SSH disconnects, recover the existing event without re-running inference via `--resume EVENT_ID` (or `--resident --resume EVENT_ID`).

## Execution and performance

Up to 20 input IDs are processed one row at a time; longer prompts use 25-row blocks (padding the final block when needed and committing state only for real rows) while reusing the request state buffer across calls. Cold image requests decode the JPEG on the CPU, run and close the image encoder, then load the language engine; the resident visual service initializes the image encoder before the language engine and serves serial JPEG requests over a board-local `AF_UNIX` socket. [Architecture](docs/ARCHITECTURE_CN.md)

On RK3588 with CPU big cores fixed at 2.208 GHz and the NPU at 800 MHz (8 paired warm-state rounds):

- **Time to first token (TTFT)**: Reusing request state reduced median TTFT by ~**20–24 ms** across all tested prompts — **254.42 ms** (21 tokens), **272.35 ms** (24 tokens), **535.35 ms** (49 tokens), and **265.85 / 265.90 ms** on the two 25-token benchmarks.
- **Decode latency (TPOT)**: Median **85.22 ms/token** and **83.67 ms/token** (~**11.7–12.0 tokens/s**) on the two 25-token benchmarks. These warm-state figures exclude model loading, SSH, and host tokenization.
- **Resident service latency**: Cold CLI calls take ~**93–99 s** end-to-end. In resident mode, board-side text requests run in **0.59–2.41 s** (21–63 input IDs, `cap=16`, median local IPC overhead **127.5 ms**; host CLI end-to-end **10.4–11.9 s** including fresh host tokenizer startup and SSH). Across 24 mixed visual requests on a single PID, board-side valid image median latency is **7.24–7.30 s** (host CLI median **11.99–12.07 s**), and malformed JPEG host CLI median is **0.30 s**. Five consecutive same-boot visual start/stop cycles (`stop`, `SIGTERM`, and `30 s` idle exit) closed all device contexts cleanly with zero new kernel errors; internal kernel IOVA state remains unknown.

See [Benchmarks and scope](docs/BENCHMARKS_CN.md) for full tables, ablations, and scope limits.

## Build and licensing

The ARM64 build scripts take an external toolchain, OpenCV, and the official RKNN Runtime. See the [build instructions](scripts/build/README.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

The project code and original example illustrations are licensed under [Apache-2.0](LICENSE). [Copyright notice](NOTICE)

<details>
<summary>Pinned assets and SHA-256 checksums</summary>

The exact runner, board asset, and host asset digests are in [assets_manifest.json](manifests/assets_manifest.json), [assets.tsv](manifests/assets.tsv), and the Release `SHA256SUMS.txt`. Official Linux AArch64 `librknnrt.so` `v2.3.2` has SHA-256 `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`.

</details>
