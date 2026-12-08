# Export rk-raynpu model components

This workflow starts with [Qwen/Qwen3.5-0.8B](https://modelscope.cn/models/Qwen/Qwen3.5-0.8B) (pinned ModelScope commit `4d58a7b524cd33ed843d5125be8cd8f0a452d9bf`, SHA256-identical to upstream provenance revision `2fc06364715b967f1860aea9cf38778875588b17`) and creates new artifacts for the RK3588. Each invocation checks both checkpoint and config SHA256. If no local checkpoint is specified, the exporter downloads two files from ModelScope by default (or from Hugging Face with `--hub hf`). It does not load remote model code.

Use Linux x86-64 with two Python environments. The host exporter was exercised with Python 3.10, PyTorch 2.6.0, Transformers 5.8.0, safetensors 0.5.3, NumPy 1.26.4, ONNX 1.18.0 and ONNX Runtime 1.23.2. Install `modelscope-hub==0.7.3` (or `huggingface_hub` when using `--hub hf`) in the host environment to download the checkpoint. Use a separate Python with the official [RKNN-Toolkit2 2.3.2 wheel and matching dependencies](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2/rknn-toolkit2). The vision conversion uses the most memory. The orchestrator runs converters one at a time.

From the public repository root, select paths for your environments and a new output directory.

```bash
host_python=/path/to/host-venv/bin/python
toolkit_python=/path/to/toolkit-venv/bin/python
output_dir=./exported-representative

"$host_python" -B scripts/export/export_all.py \
  --toolkit-python "$toolkit_python" --scope representative --output "$output_dir"
```

Add `--model-dir /path/to/upstream-snapshot` to reuse a local checkpoint. Add `--cache-dir /path/to/cache` to choose a download cache. The representative run writes one layer's language weights, one FP16 M25 FFN graph, the first of three vocabulary graphs and the fixed 448×448 vision encoder. It checks the FFN and vision ONNX outputs against PyTorch and the vocabulary projection against the source embedding. It records each conversion result and exact artifact digests. The default uses deterministic host probes. To compare real inputs, supply `--ffn-input` with a `[25,1024]` FP32 activation and `--vision-input` with normalized `[1,3,448,448]` FP32 RGB. The vision graph compiles the fixed grid `[1,28,28]` into the encoder and outputs `[196,1024]`. Toolkit2 sets RGB mean and standard deviation to 127.5 for the board-side pixel input.

The same orchestrator accepts `--scope components` to request all 24 layers, the shared embedding and final norm, 24 M25 FFNs, all three shards, and the vision encoder. Each converter runs in its own process, temporary ONNX files are deleted after use, and the export writes its own SHA256 manifest. The documented qualification is the representative run. A different Toolkit2 build result may have a different SHA256 even with identical ONNX input.

The frozen installer also checks a startup H24 package with legacy compatibility graphs, input templates, indices and a legacy single-head file. The component exporter currently generates the main tensors and graphs. A complete, separately qualified installer bundle assembled from these outputs is still pending. Use the preconverted release assets and their matching manifests for deployment.
