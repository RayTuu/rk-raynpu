# rk-raynpu

[English](README.md)

`rk-raynpu` 是面向 **Rockchip RK3588** 的轻量 C++ 推理运行时。它用 CPU 管理 Qwen3.5-0.8B 的请求状态，将大矩阵乘、Prefill FFN、三分片词表头和视觉编码交给 NPU。首版提供浮点文本生成和固定单图问答示例。

| 入口 | 支持范围 |
| --- | --- |
| 文本 | 单请求。经过对话模板编码后为 1–241 个输入 ID。遇到 EOS 停止，或最多发布 16 个 ID。 |
| 视觉 | 本地单张 JPEG。固定问题 `Is this a kitchen? Answer yes or no.`。 |

模型和 tokenizer 固定为 `Qwen/Qwen3.5-0.8B`（基线版本 `2fc06364715b967f1860aea9cf38778875588b17`，魔搭社区字节一致版本 `4d58a7b524cd33ed843d5125be8cd8f0a452d9bf`）。本版交付浮点路线，量化、开放式视觉对话、其他模型和并发服务暂无支持承诺。[上游模型（魔搭）](https://modelscope.cn/models/Qwen/Qwen3.5-0.8B)

## 安装与试跑

需要宿主机能以 SSH 登录 Linux AArch64 的 RK3588，板端运行账户能访问 NPU 和读取负载。两端需 Python 3.9+、`tar` 和 OpenSSH；宿主 tokenizer 与资产下载环境使用 Python 3.10+、`modelscope-hub` 与 `transformers==5.8.0`。实测板端驱动为 `0.9.3`，Runtime 固定为 `2.3.2`。[排错说明](docs/TROUBLESHOOTING_CN.md)

在仓库根目录运行。将同一版 Release 的两枚 ELF 和 `SHA256SUMS.txt` 都放进 `bin/`。下方命令使用 `v0.1.0` 的锁定模型包。其他版本以对应 Release Notes 为准。[魔搭模型包](https://modelscope.cn/models/RayTuuu/Qwen3.5-0.8B-RK3588-rk-raynpu)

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

在 `config.json` 中填写自己的 SSH 地址、板端共享根与安装根，并更新 `text` 和 `visual` 的对应子路径。两个板端根应各自独立，且当前账户有写权限。宿主相对路径以配置文件所在目录为准。以下命令从配置取地址和共享根，通过 `rsync` 或 `tar` 保留硬链接，将完整资产同步到板端。[自行导出](scripts/export/README.md)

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

安装会校验分词器、ELF、模型、图和 Runtime。

```bash
python3 deploy/install.py --config ./config.json
python3 deploy/generate.py --config ./config.json --prompt '7加8是多少？只回答数字。'
python3 deploy/ask_image.py --config ./config.json --image assets/visual/images/B.jpg
```

坏图会在加载模型前被拒收。正常的视觉事件默认保留发布 IDs、停止原因和资源回执，需要诊断张量时才在独立安装配置中设 `visual.dump_tensors=true`。SSH 中断后可用 `python3 deploy/ask_image.py --config ./config.json --resume EVENT_ID` 回收原事件。

## 如何运行与实测边界

文本输入不超过 20 个 ID 时逐行处理。更长输入按 25 行切块，末块可补齐，只有真实输入行写入状态。视觉先用 CPU 解码 JPEG，编码器将特征交给 CPU 后释放设备资源，语言模型再初始化。[架构说明](docs/ARCHITECTURE_CN.md)

在 RK3588 上固定 CPU 大核 2.208 GHz、NPU 800 MHz 的板端暖态实测中，21 / 24 / 49-token 提示词的首 token 延迟（TTFT）中位分别为 **275.63 ms**、**292.32 ms** 和 **566.08 ms**；两组 25-token 基准的解码延迟（TPOT）中位为 **82.79 ms/token** 与 **83.07 ms/token**（约 **12 tokens/s**）。上述指标不含模型加载、SSH 与宿主 tokenization。视觉路径在父版同一 boot 连续 10 次测试通过，默认关闭诊断转储的发布附件与本仓库原创示例图已在实板通过 `No / Yes / 坏图退出 3 / No` 验收。完整分项对照、内部基线对比与适用边界见 [性能与证据边界](docs/BENCHMARKS_CN.md)。

## 构建与许可

源码构建使用项目的 ARM64 构建脚本、外部工具链、OpenCV 和官方 RKNN Runtime。参见 [构建说明](scripts/build/README.md) 与 [第三方声明](THIRD_PARTY_NOTICES.md)。

项目代码和原创示例图采用 [Apache-2.0](LICENSE)。[著作权署名](NOTICE)

<details>
<summary>锁定资产与 SHA256</summary>

两枚入口的准确 SHA256、板端资产和宿主文件以 [机器可读清单](manifests/assets_manifest.json) 及 Release 的 `SHA256SUMS.txt` 为准。官方 Linux AArch64 `librknnrt.so` `v2.3.2` 摘要为 `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`。

</details>
