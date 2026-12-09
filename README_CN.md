# rk-raynpu

[English](README.md)

`rk-raynpu` 是面向 **Rockchip RK3588** 的轻量 C++ 推理运行时。它用 CPU 管理 Qwen3.5-0.8B 的请求状态，将大矩阵乘、Prefill FFN、三分片词表头和视觉编码交给 NPU。当前版本（`v0.2.0`）提供浮点文本生成、固定单图问答示例，以及消除每次约 90 秒模型冷启动的文本/视觉板端常驻服务。

| 入口 | 支持范围 |
| --- | --- |
| 文本 | 冷启单请求，或板端常驻服务串行处理多请求。公开入口默认最多发布 64 个 ID，遇到 EOS 提前停止；采用默认值时模板编码后输入最多 193 个 ID。输入和输出满足 `输入长度 + max-new-tokens - 1 ≤ 256`（`--max-new-tokens` 支持 `1–255`）。传入 `--max-new-tokens 16` 可保持 `v0.1.0` 的 241 输入 ID 上限与停止合同。 |
| 视觉 | 冷启单图或板端视觉常驻服务。输入为本地单张 JPEG（上限 8 MiB、最长边 8192 像素、总像素 16,777,216），固定问题 `Is this a kitchen? Answer yes or no.`。 |

模型和 tokenizer 固定为 `Qwen/Qwen3.5-0.8B`（基线版本 `2fc06364715b967f1860aea9cf38778875588b17`，魔搭社区字节一致版本 `4d58a7b524cd33ed843d5125be8cd8f0a452d9bf`）。本版交付浮点路线与单机串行执行，量化、开放式视觉对话、其他模型和多请求并发服务暂无支持承诺。[上游模型（魔搭）](https://modelscope.cn/models/Qwen/Qwen3.5-0.8B)

## 安装与试跑

需要宿主机能以 SSH 登录 Linux AArch64 的 RK3588，板端运行账户能访问 NPU 和读取负载。两端需 Python 3.9+、`tar` 和 OpenSSH；宿主 tokenizer 与资产下载环境使用 Python 3.10+、`modelscope-hub` 与 `transformers==5.8.0`。实测板端驱动为 `0.9.3`，Runtime 固定为 `2.3.2`。[排错说明](docs/TROUBLESHOOTING_CN.md)

在仓库根目录运行。从同一版 GitHub Release 下载两枚 ARM64 ELF 和 `SHA256SUMS.txt` 放进 `bin/`。`v0.2.0` 复用与 `v0.1.0` 完全一致的魔搭锁定模型包（无需重新转换权重）；其他版本以对应 Release Notes 为准。[魔搭模型包](https://modelscope.cn/models/RayTuuu/Qwen3.5-0.8B-RK3588-rk-raynpu)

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

安装会校验分词器、ELF、模型、图和 Runtime。冷启单次试跑如下：

```bash
python3 deploy/install.py --config ./config.json
python3 deploy/generate.py --config ./config.json --prompt '7加8是多少？只回答数字。'
python3 deploy/ask_image.py --config ./config.json --image assets/visual/images/B.jpg
```

### 常驻服务（免重复冷启动）

使用同一份显式配置文件启动、查询和停止板端常驻服务。文本和视觉（冷启与常驻）共用一把板端设备锁（默认位于 `board_install_root/npu_owner.lock`），同一时刻只允许一个 `rk-raynpu` 模型实例占用 NPU；旧版本及第三方 NPU 程序不感知该锁，启动前请确认设备空闲。

服务默认空闲 600 秒自动退出（`--idle-timeout` 支持 `30–86400` 秒，`status` 查询不重置计时）。`--resident` 不会悄悄回退冷启动，只有显式传入 `--auto-start` 才会按需拉起服务。

```bash
# 文本常驻服务
python3 deploy/generate.py start --config ./config.json
python3 deploy/generate.py --resident --config ./config.json --prompt '请用一句话解释 CPU 和 NPU 的区别。'
python3 deploy/generate.py status --config ./config.json
python3 deploy/generate.py stop --config ./config.json

# 视觉常驻服务（使用完文本常驻请先 stop，两者共用 NPU 设备锁）
python3 deploy/ask_image.py start --config ./config.json
python3 deploy/ask_image.py --resident --config ./config.json --image assets/visual/images/A.jpg
python3 deploy/ask_image.py stop --config ./config.json
```

坏图会在进入编码和推理前被拒收并以退出码 `3` 返回（零编码、零状态提交、零发布）。正常的视觉事件默认保留发布 IDs、停止原因和资源回执，需要诊断张量时才在独立安装配置中设 `visual.dump_tensors=true`。SSH 中断后可用 `--resume EVENT_ID`（冷启或 `--resident --resume EVENT_ID`）仅回收既有事件而不重复推理。

## 运行路径与实测性能

文本输入不超过 20 个 ID 时逐行处理，更长输入按 25 行切块（末块按需补齐，仅真实位置提交状态），并在复用请求状态的前提下支持动态 `--max-new-tokens`。视觉冷启路径在编码器关闭后再初始化语言引擎；视觉常驻路径按“先视觉编码器、后语言引擎”的顺序常驻同一进程，通过板端本机 `AF_UNIX` 串行服务多图请求。[架构说明](docs/ARCHITECTURE_CN.md)

在 RK3588 上固定 CPU 大核 2.208 GHz、NPU 800 MHz 的 8 轮定频暖态实测中：

- **首 token 延迟（TTFT）**：因复用了请求状态缓冲，21 / 24 / 49-token 提示词的 TTFT 中位为 **254.42 ms**、**272.35 ms** 和 **535.35 ms**；两组 25-token 基准为 **265.85 ms** 和 **265.90 ms**。相对同轮 `v0.1.0` 双基线，配对中位缩短约 **20–24 ms**。
- **解码速度（TPOT）**：两组 25-token 基准中位为 **85.22 ms/token** 与 **83.67 ms/token**（约 **11.7–12.0 tokens/s**）。上述指标均不含模型加载、SSH 与宿主分词。
- **常驻端到端收益**：冷启动单次命令约需 **93–99 s**；启用常驻后，文本板端单次请求为 **0.59–2.41 s**（21–63 输入 IDs，`cap=16`，板内 IPC 额外开销中位 **127.5 ms**；宿主机单次 CLI 约 **10.4–11.9 s**，含每次冷启宿主分词器与 SSH 往返），视觉同实例 24 次混合压测中有效图板端中位为 **7.24–7.30 s**（宿主机 CLI 中位 **11.99–12.07 s**），坏图 CLI 中位 **0.30 s**。同 boot 五轮视觉启停（含 `stop` / `SIGTERM` / `30 s` 空闲退出）均干净释放全部设备上下文且无新增内核报错；内核内部 IOVA 长期状态仍记为未知。

完整分项对照、冷启/常驻压测明细与适用边界见 [性能与证据边界](docs/BENCHMARKS_CN.md)。

## 构建与许可

源码构建使用项目的 ARM64 构建脚本、外部工具链、OpenCV 和官方 RKNN Runtime。参见 [构建说明](scripts/build/README.md) 与 [第三方声明](THIRD_PARTY_NOTICES.md)。

项目代码和原创示例图采用 [Apache-2.0](LICENSE)。[著作权署名](NOTICE)

<details>
<summary>锁定资产与 SHA256</summary>

两枚入口的准确 SHA256、板端资产和宿主文件以 [机器可读清单](manifests/assets_manifest.json)、[TSV 清单](manifests/assets.tsv) 及 Release 的 `SHA256SUMS.txt` 为准。官方 Linux AArch64 `librknnrt.so` `v2.3.2` 摘要为 `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`。

</details>
