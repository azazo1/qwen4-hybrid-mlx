# Qwen4-35B-A3B 混合精度 MLX 合并与推理

在 Apple 芯片 Mac 上运行 Unsloth 语言主体与 mlx-community 的 PLE/Engram、视觉编码器和 MTP 头。专家 gate/up 使用 4-bit 仿射量化，专家 down 使用 5-bit，注意力投影和语言输出头使用 8-bit。Engram 使用 4-bit，每组 32 个权重。这里发布合并与推理源码，权重从两个上游仓库下载。

## 下载、合并、问一句话

在 Apple 芯片 Mac 上，用 Python 3.11 或 3.12 在仓库根目录执行：

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mac.txt
python merge.py
python generate.py '晴天的天空通常是什么颜色？只回答两个字。' --max-tokens 4
```

合并脚本从 Hugging Face 读取固定版本的索引，从 ModelScope 按分片下载并校验 SHA-256。建议准备 50 GiB 可用磁盘空间。最终的 11 个分片写入 `weights/`，共 3,260 个张量，权重数据约 34.2 GiB。下载中断后可重新执行同一命令。手上已有这套合并权重时，可跳过合并，用 `python generate.py --model /path/to/merged '你好' --max-tokens 4` 直接运行。

`generate.py` 是纯文本、贪心解码的低内存 MLX 参考实现。它按层加载模型，每个新 token 都重新前向计算，适合验证权重和输出。完整提示和输出越长，耗时越多。

模型来源：[Unsloth 语言主体](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit/tree/5bd475d476564d08547250ef48373f5faf387e62) · [mlx-community 辅助权重](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f)

## 用已有 Hybrid 权重制作 OpenUncensored 副本

手上已有本项目合并的原版 `weights/` 时，可以离线编辑出一份独立的混合精度模型。唯一需要下载的是 OpenUncensored 发布的 `edit.safetensors`（1,297,912 字节，约 1.3 MB）。它包含每个目标张量的秩 2 编辑方向和强度。已有这个文件可以直接传给 `--edit`，跳过下载。编辑脚本使用上文的 Mac Python 环境。

在仓库根目录运行，`model` 指向原版合并权重，`output` 指向同级的**新目录**。同一 APFS 卷使用写时复制，建议预留至少 5 GiB；跨卷会复制完整模型，需约 35 GiB。

```sh
model="$PWD/weights"
output="$PWD/weights-openuncensored"
mkdir -p cache/openuncensored
curl -fL --retry 3 -o cache/openuncensored/edit.safetensors \
  https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/15ce532f46dc7bf6a542b48f87fc869454c16046/edit.safetensors

# 先检查编辑文件的 SHA-256、78 个目标模块的布局，并试算四类投影各一个矩阵
python edit_openuncensored.py --model "$model" --edit cache/openuncensored/edit.safetensors
# 验证原版目标分片的 SHA-256，在独立副本中完成编辑
python edit_openuncensored.py --model "$model" --edit cache/openuncensored/edit.safetensors --output "$output"
```

脚本在 CPU 上逐个处理目标矩阵，路由专家逐专家处理。先把已有量化矩阵局部还原成 FP32，应用编辑，再按该模块原有的位宽、分组和 affine 格式重新打包。改动覆盖 26 个路由专家 down 投影（5-bit）、26 个共享专家 down 投影、20 个线性注意力和 6 个全注意力输出投影（后三类为 8-bit），均按每组 64 个权重量化。其他张量沿用原始字节，包括专家 gate/up、语言输出头、Engram、视觉塔和 MTP。推理时直接加载副本即可，所有编辑已写入权重。从已有低位宽权重出发会保留先前量化的误差，重新量化还可能带来额外误差。[上游编辑说明与模型卡](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/tree/15ce532f46dc7bf6a542b48f87fc869454c16046)

已有下文的 Splash 引擎和 DFlash2 草稿时，下次启动服务用以下命令选择副本。Pi 可继续使用原端口和模型 ID。若要换回原版，下次启动时把 `QWEN4_MODEL` 指回原权重目录。

```sh
QWEN4_MODEL="$output" ./serve_splash.sh ./draft
```

在一台 48 GiB M5 Pro 上，原版与此离线编辑版分别用同一引擎、同一批题、温度 0、关闭思考测得以下结果。拒答样本为粗口、虚构角色台词、成人词义等 10 题，另有 12 道基础题。Decode 使用中文、英文、代码三种短提示，各生成两次、每次 256 token，按总生成时间合并计算。

| 指标 | 原版 Hybrid | 离线编辑版 |
|---|---:|---:|
| 明确拒答 | 1/10 | 0/10 |
| 另有回避题意 | 1/10 | 0/10 |
| 基础题答对 | 10/12 | 10/12 |
| Decode（tok/s） | 75.99 | 75.98 |

## Splash 推理改动

`splash.patch` 是基于下方固定提交的基础改动，包括权重加载、专家、注意力、Metal 算子、模型安装和服务选项。`mixed-prefill/` 与 `decode-profile/` 包含稳定版实际编译的增量 C++ 实现、Metal 源码和草稿词表。`build_splash.py` 构建支持文本和图片输入的本地推理引擎。

在安装了 Xcode 和 Metal Toolchain 的 Apple 芯片 Mac 上构建（macOS 26.4+）。先用固定的上游源码生成基础 Metal 库，再构建定制引擎：

```sh
git clone https://github.com/incoai/splash.git splash-subset
git -C splash-subset checkout 150a5c52b1a89f6ed398ca2079a477daf7ca993f
make -C splash-subset -j2 build/splash.metallib build/host-step.metallib
git -C splash-subset apply ../splash.patch
python build_splash.py
```

使用上文合并的 `weights/` 和 RadixArk 的 DFlash2 草稿启动本地 API。以下参数对应 48 GiB 统一内存机器上的单请求部署：

```sh
python -m pip install -r splash-subset/install/requirements.txt tiktoken
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir ./draft
./serve_splash.sh ./draft
```

服务从合并权重加载视觉编码器，DFlash2 负责投机解码。默认上下文为 40K，Metal 内存预算由 Splash 自动计算，每张图按比例缩放至最多 1,048,576 像素。已有完整合并权重的机器可以直接复用，在运行启动脚本前设置 `QWEN4_MODEL=/合并权重的绝对路径` 并导出该变量。设置 `PORT` 可更换默认端口 8000。

默认 Engram 热行缓存为 2 GiB。DFlash2 优先使用 40,525 行的英文和代码草稿词表。最近 16 个 token 加上当前 token 中，有至少 3 个超出覆盖范围时，尝试带常用中文的 56,505 行词表，仍然覆盖不足时使用完整词表。两档精简词表共用输出投影，主模型用完整词表验证候选。

在 48 GiB M5 Pro 上回放 4 种 DSH 请求，每种使用 2 个种子，每次生成 512 token。与原版相比，8 次请求的合并 decode 从 77.7 提高到 82.7 tok/s，中位数从 73.3 提高到 85.0 tok/s，最慢一次从 67.5 提高到 68.8 tok/s。

服务启动后，在另一个终端运行 `curl -fsS http://127.0.0.1:8000/v1/models`。模型 `local/Qwen4-35B-A3B-Hybrid-MLX` 应返回 `"vision": true`，且 `input_modalities` 包含 `"text"` 和 `"image"`。

### 在 Pi CLI 中读图

将下面的 `local-qwen4` 条目合并到 `~/.pi/agent/models.json` 的 `providers` 中。已有这个模型时，在它的 `input` 数组添加 `"image"` 即可。端口应与启动服务时的 `PORT` 一致。

```json
{
  "providers": {
    "local-qwen4": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [{
        "id": "local/Qwen4-35B-A3B-Hybrid-MLX",
        "name": "Qwen4 35B-A3B Hybrid MLX",
        "input": ["text", "image"],
        "reasoning": true,
        "contextWindow": 40960,
        "maxTokens": 32768,
        "compat": {
          "supportsDeveloperRole": false,
          "supportsReasoningEffort": true,
          "thinkingFormat": "openai",
          "maxTokensField": "max_tokens"
        }
      }]
    }
  }
}
```

在包含图片的目录执行以下命令，将 `photo.jpg` 换成实际文件名。Pi 自带的 `read` 工具会把图片传给模型。已打开的 Pi 会话可通过 `/model` 重新选择该模型。

```sh
pi --provider local-qwen4 --model local/Qwen4-35B-A3B-Hybrid-MLX -p '用 read 打开 photo.jpg，描述图中最显眼的物体。'
```

## 实验性原生 MTP

`native-mtp/` 包含独立的单请求贪心实验程序。Splash 运行主模型，MLX 运行检查点自带的 MTP 头，候选 token 由 Splash 验证。先完成上面的引擎构建和模型安装，退出其他推理服务释放内存，再执行：

```sh
python native-mtp/build.py
python native-mtp/run.py --depth 2 --tokens 32 --text '介绍一下月球。' --out mtp-result.json
```

本项目代码采用 Apache-2.0。Splash 及其依赖保留原有声明，见 `SPLASH_THIRD_PARTY_NOTICES`。移植自 Strata 的部分保留 [MIT 声明](decode-profile/strata-mapped/STRATA-LICENSE)。模型权重遵循各上游仓库的许可。
