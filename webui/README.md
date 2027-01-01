# MossInfer WebUI

中文图像工作台。Flask 启动一个 `moss-server`，通过 [JSON-lines 协议 v2](../docs/server-protocol.md) 管理模型和任务队列。浏览器不需要安装插件，ComfyUI 也不必运行。WebUI 独立于引擎的 CMake 构建。

## 启动

需要 Python 3.10+、可运行的 [CUDA 版 moss-server](../README.md#build-from-source) 和一个 MOSS-Image 模型目录（bundle）。请在仓库根目录执行，示例路径换成自己的实际路径：

```sh
python3 -m venv "$HOME/.venvs/moss-webui"
source "$HOME/.venvs/moss-webui/bin/activate"
python -m pip install -r webui/requirements.txt

MOSS_SERVER="$PWD/build/linux-cuda13/moss-server" \
MOSS_MODEL_DIR=/path/to/MOSS-Image-Base \
MOSS_COMFYUI_MODELS=/path/to/ComfyUI/models \
./webui/start.sh
```

打开 <http://127.0.0.1:7860/>。有完整 bundle 时可以省略 `MOSS_COMFYUI_MODELS`。只有单文件权重时，仍需提供 bundle 的 `tokenizer/` 和模型配置；在界面分别选择 DiT、文本编码器和 VAE，无需复制权重。模型库里已经有 bundle 时，扫描可自动找到它。

也可直接运行 Python（Windows 使用虚拟环境的 `Scripts\python.exe` 与 `moss-server.exe`）：

```sh
python -B -m webui --server /path/to/moss-server --data-dir "$HOME/moss-webui/data" \
  --model-dir /path/to/MOSS-Image-Base --comfyui-models /path/to/ComfyUI/models
```

`start.sh` 从仓库根目录解析相对路径，可在末尾追加 Python 参数。`python -B -m webui --help` 列出所有选项。

| 启动脚本环境变量 | 用途或默认值 |
|---|---|
| `MOSS_PYTHON`、`MOSS_SERVER` | 默认 `python3`；引擎优先 `build/moss-server`，其次在 `PATH` 中查找。使用预设构建时显式指定对应的可执行文件。 |
| `MOSS_MODEL_DIR` | bundle 目录，对应 `--model-dir` |
| `MOSS_COMFYUI_MODELS` | ComfyUI 安装根目录或模型库。可追加多个 `--comfyui-models` 合并模型库。 |
| `MOSS_CONFIG` | 可选的 `models.json` 路径，对应 `--config` |
| `MOSS_DATA_DIR` | 图片、缓存和任务文件，默认 `$HOME/moss-webui/data` |
| `MOSS_WEBUI_HOST`、`MOSS_WEBUI_PORT` | 默认 `127.0.0.1`、`7860` |
| `MOSS_WEBUI_ALLOWLIST` | 允许的客户端 IP 或 CIDR，逗号分隔；默认仅本机回环地址 |
| `MOSS_IDLE_UNLOAD_SECONDS` | 队列连续空闲多少秒后卸载模型，默认 `3600`，`0` 关闭自动卸载 |

局域网访问时设置 `MOSS_WEBUI_HOST=0.0.0.0` 和 `MOSS_WEBUI_ALLOWLIST`，或传入 `--host 0.0.0.0 --allow-ip <客户端IP>`。非回环监听必须指定白名单。工作台按实际连接来源 IP 检查访问权限；允许的设备共享引擎、队列和图片历史。

## 模型库与刷新

首次启动会递归查找 `.safetensors`、`.sft` 和 `.gguf`，支持自定义子目录和符号链接，跳过 `.git` 和 `Archive`。识别在后台进行，按文件内容判断组件，匹配成功后自动出现在相应菜单。后续使用 `cache/comfyui.sqlite3` 复用识别结果；文件标识、大小、时间戳、引擎版本、构建类型或识别规则变化时重新检查。

也可用 `MOSS_CONFIG` 手动登记模型，或补充扫描结果。把 JSON 保存在代码目录外，相对路径以配置文件所在目录为准。单独用配置启动时至少登记一个 `model`，其余键按需填写：

```json
{
  "model": {"MOSS-Image Base": "/models/MOSS-Image-Base"},
  "dit_file": {"Base INT4": "/models/unet/base-int4.safetensors"},
  "text_encoder_file": {"Qwen3.5 2B": "/models/text_encoders/qwen3.5-2b-int8.safetensors"},
  "mini_encoder_projection": {"2B 投影": "/models/moss_encoder_adapters/2b-linear.safetensors"},
  "vae_file": {"FLUX.2 VAE": "/models/vae/flux2vae.safetensors"},
  "snapref_adapter": {"SnapRef v4": "/models/snapref_moss/snapref_moss_v4_fp8.safetensors"},
  "lora": {"风格": "/models/loras/style.safetensors"}
}
```

配置了模型库或 JSON 后，文件复制完成即可点顶栏 **刷新 UNet 列表** 或「LoRA → 刷新 LoRA 列表」。每次重新扫描模型库，重读配置中对应的 `dit_file` 或 `lora`，只更新这一类选项。所有打开的页面同步更新。有效选择、提示词、其他组件和 LoRA 顺序、强度会保留。找不到的选择会标为不可用；恢复文件后刷新、显式重选或移除才能生成。工作台运行期间，同名文件不会接管旧选择。更新其他类别后重启工作台。

## 生成与历史

1. 在顶栏选择模型、UNet / DiT 权重和质量档（如 INT4 ConvRot 用 `turbo`，INT8 ConvRot 用 `high`）。在「模型组件和设备」选择文本编码器、VAE 和 GPU。Mini Encoder 需要匹配的学生编码器和投影。
2. 选择「文生图」或「参考图生成」，输入提示词并调整尺寸、步数、种子和采样参数。点「生成」或按 `Ctrl+Enter`（macOS 用 `⌘+Enter`）。打开「任务队列」可切换或取消任务。按提交顺序逐个执行，预览在桌面右侧、手机下方。
3. 「参考图生成」按顺序接收最多四张 PNG/JPEG。SnapRef 4.1 需要引擎支持 `snapref_mix`。「角色与风格 · 同图」让每张图提供两种信息；「Mix · 逐图指定用途」可分别指定角色、风格或两者。各分支强度为 0–2，分别乘以总强度，0 跳过该分支。两张以上角色图可启用多角色。可叠加普通 LoRA，使用编辑 LoRA 时关闭 SnapRef。
4. 可选的提前结束 CFG、First-Block Cache 和 [Pascal INT8 注意力](../docs/sm60.md#pascal-int8-attention) 会改变计算结果。在「高级采样、缓存和预览」勾选 First-Block Cache 后，可设置**完整重跑间隔（步）**（需要支持 `step_cache_full_interval` 的 `moss-server`）。默认 `0` 仅按阈值判断；`1` 每步完整计算；例如填 `3`，第 1、4、7… 步强制跑完所有 DiT 块并刷新缓存，其余步仍按阈值判断。详见[加速器说明](../docs/c-api.md#accelerators)。
5. 浏览器保存草稿，图片保存在服务端 `input/` 和 `output/`。在「图片历史」中查看、放大、用作参考图或收藏到 `favo/`。「PNG 信息」可以读取生成参数并填回提示词。默认成图包含提示词和参数，可在生成前关闭写入。重启会清空当前队列，保留图片与磁盘缓存。

### Pascal 注意力

在「模型组件和设备 → 注意力」中，Pascal 默认使用 `exact`。计算能力 6.1 或 6.2 的显卡在 `high`、`turbo` 档可选服务器支持的模式：

- **Pascal INT8 · 全程**（`q8_dp4a`）：每次去噪都用 DP4A 注意力。
- **Pascal INT8 · 精度优先**（`q8_dp4a_guarded`）：高噪声和参考图预填用 `exact`，低噪声时才用 DP4A，切换时刷新 First-Block Cache。通常比全程 INT8 慢，部分调度可能全程使用 `exact`。

两种模式都可能改变画面。要复现默认结果，请选 `exact`。旧版服务器未提供的选项不会出现在菜单里。

## 查看缓存与卸载

打开 **模型缓存**（`/#model-cache`）查看当前引擎保留的各组件内存、显存、合计和 GPU，DiT 还显示驻留块数和其余块的读取来源。顶栏是下一次提交的选择，单独修改菜单不会加载权重。这里统计实际保留的权重与副本，包括辅助权重和投影；不包括临时工作区、流式缓冲、提示词与参考图缓存、CUDA 上下文和系统占用。

空闲时读取当前状态，生成时展示所标阶段开始时的快照。阶段切换、完成、取消、卸载和重连后自动更新。点「刷新状态」不会中断任务或延长空闲计时。队列空闲时可点「卸载模型」释放引擎占用的内存和显存；下次生成自动重新加载。自动卸载由工作台计时，关闭页面后仍生效。

### HTTP 接口

POST 请求需携带 `X-Moss-WebUI: 1`。浏览器使用 `/api/events?assets=1` 接收队列、内存状态和模型选项变动。

| 请求 | 结果 |
|---|---|
| `GET /api/model-cache` | `state`、`phase`、`model`、`device`、`device_index` 和 `models`。每项含名称、组件类别、`host_bytes`、`vram_bytes`。`[]` 表示无权重，`null` 表示暂时无快照。旧引擎不支持 `model_cache` 时返回 501。 |
| `POST /api/unets/refresh`、`POST /api/loras/refresh` | 返回 `unets` 或 `loras` 名称列表和 `errors` 文件读取失败数。启动扫描或其他刷新进行中返回 409；目录、配置或引擎不可用时返回 503 并保留旧列表。 |
| `POST /api/release` | `unloaded` 表示是否卸载了模型，队列忙时返回 409。 |

## 测试

从仓库根目录运行，无需模型或 GPU：

```sh
python -B -m unittest -v webui.test_memory webui.test_assets webui.test_step_cache
node --check webui/static/studio.js
```
