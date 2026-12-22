# LoRA Training Studio

本项目脱胎自 [gazingstars123/Anima-Standalone-Trainer](https://github.com/gazingstars123/Anima-Standalone-Trainer)。在上游 Anima 训练器的基础上，本项目扩展了适配器与底模支持，并加入了环境管理、训练任务队列和客户交付门户。

在 Windows 或 Linux 上用浏览器管理图像模型训练。训练师在 Training Studio 中选择底模、整理图片与标注、配置适配器，然后按提示词对比不同轮次的样例。选定要交付的权重后，可以给客户生成只读链接。GPU 训练和文件读写都在运行服务的主机上完成。

![样例分栏预览，左侧按提示词分组，右侧切换第 12 和第 16 轮](docs/screenshots/samples.png)

*在「分栏预览」中，点右侧的 E12 或 E16 即可切换同一提示词下的样例。本文截图来自演示任务，图片取自仓内示例素材，轮次仅用于演示。*

[首次运行](#第一次运行) · [批量打标](#数据集批量打标) · [底模与适配器](#各底模如何训练-lora) · [显存保护](#krea-2-显存保护) · [性能分析](#训练性能分析) · [样例对比](#样例评分与多图对比) · [客户交付](#从训练产出到客户交付)

## 第一次运行

准备 Git、Node.js（推荐 24）和可运行 venv、pip 的 Python 3.10–3.13。首次安装需要联网，安装器会通过 uv 定位或下载 Python 3.12。训练主机还需要与所选 PyTorch CUDA 构建兼容的 NVIDIA 驱动，以及对应底模的权重。

```sh
git clone https://github.com/cpuopt/Lora-Training-Studio.git
cd Lora-Training-Studio
```

**Windows · PowerShell**

```powershell
.\setup_env.bat
.\start_ui.bat
```

**Linux**

```bash
bash setup_env.sh
bash start_ui.sh
```

1. 打开启动器打印的地址。训练端首选端口为 `3000`，首页会进入 `/ui/`。首次访问时设置本次服务进程的密码，重启服务后需重新设置。
2. 在 **全局设置 → 环境管理** 安装所需的模型环境并运行检测。随后在全局设置填写底模、文本编码器和 VAE 的路径并保存。模型权重需单独准备。
3. 点击 **新建**，选择 Anima、Krea 2 或 MOSS-Image 并命名任务。在 **数据集** 中绑定服务器目录或导入图片与同名说明文件。在 **网络** 中选择适配器，在 **训练** 中设置学习率、轮次和保存间隔。
4. 在 **提示词与生成** 中设置固定提示词、种子和采样间隔，保存并开始训练。用 **控制台** 看进度，在 **样例** 中比较轮次，再到 **训练产出** 检查对应权重。

![Krea 2 训练页，时间线展示学习率预热、余弦衰减与每轮保存计划](docs/screenshots/training.png)

*开训前可在训练时间线上检查学习率和保存计划。点击曲线、预热区、保存刻度或终点名称，可直接跳到对应参数。图中的 100 步预热和余弦衰减是演示配置。*

## 数据集批量打标

在打标页可以单独运行标签模型或视觉语言模型（VLM），也可以同时运行两者。VLM 队列默认每次处理 1 张图片，并发数可设为 1–64，按项目自动保存。使用外部服务时，图片和提示词会发送给所选服务。

**开始前请备份已有标注。** 每个通道完成后会直接更新图片旁的同名 `.txt` 文件，覆盖已有内容，不自动备份。建议先用少量图片检查输出格式，再处理整个目录。[打标配置与写入规则](training-ui/ANNOTATIONS.md)

## 架构总览

```mermaid
flowchart TD
    UI["训练师 · Vue 3 / Pinia"] --> API["Express · 任务、队列与进程"]
    API --> ENV["环境管理器 · uv 与依赖锁"]
    API --> JOB["任务目录 · 配置、数据集引用、提示词"]
    JOB --> N["Anima / Lumina · 仓内训练脚本"]
    JOB --> K["Krea 2 · Musubi Tuner"]
    JOB --> M["MOSS-Image · sd-scripts"]
    ENV -.提供解释器.-> N
    ENV -.提供解释器.-> K
    ENV -.提供解释器.-> M
    N --> OUT["任务产出 · 权重、样例与日志"]
    K --> OUT
    M --> OUT
    OUT --> REVIEW["训练师 · 对比样例、选择权重"]
    REVIEW --> PORTAL["客户交付 · 每个链接的素材与权限"]
    PORTAL --> CLIENT["客户 · 预览与授权下载"]
```

Express 根据任务架构选择解释器和启动脚本，训练日志、队列状态与硬件指标通过 WebSocket 返回界面。TensorBoard 通过训练端的同源代理展示。架构注册表列出了各底模的脚本、权重字段和默认参数。[架构注册表](training-ui/architectures.json) · [服务入口](training-ui/server.js) · [前端开发指南](docs/VUE_FRONTEND.md)

### 环境管理

首次运行 `setup_env` 会构建 Web UI 并准备含 uv 的轻量控制环境；此时即可打开训练端。模型依赖按需安装，同一台主机可同时保留以下三套训练环境。

| 环境 | 用途 | 依赖与 CUDA 配置 |
| --- | --- | --- |
| `main` | 安装、检查和切换模型环境 | Python 3.12、uv 0.12.18 |
| `anima-lumina` | 两种原生训练脚本共用解释器 | PyTorch 2.7.0、Accelerate 1.6、Transformers 4.54、Diffusers 0.32，cu128 |
| `krea2` | 运行仓内固定版本的 Musubi Tuner | Accelerate 1.15、Diffusers 0.40；有 cu124、cu128、cu130、cu132 锁文件 |
| `moss` | 运行仓内固定版本的 sd-scripts | PyTorch 2.7.1、Transformers 5.17、Diffusers 0.40，cu128 |

托管安装会在 `.runtime/environments/<环境>/<代次>/` 新建环境，复用 uv 下载缓存。检测通过后，管理器把解释器所在环境的路径写入 `training-ui/global_config.toml`。回退时可从 `.runtime/environment-state.json` 找回上一代路径，切回后重新检测。命令行也可用 `scripts/setup/` 下的 `setup_anima_lumina`、`setup_krea2`、`setup_moss`（`.bat` 或 `.sh`）入口。[依赖锁文件](requirements/) · [安装、诊断与回退](docs/environment-management.md)

### 各底模如何训练 LoRA

| 底模与权重组件 | 训练实现 | 适配器与适用范围 |
| --- | --- | --- |
| **Anima** · DiT、Qwen3、Qwen-Image VAE | [anima_train_network.py](anima_train_network.py) 复用仓内训练循环，加载 `networks.lora_anima`、`networks.loha` 或 `networks.lokr` | LoRA、LoHa、LoKr；普通 Linear 层在单卡上可启用 DoRA 或 DoKr。LoHa/LoKr 不支持 TP/SP，内置独立出图脚本也不支持这两类权重。另有全量微调入口。 |
| **Lumina** · DiT、Gemma 2、Lumina VAE | [lumina_train_network.py](lumina_train_network.py) 与 Anima 共用 Python 环境，加载 [lora_lumina](networks/lora_lumina.py) | LoRA。当前 Web UI 不提供 Lumina 新建入口，请使用训练脚本。独立生成使用 [lumina_gen.py](lumina_gen.py)。 |
| **Krea 2** · RAW、Qwen3-VL-4B、Qwen-Image VAE | [Krea 后端](training-ui/lib/krea2-backend.js) 调用仓内 Musubi Tuner 0.3.6，先缓存图像潜变量和文本编码，再训练 | 单卡 DiT LoRA / LoKR，使用 `musubi_tuner.networks.lora_krea2` 或 `musubi_tuner.networks.lokr`。训练使用 RAW，训练预览和独立生成均可选 RAW 或 Turbo。 |
| **MOSS-Image** · Base 或 SFT、Qwen3.5-9B、FLUX.2 VAE | [MOSS 后端](training-ui/lib/moss-backend.js) 调用仓内 sd-scripts 0.12.2；适配器由该后端的 `networks.lora_generic`、`networks.loha`、`networks.lokr` 实现 | 单张支持 BF16 的 NVIDIA GPU，训练 DiT、冻结文本编码器。三类适配器都接入训练内采样、恢复和独立生成。 |

Krea 2 和 MOSS 使用仓库固定的上游源码及本地补丁。准备模型时按各自指南选择单文件或分片，并核对已有验证范围。[Krea 2 模型下载](docs/KREA2_MODEL_DOWNLOAD.md) · [Krea 2 功能与验证](docs/KREA2.md) · [MOSS 配置](docs/MOSS_IMAGE.md) · [MOSS 验证记录](docs/MOSS_IMAGE_VALIDATION.md)

### Krea 2 训练与调优

| 入口 | 用法 |
| --- | --- |
| **网络 → LoRA 训练层** | 通过预设选择全层或仅注意力等范围，也可按类型或层名调整训练开关、Rank 和 Alpha。续训时，训练层和 Rank 要与来源一致。 |
| **训练** | Dynamic Scaled FP8 和 DiT ConvRot INT8 只能选一种。使用 LoRA 并启用 ConvRot INT8 后，可试用「ConvRot LoRA 融合（实验）」。 |
| **提示词与生成 → 训练采样底模** | 默认用 RAW 预览。选择 Turbo 后，单独设置采样步数（默认 8）。Turbo 固定 CFG 为 1，忽略提示词卡片中的步数、CFG 和负面提示词。采样结束后自动切回 RAW 训练。 |

#### Krea 2 显存保护

在 **训练 → 显存保护** 中，Windows VRAM Guard 可限制 PyTorch 使用的显存。选「自动」时，系统取显存上限和启动时可用显存扣除最低预留后的较小值。选「自定义」时，直接使用设定的显存上限。

**「OOM 时自动增加 Blocks to Swap」默认关闭。** 如果你为提速调低了交换层数，可以开启它。训练步骤捕获 CUDA 显存不足异常时，训练器将交换层数加 1，清除当前梯度累积窗口内的梯度，恢复随机状态并从窗口起点重算。启用 Torch Compile 时可能触发重新编译。

新建 Krea 2 任务的 [默认交换层数](training-ui/shared/krea2.js) 已是上限 26。达到上限后再遇到 OOM，训练会报错退出。此时可先降低批大小或训练分辨率。[重算与上限测试](tests/test_krea2_auto_block_swap.py)

#### Krea 2 如何选择续训方式

在 **网络 → 权重初始化与断点续训** 中，根据是否要保留训练进度和优化器状态选择。

| 目标 | 选择 | 训练进度与状态 |
| --- | --- | --- |
| 用已有权重开始新任务 | Network Weights | 加载适配器权重，轮次和步数从零开始。 |
| 从中断处继续 | 完整续训 | 需要对应的 `*-state` 目录，恢复进度、权重、优化器、学习率调度器和随机状态。 |
| 保留进度，换一套优化参数 | 仅权重续训 | 沿用轮次和步数，按当前配置重新初始化优化器和学习率调度器。没有完整状态时也可选。 |

续训时先清空 **Network Weights**。要从较早轮次试验新参数，关闭「自动选择最近的续训来源」，在检查点分支树中选择起点，填写新的「续训分支名」。后续权重会以新名称保存。下次保留该分支名并开启自动选择，即可只恢复这个分支的进度。

### 一个训练项目保存什么

Training Studio 用**任务（job）**组织一次训练配置及其产出。同一主机上的任务共享环境和底模路径，可以引用同一份图片，但分别保存训练参数、提示词和输出。排队启动多个任务时，可在侧栏查看训练队列。

| 范围 | 保存位置 | 用途 |
| --- | --- | --- |
| 主机设置 | `training-ui/global_config.toml` | 环境和模型路径，可供多个任务复用 |
| 任务输入 | `training-ui/jobs/<任务名>/` 下的 `config.toml`、`dataset.toml`、`sample_prompts.txt` | 定义底模架构、网络和优化参数、数据子集，以及评估用提示词 |
| 图片与标注 | 导入文件存入 `training-ui/datasets/`；直接绑定的目录保留在原位置 | 子集配置引用图片目录，可导入文件夹、ZIP 或 7z。Krea 2 和 MOSS 的每张图片都需要同名 caption 文件，允许空文件 |
| 训练输出 | 任务内的 `output/`、`output/sample/`、`samples/` | 分别保存模型权重、训练中采样、独立生成图片。启用状态保存后，可用 `*-state` 目录恢复优化器和训练进度 |

若要逐轮选模，将保存间隔设为每个 epoch，并检查旧权重保留数量。若要在训练中断后恢复优化器状态，请提前启用状态保存。下载大型权重前，以控制台的保存完成日志为准。[数据集导入与访问](training-ui/DATASETS.md) · [训练产出与文件预览](training-ui/ARTIFACTS.md)

### 训练性能分析

Anima（包括全量、网络训练及 TP/SP 入口）、MOSS-Image 和 Krea 2 都支持性能记录。开训前在 **控制台 → 性能记录** 选择模式并保存，下次启动训练时生效。训练期间设置锁定。

| 模式 | 何时使用 |
| --- | --- |
| 关闭（默认） | 只看整机资源和日志。已有性能历史仍可查看。 |
| 轻量 | 日常比较训练速度。记录阶段、分辨率和显存，每 10 个累计步采集一次 GPU 耗时汇总。 |
| 详细 | 排查慢步。设置「起始累计步」，此前按轻量模式记录，从该步起逐步采集 GPU 耗时。逐块明细取决于交换方式。 |

![控制台左侧的性能记录与设备指标，右侧的训练日志、性能分析和事件入口](docs/screenshots/console.png)

*图中左侧是截图时的主机读数，右侧是模拟日志。选择「详细」后，还需点击右上角「保存」。*

在 **性能分析** 中选择历史记录，比较相同分辨率桶的步耗时。P50 反映典型速度，P95 有助于发现偶发慢步。可导出 CSV。多卡训练时，设备资源分卡显示，训练阶段和分配器数据只代表主进程。[采集范围与指标说明](docs/TRAINING_PERFORMANCE_MONITOR.md)

### 样例评分与多图对比

1. 在 **样例** 中按提示词分组，单击缩略图后按 `1`–`5` 评分，按 `0` 清除评分。用「≥3★」或「未评分」筛选待复查的图片。
2. 右键单张图片，选择 **对比（同组轮次）**。也可以先选中多张，再点 **多图对比**。
3. 滚轮缩放、拖动平移时，各图同步移动。双击重置视角，按 `Esc` 退出。记下选中的轮次，再到 **训练产出** 核对对应权重。

![多图对比，同一提示词下的 E12 和 E16 样例并排显示](docs/screenshots/compare.png)

### 从训练产出到客户交付

**训练产出**面向训练师，可按任务检查已保存的 checkpoint、Safetensors 元数据和样例。**客户交付**为同一任务建立面向不同客户的只读页面，每条链接单独控制展示内容和下载权限。

1. 在任务的 **客户交付** 页创建客户记录，填写标题和说明。从任务样例中挑图或上传精选图，按组和轮次组织，供客户先看效果。
2. 确定交付版本后，按客户开启参数查看、数据集下载或 LoRA 下载权限。开放 LoRA 下载时还要勾选具体权重文件，可以只交付选中的轮次。
3. 启动门户服务，复制该客户的 `/p/<token>` 链接。门户首选端口为 `3100`，分享时以界面显示的实际端口和客户可访问的主机地址为准。关闭客户记录即可使该链接失效。

训练端密码用于操作工作台；客户通过专属链接访问独立的门户服务。门户配置和精选素材保存在 `training-ui/client-portal-data/`，授权权重仍从任务输出读取。备份已交付项目时应同时保留门户数据、任务输出，以及仍开放下载的数据集。[交付配置与权限](training-ui/lib/client-portal-store.js) · [只读门户服务](training-ui/client-portal-server.js)

## 项目来源

本仓库保留了原始 Anima 训练器的提交历史，包括上游提交 [`8cc2c08`](https://github.com/gazingstars123/Anima-Standalone-Trainer/commit/8cc2c08ad8e8ba8e3b9a8c99ab64872dc200a4ae)。原生训练代码也沿用了 [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) 的实现。

Krea 2 使用 Musubi Tuner，MOSS-Image 使用独立引入的 sd-scripts。两个后端的固定提交、本地补丁和许可说明分别记录在版本清单中。[Musubi 版本清单](vendor/MUSUBI_VERSION.json) · [sd-scripts 版本清单](vendor/SD_SCRIPTS_VERSION.json) · [项目许可证](LICENSE.md)
