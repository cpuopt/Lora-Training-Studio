# 数据集标注

选择训练项目，打开独立的 **打标** 标签页，输入服务器上的数据集绝对路径。
路径旁的「包含子目录」控制统计和打标范围。路径下方显示图片总数、已有标签的图片数和已有自然语言描述的图片数，统计依据图片旁的同名 TXT。展开「查看文件」可浏览图片及 TXT 内容。

## 设置

在「设置 → 图像标注 · 模型管理」依次安装独立环境、下载模型、校验模型。初版提供
`SmilingWolf/wd-eva02-large-tagger-v3`，固定模型和标签表版本。
安装时可选 CPU、GPU NVIDIA CUDA、GPU AMD / Intel DirectML（仅 Windows）。
三个环境分别位于 `.runtime/annotations/venv`（兼容原 CPU 环境）、`venv-cuda`、
`venv-directml`，不向训练 Python 安装包，也不互相覆盖。
安装复用主环境的 `python -m uv`；无主环境时使用 PATH 中的 `uv`。
uv 创建 Python 3.11 环境，通过项目 `.runtime/uv-cache` 与 `--link-mode hardlink`
安装固定版本依赖；跨文件系统时 uv 可回退复制。
CPU 使用 onnxruntime 1.22.1；CUDA 使用 onnxruntime-gpu[cuda,cudnn] 1.22.0，
包含 CUDA / cuDNN 运行依赖，使用显卡仍需系统驱动；DirectML 使用 onnxruntime-directml 1.22.0。
模型文件由三种环境共用，下载可重复点击续传。
停止操作会终止安装进程树；失败后可重新安装或下载。
安装成功才切换默认环境，失败保留此前默认值；已安装环境可通过「设为默认环境」切换。
安装完成只证明依赖及 Provider 列表可用。「校验并加载模型」会实际推理一次，
显示真正激活的 Provider 和回退原因。

打标页可选择已安装环境、开启 / 关闭 GPU、设置从 0 开始的 GPU 编号。
GPU 环境也支持 CPU 推理；CPU 环境不能开启 GPU。
参照 sorter，CUDA / DirectML 初始化或运行失败后会重试 CPU，结果和进度显示实际 Provider，
同时保留原因；任务以 warning 标识，不将 CPU 回退伪装成 GPU 成功。
DirectML 已禁用内存模式优化和并行执行；CUDA 使用独立环境内的预加载库，
不会通过导入训练环境的 PyTorch 补依赖。
Windows CUDA 工作进程会注册独立环境内 `nvidia/*/bin` 的 DLL 搜索目录并保留句柄，
同时仅在该进程中补充 PATH，确保 cuDNN 延迟加载卷积子库时能找到依赖。
这可避免主库已加载、但缺少子库搜索路径时出现 `Failed to initialize CUDNN Frontend` 后回退 CPU。

数据集路径和打标配置按训练项目独立保存。
配置包括 Booru / VLM 开关、递归、三项标签参数、CPU / GPU 环境及 GPU 编号，以及
Captioner 的连接、API Key、模型选择、缓存模型列表、上下文开关、提示词预设和两套用户提示词。
即使两个项目指向同一图片目录，它们仍分别保存配置。复制项目时也会复制已保存的路径和打标配置。
修改后自动保存，开始打标前会等待保存完成。服务重启后从磁盘恢复配置。

### 全局提供商

1. 在「设置 → 图像标注 · 全局提供商」选择 Antigravity (agy)、Codex，或新增 OpenAI 兼容连接。点击「保存并获取模型」。内置 CLI 可以重命名和停用。HTTP 连接可以添加多个，也可删除。修改全局基址时需重新填写 Key。
2. 在「打标 → VLM → 打标提供商」选择全局连接，确认视觉模型和可选的推理强度。「获取可用模型」会更新所有项目共享的模型列表。选择「项目独立连接」即可继续使用原有配置。
3. 选择提示词和输出格式后开始打标。每个项目保存自己的提供商 ID、模型、推理强度和提示词。运行中的批次沿用启动时的配置。若提供商被删除、停用或模型失效，新批次会提示重新选择，不会自动改发给其他服务。

CLI 以训练器服务账户运行。请在训练器所在机器先执行 `agy acp --login` 或 `codex login`。如未自动找到程序，可在启动服务前设置 `VPE_AGY_PATH` 或 `VPE_CODEX_PATH` 指向对应可执行文件的绝对路径。桥接脚本优先使用打标环境，再尝试训练主环境和系统 Python，建议 Python 3.11 以上。

agy 通过 ACP 协商图像能力，Codex 通过 App Server 筛选支持图像的模型。每张图独立启动只读或沙箱会话，禁止工具调用。并发数按 VLM 队列设置，请根据本机资源和服务限额调整。CLI 输出长度由模型控制。两种方式都会将处理后的图片及提示词交给所选服务，请确认数据集允许这样使用。

全局连接、缓存和 HTTP 密钥保存在服务器 `.runtime/annotations/providers.json`。密钥为明文，请限制该目录访问权限。接口仅返回是否已设置密钥。CLI 使用本机登录状态，无需填写 API Key。

### 项目独立连接

项目独立连接使用 OpenAI-compatible 视觉 Chat Completions API。API 基址示例：
Ollama `http://localhost:11434/v1`、LM Studio `http://localhost:1234/v1`；
也可填写云端 API 的 `/v1` 基址或完整 `/chat/completions` 地址。
点击「获取可用模型」从当前 API 的 `/models` 获取列表，再用下拉框选择支持图片输入的模型。
获取列表使用当前填写的连接和 Key，不会静默保存；API 列表可能包含文本模型。
可保存、新增、重命名和删除提示词预设，分别编辑系统和用户提示词。
「把 danbooru 标签作为上下文喂给 VLM」开启时，编辑、使用带 `{tags}` 的用户提示词；
关闭时，只显示和使用普通用户提示词，不注入本次标签。两套文本独立保存，切换不覆盖。
`{filename}` 可用于两种用户提示词。提示词不被训练用途模板覆盖。
已复制 sorter 的 8 个内置 VLM、4 个用户自定义、4 个 Smart Tag 训练用途预设。
Smart Tag 原始模板完整保留在带标签版本中；普通版本仅移除末尾 grounding 段。
Danbooru 输出进入标签通道；Hybrid JSON 的 description/tags 分别进入描述/标签通道，
格式错误计为失败；不会将 JSON 原文当作自然语言描述写入 TXT。
项目配置保存在服务器 `.runtime/annotations/projects/<项目哈希>.json`，API Key 不随 GET 响应回传。
旧目录配置（`.runtime/annotations/captioners/<目录哈希>.json`）及全局配置在项目首次使用时作为迁移初值，
项目配置保存后独立使用。旧自定义提示词会保留。
页面中 Key 留空保留原值，勾选清除后保存则删除。

## 直接打标

选择标签、VLM 或同时运行，点击「开始打标」。每个通道完成后直接更新图片旁同名 UTF-8 `.txt`，
已有文件原子覆盖，不跳过、不创建备份，也不需要编辑或确认导出。
每批最多 10000 张；默认不递归，扫描忽略链接，拒绝同 stem 图片（例如 `a.png` 和 `a.jpg`）竞争同一 TXT。
可调整普通标签阈值、角色阈值和标签数上限（0 为不限）。

TXT 固定两行，不自动添加行尾逗号：

```text
1girl, blue_eyes, smile
A girl with blue eyes smiles at the viewer.
```

第 1 行为逗号分隔标签，第 2 行为 VLM 描述，描述内部换行压成空格。
只有标签时第 2 行留空；只有描述时第 1 行留空。
单独运行一个通道，只替换对应行，保留另一行已有内容。
旧的单行标签或可识别单行自然语言会在下次更新时转换为两行。

仅运行 VLM 时读取现有 TXT 第 1 行作为标签；上下文开关关闭时不向 API 传入标签。
同时运行时，先为整批图片执行 Booru 并逐张写入第 1 行，全部完成后终止并等待 Tagger 进程退出，
释放该模型占用的显存，然后才开始 VLM 阶段。Booru 失败的图片不进入本批 VLM 队列。
VLM 从 TXT 重新读取标签，按上下文开关传入，结果写入第 2 行。
VLM 队列并发数可在打标页设置为 1–64，默认 1，并按项目自动保存。
队列采用持续补位：启动指定数量的任务，每个任务完成或失败后立即领取下一张，
剩余图片不足时运行数量自然减少。停止后取消在途 API 请求，不再领取新图片，已写入的结果保留。
进度分别显示 Tagger、卸载模型、VLM 阶段以及 VLM 当前运行数。
因此可以先单独 tag，再单独 VLM；中间即使重启服务也不依赖任务内存。
VLM Danbooru 预设更新标签行；Hybrid 预设同时更新两行。

推理失败不覆盖对应通道。标签已完成、VLM 随后失败时，保留已写标签和原描述，
处理记录显示部分完成；取消也不会撤销已完成的写入。
任务只在内存中保留最近 10 次的进度、路径和处理状态，不保留标注文本。
切换标签页后任务继续。回到同一项目的打标页可查看处理记录。服务重启后，已写入的 TXT 仍保留。

模型管理、标注彼此互斥，也与 UI 的训练、采样和环境修改互斥。
服务器访问权限沿用现有 UI 登录。

## 验证

在 `training-ui` 执行 `npm test`；前端执行 `npm --prefix frontend test` 和
`npm --prefix frontend run build`。
执行 `python tests/test_eva02_runtime.py` 可验证 GPU Provider 选择、初始化 / 推理失败回退及
DirectML 的 Session 配置；该套测试不需要 ONNX 库、权重或实际显卡。
自动化测试以模拟视觉 API、模拟模型响应验证数据流；真实模型权重下载、真实 API 质量
需要在设置中完成模型校验，并使用用户的视觉模型执行验证。

模型来源：[EVA02 模型](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3)，
环境说明：[uv 环境](https://docs.astral.sh/uv/pip/environments/)。
GPU 依赖与执行配置参照 [CUDA Provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
及 [DirectML Provider](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)。
