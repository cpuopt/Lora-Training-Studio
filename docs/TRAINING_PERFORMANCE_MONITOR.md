# Anima、MOSS Image 与 Krea 2 的训练性能监控

本文面向训练器、启动器和控制台维护者。既有指标和告警的设计背景见 [Krea 2 性能监控设计](KREA2_PERFORMANCE_MONITOR_DESIGN.md)。本次增加 Anima 全量训练、Anima 网络训练（包括继承这些循环的 TP/SP 入口）和 MOSS Image 网络训练。范围包括训练内预览。Anima 和 MOSS 的独立出图不创建性能记录。

## 启用与兼容

沿用现有 Python 环境和 Web UI 依赖，推荐 Node 24。正常启动会检查前端源码指纹并按需构建，详见 [前端启动说明](VUE_FRONTEND.md)。已启动的服务需要等当前训练结束后重启才能加载变更。不会向现有 Python 进程注入采集器。

在任务控制台选择「性能记录」，保存后启动训练。训练中设置锁定，可切换日志、性能和事件视图。旧任务保持关闭，仅查看任务不会新增配置。Anima 和 MOSS 在任务 config.toml 中使用以下可选表。

```toml
[performance_arguments]
perf_mode = "detail"
perf_start_step = 451
```

| 模式 | 主机与资源 | CUDA |
| --- | --- | --- |
| off 或省略 | 不建立本次性能历史，保留原有整机监控 | 不创建计时事件 |
| light | 每次同步更新记录墙钟、阶段、分辨率和显存 | 累计步为 10 的倍数时采集汇总 |
| detail | 与轻量相同 | 起始步前按轻量策略，达到阈值后每步尝试采集，含可用的逐块明细 |

起始步是 0 到 10 亿的整数，默认 0。Krea 2 继续从 krea2_arguments 读取同名字段。关闭只影响新运行，历史可继续回看。Anima 构建合并配置时移除监控表，MOSS 保持显式白名单，监控选项不进入训练器参数、模型或优化器状态。

## 代码边界和生命周期

1. [ConsolePanel](../training-ui/frontend/src/features/console/ConsolePanel.vue) 按架构选择配置表。[settings.js](../training-ui/lib/perf/settings.js) 校验并生成统一的模式、阈值、架构和交换设置。MOSS 的前后端共享校验在 [moss.js](../training-ui/shared/moss.js)。
2. [server.js](../training-ui/server.js) 在每次实际启动时创建 Run。Anima 通过子进程环境传递 K2_PERF_DIR、K2_PERF_MODE 和 K2_PERF_STEP，不把运行目录拼进 shell 命令。MOSS 使用既有多阶段 pipeline，仅向训练子进程传递本次环境，预检不会抢占 PID。Anima 的 close 或同步启动异常、MOSS 的 onDone 负责收尾，区分 completed、failed、stopped。
3. [训练适配器](../library/training_perf.py) 在主进程按需加载 [Recorder](../vendor/musubi-tuner/src/musubi_tuner/training/perf_recorder.py)。保留 Krea 现有模块路径，使用 runpy 直接加载标准库实现，不导入其他训练器依赖。[MOSS 桥接模块](../vendor/sd-scripts/library/training_perf.py) 按文件位置加载同一适配器，不扩展 sys.path。发布时须同时保留上述三个文件及相对目录。环境未开启或 RANK 非零时不启动写线程。
4. [monitor.js](../training-ui/lib/perf/monitor.js) 接收训练器 JSONL 和整机采样，按训练 PID 与 GPU UUID 关联数据，执行 [规则](../training-ui/lib/perf/rules.js)，通过 perf.delta 推送并写入 SQLite WAL。关闭浏览器后服务仍采样。多卡时资源按设备展示，训练阶段和分配器只代表 rank 0，无法据此判断所有 rank 的关键路径。

## 采集语义

| 位置 | 记录内容 |
| --- | --- |
| [Anima 全量](../anima_train.py) | 直接包围 DiT、损失、反传和优化。分辨率调度的替换批次在 prepare 内获取，以实际送入模型的张量为准 |
| [Anima 网络循环](../train_network.py) 与 [模型实现](../anima_train_network.py) | 保留普通、跳步与分辨率调度迭代器。模型侧标记前向，包含块准备及差分保留所需的附加推理，返回后进入损失 |
| [MOSS 网络循环](../vendor/sd-scripts/train_network.py) 与 [模型实现](../vendor/sd-scripts/moss_image_train_network.py) | 在 patchify 后、DiT 调用前采集形状，返回后进入目标和损失计算 |
| [Anima 预览](../library/anima_train_utils.py) 和 [MOSS 预览](../vendor/sd-scripts/library/moss_image_train_utils.py) | 实际执行时报告 preview、denoise 总步数和 progress、vae、write，避免把每步的空采样检查当成预览 |

恢复时先保存训练器解析出的 initial_step，再执行原有跳步或微批换算。监控步号等于恢复偏移加本次已完成的同步窗口数加一。恢复 450 后首步为 451。data_wait 在 next 前开始，跳过的批次不计入 micro。梯度累积直到 sync_gradients 为真才结束一次计时。skipped 标记优化器跳步，未知时为 null。前五步和首次出现的分辨率桶标记 cold。wallMs 排除更新后的预览、验证、保存，cadenceMs 包含两次完成之间的维护开销。融合优化器在反向钩子里执行的工作归入 backward。

bucket 按实际 latent 的宽高乘 Anima 的 8 或 MOSS 的 16 还原，textTokens 是嵌入序列维长度，可能包含填充。shape 按微批上报，step 保留最后一个微批的形状。只读取形状和字节元数据，不复制张量内容。

## 块交换与异步计时

[Anima 交换器](../library/custom_offloading_utils.py) 和 [MOSS 交换器](../vendor/sd-scripts/library/custom_offloading_utils.py) 在已有复制流中包围 H2D。后台任务携带提交时的事件列表标识，跨步完成的迟到复制可能被舍弃。普通交换记录 future.result 的主机等待，MOSS 环形缓冲还记录传输提交等待及常规非调试路径中消费流的 wait_fwd、wait_bwd。

- step.hostMs.submit_wait 是主机阶段内部的子区间。可选 hostBlocks 每项是阶段、块号、毫秒。普通交换没有独立 GPU wait_event 时，不能把主机等待换算成 GPU 停顿。
- gpu.measuredStep 关联原步，blocks 每项是名称、块号、毫秒、字节数。transferBytes 只累计已测 H2D。传输和计算可能重叠，各流耗时不可相加推算墙钟。
- 复用非阻塞 CUDA Event.query，不为监控调用 synchronize。最多四组待回收事件，每步约 384 个计时区间，主机块明细最多 384 项。高负载或进程退出时可能缺少末尾 GPU 样本，缺失不能解释为零耗时。

## 数据、排障与回归

任务下的 logs/perf/&lt;runId&gt;/trainer.jsonl 用于传输，performance.sqlite 保存历史。训练器队列上限 2048 条，传输文件约 64 MiB，服务端按事件序列化体积约 256 MiB 限制写入。排障时先看 gap、storageError 和 PID，再按 measuredStep 核对异步数据。只有资源记录时检查启动环境、rank、共享文件是否完整及训练是否通过预检。既有 /api/jobs/:name/perf/runs 和 /api/jobs/:name/perf/:runId/{events,series,export} 支持历史查询、降采样与 JSONL/CSV 导出，无需迁移旧记录。

仓库根目录可执行以下 CPU 回归。测试使用模拟子进程、临时目录和 CUDA 事件替身。跳过依赖已安装训练环境的真实解析器测试。

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
python -B -m unittest discover -s training-ui/tests -p 'test_*perf.py'
node --test --test-skip-pattern="real pinned parser" training-ui/tests/moss.test.js training-ui/tests/performance.test.js training-ui/tests/trainer-monitor.test.js
npm.cmd --prefix training-ui/frontend test -- src/features/console --maxWorkers=1
npm.cmd --prefix training-ui/frontend run typecheck
```

真实 GPU 吞吐开销、异步流时序、TP/SP 多卡、融合更新和 torch.compile 兼容性仍需空闲设备验证。后续验收应对同一配置分别运行关闭、轻量、详细三组，固定数据、种子与恢复点，比较暖机后同桶 P50/P95、显存峰值与输出步数。另查梯度累积、预览、保存、停止和恢复边界，以及切换任务后历史是否隔离。
