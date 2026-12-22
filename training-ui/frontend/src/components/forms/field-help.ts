import type { HelpScope } from './help-context'

export interface FieldImpact { vram: string; speed: string }
export interface FieldExplanation { title: string; meaning: string; effect: string; impact?: FieldImpact; notes: string[] }
type Entry = [title: string, meaning: string, effect: string, ...notes: string[]]
// Descriptions follow this repository's trainer implementations and UI validators,
// not generic guarantees about every PyTorch version or third-party backend.
const training: Record<string, Entry> = {
  network_train_unet_only: ['仅训练图像主干 Adapter', '限制适配器只作用于图像去噪主干。', '开启时禁用文本编码器学习率输入，并隐藏对应学习率曲线；关闭后恢复已有数值。', '在 Anima 中实际对应 DiT，UNet 是历史命名。', '不等于训练所有底模权重；开启文本输出缓存时不应同时训练文本编码器。'],
  learning_rate: ['学习率', '每次优化器更新的基础步幅。', '调节模型学习新概念的速度；过大可能不稳定，过小可能学不充分。', '与 Batch Size、梯度累积及训练步数共同影响训练；自适应优化器的学习率语义需按其实现理解。'],
  text_encoder_lr: ['文本编码器学习率', '为实际参与训练的文本编码器参数指定学习率。', '与图像主干学习率分开控制文本侧的更新。', '仅训练 DiT 或缓存文本输出、冻结文本编码器时，不会因此让文本编码器自动参与训练。'],
  optimizer_type: ['优化器', '根据梯度更新可训练参数的算法。', '影响显存占用、收敛方式及可接受的附加参数。', '8bit / Paged 实现需要对应依赖；不同优化器的 optimizer_args 不可直接混用。'],
  lr_scheduler: ['学习率调度器', '控制学习率随训练进度的变化曲线。', '例如 cosine 后期降低学习率，constant 保持基础水平。', '不能替代 weight_decay；ScheduleFree 优化器应使用与其实现相容的调度配置，不宜盲目叠加衰减。'],
  lr_warmup_unit: ['学习率预热单位', '选择 Steps（更新步）或 Epochs（轮）设置预热时长。', '旧配置默认 Steps；切换时保留两种单位各自的值。', 'Anima 的 Epochs 模式按每轮更新步数换算，计入梯度累积和多卡数量；与训练总时长的单位独立。'],
  lr_warmup_epochs: ['学习率预热轮数', '在指定轮数对应的更新步内，将学习率从 0 线性增加到基础学习率。', '每个更新步递增，到达预热终点后继续所选调度器；支持小数，0 表示无预热。', 'Constant 自动启用预热；ScheduleFree 不支持此模式。预热超过训练总长度时，训练结束前不会达到基础学习率。'],
  lr_warmup_steps: ['学习率预热步数', '在训练开始的一段更新步内逐渐升高学习率。', '减少起步时过大的参数更新；0 表示无预热。', '是否生效取决于所选调度器；单位为优化器更新步，不是图片数。'],
  lr_scheduler_num_cycles: ['调度周期数', '控制周期调度器在整个训练中的循环或半波次数。', '对 cosine_with_restarts 为余弦衰减总周期数（设为 N 会经历 N 段衰减、中途单步硬跳回峰值 N−1 次，1 表示 0 次重启）；对 cosine_with_min_lr 按半个余弦波计（1 为单次降至下限，大于 1 会在峰值与下限间平滑往复波动，奇偶决定终点在下限或峰值）。', '只对读取此参数的调度器有效，不是额外增加训练轮数。'],
  lr_scheduler_min_lr_ratio: ['最低学习率比例', '最低学习率与基础学习率的比值。', '为支持最低学习率的调度器设置衰减下限。', '0 表示允许降至零；仅对支持该参数的调度器生效。'],
  weight_decay: ['权重衰减', '优化器对可训练权重施加的收缩约束。', '限制权重增长，提供正则化；不是学习率衰减。', '可与 cosine 同用。AdamW 的每步收缩量与当前学习率有关；关闭应明确设置为 0，留空可能恢复优化器默认值。'],
  decouple: ['解耦权重衰减', '控制支持此选项的优化器如何应用 weight decay。', '将权重衰减与梯度自适应处理分开。', '仅用于支持 decouple 的优化器；不能作为通用参数传给所有优化器。'],
  optimizer_args: ['优化器附加参数', '由 key=value 字符串组成的 JSON 数组。', '向所选优化器传递 weight_decay、betas 等细节。', '示例：["weight_decay=0.01"]。参数名称、类型和取值必须由当前优化器支持；切换后清理不兼容参数。'],
  seed: ['随机种子', '初始化随机数生成器的数值。', '便于在相同环境下比较配置，0 也是有效种子。', '多进程、不同算子或软件版本仍可能产生差异，不保证逐位复现。'],
  duration_unit: ['训练时长单位', '选择按 Epochs（轮）还是 Steps（更新步）控制训练。', '切换训练终点以及保存、采样间隔所使用的单位。', '界面会清理另一单位的相关字段；改变数据量、batch 或累积步数会改变每轮更新次数。'],
  max_train_epochs: ['最大训练轮数', '遍历数据集的最大轮数。', '结合数据量、重复次数和采样比例决定训练量。', '本界面与 Steps 模式择一；启用渐进分辨率时，阶段边界最终按总更新步计算。'],
  max_train_steps: ['最大更新步数', '优化器完成参数更新的最大次数。', '直接限制训练长度；并非每读入一张图片就增加一步。', '梯度累积会合并多个小批次才更新一次；本界面与 Epochs 模式择一。'],
  save_every_n_epochs: ['按轮保存间隔', '每经过指定轮数保存一次模型权重。', '保留中间检查点，便于比较或回退。', '普通模型权重不等于完整 Resume 状态；频繁保存会增加磁盘占用。'],
  save_every_n_steps: ['按步保存间隔', '每完成指定优化器更新步数保存一次权重。', '在 Steps 模式下控制检查点密度。', '不是微批次间隔；完整断点恢复还需要另行保存训练状态。'],
  output_name: ['输出名称', '模型和训练输出文件的名称前缀。', '区分不同实验的产物。', '不要填写路径分隔符或系统不允许的文件名字符；输出目录由任务另行管理。'],
  save_model_as: ['模型保存格式', '训练权重的序列化文件格式。', '选择下游工具可读取的文件类型。', '保存格式不改变训练算法；不同模型及加载器对 ckpt 支持不同。'],
  mixed_precision: ['混合精度', '前向与反向计算使用的精度模式。', 'BF16 / FP16 通常可节省显存并加速计算。', '需要硬件及算子支持；Krea 2 与 MOSS 当前界面限定 BF16。保存精度是另一项设置。'],
  save_precision: ['权重保存精度', '写入检查点的浮点数精度。', '影响输出体积与保存时的量化舍入，不直接改变训练计算精度。', '恢复完整 optimizer 状态与仅加载低精度权重不同；必须由下游加载器支持。'],
  max_data_loader_n_workers: ['数据加载进程数', '用于读取、预处理训练样本的 worker 数量。', '可减少等待数据的时间，但会增加 CPU 和内存负担。', '0 表示在主进程加载，此时不能启用 Persistent DataLoader Workers。'],
  persistent_data_loader_workers: ['持久数据加载进程', '跨训练轮保留 DataLoader worker。', '减少每轮重新创建进程的开销，同时持续占用内存。', '必须 DataLoader Workers > 0。'],
  gradient_accumulation_steps: ['梯度累积步数', '累积多个微批次的梯度后再更新参数。', '在较低单批显存下提高有效批量；单卡有效批量约为 batch × 累积步数。', '不等同于提高单次 batch；同样 Epochs 下更新次数会减少。部分特殊融合优化器要求为 1。'],
  gradient_checkpointing: ['梯度检查点', '反向传播时重算部分激活，而不是全部保留。', '以额外计算换取显存，通常使每步变慢。', 'Activation Offload 依赖此开关；普通 checkpointing 不与 Torch Compile 天然互斥，但组合仍需实测。'],
  flash_attn: ['FlashAttention', '使用独立 FlashAttention 算子计算注意力。', '在匹配的形状和设备上降低注意力显存开销并可能加速。', '需要兼容的 flash-attn、PyTorch、CUDA 与 GPU；不是安装 Triton 就会自动获得。与 Compile 的具体组合需验证。'],
  torch_compile: ['Torch Compile', '通过编译后端优化模型计算图。', '首次及新形状编译需要时间，长训练可能受益，也可能增加内存。', '本项目 Anima 与 CUDA Direct、TP/SP 明确互斥。默认 inductor 的 GPU 编译依赖可用 Triton。', 'Bucket、分辨率或 batch 变化可能触发重编译；Block / Activation Offload 可能产生图断开，需实测，不保证加速。'],
  compile: ['Torch Compile（按 DiT Block）', '编译主干 DiT Block 的计算图以加速训练。', '首次及新分辨率桶需要预热编译，可能略增显存；长训练通常受益。', '默认 inductor 后端需要匹配的 Triton；开启 Block Swap 或 ConvRot INT8 时会自动排除对应 Linear 层。'],
  lowram: ['低内存加载', '使用训练器的低系统内存模型加载路径。', '减少加载过程中的部分 CPU RAM 峰值。', '不是显存卸载开关，不能替代 Blocks to Swap 或梯度检查点。'],
  blocks_to_swap: ['交换到 CPU 的 Block 数量', '将部分主干模块按执行顺序在 CPU 与 GPU 间交换。', '降低显存常驻权重，代价是 RAM、传输与同步开销；0 关闭。', 'Anima / MOSS 与 Activation Offload 互斥；Anima FSDP 模式不允许手动 Block Swap。', '与 Compile 组合可能图断开或失去加速；不同架构允许的 Block 数不同。'],
  activation_offload: ['激活卸载方式', '选择将检查点相关激活转存 CPU 的实现。', '减少 GPU 激活驻留，增加 RAM 和设备传输。', '需要 Gradient Checkpointing；CPU 与 Unsloth 只能择一。Anima 与 Blocks to Swap、FSDP 手动卸载限制联动。'],
  cache_latents_to_disk: ['磁盘 Latent 缓存', '将 VAE 编码后的图像潜变量保存到磁盘。', '避免训练时反复编码图像，消耗缓存空间与初始化时间。', '缓存不适合每次都改变图像的随机裁剪、颜色增强；修改图像或预处理后应重新检查缓存。多分辨率会增加缓存。'],
  vae_batch_size: ['VAE 缓存批量', '预编码图像 Latent 时一次处理的图片数量。', '较大可提高缓存速度，但增加缓存阶段显存。', '仅影响缓存阶段，不是训练 Batch Size，也不会改变训练的有效批量。'],
  cache_text_encoder_outputs_to_disk: ['文本输出磁盘缓存', '将文本编码器输出保存，训练时直接复用。', '减少重复文本编码，并可卸载冻结的文本编码器。', '固定缓存与打乱标签不兼容；Anima 可额外开启按图片 / 轮次 / 重复次数缓存文本变体，保留确定性打乱和丢弃。训练文本编码器时不能缓存。'],
  cache_text_encoder_variants: ['逐次文本变体缓存', 'Anima 在训练前为每张图的各轮次、各次重复预生成文本编码。开启后自动使用磁盘文本缓存。', '支持 Tags 打乱、keep_tokens、Tag Dropout 和 Caption Dropout，训练阶段可卸载 Qwen3。相同配置断点续训读取对应版本。', '预处理时间和磁盘占用按使用次数增长；修改 caption、随机种子、模型文件或文本增强配置会生成新缓存。暂不支持 token warmup 和分辨率日程。'],
  memory_trace: ['显存节点日志', '在加载、缓存、前后向、优化器、采样和保存节点记录显存。', '输出活跃张量、预留缓存、区间峰值，以及 Windows 进程专用 / 共享 GPU 内存。详细 JSONL 保存在任务 logs 目录。', '用于定位内存增长区间；与显存内容监控分开开关。'],
  memory_trace_sync: ['同步显存诊断', '诊断节点等待 CUDA 操作完成后再采样。', '便于把峰值对应到具体训练阶段。', '会影响吞吐，只在排查期间开启；Windows 计数器仍可能有刷新延迟。'],
  timestep_sample_method: ['训练噪声时间步采样', '决定各噪声程度在训练中被抽到的概率。', 'logit_normal：对数正态分布，偏向中等噪声区间（t ≈ 0.5）；uniform：在应用 Flow Shift 前于 [0, 1] 均匀抽样。', '不是推理采样器。最终分布还受 sigmoid_scale 与 discrete_flow_shift 影响。'],
  timestep_sampling: ['训练时间步分布', '选择当前架构的训练噪声抽样策略。', '改变不同噪声阶段的训练机会，不是图片生成的 sampler。', '可选策略由架构决定，Anima、Krea 2、MOSS 的名称不能直接互换。'],
  discrete_flow_shift: ['训练 Flow Shift', '对训练噪声时间步的分布施加偏移。', '在 Anima 的该变换中，1 不偏移，大于 1 偏向更高噪声，小于 1 偏向更低噪声。', '应为正数；与采样方法共同生效。并非推理 CFG，也不要求训练和推理所有采样参数同名同值。'],
  fp8_scaled: ['动态缩放 FP8', 'Krea 2 对底模权重采用动态缩放的 FP8 加载策略。', '将 28 个主干 Block 的 Linear 权重减半以降低显存，前向按需反量化回 BF16。', '使用原始 BF16 模型文件；此界面将 fp8_base 与 fp8_scaled 成对设置，与 ConvRot INT8 互斥，不是训练输出保存精度。'],
  attention: ['注意力后端', '选择 SDPA、FlashAttention 或 xformers。', '影响注意力计算实现、性能和显存。', 'Krea 2 必须恰好选择一个后端；Flash / xformers 需要相应依赖。'],
  split_attn: ['拆分注意力', '启用训练后端的分段注意力路径。', '改变注意力计算组织方式，可能降低某些尺寸的内存压力。', '需要所选注意力后端支持；不能保证对所有输入都更快。'],
  text_encoder_batch_size: ['文本缓存批量', '预计算文本嵌入时每批处理的文本数量。', '提高缓存吞吐量，同时增加编码阶段显存。', '不改变训练图片批量；长文本会进一步提高缓存内存需求。'],
  max_grad_norm: ['最大梯度范数', '用于梯度裁剪的范数上限。', '限制过大的梯度，帮助控制更新稳定性。', '实际裁剪方式取决于优化器和训练器；部分优化器使用自己的裁剪机制。'],
  flavour: ['MOSS 底模版本', '选择 Base 或 SFT 训练入口。', '匹配所加载的模型分支及其配置。', '需提供对应权重，不是同一权重的画风开关；不能混用不兼容模型。'],
  weighting_scheme: ['损失加权', '按噪声时间步调整训练损失的权重。', '改变不同噪声阶段对更新的贡献，与时间步采样不同。', '仅支持当前架构的实现；Krea 2 当前限定 none，不应照搬其他模型选项。'],
  moss_max_token_length: ['MOSS 最大文本长度', '文本编码阶段允许的最大 Token 数量。', '限制长 Caption 的截断位置及编码开销。', 'Token 不是字数；提高上限增加内存与计算，改动后应重新检查文本缓存。'],
  convrot_int8: ['DiT ConvRot INT8', '加载原始 BF16 底模时对主干 Linear 权重执行 ConvRot Hadamard 旋转与 INT8 量化。', '底模权重显存与 FP8 同样减半，前向走融合 Triton INT8 GEMM，速度通常优于需反量化的 FP8。', '需要匹配的 Triton（Windows 为 triton-windows，缺失时会回退为较慢的反量化 BF16）；在 Krea 2 中与 Dynamic Scaled FP8 互斥，与 Compile 同用时自动排除量化 Linear 层。'],
  convrot_int8_bwd: ['ConvRot INT8 反向精度', '控制 ConvRot INT8 在反向传播中计算激活梯度（grad_x）的精度路径。', 'bf16（默认）临时反量化计算，精度最高；int8 复用融合 INT8 GEMM，速度更快但梯度略有量化误差。', '仅在启用 ConvRot INT8 时生效；开启 Gradient Checkpointing 时反向主要消耗在前向重算，int8 提速幅度通常很小。'],
  convrot_lora_fusion: ['ConvRot LoRA 融合（实验）', '在支持的量化层中，将 LoRA 的低秩更新与底模矩阵乘法合并，减少临时张量。', '底模使用 Hadamard 旋转后的输入，LoRA 保留原始输入。BF16 反向模式仅融合前向。', '默认关闭。仅限 Krea 2 普通 LoRA 和 ConvRot INT8 训练，不影响独立采样。'],
  convrot_int8_text_encoder: ['文本编码器 ConvRot INT8', '对冻结的 MOSS 文本编码器使用 ConvRot INT8。', '降低文本编码与缓存阶段的权重显存。', '依赖 Triton；不是训练文本编码器，也不改变最终保存 Adapter 的精度。'],
  block_swap_ring_size: ['Block Swap 环形缓冲大小', 'H2D-only Block Swap 在 GPU 上用于流式接收交换块的环形缓冲槽位数量。', '2（默认）为双缓冲，可让下一块预取与当前块计算重叠；1 进一步压低显存，但取消传输与计算重叠。', '仅在同时启用 Blocks to Swap 与 H2D-only Block Swap 时生效；较大不一定更快且增加显存占用。'],
  block_swap_h2d_only: ['仅主机到设备交换 (H2D-only)', '冻结底模（LoRA / LoKr）专用的单向 Block Swap 路径，CPU 保留只读主副本，仅执行 Host→Device 拷贝。', '彻底省去无意义的 Device→Host 回写，配合 FP8 / INT8 权重量化时更容易与计算重叠，显著提升训练吞吐。', '必须同时开启 Gradient Checkpointing；仅在 Blocks to Swap > 0 时实际生效。'],
  use_pinned_memory_for_block_swap: ['锁页交换内存', '为 Block Swap 的主机侧权重使用锁页（pinned / page-locked）内存。', '可能加速 CPU 到 GPU 的数据传输，但会增加被锁定的主机 RAM；默认不启用。', 'Windows 上会增加共享 GPU 内存占用，部分环境下关闭反而更快，建议按本机内存余量实测。'],
  cpu_offload_checkpointing: ['CPU 激活卸载', '将检查点激活转存 CPU 的卸载实现。', '以主机内存和传输换取显存。', '需要 Gradient Checkpointing；与 Unsloth 卸载、Blocks to Swap 互斥。'],
  unsloth_offload_checkpointing: ['Unsloth 激活卸载', '采用 Unsloth 风格的检查点激活卸载实现。', '降低激活显存，增加重算与 CPU/GPU 传输。', '需要 Gradient Checkpointing；与 CPU 卸载、Blocks to Swap 互斥，Compile 组合需实测。'],
  compile_backend: ['编译后端', '按 DiT Block 编译时使用的 torch.compile 后端。', 'inductor 用于优化计算，eager / aot_eager 主要用于诊断。', '非 inductor 后端必须使用 default 模式；GPU inductor 需要匹配的 Triton 和编译工具链。'],
  compile_mode: ['编译优化模式', '选择编译时间、运行开销及自动调优之间的取舍。', 'max-autotune 等模式可能花更多预热时间，并增加内存需求。', 'eager / aot_eager 后端只允许 default；涉及 CUDA Graph 的模式与动态搬运需实测。'],
  compile_dynamic: ['编译动态形状', '控制编译器对变化的张量尺寸如何处理。', 'auto 自动尝试动态形状，false 可能为新形状重编译，true 尝试动态编译。', '不保证消除所有重编译；本项目 MOSS 提示 Windows 的 dynamic=true 需要 VS 2022 C++ 工具链。'],
  compile_fullgraph: ['完整计算图编译', '要求被编译的函数不能发生图断开。', '可用于检查图是否完整，但比默认模式更严格。', '遇到未支持算子、卸载钩子等图断开会报错，不是必定更快的开关。'],
  compile_cache_size_limit: ['编译缓存变体上限', '允许编译器缓存的图变体数量限制。', '调节多种输入形状下的编译缓存容量。', '不是磁盘缓存大小；提高上限不能解决不支持的算子，并可能增加内存与编译成本。'],
  cuda_allow_tf32: ['允许 TF32', '允许相关 CUDA FP32 运算使用 TF32 路径。', '支持的 GPU 上可能加速部分矩阵运算，存在精度取舍。', '并非所有 BF16 运算都会受影响；不要求同时开启 Torch Compile。'],
  cuda_cudnn_benchmark: ['cuDNN 算法基准选择', '为适用的卷积形状搜索较快的 cuDNN 算法。', '固定形状重复计算可能受益，但首次搜索有开销。', 'Bucket 或尺寸频繁变化可能增加搜索成本；不保证确定性或加速。'],
  vram_guard_enabled: ['启用 Windows VRAM Guard', '在 Windows WDDM 上为 Krea 2 训练进程设置 PyTorch CUDA 分配器上限。', '迫使 PyTorch 在逼近物理显存上限前主动回收闲置缓存段，避免 WDDM 静默换页至系统内存导致训练暴跌 2–3 倍。', '仅作用于 Krea 2 训练阶段，不影响缓存或独立采样；关闭后回退为无上限。'],
  vram_guard_mode: ['显存保护策略', '控制 Windows VRAM Guard 计算分配上限的方式：自动、自定义或关闭。', '自动模式取“显存上限 (%)”与“启动时可用显存 − 最低预留”的较小值（不会强行抬高于可用显存）；自定义模式直接按显存上限百分比生效。', '若启动时其他程序占用了大量显存，自动模式可能使上限低于训练峰值并提示释放显存或增加 Block Swap。'],
  vram_guard_max_percent: ['显存上限 (%)', '允许 PyTorch CUDA 缓存分配器在单卡总显存中预留的最大百分比（25–98%）。', '限制缓存无节制扩张；默认 92% 在 16 GiB 卡上约 14.7 GiB，可留出桌面与驱动余量。', '设得过低可能提前触发 OOM；设得过高在 Windows 上可能仍触发 WDDM 共享内存换页。'],
  vram_guard_reserve_mb: ['最低预留 (MiB)', '自动模式下，在启动时刻可用显存基础上额外扣除的保护余量（默认 512 MiB）。', '吸收训练期间 Windows 桌面合成器（DWM）与其他进程的轻微显存波动，防止撞穿物理显存边界。', '仅自动模式参与计算上限，自定义模式仅用于越界风险提示。'],
  vram_guard_auto_block_swap: ['OOM 时自动增加 Blocks to Swap', '仅反应式保护：在训练步骤捕获 CUDA OOM 异常时，自动将 Blocks to Swap 每次 +1 并重算当前梯度累积窗口。', '自动清理失败步与本累积窗口的已累积梯度、恢复随机状态与累积计数并无缝续训，直至达到模型最大可交换层数（Krea 2 为 26）；并在性能监控时间线上打标。', '建议配合 Windows VRAM Guard 使用，让显存触顶时稳定触发可捕获的 OOM 而非 WDDM 换页；若启用 Torch Compile，调整后允许自动重编译。'],
  cuda_alloc_max_split_size_mb: ['CUDA 分配拆分上限 (max_split_size_mb，实验)', '高级实验项：向训练进程的 PYTORCH_CUDA_ALLOC_CONF 追加 max_split_size_mb（0 表示关闭）。', '仅在确认存在大量不可复用分裂块（inactive_split_bytes 持续异常偏高）并反复 OOM 时用于缓解碎片。', '默认仅注入 garbage_collection_threshold:0.8 且仅作用于训练阶段；盲目开启可能降低大张量缓存复用率并损失性能。'],
}

const dataset: Record<string, Entry> = {
  enable_bucket: ['宽高比分桶', '将相似宽高比的图片分配到相应分辨率桶。', '减少强制正方形裁剪，并把同形状样本组成批次。', '仍会按桶缩放或裁剪；更多形状可能增加 Compile 重编译次数。'],
  bucket_no_upscale: ['禁止桶放大小图', '分桶时避免将低分辨率原图放大。', '保留小图原生信息，减少无意义插值。', '需要 Bucket；Anima 此模式下 min/max Bucket 范围不按通常的固定边界解释，实际桶由图片决定。'],
  balance_regularization_images: ['平衡正则化图片', '在数据集实现中平衡正则化样本的重复次数。', '避免 REG 与训练样本的数量比例过于失衡。', '需要存在 is_reg 子集；正则化样本不同于普通训练样本，也不同于 weight decay。'],
  min_bucket_reso: ['最小桶边长', '构造宽高比分桶时使用的最小分辨率边界。', '影响可生成的桶形状以及裁剪。', '需要 Bucket；与最大值、桶步长及不放大小图选项共同决定实际尺寸，必须符合架构对齐要求。'],
  max_bucket_reso: ['最大桶边长', '构造桶时使用的最大分辨率边界。', '限制桶的长边候选，不等同于强制所有图像为此正方形。', 'bucket_no_upscale 或渐进分辨率覆盖可能改变其作用；较大桶需要更多显存。'],
  bucket_reso_steps: ['桶分辨率步长', '生成相邻桶尺寸时使用的像素间隔。', '较小可细分宽高比，但产生更多桶。', '不是训练步数；必须满足模型下采样对齐约束，MOSS 当前校验要求为 16 的倍数。'],
  resolution_schedule: ['渐进式分辨率计划', '按训练进度顺序切换图像分辨率档位。', '例如 512:0.4,1024:0.6 表示前 40% 更新步用 512 档，后 60% 用 1024 档。', '比例之和应为 1；留空关闭。优先使用同分辨率 Dataset，否则覆盖分辨率。', '多阶段 Latent 缓存占用更多磁盘；高分辨率阶段仍需足够显存，并可能使 Compile 重编译。'],
  disable_bucket_shuffle: ['禁止 Bucket 顺序打乱', '禁用数据集对应的 Bucket shuffle 路径。', '使桶调度顺序更固定，具体样本顺序仍受其他随机设置影响。', '不是打乱 Caption 的开关，也不意味着所有训练过程完全确定。'],
  enable_multiline_caption: ['保留多行 Caption', '允许读取完整的多行文本标注。', '避免多行描述仅保留首行造成信息丢失。', '文本仍可能受最大 Token 长度截断；修改标注后应重新检查文本缓存。'],
  resolution: ['训练分辨率', '此 Dataset 的目标分辨率，支持单值或 [宽,高]。', '控制图像缩放、裁剪与分桶面积基准；尺寸越大通常越占显存。', '开启 Bucket 时实际尺寸可以变化；渐进计划可能覆盖。Krea 2 / MOSS 要求边长为 16 的倍数。'],
  batch_size: ['训练微批量', '单设备一次前向处理的样本数量。', '增大可提高吞吐量，但增加激活显存。', '与梯度累积和设备数共同决定有效批量；不是 VAE / 文本缓存批量。'],
  caption_extension: ['标注文件扩展名', '同名图像标注文件使用的后缀，例如 .txt。', '让加载器找到每张图片的文字描述。', '修改后应确认对应文件存在，缓存中的旧文本不会因此自动保证有效。'],
  image_dir: ['图片目录', '训练服务器上存放此子集图片的路径。', '指定参与训练的数据来源。', '不是浏览器电脑的上传路径；预览计数只统计当前目录支持的图片，不代表递归扫描结果。'],
  class_tokens: [
    '元数据触发词 (class_tokens)',
    '在 dataset.general 中设置全局触发词文本，由各子集继承并写入产出 .safetensors 元数据 ss_datasets[*].subsets[*].class_tokens。',
    '仅用于元数据记录，方便下游工具或模型平台识别触发词；不会拼接到训练标注中。',
    '图片已有对应 .txt / .caption 标注文件时，此项不会拼入训练提示词（如需在训练时自动拼接触发词前缀，请在对应子集使用「Caption 前缀」）。',
    '仅当某张图片缺少标注文件时，才会作为该图片的回退（fallback）标注参与训练；留空则元数据写入 null。',
  ],
  num_repeats: ['样本重复次数', '每轮对该子集样本重复使用的次数。', '提高子集的相对训练权重，并改变每轮长度。', '增大可能增加过拟合；Steps 模式固定总更新步时，主要改变抽样配比。'],
  epoch_sample_rate: ['每轮图片采样比例', '每轮从此子集中选择的原始图片比例，取值 0～1。', '轮换使用部分图片，控制单轮数据量。', '与 repeats 相乘影响样本暴露量；1 为全部。该扩展不提供给 Krea 2 / MOSS。'],
  keep_tokens: ['Caption 保留项数', '打乱或丢弃逗号分隔标签时保护开头的若干项。', '保留触发词等关键信息。', 'Caption 前缀也计入这些标签项；前缀末尾没有逗号时，会通过空格与第一个 Tag 合成一项，设为 1 可固定这一整项。', '这里不是分词器 Token 数；不阻止整个 Caption Dropout。Shuffle / Tag Dropout 与文本缓存存在限制。'],
  caption_dropout_rate: ['整段文本丢弃概率', '随机将整段 Caption 条件置空的比例。', '让训练不总是依赖完整文字条件。', '与逐标签丢弃不同；Anima 使用 embedding 级 dropout 支持缓存，并将子集设置迁移到全局，不能假定各子集概率始终独立。'],
  caption_tag_dropout_rate: ['标签丢弃概率', '随机移除 Caption 中的部分逗号分隔标签。', '减少对固定标签组合的依赖。', '与整段 Caption Dropout 不同；缓存文本输出时不能动态重新编码丢弃后的标注。'],
  caption_dropout_every_n_epochs: ['周期性丢弃 Caption', '每隔指定轮数对文本条件执行周期性丢弃。', '引入不依赖完整 Caption 的训练轮；0 关闭。', '与随机丢弃概率不同；缓存文本时须确认后端支持，不应视为 Anima embedding dropout 的同义开关。'],
  caption_prefix: ['Caption 前缀', '为该子集的文字标注添加固定前缀。', '统一添加触发词或描述。', '开启“打乱 Caption”时，前缀参与 Tags 处理，并非自动固定；“保留 Token”可保护开头的若干标签项。前缀末尾没有逗号时，会通过空格与第一个 Tag 合成一项，保留 1 项即可固定这一整项。', '这是训练文本，不是文件名前缀；改动后应重新检查文本缓存和 Token 长度。'],
  natural_language_prefix: ['自然语言部分前缀', '在识别出的自然语言部分前添加固定文本。', '为描述添加引导语。', '不参与 Tags 随机打乱和 Tag Dropout，固定在自然语言部分前；自然语言内容本身也保持内部顺序。', '无自然语言时不添加；修改后请重新生成文本缓存。'],
  tags_suffix: ['tags部分后缀', '在 Tags 部分之后添加固定文本。', '在标签与自然语言之间添加提示。', '不参与 Tags 随机打乱和 Tag Dropout，固定在处理后的 Tags 与自然语言部分之间；无 Tags 时不添加。'],
  caption_suffix: ['Caption 后缀', '为该子集的文字标注追加固定文本。', '统一补充风格或其他描述。', '开启“打乱 Caption”时，不参与 Tags 随机打乱和 Tag Dropout，固定在完整提示词最后。', '需留意 Token 截断；改动后应重新检查文本缓存。'],
  shuffle_caption: ['打乱 Caption 标签', '仅打乱 Tags：多行 TXT 的第一行作为 Tags，后续行全部保留为自然语言；单行自动识别自然语言描述。', '降低对标签固定顺序的依赖；keep_tokens 保护开头标签，浏览 / 预览中可检查切分结果。', 'Caption 前缀参与 Tags 处理；“保留 Token”指定的开头标签项不打乱。tags部分后缀、自然语言部分前缀、自然语言内容和 Caption 后缀均不参与打乱，保持各自位置及内部顺序。', '单行识别采用保守规则，建议用换行明确划分 Tags 与描述；Anima 可用逐次文本变体缓存保留打乱效果。'],
  flip_aug: ['水平翻转增强', '为训练图片引入左右翻转。', '增加构图变化，但不增加真实样本信息。', '文字、左右不对称角色或方向标签可能失真；缓存需包含对应翻转 Latent。'],
  is_reg: ['正则化子集', '将此子集标记为正则化样本，而非普通训练目标。', '通过额外数据帮助保留通用概念，具体权重由训练器决定。', '与普通样本配比要匹配；LBAI 训练程度估算不将其作为普通训练图片计算。'],
  alpha_mask: ['透明度损失遮罩', '将图像 Alpha 信息用作训练损失的遮罩。', '让透明或低 Alpha 区域减少对损失的贡献。', '需要实际带 Alpha 的图像及后端支持；不是自动抠图，也不是仅改变预览背景。'],
  lbai_target: ['LBAI 比较目标', '选择用于对照训练程度估算的自定义目标区间。', '只改变显示的比较基准，不改变训练参数。', 'LBAI 是启发式估算，不是模型质量、收敛或过拟合的保证。'],
}

const network: Record<string, Entry> = {
  training_type: ['训练类型', '选择 Adapter 训练或完整微调。', 'Adapter 只训练附加模块；Full Finetune 更新底模参数，资源需求更大。', 'Krea 2 / MOSS 当前界面只支持 Adapter。切换会移除或恢复适配器草稿，不是把一种检查点直接转成另一种。'],
  network_module: ['适配器实现', '选择 LoRA、LoHa 或 LoKR 等网络模块。', '决定可训练矩阵的结构、参数量和支持的专用选项。', '必须与架构及已有 Adapter 权重相匹配；DoRA / DoKr、Factor、LoRA+ 不能对所有模块通用。'],
  network_dim: ['全局 Rank', '低秩适配器的容量参数。', '较大通常带来更多参数、优化器显存及存储开销，但不保证更好。', 'LoKR Full Matrix 忽略 Rank；启用 layer_configs 后 DiT Block 使用分层配置，全局输入被锁定。'],
  network_alpha: ['适配器 Alpha', '适配器实现用于调整更新缩放的系数。', '普通 LoRA 通常通过 Alpha / Rank 缩放；其他模块以各自实现为准。', '不是推理 LoRA 强度；Full Matrix 缩放固定为 1，分层 Alpha 可覆盖全局值。'],
  factor: ['LoKR 分解因子', '控制 Kronecker 因子的尺寸分解方式。', '改变参数矩阵的形状、容量和参数量。', '-1 表示自动，否则为正整数，不能为 0；只对 LoKR / DoKr 生效，改变后可能无法加载原检查点。'],
  full_matrix: ['LoKR 完整因子', '直接训练完整的 Kronecker 因子矩阵。', '不再使用该路径的低秩 Rank / Alpha 缩放。', '不是完整底模微调；Rank 与 Alpha 不生效，Factor、分层训练开关仍有效。'],
  network_train_unet_only: ['仅训练图像主干 Adapter', '限制适配器只作用于图像去噪主干。', '在 Anima 中实际对应 DiT，UNet 是历史命名。', '不等于训练所有底模权重；开启文本输出缓存时不应同时训练文本编码器。'],
  network_dropout: ['网络 Dropout', '适配器实现对中间激活使用的随机丢弃概率。', '提供正则化，过大可能使学习不足。', '与 Rank / Module Dropout 作用位置不同；是否生效取决于模块实现，Krea 2 / MOSS 要求小于 1。'],
  use_dora: ['DoRA / DoKr 幅度分解', '将更新拆分为方向与幅度相关的参数。', '为支持的 LoRA / LoKR 模块增加幅度学习，并保存 dora_scale。', '仅在支持的模块下生效；下游推理工具也需支持相应权重结构。不是所有 LoHa / LoRA 实现都可开启。'],
  dora_scale_fp32: ['FP32 幅度权重保存', '单独以 FP32 保存 DoRA / DoKr 的幅度缩放参数。', '降低保存低精度幅度时的舍入损失。', '仅启用 use_dora 时有效；不意味着全部模型或全部计算改为 FP32。'],
  mod_dim: ['调制层 Rank', '为支持的 LyCORIS 模块指定 AdaLN modulation 的容量。', '单独控制调制层是否参与及其参数量。', '留空时该专用配置排除调制层；与全局 Rank 不同，只影响支持此参数的模块。'],
  rank_dropout: ['Rank / 通道 Dropout', '适配器实现中对低秩成分或通道进行的随机丢弃。', '对适配器施加结构层面的正则化。', '具体轴由模块决定；本项目 LyCORIS LoHa / LoKR 为输出通道 dropout，不可统一理解成 Rank 维。'],
  module_dropout: ['整模块 Dropout', '以给定概率跳过某个适配器模块的更新贡献。', '减少对单个模块的依赖，过大可能学习不足。', '不等于从检查点删除该层；与训练开关及 Network Dropout 不同。'],
  use_tucker: ['Tucker 分解', '对支持的卷积适配器使用 Tucker 参数分解。', '改变部分卷积模块的结构及参数量。', '主要用于 Conv2d 3×3；Anima DiT 的 Linear 层不会因此获得额外效果。'],
  loraplus_lr_ratio: ['LoRA+ 学习率比例', '为支持的 LoRA 上下投影设置不同学习率比例。', '改变适配器矩阵之间的更新速度配比。', '只在当前模块支持时有效；Krea 2 / MOSS LoKR 不支持此界面选项。'],
  network_args: ['网络附加参数', '传给适配器构造函数的 key=value 参数列表。', '设置目标层、分解方式及分层覆盖等高级行为。', '专用字段优先；JSON 形式须为字符串数组。不要重复键，也不能把其他模块专有参数直接混入。'],
  network_weights: ['初始 Adapter 权重', '从已有适配器检查点初始化可训练权重。', '用于继续优化已有 Adapter 或做增量训练。', '需同架构、同模块及兼容矩阵形状；仅加载权重不会恢复 optimizer、scheduler 和步数，后者应使用 Resume。'],
  freeze_llm_adapter: ['冻结 LLM Adapter', '完整微调时不更新 Anima 预训练的文本嵌入适配层。', '保留文字条件映射能力，减少不必要的退化风险。', '它不是 LoRA Adapter，也不是冻结整个图像主干；此选项只在对应完整微调路径下使用。'],
  auto_resume_last_state: ['自动恢复训练状态', '自动寻找任务中最近保存的完整训练状态。', '恢复优化器、调度器和训练进度，而不只是 Adapter 权重。', '开启时手动 Resume 目录被忽略；需要已有有效状态，且结构、环境与配置兼容。'],
  resume: ['手动恢复状态目录', '指定训练器保存的完整状态文件夹。', '恢复参数、optimizer、scheduler 及训练进度。', '不能填写单个 .safetensors 文件；自动恢复开启时此字段禁用。修改模型结构或优化器可能无法恢复。'],
  layer_configs: ['高级分层设置', '按 DiT 层类型或具体层配置训练开关及容量。', '将参数预算分配给不同注意力、MLP 与调制模块。', '优先于全局 Rank / Alpha / Factor 的对应设置，只应用当前模式；Full Matrix 下 Rank / Alpha 不生效。'],
  layer_mode: ['分层配置模式', '选择按层类型统一设置，或逐个层单独设置。', '在简洁控制与细粒度定制之间切换。', '只应用当前模式；另一模式是页面草稿，不会同时叠加。'],
  layer_rank: ['分层 Rank', '为选中的层或层类型指定低秩容量。', '覆盖该层的默认 Rank，并改变可训练参数量。', '必须为正整数；Full Matrix 下不生效，关闭训练的层也不会使用此值。'],
  layer_alpha: ['分层 Alpha', '为选中层指定适配器缩放系数。', '覆盖该层缩放；未单独设置时默认随 Rank。', '必须为正数；Full Matrix 下不生效。不是推理侧的 LoRA 权重。'],
  layer_factor: ['分层 Factor', '为 LoKR 的选中层指定 Kronecker 分解因子。', '覆盖默认 Factor，改变该层矩阵结构。', '-1 自动，否则为正整数；Full Matrix 下仍有效，改变结构需检查权重兼容。'],
  layer_enabled: ['此层参与训练', '决定是否为当前层创建并训练适配器。', '关闭可以排除此层并减少参数开销。', '关闭后该层 Rank / Alpha / Factor 不再参与；不是冻结整个底模或删除模型原有层。'],
}

const impacts: Record<string, FieldImpact> = {
  'training.optimizer_type': {
    vram: '中 — 8-bit（如 AdamW8bit）比 FP32 AdamW 节省约 50%–75% 优化器状态显存；Full Finetune 下差异极大。',
    speed: '低 — 优化器更新仅占单步耗时极小比例（约 1%–3%），对吞吐影响很小。',
  },
  'training.mixed_precision': {
    vram: '极高 — BF16 / FP16 相比 FP32 可将权重与激活显存直接减半。',
    speed: '极高 — 启用 Tensor Core 加速，训练吞吐通常提升 2× 以上。',
  },
  'training.max_data_loader_n_workers': {
    vram: '无（占主机 RAM）— 不占 GPU 显存，每个 worker 会增加系统内存占用。',
    speed: '低–中 — 仅在数据读取成为瓶颈时提速；已开启磁盘缓存时 2–4 即可，过高反而增加开销。',
  },
  'training.persistent_data_loader_workers': {
    vram: '无（占主机 RAM）— 跨轮常驻 worker 进程，持续占用主机内存，不占 GPU 显存。',
    speed: '低 — 仅消除每轮切换时的进程冷启动停顿，不影响单步计算速度。',
  },
  'training.gradient_accumulation_steps': {
    vram: '无–极低 — 不增加单次前向/反向激活峰值，仅保留一份累积梯度。',
    speed: '低 — 仅略微摊薄优化器更新开销，总样本吞吐基本不变。',
  },
  'training.gradient_checkpointing': {
    vram: '极高（大幅降低）— 反向时按块重算激活，可减少约 50%–70% 激活显存（中低显存卡必备）。',
    speed: '高（明显变慢）— 反向阶段需重跑一次前向计算，单步耗时通常增加约 25%–35%。',
  },
  'training.activation_offload': {
    vram: '中–高（降低）— 将检查点保存的层间激活卸至系统内存，可减少约 1–3 GiB 显存占用。',
    speed: '高（明显变慢）— 每层前后向都需跨 PCIe 同步拷贝激活，单步耗时通常增加 30%–70%。',
  },
  'training.cpu_offload_checkpointing': {
    vram: '中–高（降低）— 将检查点激活转存主机内存，降低 GPU 激活峰值。',
    speed: '高（明显变慢）— 频繁 PCIe 双向传输会引入显著的同步停顿。',
  },
  'training.unsloth_offload_checkpointing': {
    vram: '中–高（降低）— 降低检查点激活在显存中的驻留量。',
    speed: '中–高（变慢）— 异步卸载可减轻部分停顿，但仍受 PCIe 带宽与重算开销影响。',
  },
  'training.blocks_to_swap': {
    vram: '极高（线性降低）— 按交换块数线性减少常驻底模权重显存，同时等量增加主机内存占用。',
    speed: '低–中 — 传统双向交换变慢明显；搭配 H2D-only 与双缓冲预取时可大部分隐藏传输开销。',
  },
  'training.block_swap_h2d_only': {
    vram: '中（略增环形缓冲）— 需在 GPU 预留 Ring Size 个块槽位（Krea 2 单块约 0.40 GiB），总体仍大幅省显存。',
    speed: '高（显著提速）— 彻底省去 Device→Host 回写并支持异步预取重叠，吞吐远高于双向交换。',
  },
  'training.block_swap_ring_size': {
    vram: '中（每 +1 多占 ~0.40 GiB）— 2 为双缓冲，1 可再省 1 个块槽位显存；超过 2 通常无额外收益。',
    speed: '中（设为 1 会变慢）— 2 允许下一块预取与当前块计算重叠；降为 1 会取消重叠并增加等待。',
  },
  'training.use_pinned_memory_for_block_swap': {
    vram: '低（占主机 RAM / 共享显存）— 不占专用显存，但在 Windows WDDM 下会计入共享 GPU 内存并锁定主机内存。',
    speed: '低–中（视平台而定）— 通常可提升 PCIe 拷贝吞吐；主机内存吃紧或特定驱动下可能无收益，建议实测。',
  },
  'training.fp8_scaled': {
    vram: '极高（底模权重减半）— 将 28 个主干 Block 权重压缩为 FP8，节省约 50% 底模显存。',
    speed: '低–中 — 前向需按需反量化回 BF16，吞吐通常略低于融合 INT8 GEMM 的 ConvRot INT8。',
  },
  'training.convrot_int8': {
    vram: '极高（底模权重减半）— 与 FP8 同等节省约 50% 底模权重显存（Krea 2 主干约减半至 ~11.5 GiB）。',
    speed: '中–高（快于 FP8）— 前向走融合 Triton INT8 GEMM 免反量化；缺失 Triton 回退为 BF16 反量化则会明显变慢。',
  },
  'training.convrot_int8_bwd': {
    vram: '极低 — bf16 与 int8 峰值显存差异很小（bf16 临时反量化张量略大）。',
    speed: '低（约 0%–5%）— 开启梯度检查点时反向以重算为主，int8 提速有限但会引入轻微梯度量化误差。',
  },
  'training.convrot_lora_fusion': {
    vram: '低（略微降低）— 减少中间临时张量分配，轻微缓解峰值显存与分配器压力。',
    speed: '低–中（小幅提速）— 合并底模与 LoRA 矩阵乘，减少内核启动与显存读写。',
  },
  'training.convrot_int8_text_encoder': {
    vram: '高（仅缓存阶段）— 文本编码器权重减半，降低缓存阶段显存，不影响训练阶段。',
    speed: '低（仅缓存阶段）— 仅影响文本预编码阶段速度，不影响训练单步耗时。',
  },
  'training.attention': {
    vram: '低–中 — SDPA、FlashAttention 与 xformers 均避免 O(N²) 注意力矩阵，显存占用接近。',
    speed: '低–中 — FlashAttention 在兼容卡与长序列下略快；未安装时选 SDPA 即可获得高效融合内核。',
  },
  'training.flash_attn': {
    vram: '高（相对朴素注意力大幅降低）— 不物化完整注意力矩阵，高分辨率下显著省显存。',
    speed: '中（提速）— 融合注意力内核减少显存读写，长序列/高分辨率下提升更明显。',
  },
  'training.split_attn': {
    vram: '低–中（仅超大尺寸/大 batch 有效）— 分段计算以压低注意力峰值，batch=1 时收益很小。',
    speed: '低（可能略慢）— 拆分增加内核调用次数，常规尺寸下不建议开启。',
  },
  'training.torch_compile': {
    vram: '低–中（可能略增）— 编译图缓存与融合缓冲区会额外占用数百 MiB 显存与主机内存。',
    speed: '中（稳定形状下提速）— 首次及新分辨率桶预热很慢；长训练稳定形状通常可提速 10%–25%。',
  },
  'training.compile': {
    vram: '低–中（可能略增）— 编译缓存与融合缓冲区会额外占用数百 MiB 显存与主机内存。',
    speed: '中（稳定形状下提速）— 首次及新桶编译耗时较长；配合 Block Swap 或量化层时提速幅度会打折。',
  },
  'training.compile_mode': {
    vram: '低–中 — max-autotune 等模式会增加编译期与运行期显存、主机内存占用。',
    speed: '中（预热大增、运行略快）— 更激进的模式编译极慢，多分辨率桶训练中容易得不偿失。',
  },
  'training.cuda_allow_tf32': {
    vram: '无 — 不改变显存占用。',
    speed: '低（约 1%–5%）— 仅加速部分 FP32 矩阵乘，BF16 主体不受影响；RTX 30/40/50 系可无痛开启。',
  },
  'training.cuda_cudnn_benchmark': {
    vram: '极低 — 候选算法可能临时占用少量 workspace 显存。',
    speed: '极低–负 — DiT 卷积占比极小，分桶尺寸变化反而增加搜索开销，通常保持关闭。',
  },
  'training.lowram': {
    vram: '无 — 仅降低加载期主机 RAM 峰值，不节省 GPU 显存。',
    speed: '极低 — 仅轻微影响启动加载耗时，不影响训练单步速度。',
  },
  'training.vae_batch_size': {
    vram: '中（仅缓存阶段）— 增大线性提升 VAE 编码阶段显存峰值，不影响训练阶段。',
    speed: '中（仅缓存阶段）— 增大可加快首次 Latent 缓存，不影响训练单步耗时。',
  },
  'training.text_encoder_batch_size': {
    vram: '中（仅缓存阶段）— 增大提高文本编码阶段显存峰值（长文本更明显），不影响训练阶段。',
    speed: '中（仅缓存阶段）— 增大可加快首次文本缓存，不影响训练单步耗时。',
  },
  'training.cache_latents_to_disk': {
    vram: '极高（训练期大幅降低）— 训练时无需常驻 VAE，可省数 GiB 显存（消耗磁盘空间）。',
    speed: '高（训练期明显提速）— 省去每步重复编码，仅首次启动多一次预编码耗时。',
  },
  'training.cache_text_encoder_outputs_to_disk': {
    vram: '极高（训练期大幅降低）— 训练时可卸载冻结文本编码器，节省数 GiB 显存。',
    speed: '高（训练期明显提速）— 省去每步文本前向计算，仅首次启动多一次预编码耗时。',
  },
  'training.memory_trace_sync': {
    vram: '无 — 仅改变显存采集时机。',
    speed: '中–高（明显变慢）— 强制 CUDA 同步会打断 GPU 流水线，仅排查问题时短时开启。',
  },
  'training.vram_guard_enabled': {
    vram: '中（抑制预留膨胀）— 将 PyTorch 分配器限制在物理显存安全线内，防止缓存段突破专用显存。',
    speed: '极高（防暴跌保护）— 正常训练无额外开销；可避免 Windows WDDM 换页导致的 2×–3× 突发降速。',
  },
  'training.vram_guard_mode': {
    vram: '中 — 决定分配器上限的松紧程度（自动模式会结合启动可用显存动态收紧）。',
    speed: '极低 — 正常范围内无损耗；关闭后在 Windows 上存在触发 WDDM 换页暴跌风险。',
  },
  'training.vram_guard_max_percent': {
    vram: '中（直接决定可用上限）— 过低会提前 OOM；过高在 Windows 上可能失去防换页保护。',
    speed: '极低 — 逼近峰值时可能触发少量缓存回收，通常无感；避免换页可保住满速。',
  },
  'training.vram_guard_reserve_mb': {
    vram: '中 — 自动模式下直接从可用显存扣除，调大更稳妥但会略微收紧训练可用上限。',
    speed: '极低 — 不影响正常计算速度，用于吸收桌面进程显存波动防止换页。',
  },
  'training.vram_guard_auto_block_swap': {
    vram: '高（仅在 OOM 触发时释放显存）— 每次将 Blocks to Swap +1，自动释放约 1 层主干权重显存直至模型上限。',
    speed: '平时无损耗 — 仅在触发 OOM 时重算当前梯度累积窗口，后续因多换出 1 块略有降速（开启 Compile 时会触发重编译）。',
  },
  'training.cuda_alloc_max_split_size_mb': {
    vram: '低–中（仅碎片严重时有效）— 限制大块拆分以减少不可复用碎片，无严重碎片时收益甚微。',
    speed: '负（可能变慢）— 降低大张量缓存复用率，未确认严重碎片 OOM 时请保持 0（关闭）。',
  },
  'dataset.resolution': {
    vram: '极高（近似平方级增长）— 像素面积与注意力 token 数随边长平方增长（如 1024² 约比 768² 占 1.8×–2× 激活显存）。',
    speed: '极高（近似平方级变慢）— 计算量随分辨率大幅上升，是影响单步耗时的最主要因素之一。',
  },
  'dataset.batch_size': {
    vram: '极高（线性增长）— 激活显存峰值几乎与 batch_size 成正比（16 GiB 卡训 1024² 大模型通常只能为 1）。',
    speed: '中–高（提升总吞吐）— 增大可提高 GPU 利用率，但单步耗时也会同步拉长。',
  },
  'dataset.max_bucket_reso': {
    vram: '中–高 — 控制极端宽高比图片的最大尺寸，过大可能导致个别桶触发峰值 OOM。',
    speed: '低–中 — 仅影响落入高分辨率桶的那部分样本的单步耗时。',
  },
  'network.training_type': {
    vram: '极高 — Adapter 仅训少量附加参数；Full Finetune 需存全量梯度与优化器状态，显存成倍增长。',
    speed: '中–高 — Full Finetune 参数更新与访存开销更大，整体吞吐低于 Adapter。',
  },
  'network.network_dim': {
    vram: '低–中 — Adapter 参数、梯度与优化器状态随 Rank 线性增长（常规 Rank 仅占百 MiB 级）。',
    speed: '极低–低 — 常规 Rank（8–64）对单步速度影响很小，仅极大 Rank（≥128）较明显。',
  },
}

export const fieldHelpCatalog = { training, dataset, network }
export function getFieldHelp(scope: HelpScope, key: string, architecture = 'anima', module = ''): FieldExplanation | undefined {
  let entry = fieldHelpCatalog[scope][key]
  if (scope === 'training' && key === 'compile') {
    entry = architecture === 'moss_image'
      ? ['按 Block 编译', 'MOSS 对可支持的 DiT Block 使用 torch.compile。', '可能优化重复计算，但首次预热、新桶编译会增加耗时与内存。', 'inductor 需要可用 Triton 和工具链；ConvRot INT8 / Block Swap 会排除对应 Linear 层，fullgraph 需额外验证。']
      : ['Krea 2 编译', '启用 Krea 2 后端的模型编译路径。', '可能提高稳定形状下的吞吐量，但不保证加速。', '需要后端匹配的 Triton / 工具链。不能把 Anima 的 CUDA Direct / TP/SP 限制直接套到此单卡后端；卸载、FP8 与注意力组合需实测。']
  }
  if (!entry) return undefined
  const [title, meaning, effect, ...notes] = entry
  const baseImpact = impacts[`${scope}.${key}`]
  const result: FieldExplanation = { title, meaning, effect, ...(baseImpact ? { impact: { ...baseImpact } } : {}), notes }
  if (scope === 'training' && key === 'timestep_sampling' && architecture === 'krea2') {
    result.notes = [
      'krea2_shift（推荐默认）：基于 Logit-Normal 采样，并按当前图片分辨率动态计算 Flow Shift（256²→1280² 线性插值），与 Krea 2 推理调度完全对齐。',
      'shift：基于 Logit-Normal 采样，再叠加下方 Flow Shift 指定的固定偏移（>1 偏向高噪声）。',
      'sigmoid(logit_normal)：标准对数正态分布 sigmoid(randn)，不额外偏移，样本集中在中等噪声区间（t ≈ 0.5）。',
      'uniform：在 [0, 1] 区间均匀随机抽样，高低噪声阶段机会均等。',
      'sigma：走噪声调度器离散 sigma 表与 weighting_scheme 密度采样路径；Krea 2 限定 weighting_scheme=none，通常优先使用 krea2_shift。',
    ]
  }
  if (scope === 'training' && key === 'timestep_sampling' && architecture === 'moss_image') {
    result.notes = [
      'shift（默认）：基于 Logit-Normal 采样，叠加下方 Training Flow Shift 固定偏移。',
      'flux_shift：基于 Logit-Normal 采样，按图像分辨率动态计算 Flux 风格 Flow Shift。',
      'sigmoid(logit_normal)：标准对数正态分布 sigmoid(randn)，样本集中在中等噪声区间（t ≈ 0.5）。',
      'uniform：在 [0, 1] 区间均匀随机抽样，高低噪声阶段机会均等。',
      'sigma：按噪声调度器离散 sigma 表与 Loss Weighting 对应的密度路径采样。',
    ]
  }
  if (scope === 'training' && key === 'discrete_flow_shift' && architecture === 'krea2') {
    result.meaning = 'Krea 2 部分时间步策略使用的固定偏移系数。'
    result.effect = '对支持固定 shift 的策略调整训练时间步分布。'
    result.notes = ['krea2_shift 使用分辨率相关的偏移，此时本字段禁用；不要将固定值误认为该策略的实际偏移。']
  }
  if (scope === 'training' && key === 'activation_offload' && architecture === 'krea2') {
    result.impact = {
      vram: '高（约省 ~2.0 GiB）— 关闭时 28 层检查点输入留在显存（1024² 约占 ~2.0 GiB），开启后卸至主机内存。',
      speed: '极高（明显变慢约 40%–70%）— 实测关闭后单步可大幅提速；显存不足时优先调高 Blocks to Swap，而非开启此项。',
    }
    result.notes = ['Krea 2 当前只提供 CPU 卸载，需要 Gradient Checkpointing；没有 Anima 的 Unsloth 选项，其他组合按后端验证。']
  }
  if (scope === 'training' && key === 'blocks_to_swap' && architecture === 'krea2') {
    result.impact = {
      vram: '极高（每块省 ~0.40 GiB）— ConvRot INT8 / FP8 下单块约 414 MiB，调高 2–5 块即可腾出 0.8–2.0 GiB 显存。',
      speed: '极低（开启 H2D-only + Ring=2 时）— 异步预取与计算高度重叠，实测仅占总耗时约 1%；关闭 H2D-only 时会明显变慢。',
    }
    result.notes = ['Krea 2 当前单卡后端的交换配置；不能套用 Anima 的 FSDP / TP/SP 限制。与 Compile、FP8 和 CPU 激活卸载的实际组合需实测。']
  }
  if (scope === 'dataset' && key === 'caption_dropout_rate' && architecture !== 'anima') result.notes = ['仅在当前后端支持的文本丢弃路径生效；不要假定所有模型都采用 Anima 的全局 embedding 迁移逻辑。']
  if (scope === 'network' && key === 'rank_dropout' && (architecture === 'krea2' || module.endsWith('lora_generic'))) result.notes = ['按当前原生 LoRA / LoKR 实现执行，不能照搬本项目 Anima LyCORIS 的输出通道语义；概率必须小于 1。']
  return result
}
