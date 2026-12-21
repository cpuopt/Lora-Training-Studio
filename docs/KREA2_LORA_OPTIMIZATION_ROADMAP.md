# Krea 2 LoRA 训练优化路线图（musubi-tuner + Lora Training Studio）

> 适用范围：`vendor/musubi-tuner` 的 Krea 2 训练链路，以及 `training-ui` 的任务、样例与交付流程。
> 依据：仓库源码静态阅读（2026-12），以及扩散模型和参数高效微调领域的公开论文。
> 状态：**建议稿**。文中所有收益估计都是经验判断，尚未在本仓库实测，需要按第 12 节的实验规范逐项验证。

---

## 0. 摘要

当前 Krea 2 链路已经相当完整：分辨率相关时间步偏移（`krea2_shift`）、ConvRot INT8 / FP8 量化、block swap、RAW 训练配合 Turbo 预览、LoRA+、LoKr 和仅权重续训都已实现。剩余的提升空间主要在五个方面：

1. **度量缺失**：没有稳定的验证 loss 和客观指标，任何算法改动都无法量化。这是第一优先级。
2. **RAW→Turbo 分布偏移**：LoRA 在 RAW 上训练、在 Turbo 上交付，但训练目标完全不感知 Turbo。这是 Krea 2 特有、收益潜力最大的方向。
3. **目标函数和适配器结构较朴素**：纯 MSE、全层统一 rank，没有 EMA，也不支持 DoRA 或 PiSSA 初始化。
4. **吞吐瓶颈**：block swap 未启用 pinned memory，ConvRot 阻断了 `torch.compile`，Turbo 与 block swap 互斥，预览阶段反复加载和量化 Turbo。
5. **平台层**：缺少自动超参、扫参、可复现清单和异常检测，训练师主要靠肉眼挑 epoch。

---

## 1. 现状盘点（基线）

| 维度 | 当前实现 | 代码位置 | 备注 |
| --- | --- | --- | --- |
| 时间步采样 | `krea2_shift`（UI 默认）：logit-normal × `sigmoid_scale`，再按 token 数线性插值 mu（x1=256→0.5，x2=6400→1.15） | [trainer_base.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/training/trainer_base.py#L646-L669) | 与 RAW 推理的 `krea2_sampling.timesteps` 对齐；Turbo 推理用固定 mu=1.15 |
| 损失 | MSE(v_pred, noise−x0)，可选 SD3 weighting（默认 none） | [trainer_base.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/training/trainer_base.py#L1297-L1301) | 预留了 `compute_loss` 钩子，子类可以整体覆盖 |
| 适配器 | 全部 264 个 Linear，rank/alpha 32；LoKr；LoRA+（UI 已暴露） | [lora_krea2.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/networks/lora_krea2.py) | `lora.py` 不支持 DoRA，UI 对 Krea 2 隐藏了 DoRA |
| 基座量化 | `--fp8_scaled` / `--convrot_int8`（前向用 Triton INT8 GEMM，反向可选 INT8） | [krea2_train_network.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/krea2_train_network.py#L189-L231) | ConvRot 与 `turbo_dit` 互斥 |
| 显存 | block swap（最多 26/28 块）、梯度检查点、可选 CPU 卸载 | 同上 | `turbo_dit` 与 block swap 互斥 |
| 预览 | `turbo_dit`（M1 常驻 / M2 流式）或 `turbo_lora` 组合 | 同上 | M2 每次验证都要从磁盘重新加载并量化 |
| EMA | 只有 Flux2 Self-Flow 有；另有离线工具 `lora_post_hoc_ema.py` | [lora_post_hoc_ema.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/lora_post_hoc_ema.py) | 未接入 UI |
| DataLoader | `batch_size=1`（数据集自带分桶），没有 `pin_memory` | [trainer_base.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/training/trainer_base.py#L1773-L1780) | |

一个典型任务配置（`jobs/kana_k2`）：AdamW8bit、学习率 1e-4（constant）、rank 32、`convrot_int8` 加 `bwd=int8`、`blocks_to_swap=16`、`gradient_checkpointing_cpu_offload=true`、`use_pinned_memory_for_block_swap=false`、`compile=false`、`cuda_allow_tf32=false`、25 epoch、每个 epoch 都出样例。

后文的不少工程建议直接针对这套配置。

---

## 2. 总体优先级矩阵

| 编号 | 方向 | 预期收益 | 工作量 | 风险 | 阶段 |
| --- | --- | --- | --- | --- | --- |
| E1 | 固定验证 loss 与分 σ 段曲线 | 度量基础 | S | 低 | P0 |
| E2 | 自动评估指标（CLIP/SigLIP、DINOv2、过拟合距离） | 选 epoch 更客观 | M | 低 | P0 |
| T1 | 快速吞吐优化（pinned memory、TF32、预取） | 速度 +10–30% | S | 低 | P0 |
| A1 | LoRA EMA 与 post-hoc EMA 接入 UI | 稳定性和泛化 | S | 低 | P1 |
| A2 | 目标预设（风格、角色、概念）：层选择 + rank + 时间步 | 质量、易用性 | S | 低 | P1 |
| L1 | Pseudo-Huber 损失 / σ 加权 / masked loss | 对脏数据更鲁棒 | S | 低 | P1 |
| K1 | Turbo 感知训练（σ 混采、Turbo LoRA 参与训练前向） | Turbo 交付质量 | M | 中 | P1 |
| T2 | 预量化 Turbo 缓存、异步预览 | 每次预览节省数十秒到数分钟 | M | 低 | P1 |
| A3 | DoRA、PiSSA/OLoRA、rsLoRA | 小 rank 下质量提升 | M | 中 | P2 |
| O1 | 优化器与调度（Prodigy、Schedule-Free、WSD） | 少调参 | S | 中 | P2 |
| R1 | 防遗忘正则（DOP / prior preservation） | 保留基座能力 | M | 中 | P2 |
| T3 | 解除 Turbo 与 block swap、ConvRot 与 Turbo 的互斥 | 低显存也能用 Turbo 预览 | M | 中 | P2 |
| T4 | ConvRot 注册为 `custom_op` 以支持 compile | 速度 +15–30% | M | 中 | P2 |
| T5 | varlen 注意力、批次打包 | batch>1 时更快 | M | 中 | P3 |
| K2 | Turbo 一致性或蒸馏辅助损失 | Turbo 质量进一步提升 | L | 高 | P3 |
| P1 | 自动超参、扫参、可复现清单、异常检测 | 平台效率 | M–L | 低 | P1–P3 |

工作量：S ≤ 2 人日，M 为 3–7 人日，L > 1 人周。

---

## 3. 评估体系（P0，所有算法优化的前提）

### 3.1 固定验证 loss（E1）
训练 loss 同时受随机 t 和随机噪声影响，方差极大，没法用来比较不同实验。

**做法**
- 从数据集中留出 5–10%（至少 4 张）作为验证集；数据很少时也可以直接用训练集，此时度量的是拟合程度。
- 预先固定 `t_grid = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95]`（或按 `krea2_shift` 分布取分位点），并为每张图固定一份噪声种子。
- 每 N 步或每个 epoch 跑一次纯前向（`no_grad`，可以复用当前 block swap 状态），记录：
  - `val/loss_mean`
  - `val/loss_sigma_{bin}`（分 σ 段）：低 σ 段主要反映细节和纹理，高 σ 段主要反映构图和语义。风格 LoRA 和角色 LoRA 的过拟合在不同段上表现不同。
- 实现位置：`Krea2NetworkTrainer` 的训练后钩子（`on_after_step` 或 epoch 结束钩子），复用 `call_dit`。

**验收**：同一配置用不同 seed 跑两次，`val/loss_mean` 曲线的差异 < 2%。

### 3.2 自动评估指标（E2）
在每次样例生成之后，由 Node 侧或单独的 Python 进程异步计算：

| 指标 | 含义 | 实现 |
| --- | --- | --- |
| 风格或身份相似度 | 样例与训练集的 CLIP/SigLIP 图像嵌入余弦（取均值或 top-k） | SigLIP2 / CLIP ViT-L |
| 文本跟随度 | 样例与提示词的 CLIP 分数；对"非训练概念"提示词尤其重要 | 同上 |
| 过拟合或复制度 | 样例与最近邻训练图的 DINOv2 相似度；超过阈值时告警 | DINOv2-B |
| 多样性 | 同一提示词多个 seed 之间的平均两两 LPIPS 或 DINO 距离 | LPIPS |
| 身份（角色 LoRA） | ArcFace 或动漫人脸嵌入相似度 | 可选 |

- 在样例页按 epoch 绘制曲线，并给出"推荐 epoch"，例如：相似度达到平台期，且文本跟随度下降不超过 5%。
- 提示词集分三组：**训练分布内**、**组合泛化**（训练概念 + 新场景）、**基座保持**（与训练无关的提示词，用来检查 LoRA 是否污染基座）。

### 3.3 训练诊断面板
- 记录各层 LoRA 的梯度范数和权重范数（`lora_up` 和 `lora_down` 分开），用于后续的 rank 分配（第 6.3 节），也能发现长期不更新的层。
- 记录更新比 `‖ΔW‖/‖W‖`：比值过大说明学习率偏高或即将过拟合。
- 在 TensorBoard 中记录 t 的直方图，确认实际采样分布符合预期。

---

## 4. 数据层优化

### 4.1 标注（caption）
Krea 2 的文本编码器是 Qwen3-VL-4B，取多层 hidden。它对自然语言长描述的理解远强于 CLIP，**标签式标注会浪费它的能力**。

- **双轨标注**：每张图准备"自然语言长描述"和"短触发描述"两份，训练时按概率（例如 0.7 / 0.3）随机选一份。需要扩展 dataset 的 caption 选择逻辑，并在缓存阶段为两份文本各自缓存 embed。
- **触发词策略**：角色 LoRA 用"稀有 token + 类别词"（DreamBooth 的做法）。风格 LoRA 更适合**不加触发词**、只描述内容，让风格成为默认先验；或者加风格短语，但对它做 caption dropout。
- **Caption dropout（5–10%）**：以一定概率换成空文本 embed，维持无条件分支，使 RAW 模型开 CFG 推理时 LoRA 的表现更稳定。实现时需要额外缓存一次空提示词的 embed。
- 本项目已有标注精修技能（anime-caption-refinement），可以在 UI 中直接串联成"数据集 → 标注质检 → 训练"的流水线。

### 4.2 数据清洗与均衡
- **去重**：DINOv2 余弦 > 0.95 的近重复图会导致局部过拟合，应合并或降权。
- **分辨率与长宽比**：统计各个桶的样本数。样本数 ≤ 2 的桶会形成小 batch 或带来频繁的形状切换，影响 compile 效率；可以合并相邻桶。
- **重复次数自动均衡**：按子集或概念自动计算 `num_repeats`，让各概念的有效曝光次数接近。
- **质量过滤**：用美学分数和 JPEG 压缩伪影检测筛掉低质量图片，或给它们降权（与第 5.3 节的样本权重配合）。

### 4.3 缓存层
- **文本 embed 体积**：Qwen3-VL 的多层 hidden 形状是 `(L, num_layers, D)`，单个样本可能有数 MB。建议：
  - 存成 bf16（确认当前实现的 dtype）；
  - 可选 LZ4 或 zstd 压缩（safetensors 外层包一层），用 CPU 换 IO；
  - 若模型只用到部分层，缓存时就只保留需要的层。
- **增强缓存**：允许翻转时，可以预先缓存翻转后的 latent（Krea 2 训练用的是缓存 latent，运行时无法做像素级增强），注意文字或不对称特征的图片要排除。
- **多尺度缓存**：同一张图缓存 768、1024、1280 三档 latent，训练时随机选一档，提升 LoRA 的分辨率泛化能力。`krea2_shift` 会自动按分辨率调整 mu，两者配合良好。

---

## 5. 目标函数与时间步

### 5.1 `krea2_shift` 的进一步调优
已对齐 RAW 推理，但仍有以下可调项：

- **`sigmoid_scale` 作为预设参数**：1.0 是标准 logit-normal；增大则更接近均匀分布。建议风格 LoRA 取 1.0–1.2（覆盖更多高噪段），细节或纹理类 LoRA 取 0.8–1.0。
- **按目标偏置 mu**：在 `krea2_shift` 之上增加 `mu_offset` 参数。风格 LoRA 取 +0.1～+0.3（偏向高噪，学构图和色调），角色细节取 −0.1～0。
- **分层抽样（stratified / antithetic）**：batch 很小时，t 的随机性会放大 loss 方差。可以按步轮转 t 的分位区间（低方差采样），或开启现有的 `num_timestep_buckets` 并与 `preserve_distribution_shape` 组合。这是很便宜的方差削减手段。

### 5.2 损失加权（L1）
在 `Krea2NetworkTrainer` 中覆盖 `compute_loss`。参考实现：

```python
def compute_loss(self, args, output, timesteps, noise_scheduler, network_dtype, dit_dtype, global_step):
    pred = output.pred.float()
    target = output.target.float()
    sigma = (timesteps.float() / 1000.0).view(-1, *[1] * (pred.ndim - 1))

    if args.loss_type == "huber":
        # Scheduled Pseudo-Huber (Khrapov et al., 2024): c increases as sigma decreases, making the loss more robust to outliers at low noise
        c = args.huber_c * (1 - sigma) + 1e-3
        loss = 2 * c * (torch.sqrt((pred - target) ** 2 + c ** 2) - c)
    else:
        loss = (pred - target) ** 2

    loss = loss.mean(dim=list(range(1, loss.ndim)))  # per-sample

    if args.sigma_weighting == "min_snr":
        # Min-SNR-γ (Hang et al., 2023) for v/flow targets: snr = ((1-σ)/σ)^2
        s = sigma.flatten().clamp(1e-4, 1 - 1e-4)
        snr = ((1 - s) / s) ** 2
        w = torch.clamp(snr, max=args.min_snr_gamma) / (snr + 1)  # flow/velocity variant
        loss = loss * w / w.mean().detach()  # keep the overall scale unchanged

    # Per-sample weights (quality score or concept balancing): the current compute_loss signature has no batch argument,
    # so pass them through DiTOutput or a trainer attribute stored in call_dit, for example:
    # loss = loss * self._cur_loss_weight
    return loss.mean(), {"loss/raw_mse": ((pred - target) ** 2).mean().item()}
```

- **Masked loss**：UI 对 Krea 2 隐藏了 `cfg-alpha-mask`。若接入 mask，在 latent 尺度上对 mask 做 8 倍下采样，再乘到 per-pixel loss 上，并把背景权重设为 0.1–0.3，而不是 0，以避免背景崩坏。适合角色和产品 LoRA。
- **验证方式**：只能用第 3 节的固定验证集和指标做 A/B，**不要比较训练 loss 的绝对值**，因为不同加权方式下的量纲不同。

### 5.3 其它可选项
- **Minibatch OT 配对**（Tong et al., 2023 / Immiscible Diffusion）：batch ≥ 4 时，在 batch 内对噪声和数据做匈牙利匹配，可降低速度场方差。对 batch=1 的 LoRA 训练无效，仅作为大 batch 场景的备选。
- **Noise offset / multires noise**：属于 ε-prediction 时代的技巧，在 flow matching 下收益不明确，**不建议默认开启**。

---

## 6. 适配器结构

### 6.1 目标预设（A2）
Krea 2 是 28 层单流 DiT，另有一个 text-fusion 模块。建议在 UI 中提供以下预设，内部转成 `include_patterns` / `exclude_patterns`：

| 预设 | 目标层 | rank / alpha | 时间步 | 适用场景 |
| --- | --- | --- | --- | --- |
| 通用（官方） | 全部 264 个 Linear | 32 / 32 | krea2_shift | 默认 |
| 风格 | blocks 的 attn 和 mlp；排除 `txtfusion`、`first`、`last`、`tmlp`、`txtmlp` | 32 / 16 | mu +0.2 | 画风、色调 |
| 角色或身份 | 全部 blocks；`txtfusion` 用 rank 8 | 32 / 32 | 默认 | 角色、人物 |
| 长训练或保持提示词 | 只训 attn 的 wq/wk/wv/wo/gate（作者推荐） | 64 / 32 | 默认 | 大数据集 |
| 轻量 | 只训 attn 的 wo 和 mlp 的 down | 16 / 16 | 默认 | 小数据集，防过拟合 |

- **分块学习率**：`lora.py` 支持按模块设置学习率（若不支持，可以在 `prepare_optimizer_params` 中按名称分组）。建议 text-fusion 和投影 MLP 用 0.3–0.5 倍学习率，以保护文本理解能力。
- **B-LoRA 式分析**（Frenkel et al., 2024）：先用第 3.3 节的梯度统计，找出 Krea 2 中主导"内容"和"风格"的 block 区间，再把风格预设收窄到这些 block，可以降低内容泄漏。这需要一次专门实验。

### 6.2 LoRA 变体（A3）

| 方法 | 原理 | 预期 | 实现要点 |
| --- | --- | --- | --- |
| **rsLoRA** | 缩放因子从 α/r 改为 α/√r | 高 rank 时学习更稳定，rank 扫参无需重调学习率 | 一行改动，加 `rslora=true` 参数 |
| **LoRA+**（已有） | B 矩阵的学习率乘 λ | 收敛更快 | 建议 UI 给出默认推荐值 4–8 |
| **DoRA** | W = m·(W₀+BA)/‖W₀+BA‖ | 小 rank 下明显优于 LoRA | 需要基座权重的列范数。在 ConvRot INT8 / FP8 下，要从量化权重反量化计算范数并**缓存成 fp32 向量**（只算一次，基座冻结），避免每步反量化 |
| **PiSSA / OLoRA** | 用 W₀ 的主奇异向量初始化 A、B，W₀ 存残差 | 收敛快 2–3 倍 | 与量化基座冲突（需要改写 W₀），只适用于 bf16 基座；或者用 **LoRA-GA**（按梯度初始化，不改 W₀），更适合本项目的量化场景 |
| **T-LoRA**（Soboleva et al., 2025） | 按时间步动态屏蔽 rank：高噪声时用更少的 rank | 单图或极少图定制时防过拟合 | 前向时依据 t 生成 rank mask，实现简单 |
| **LoKr**（已有） | Kronecker 分解 | 参数量小 | 补充 `factor` 推荐值，并确认不支持 LoRA+ 的提示文案 |

建议实现顺序：rsLoRA → T-LoRA（小数据场景）→ DoRA（需要处理量化基座）→ LoRA-GA。

### 6.3 自适应 rank 分配
- 用第 3.3 节在前 10% 训练步收集的各层梯度范数，按比例重新分配 rank（总预算不变），再重启训练。这是 AdaLoRA 的离线简化版，适合用作高级选项。

---

## 7. 优化器、调度与 EMA

### 7.1 EMA（A1，强烈推荐）
- **在线 EMA**：在 `on_after_step` 钩子中对 LoRA 参数执行 `ema.lerp_(param, 1 − decay)`。参数只有几十 MB，开销可忽略。decay 按步数自适应：`min(0.999, (1+step)/(10+step))`。
- 保存时同时输出 `*-ema.safetensors`，样例页也同时生成 EMA 版本的样例（或通过开关切换）。
- **Post-hoc EMA**（EDM2，Karras et al., 2024）：仓库已有 [lora_post_hoc_ema.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/lora_post_hoc_ema.py)。在"训练产出"页增加"合成 EMA 权重"按钮：选择一段 epoch 区间和 `sigma_rel`，一键合成新权重并生成样例。这几乎没有成本，又能减少对单个 epoch 的依赖。

### 7.2 优化器
| 选项 | 说明 | 建议 |
| --- | --- | --- |
| AdamW8bit（现状） | 稳定、省显存 | 保留默认 |
| **Prodigy** | 自动估计学习率，lr=1.0 | 作为"免调参"预设；需要配合 `d_coef` 和 `safeguard_warmup` |
| **Schedule-Free AdamW**（Defazio et al., 2024） | 不需要学习率调度，训练中途的权重即可用 | 与"每个 epoch 都可能交付"的模式很契合；注意保存或推理前要调用 `optimizer.eval()` 切换到平均权重 |
| CAME / Adafactor | 更省显存 | LoRA 的参数量很小，收益有限 |

### 7.3 学习率调度
- 现状是 constant 且无 warmup。建议默认改为 **warmup（3–5% 步数）+ constant**，或 **WSD**（warmup–stable–decay，最后 10–20% 线性衰减到 0.1 倍）。
- WSD 与"多 epoch 挑选"兼容：稳定段的检查点可以继续训练，衰减段的检查点质量更高。
- 梯度裁剪：当前 `max_grad_norm=1`，合理。可以记录裁剪触发率，若长期 > 50%，说明学习率偏高。

---

## 8. RAW→Turbo 迁移（Krea 2 特有，K1/K2）

**问题**：LoRA 学到的是 ΔW 相对于 RAW 的最优值，但交付时叠加在 Turbo（≈ RAW + Δ_turbo）上，并且只在 8 个左右的离散 σ 点上、不开 CFG 运行。两者存在三重偏移：权重基座不同、σ 分布不同、有无 CFG。

### 8.1 K1-a：训练时组合 Turbo LoRA（低成本，推荐先做）
- 现有的 `--turbo_lora` 只在采样时挂载。可以新增 `--turbo_lora_train_mix p`：以概率 p 在训练前向中也启用冻结的 Turbo LoRA（multiplier=1），其余步骤用纯 RAW。
- 这样 trainee LoRA 学到的增量同时适配 RAW 和 RAW+Δ_turbo 两种基座，交付到 Turbo 时更稳定。
- 注意：Turbo LoRA 是从 RAW 和 Turbo 的差值提取出的低秩近似，与完整 Turbo 有误差，但对"适配 Turbo 基座"已经足够。
- 实现：`_turbo_lora_network` 已经在 `_build_network` 中构建；训练步开始时按 p 设置它的 `multiplier`（0 或 1）即可，不会产生额外显存开销。

### 8.2 K1-b：Turbo σ 点混采
- Turbo 推理用固定 mu=1.15 和约 8 步。训练时以概率 q（例如 0.2）**直接从 Turbo 的 σ 点集合中采样 t**（加上小幅抖动），其余步骤仍用 `krea2_shift`。
- 与 8.1 配合时效果最好：在 Turbo σ 点采样时同时启用 Turbo LoRA。

### 8.3 K2：Turbo 一致性辅助损失（研究性）
- 在启用 Turbo LoRA 的分支上，加入"单步预测 x0 与目标 x0"的辅助损失，或从 RAW+LoRA（开 CFG、多步）向 Turbo+LoRA 做轻量蒸馏（类似 LCM-LoRA 或 DMD 的思路）。
- 成本高（需要额外前向，甚至在线采样），只有在 8.1 和 8.2 不够时才考虑。

### 8.4 交付侧
- **LoRA 强度校准**：在 Turbo 上自动扫描 multiplier（0.6、0.8、1.0、1.2），结合第 3.2 节的指标推荐最佳强度，并写入交付元数据。
- 样例页同时展示 RAW（开 CFG）和 Turbo 两种结果，帮助判断问题出在 LoRA 本身还是迁移环节。

---

## 9. 防遗忘与正则（R1）

| 方法 | 做法 | 适用 |
| --- | --- | --- |
| **Prior preservation**（DreamBooth） | 用基座模型对类别提示词生成 100–200 张正则图，加入训练 | 角色或身份 LoRA，防止"所有人都长成同一张脸" |
| **差分输出保持**（DOP，参考 ai-toolkit） | 每 k 步对"类别提示词"分别跑 LoRA 和关闭 LoRA 的前向，约束两者输出接近 | 不需要正则图；成本是每 k 步一次额外前向 |
| **Caption dropout** | 见第 4.1 节 | 通用 |
| **Rank dropout / module dropout** | `lora.py` 已支持 | 小数据集；建议给出推荐值 |
| **正交或谱范数约束** | 约束 ‖BA‖ 的谱范数 | 防止权重爆炸；低优先级 |

DOP 的实现要点：在 `compute_loss` 中，当 `global_step % k == 0` 时，先用 `network.set_multiplier(0)` 跑一次无梯度前向得到 `pred_base`，再加一项 `λ · MSE(pred_lora, pred_base)`，其中输入使用类别提示词的 embed（需要预先缓存）。

---

## 10. 显存与吞吐（T1–T5）

### 10.1 快速优化（T1，P0）
针对当前典型配置：

| 项 | 现状 | 建议 | 说明 |
| --- | --- | --- | --- |
| `use_pinned_memory_for_block_swap` | false | **true**（内存 ≥ 64GB 时） | block swap 的 H2D 拷贝在 pinned memory 下带宽约为 2 倍，并能真正与计算异步重叠。16 块 swap 时这很可能是主要瓶颈 |
| `cuda_allow_tf32` | false | true | LoRA 分支和部分 fp32 运算可以受益；bf16 主路径不受影响 |
| `cuda_cudnn_benchmark` | false | 保持 false | 对 DiT 收益很小，形状变化时反而有开销 |
| DataLoader | 没有 `pin_memory` | 增加 `pin_memory=True`，`prefetch_factor=2–4` | 数据集返回的缓存张量拷贝到 GPU 时更快 |
| `gradient_checkpointing_cpu_offload` | true | 显存允许时关闭 | 激活卸载会占用 PCIe 带宽，与 block swap 争抢 |
| `max_data_loader_n_workers` | 2 | 2–4 | 在 Windows 上配合 `persistent_workers`（已开启） |

建议在 UI 中增加"**吞吐自检**"：训练开始 20 步后，输出每步耗时分解（数据加载、前向、反向、swap 等待、优化器），并依据结果自动给出上述建议。

### 10.2 预览加速（T2）
- **预量化 Turbo 缓存**：首次运行时把量化后的 Turbo（FP8 或 INT8）以 `sha256(源文件+量化参数)` 为键写入 `.runtime/cache/`，之后直接 mmap 加载，免去 M2 模式每次都要重新量化的开销。UI 已有 `krea2_turbo_int8_path` / `fp8_path` 字段，可以自动填充。
- **异步预览进程**：保存检查点后由独立进程（或第二张 GPU）加载 LoRA 生成样例，训练进程不暂停。单卡时可以设为"仅在训练结束后批量生成"，节省全程的切换开销。
- **采样提示词的 embed 缓存**：已在启动时编码（`process_sample_prompts`），可以跨任务复用，以提示词哈希为键。

### 10.3 解除互斥（T3）
- **Turbo 与 block swap**：根本原因是 offloader 持有 CPU 端的主权重副本，外部替换权重时它看不到。方案：给 offloader 增加 `swap_master_weights(state_dict)` 接口，直接替换 CPU 主副本（M1：在两套 CPU 副本之间切换指针；M2：流式写入），再触发 `prepare_block_swap_before_forward()`。
- **ConvRot 与 Turbo**：`load_krea2_dit_state_dict` 已支持量化路径，需要把 ConvRot 量化器接入 Turbo 和 RAW 的权重暂存；配合 T2 的预量化缓存，可以避免每次预览都重做 Hadamard 旋转。

### 10.4 让 compile 生效（T4）
- 当前在 ConvRot 或 block swap 下，Linear 被排除在 compile 之外，整体收益有限。
- 用 `torch.library.custom_op` 注册 `convrot_int8_linear` 的前向和反向，并提供 `register_fake`（形状推导），这样 dynamo 可以把它视为不透明算子，block 内其余的 RMSNorm、RoPE、调制、残差和 SwiGLU 部分都能融合。
- 预期收益：非 GEMM 部分的显存访问开销显著下降，整体速度 +15–30%（需实测）。
- 配合第 4.2 节的桶合并，减少重编译次数；`compile_dynamic=auto` 时注意设置 `cache_size_limit`。

### 10.5 序列与注意力（T5）
- 模型内部把序列 pad 到 256 的倍数；`call_dit` 又把文本 pad 到 batch 内的最大长度。batch=1 时浪费有限；batch>1 时建议：
  - 在同一个桶内按文本长度二级排序；
  - 或者直接走 varlen（`cu_seqlens`，flash-attn 2/3），彻底去掉 padding 计算。代码注释提到"image-first，有效 token 为连续前缀"，已具备 varlen 的前提。
- `imgpos`、`txtmask` 等张量每步都在 Python 中重新构造，可以按 `(h, w, max_len)` 做 LRU 缓存（收益很小但实现零成本）。
- SageAttention 主要面向推理，反向支持有限，**训练中不建议使用**。

### 10.6 LoRA 计算融合
- 264 个 LoRA 分支各自产生两次小 GEMM 和 dropout 等零碎 kernel。可以考虑：
  - 对 wq/wk/wv（或 gate/up）的 LoRA 做 **QKV 融合**：把三个 down 矩阵拼成一个 GEMM；
  - 用 compile 融合 LoRA 分支与 dropout、scale 运算。
- 在 FP8 硬件（Ada/Hopper）上评估 torchao 的 `Float8Linear`，让 LoRA 分支的计算也走 FP8（风险：小 rank 下精度不稳定，需要验证）。

---

## 11. 平台工程（Training Studio）

### 11.1 自动超参推荐（P1）
输入：图片数、目标类型（风格、角色、概念）、GPU 型号和显存、内存大小。
输出：rank、alpha、学习率、epoch 数和重复次数、量化方式（3090 选 ConvRot，4090 或 Hopper 选 FP8）、`blocks_to_swap`、是否开启 pinned memory、目标预设。

- 规则表起步，例如"有效步数 ≈ 图片数 × 重复次数 × epoch，目标范围 1500–3000"。
- 之后用历史任务的元数据，加上训练师最终选中的 epoch，作为隐式标签，逐步拟合推荐模型。

### 11.2 扫参与实验管理（P2）
- 在现有任务队列上增加"实验组"：选择 1–2 个维度（例如学习率 × rank，或预设 × mu_offset），自动派生子任务。
- 子任务共享同一份 latent 和文本缓存（只读引用），不重复缓存。
- 结果页用第 3.2 节的指标排序，并按"相同提示词、相同 seed"做网格对比。

### 11.3 可复现清单（P1）
每个任务输出 `manifest.json`，包含：代码 commit（含 vendor 子模块）、基座模型哈希、数据集文件列表与哈希、完整 CLI 参数、环境锁文件哈希、GPU、驱动和 CUDA 版本。交付给客户的 safetensors 元数据中写入 manifest 摘要。

### 11.4 异常检测与自愈（P1）
- 检测 NaN 或 Inf loss、loss 尖峰（超过滑动均值 + 5σ）以及梯度裁剪长期饱和：自动暂停，并回滚到上一个状态，同时把学习率降为 0.5 倍（可配置）。
- 显存 OOM：自动把 `blocks_to_swap` 加 4 后重试一次。
- 磁盘：状态目录的保留策略（已有）加上剩余空间预警。

### 11.5 交付链路
- 交付页展示：推荐 epoch、EMA 版本、推荐强度（第 8.4 节）、触发词和推荐提示词模板。
- 可选导出 ComfyUI 格式的 LoRA（参考仓库中 `convert_*_to_comfy.py` 的做法，为 Krea 2 补充一个转换器）。

---

## 12. 实验规范

每一项算法改动在合入默认配置之前，必须满足：

1. **固定基准集**：至少 3 个代表性数据集（风格、角色、概念各 1 个，每个 20–60 张），固定在 `training-archives/benchmarks/`。
2. **对照**：基线和改动只差一个变量；每组至少 2 个 seed。
3. **判定**：第 3 节的指标中，主指标显著改善（超过 seed 间方差的 2 倍），基座保持指标不下降超过 3%；再加上盲评，由训练师从两组样例中二选一，次数 ≥ 20。
4. **成本记录**：每步耗时、峰值显存、峰值内存。
5. **结论归档**：写入 `docs/experiments/YYYYMMDD-<name>.md`，包括配置、曲线、样例拼图和结论。

---

## 13. 分阶段路线图

```mermaid
flowchart LR
    P0["P0 · 1–2 周<br/>度量 + 快速提速"] --> P1["P1 · 2–4 周<br/>低风险质量提升"]
    P1 --> P2["P2 · 4–8 周<br/>结构与系统改造"]
    P2 --> P3["P3 · 研究性"]
```

### P0（1–2 周）：先度量、先提速
- [ ] E1 固定验证 loss（含分 σ 段）→ TensorBoard 与 UI 曲线
- [ ] E2 自动指标（SigLIP、DINOv2）接入样例页，并给出"推荐 epoch"
- [ ] T1 pinned memory、TF32、DataLoader 预取；吞吐自检面板
- [ ] 建立第 12 节的基准集，跑出基线

**验收**：基线指标入库；kana_k2 同配置每步耗时下降 ≥ 10%。

### P1（2–4 周）：低风险质量提升
- [ ] A1 在线 EMA + post-hoc EMA 按钮
- [ ] A2 目标预设（风格、角色、长训、轻量）+ 分块学习率
- [ ] L1 `compute_loss` 覆盖：Huber、Min-SNR、样本权重；masked loss 对 Krea 2 开放
- [ ] K1-a / K1-b Turbo LoRA 训练混合 + Turbo σ 点混采
- [ ] T2 预量化 Turbo 缓存 + 训练后批量预览模式
- [ ] O1 学习率调度默认改为 warmup + WSD；Schedule-Free 作为选项
- [ ] P1 可复现清单 + 异常检测

**验收**：在基准集上，Turbo 交付样例的主指标相对基线显著改善，且没有带来额外的每步耗时。

### P2（4–8 周）：结构与系统改造
- [ ] A3 rsLoRA、T-LoRA、DoRA（处理量化基座）、LoRA-GA
- [ ] R1 DOP 或 prior preservation
- [ ] T3 解除 Turbo 与 block swap、ConvRot 与 Turbo 的互斥
- [ ] T4 ConvRot `custom_op` + compile
- [ ] 多尺度 latent 缓存、双轨标注
- [ ] 11.1 自动超参 v1，11.2 扫参实验组

### P3（研究性）
- [ ] K2 Turbo 一致性或蒸馏辅助损失
- [ ] T5 varlen 注意力、批次打包；LoRA QKV 融合；FP8 LoRA 计算
- [ ] B-LoRA 式内容与风格 block 分析；自适应 rank 分配
- [ ] 偏好优化（Diffusion-DPO 或奖励模型微调）：用训练师在样例页的"选择/淘汰"记录作为偏好数据，对 LoRA 做后训练

---

## 14. 风险与注意事项

| 风险 | 说明 | 缓解 |
| --- | --- | --- |
| 改动 vendor 代码后难以同步上游 | musubi-tuner 更新频繁 | 优先在 `Krea2NetworkTrainer` 子类和钩子中实现；必须改 `trainer_base` 时，以独立 patch 方式维护（参考仓库中的 `patching/` 目录） |
| 量化基座与 DoRA、PiSSA 冲突 | 需要基座的精确权重或范数 | DoRA 预先计算范数；PiSSA 只用于 bf16 基座，量化场景改用 LoRA-GA |
| 加权损失导致学习率需要重调 | 不同加权方式的有效学习率不同 | 加权后按均值归一化（见第 5.2 节代码）；预设中绑定学习率 |
| Turbo 混合训练使 RAW 表现下降 | 以 RAW 推理为主的用户会受影响 | 混合比例 p 可调，默认 0；交付样例同时展示 RAW 和 Turbo |
| 自动指标与人工审美不一致 | CLIP 类指标有偏差 | 指标只用于推荐，最终由训练师选择；把人工选择记录下来，用于校准指标 |
| pinned memory 占满内存 | 大模型加 swap 时内存紧张 | 根据可用内存自动决定，UI 中给出提示 |

---

## 附录 A：关键代码入口

| 改动 | 建议位置 |
| --- | --- |
| 验证 loss、EMA、DOP | `Krea2NetworkTrainer`：`on_train_start` / `on_after_step` / `compute_loss`（基类钩子定义在 [trainer_base.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/training/trainer_base.py#L1280-L1370)） |
| Turbo σ 点混采、mu_offset | `sample_timesteps` 中 `krea2_shift` 分支（[trainer_base.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/training/trainer_base.py#L658-L669)），或在子类中覆盖 `get_noisy_model_input_and_timesteps` |
| Turbo LoRA 训练混合 | [krea2_train_network.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/krea2_train_network.py) 中的 `_build_turbo_lora_network`，以及 `call_dit` 前设置 multiplier |
| rsLoRA、DoRA、T-LoRA | [networks/lora.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/networks/lora.py)（`LoRAModule.forward` 和 `create_network` 的参数解析） |
| 目标预设 | [lora_krea2.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/networks/lora_krea2.py) + `training-ui` 中的 `NetworkPanel.vue` |
| pin_memory、prefetch | `_build_optimizer_and_dataloader`（[trainer_base.py](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/vendor/musubi-tuner/src/musubi_tuner/training/trainer_base.py#L1773-L1780)） |
| compile 与 ConvRot | `compile_transformer` + `krea2_utils` 中的 ConvRot Linear 实现 |
| UI 字段与帮助 | `training-ui/frontend/src/features/*`、`components/forms/field-help.ts`、[architectures.json](file:///c:/Users/rby20/Desktop/Anima-Standalone-Trainer/training-ui/architectures.json) |

## 附录 B：参考文献

- Esser et al., 2024. *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*（SD3，logit-normal 采样、分辨率相关偏移）
- Hang et al., 2023. *Efficient Diffusion Training via Min-SNR Weighting Strategy*
- Khrapov et al., 2024. *Improving Diffusion Models's Data-Corruption Resistance using Scheduled Pseudo-Huber Loss*
- Karras et al., 2024. *Analyzing and Improving the Training Dynamics of Diffusion Models*（EDM2，post-hoc EMA）
- Hu et al., 2021. *LoRA*；Hayou et al., 2024. *LoRA+*；Kalajdzievski, 2023. *rsLoRA*
- Liu et al., 2024. *DoRA: Weight-Decomposed Low-Rank Adaptation*
- Meng et al., 2024. *PiSSA*；Wang et al., 2024. *LoRA-GA*
- Soboleva et al., 2025. *T-LoRA: Single Image Diffusion Model Customization Without Overfitting*
- Frenkel et al., 2024. *Implicit Style-Content Separation using B-LoRA*
- Ruiz et al., 2023. *DreamBooth*（prior preservation）
- Tong et al., 2023. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport*
- Mishchenko & Defazio, 2023. *Prodigy*；Defazio et al., 2024. *The Road Less Scheduled*（Schedule-Free）
- Hu et al., 2024. *MiniCPM*（WSD 学习率调度）
- Luo et al., 2023. *LCM-LoRA*；Yin et al., 2024. *DMD / DMD2*（蒸馏与一致性）
- Wallace et al., 2024. *Diffusion Model Alignment Using Direct Preference Optimization*（Diffusion-DPO）
