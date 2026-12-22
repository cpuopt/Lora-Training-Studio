# LoRA Training Studio

[English](README.md) · **简体中文**

适用于 Windows 和 Linux 的图像模型训练工作台，支持在浏览器中管理数据集、训练 LoRA、生成图片和对比样例。

![样例分栏预览](docs/screenshots/samples.png)

## 第一次运行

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

打开启动器显示的地址，首次访问时设置密码。

## 功能列表

### 工作台

- 任务新建、复制、搜索、架构筛选、删除、训练队列
- 环境安装与检测、CUDA 版本选择、Triton 检测、GPU 张量性能测试
- 任务目录、日志清理、模板配置重置、训练强度估算目标管理
- 模型路径、访问密码、训练日志语言、界面主题、自定义背景与焦点位置

### 底模与适配器

- Anima · LoRA、LoHa、LoKr、DoRA、DoKr、全量微调
- Krea 2 · RAW 训练、LoRA、LoKR、RAW / Turbo 采样
- MOSS-Image · Base / SFT、LoRA、LoHa、LoKr
- Lumina · LoRA 训练与生成脚本
- 分层训练、Rank / Alpha / Factor 配置、参数量估算、LoRA+、Dropout

### 数据集

- 服务器目录绑定、文件夹上传、ZIP / 7z 导入、文件搜索、图片与标注预览
- 缺失标注检查、孤立 TXT 筛选、标注分段与处理后提示词预览
- 多数据集与子集、重复次数、按轮采样、LBAI 训练强度估算
- 宽高比分桶、渐进分辨率、触发词元数据
- 多行标注、标签与自然语言分段、前后缀、标签打乱、Caption / Tag Dropout

### 批量打标

- EVA02 Booru 标签、角色与普通标签阈值、GPU 推理
- VLM 自然语言描述、Booru 标签上下文、标签与描述联合生成
- Codex App Server、agy ACP（均可使用已登录账号的订阅额度）
- OpenAI 兼容 API、自定义提供商、模型选择、推理强度
- 提示词预设、占位符、输出格式、队列并发、进度监控、处理记录

### 训练与续训

- 训练时间线、学习率曲线、预热、保存计划、梯度累积
- AdamW、AdamW8bit、Adafactor、Muon、学习率调度器、时间步采样
- 权重初始化、状态保存、完整续训、仅权重续训、自动恢复、检查点分支树

### 性能与显存优化

- 混合精度、Dynamic Scaled FP8、ConvRot INT8、实验性 ConvRot LoRA 融合
- Torch Compile、TF32、SDPA、Flash Attention、Sage Attention
- 潜变量与文本编码缓存、梯度检查点、激活卸载、Block Swap、H2D-only Block Swap
- Windows VRAM Guard、Krea 2 显存不足时自动增加交换层数
- 多 GPU 分配、DDP、FSDP、DeepSpeed ZeRO、张量并行、序列并行、微批次诊断

### 提示词与生成

- 提示词卡片、全局负面提示词、采样参数模板、种子、采样器与调度器
- 训练中采样、独立生成、权重选择、适配器强度、VAE 解码、多 GPU 采样、模型驻留与卸载

### 样例与训练产出

- 提示词分组、轮次切换、分栏预览、星级评分、筛选、排序、按任务保存视图偏好
- 多图对比、同步缩放与平移、图片参数、复制与删除
- 产出搜索、检查点下载、Safetensors 元数据查看与选择性移除

### 监控与诊断

- CPU、内存、GPU、显存分配追踪、PCIe 吞吐量、温度与功耗
- 实时日志、警告与错误筛选、关键节点、日志导出、TensorBoard
- 轻量与详细性能记录、逐步与逐块计时、事件时间线、分辨率桶对比、P50 / P95、CSV 导出

## 架构总览

```mermaid
flowchart TD
    UI["训练工作台 · Vue 3 / Pinia"] --> API["Express · 任务、队列与进程"]
    API --> ENV["环境管理器 · uv 与依赖锁"]
    API --> JOB["任务目录 · 配置、数据集引用、提示词"]
    JOB --> N["Anima / Lumina · 仓内训练脚本"]
    JOB --> K["Krea 2 · Musubi Tuner"]
    JOB --> M["MOSS-Image · sd-scripts"]
    ENV -.提供解释器.-> N
    ENV -.提供解释器.-> K
    ENV -.提供解释器.-> M
    N --> OUT["训练产出 · 权重、样例与日志"]
    K --> OUT
    M --> OUT
    OUT --> REVIEW["样例对比与权重选择"]
```

## 界面截图

*截图使用演示任务、示例图片和模拟训练日志。*

### 训练时间线

![训练时间线](docs/screenshots/training.png)

### 训练控制台

![训练控制台](docs/screenshots/console.png)

### 多图对比

![多图对比](docs/screenshots/compare.png)

## 项目来源与许可

- [gazingstars123/Anima-Standalone-Trainer](https://github.com/gazingstars123/Anima-Standalone-Trainer) · [上游提交 8cc2c08](https://github.com/gazingstars123/Anima-Standalone-Trainer/commit/8cc2c08ad8e8ba8e3b9a8c99ab64872dc200a4ae)
- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)
- [Musubi Tuner · 版本与补丁](vendor/MUSUBI_VERSION.json)
- [sd-scripts · 版本与补丁](vendor/SD_SCRIPTS_VERSION.json)
- [项目许可证](LICENSE.md)
