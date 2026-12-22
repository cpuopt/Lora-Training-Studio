# LoRA Training Studio

**English** · [简体中文](README_zh.md)

A browser-based workspace for managing image datasets, training LoRAs, generating images, and comparing samples on Windows and Linux.

![Split sample preview](docs/screenshots/samples.png)

## Quick start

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

Open the URL printed by the launcher and set a password on your first visit.

## Features

### Workspace

- Job creation, cloning, search, architecture filters, deletion, and training queue
- Environment setup and checks, CUDA version selection, Triton checks, and GPU tensor benchmarks
- Job folders, log cleanup, template resets, and training intensity targets
- Model paths, password protection, training log language, themes, custom backgrounds, and focal point controls

### Models and adapters

- Anima · LoRA, LoHa, LoKr, DoRA, DoKr, and full fine-tuning
- Krea 2 · RAW training, LoRA, LoKR, and RAW / Turbo sampling
- MOSS-Image · Base / SFT, LoRA, LoHa, and LoKr
- Lumina · LoRA training and generation scripts
- Layer selection, per-layer rank / alpha / factor, parameter estimates, LoRA+, and dropout

### Datasets

- Server directories, folder uploads, ZIP / 7z imports, file search, and image and caption previews
- Missing caption checks, orphaned TXT file filters, caption segments, and processed prompt previews
- Multiple datasets and subsets, repeats, per-epoch sampling, and LBAI training intensity estimates
- Aspect ratio buckets, progressive resolution, and trigger word metadata
- Multiline captions, separate tag and prose sections, prefixes, suffixes, tag shuffling, and caption / tag dropout

### Batch tagging and captioning

- EVA02 Booru tagging, character and general tag thresholds, and GPU inference
- VLM captions, Booru tag context, and combined tagging and captioning
- Codex App Server and agy ACP (both can use the signed-in account’s subscription quota)
- OpenAI-compatible APIs, custom providers, model selection, and reasoning effort
- Prompt presets, placeholders, output formats, queue concurrency, progress tracking, and processing history

### Training and resuming

- Training timeline, learning rate curves, warmup, checkpoint schedules, and gradient accumulation
- AdamW, AdamW8bit, Adafactor, Muon, learning rate schedulers, and timestep sampling
- Weight initialization, state saving, full and weights-only resume, automatic resume, and checkpoint branches

### Performance and memory

- Mixed precision, dynamic scaled FP8, ConvRot INT8, and experimental ConvRot LoRA fusion
- Torch Compile, TF32, SDPA, Flash Attention, and Sage Attention
- Latent and text embedding caches, gradient checkpointing, activation offloading, block swapping, and H2D-only transfers
- Windows VRAM Guard and automatic block swap increases on Krea 2 CUDA OOM
- GPU allocation, DDP, FSDP, DeepSpeed ZeRO, tensor and sequence parallelism, and microbatch diagnostics

### Prompts and generation

- Prompt cards, global negative prompts, sampling presets, seeds, samplers, and schedulers
- Training previews, standalone generation, checkpoint selection, adapter strength, VAE decoding, multi-GPU sampling, and model loading and unloading

### Samples and outputs

- Prompt groups, epoch switching, split previews, star ratings, filters, sorting, and per-job view preferences
- Side-by-side comparison, synchronized zoom and pan, image parameters, copying, and deletion
- Output search, checkpoint downloads, and Safetensors metadata inspection and selective removal

### Monitoring and diagnostics

- CPU, RAM, GPU, VRAM allocation traces, PCIe throughput, temperature, and power
- Live logs, warning and error filters, milestones, log export, and TensorBoard
- Light and detailed profiling, step and block timings, event timelines, resolution bucket comparisons, P50 / P95, and CSV export

## Architecture overview

```mermaid
flowchart TD
    UI["Training Studio · Vue 3 / Pinia"] --> API["Express · Jobs, queues, and processes"]
    API --> ENV["Environment manager · uv and lockfiles"]
    API --> JOB["Job directory · Configuration, dataset references, and prompts"]
    JOB --> N["Anima / Lumina · Native training scripts"]
    JOB --> K["Krea 2 · Musubi Tuner"]
    JOB --> M["MOSS-Image · sd-scripts"]
    ENV -.Python.-> N
    ENV -.Python.-> K
    ENV -.Python.-> M
    N --> OUT["Outputs · Weights, samples, and logs"]
    K --> OUT
    M --> OUT
    OUT --> REVIEW["Sample comparison and checkpoint selection"]
```

## Screenshots

*Screenshots show a demo job, sample images, and simulated training logs.*

### Training timeline

![Training timeline](docs/screenshots/training.png)

### Training console

![Training console](docs/screenshots/console.png)

### Side-by-side comparison

![Side-by-side comparison](docs/screenshots/compare.png)

## Credits and license

- [gazingstars123/Anima-Standalone-Trainer](https://github.com/gazingstars123/Anima-Standalone-Trainer) · [Upstream commit 8cc2c08](https://github.com/gazingstars123/Anima-Standalone-Trainer/commit/8cc2c08ad8e8ba8e3b9a8c99ab64872dc200a4ae)
- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts)
- [Musubi Tuner · Version and patches](vendor/MUSUBI_VERSION.json)
- [sd-scripts · Version and patches](vendor/SD_SCRIPTS_VERSION.json)
- [Project license](LICENSE.md)
