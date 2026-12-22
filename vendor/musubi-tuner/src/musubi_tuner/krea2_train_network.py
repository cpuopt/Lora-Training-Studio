"""LoRA training for Krea 2 (K2). Phase 4: minimal trainable loop.

Implements the architecture-specific hooks of the shared NetworkTrainer for K2:
build/load the single-stream MMDiT, reuse the Qwen-Image VAE, and run flow-matching
in K2's token space (replicating sampling.prepare batched, with varlen text padding).

Wired: bf16 + gradient checkpointing, sample generation during training (text-to-image,
optional CFG), dynamic scaled fp8 for the DiT (--fp8_base --fp8_scaled), block swap
(--blocks_to_swap, CPU offloading of the main blocks), and torch.compile of the main
blocks (--compile).
"""

import argparse
import gc
import itertools
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from safetensors import safe_open
from typing import Optional

import torch
from musubi_tuner.training.perf_recorder import perf
import torch.nn.functional as F
from accelerate import Accelerator
from safetensors.torch import load_file
from tqdm import tqdm
from einops import rearrange, repeat

from musubi_tuner.dataset.architectures import ARCHITECTURE_KREA2, ARCHITECTURE_KREA2_FULL
from musubi_tuner.hv_train_network import (
    DiTOutput,
    NetworkTrainer,
    clean_memory_on_device,
    load_prompts,
    setup_parser_common,
    read_config_from_file,
)
from musubi_tuner.krea2 import krea2_utils
from musubi_tuner.krea2 import krea2_sampling
from musubi_tuner.networks import lora_krea2
from musubi_tuner.qwen_image import qwen_image_utils
from musubi_tuner.utils import model_utils

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _empty_host_cache():
    fn = getattr(getattr(torch, "_C", None), "_host_emptyCache", None)
    if fn is not None:
        try:
            fn()
        except Exception:
            pass


def _configure_windows_vram_guard(device=None):
    """Cap PyTorch's CUDA allocator below physical VRAM on Windows WDDM.

    Windows WDDM silently falls back to shared system RAM over PCIe instead of returning
    OOM to cudaMalloc, preventing PyTorch's caching allocator from reclaiming unused
    segments. Capping the process fraction forces internal GC before WDDM evicts hot
    training segments into shared memory.

    Modes (via K2_VRAM_GUARD_MODE):
      - "auto" (default): min(max_percent / 100, (free - reserve_mb) / total); never
        clamps upward above available VRAM.
      - "custom": uses max_percent / 100 directly (with a warning if above free - reserve).
      - "off": disables capping.
    """
    if sys.platform != "win32" or os.environ.get("K2_DISABLE_VRAM_CAP") == "1":
        return None
    if not torch.cuda.is_available():
        return None
    try:
        idx = torch.cuda.current_device() if device is None else torch.device(device).index
        if idx is None:
            idx = torch.cuda.current_device()
        override = os.environ.get("K2_CUDA_MEMORY_FRACTION")
        mode = os.environ.get("K2_VRAM_GUARD_MODE", "auto").strip().lower()
        if override:
            mode = "custom"
            max_fraction = max(0.25, min(0.98, float(override)))
        else:
            max_percent = float(os.environ.get("K2_VRAM_GUARD_MAX_PERCENT", "92"))
            max_fraction = max(0.25, min(0.98, max_percent / 100.0))
        if mode == "off":
            logger.info("Windows WDDM VRAM guard: disabled by configuration")
            return None
        if mode not in ("auto", "custom"):
            logger.warning("Windows WDDM VRAM guard: unknown mode %r, falling back to auto", mode)
            mode = "auto"

        reserve_mb = max(0.0, float(os.environ.get("K2_VRAM_GUARD_RESERVE_MB", "512")))
        reserve_bytes = int(reserve_mb * 1024**2)
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        if total_bytes <= 0:
            return None

        if mode == "auto":
            safe_bytes = free_bytes - reserve_bytes
            if safe_bytes <= 0:
                logger.warning(
                    "Windows WDDM VRAM guard: startup free VRAM (%.2f GiB) is not above reserve (%.0f MiB); "
                    "please close other GPU applications or increase blocks_to_swap. Skipping allocator cap.",
                    free_bytes / 2**30,
                    reserve_mb,
                )
                return None
            fraction = min(max_fraction, safe_bytes / total_bytes)
            if safe_bytes < total_bytes * 0.5:
                logger.warning(
                    "Windows WDDM VRAM guard: low startup free VRAM (%.2f / %.2f GiB); capping allocator to "
                    "%.2f GiB (%.1f%%). Free other GPU applications or increase blocks_to_swap if OOM occurs.",
                    free_bytes / 2**30,
                    total_bytes / 2**30,
                    total_bytes * fraction / 2**30,
                    fraction * 100.0,
                )
        else:
            fraction = max_fraction
            available_after_reserve = max(0, free_bytes - reserve_bytes)
            if total_bytes * fraction > available_after_reserve:
                logger.warning(
                    "Windows WDDM VRAM guard (custom): configured cap %.2f GiB (%.1f%%) exceeds startup free VRAM "
                    "minus %.0f MiB reserve (%.2f GiB); WDDM may still spill to shared memory under pressure.",
                    total_bytes * fraction / 2**30,
                    fraction * 100.0,
                    reserve_mb,
                    available_after_reserve / 2**30,
                )

        torch.cuda.set_per_process_memory_fraction(fraction, idx)
        logger.info(
            "Windows WDDM VRAM guard (%s): capped PyTorch CUDA allocator on cuda:%d to %.1f%% "
            "(%.2f / %.2f GiB; startup free %.2f GiB, reserve %.0f MiB)",
            mode,
            idx,
            fraction * 100.0,
            total_bytes * fraction / 2**30,
            total_bytes / 2**30,
            free_bytes / 2**30,
            reserve_mb,
        )
        return fraction
    except Exception as exc:
        logger.warning("Failed to configure Windows WDDM VRAM guard: %s", exc)
        return None


@contextmanager
def offload_for_vae(model, device, enabled, *, park_raw=False):
    """Park frozen DiT parameters without changing block-swap ownership or adapter identity."""
    if not enabled or torch.device(device).type != "cuda":
        yield
        return

    offloader = getattr(model, "offloader", None)
    excluded = set()
    if offloader is not None and getattr(model, "blocks_to_swap", 0):
        if hasattr(offloader, "is_stream"):
            offloader.copier.sync()
            # Streaming weights alias CPU masters or reusable GPU ring slots.
            for i, block in enumerate(model.blocks):
                if offloader.is_stream[i]:
                    excluded.update(id(p) for p in block.parameters())
        else:
            for index in list(offloader.futures):
                offloader.wait_for_block(index)
    torch.cuda.synchronize(device)
    parked = []
    buffers = []
    release_ring = park_raw and getattr(offloader, "ring_param", None) is not None
    label = "RAW -> Turbo" if park_raw else "VAE decode"
    try:
        with torch.inference_mode(False), torch.no_grad():
            if release_ring:
                # Rebind streamed layers to their CPU masters before releasing GPU slots.
                for i in offloader.stream_idx:
                    offloader._bind(i, offloader.cpu_master[i])
                offloader.ring_param = offloader.ring_flat = None
                offloader.in_slot = [None] * offloader.B
                if hasattr(offloader.copier, "release_staging"):
                    offloader.copier.release_staging()
                excluded.clear()
            if park_raw:
                for module in model.modules():
                    for name, buf in module.named_buffers(recurse=False):
                        if buf.is_cuda:
                            buffers.append((module, name, buf.device))
                            module._buffers[name] = buf.cpu()
            for param in model.parameters():
                if param.requires_grad or not param.is_cuda or id(param) in excluded:
                    continue
                original = param.device
                param.data = param.data.cpu()
                parked.append((param, original))
        clean_memory_on_device(device)
        if park_raw:
            _empty_host_cache()
        logger.info("%s: parked %.2f GiB of frozen DiT weights on CPU", label, sum(p.nbytes for p, _ in parked) / 2**30)
        yield
    finally:
        perf.stage("restore_raw" if park_raw else "restore_dit")
        with torch.inference_mode(False), torch.no_grad():
            for param, original in parked:
                param.data = param.data.to(original)
            for module, name, original in buffers:
                module._buffers[name] = module._buffers[name].to(original)
            if release_ring:
                model.prepare_block_swap_before_forward()
        logger.info("%s: restored DiT weights", label)


class Krea2NetworkTrainer(NetworkTrainer):
    def train(self, args):
        perf.start(torch.cuda, "init")
        _configure_windows_vram_guard()
        # Resolve the target before building the dataloader and LR scheduler.
        # Keep the caller's configuration in cumulative epochs.
        args = argparse.Namespace(**vars(args))
        self.resume_epoch_offset = self.resume_step_offset = 0
        self._resume_weights = None
        self._resume_lineage = {}
        weights_only = getattr(args, "resume_mode", "full") == "weights"
        if weights_only and (not args.resume or args.resume_from_huggingface or args.network_weights):
            raise ValueError("仅权重续训需要一个本地续训来源，不能同时指定 network_weights。")
        if args.resume:
            if args.resume_from_huggingface and args.max_train_epochs is not None:
                raise ValueError("请先将远程续训状态和对应权重下载到本地，以确认已完成的轮数。")
        if args.resume and not args.resume_from_huggingface:
            state = Path(args.resume)
            checkpoint = state if state.is_file() else state.with_name(state.name.removesuffix("-state") + ".safetensors")
            if not weights_only and not state.is_dir():
                raise ValueError("完整续训需要指定训练状态目录。")
            metadata = {}
            if checkpoint.is_file():
                with safe_open(checkpoint, framework="pt", device="cpu") as f:
                    metadata = f.metadata() or {}
                self.resume_epoch_offset = int(metadata.get("ss_epoch", 0))
                self.resume_step_offset = int(metadata.get("ss_steps", 0))
                self._resume_lineage = {
                    "krea2_parent_checkpoint": checkpoint.name,
                    "krea2_resume_mode": "weights" if weights_only else "full",
                }
                if metadata.get("sshs_model_hash"):
                    self._resume_lineage["krea2_parent_hash"] = str(metadata["sshs_model_hash"])
                if metadata.get("ss_output_name"):
                    self._resume_lineage["krea2_parent_output_name"] = str(metadata["ss_output_name"])
            if weights_only:
                if not {"ss_epoch", "ss_steps"} <= metadata.keys() or min(self.resume_epoch_offset, self.resume_step_offset) < 0:
                    raise ValueError(f"仅权重续训需要包含 ss_epoch 和 ss_steps 的检查点：{checkpoint}")
                # Prefer the FP32 training copy when a state directory was selected.
                self._resume_weights = state / "model.safetensors" if state.is_dir() else checkpoint
                if not self._resume_weights.is_file():
                    raise ValueError(f"找不到训练权重：{self._resume_weights}")
                # Keep the source state protected from automatic retention cleanup.
                args.resume = str(checkpoint.with_name(checkpoint.stem + "-state"))
            if args.max_train_epochs is not None:
                if not metadata.get("ss_epoch") or self.resume_epoch_offset < 0:
                    raise ValueError(f"无法确认已完成的轮数，请检查续训状态对应的权重及 ss_epoch 字段：{checkpoint}")
                target = args.max_train_epochs
                if target <= self.resume_epoch_offset:
                    logger.warning("已完成 %d 轮，已达到目标 %d 轮，跳过训练。", self.resume_epoch_offset, target)
                    return
                args.max_train_epochs = target - self.resume_epoch_offset
                logger.info("Krea 2 已完成 %d 轮，目标 %d 轮，本次训练 %d 轮。",
                            self.resume_epoch_offset, target, args.max_train_epochs)
            if not (self.resume_epoch_offset or self.resume_step_offset):
                logger.warning("No cumulative epoch/step metadata for %s; using a separate output name", state)
                import uuid
                args.output_name += "-resume-" + uuid.uuid4().hex[:8]
            logger.info("Krea 2 resume: completed %d epochs, %d steps",
                        self.resume_epoch_offset, self.resume_step_offset)
        return super().train(args)

    def resume_from_local_or_hf_if_specified(self, accelerator, args):
        if self._resume_weights is not None:
            # The adapter was loaded before optimizer creation. Do not restore RNG or optimizer state.
            return False
        return super().resume_from_local_or_hf_if_specified(accelerator, args)

    def extra_metadata(self, args):
        meta = dict(super().extra_metadata(args) or {})
        if getattr(self, "_resume_lineage", None):
            meta.update(self._resume_lineage)
        return meta

    def __init__(self):
        super().__init__()
        self._resume_weights = None
        self._resume_lineage = {}
        self.vae_frame_stride = 1  # single image
        # M1 (resident) weight stashes for RAW-train / Turbo-sample. Both None when unused or
        # in M2 (per-validation streaming) mode; built lazily on the first sample step.
        # _turbo_stash holds the (fp8-quantized) Turbo weights; _raw_stash a one-time snapshot
        # of the RAW base weights to restore after sampling (the fp8 base is frozen for LoRA,
        # so a single snapshot stays valid for the whole run).
        self._turbo_stash = None
        self._raw_stash = None
        # --turbo_lora: second, frozen LoRANetwork composed on RAW (see _build_turbo_lora_network).
        self._turbo_lora_network = None

    # region model specific

    @property
    def architecture(self) -> str:
        return ARCHITECTURE_KREA2

    @property
    def architecture_full_name(self) -> str:
        return ARCHITECTURE_KREA2_FULL

    def handle_model_specific_args(self, args):
        self.dit_dtype = torch.bfloat16
        self._i2v_training = False
        self._control_training = False
        self.default_guidance_scale = 1.0  # K2 t2i, not used at train time
        # self.blocks_to_swap is set by the base trainer (handle_model_specific_args runs first).
        # K2 fp8 supports only the scaled (dynamic) path; plain --fp8_base alone would cast the
        # whole DiT (incl. norms) to fp8, which breaks. Require --fp8_scaled with --fp8_base.
        if args.fp8_base and not args.fp8_scaled:
            raise ValueError("Krea 2 fp8 supports only scaled fp8: pass --fp8_scaled together with --fp8_base.")
        # ConvRot int8 is an alternative base-weight quantization; one quantization at a time.
        if args.convrot_int8 and (args.fp8_base or args.fp8_scaled):
            raise ValueError("--convrot_int8 cannot be combined with --fp8_base/--fp8_scaled: choose one quantization.")
        # Turbo sampling would need the ConvRot quantizer threaded through the Turbo/RAW weight
        # stashes (load_krea2_dit_state_dict); not wired up yet.
        if args.convrot_int8 and args.turbo_dit:
            raise ValueError("--convrot_int8 is not supported together with --turbo_dit yet; omit one of them.")
        if args.convrot_int8_bwd == "int8" and not args.convrot_int8:
            raise ValueError("--convrot_int8_bwd int8 requires --convrot_int8.")
        if getattr(args, "convrot_lora_fusion", False) and (
            not args.convrot_int8 or args.network_module not in ("musubi_tuner.networks.lora_krea2", "networks.lora_krea2")
        ):
            raise ValueError("--convrot_lora_fusion requires --convrot_int8 and the Krea 2 LoRA network (not LoKr).")
        # RAW-train / Turbo-sample: the recommended K2 LoRA workflow is to train on the RAW
        # checkpoint and run inference on the distilled Turbo. --turbo_dit (a full separate
        # Turbo checkpoint) swaps the base weights to Turbo for sample generation (the trainee
        # LoRA stays hooked and applies on top automatically). --turbo_lora instead composes a
        # second, frozen LoRA network live on top of RAW, alongside the trainee LoRA -- built
        # eagerly in _build_network -- and never touches the base weights at all, so it is not
        # bound by --turbo_dit's block-swap restriction below (only mutual exclusion with
        # --turbo_dit itself, checked next).
        turbo_lora = getattr(args, "turbo_lora", None)
        if args.turbo_dit and turbo_lora:
            raise ValueError("--turbo_dit and --turbo_lora are mutually exclusive: choose one turbo source for sample generation.")
        if args.turbo_dit_cache and not args.turbo_dit:
            raise ValueError("--turbo_dit_cache (M1, resident Turbo weights) requires --turbo_dit.")
        # --turbo_dit swaps base weights from outside the model; the block-swap offloader's own
        # CPU master never sees that swap, producing a RAW/Turbo weight mix. --turbo_lora never
        # swaps weights (only composes a LoRA hook), so it is not restricted here.
        if args.turbo_dit and args.blocks_to_swap:
            raise ValueError(
                "--turbo_dit (Turbo sample generation) is not supported together with --blocks_to_swap: "
                "the block-swap offloader manages the base weights and an external swap would mix RAW/Turbo. "
                "Use Turbo sampling without block swap (VRAM permitting), or omit --turbo_dit to sample on RAW."
            )
        if (args.turbo_dit or turbo_lora) and not args.sample_prompts:
            logger.warning("--turbo_dit/--turbo_lora is set but --sample_prompts is not; Turbo is only used for sample generation.")

    def process_sample_prompts(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        sample_prompts: str,
    ):
        """Encode the sample prompts with Qwen3-VL up front, cache the embeds, free the encoder.

        Kept deliberately simple (text-to-image only): for each prompt and its optional
        negative prompt we store the varlen selected-layer hidden stack (valid tokens only),
        matching the training cache format, then drop the 4B encoder before training resumes.
        """
        device = accelerator.device

        assert args.text_encoder is not None, "--text_encoder is required for sample generation during training"
        logger.info(f"cache Text Encoder outputs for sample prompt: {sample_prompts}")
        prompts = load_prompts(sample_prompts)

        encoder = krea2_utils.load_krea2_text_encoder(args.text_encoder, dtype=torch.bfloat16, device=device)

        logger.info("Encoding sample prompts with Qwen3-VL")
        te_outputs = {}  # prompt str -> (valid_len, num_layers, hidden) on cpu
        with torch.no_grad():
            for prompt_dict in prompts:
                for p in [prompt_dict.get("prompt", ""), prompt_dict.get("negative_prompt", None)]:
                    if p is None or p in te_outputs:
                        continue
                    hiddens, mask = krea2_utils.get_krea2_prompt_embeds(encoder, [p])  # (1, seq, L, D), (1, seq)
                    embed = hiddens[0][mask[0]]  # gather valid tokens -> (valid_len, L, D), drops padding
                    te_outputs[p] = embed.to("cpu")

        del encoder
        gc.collect()
        clean_memory_on_device(device)

        sample_parameters = []
        for prompt_dict in prompts:
            prompt_dict_copy = prompt_dict.copy()
            prompt_dict_copy["krea2_vl_embed"] = te_outputs[prompt_dict.get("prompt", "")]
            negative_prompt = prompt_dict.get("negative_prompt", None)
            if negative_prompt is not None:
                prompt_dict_copy["negative_krea2_vl_embed"] = te_outputs[negative_prompt]
            sample_parameters.append(prompt_dict_copy)

        clean_memory_on_device(device)
        return sample_parameters

    def do_inference(
        self,
        accelerator,
        args,
        sample_parameter,
        vae,
        dit_dtype,
        transformer,
        discrete_flow_shift,
        sample_steps,
        width,
        height,
        frame_count,
        generator,
        do_classifier_free_guidance,
        guidance_scale,
        cfg_scale,
        image_path=None,
        control_video_path=None,
    ):
        """Architecture-dependent inference: K2 flow-matching Euler sampler with optional CFG.

        Replicates krea2_sampling.sample's core loop but with embeds taken from the cached
        sample parameters (no encoder) and the trainer's DiT + Qwen-Image VAE. CFG (standard
        uncond + scale*(cond-uncond)) is enabled when a negative prompt is present and cfg_scale > 1
        (musubi convention).
        RAW uses resolution-aware mu; Turbo uses fixed mu=1.15.
        """
        model = transformer  # SingleStreamDiT
        device = accelerator.device
        patch = model.config.patch
        compression = qwen_image_utils.VAE_SCALE_FACTOR  # Qwen-Image VAE: 8x

        # Standard CFG (uncond + scale*(cond-uncond)), enabled when cfg_scale > 1 — matches the
        # rest of musubi. The official Krea 2 "guidance" value maps as cfg_scale = guidance + 1
        # (official default guidance 4.5 -> cfg_scale 5.5).
        cfg = cfg_scale if cfg_scale is not None else 5.5
        do_cfg = do_classifier_free_guidance and cfg > 1.0

        # The latent grid is patchified in `patch`-sized blocks, so spatial dims must be
        # multiples of compression * patch. The base flow already rounds to 8; align to 16.
        align = compression * patch
        width = krea2_sampling.roundup(width, align, "width")
        height = krea2_sampling.roundup(height, align, "height")
        lat_h, lat_w = height // compression, width // compression

        def build_branch(embed):
            embed = embed.to(device=device, dtype=torch.bfloat16).unsqueeze(0)  # (1, seq, L, D)
            txtmask = torch.ones(1, embed.shape[1], device=device, dtype=torch.bool)
            return embed, txtmask

        txt, txtmask = build_branch(sample_parameter["krea2_vl_embed"])
        if do_cfg:
            untxt, untxtmask = build_branch(sample_parameter["negative_krea2_vl_embed"])

        # Seeded gaussian latent noise (generator already seeded by the base sampler).
        noise = torch.randn(1, model.config.channels, lat_h, lat_w, device=device, dtype=torch.bfloat16, generator=generator)

        img, pos, mask = krea2_sampling.prepare(noise, txt.shape[1], patch, txtmask)
        if do_cfg:
            _, unpos, unmask = krea2_sampling.prepare(noise, untxt.shape[1], patch, untxtmask)

        # mu interpolation endpoints (krea2 sample defaults minres=256, maxres=1280).
        x1 = (256 // align) ** 2
        x2 = (1280 // align) ** 2
        # The distilled Turbo checkpoint was trained at a fixed mu=1.15; the RAW checkpoint uses
        # resolution-aware mu interpolation. --turbo_dit swaps in that checkpoint directly;
        # --turbo_lora is a rank-extracted delta between the released raw/turbo checkpoints, so
        # it approximates the same fixed-mu weights. Pin mu for either.
        turbo_mu = 1.15 if (args.turbo_dit or getattr(args, "turbo_lora", None) or getattr(args, "preview_turbo_dit", None)) else None
        ts = krea2_sampling.timesteps(img.shape[1], sample_steps, x1, x2, y1=0.5, y2=1.15, mu=turbo_mu)
        preview_path = getattr(args, "preview_turbo_dit", None) or args.turbo_dit or args.dit
        logger.info(
            "Krea 2 preview: base=%s file=%s steps=%d CFG=%.2f (%s) mu=%s size=%dx%d",
            "RAW + Turbo LoRA" if getattr(args, "turbo_lora", None) else ("Turbo" if turbo_mu else "RAW"),
            Path(preview_path).name, len(ts) - 1, cfg if do_cfg else 1.0, "on" if do_cfg else "off",
            turbo_mu if turbo_mu is not None else "resolution-aware", width, height,
        )

        perf.stage("denoise", total=len(ts) - 1)
        for i, (tcurr, tprev) in enumerate(tqdm(zip(ts[:-1], ts[1:]), total=len(ts) - 1, desc="Denoising steps")):
            perf.emit("progress", index=i + 1, total=len(ts) - 1)
            t = torch.full((1,), tcurr, dtype=img.dtype, device=device)
            cond = model(img=img, context=txt, t=t, pos=pos, mask=mask)
            if do_cfg:
                uncond = model(img=img, context=untxt, t=t, pos=unpos, mask=unmask)
                v = uncond + cfg * (cond - uncond)
            else:
                v = cond
            img = img + (tprev - tcurr) * v

        # Unpatchify token sequence back to a latent (1, C, 1, H, W) for the VAE.
        latent = rearrange(img, "b (h w) (c ph pw) -> b c (h ph) (w pw)", ph=patch, pw=patch, h=lat_h // patch, w=lat_w // patch)
        latent = latent.unsqueeze(2)  # (1, C, 1, H, W)

        krea2_utils.configure_vae_decode(vae, device, width, height)
        if getattr(args, "sample_offload_dit", False):
            perf.stage("park_dit")
        with offload_for_vae(model, device, getattr(args, "sample_offload_dit", False)):
            perf.stage("vae")
            try:
                vae.to(device)
                vae.eval()
                with torch.no_grad():
                    pixels = vae.decode_to_pixels(latent.to(vae.dtype)).cpu()
            finally:
                vae.to("cpu")
                clean_memory_on_device(device)

        perf.stage("write")
        return pixels.unsqueeze(2).float()  # (1, C, 1, H, W) for the grid saver

    # region RAW-train / Turbo-sample (base-weight swap)

    @staticmethod
    def _named_live_tensors(model):
        """Map checkpoint-style key -> live parameter/buffer tensor of the (unwrapped) DiT.

        Includes the fp8 ``scale_weight`` buffers; excludes LoRA (its modules live on the
        network, not as children of the transformer, so they are never touched here).

        Keys are normalized by stripping the ``._orig_mod`` segment that ``torch.compile``
        inserts when --compile wraps each block (``blocks.0._orig_mod.attn...`` ->
        ``blocks.0.attn...``), so they line up with the on-disk checkpoint names. We iterate
        this LIVE mapping and index the source state dict (which is a superset of these keys),
        never the reverse — that way any extra keys the source might carry are simply ignored,
        and a missing source key surfaces immediately as a clear KeyError.
        """
        live = {}
        for k, t in itertools.chain(model.named_parameters(), model.named_buffers()):
            live[k.replace("._orig_mod.", ".")] = t
        return live

    def _snapshot_weights(self, model) -> dict:
        """Take an independent CPU snapshot of the model's current base weights (key by key).

        Used once to capture RAW before the first Turbo swap-in. Each entry is a fresh CPU
        tensor (``copy=True``), so later in-place writes to the live weights never touch it.
        """
        return {k: t.detach().to("cpu", copy=True) for k, t in self._named_live_tensors(model).items()}

    def _overwrite_weights(self, model, src: dict):
        """Copy ``src`` into the model's base weights in place (used by BOTH M1 and M2).

        Critically this writes through ``copy_`` and never reassigns ``weight.data``: the live
        tensor keeps its exact storage object and device, so it composes with the block-swap
        offloader (which itself recycles the ``weight.data`` storages) and with fp8 (where the
        streamed ``weight`` and the resident ``scale_weight`` must stay consistent). Reassigning
        ``.data`` instead — the old M1 ping-pong — corrupts that recycling and produced pure
        noise specifically in the M1 x fp8 x block-swap case. ``copy_`` casts dtype and crosses
        devices, so block-swapped weights that currently live on CPU stay on CPU.
        """
        for k, t in self._named_live_tensors(model).items():
            t.data.copy_(src[k])

    def _free_base_weights(self, model):
        """Release the live base weight/buffer storages (set ``.data`` to a 0-size tensor).

        Used by the M2 GPU-direct swap to free the current weights *before* loading the
        replacement to the same device, so the GPU never holds both copies at once (~1x peak
        instead of ~2x). Each tensor keeps its dtype/device. This reassigns ``.data`` and is
        therefore only safe without the block-swap offloader — which ``--turbo_dit`` forbids
        via ``--blocks_to_swap`` (see handle_model_specific_args), so there is no offloader to
        collide with here (cf. the copy_-only requirement of _overwrite_weights under swap).
        """
        for t in self._named_live_tensors(model).values():
            t.data = t.data.new_empty((0,))

    def _assign_weights(self, model, src: dict):
        """Attach ``src`` tensors as the model's live base weights by reassigning ``.data``.

        Counterpart to _free_base_weights: the old storage is gone, so we reassign rather than
        copy_. The Parameter/buffer objects are unchanged, so the LoRA hooks (which read
        ``module.weight`` at call time) pick up the new weights automatically. Same offloader
        caveat as _free_base_weights — safe because --turbo_dit excludes block swap.
        """
        for k, t in self._named_live_tensors(model).items():
            t.data = src[k]

    def _build_turbo_lora_network(self, args: argparse.Namespace, accelerator: Accelerator, model):
        """Build and apply the Turbo LoRA network (frozen, disabled) live on top of RAW."""
        logger.info(f"Krea 2: loading Turbo LoRA for sampling from {args.turbo_lora}")
        weights_sd = load_file(args.turbo_lora)
        turbo_network = lora_krea2.create_arch_network_from_weights(
            getattr(args, "turbo_lora_multiplier", 1.0), weights_sd, unet=model, for_inference=True
        )
        turbo_network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
        # strict=False: the current Turbo LoRA extraction carries non-essential keys; revisit
        # once that extraction is investigated.
        turbo_network.load_weights(args.turbo_lora)
        turbo_network.requires_grad_(False)
        turbo_network.to(accelerator.device)
        turbo_network.set_enabled(False)
        self._turbo_lora_network = turbo_network
        return turbo_network

    def _build_network(self, args, accelerator, transformer, vae, weight_dtype):
        network = super()._build_network(args, accelerator, transformer, vae, weight_dtype)
        if (network is not None and getattr(args, "resume", None) and not getattr(args, "resume_from_huggingface", False)
                and args.network_module.endswith(".lora_krea2")):
            # Check identities as well as shapes before restoring optimizer slots.
            source = self._resume_weights or Path(args.resume) / "model.safetensors"
            expected = {layer.lora_name + ".lora_down.weight": layer.lora_down.weight.shape[0]
                        for layer in network.unet_loras}
            with safe_open(str(source), framework="pt", device="cpu") as f:
                saved = {key: f.get_slice(key).get_shape()[0] for key in f.keys() if key.endswith(".lora_down.weight")}
            if saved != expected:
                raise ValueError(f"续训来源与当前 LoRA 选层或 Rank 不一致（来源 {len(saved)} 层，当前 {len(expected)} 层）。"
                                 "请恢复原设置，或关闭续训开始新训练。")
        if network is not None and getattr(args, "convrot_lora_fusion", False):
            # Mark only the trainable adapter. Inference adapters are constructed separately.
            for lora in network.unet_loras:
                lora.convrot_lora_fusion = True
            logger.info("Krea 2: experimental ConvRot LoRA fusion requested (backward=%s)", args.convrot_int8_bwd)
        if network is not None and self._resume_weights is not None:
            network.load_state_dict(load_file(str(self._resume_weights), device="cpu"), strict=True)
            logger.info("Krea 2 weights-only resume from %s; using fresh optimizer and scheduler", self._resume_weights)
        if network is not None and getattr(args, "turbo_lora", None):
            self._build_turbo_lora_network(args, accelerator, transformer)
        return network

    def _load_preview_turbo(self, args, raw, device):
        from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig
        from musubi_tuner.networks import lokr
        from musubi_tuner.utils.lora_utils import detect_network_type

        logger.info("Loading training preview Turbo from %s", args.preview_turbo_dit)
        preset = args.preview_prequantized
        if preset == "int8":
            from musubi_tuner.modules.convrot_int8_utils import has_comfy_quant_tensors
            if not has_comfy_quant_tensors([args.preview_turbo_dit]):
                raise ValueError("Expected a ComfyUI ConvRot INT8 Turbo checkpoint")
        turbo = krea2_utils.load_krea2_dit(
            args.preview_turbo_dit, device=device, loading_device="cpu" if args.blocks_to_swap else device,
            attn_mode=raw.attn_mode, split_attn=raw.split_attn,
            convrot_int8=preset == "int8" or (not preset and args.convrot_int8),
            fp8_scaled=not preset and args.fp8_scaled, prequantized_fp8=preset == "fp8",
        )
        turbo.eval().requires_grad_(False)
        if args.blocks_to_swap:
            turbo.enable_block_swap(args.blocks_to_swap, BlockSwapConfig.from_args(args, device, supports_backward=False))
            turbo.move_to_device_except_swap_blocks(device)
        else:
            turbo.to(device)
        # Use live weights even when the preview cadence differs from checkpoint saves.
        perf.stage("adapter")
        sd = self._preview_network.state_dict()
        module = lokr if detect_network_type(sd) == "lokr" else lora_krea2
        adapter = module.create_arch_network_from_weights(1.0, sd, unet=turbo, for_inference=True)
        if not adapter.unet_loras:
            raise ValueError("No training adapter layers matched Turbo")
        adapter.apply_to(None, turbo, apply_text_encoder=False, apply_unet=True)
        adapter.load_state_dict(sd, strict=True)
        adapter.eval().requires_grad_(False).to(device)
        return turbo, adapter

    def sample_images(self, accelerator, args, epoch, steps, sample_resources, transformer, sample_parameters, dit_dtype):
        if not getattr(args, "preview_turbo_dit", None):
            return super().sample_images(accelerator, args, epoch, steps, sample_resources, transformer, sample_parameters, dit_dtype)
        raw = accelerator.unwrap_model(transformer)
        device = accelerator.device
        devices = [device] if device.type == "cuda" else []
        perf.stage("park_raw")
        with torch.random.fork_rng(devices=devices), offload_for_vae(raw, device, True, park_raw=True):
            turbo = adapter = None
            try:
                perf.stage("turbo")
                turbo, adapter = self._load_preview_turbo(args, raw, device)
                super().sample_images(accelerator, args, epoch, steps, sample_resources, turbo, sample_parameters, dit_dtype)
            except BaseException as exc:
                # A failed load or decode can otherwise retain the entire Turbo model
                # through stack locals while RAW is being restored.
                import traceback
                traceback.clear_frames(exc.__traceback__)
                raise
            finally:
                perf.stage("release_turbo")
                copier = getattr(getattr(turbo, "offloader", None), "copier", None) if turbo is not None else None
                if copier is not None:
                    if hasattr(copier, "close"):
                        copier.close()
                    else:
                        copier.sync()
                del turbo, adapter
                gc.collect()
                clean_memory_on_device(device)
                _empty_host_cache()

    def on_before_sample_images(self, accelerator, args, epoch, steps, vae, transformer, network, sample_parameters, dit_dtype):
        if getattr(args, "preview_turbo_dit", None):
            if args.turbo_dit or getattr(args, "turbo_lora", None):
                raise ValueError("Choose only one Turbo preview source")
            self._preview_network = accelerator.unwrap_model(network)
            return
        if args.turbo_dit:
            # Swap RAW -> Turbo base weights for sample generation (LoRA stays hooked and
            # applies on top automatically).
            model = accelerator.unwrap_model(transformer)
            if args.turbo_dit_cache:
                # M1: build the resident (fp8-quantized at startup) Turbo stash once and snapshot
                # the RAW base once, then copy Turbo into the live weights (storage preserved,
                # see _overwrite_weights). The snapshot must be taken before the first overwrite.
                if self._turbo_stash is None:
                    logger.info(f"Krea 2: caching Turbo weights for sampling (M1) from {args.turbo_dit}")
                    self._turbo_stash = krea2_utils.load_krea2_dit_state_dict(
                        args.turbo_dit, fp8_scaled=args.fp8_scaled, calc_device=accelerator.device, result_device="cpu"
                    )
                if self._raw_stash is None:
                    logger.info("Krea 2: snapshotting RAW weights for restore (M1)")
                    self._raw_stash = self._snapshot_weights(model)
                logger.info("Krea 2: swapping in Turbo weights for sampling (M1)")
                self._overwrite_weights(model, self._turbo_stash)
            else:
                # M2: free the RAW base weights, then load the Turbo weights (re-quantized if
                # fp8) straight onto the GPU and reassign them. Freeing first keeps the GPU at
                # ~1x the model size; loading directly to the GPU keeps the CPU peak at ~1
                # tensor (no full intermediate CPU dict). Safe to reassign here because
                # --turbo_dit forbids block swap.
                logger.info(f"Krea 2: loading Turbo weights for sampling (M2, GPU-direct) from {args.turbo_dit}")
                self._free_base_weights(model)
                clean_memory_on_device(accelerator.device)
                turbo_sd = krea2_utils.load_krea2_dit_state_dict(
                    args.turbo_dit, fp8_scaled=args.fp8_scaled, calc_device=accelerator.device, result_device=accelerator.device
                )
                self._assign_weights(model, turbo_sd)
                del turbo_sd
                gc.collect()
                clean_memory_on_device(accelerator.device)
        elif getattr(args, "turbo_lora", None):
            logger.info("Krea 2: enabling Turbo LoRA for sampling")
            self._turbo_lora_network.set_enabled(True)

    def on_after_sample_images(self, accelerator, args, epoch, steps, vae, transformer, network, sample_parameters, dit_dtype):
        if getattr(args, "preview_turbo_dit", None):
            self._preview_network = None
            return
        if args.turbo_dit:
            # Restore RAW base weights after sampling.
            model = accelerator.unwrap_model(transformer)
            if args.turbo_dit_cache:
                logger.info("Krea 2: restoring RAW weights after sampling (M1)")
                self._overwrite_weights(model, self._raw_stash)  # copy RAW back in place (storage preserved)
            else:
                # M2: free the Turbo base weights, then reload RAW (re-quantized if fp8) straight
                # onto the GPU and reassign -- same GPU-direct, CPU-peak-~1-tensor path as
                # swap-in. RAW is frozen during training, so reloading it from disk reproduces
                # it exactly.
                logger.info(f"Krea 2: restoring RAW weights after sampling (M2, GPU-direct) from {args.dit}")
                self._free_base_weights(model)
                clean_memory_on_device(accelerator.device)
                raw_sd = krea2_utils.load_krea2_dit_state_dict(
                    args.dit, fp8_scaled=args.fp8_scaled, calc_device=accelerator.device, result_device=accelerator.device
                )
                self._assign_weights(model, raw_sd)
                del raw_sd
                gc.collect()
                clean_memory_on_device(accelerator.device)
            logger.info("Krea 2: RAW weights restored")
        elif getattr(args, "turbo_lora", None):
            logger.info("Krea 2: disabling Turbo LoRA after sampling")
            self._turbo_lora_network.set_enabled(False)

    # endregion RAW-train / Turbo-sample

    def load_vae(self, args: argparse.Namespace, vae_dtype: torch.dtype, vae_path: str):
        logger.info(f"Loading VAE model from {args.vae}")
        vae = qwen_image_utils.load_vae(args.vae, input_channels=3, device="cpu", disable_mmap=True)
        vae.eval()
        return vae

    def load_transformer(
        self,
        accelerator: Accelerator,
        args: argparse.Namespace,
        dit_path: str,
        attn_mode: str,
        split_attn: bool,
        loading_device: str,
        dit_weight_dtype: Optional[torch.dtype],
    ):
        # For fp8_scaled, dit_weight_dtype is None (the base trainer skips the post-load cast);
        # the fp8 path ignores dtype and keeps non-target weights in their checkpoint dtype.
        # For convrot_int8, dit_weight_dtype equals dit_dtype (bf16), so the post-load cast is
        # a no-op; nn.Module.to would not touch the int8 weights anyway.
        dtype = dit_weight_dtype if dit_weight_dtype is not None else torch.bfloat16
        model = krea2_utils.load_krea2_dit(
            dit_path,
            # device is the calc device for quantization / LoRA merge; under block swap
            # loading_device is "cpu" and the weights are returned there, but the per-tensor
            # computation should still run on the GPU (CPU quantization is extremely slow,
            # especially the ConvRot rotation matmuls).
            device=accelerator.device,
            dtype=dtype,
            fp8_scaled=args.fp8_scaled,
            loading_device=loading_device,
            attn_mode=attn_mode,
            split_attn=split_attn,
            convrot_int8=args.convrot_int8,
            convrot_int8_bwd=args.convrot_int8_bwd,
        )
        return model

    def compile_transformer(self, args, transformer):
        model = transformer  # SingleStreamDiT
        # Compile the per-block SingleStreamBlocks (the heavy, repeated compute). The forward
        # already pads the combined sequence to a multiple of 256 to keep kernel shapes stable.
        # When block swap is on, exclude the swap blocks' Linears from compile (cf. zimage/qwen_image).
        # ConvRot int8 Linears are also excluded: the custom autograd.Function + autotuned Triton
        # kernels are not dynamo-traceable.
        disable_linear = self.blocks_to_swap > 0 or args.convrot_int8
        return model_utils.compile_transformer(args, model, [model.blocks], disable_linear=disable_linear)

    def is_auto_block_swap_enabled(self, args) -> bool:
        return bool(getattr(args, "vram_guard_auto_block_swap", False) or os.environ.get("K2_VRAM_GUARD_AUTO_BLOCK_SWAP") == "1")

    def try_increase_block_swap_on_oom(self, args, accelerator, transformer, epoch_num: int, exc: BaseException):
        from musubi_tuner.modules.custom_offloading_utils import BlockSwapConfig

        model = accelerator.unwrap_model(transformer)
        if not hasattr(model, "reconfigure_block_swap") or not hasattr(model, "max_blocks_to_swap"):
            return None
        current = int(getattr(model, "blocks_to_swap", 0) or 0)
        max_blocks = int(model.max_blocks_to_swap())
        if current >= max_blocks:
            logger.error(
                "VRAM guard: CUDA OOM occurred but blocks_to_swap is already at maximum (%d/%d); cannot increase further.",
                current,
                max_blocks,
            )
            return None

        new_blocks = current + 1
        logger.warning(
            "VRAM guard: CUDA OOM detected; automatically increasing blocks_to_swap %d -> %d (max %d) and retrying accumulation window.",
            current,
            new_blocks,
            max_blocks,
        )
        # Allow torch.compile recompilation when block residency changes; if transitioning from 0 -> 1
        # with compile enabled, disable Linear compile inside blocks before reconfiguring.
        if getattr(args, "compile", False):
            if current == 0:
                for block in model.blocks:
                    target_block = getattr(block, "_orig_mod", block)
                    model_utils.disable_linear_from_compile(target_block)
            try:
                torch._dynamo.reset()
            except Exception:
                pass

        config = BlockSwapConfig.from_args(args, accelerator.device, supports_backward=True)
        model.reconfigure_block_swap(new_blocks, config)
        self.blocks_to_swap = new_blocks
        args.blocks_to_swap = new_blocks
        _empty_host_cache()
        clean_memory_on_device(accelerator.device)

        if perf.enabled:
            perf.emit(
                "block_swap_adjust",
                fromBlocks=current,
                toBlocks=new_blocks,
                maxBlocks=max_blocks,
                epoch=epoch_num,
                bucket=getattr(perf, "bucket", ""),
                reason="oom",
            )
        return (current, new_blocks)

    def scale_shift_latents(self, latents):
        # K2 latents are already normalized by the Qwen-Image VAE caching ((raw-mean)/std).
        return latents

    def call_dit(
        self,
        args: argparse.Namespace,
        accelerator: Accelerator,
        transformer,
        latents: torch.Tensor,
        batch: dict[str, torch.Tensor],
        noise: torch.Tensor,
        noisy_model_input: torch.Tensor,
        timesteps: torch.Tensor,
        network_dtype: torch.dtype,
        **kwargs,
    ) -> DiTOutput:
        model = transformer  # SingleStreamDiT
        device = accelerator.device
        patch = model.config.patch

        latents = batch["latents"]  # (B, C, 1, H, W)
        bsize = latents.shape[0]
        assert latents.shape[2] == 1, f"K2 expects single-frame latents (B,C,1,H,W), got {latents.shape}"

        # --- image tokens / pos / mask (replicates krea2 sampling.prepare) ---
        nmi = noisy_model_input.squeeze(2)  # (B, C, H, W)
        _, _, lat_h, lat_w = nmi.shape
        h_, w_ = lat_h // patch, lat_w // patch

        img_tokens = rearrange(nmi, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)

        imgids = torch.zeros((h_, w_, 3), device=device)
        imgids[..., 1] = torch.arange(h_, device=device)[:, None]
        imgids[..., 2] = torch.arange(w_, device=device)[None, :]
        imgpos = repeat(imgids, "h w three -> b (h w) three", b=bsize, three=3)
        imgmask = torch.ones(bsize, h_ * w_, device=device, dtype=torch.bool)

        # --- text tokens / pos / mask (varlen -> padded batch) ---
        vl_embed = batch["krea2_vl_embed"]  # list of (valid_len, num_layers, hidden)
        txt_seq_lens = [x.shape[0] for x in vl_embed]
        max_len = max(txt_seq_lens)
        if perf.enabled:
            perf.bucket = f"{lat_w * 8}x{lat_h * 8}"
            perf.tokens = max_len
            perf.emit("shape", bucket=perf.bucket, textTokens=max_len, imageTokens=h_ * w_)
        # pad along the sequence axis (dim 0): F.pad pads last dim first, so (0,0)x2 then (0, pad)
        vl_embed = [F.pad(x, (0, 0, 0, 0, 0, max_len - x.shape[0])) for x in vl_embed]
        context = torch.stack(vl_embed, dim=0).to(device=device, dtype=network_dtype)  # (B, max_len, L, D)

        txtmask = torch.zeros(bsize, max_len, device=device, dtype=torch.bool)
        for i, n in enumerate(txt_seq_lens):
            txtmask[i, :n] = True
        txtpos = torch.zeros(bsize, max_len, 3, device=device)

        # --- combine (image-first: valid tokens form a contiguous prefix per sample) ---
        mask = torch.cat((imgmask, txtmask), dim=1)
        pos = torch.cat((imgpos, txtpos), dim=1)

        img_tokens = img_tokens.to(device=device, dtype=network_dtype)
        t = (timesteps / 1000.0).to(device=device)

        if args.gradient_checkpointing:
            img_tokens.requires_grad_(True)
            context.requires_grad_(True)

        with accelerator.autocast():
            model_pred = model(img=img_tokens, context=context, t=t, pos=pos, mask=mask)  # (B, h*w, c*ph*pw)

        # unpatchify to latent space (B, C, 1, H, W)
        model_pred = rearrange(model_pred, "b (h w) (c ph pw) -> b c (h ph) (w pw)", ph=patch, pw=patch, h=h_, w=w_)
        model_pred = model_pred.unsqueeze(2)  # (B, C, 1, H, W)

        # flow matching target (velocity): noise - data
        latents = latents.to(device=device, dtype=network_dtype)
        target = noise - latents
        return DiTOutput(pred=model_pred, target=target)

    # endregion model specific


def krea2_setup_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--fp8_scaled",
        action="store_true",
        help="use dynamic scaled fp8 for the DiT (requires --fp8_base). Quantizes per-block Linears at load time.",
    )
    parser.add_argument(
        "--convrot_int8",
        action="store_true",
        help="use ConvRot int8 for the DiT base weights (alternative to fp8; cannot be combined with "
        "--fp8_base/--fp8_scaled). Quantizes per-block Linears at load time with Hadamard rotation + int8; "
        "forward runs fused Triton int8 GEMM (requires triton / triton-windows; falls back to slower "
        "dequantized bf16 matmul without it).",
    )
    parser.add_argument("--sample_offload_dit", action="store_true", help="Park resident frozen DiT weights on CPU during preview VAE decode")
    parser.add_argument("--resume_mode", choices=["full", "weights"], default="full",
                        help="Restore full training state or only adapter weights and cumulative counters")
    parser.add_argument("--preview_turbo_dit", help="Separate Turbo DiT for previews while RAW is on CPU")
    parser.add_argument("--preview_prequantized", choices=["int8", "fp8"], default=None)
    parser.add_argument(
        "--convrot_lora_fusion",
        action="store_true",
        help="Experimentally fuse LoRA with ConvRot INT8 training GEMMs on eligible layers. BF16 backward fuses only forward.",
    )
    parser.add_argument(
        "--convrot_int8_bwd",
        type=str,
        default="bf16",
        choices=["bf16", "int8"],
        help="backward mode for --convrot_int8. bf16 (default): transient dequantized matmul, most accurate. "
        "int8: reuse the fused int8 GEMM for grad_x (faster, quantizes gradients slightly, requires triton).",
    )
    parser.add_argument(
        "--text_encoder",
        type=str,
        default=None,
        help="Qwen3-VL-4B text encoder safetensors path (only needed for sample generation during training)",
    )
    parser.add_argument(
        "--turbo_dit",
        type=str,
        default=None,
        help="Distilled Turbo DiT safetensors path. Recommended K2 LoRA workflow: train on RAW (--dit), "
        "generate samples on Turbo. When set, sample generation swaps the base weights to Turbo (the LoRA "
        "applies on top automatically) and uses the Turbo schedule (fixed mu=1.15; set CFG off (--l 1) and a "
        "low step count (--s 8) in the sample prompt). Restored to RAW after each sample step. "
        "Fully optional: omit to sample on RAW.",
    )
    parser.add_argument(
        "--turbo_dit_cache",
        action="store_true",
        help="M1 memory mode for --turbo_dit: keep the (fp8-quantized at startup) Turbo weights resident in "
        "CPU RAM and ping-pong-swap them in (~1x extra CPU, faster). Default (M2) streams Turbo from disk each "
        "sample step (re-quantizing if fp8) for ~0x steady CPU at the cost of per-validation load time.",
    )
    parser.add_argument(
        "--turbo_lora",
        type=str,
        default=None,
        help="Turbo LoRA safetensors path: composed live on top of RAW, alongside the LoRA "
        "being trained. Alternative to --turbo_dit (mutually exclusive with it). See docs/krea2.md.",
    )
    parser.add_argument(
        "--turbo_lora_multiplier",
        type=float,
        default=1.0,
        help="Multiplier for the Turbo LoRA's delta.",
    )
    parser.add_argument(
        "--vram_guard_auto_block_swap",
        action="store_true",
        help="Automatically increase --blocks_to_swap by 1 and retry the current accumulation window on CUDA OOM.",
    )
    return parser


def main():
    parser = setup_parser_common()
    parser = krea2_setup_parser(parser)

    args = parser.parse_args()
    args = read_config_from_file(args, parser)

    args.dit_dtype = "bfloat16"
    if args.vae_dtype is None:
        args.vae_dtype = "bfloat16"

    trainer = Krea2NetworkTrainer()
    trainer.train(args)


if __name__ == "__main__":
    main()
