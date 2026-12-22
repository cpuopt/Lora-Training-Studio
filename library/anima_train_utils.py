# Anima Training Utilities

import argparse
from contextlib import contextmanager
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from library.training_perf import perf
import torch.nn.functional as F
from safetensors.torch import save_file
from accelerate import Accelerator, PartialState
from tqdm import tqdm
from PIL import Image
# Disable PIL image size limit
Image.MAX_IMAGE_PIXELS = None
from PIL.PngImagePlugin import PngInfo

from library.device_utils import init_ipex, clean_memory_on_device
from library.memory_trace import trace_mark

init_ipex()

from .utils import setup_logging
from .i18n import tr

setup_logging()
import logging

logger = logging.getLogger(__name__)

from library import anima_models, anima_utils, save_utils, strategy_base, train_util

from library.sd3_train_utils import FlowMatchEulerDiscreteScheduler, get_sigmas


# Anima-specific training arguments

def add_anima_training_arguments(parser: argparse.ArgumentParser):
    """Add Anima-specific training arguments to the parser."""
    parser.add_argument(
        "--dit_path",
        type=str,
        default=None,
        help="Path to Anima DiT model safetensors file",
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help="Path to WanVAE safetensors/pth file",
    )
    parser.add_argument(
        "--qwen3_path",
        type=str,
        default=None,
        help="Path to Qwen3-0.6B model (safetensors file or directory)",
    )
    parser.add_argument(
        "--llm_adapter_path",
        type=str,
        default=None,
        help="Path to separate LLM adapter weights. If None, adapter is loaded from DiT file if present",
    )
    parser.add_argument(
        "--llm_adapter_lr",
        type=float,
        default=None,
        help="Learning rate for LLM adapter. None=same as base LR, 0=freeze adapter",
    )
    parser.add_argument(
        "--self_attn_lr",
        type=float,
        default=None,
        help="Learning rate for self-attention layers. None=same as base LR, 0=freeze",
    )
    parser.add_argument(
        "--cross_attn_lr",
        type=float,
        default=None,
        help="Learning rate for cross-attention layers. None=same as base LR, 0=freeze",
    )
    parser.add_argument(
        "--mlp_lr",
        type=float,
        default=None,
        help="Learning rate for MLP layers. None=same as base LR, 0=freeze",
    )
    parser.add_argument(
        "--mod_lr",
        type=float,
        default=None,
        help="Learning rate for AdaLN modulation layers. None=same as base LR, 0=freeze",
    )
    parser.add_argument(
        "--t5_tokenizer_path",
        type=str,
        default=None,
        help="Path to T5 tokenizer directory. If None, uses default configs/t5_old/",
    )
    parser.add_argument(
        "--qwen3_max_token_length",
        type=int,
        default=512,
        help="Maximum token length for Qwen3 tokenizer (default: 512)",
    )
    parser.add_argument(
        "--t5_max_token_length",
        type=int,
        default=512,
        help="Maximum token length for T5 tokenizer (default: 512)",
    )
    parser.add_argument(
        "--discrete_flow_shift",
        type=float,
        default=1.0,
        help="Timestep distribution shift for rectified flow training (default: 1.0)",
    )
    parser.add_argument(
        "--timestep_sample_method",
        type=str,
        default="logit_normal",
        choices=["logit_normal", "uniform"],
        help="Timestep sampling method (default: logit_normal)",
    )
    parser.add_argument(
        "--sigmoid_scale",
        type=float,
        default=1.0,
        help="Scale factor for logit_normal timestep sampling (default: 1.0)",
    )
    # Note: --caption_dropout_rate is defined by base add_dataset_arguments().
    # Anima uses embedding-level dropout (via AnimaTextEncodingStrategy.dropout_rate)
    # instead of dataset-level caption dropout, so the subset caption_dropout_rate
    # is zeroed out in the training scripts to allow caching.
    parser.add_argument(
        "--transformer_dtype",
        type=str,
        default=None,
        choices=["float16", "bfloat16", "float32", None],
        help="Separate dtype for transformer blocks. If None, uses same as mixed_precision",
    )
    parser.add_argument(
        "--flash_attn",
        action="store_true",
        help="Use Flash Attention for DiT self/cross-attention (requires flash-attn package).",
    )


# Noise & Timestep sampling (Rectified Flow)
def get_noisy_model_input_and_timesteps(
    args,
    latents: torch.Tensor,
    noise: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate noisy model input and timesteps for rectified flow training.

    Rectified flow: noisy_input = (1 - t) * latents + t * noise
    Target: noise - latents

    Args:
        args: Training arguments with timestep_sample_method, sigmoid_scale, discrete_flow_shift
        latents: Clean latent tensors
        noise: Random noise tensors
        device: Target device
        dtype: Target dtype

    Returns:
        (noisy_model_input, timesteps, sigmas)
    """
    bs = latents.shape[0]

    timestep_sample_method = getattr(args, 'timestep_sample_method', 'logit_normal')
    sigmoid_scale = getattr(args, 'sigmoid_scale', 1.0)
    shift = getattr(args, 'discrete_flow_shift', 1.0)

    if timestep_sample_method == 'logit_normal':
        dist = torch.distributions.normal.Normal(0, 1)
    elif timestep_sample_method == 'uniform':
        dist = torch.distributions.uniform.Uniform(0, 1)
    else:
        raise NotImplementedError(f"Unknown timestep_sample_method: {timestep_sample_method}")

    t = dist.sample((bs,)).to(device)

    if timestep_sample_method == 'logit_normal':
        t = t * sigmoid_scale
        t = torch.sigmoid(t)

    # Apply shift
    if shift is not None and shift != 1.0:
        t = (t * shift) / (1 + (shift - 1) * t)

    # Clamp to avoid exact 0 or 1
    t = t.clamp(1e-5, 1.0 - 1e-5)

    # Create noisy input: (1 - t) * latents + t * noise
    t_expanded = t.view(-1, *([1] * (latents.ndim - 1)))

    ip_noise_gamma = getattr(args, 'ip_noise_gamma', None)
    if ip_noise_gamma:
        xi = torch.randn_like(latents, device=latents.device, dtype=dtype)
        if getattr(args, 'ip_noise_gamma_random_strength', False):
            ip_noise_gamma = torch.rand(1, device=latents.device, dtype=dtype) * ip_noise_gamma
        noisy_model_input = (1 - t_expanded) * latents + t_expanded * (noise + ip_noise_gamma * xi)
    else:
        noisy_model_input = (1 - t_expanded) * latents + t_expanded * noise

    # Sigmas for potential loss weighting
    sigmas = t.view(-1, 1)

    return noisy_model_input.to(dtype), t.to(dtype), sigmas.to(dtype)


# Loss weighting

def compute_loss_weighting_for_anima(weighting_scheme: str, sigmas: torch.Tensor) -> torch.Tensor:
    """Compute loss weighting for Anima training.

    Same schemes as SD3 but can add Anima-specific ones.
    """
    if weighting_scheme == "sigma_sqrt":
        weighting = (sigmas**-2.0).float()
    elif weighting_scheme == "cosmap":
        bot = 1 - 2 * sigmas + 2 * sigmas**2
        weighting = 2 / (math.pi * bot)
    elif weighting_scheme == "none" or weighting_scheme is None:
        weighting = torch.ones_like(sigmas)
    else:
        weighting = torch.ones_like(sigmas)
    return weighting


# Parameter groups (6 groups with separate LRs)
def get_anima_param_groups(
    dit,
    base_lr: float,
    self_attn_lr: Optional[float] = None,
    cross_attn_lr: Optional[float] = None,
    mlp_lr: Optional[float] = None,
    mod_lr: Optional[float] = None,
    llm_adapter_lr: Optional[float] = None,
):
    """Create parameter groups for Anima training with separate learning rates.

    Args:
        dit: MiniTrainDIT model
        base_lr: Base learning rate
        self_attn_lr: LR for self-attention layers (None = base_lr, 0 = freeze)
        cross_attn_lr: LR for cross-attention layers
        mlp_lr: LR for MLP layers
        mod_lr: LR for AdaLN modulation layers
        llm_adapter_lr: LR for LLM adapter

    Returns:
        List of parameter group dicts for optimizer
    """
    if self_attn_lr is None:
        self_attn_lr = base_lr
    if cross_attn_lr is None:
        cross_attn_lr = base_lr
    if mlp_lr is None:
        mlp_lr = base_lr
    if mod_lr is None:
        mod_lr = base_lr
    if llm_adapter_lr is None:
        llm_adapter_lr = base_lr

    base_params = []
    self_attn_params = []
    cross_attn_params = []
    mlp_params = []
    mod_params = []
    llm_adapter_params = []

    for name, p in dit.named_parameters():
        # Store original name for debugging
        p.original_name = name

        if 'llm_adapter' in name:
            llm_adapter_params.append(p)
        elif '.self_attn' in name:
            self_attn_params.append(p)
        elif '.cross_attn' in name:
            cross_attn_params.append(p)
        elif '.mlp' in name:
            mlp_params.append(p)
        elif '.adaln_modulation' in name:
            mod_params.append(p)
        else:
            base_params.append(p)

    logger.info(tr("parameter_groups"))
    logger.info(tr("parameter_group", name="base_params", count=len(base_params), lr=base_lr))
    logger.info(tr("parameter_group", name="self_attn_params", count=len(self_attn_params), lr=self_attn_lr))
    logger.info(tr("parameter_group", name="cross_attn_params", count=len(cross_attn_params), lr=cross_attn_lr))
    logger.info(tr("parameter_group", name="mlp_params", count=len(mlp_params), lr=mlp_lr))
    logger.info(tr("parameter_group", name="mod_params", count=len(mod_params), lr=mod_lr))
    logger.info(tr("parameter_group", name="llm_adapter_params", count=len(llm_adapter_params), lr=llm_adapter_lr))

    param_groups = []
    for lr, params, name in [
        (base_lr, base_params, "base"),
        (self_attn_lr, self_attn_params, "self_attn"),
        (cross_attn_lr, cross_attn_params, "cross_attn"),
        (mlp_lr, mlp_params, "mlp"),
        (mod_lr, mod_params, "mod"),
        (llm_adapter_lr, llm_adapter_params, "llm_adapter"),
    ]:
        if lr == 0:
            for p in params:
                p.requires_grad_(False)
            logger.info(tr("frozen_parameter_group", name=name, count=len(params)))
        elif len(params) > 0:
            param_groups.append({'params': params, 'lr': lr})

    total_trainable = sum(p.numel() for group in param_groups for p in group['params'] if p.requires_grad)
    logger.info(tr("total_trainable_parameters", count=f"{total_trainable:,}"))

    return param_groups


# Save functions
def save_anima_model_on_train_end(
    args: argparse.Namespace,
    accelerator: Accelerator,
    save_dtype: torch.dtype,
    epoch: int,
    global_step: int,
    dit,
):
    """Save Anima model at the end of training."""
    def sd_saver(ckpt_file, epoch_no, global_step):
        sai_metadata = train_util.get_sai_model_spec(
            None, args, False, False, False, is_stable_diffusion_ckpt=True
        )
        dit_sd = save_utils.get_model_state_dict_for_save(
            accelerator,
            dit,
            save_utils.SAVE_INTENT_FULL_MODEL_EXPORT,
            unwrap_model_for_non_fsdp=True,
            keep_torch_compile=False,
        )
        anima_utils.save_anima_model(ckpt_file, dit_sd, save_dtype)

    train_util.save_sd_model_on_train_end_common(args, True, True, epoch, global_step, sd_saver, None)


def save_anima_model_on_epoch_end_or_stepwise(
    args: argparse.Namespace,
    on_epoch_end: bool,
    accelerator: Accelerator,
    save_dtype: torch.dtype,
    epoch: int,
    num_train_epochs: int,
    global_step: int,
    dit,
):
    """Save Anima model at epoch end or specific steps."""
    def sd_saver(ckpt_file, epoch_no, global_step):
        sai_metadata = train_util.get_sai_model_spec(
            None, args, False, False, False, is_stable_diffusion_ckpt=True
        )
        dit_sd = save_utils.get_model_state_dict_for_save(
            accelerator,
            dit,
            save_utils.SAVE_INTENT_FULL_MODEL_EXPORT,
            unwrap_model_for_non_fsdp=True,
            keep_torch_compile=False,
        )
        anima_utils.save_anima_model(ckpt_file, dit_sd, save_dtype)

    train_util.save_sd_model_on_epoch_end_or_stepwise_common(
        args,
        on_epoch_end,
        accelerator,
        True,
        True,
        epoch,
        num_train_epochs,
        global_step,
        sd_saver,
        None,
    )


# Sampling for rectified flow
ANIMA_SAMPLE_SAMPLERS = {"euler", "heun", "er_sde"}
ANIMA_SAMPLE_SCHEDULERS = {
    "linear",
    "sgm_uniform",
    "beta57",
    "karras",
    "exponential",
    "quadratic",
}


def _normalize_sample_method(value: Optional[str], supported: set, default: str, kind: str) -> str:
    normalized = str(value or default).strip().lower()
    if normalized not in supported:
        logger.warning(f"Unsupported Anima sample {kind} '{value}'; falling back to {default}.")
        return default
    return normalized


def _flow_time_shift(timestep: torch.Tensor, shift: float) -> torch.Tensor:
    """Apply the discrete-flow time/SNR shift used by FlowMatch schedulers."""
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("Flow shift must be a finite value greater than zero.")
    if shift == 1.0:
        return timestep
    return shift * timestep / (1.0 + (shift - 1.0) * timestep)


def _continued_fraction_beta(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction used by the regularized beta function."""
    max_iterations = 200
    epsilon = 3.0e-14
    fp_min = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fp_min:
        d = fp_min
    d = 1.0 / d
    result = d

    for iteration in range(1, max_iterations + 1):
        m2 = 2 * iteration
        aa = iteration * (b - iteration) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        result *= d * c

        aa = -(a + iteration) * (qab + iteration) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) <= epsilon:
            break

    return result


def _regularized_beta(x: float, alpha: float, beta: float) -> float:
    """Regularized incomplete beta function, implemented without SciPy."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_term = (
        math.lgamma(alpha + beta)
        - math.lgamma(alpha)
        - math.lgamma(beta)
        + alpha * math.log(x)
        + beta * math.log1p(-x)
    )
    term = math.exp(log_term)
    if x < (alpha + 1.0) / (alpha + beta + 2.0):
        return term * _continued_fraction_beta(alpha, beta, x) / alpha
    return 1.0 - term * _continued_fraction_beta(beta, alpha, 1.0 - x) / beta


def _inverse_regularized_beta(probability: float, alpha: float, beta: float) -> float:
    """Invert the regularized beta CDF with stable bounded bisection."""
    if probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return 1.0

    lower = 0.0
    upper = 1.0
    for _ in range(64):
        midpoint = (lower + upper) * 0.5
        if _regularized_beta(midpoint, alpha, beta) < probability:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) * 0.5


def _build_sigma_schedule(
    steps: int,
    scheduler: str,
    device: torch.device,
    dtype: torch.dtype,
    flow_shift: float = 1.0,
) -> torch.Tensor:
    """Build a descending rectified-flow sigma schedule from 1 to 0."""
    if steps < 1:
        raise ValueError("Sampling steps must be at least 1.")

    scheduler = _normalize_sample_method(
        scheduler, ANIMA_SAMPLE_SCHEDULERS, "linear", "scheduler"
    )
    # Construct schedules in FP32 so low precision sampling does not collapse
    # small Karras/exponential timesteps, then cast for the model timestep input.
    if scheduler == "linear":
        sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    elif scheduler == "sgm_uniform":
        timesteps = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)[:-1]
        sigmas = _flow_time_shift(timesteps, flow_shift)
        sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])
    elif scheduler == "beta57":
        # RES4LYF's beta57 preset is Beta(alpha=0.5, beta=0.7).  Compute the
        # continuous quantiles here rather than copying its ComfyUI integration.
        probabilities = [1.0 - index / steps for index in range(steps)]
        beta_timesteps = [
            _inverse_regularized_beta(probability, 0.5, 0.7)
            for probability in probabilities
        ]
        timesteps = torch.tensor(beta_timesteps, device=device, dtype=torch.float32)
        sigmas = _flow_time_shift(timesteps, flow_shift)
        sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])
    elif scheduler == "quadratic":
        ramp = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
        sigmas = ramp.square()
    else:
        ramp = torch.linspace(0.0, 1.0, steps, device=device, dtype=torch.float32)
        sigma_min = 1e-3
        if scheduler == "karras":
            rho = 7.0
            min_inv_rho = sigma_min ** (1.0 / rho)
            sigmas = (1.0 + ramp * (min_inv_rho - 1.0)).pow(rho)
        else:  # exponential
            sigmas = torch.exp(ramp * math.log(sigma_min))
        sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])

    return sigmas.to(dtype=dtype)


def _sample_er_sde(
    x: torch.Tensor,
    sigmas: torch.Tensor,
    predict_denoised,
    seed: Optional[int],
    flow_shift: float,
    max_stage: int = 3,
    eta: float = 1.0,
    s_noise: float = 1.0,
) -> torch.Tensor:
    """Sample a rectified-flow model with a VP ER-SDE solver.

    The implementation follows the ER-SDE equations using x0/data prediction.
    Anima predicts rectified-flow velocity, so ``predict_denoised`` performs the
    conversion ``x0 = x - sigma * velocity`` before this function sees it.
    """
    if max_stage not in (1, 2, 3):
        raise ValueError("ER-SDE max_stage must be 1, 2, or 3.")
    if eta < 0 or s_noise < 0:
        raise ValueError("ER-SDE eta and s_noise must be non-negative.")

    working_sigmas = sigmas.to(device=x.device, dtype=torch.float32).clone()
    if working_sigmas.numel() > 1 and working_sigmas[0] >= 1.0:
        start_timestep = working_sigmas.new_tensor(1.0 - 1.0e-4)
        working_sigmas[0] = _flow_time_shift(start_timestep, flow_shift)

    # For rectified flow, half-logSNR is log((1-sigma)/sigma), therefore
    # er_lambda = sigma / (1-sigma) and alpha = 1-sigma.
    bounded = working_sigmas[:-1].clamp(min=1.0e-12, max=1.0 - 1.0e-12)
    er_lambdas = torch.cat(
        [bounded / (1.0 - bounded), working_sigmas.new_zeros(1)]
    )

    noise_generator = torch.Generator(device="cpu")
    if seed is None:
        noise_generator.seed()
    else:
        noise_generator.manual_seed((int(seed) + 1) % (2**63 - 1))

    def noise_scaler(value: torch.Tensor) -> torch.Tensor:
        # eta=0 reduces the noise scaler to the deterministic ODE choice.
        return value * ((value.pow(0.3).exp() + 10.0).pow(eta))

    old_denoised = None
    old_denoised_derivative = None
    result = x.to(dtype=torch.float32)
    integration_points = 200

    perf.stage("denoise", total=len(working_sigmas) - 1)
    for index in tqdm(range(len(working_sigmas) - 1), desc="Sampling"):
        sigma = working_sigmas[index]
        sigma_next = working_sigmas[index + 1]
        denoised = predict_denoised(result, sigma).to(dtype=torch.float32)
        stage_used = min(max_stage, index + 1)

        if sigma_next <= 0:
            result = denoised
        else:
            lambda_start = er_lambdas[index]
            lambda_end = er_lambdas[index + 1]
            alpha_start = 1.0 - sigma
            alpha_end = 1.0 - sigma_next
            alpha_ratio = alpha_end / alpha_start
            scaler_end = noise_scaler(lambda_end)
            scaler_ratio = scaler_end / noise_scaler(lambda_start)

            result = alpha_ratio * scaler_ratio * result + alpha_end * (1.0 - scaler_ratio) * denoised

            delta_lambda = lambda_end - lambda_start
            lambda_step = -delta_lambda / integration_points
            positions = lambda_end + torch.arange(
                integration_points, device=result.device, dtype=torch.float32
            ) * lambda_step
            scaled_positions = noise_scaler(positions)

            if stage_used >= 2:
                denoised_derivative = (denoised - old_denoised) / (
                    lambda_start - er_lambdas[index - 1]
                )
                integral = torch.sum(1.0 / scaled_positions) * lambda_step
                result = result + alpha_end * (
                    delta_lambda + integral * scaler_end
                ) * denoised_derivative

                if stage_used >= 3:
                    integral_u = torch.sum(
                        (positions - lambda_start) / scaled_positions
                    ) * lambda_step
                    denoised_second_derivative = (
                        denoised_derivative - old_denoised_derivative
                    ) / ((lambda_start - er_lambdas[index - 2]) / 2.0)
                    result = result + alpha_end * (
                        delta_lambda.square() / 2.0 + integral_u * scaler_end
                    ) * denoised_second_derivative
                old_denoised_derivative = denoised_derivative

            if eta > 0 and s_noise > 0:
                variance = (
                    lambda_end.square()
                    - lambda_start.square() * scaler_ratio.square()
                ).clamp_min(0.0)
                step_noise = torch.randn(
                    result.shape,
                    generator=noise_generator,
                    device="cpu",
                    dtype=torch.float32,
                ).to(result.device)
                result = result + alpha_end * step_noise * s_noise * variance.sqrt()

        old_denoised = denoised
        perf.progress(index + 1)

    return result.to(dtype=x.dtype)


def do_sample(
    height: int,
    width: int,
    seed: Optional[int],
    dit: anima_models.MiniTrainDIT,
    crossattn_emb: torch.Tensor,
    steps: int,
    dtype: torch.dtype,
    device: torch.device,
    guidance_scale: float = 1.0,
    neg_crossattn_emb: Optional[torch.Tensor] = None,
    dit_secondary: Optional[anima_models.MiniTrainDIT] = None,
    sampler: str = "euler",
    scheduler: str = "linear",
    flow_shift: float = 1.0,
) -> torch.Tensor:
    """Generate a sample using a configurable rectified-flow sampler.

    Args:
        height, width: Output image dimensions
        seed: Random seed (None for random)
        dit: MiniTrainDIT model
        crossattn_emb: Cross-attention embeddings (B, N, D)
        steps: Number of sampling steps
        dtype: Compute dtype
        device: Compute device
        guidance_scale: CFG scale (1.0 = no guidance)
        neg_crossattn_emb: Negative cross-attention embeddings for CFG
        dit_secondary: Optional second model on another GPU for parallel CFG
        sampler: Sampling method (Euler, Heun, or ER-SDE)
        scheduler: Sigma schedule (linear, SGM Uniform, Beta57, Karras,
            exponential, or quadratic)
        flow_shift: Discrete-flow time shift used by SGM Uniform and Beta57

    Returns:
        Denoised latents
    """
    import threading
    import queue

    # Latent shape: (1, 16, 1, H/8, W/8) for single image
    latent_h = height // 8
    latent_w = width // 8
    latent = torch.zeros(1, 16, 1, latent_h, latent_w, device=device, dtype=dtype)

    # Generate noise
    if seed is not None:
        generator = torch.manual_seed(seed)
    else:
        generator = None
    noise = torch.randn(
        latent.size(), dtype=torch.float32, generator=generator, device="cpu"
    ).to(dtype).to(device)

    sampler = _normalize_sample_method(sampler, ANIMA_SAMPLE_SAMPLERS, "euler", "sampler")
    scheduler = _normalize_sample_method(
        scheduler, ANIMA_SAMPLE_SCHEDULERS, "linear", "scheduler"
    )
    sigmas = _build_sigma_schedule(
        steps, scheduler, device, torch.float32, flow_shift=flow_shift
    )

    # Start from pure noise
    x = noise.clone()

    # Padding mask (zeros = no padding) — resized in prepare_embedded_sequence to match latent dims
    padding_mask = torch.zeros(1, 1, latent_h, latent_w, dtype=dtype, device=device)

    use_cfg = guidance_scale > 1.0 and neg_crossattn_emb is not None
    use_parallel_cfg = use_cfg and dit_secondary is not None
    has_block_swap = dit.blocks_to_swap is not None and dit.blocks_to_swap > 0

    # Pre-copy negative tensors to secondary GPU if using parallel CFG
    if use_parallel_cfg:
        sec_device = next(dit_secondary.parameters()).device
        neg_crossattn_sec = neg_crossattn_emb.to(sec_device)
        padding_mask_sec = padding_mask.to(sec_device)
        logger.info(f"Parallel CFG: pos on {device}, neg on {sec_device}")

        # Persistent worker queues — one pair per GPU, created once for the whole loop
        pos_work_q: queue.Queue = queue.Queue()
        neg_work_q: queue.Queue = queue.Queue()
        pos_result_q: queue.Queue = queue.Queue()
        neg_result_q: queue.Queue = queue.Queue()

        def _pos_worker():
            with torch.inference_mode():
                while True:
                    item = pos_work_q.get()
                    if item is None:
                        break
                    inputs, kwargs = item
                    try:
                        res = dit(*inputs, **kwargs)
                        pos_result_q.put(("ok", res))
                    except Exception as e:
                        pos_result_q.put(("err", e))

        def _neg_worker():
            with torch.inference_mode():
                while True:
                    item = neg_work_q.get()
                    if item is None:
                        break
                    inputs, kwargs = item
                    try:
                        if has_block_swap:
                            dit_secondary.prepare_block_swap_before_forward()
                        res = dit_secondary(*inputs, **kwargs)
                        neg_result_q.put(("ok", res))
                    except Exception as e:
                        neg_result_q.put(("err", e))

        worker_pos = threading.Thread(target=_pos_worker, daemon=True)
        worker_neg = threading.Thread(target=_neg_worker, daemon=True)
        worker_pos.start()
        worker_neg.start()

    # Pre-allocate constant CFG buffers
    if use_cfg and not use_parallel_cfg:
        crossattn_doubled = torch.cat([crossattn_emb, neg_crossattn_emb], dim=0)
        padding_doubled = torch.cat([padding_mask, padding_mask], dim=0)
        x_doubled = torch.empty(2, *x.shape[1:], device=device, dtype=dtype)
        t_doubled = torch.empty(2, device=device, dtype=dtype)

    def predict_velocity(x_state: torch.Tensor, sigma_value: torch.Tensor) -> torch.Tensor:
        if has_block_swap:
            dit.prepare_block_swap_before_forward()

        model_sigma = sigma_value.to(device=x_state.device, dtype=x_state.dtype)

        if use_parallel_cfg:
            # Parallel CFG: dispatch to persistent workers, both GPUs run simultaneously
            t = model_sigma.unsqueeze(0)
            x_sec = x_state.to(sec_device)
            t_sec = t.to(sec_device)

            pos_work_q.put(((x_state, t, crossattn_emb), {"padding_mask": padding_mask}))
            neg_work_q.put(((x_sec, t_sec, neg_crossattn_sec), {"padding_mask": padding_mask_sec}))

            status_pos, res_pos = pos_result_q.get()
            status_neg, res_neg = neg_result_q.get()

            if status_pos == "err":
                raise res_pos
            if status_neg == "err":
                raise res_neg

            pos_out = res_pos
            neg_out = res_neg.to(device)
            return neg_out + guidance_scale * (pos_out - neg_out)

        if use_cfg:
            # Standard CFG: use pre-allocated doubled buffers
            x_doubled[0] = x_state[0]
            x_doubled[1] = x_state[0]
            t_doubled[0] = model_sigma
            t_doubled[1] = model_sigma

            model_output = dit(x_doubled, t_doubled, crossattn_doubled, padding_mask=padding_doubled)
            pos_out, neg_out = model_output.chunk(2)
            return neg_out + guidance_scale * (pos_out - neg_out)

        t = model_sigma.unsqueeze(0)
        return dit(x_state, t, crossattn_emb, padding_mask=padding_mask)

    try:
        with torch.autocast(device_type=device.type, enabled=False):
            if sampler == "er_sde":
                def predict_denoised(x_state: torch.Tensor, sigma_value: torch.Tensor) -> torch.Tensor:
                    model_state = x_state.to(dtype=dtype)
                    velocity = predict_velocity(model_state, sigma_value).to(dtype=torch.float32)
                    return x_state.to(dtype=torch.float32) - sigma_value * velocity

                x = _sample_er_sde(
                    x,
                    sigmas,
                    predict_denoised,
                    seed,
                    flow_shift,
                )
            else:
                perf.stage("denoise", total=steps)
                for i in tqdm(range(steps), desc="Sampling"):
                    sigma = sigmas[i]
                    model_output = predict_velocity(x, sigma)
                    dt = sigmas[i + 1] - sigma
                    if sampler == "heun" and i < steps - 1:
                        # Predictor-corrector update. Use Euler for the final step at sigma=0.
                        x_euler = x + model_output * dt
                        next_output = predict_velocity(x_euler, sigmas[i + 1])
                        x = x + 0.5 * (model_output + next_output) * dt
                    else:
                        x = x + model_output * dt
                    perf.progress(i + 1)

    finally:
        if use_parallel_cfg:
            pos_work_q.put(None)
            neg_work_q.put(None)
            worker_pos.join()
            worker_neg.join()

    if has_block_swap:
        dit.prepare_block_swap_before_forward()
    return x


@contextmanager
def sampling_context(*models):
    """Isolate inference dropout and RNG from the surrounding training loop."""
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    # Preserve mixed child states as well (e.g. frozen/eval text encoders).
    modules = {id(module): module for model in models if model is not None for module in model.modules()}
    training_states = [(module, module.training) for module in modules.values()]
    try:
        for model in models:
            if model is not None:
                model.eval()
        yield
    finally:
        for module, training in training_states:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def sample_images(
    accelerator: Accelerator,
    args: argparse.Namespace,
    epoch,
    steps,
    dit,
    vae,
    vae_scale,
    text_encoder,
    tokenize_strategy,
    text_encoding_strategy,
    sample_prompts_te_outputs=None,
    prompt_replacement=None,
    dit_secondary=None,
    network=None,
):
    """Generate sample images during training.

    When multiple GPUs are available, prompts are distributed across all processes
    using round-robin assignment so each GPU generates a subset in parallel.
    """
    if steps == 0:
        if not args.sample_at_first:
            accelerator.wait_for_everyone()
            return
    else:
        if args.sample_every_n_steps is None and args.sample_every_n_epochs is None:
            accelerator.wait_for_everyone()
            return
        if args.sample_every_n_epochs is not None:
            if epoch is None or epoch % args.sample_every_n_epochs != 0:
                accelerator.wait_for_everyone()
                return
        else:
            if steps % args.sample_every_n_steps != 0 or epoch is not None:
                accelerator.wait_for_everyone()
                return

    rank = accelerator.process_index
    num_processes = accelerator.num_processes
    logger.info(tr("generating_samples", rank=rank, steps=steps))

    if not os.path.isfile(args.sample_prompts) and sample_prompts_te_outputs is None:
        logger.error(tr("no_prompt_file", path=args.sample_prompts))
        accelerator.wait_for_everyone()
        return

    # Unwrap models
    dit = accelerator.unwrap_model(dit)
    sample_network = accelerator.unwrap_model(network) if network is not None else None
    if text_encoder is not None:
        text_encoder = accelerator.unwrap_model(text_encoder)

    perf.stage("preview")
    prompts = train_util.load_prompts(args.sample_prompts)
    save_dir = os.path.join(args.output_dir, "sample")
    os.makedirs(save_dir, exist_ok=True)

    # Distribute prompts across GPUs using round-robin assignment
    my_prompts = [p for i, p in enumerate(prompts) if i % num_processes == rank]
    if my_prompts:
        logger.info(tr("assigned_prompts", rank=rank, assigned=len(my_prompts), total=len(prompts)))
    else:
        logger.info(tr("no_assigned_prompts", rank=rank))

    if my_prompts:
        trace_mark(args, "sample.begin", sample_step=steps, sample_epoch=epoch)
        # Keep a CPU VAE off GPU during DiT denoising; upload only for decoding.
        org_vae_device = next(vae.parameters()).device
        with sampling_context(dit, text_encoder, vae, sample_network, dit_secondary):
            try:
                vae_scale_gpu = [t.to(accelerator.device) for t in vae_scale]
                with torch.no_grad(), accelerator.autocast():
                    for prompt_dict in my_prompts:
                        _sample_image_inference(
                            accelerator, args, dit, text_encoder, vae, vae_scale_gpu,
                            tokenize_strategy, text_encoding_strategy,
                            save_dir, prompt_dict, epoch, steps,
                            sample_prompts_te_outputs, prompt_replacement,
                            dit_secondary=dit_secondary,
                            network=sample_network,
                        )
            finally:
                vae.to(org_vae_device)
                if hasattr(vae, "clear_cache"):
                    vae.clear_cache()
                clean_memory_on_device(accelerator.device)
                trace_mark(args, "sample.after_restore", models={"vae": vae, "dit": dit})

    # Synchronize all processes before resuming training
    accelerator.wait_for_everyone()


def _sample_image_inference(
    accelerator, args, dit, text_encoder, vae, vae_scale,
    tokenize_strategy, text_encoding_strategy,
    save_dir, prompt_dict, epoch, steps,
    sample_prompts_te_outputs, prompt_replacement,
    dit_secondary=None,
    save_image=True,
    network=None,
):
    """Generate a single sample image.

    Args:
        save_image
    """
    prompt = prompt_dict.get("prompt", "")
    negative_prompt = prompt_dict.get("negative_prompt", "")
    sample_steps = prompt_dict.get("sample_steps", 30)
    width = prompt_dict.get("width", 512)
    height = prompt_dict.get("height", 512)
    scale = prompt_dict.get("scale", 7.5)
    seed = prompt_dict.get("seed")
    sampler = _normalize_sample_method(
        prompt_dict.get("sample_sampler"), ANIMA_SAMPLE_SAMPLERS, "euler", "sampler"
    )
    scheduler = _normalize_sample_method(
        prompt_dict.get("sample_scheduler"), ANIMA_SAMPLE_SCHEDULERS, "linear", "scheduler"
    )
    try:
        sample_strength = float(prompt_dict.get("sample_strength", 1.0))
        if not math.isfinite(sample_strength) or not 0.0 <= sample_strength <= 2.0:
            raise ValueError
    except (TypeError, ValueError):
        logger.warning(
            f"Invalid Anima sample LoRA strength '{prompt_dict.get('sample_strength')}'; "
            "falling back to 1.0."
        )
        sample_strength = 1.0
    can_set_strength = network is not None and hasattr(network, "set_multiplier")
    effective_sample_strength = sample_strength if can_set_strength else 1.0
    configured_flow_shift = getattr(args, "discrete_flow_shift", 1.0)
    try:
        configured_flow_shift = float(configured_flow_shift)
        if not math.isfinite(configured_flow_shift) or configured_flow_shift <= 0:
            raise ValueError
    except (TypeError, ValueError):
        logger.warning(
            f"Invalid configured Anima flow shift '{configured_flow_shift}'; falling back to 1.0."
        )
        configured_flow_shift = 1.0
    try:
        flow_shift = float(prompt_dict.get("flow_shift", configured_flow_shift))
        if not math.isfinite(flow_shift) or flow_shift <= 0:
            raise ValueError
    except (TypeError, ValueError):
        logger.warning(
            f"Invalid Anima sample flow shift '{prompt_dict.get('flow_shift')}'; "
            f"falling back to {configured_flow_shift}."
        )
        flow_shift = configured_flow_shift

    if prompt_replacement is not None:
        prompt = prompt.replace(prompt_replacement[0], prompt_replacement[1])
        if negative_prompt:
            negative_prompt = negative_prompt.replace(prompt_replacement[0], prompt_replacement[1])

    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # seed all CUDA devices for multi-GPU

    height = max(64, height - height % 16)
    width = max(64, width - width % 16)

    logger.info(
        tr(
            "sample_prompt_summary",
            prompt=prompt,
            width=width,
            height=height,
            steps=sample_steps,
            scale=scale,
        )
    )
    logger.info(
        f"Anima sampler: {sampler}, scheduler: {scheduler}, "
        f"LoRA strength: {effective_sample_strength}, flow shift: {flow_shift}"
    )

    # Encode prompt
    trace_mark(args, "sample.text_encoding.before", width=width, height=height)
    def encode_prompt(prpt):
        if sample_prompts_te_outputs and prpt in sample_prompts_te_outputs:
            return sample_prompts_te_outputs[prpt]
        if text_encoder is not None:
            tokens = tokenize_strategy.tokenize(prpt)
            # Sampling must never apply the training caption/embedding dropout.
            encoded = text_encoding_strategy.encode_tokens(
                tokenize_strategy, [text_encoder], tokens, enable_dropout=False
            )
            return encoded
        return None

    encoded = encode_prompt(prompt)
    if encoded is None:
        logger.warning(tr("cannot_encode_prompt"))
        return

    prompt_embeds, attn_mask, t5_input_ids, t5_attn_mask = encoded

    # Convert to tensors if numpy
    if isinstance(prompt_embeds, np.ndarray):
        prompt_embeds = torch.from_numpy(prompt_embeds).unsqueeze(0)
        attn_mask = torch.from_numpy(attn_mask).unsqueeze(0)
        t5_input_ids = torch.from_numpy(t5_input_ids).unsqueeze(0)
        t5_attn_mask = torch.from_numpy(t5_attn_mask).unsqueeze(0)

    prompt_embeds = prompt_embeds.to(accelerator.device, dtype=dit.t_embedding_norm.weight.dtype)
    attn_mask = attn_mask.to(accelerator.device)
    t5_input_ids = t5_input_ids.to(accelerator.device, dtype=torch.long)
    t5_attn_mask = t5_attn_mask.to(accelerator.device)

    # Process through LLM adapter if available
    if dit.use_llm_adapter and hasattr(dit, 'llm_adapter'):
        crossattn_emb = dit.llm_adapter(
            source_hidden_states=prompt_embeds,
            target_input_ids=t5_input_ids,
            target_attention_mask=t5_attn_mask,
            source_attention_mask=attn_mask,
        )
        crossattn_emb[~t5_attn_mask.bool()] = 0
    else:
        crossattn_emb = prompt_embeds

    # Encode negative prompt for CFG
    neg_crossattn_emb = None
    neg_encoded = neg_pe = neg_am = neg_t5_ids = neg_t5_am = None
    if scale > 1.0 and negative_prompt is not None:
        neg_encoded = encode_prompt(negative_prompt)
        if neg_encoded is not None:
            neg_pe, neg_am, neg_t5_ids, neg_t5_am = neg_encoded
            if isinstance(neg_pe, np.ndarray):
                neg_pe = torch.from_numpy(neg_pe).unsqueeze(0)
                neg_am = torch.from_numpy(neg_am).unsqueeze(0)
                neg_t5_ids = torch.from_numpy(neg_t5_ids).unsqueeze(0)
                neg_t5_am = torch.from_numpy(neg_t5_am).unsqueeze(0)

            neg_pe = neg_pe.to(accelerator.device, dtype=dit.t_embedding_norm.weight.dtype)
            neg_am = neg_am.to(accelerator.device)
            neg_t5_ids = neg_t5_ids.to(accelerator.device, dtype=torch.long)
            neg_t5_am = neg_t5_am.to(accelerator.device)

            if dit.use_llm_adapter and hasattr(dit, 'llm_adapter'):
                neg_crossattn_emb = dit.llm_adapter(
                    source_hidden_states=neg_pe,
                    target_input_ids=neg_t5_ids,
                    target_attention_mask=neg_t5_am,
                    source_attention_mask=neg_am,
                )
                neg_crossattn_emb[~neg_t5_am.bool()] = 0
            else:
                neg_crossattn_emb = neg_pe

    trace_mark(args, "sample.text_encoding.after")
    original_blocks_to_swap = getattr(dit, "blocks_to_swap", 0)
    original_network_multiplier = getattr(network, "multiplier", 1.0) if can_set_strength else None

    try:
        if can_set_strength:
            network.set_multiplier(sample_strength)
        elif sample_strength != 1.0:
            logger.warning(
                "Sample LoRA strength was ignored because this training mode has no adjustable network multiplier."
            )

        if original_blocks_to_swap and original_blocks_to_swap > 0:
            trace_mark(args, "sample.all_blocks_to_gpu.before")
            logger.info(tr("disable_block_swap_for_sampling"))
            from library.custom_offloading_utils import weighs_to_device
            for block in dit.blocks:
                weighs_to_device(block, accelerator.device)
            if dit_secondary is not None:
                sec_device = next(dit_secondary.parameters()).device
                for block in dit_secondary.blocks:
                    weighs_to_device(block, sec_device)
            torch.cuda.synchronize()
            dit.blocks_to_swap = 0
            if dit_secondary is not None:
                dit_secondary.blocks_to_swap = 0
            trace_mark(args, "sample.all_blocks_to_gpu.after")

        # Generate sample
        clean_memory_on_device(accelerator.device)
        trace_mark(args, "sample.denoise.before")
        latents = do_sample(
            height, width, seed, dit, crossattn_emb,
            sample_steps, dit.t_embedding_norm.weight.dtype,
            accelerator.device, scale, neg_crossattn_emb,
            dit_secondary=dit_secondary,
            sampler=sampler,
            scheduler=scheduler,
            flow_shift=flow_shift,
        )
        trace_mark(args, "sample.denoise.after")

    except torch.cuda.OutOfMemoryError as e:
        if original_blocks_to_swap and original_blocks_to_swap > 0:
            logger.warning(tr("sampling_oom_fallback"))
            clean_memory_on_device(accelerator.device)
            
            # Restore block swap early
            dit.blocks_to_swap = original_blocks_to_swap
            dit.prepare_block_swap_before_forward()  # Move blocks back to CPU
            
            if dit_secondary is not None:
                dit_secondary.blocks_to_swap = original_blocks_to_swap
                dit_secondary.prepare_block_swap_before_forward()

            clean_memory_on_device(accelerator.device)
            
            # Retry sample generation
            latents = do_sample(
                height, width, seed, dit, crossattn_emb,
                sample_steps, dit.t_embedding_norm.weight.dtype,
                accelerator.device, scale, neg_crossattn_emb,
                dit_secondary=dit_secondary,
                sampler=sampler,
                scheduler=scheduler,
                flow_shift=flow_shift,
            )
        else:
            raise e

    finally:
        if can_set_strength:
            network.set_multiplier(original_network_multiplier)
        if original_blocks_to_swap and original_blocks_to_swap > 0:
            if getattr(dit, "blocks_to_swap", 0) == 0:
                logger.info(tr("restore_block_swap"))
                dit.blocks_to_swap = original_blocks_to_swap
                dit.prepare_block_swap_before_forward()
            if dit_secondary is not None and getattr(dit_secondary, "blocks_to_swap", 0) == 0:
                dit_secondary.blocks_to_swap = original_blocks_to_swap
                dit_secondary.prepare_block_swap_before_forward()
            clean_memory_on_device(accelerator.device)

    # Conditioning is no longer used by decode. empty_cache alone cannot free
    # tensors still held by these local variables.
    encoded = prompt_embeds = attn_mask = t5_input_ids = t5_attn_mask = None
    neg_encoded = neg_pe = neg_am = neg_t5_ids = neg_t5_am = None
    crossattn_emb = neg_crossattn_emb = None
    trace_mark(args, "sample.conditions_released")

    # Decode latents
    clean_memory_on_device(accelerator.device)
    org_decode_device = next(vae.parameters()).device
    try:
        trace_mark(args, "sample.vae_upload.before")
        vae.to(accelerator.device)
        trace_mark(args, "sample.vae_upload.after")
        perf.stage("vae")
        decoded = vae.decode(latents.to(accelerator.device, dtype=next(vae.parameters()).dtype), vae_scale)
        trace_mark(args, "sample.vae_decode.after")
    finally:
        if hasattr(vae, "clear_cache"):
            vae.clear_cache()
        vae.to(org_decode_device)
    del latents
    clean_memory_on_device(accelerator.device)
    trace_mark(args, "sample.vae_offload.after")

    # Convert to image
    image = decoded.float()
    image = torch.clamp((image + 1.0) / 2.0, min=0.0, max=1.0)[0]
    # Remove temporal dim if present
    if image.ndim == 4:
        image = image[:, 0, :, :]
    decoded_np = 255.0 * np.moveaxis(image.cpu().numpy(), 0, 2)
    decoded_np = decoded_np.astype(np.uint8)

    image = Image.fromarray(decoded_np)
    del decoded
    trace_mark(args, "sample.image_on_cpu")
    
    # Prepare metadata
    if save_image:
        png_info = PngInfo()
        params_str = prompt
        if negative_prompt:
            params_str += f"\nNegative prompt: {negative_prompt}"
        params_str += (
            f"\nSteps: {sample_steps}, Sampler: {sampler.title()}, "
            f"Scheduler: {scheduler.title()}, CFG scale: {scale}, "
            f"LoRA strength: {effective_sample_strength}, "
            f"Seed: {seed if seed is not None else -1}, Size: {width}x{height}"
        )
        png_info.add_text("parameters", params_str)

        ts_str = time.strftime("%Y%m%d%H%M%S", time.localtime())
        num_suffix = f"e{epoch:06d}" if epoch is not None else f"{steps:06d}"
        seed_suffix = "" if seed is None else f"_{seed}"
        rank = accelerator.process_index
        rank_suffix = f"_gpu{rank}" if accelerator.num_processes > 1 else ""
        i = prompt_dict.get("enum", 0)
        img_filename = f"{'' if args.output_name is None else args.output_name + '_'}{num_suffix}_{i:02d}_{ts_str}{seed_suffix}{rank_suffix}.png"
        perf.stage("write")
        image.save(os.path.join(save_dir, img_filename), pnginfo=png_info)
        perf.stage("idle")

        # Log to wandb if enabled (main process only to avoid duplicate logging)
        if accelerator.is_main_process and "wandb" in [tracker.name for tracker in accelerator.trackers]:
            wandb_tracker = accelerator.get_tracker("wandb")
            import wandb
            wandb_tracker.log({f"sample_{i}": wandb.Image(image, caption=prompt)}, commit=False)

