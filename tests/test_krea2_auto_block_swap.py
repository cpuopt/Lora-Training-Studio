import argparse
import math
import os
import random
import sys
from contextlib import contextmanager
from multiprocessing import Value
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

# Keep CPU-only unit tests independent of Triton's native CUDA driver compilation.
sys.modules["triton"] = None
sys.modules["triton.language"] = None

from accelerate import Accelerator
from torch.utils.data import DataLoader

from musubi_tuner.krea2_train_network import Krea2NetworkTrainer
from musubi_tuner.training.perf_recorder import perf


class DummyGradientState:
    def __init__(self):
        self.sync_gradients = True
        self.active_dataloader = None

    @property
    def end_of_dataloader(self):
        return self.active_dataloader is not None and self.active_dataloader.end_of_dataloader


class DummyDataLoader(list):
    end_of_dataloader = False

    def __iter__(self):
        for index, batch in enumerate(super().__iter__()):
            self.end_of_dataloader = index == len(self) - 1
            yield batch


class DummyAccelerator:
    def __init__(self, grad_accum: int):
        self.device = torch.device("cpu")
        self.gradient_accumulation_steps = grad_accum
        self.step = 0
        self.gradient_state = DummyGradientState()
        self.is_main_process = True
        self.is_local_main_process = False
        self.trackers = []
        self.optimizer_step_was_skipped = False

    @property
    def sync_gradients(self):
        return self.gradient_state.sync_gradients

    @contextmanager
    def accumulate(self, _model):
        self.step = 0 if self.gradient_state.end_of_dataloader else self.step + 1
        self.gradient_state.sync_gradients = (self.step % self.gradient_accumulation_steps == 0)
        yield

    def backward(self, loss):
        loss.backward()

    def unwrap_model(self, model):
        return model

    def clip_grad_norm_(self, params, max_norm):
        torch.nn.utils.clip_grad_norm_(params, max_norm)

    def print(self, *args, **kwargs):
        pass

    def init_trackers(self, *args, **kwargs):
        pass

    def log(self, *args, **kwargs):
        pass

    def wait_for_everyone(self):
        pass

    def end_training(self):
        pass


class DummyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0, -2.0, 0.5]))

    def on_epoch_start(self, transformer):
        pass

    def on_step_start(self):
        pass

    def get_trainable_params(self):
        return [self.weight]

    def save_weights(self, *args, **kwargs):
        pass


class DummyTransformer(nn.Module):
    def __init__(self, num_blocks=6, blocks_to_swap=0):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(3, 3) for _ in range(num_blocks)])
        self.blocks_to_swap = blocks_to_swap
        self.reconfigure_calls = []

    def max_blocks_to_swap(self):
        return len(self.blocks) - 2

    def reconfigure_block_swap(self, num_blocks, config):
        self.reconfigure_calls.append(num_blocks)
        self.blocks_to_swap = num_blocks


class DummyScheduler:
    def step(self):
        pass

    def get_last_lr(self):
        return [1e-4]


class DummyAcceleratedOptimizer:
    """Mirrors accelerate.optimizer.AcceleratedOptimizer: step/zero_grad only run when sync_gradients is True."""

    def __init__(self, optimizer, accelerator):
        self.optimizer = optimizer
        self.accelerator = accelerator

    def step(self):
        if self.accelerator.sync_gradients:
            self.optimizer.step()

    def zero_grad(self, set_to_none=True):
        if self.accelerator.sync_gradients:
            self.optimizer.zero_grad(set_to_none=set_to_none)


class DummyDatasetGroup:
    num_train_items = 6
    datasets = [SimpleNamespace(batch_size=1, get_metadata=lambda: {})]


def _make_args(grad_accum=1, auto_swap=True, blocks_to_swap=0, max_steps=2):
    return argparse.Namespace(
        gradient_accumulation_steps=grad_accum,
        max_train_steps=max_steps,
        output_dir=".",
        output_name="test_run",
        network_args=None,
        learning_rate=0.1,
        gradient_checkpointing=True,
        gradient_checkpointing_cpu_offload=False,
        lr_warmup_steps=0,
        lr_scheduler="constant",
        network_module="musubi_tuner.networks.lora_krea2",
        network_dim=4,
        network_alpha=4,
        network_dropout=0.0,
        mixed_precision="bf16",
        seed=42,
        training_comment="",
        max_grad_norm=0.0,
        fp8_base=False,
        full_fp16=False,
        full_bf16=False,
        weighting_scheme="none",
        logit_mean=0.0,
        logit_std=1.0,
        mode_scale=1.29,
        guidance_scale=1.0,
        timestep_sampling="krea2_shift",
        sigmoid_scale=1.0,
        discrete_flow_shift=2.5,
        dit=None,
        vae=None,
        log_config=False,
        wandb_run_name=None,
        log_tracker_config=None,
        log_tracker_name=None,
        save_precision="bf16",
        no_metadata=True,
        metadata_title=None,
        min_timestep=None,
        max_timestep=None,
        metadata_reso=None,
        metadata_author=None,
        metadata_description=None,
        metadata_license=None,
        metadata_tags=None,
        metadata_arch=None,
        huggingface_repo_id=None,
        sample_every_n_steps=None,
        sample_every_n_epochs=None,
        sample_at_first=False,
        save_every_n_steps=None,
        save_every_n_epochs=None,
        save_last_n_steps=None,
        save_last_n_epochs=None,
        save_state=False,
        save_state_on_train_end=False,
        log_grad_metrics=False,
        scale_weight_norms=None,
        blocks_to_swap=blocks_to_swap,
        block_swap_h2d_only=False,
        block_swap_ring_size=2,
        use_pinned_memory_for_block_swap=False,
        compile=False,
        vram_guard_auto_block_swap=auto_swap,
    )


class TestableKrea2Trainer(Krea2NetworkTrainer):
    def __init__(self, fail_on_calls=None):
        super().__init__()
        self.fail_on_calls = set(fail_on_calls or [])
        self.call_count = 0
        self.seen_noises = []
        self.sync_history = []

    def process_batch(self, args, accelerator, transformer, network, batch, latents, noise, *rest):
        self.call_count += 1
        self.sync_history.append(accelerator.sync_gradients)
        if self.call_count in self.fail_on_calls:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
        self.seen_noises.append(noise.clone())
        # Deterministic differentiable loss depending on both batch latents, noise, and trainable weight
        loss = ((network.weight * (latents.squeeze() + noise.squeeze())) ** 2).sum()
        return loss, {}

    def extra_metadata(self, args):
        return {}

    def extra_step_logs(self, args, logs):
        return {}


def _run_case(grad_accum, batches, fail_on_calls, auto_swap=True, blocks_to_swap=0, *, accelerator=None):
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)

    trainer = TestableKrea2Trainer(fail_on_calls=fail_on_calls)
    trainer.blocks_to_swap = blocks_to_swap
    args = _make_args(
        grad_accum=grad_accum, auto_swap=auto_swap, blocks_to_swap=blocks_to_swap, max_steps=math.ceil(len(batches) / grad_accum)
    )
    net = DummyNetwork()
    tx = DummyTransformer(num_blocks=6, blocks_to_swap=blocks_to_swap)
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    if accelerator is not None:
        acc = accelerator
        net, opt, batches = acc.prepare(net, opt, DataLoader(batches, batch_size=1, shuffle=False))
    else:
        acc = DummyAccelerator(grad_accum)
        batches = DummyDataLoader(batches)
        acc.gradient_state.active_dataloader = batches
        opt = DummyAcceleratedOptimizer(opt, acc)
    sched = DummyScheduler()

    trainer._run_training_loop(
        args=args,
        accelerator=acc,
        session_id=1,
        training_started_at=0,
        train_dataset_group=DummyDatasetGroup(),
        train_dataloader=batches,
        current_epoch=Value("i", 0),
        transformer=tx,
        network=net,
        training_model=net,
        optimizer=opt,
        optimizer_name="SGD",
        optimizer_args="",
        optimizer_train_fn=lambda: None,
        optimizer_eval_fn=lambda: None,
        lr_scheduler=sched,
        lr_descriptions=None,
        sample_resources=None,
        sample_parameters=None,
        dit_dtype=torch.float32,
        network_dtype=torch.float32,
    )
    return net.weight.detach().clone(), tx, args, trainer


def test_grad_accum_oom_replay_matches_clean_run_exactly():
    batches = [{"latents": torch.tensor([float(i + 1), float(i + 2), float(i + 3)])} for i in range(6)]
    ref_weight, _, _, ref_trainer = _run_case(grad_accum=3, batches=batches, fail_on_calls=set())

    # Fail on 3rd micro-batch of window 1 (call #3) -> must clear grads from calls #1 & #2,
    # bump blocks_to_swap 0 -> 1, restore RNG & accum state, and replay all 3 micro-batches!
    emitted = []
    orig_emit = perf.emit
    orig_enabled = perf.enabled
    perf.enabled = True
    perf.emit = lambda kind, **kw: emitted.append((kind, kw))
    try:
        oom_weight, tx, args, oom_trainer = _run_case(grad_accum=3, batches=batches, fail_on_calls={3}, blocks_to_swap=0)
    finally:
        perf.emit = orig_emit
        perf.enabled = orig_enabled

    assert torch.allclose(oom_weight, ref_weight, atol=1e-6), f"Weight mismatch: {oom_weight} vs {ref_weight}"
    assert tx.blocks_to_swap == 1
    assert args.blocks_to_swap == 1
    assert tx.reconfigure_calls == [1]
    swap_events = [kw for kind, kw in emitted if kind == "block_swap_adjust"]
    assert len(swap_events) == 1
    assert swap_events[0]["fromBlocks"] == 0
    assert swap_events[0]["toBlocks"] == 1
    assert swap_events[0]["maxBlocks"] == 4
    print("PASS: test_grad_accum_oom_replay_matches_clean_run_exactly")


def test_last_batch_oom_replay_syncs_only_on_last_batch():
    batches = [{"latents": torch.ones(3) * i} for i in range(3)]
    ref_weight, *_ = _run_case(3, batches, set())
    retry_weight, *_ = _run_case(3, batches, {3, 4})
    torch.testing.assert_close(retry_weight, ref_weight, rtol=0, atol=0)


def test_accelerate_oom_replay_in_partial_final_window_matches_clean_run():
    # Windows [1, 2, 3] and [4, 5]. Only the prepared loader's end flag forces sync at 5.
    batches = [{"latents": torch.full((3,), float(i))} for i in range(1, 6)]
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=3)
    ref_weight, _, _, clean = _run_case(3, batches, set(), accelerator=accelerator)
    accelerator.free_memory()
    retry_weight, tx, _, retry = _run_case(3, batches, {5}, accelerator=accelerator)

    assert clean.sync_history == [False, False, True, False, True]
    assert tx.reconfigure_calls == [1]
    assert retry.sync_history == clean.sync_history + [False, True]
    torch.testing.assert_close(retry_weight, ref_weight, rtol=0, atol=0)


def test_oom_at_max_blocks_reraises():
    batches = [{"latents": torch.tensor([1.0, 2.0, 3.0])}]
    try:
        _run_case(grad_accum=1, batches=batches, fail_on_calls={1}, blocks_to_swap=4)
    except torch.OutOfMemoryError:
        print("PASS: test_oom_at_max_blocks_reraises")
        return
    raise AssertionError("Expected OutOfMemoryError when already at max_blocks_to_swap")


def test_oom_when_disabled_reraises():
    batches = [{"latents": torch.tensor([1.0, 2.0, 3.0])}]
    try:
        _run_case(grad_accum=1, batches=batches, fail_on_calls={1}, auto_swap=False, blocks_to_swap=0)
    except torch.OutOfMemoryError:
        print("PASS: test_oom_when_disabled_reraises")
        return
    raise AssertionError("Expected OutOfMemoryError when vram_guard_auto_block_swap is disabled")


if __name__ == "__main__":
    test_grad_accum_oom_replay_matches_clean_run_exactly()
    test_last_batch_oom_replay_syncs_only_on_last_batch()
    test_accelerate_oom_replay_in_partial_final_window_matches_clean_run()
    test_oom_at_max_blocks_reraises()
    test_oom_when_disabled_reraises()
    print("ALL PYTHON TESTS PASSED")
