"""Tiny CUDA parity checks. No model files, job configs or datasets needed."""
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from musubi_tuner.modules import convrot_int8_kernels as k
from musubi_tuner.modules import convrot_int8_utils as u
from musubi_tuner.networks.lora import LoRAModule


@unittest.skipUnless(torch.cuda.is_available() and k.HAS_TRITON, "requires CUDA and Triton")
class TestConvRotLoRA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_native_layout(self):
        for n, width, gs in [(193, 512, 256), (320, 192, 64)]:
            w = torch.randint(-127, 128, (n, width), device="cuda", dtype=torch.int8)
            s = torch.rand(n, 1, device="cuda") * 0.01
            grad = torch.randn(n, 73, device="cuda", dtype=torch.bfloat16).T
            # Previous implementation, only used here as a regression oracle.
            old = k.int8_linear((grad * s.T.to(grad.dtype)).contiguous(), w.T.contiguous(),
                                s.new_ones(1), None, grad.dtype, False, gs)
            expected = k._rotate_activation(old, k._build_hadamard(gs, grad.device, grad.dtype), gs)
            torch.testing.assert_close(k.int8_backward(grad, w, s, gs), expected, rtol=0, atol=0)

    def compare(self, mode, gs, rank, dtype, use_checkpoint=False):
        width, n = gs * 2, 193
        base = nn.Linear(width, n, device="cuda")
        base.weight = nn.Parameter(torch.randint(-127, 128, (n, width), device="cuda", dtype=torch.int8), False)
        base.register_buffer("scale_weight", torch.rand(n, 1, device="cuda") * .001)
        u._patch_convrot_int8_linear(base, gs, mode)
        lora = LoRAModule("test", base, multiplier=.75, lora_dim=rank, alpha=rank / 2,
                          dropout=.2, rank_dropout=.25).cuda()
        nn.init.normal_(lora.lora_up.weight, std=.2)
        lora.apply_to()
        x = torch.randn(2, 3, 13, width, device="cuda", requires_grad=True)
        grad = torch.randn(*x.shape[:-1], n, device="cuda", dtype=dtype)
        def run(fuse):
            torch.manual_seed(8)
            lora.convrot_lora_fusion = fuse
            with torch.autocast("cuda", dtype):
                y = checkpoint(base, x, use_reentrant=False) if use_checkpoint else base(x)
            return (y,) + torch.autograd.grad(y, (x, lora.lora_down.weight, lora.lora_up.weight, base.bias), grad)
        ref = run(False)
        with patch.object(u, "int8_linear", wraps=k.int8_linear) as called:
            got = run(True)
            self.assertIn("x_down", called.call_args.kwargs)
        for label, a, b in zip(("y", "dx", "down", "up", "bias"), ref, got):
            self.assertEqual(a.dtype, b.dtype)
            relative = ((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-8)).item()
            self.assertLess(relative, .012 if dtype == torch.bfloat16 else .003, (label, mode, relative))
        with torch.autocast("cuda", dtype), torch.no_grad():
            lora.enabled = False
            base_only = base(x)
            lora.enabled = True
            lora.module_dropout = 1.
            torch.testing.assert_close(base(x), base_only)

    def test_int8(self):
        self.compare("int8", 256, 32, torch.bfloat16, True)

    def test_bf16_backward(self):
        self.compare("bf16", 64, 12, torch.bfloat16)

    def test_fp16(self):
        self.compare("int8", 64, 12, torch.float16)

    def test_original_basis_without_input_grad(self):
        # At zero base scale any accidental rotation of the adapter input is immediately visible.
        base = nn.Linear(256, 128, bias=False, device="cuda")
        base.weight = nn.Parameter(torch.zeros_like(base.weight, dtype=torch.int8), False)
        base.register_buffer("scale_weight", torch.ones(128, 1, device="cuda"))
        u._patch_convrot_int8_linear(base, 256, "int8")
        lora = LoRAModule("test", base, 1., 32, 32).cuda()
        nn.init.normal_(lora.lora_up.weight, std=.1)
        lora.apply_to()
        lora.convrot_lora_fusion = True
        x = torch.randn(1, 67, 256, device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            y = base(x)
            expected = lora.lora_up(lora.lora_down(x))
        torch.testing.assert_close(y, expected, atol=.003, rtol=.01)
        for actual, ref in zip(torch.autograd.grad(y.sum(), tuple(lora.parameters())),
                               torch.autograd.grad(expected.sum(), tuple(lora.parameters()))):
            torch.testing.assert_close(actual, ref, atol=.003, rtol=.01)


if __name__ == "__main__":
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.05)
    unittest.main()
