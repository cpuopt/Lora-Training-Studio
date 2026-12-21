"""Exercise Krea 2 training and preview adapters without loading a DiT."""
import json
import unittest

import torch
from torch import nn

from musubi_tuner.networks import lora_krea2


def tiny_model():
    model = nn.Module()
    model.first = nn.Linear(8, 8)
    model.blocks = nn.ModuleList([nn.Module()])
    model.blocks[0].attn = nn.Module()
    model.blocks[0].attn.wq = nn.Linear(8, 8)
    model.blocks[0].attn.wk = nn.Linear(8, 8)
    return model.requires_grad_(False)


class TestSelection(unittest.TestCase):
    def test_training_and_preview(self):
        model = tiny_model()
        plan = {"first": [2, 1.5], "blocks.0.attn.wq": [4, 4]}
        net = lora_krea2.create_arch_network(1, 8, 8, None, [], model, krea2_layers=json.dumps(plan))
        net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
        self.assertEqual([m.lora_down.out_features for m in net.unet_loras], [2, 4])
        self.assertEqual([m.scale for m in net.unet_loras], [0.75, 1.0])
        for layer in net.unet_loras:
            layer.convrot_lora_fusion = True
        model.blocks[0].attn.wq(model.first(torch.randn(3, 8))).sum().backward()
        self.assertTrue(all(m.lora_up.weight.grad is not None for m in net.unet_loras))
        state = net.state_dict()
        self.assertFalse(any("attn_wk" in key for key in state))
        preview = tiny_model()
        restored = lora_krea2.create_arch_network_from_weights(1, state, [], preview, for_inference=True)
        restored.apply_to(None, preview, apply_text_encoder=False, apply_unet=True)
        restored.load_state_dict(state, strict=True)
        self.assertEqual([m.scale for m in restored.unet_loras], [0.75, 1.0])

    def test_invalid_plan(self):
        for bad in [{}, {"missing": [1, 1]}, {"first": [0, 1]}, {"first": [1, -1]}]:
            with self.assertRaises(ValueError):
                lora_krea2.create_arch_network(1, 8, 8, None, [], tiny_model(), krea2_layers=json.dumps(bad))


if __name__ == "__main__":
    unittest.main()
