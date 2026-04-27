"""
Quantization-Aware Training (QAT) utilities for unlearning.
Wraps nn.Linear layers with fake quantization using straight-through estimators.

During forward pass, weights are quantized to simulate 4-bit RTN quantization.
Gradients flow through via STE (straight-through estimator), forcing the model
to learn weight changes that survive real post-training quantization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FakeQuantLinear(nn.Module):
    """Drop-in replacement for nn.Linear that applies fake quantization via STE."""

    def __init__(self, linear: nn.Linear, num_bits: int = 4):
        super().__init__()
        # Share the same Parameter objects (not copies)
        self.weight = linear.weight
        self.bias = linear.bias
        self.num_bits = num_bits
        self.in_features = linear.in_features
        self.out_features = linear.out_features

    def forward(self, x):
        w = self.weight
        # Per-channel symmetric quantization (matches BitsAndBytes RTN behavior)
        max_val = w.abs().amax(dim=1, keepdim=True)
        qmax = 2 ** (self.num_bits - 1) - 1
        scale = max_val / qmax
        # Avoid division by zero for zero rows
        scale = scale.clamp(min=1e-8)
        w_q = torch.round(w / scale) * scale
        # STE: forward uses quantized weights, backward flows through original
        w_fake = w + (w_q - w).detach()
        return F.linear(x, w_fake, self.bias)

    def extra_repr(self):
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'bias={self.bias is not None}, bits={self.num_bits}')


def apply_fake_quantization(model: nn.Module, num_bits: int = 4) -> list:
    """
    Replace all nn.Linear modules in the model with FakeQuantLinear.

    Args:
        model: The model to wrap.
        num_bits: Number of quantization bits (default: 4).

    Returns:
        replacements: List of (parent_module, child_name, original_linear) tuples
                      for restoring originals later.
    """
    replacements = []

    for name, module in list(model.named_modules()):
        for child_name in list(module._modules.keys()):
            child = module._modules[child_name]
            if isinstance(child, nn.Linear):
                fake_quant = FakeQuantLinear(child, num_bits=num_bits)
                module._modules[child_name] = fake_quant
                replacements.append((module, child_name, child))

    return replacements


def remove_fake_quantization(replacements: list):
    """
    Restore original nn.Linear modules from the replacements list.
    Since FakeQuantLinear shares nn.Parameter objects with the original,
    restored modules already have the updated (trained) weights.
    """
    for parent, child_name, original in replacements:
        parent._modules[child_name] = original
