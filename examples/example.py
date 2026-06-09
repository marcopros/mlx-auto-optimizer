"""
Toy MLP example for MLX Auto-Optimizer (fast smoke test).

This model is intentionally tiny and overhead-bound, so auto-tuning gains are
mostly noise. Use it to validate the pipeline; use examples/transformer.py for
a workload where optimization choices actually matter.

Contract (preferred):
  - build_model() -> nn.Module
  - get_sample_input(batch_size) -> mx.array
  - loss_fn(model, batch) -> scalar          (pure: no mx.eval, no optimizer)
  - make_optimizer() -> mlx.optimizers.Optimizer   (optional)
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim


class MLP(nn.Module):
    def __init__(self, dim: int = 256, hidden: int = 512, num_classes: int = 10):
        super().__init__()
        self.layers = [
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


def build_model() -> MLP:
    return MLP()


def get_sample_input(batch_size: int = 32) -> mx.array:
    return mx.random.normal((batch_size, 256))


def loss_fn(model: MLP, batch: mx.array) -> mx.array:
    logits = model(batch)
    targets = mx.zeros((batch.shape[0],), dtype=mx.int32)
    return mx.mean(nn.losses.cross_entropy(logits, targets))


def make_optimizer() -> optim.Optimizer:
    return optim.Adam(learning_rate=1e-3)
