"""
Realistic example: a small Transformer encoder for MLX Auto-Optimizer.

Unlike the toy MLP, this workload is large enough that optimization choices
(precision, compile/fusion, batch size, device) produce meaningful, non-noise
differences in throughput and latency.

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

VOCAB_SIZE = 8192
SEQ_LEN = 128
DIM = 256
NUM_HEADS = 8
NUM_LAYERS = 4
MLP_RATIO = 4


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = [
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        h = self.norm1(x)
        x = x + self.attn(h, h, h)
        h = self.norm2(x)
        for layer in self.mlp:
            h = layer(h)
        return x + h


class TinyTransformer(nn.Module):
    """Compact Transformer encoder with a language-modeling head."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        dim: int = DIM,
        num_heads: int = NUM_HEADS,
        num_layers: int = NUM_LAYERS,
        seq_len: int = SEQ_LEN,
        mlp_ratio: int = MLP_RATIO,
    ) -> None:
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, dim)
        self.pos_embed = nn.Embedding(seq_len, dim)
        self.blocks = [TransformerBlock(dim, num_heads, mlp_ratio) for _ in range(num_layers)]
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)
        self._seq_len = seq_len

    def __call__(self, tokens: mx.array) -> mx.array:
        positions = mx.arange(tokens.shape[1])
        x = self.token_embed(tokens) + self.pos_embed(positions)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x)


def build_model() -> TinyTransformer:
    return TinyTransformer()


def get_sample_input(batch_size: int = 32) -> mx.array:
    return mx.random.randint(0, VOCAB_SIZE, (batch_size, SEQ_LEN))


def loss_fn(model: TinyTransformer, batch: mx.array) -> mx.array:
    logits = model(batch)
    # Next-token prediction: shift targets by one position.
    logits = logits[:, :-1]
    targets = batch[:, 1:]
    return mx.mean(
        nn.losses.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    )


def make_optimizer() -> optim.Optimizer:
    return optim.AdamW(learning_rate=3e-4)
