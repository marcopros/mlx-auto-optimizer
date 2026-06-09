"""
Heavy example: a GPT-style causal decoder for MLX Auto-Optimizer.

This is a compute-bound workload (~40M parameters by default: 8 layers,
512-dim, 256-token context). Unlike the toy MLP and the small encoder,
optimization choices here — mixed precision, operator fusion via mx.compile,
and batch size — produce clearly measurable differences in throughput/latency.

The architecture is configurable via environment variables, so you can scale
the workload without editing code:

    GPT_LAYERS=12 GPT_DIM=768 GPT_HEADS=12 GPT_SEQ_LEN=512 GPT_VOCAB=32000 \\
        python auto_tuner.py --model examples/gpt.py --trials 12

Contract (preferred):
  - build_model() -> nn.Module
  - get_sample_input(batch_size) -> mx.array
  - loss_fn(model, batch) -> scalar          (pure: no mx.eval, no optimizer)
  - make_optimizer() -> mlx.optimizers.Optimizer   (optional)
"""

from __future__ import annotations

import os

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


VOCAB_SIZE = _env_int("GPT_VOCAB", 16_000)
SEQ_LEN = _env_int("GPT_SEQ_LEN", 256)
DIM = _env_int("GPT_DIM", 512)
NUM_HEADS = _env_int("GPT_HEADS", 8)
NUM_LAYERS = _env_int("GPT_LAYERS", 8)
MLP_RATIO = _env_int("GPT_MLP_RATIO", 4)

if DIM % NUM_HEADS != 0:
    raise ValueError(f"GPT_DIM ({DIM}) must be divisible by GPT_HEADS ({NUM_HEADS})")


def _causal_mask(seq_len: int, dtype: mx.Dtype) -> mx.array:
    idx = mx.arange(seq_len)
    # 0 where a query may attend (key <= query), large negative otherwise.
    mask = (idx[None, :] > idx[:, None]).astype(dtype) * mx.array(-1e9, dtype=dtype)
    return mask


class GPTBlock(nn.Module):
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

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, mask=mask)
        h = self.norm2(x)
        for layer in self.mlp:
            h = layer(h)
        return x + h


class GPT(nn.Module):
    """Compact GPT-style causal language model."""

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
        self.blocks = [GPTBlock(dim, num_heads, mlp_ratio) for _ in range(num_layers)]
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def __call__(self, tokens: mx.array) -> mx.array:
        positions = mx.arange(tokens.shape[1])
        x = self.token_embed(tokens) + self.pos_embed(positions)
        mask = _causal_mask(tokens.shape[1], x.dtype)
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        return self.head(x)


def build_model() -> GPT:
    return GPT()


def get_sample_input(batch_size: int = 16) -> mx.array:
    return mx.random.randint(0, VOCAB_SIZE, (batch_size, SEQ_LEN))


def loss_fn(model: GPT, batch: mx.array) -> mx.array:
    logits = model(batch)[:, :-1]
    targets = batch[:, 1:]
    return mx.mean(
        nn.losses.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    )


def make_optimizer() -> optim.Optimizer:
    return optim.AdamW(learning_rate=3e-4)
