"""Tests for configuration search space."""

from mlx_auto_optimizer.config_space import OptimizationConfig, SearchSpace


def test_config_id_is_stable():
    cfg = OptimizationConfig(batch_size=32, precision="fp16", device="gpu")
    assert cfg.config_id().startswith("bs32_fp16_gpu")


def test_random_sample_is_valid():
    space = SearchSpace()
    rng_seed = __import__("random").Random(0)
    cfg = space.sample_random(rng_seed)
    assert cfg.batch_size in space.batch_sizes
    assert cfg.precision in space.precisions


def test_encode_decode_roundtrip():
    space = SearchSpace()
    original = OptimizationConfig(
        batch_size=64,
        precision="fp16",
        device="gpu",
        use_compile=True,
        num_threads=12,
    )
    decoded = space.decode(space.encode(original))
    assert decoded.batch_size == original.batch_size
    assert decoded.precision == original.precision
    assert decoded.device == original.device
    assert decoded.use_compile == original.use_compile
