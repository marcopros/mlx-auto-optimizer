"""Tests for search strategies."""

from mlx_auto_optimizer.config_space import SearchSpace
from mlx_auto_optimizer.optimizer import BayesianOptimization, RandomSearch, SearchState


def test_random_search_suggests_valid_configs():
    space = SearchSpace()
    state = SearchState()
    state.rng.seed(0)
    strategy = RandomSearch(seed=0)
    cfg = strategy.suggest(space, state)
    assert cfg.batch_size in space.batch_sizes


def test_bayesian_registers_and_improves():
    space = SearchSpace()
    state = SearchState()
    state.rng.seed(42)
    strategy = BayesianOptimization(seed=42)

    for i in range(5):
        cfg = strategy.suggest(space, state)
        strategy.register(state, cfg, float(i))

    best = state.best()
    assert best is not None
    assert best.score == 4.0
