"""Search algorithms for exploring the optimization configuration space."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from mlx_auto_optimizer.config_space import OptimizationConfig, SearchSpace


@dataclass
class SearchTrial:
    config: OptimizationConfig
    score: float | None = None


@dataclass
class SearchState:
    trials: list[SearchTrial] = field(default_factory=list)
    rng: random.Random = field(default_factory=random.Random)

    def observed(self) -> list[SearchTrial]:
        return [t for t in self.trials if t.score is not None]

    def best(self) -> SearchTrial | None:
        observed = self.observed()
        if not observed:
            return None
        return max(observed, key=lambda t: t.score or float("-inf"))


class SearchStrategy(ABC):
    name: str

    @abstractmethod
    def suggest(self, space: SearchSpace, state: SearchState) -> OptimizationConfig:
        raise NotImplementedError

    def register(self, state: SearchState, config: OptimizationConfig, score: float) -> None:
        for trial in state.trials:
            if trial.config.config_id() == config.config_id():
                trial.score = score
                return
        state.trials.append(SearchTrial(config=config, score=score))


class RandomSearch(SearchStrategy):
    name = "random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def suggest(self, space: SearchSpace, state: SearchState) -> OptimizationConfig:
        return space.sample_random(state.rng)


class BayesianOptimization(SearchStrategy):
    """
    Gaussian-process Bayesian optimization over encoded configuration vectors.

    Uses expected improvement acquisition with a Matern kernel surrogate.
    """

    name = "bayesian"

    def __init__(self, seed: int = 42, exploration: float = 0.01) -> None:
        self.seed = seed
        self.exploration = exploration

    def suggest(self, space: SearchSpace, state: SearchState) -> OptimizationConfig:
        observed = state.observed()
        if len(observed) < 3:
            return space.sample_random(state.rng)

        x_train = np.array([space.encode(t.config) for t in observed])
        y_train = np.array([t.score for t in observed], dtype=np.float64)

        # Wider noise bounds avoid the GP pinning the WhiteKernel to its lower
        # bound (the source of sklearn ConvergenceWarning spam); any residual
        # optimizer warning is suppressed so the CLI output stays clean.
        kernel = Matern(nu=2.5) + WhiteKernel(
            noise_level=1e-3, noise_level_bounds=(1e-6, 1e2)
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            random_state=self.seed,
            n_restarts_optimizer=2,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            gp.fit(x_train, y_train)

        candidates = [space.sample_random(state.rng) for _ in range(64)]
        best_ei = float("-inf")
        best_config = candidates[0]

        y_best = float(np.max(y_train))
        for candidate in candidates:
            x = np.array(space.encode(candidate)).reshape(1, -1)
            mu, sigma = gp.predict(x, return_std=True)
            mu = float(mu[0])
            sigma = float(max(sigma[0], 1e-9))
            # Expected improvement (maximization)
            z = (mu - y_best - self.exploration) / sigma
            from scipy.stats import norm

            ei = (mu - y_best - self.exploration) * norm.cdf(z) + sigma * norm.pdf(z)
            if ei > best_ei:
                best_ei = ei
                best_config = candidate

        return best_config


class EvolutionarySearch(SearchStrategy):
    """Lightweight evolutionary strategy for mixed discrete/continuous search."""

    name = "evolutionary"

    def __init__(self, seed: int = 42, population_size: int = 12) -> None:
        self.seed = seed
        self.population_size = population_size

    def suggest(self, space: SearchSpace, state: SearchState) -> OptimizationConfig:
        observed = state.observed()
        if len(observed) < 2:
            return space.sample_random(state.rng)

        ranked = sorted(observed, key=lambda t: t.score or float("-inf"), reverse=True)
        elites = ranked[: max(2, len(ranked) // 3)]

        parent_a = state.rng.choice(elites).config
        parent_b = state.rng.choice(elites).config
        child_vec = []
        vec_a = space.encode(parent_a)
        vec_b = space.encode(parent_b)
        for a, b in zip(vec_a, vec_b):
            if state.rng.random() < 0.5:
                child_vec.append(a)
            else:
                child_vec.append(b)
            if state.rng.random() < 0.2:
                child_vec[-1] += state.rng.gauss(0, 0.5)

        return space.decode(child_vec)


def get_strategy(name: str, seed: int = 42) -> SearchStrategy:
    strategies: dict[str, Callable[[int], SearchStrategy]] = {
        "random": lambda s: RandomSearch(seed=s),
        "bayesian": lambda s: BayesianOptimization(seed=s),
        "evolutionary": lambda s: EvolutionarySearch(seed=s),
    }
    if name not in strategies:
        raise ValueError(f"Unknown strategy '{name}'. Choose from: {list(strategies)}")
    return strategies[name](seed)
