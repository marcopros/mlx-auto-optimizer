"""MLX Auto-Optimizer: automatic tuning for MLX workloads on Apple Silicon."""

__version__ = "0.1.0"

from mlx_auto_optimizer.auto_tuner import AutoTuner
from mlx_auto_optimizer.config_space import OptimizationConfig, SearchSpace

__all__ = ["AutoTuner", "OptimizationConfig", "SearchSpace", "__version__"]
