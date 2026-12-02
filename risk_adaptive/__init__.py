"""Risk-adaptive DQN driving project built on HighwayEnv."""

from __future__ import annotations

import os

# Anaconda's MKL and PyTorch ship separate OpenMP runtimes on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from .config import ProjectConfig, method_config
from .env import RiskAdaptiveEnv
from .wrapper import RiskAdaptiveWrapper

__all__ = ["ProjectConfig", "method_config", "RiskAdaptiveEnv", "RiskAdaptiveWrapper"]
__version__ = "0.1.0"
