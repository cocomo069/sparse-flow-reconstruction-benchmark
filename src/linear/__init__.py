"""Linear reconstruction family: POD, gappy least squares, Bayesian linear, controls.

Everything in this package runs in float64 NumPy/SciPy, CPU
only, on flattened valid entries.
"""

from __future__ import annotations

from src.linear.pod import POD, compute_pod, get_pod, project
from src.linear.gappy_pod import GappyPOD, gcv_lambda
from src.linear.bayes_linear import BayesLinear, posterior_mean_cov
from src.linear.controls import MeanField, VoronoiFill

__all__ = [
    "POD",
    "compute_pod",
    "get_pod",
    "project",
    "GappyPOD",
    "gcv_lambda",
    "BayesLinear",
    "posterior_mean_cov",
    "MeanField",
    "VoronoiFill",
]
