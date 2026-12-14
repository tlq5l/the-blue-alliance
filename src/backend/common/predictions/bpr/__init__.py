"""`bpr`: Bayesian Power Rating — Standalone Pure-Generative FRC Match Predictor."""

from backend.common.predictions.bpr.predictor import BPRPredictor
from backend.common.predictions.bpr.priors import BPRPrior

BPR_MODEL_VERSION = "bpr_v4.5"

__all__ = ["BPR_MODEL_VERSION", "BPRPredictor", "BPRPrior"]
