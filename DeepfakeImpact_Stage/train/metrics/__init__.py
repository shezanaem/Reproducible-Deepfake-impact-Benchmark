"""
Metrics package for Gen_Deepfake Benchmark.
"""

from .base_metrics import (
    compute_accuracy,
    compute_auc,
    compute_eer,
    compute_ap,
    compute_base_metrics,
    aggregate_video_predictions
)


# Backward compatibility
def compute_metrics(*args, **kwargs):
    """Backward-compatible interface"""
    return compute_base_metrics(*args, **kwargs)


__all__ = [
    'compute_accuracy',
    'compute_auc',
    'compute_eer',
    'compute_ap',
    'compute_base_metrics',
    'compute_metrics',  # backward compatibility
    'aggregate_video_predictions'
]
