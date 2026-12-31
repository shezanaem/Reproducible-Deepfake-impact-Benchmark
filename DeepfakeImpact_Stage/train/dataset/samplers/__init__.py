"""
Samplers module for Gen_Deepfake Benchmark.

Provides frame sampling strategies for different detection methods.
"""

from .base_sampler import (
    BaseFrameSampler,
    UniformSampler,
    TemporalSegmentSampler,
)
from .sampler_factory import create_sampler

__all__ = [
    'BaseFrameSampler',
    'UniformSampler',
    'TemporalSegmentSampler',
    'create_sampler'
]
