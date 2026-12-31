"""
Sampler Factory for Gen_Deepfake Benchmark.

Provides unified interface to create samplers for different methods,
allowing each method to have its own sampling strategy while maintaining
compatibility with the common data preprocessing pipeline.

Design Philosophy:
- Each method uses its own sampler class with method-specific parameters
- No forced mapping to generic parameters that don't fit all methods
- Easy to extend by adding new sampler classes
"""

from typing import Dict, Any, Optional
from .base_sampler import (
    BaseFrameSampler,
    UniformSampler,
    TemporalSegmentSampler,
)
from .video_sampler import VideoFrameSampler, VideoClipSampler

def create_sampler(config: Dict[str, Any], mode: str = 'train') -> Optional[BaseFrameSampler]:
    """
    Create frame sampler based on method and configuration.
    
    This function creates method-specific samplers without forcing
    all methods to use the same parameter schema:
    - DCL: UniformSampler with num_frames parameter
    - STIL: TemporalSegmentSampler with num_segments, sparse_span, dense_sample
    - I3D: VideoClipSampler with clip_size (returns single clip per sample)
    - Other methods: Can use any custom sampler with their own parameters
    
    Args:
        config (dict): Configuration dictionary containing:
            - method: Method name ('dcl', 'stil', etc.)
            - dataset: Dataset configuration with sampling parameters
        mode (str): 'train', 'val', or 'test'
        
    Returns:
        BaseFrameSampler or None: Created sampler, or None if no sampling needed
    """
    method = config.get('method', 'default')
    dataset_config = config.get('dataset', {})
    test_mode = (mode != 'train')
    
    if method == 'stil':
        # STIL uses TemporalSegmentSampler: temporal segment sampling
        # Original STIL parameters: num_segments, sparse_span, dense_sample
        num_segments = dataset_config.get('num_segments', 8)
        sparse_span = dataset_config.get('sparse_span', 150)
        dense_sample = dataset_config.get('dense_sample', 0)
        
        sampler = TemporalSegmentSampler(
            num_segments=num_segments,
            sparse_span=sparse_span,
            dense_sample=dense_sample,
            test_mode=test_mode
        )

    elif method == 'i3d':
        # I3D uses VideoClipSampler: samples a single clip of clip_size frames
        # Video-level 3D CNN method - needs exactly clip_size continuous frames
        clip_size = dataset_config.get('clip_size', 16)
        
        sampler = VideoClipSampler(
            clip_size=clip_size,
            test_mode=test_mode
        )

    elif method == 'ftcn':
        # FTCN uses VideoClipSampler: samples a single clip of clip_size frames
        clip_size = dataset_config.get('clip_size', 16)

        sampler = VideoClipSampler(
            clip_size=clip_size,
            test_mode=test_mode
        )

    elif method == 'tall':
        # TALL uses VideoClipSampler: samples a clip of clip_size frames
        clip_size = dataset_config.get('clip_size', 4)

        sampler = VideoClipSampler(
            clip_size=clip_size,
            test_mode=test_mode
        )

    elif method == 'timetransformer':
        # TimeSformer uses VideoClipSampler: video-level method needing clip_size continuous frames
        clip_size = dataset_config.get('clip_size', 8)

        sampler = VideoClipSampler(
            clip_size=clip_size,
            test_mode=test_mode
        )

    elif method == 'mintime':
        # MINTIME uses VideoClipSampler: video-level method needing clip_size continuous frames
        clip_size = dataset_config.get('clip_size', 16)

        sampler = VideoClipSampler(
            clip_size=clip_size,
            test_mode=test_mode
        )

    else:
        # other methods use UniformSampler: uniformly samples num_frames from video
        num_frames = dataset_config.get('num_frames', 32)
        
        sampler = UniformSampler(
            num_frames=num_frames,
            test_mode=test_mode
        )
    
    return sampler
