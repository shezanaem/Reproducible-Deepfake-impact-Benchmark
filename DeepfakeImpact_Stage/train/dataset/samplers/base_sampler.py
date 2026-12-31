"""
Base Sampler Classes for Gen_Deepfake Benchmark.

Provides abstract base class for frame sampling, allowing different methods
to implement their own sampling strategies.
"""

from abc import ABC, abstractmethod
from typing import List, Optional
import numpy as np


class BaseFrameSampler(ABC):
    """
    Abstract base class for frame samplers.
    
    Each detection method can implement its own sampling strategy
    by inheriting from this class.
    """
    
    def __init__(self, test_mode: bool = False):
        """
        Initialize sampler.
        
        Args:
            test_mode (bool): Whether in test mode (deterministic sampling)
        """
        self.test_mode = test_mode
    
    @abstractmethod
    def sample_frames(self, frame_paths: List[str]) -> List[str]:
        """
        Sample frames from a list of frame paths.
        
        Args:
            frame_paths (list): List of frame paths (should be sorted)
            
        Returns:
            list: Sampled frame paths
        """
        pass
    
    def _validate_frames(self, frame_paths: List[str]) -> bool:
        """Validate frame paths."""
        return len(frame_paths) > 0


class UniformSampler(BaseFrameSampler):
    """
    Uniform sampling strategy.
    
    Uniformly samples num_frames from the video, similar to np.linspace.
    Used by DCL and other methods that need evenly distributed frames.
    """
    
    def __init__(self, num_frames: int = 50, test_mode: bool = False):
        """
        Initialize uniform sampler.
        
        Args:
            num_frames (int): Number of frames to sample
            test_mode (bool): Whether in test mode
        """
        super().__init__(test_mode)
        self.num_frames = num_frames
    
    def sample_frames(self, frame_paths: List[str]) -> List[str]:
        """
        Uniformly sample frames.
        
        Args:
            frame_paths (list): List of frame paths
            
        Returns:
            list: Sampled frame paths (always returns num_frames paths)
        """
        if not self._validate_frames(frame_paths):
            return []
        
        total_frames = len(frame_paths)
        
        if total_frames < self.num_frames:
            # If video has fewer frames than requested, pad by repeating last frame
            # This ensures all samples have consistent shape for DataLoader collation
            return frame_paths + [frame_paths[-1]] * (self.num_frames - total_frames)
        
        # Uniform sampling using linspace
        indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        
        return [frame_paths[idx] for idx in indices]


class TemporalSegmentSampler(BaseFrameSampler):
    """
    Temporal segment sampling strategy.
    
    Divides video into segments and samples from each segment, with dense and non-dense options.
    Only used by STIL method.
    """
    
    def __init__(self, 
                 num_segments: int = 8,
                 sparse_span: int = 150,
                 dense_sample: int = 0,
                 test_mode: bool = False):
        """
        Initialize temporal segment sampler.
        
        Args:
            num_segments (int): Number of segments to divide video into
            sparse_span (int): Maximum frames to consider for sparse sampling
            dense_sample (int): Number of frames for dense sampling (0 = disabled)
            test_mode (bool): Whether in test mode
        """
        super().__init__(test_mode)
        self.num_segments = num_segments
        self.sparse_span = sparse_span
        self.dense_sample = dense_sample
    
    def sample_frames(self, frame_paths: List[str]) -> List[str]:
        """
        Sample frames using temporal segment strategy.
        
        Args:
            frame_paths (list): List of frame paths
            
        Returns:
            list: Sampled frame paths
        """
        if not self._validate_frames(frame_paths):
            return []
        
        total_frames = len(frame_paths)
        
        if self.test_mode:
            indices = self._sample_test(total_frames)
        else:
            indices = self._sample_train(total_frames)
        
        # Ensure indices are within bounds
        indices = [min(idx, total_frames - 1) for idx in indices]
        
        return [frame_paths[idx] for idx in indices]
    
    def _sample_train(self, total_frames: int) -> List[int]:
        """Sample for training (with randomness)."""
        import random
        
        # Apply sparse sampling if needed
        if self.sparse_span and total_frames > self.sparse_span:
            base_indices = np.linspace(0, total_frames - 1, self.sparse_span, dtype=int)
        else:
            base_indices = np.arange(total_frames, dtype=int)
        
        base_len = len(base_indices)
        
        # Dense or non-dense sampling
        if self.dense_sample > 0 and random.random() < 0.5:
            indices = self._dense_sample(base_indices, base_len)
        else:
            indices = self._non_dense_sample(base_indices, base_len)
        
        return indices
    
    def _sample_test(self, total_frames: int) -> List[int]:
        """Sample for testing (deterministic)."""
        # Apply sparse sampling if needed
        if self.sparse_span and total_frames > self.sparse_span:
            base_indices = np.linspace(0, total_frames - 1, self.sparse_span, dtype=int)
        else:
            base_indices = np.arange(total_frames, dtype=int)
        
        base_len = len(base_indices)
        
        # Uniform sampling
        if base_len >= self.num_segments:
            tick = base_len / float(self.num_segments)
            indices = [int(tick / 2.0 + tick * x) for x in range(self.num_segments)]
        else:
            # If not enough frames, repeat frames
            indices = list(range(base_len)) + [base_len - 1] * (self.num_segments - base_len)
        
        return [base_indices[idx] for idx in indices]
    
    def _dense_sample(self, base_indices: np.ndarray, base_len: int) -> List[int]:
        """Dense sampling from a continuous window."""
        import random
        
        if base_len > self.dense_sample:
            start_idx = np.random.randint(0, base_len - self.dense_sample)
            average_duration = self.dense_sample // self.num_segments
            
            if average_duration > 1:
                offsets = np.multiply(list(range(self.num_segments)), average_duration) + \
                         np.random.randint(average_duration, size=self.num_segments)
                offsets = offsets + start_idx
            else:
                offsets = np.sort(np.random.choice(self.dense_sample, self.num_segments, replace=False)) + start_idx
            
            return [base_indices[off] for off in offsets]
        else:
            return self._non_dense_sample(base_indices, base_len)
    
    def _non_dense_sample(self, base_indices: np.ndarray, base_len: int) -> List[int]:
        """Non-dense sampling with randomness."""
        import random
        
        if base_len >= self.num_segments:
            tick = base_len / float(self.num_segments)
            offsets = [int(tick / 2.0 + tick * x) for x in range(self.num_segments)]
            
            # Add randomness in training
            if not self.test_mode:
                offsets = [min(base_len - 1, max(0, off + random.randint(-int(tick/2), int(tick/2)))) 
                          for off in offsets]
        else:
            # Not enough frames, repeat
            offsets = list(range(base_len)) + [base_len - 1] * (self.num_segments - base_len)
        
        return [base_indices[off] for off in offsets]


