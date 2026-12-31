"""
Video Frame Sampler for Gen_Deepfake Benchmark.

Provides video-level frame sampling strategies:
1. VideoFrameSampler: Split video into multiple clips (returns List[List[str]])
2. VideoClipSampler: Sample a single clip from video (returns List[str])
"""

import numpy as np
import random
from typing import List, Union


class VideoFrameSampler:
    """
    Video-level frame sampler that splits video into multiple clips.
    
    This sampler is used when building the dataset - it expands one video
    into multiple clip samples. Each clip becomes a separate training sample.
    
    Workflow:
    1. If total frames > num_frames, uniformly sample to num_frames
    2. Split the frames into multiple clips of clip_size
    
    Returns: List[List[str]] - list of clips, where each clip is a list of frame paths
    
    Example:
        Original video: 56 frames
        num_frames=32 -> sample to 32 frames
        clip_size=16 -> split into 2 clips, each with 16 frames
    """
    
    def __init__(self, 
                 num_frames: int = 32,
                 clip_size: int = 16,
                 test_mode: bool = False):
        """
        Initialize frame sampler.
        
        Args:
            num_frames (int): Maximum number of frames to sample from video
            clip_size (int): Size of each clip to split into
            test_mode (bool): Whether in test mode (deterministic sampling)
        """
        self.num_frames = num_frames
        self.clip_size = clip_size
        self.test_mode = test_mode
    
    def sample_frames(self, frame_paths: List[str]) -> List[List[str]]:
        """
        Sample frames and split into clips.
        
        Args:
            frame_paths (list): List of frame paths (should be sorted)
            
        Returns:
            list: List of clips, where each clip is a list of frame paths.
                  Returns empty list if not enough frames for even one clip.
        """
        total_frames = len(frame_paths)
        
        if total_frames == 0:
            return []
        
        # Step 1: Sample to num_frames if needed
        if total_frames > self.num_frames:
            frame_paths = self._uniform_sample(frame_paths, total_frames)
            total_frames = self.num_frames
        
        # Step 2: Split into clips
        if total_frames < self.clip_size:
            # Not enough frames for even one clip, pad with last frame
            padded = frame_paths + [frame_paths[-1]] * (self.clip_size - total_frames)
            return [padded]
        
        clips = self._split_into_clips(frame_paths, total_frames)
        return clips
    
    def _uniform_sample(self, frame_paths: List[str], total_frames: int) -> List[str]:
        """Uniformly sample num_frames from the video."""
        indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        return [frame_paths[idx] for idx in indices]
    
    def _split_into_clips(self, frame_paths: List[str], total_frames: int) -> List[List[str]]:
        """Split frames into clips of clip_size."""
        num_clips = total_frames // self.clip_size
        clips = []
        
        if num_clips > 1:
            clip_step = (total_frames - self.clip_size) // (num_clips - 1)
            
            for i in range(num_clips):
                if self.test_mode:
                    start_frame = i * clip_step
                else:
                    range_start = i * clip_step
                    range_end = min((i + 1) * clip_step, total_frames - self.clip_size + 1)
                    start_frame = random.randrange(range_start, max(range_start + 1, range_end))
                
                clip = frame_paths[start_frame:start_frame + self.clip_size]
                clips.append(clip)
        else:
            if self.test_mode:
                start_frame = 0
            else:
                start_frame = random.randrange(0, total_frames - self.clip_size + 1)
            
            clip = frame_paths[start_frame:start_frame + self.clip_size]
            clips.append(clip)
        
        return clips
    
    def __repr__(self) -> str:
        return (f"VideoFrameSampler(num_frames={self.num_frames}, "
                f"clip_size={self.clip_size}, test_mode={self.test_mode})")


class VideoClipSampler:
    """
    Video-level frame sampler that returns a single clip from video.
    
    This sampler is used at __getitem__ time - it samples one clip of clip_size
    frames from the video. Use this when the dataset handles one clip per sample.
    
    Returns: List[str] - a single list of frame paths (one clip)
    
    Workflow:
    1. If total frames >= clip_size: sample clip_size continuous frames
    2. If total frames < clip_size: pad with last frame
    
    Example:
        Original video: 100 frames, clip_size=16
        Train mode: randomly select start position, return 16 continuous frames
        Test mode: start from position 0, return 16 continuous frames
    """
    
    def __init__(self, 
                 clip_size: int = 16,
                 test_mode: bool = False):
        """
        Initialize clip sampler.
        
        Args:
            clip_size (int): Number of frames per clip
            test_mode (bool): Whether in test mode (deterministic sampling)
        """
        self.clip_size = clip_size
        self.test_mode = test_mode
    
    def sample_frames(self, frame_paths: List[str]) -> List[str]:
        """
        Sample a single clip of clip_size frames from the video.
        
        Args:
            frame_paths (list): List of frame paths (should be sorted)
            
        Returns:
            list: List of frame paths for one clip (length = clip_size)
        """
        total_frames = len(frame_paths)
        
        if total_frames == 0:
            raise ValueError("Cannot sample from empty frame list")
        
        if total_frames >= self.clip_size:
            # Enough frames - sample clip_size continuous frames
            if self.test_mode:
                # Deterministic: start from beginning
                start_frame = 0
            else:
                # Random: sample random start position
                start_frame = random.randint(0, total_frames - self.clip_size)
            
            return frame_paths[start_frame:start_frame + self.clip_size]
        else:
            # Not enough frames - pad with last frame
            padded = frame_paths + [frame_paths[-1]] * (self.clip_size - total_frames)
            return padded
    
    def __repr__(self) -> str:
        return f"VideoClipSampler(clip_size={self.clip_size}, test_mode={self.test_mode})"


class SequentialFrameSampler:
    """
    Sequential frame sampler for video methods.
    
    Simply returns the first num_frames frames sequentially.
    Used for methods that need sequential (not random) frame sampling.
    """
    
    def __init__(self, num_frames: int = 32, test_mode: bool = False):
        self.num_frames = num_frames
        self.test_mode = test_mode
    
    def sample_frames(self, frame_paths: List[str]) -> List[str]:
        """Return the first num_frames frames."""
        total_frames = len(frame_paths)
        
        if total_frames == 0:
            return []
        
        if total_frames >= self.num_frames:
            return frame_paths[:self.num_frames]
        else:
            # Pad with last frame
            return frame_paths + [frame_paths[-1]] * (self.num_frames - total_frames)
    
    def __repr__(self) -> str:
        return f"SequentialFrameSampler(num_frames={self.num_frames})"

