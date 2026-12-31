"""
TimeSformer Dataset - Video-level Dataset for TimeSformer Deepfake Detection

For video-level methods that process multiple frames as a temporal clip.
Returns a clip of frames from each video in (T, C, H, W) format.

Key features:
- Returns multiple frames (clip_size frames) from each video
- Frames are stacked as (T, C, H, W) format for TimeSformerModel
- Supports uniform sampling or custom sampler (VideoClipSampler)
- Default DataLoader collation produces (B, T, C, H, W) batches,
  which is the expected input format for HuggingFace's TimesformerModel
"""

import numpy as np
import torch
from typing import Dict, Any

from .base_dataset import BaseDataset


class TimeSformerDataset(BaseDataset):
    """
    Dataset for TimeSformer video-level method.
    
    Returns multiple frames from each video as a temporal clip.
    The frames are arranged in (T, C, H, W) format where:
    - T is the number of frames (clip_size)
    - C is the number of channels (3 for RGB)
    - H, W are the spatial dimensions (224x224)
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize TimeSformer dataset.
        
        Args:
            config (dict): Configuration dictionary containing:
                - dataset.clip_size: Number of frames per video clip (default: 8)
                - dataset.resolution: Image resolution (default: 224)
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to frames (TimeSformerTransform recommended)
            sampler: Frame sampler for selecting frames from videos (VideoClipSampler)
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get clip size (number of frames per video)
        self.clip_size = config['dataset'].get('clip_size', 8)
        
        print(f"[TimeSformer-{mode.upper()}] {len(self.video_list)} videos, {self.clip_size} frames/clip")
    
    def __len__(self) -> int:
        """Return the number of videos."""
        return len(self.video_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a video sample.
        
        Args:
            index (int): Video index
            
        Returns:
            dict: Dictionary containing:
                - 'image': torch.Tensor of shape (T, C, H, W) where T is clip_size
                - 'label': int (0=real, 1=fake)
                - 'video_name': str
                - 'method': str
        """
        video_info = self.video_list[index]
        
        # Get frame paths
        frame_paths = video_info['frames']
        
        # Sample frames using sampler
        if self.sampler is not None:
            frame_paths = self.sampler.sample_frames(frame_paths)
        else:
            # Fallback: uniform sampling to clip_size
            if len(frame_paths) >= self.clip_size:
                indices = np.linspace(0, len(frame_paths) - 1, self.clip_size, dtype=int)
                frame_paths = [frame_paths[i] for i in indices]
            else:
                # If not enough frames, repeat the last frame
                frame_paths = frame_paths + [frame_paths[-1]] * (self.clip_size - len(frame_paths))
        
        # Load images
        images = [self._load_image(path) for path in frame_paths]
        
        # Apply transform to each frame
        if self.transform is not None:
            # TimeSformerTransform expects a list of images (PIL or numpy)
            # and returns a list of transformed tensors
            images = self.transform(images)
        else:
            # Convert PIL images to tensors
            images = [torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0 
                     for img in images]
        
        # Stack frames: list of (C, H, W) -> (T, C, H, W)
        images = torch.stack(images)  # (T, C, H, W)
        
        return {
            'image': images,
            'label': video_info['label'],
            'video_name': video_info['video_name'],
            'method': video_info['method']
        }
