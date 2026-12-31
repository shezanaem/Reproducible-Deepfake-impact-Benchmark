"""
STIL Dataset - Spatio-Temporal Inconsistency Learning for Video Deepfake Detection

For temporal/video-level methods that process multiple frames as a sequence.
Returns a clip of frames from each video.

Key features:
- Returns multiple frames (T frames) from each video
- Frames are stacked as (T*C, H, W) format for efficient processing
- Supports uniform sampling or custom sampler
"""

import numpy as np
import torch
from typing import Dict, Any

from .base_dataset import BaseDataset


class STILDataset(BaseDataset):
    """
    Dataset for STIL and other video-level methods.
    
    Returns multiple frames from each video as a temporal clip.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize STIL dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to frames
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get number of segments (frames per video)
        self.num_segments = config['dataset'].get('num_segments', 8)
        
        print(f"[STIL-{mode.upper()}] {len(self.video_list)} videos, {self.num_segments} frames/video")
    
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
                - 'image': torch.Tensor of shape (T*C, H, W) where T is num_segments
                - 'label': int (0=real, 1=fake)
                - 'video_name': str
                - 'method': str
        """
        video_info = self.video_list[index]
        
        # Get frame paths
        frame_paths = video_info['frames']
        
        # Sample frames
        if self.sampler is not None:
            frame_paths = self.sampler.sample_frames(frame_paths)
        else:
            # Fallback: uniform sampling
            if len(frame_paths) >= self.num_segments:
                indices = np.linspace(0, len(frame_paths) - 1, self.num_segments, dtype=int)
                frame_paths = [frame_paths[i] for i in indices]
            else:
                # If not enough frames, repeat the last frame
                frame_paths = frame_paths + [frame_paths[-1]] * (self.num_segments - len(frame_paths))
        
        # Load images
        images = [self._load_image(path) for path in frame_paths]
        
        # Apply transform to each frame
        if self.transform is not None:
            # STILTransform expects a list of images (PIL or numpy)
            # and returns a list of transformed tensors
            images = self.transform(images)
        else:
            # Convert PIL images to tensors
            images = [torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0 
                     for img in images]
        
        # Stack frames: (T, C, H, W) -> (T*C, H, W)
        images = torch.stack(images)  # (T, C, H, W)
        T, C, H, W = images.shape
        images = images.view(T * C, H, W)  # (T*C, H, W)
        
        return {
            'image': images,
            'label': video_info['label'],
            'video_name': video_info['video_name'],
            'method': video_info['method']
        }
