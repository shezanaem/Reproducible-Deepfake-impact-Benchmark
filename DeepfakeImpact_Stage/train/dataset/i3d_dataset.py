"""
I3D Dataset - Video-level Dataset for I3D Deepfake Detection

For video-level methods that process multiple frames as a temporal clip.
Returns a clip of frames from each video for 3D convolution processing.

Key features:
- Returns multiple frames (clip_size frames) from each video
- Frames are stacked as (T*C, H, W) format for efficient processing
- Supports uniform sampling or custom sampler
- Compatible with I3D's 3D convolutional architecture
"""

import numpy as np
import torch
from typing import Dict, Any

from .base_dataset import BaseDataset


class I3DDataset(BaseDataset):
    """
    Dataset for I3D and other 3D CNN video-level methods.
    
    Returns multiple frames from each video as a temporal clip.
    The frames are arranged in (T*C, H, W) format where:
    - T is the number of frames (clip_size)
    - C is the number of channels (3 for RGB)
    - H, W are the spatial dimensions
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize I3D dataset.
        
        Args:
            config (dict): Configuration dictionary containing:
                - dataset.clip_size: Number of frames per video clip (default: 16)
                - dataset.resolution: Image resolution (default: 224)
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to frames (I3DTransform recommended)
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get clip size (number of frames per video)
        self.clip_size = config['dataset'].get('clip_size', 16)
        
        # Get resolution
        self.resolution = config['dataset'].get('resolution', 224)
        
        print(f"[I3D-{mode.upper()}] {len(self.video_list)} videos, {self.clip_size} frames/clip, {self.resolution}x{self.resolution}")
    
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
                - 'image': torch.Tensor of shape (T*C, H, W) where T is clip_size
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
            frame_paths = self._uniform_sample_frames(frame_paths)
        
        # Load images
        images = [self._load_image(path) for path in frame_paths]
        
        # Apply transform to each frame
        if self.transform is not None:
            # I3DTransform expects a list of images (PIL or numpy)
            # and returns a list of transformed tensors
            images = self.transform(images)
        else:
            # Convert PIL images to tensors manually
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
    
    def _uniform_sample_frames(self, frame_paths: list) -> list:
        """
        Uniformly sample frames from the video.
        
        If the video has more frames than clip_size, sample uniformly.
        If fewer frames, repeat the last frame to fill.
        
        Args:
            frame_paths (list): List of all frame paths in the video
            
        Returns:
            list: List of selected frame paths (length = clip_size)
        """
        total_frames = len(frame_paths)
        
        if total_frames >= self.clip_size:
            # Uniform sampling
            indices = np.linspace(0, total_frames - 1, self.clip_size, dtype=int)
            selected_paths = [frame_paths[i] for i in indices]
        else:
            # Not enough frames, repeat the last frame
            selected_paths = frame_paths.copy()
            while len(selected_paths) < self.clip_size:
                selected_paths.append(frame_paths[-1])
        
        return selected_paths
