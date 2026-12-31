"""
Multi-Attention Dataset - Frame-Level Deepfake Detection.

For frame-level methods that process each frame independently.
Each video is expanded into individual frame samples.

Key features:
- Returns single frames from each video
- Each frame is an independent sample
- Supports configurable frame sampling via sampler or uniform sampling
- Same structure as EfficientNetDataset since both use EfficientNet-B4 backbone
"""

import random
import numpy as np
import torch
from typing import Dict, Any, List

from .base_dataset import BaseDataset


class MultiAttentionDataset(BaseDataset):
    """
    Dataset for Multi-Attention deepfake detection method.
    
    Expands each video into individual frame samples.
    Each frame is treated as an independent classification sample.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize Multi-Attention dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to frames
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get number of frames to sample per video
        self.num_frames = config['dataset'].get('num_frames', 32)
        
        # Build frame list by expanding videos into individual frames
        self.frame_list = self._build_frame_list()
        
        print(f"[MultiAttention-{mode.upper()}] {len(self.frame_list)} frames from {len(self.video_list)} videos")
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build a flat list of frame entries from all videos.
        
        Each video is sampled to get num_frames frames, and each frame
        becomes an independent entry in the dataset.
        
        Returns:
            list: List of frame entry dictionaries
        """
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            
            # Sample frames using sampler or uniform sampling
            if self.sampler is not None:
                sampled_frames = self.sampler.sample_frames(frames)
            else:
                # Uniform sampling fallback
                if len(frames) > self.num_frames:
                    indices = np.linspace(0, len(frames) - 1, self.num_frames, dtype=int)
                    sampled_frames = [frames[i] for i in indices]
                else:
                    sampled_frames = frames
            
            # Create individual frame entries
            for frame_path in sampled_frames:
                frame_list.append({
                    'frame_path': frame_path,
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                })
        
        # Shuffle training data
        if self.mode == 'train':
            random.shuffle(frame_list)
        
        return frame_list
    
    def __len__(self) -> int:
        """Return the number of frame samples."""
        return len(self.frame_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a frame sample.
        
        Args:
            index (int): Frame index
            
        Returns:
            dict: Dictionary containing:
                - 'image': torch.Tensor of shape (C, H, W)
                - 'label': int (0=real, 1=fake)
                - 'video_name': str
                - 'method': str
        """
        frame_info = self.frame_list[index]
        
        # Load image
        image = self._load_image(frame_info['frame_path'])
        
        # Apply transform
        if self.transform is not None:
            image = self.transform(image)
        else:
            # Fallback: convert to tensor
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
