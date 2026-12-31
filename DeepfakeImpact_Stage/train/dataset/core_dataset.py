"""
Core Dataset - Frame-level Dataset for Core Deepfake Detection Method.

For frame-level methods that process single frames independently.
Returns individual frames from videos.

Reference:
@inproceedings{ni2022core,
  title={Core: Consistent representation learning for face forgery detection},
  author={Ni, Yunsheng and Meng, Depu and Yu, Changqian and Quan, Chengbin and Ren, Dongchun and Zhao, Youjian},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={12--21},
  year={2022}
}

Key features:
- Returns single frames from videos (frame-level)
- Supports uniform sampling from videos
- Compatible with CommonTransform and method-specific transforms
"""

import numpy as np
import torch
from typing import Dict, Any, List, Optional
import random

from .base_dataset import BaseDataset


class CoreDataset(BaseDataset):
    """
    Dataset for Core and other frame-level methods.
    
    Samples individual frames from videos for frame-level classification.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize Core dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to frames
            sampler: Frame sampler for selecting frames from videos (optional)
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get number of frames to sample per video
        self.frame_num = config['dataset'].get('frame_num', 32)
        
        # Build frame list by sampling frames from each video
        self.frame_list = self._build_frame_list()
        
        print(f"[Core-{mode.upper()}] {len(self.video_list)} videos, {len(self.frame_list)} frames total")
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build list of individual frames from videos.
        
        Returns:
            list: List of dicts containing frame info:
                {
                    'frame_path': str,
                    'label': int,
                    'video_name': str,
                    'method': str
                }
        """
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            label = video_info['label']
            video_name = video_info['video_name']
            method = video_info['method']
            
            # Sample frames from the video
            if self.sampler is not None:
                # Use provided sampler
                sampled_frames = self.sampler.sample_frames(frames)
            else:
                # Default: uniform sampling
                if len(frames) >= self.frame_num:
                    # Uniform sampling
                    indices = np.linspace(0, len(frames) - 1, self.frame_num, dtype=int)
                    sampled_frames = [frames[i] for i in indices]
                else:
                    # If not enough frames, use all available frames
                    sampled_frames = frames
            
            # Add each frame to the frame list
            for frame_path in sampled_frames:
                frame_list.append({
                    'frame_path': frame_path,
                    'label': label,
                    'video_name': video_name,
                    'method': method
                })
        
        # Shuffle frame list during training for better randomness
        if self.mode == 'train':
            random.shuffle(frame_list)
        
        return frame_list
    
    def __len__(self) -> int:
        """Return the number of frames."""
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
            if hasattr(self.transform, '__call__'):
                image = self.transform(image)
                # Handle case where transform returns dict (albumentations)
                if isinstance(image, dict):
                    image = image['image']
        else:
            # Convert PIL image to tensor if no transform provided
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image,
            'label': torch.tensor(frame_info['label'], dtype=torch.long),
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
