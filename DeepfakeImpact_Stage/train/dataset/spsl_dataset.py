"""
SPSL Dataset - Frame-Level Deepfake Detection using Spatial-Phase Shallow Learning

For frame-level methods that process individual frames independently.
Each frame is treated as an independent sample.

SPSL extracts phase spectrum from RGB images in the forward pass,
so the dataset only needs to provide standard RGB frames.

Reference:
@inproceedings{liu2021spatial,
  title={Spatial-phase shallow learning: rethinking face forgery detection in frequency domain},
  author={Liu, Honggu and Li, Xiaodan and Zhou, Wenbo and Chen, Yuefeng and He, Yuan and Xue, Hui and Zhang, Weiming and Yu, Nenghai},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={772--781},
  year={2021}
}
"""

import random
import numpy as np
import torch
from typing import Dict, Any, List

from .base_dataset import BaseDataset


class SPSLDataset(BaseDataset):
    """
    Dataset for SPSL method (frame-level).
    
    Returns single frames for deepfake detection.
    Each video is expanded into individual frame samples.
    Phase spectrum extraction is handled in the adapter's forward pass.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize SPSL dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to images
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get number of frames to sample per video
        self.num_frames = config['dataset'].get('num_frames', 32)
        
        # Build frame list (one entry per frame)
        self.frame_list = self._build_frame_list()
        
        print(f"[SPSL-{mode.upper()}] {len(self.frame_list)} frames from {len(self.video_list)} videos")
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build list of frames from video list.
        
        Each video's frames are sampled using the provided sampler,
        then each frame becomes an independent sample.
        
        Returns:
            list: List of frame dictionaries containing:
                - 'frame_path': str
                - 'label': int
                - 'video_name': str
                - 'method': str
        """
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            
            # Sample frames using sampler if available
            if self.sampler is not None:
                sampled_frames = self.sampler.sample_frames(frames)
            else:
                # Fallback: uniform sampling
                if len(frames) > self.num_frames:
                    indices = np.linspace(0, len(frames) - 1, self.num_frames, dtype=int)
                    sampled_frames = [frames[i] for i in indices]
                else:
                    sampled_frames = frames
            
            # Add each frame as a separate entry
            for frame_path in sampled_frames:
                frame_list.append({
                    'frame_path': frame_path,
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                })
        
        # Shuffle for training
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
            image = self.transform(image)
        else:
            # Default: convert PIL to tensor
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
