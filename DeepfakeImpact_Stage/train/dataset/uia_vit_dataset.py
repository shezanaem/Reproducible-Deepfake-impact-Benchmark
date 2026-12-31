"""
UIA-ViT Dataset - Frame-Level Deepfake Detection

For the UIA-ViT (Unsupervised Inconsistency-Aware Vision Transformer) method.
This is a frame-level method that processes individual frames independently.

Each video is expanded into individual frame samples, similar to XceptionNet.

Reference:
@inproceedings{zhuang2020UIA,
  title={UIA-ViT: Unsupervised Inconsistency-Aware Method based on Vision Transformer 
         for Face Forgery Detection},
  author={Zhuang, Wanyi and Chu, Qi and Tan, Zhentao and Liu, Qiankun and Yuan, Haojie 
          and Miao, Changtao and Luo, Zixiang and Yu, Nenghai},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2022},
}
"""

import random
import numpy as np
import torch
from typing import Dict, Any, List

from .base_dataset import BaseDataset


class UIAViTDataset(BaseDataset):
    """
    Dataset for UIA-ViT method (frame-level).
    
    Returns single frames for deepfake detection.
    Each video is expanded into individual frame samples.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize UIA-ViT dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to frames
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        self.num_frames = config['dataset'].get('num_frames', 32)
        
        # Build frame list from video list
        self.frame_list = self._build_frame_list()
        
        print(f"[UIA-ViT-{mode.upper()}] {len(self.frame_list)} frames from {len(self.video_list)} videos")
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build list of frames from video list.
        Each video's frames are sampled using the provided sampler,
        then each frame becomes an independent sample.
        """
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            
            # Sample frames using sampler
            if self.sampler is not None:
                sampled_frames = self.sampler.sample_frames(frames)
            else:
                # Fallback: uniform sampling
                if len(frames) > self.num_frames:
                    indices = np.linspace(0, len(frames) - 1, self.num_frames, dtype=int)
                    sampled_frames = [frames[i] for i in indices]
                else:
                    sampled_frames = frames
            
            for frame_path in sampled_frames:
                frame_list.append({
                    'frame_path': frame_path,
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                })
        
        # Shuffle frame list for training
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
            # Fallback: convert PIL image to tensor
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
