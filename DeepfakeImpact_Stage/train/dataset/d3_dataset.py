"""
D3 Dataset - Frame-Level Deepfake Detection using CLIP features.

Similar to EfficientNetDataset: expands videos into individual frame samples.
Each frame is an independent sample for binary classification.

D3 uses CLIP normalization and D3-specific augmentations (blur + JPEG).
"""

import random
import numpy as np
import torch
from typing import Dict, Any, List

from .base_dataset import BaseDataset


class D3Dataset(BaseDataset):
    """
    Dataset for D3 method (frame-level).
    
    Expands each video into individual frame samples.
    Return format: {'image': (C, H, W), 'label': int, ...}
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        super().__init__(config, mode, transform)
        self.sampler = sampler
        self.num_frames = config['dataset'].get('num_frames', 32)
        
        # Build frame list
        self.frame_list = self._build_frame_list()
        print(f"[D3-{mode.upper()}] {len(self.frame_list)} frames from {len(self.video_list)} videos")
    
    def _build_frame_list(self) -> List[Dict]:
        """Expand videos into individual frame entries."""
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            
            # Sample frames
            if self.sampler is not None:
                sampled_frames = self.sampler.sample_frames(frames)
            else:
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
        
        if self.mode == 'train':
            random.shuffle(frame_list)
        
        return frame_list
    
    def __len__(self) -> int:
        return len(self.frame_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        frame_info = self.frame_list[index]
        
        # Load image
        image = self._load_image(frame_info['frame_path'])
        
        # Apply transform
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
