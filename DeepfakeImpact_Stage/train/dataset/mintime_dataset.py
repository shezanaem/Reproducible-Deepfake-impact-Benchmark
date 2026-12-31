"""
MINTIME Dataset - Video-level deepfake detection with temporal transformer.

Returns video clips of F frames for the SizeInvariantTimeSformer model.
Each video yields a clip of uniform-sampled frames.

Output format: {'image': (F, C, H, W), 'label': int, ...}
The adapter's forward() will extract EfficientNet features internally.
"""

import numpy as np
import torch
from typing import Dict, Any

from .base_dataset import BaseDataset


class MINTIMEDataset(BaseDataset):
    """
    Dataset for MINTIME (SizeInvariantTimeSformer).
    
    Returns video clips with F frames in (F, C, H, W) format.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        super().__init__(config, mode, transform)
        self.sampler = sampler
        # dataset.num_frames takes priority, then model.num_frames
        self.num_frames = config['dataset'].get('num_frames', config['model'].get('num_frames', 16))
        print(f"[MINTIME-{mode.upper()}] {len(self.video_list)} videos, {self.num_frames} frames/video")
    
    def __len__(self) -> int:
        return len(self.video_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        video_info = self.video_list[index]
        frame_paths = video_info['frames']
        
        # Sample frames
        if self.sampler is not None:
            frame_paths = self.sampler.sample_frames(frame_paths)
        else:
            if len(frame_paths) >= self.num_frames:
                indices = np.linspace(0, len(frame_paths) - 1, self.num_frames, dtype=int)
                frame_paths = [frame_paths[i] for i in indices]
            else:
                # Repeat last frame to fill
                frame_paths = frame_paths + [frame_paths[-1]] * (self.num_frames - len(frame_paths))
        
        # Load images
        images = [self._load_image(path) for path in frame_paths]
        
        # Apply transform (with temporal consistency for video)
        if self.transform is not None:
            images = self.transform(images)
        else:
            images = [torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
                      for img in images]
        
        # Stack: (F, C, H, W)
        images = torch.stack(images)
        
        return {
            'image': images,
            'label': video_info['label'],
            'video_name': video_info['video_name'],
            'method': video_info['method']
        }
