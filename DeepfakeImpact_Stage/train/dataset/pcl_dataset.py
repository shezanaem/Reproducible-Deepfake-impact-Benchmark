"""
PCL Dataset - Frame-Level Deepfake Detection with Mask Support

For the PCL (Pairwise Consistency Learning) method that processes individual frames.
Each frame is treated as an independent sample with an associated mask.

During training, the mask is used to generate the PCL self-consistency ground truth.
During inference, masks are set to zero (not used for prediction).

Key features:
- Returns single frames with corresponding masks
- Frame-level: each video's frames are sampled and treated independently
- Masks: loaded from preprocessed files for fake videos; zero masks for real videos

Reference:
@inproceedings{zhao2021learning,
  title={Learning self-consistency for deepfake detection},
  author={Zhao, Tianchen and Xu, Xiang and Xu, Mingze and Ding, Hui and Xiong, Yuanjun and Xia, Wei},
  booktitle={Proceedings of the IEEE/CVF international conference on computer vision},
  pages={15023--15033},
  year={2021}
}
"""

import os
import random
import numpy as np
import torch
from PIL import Image
from typing import Dict, Any, List

from .base_dataset import BaseDataset


class PCLDataset(BaseDataset):
    """
    Dataset for PCL method (frame-level with mask).
    
    Returns single frames with corresponding binary masks for deepfake detection.
    Each video is expanded into individual frame samples.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize PCL dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to images
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get number of frames to sample per video
        self.num_frames = config['dataset'].get('num_frames', 32)
        
        # Build frame list (one entry per frame, with mask path)
        self.frame_list = self._build_frame_list()
        
        print(f"[PCL-{mode.upper()}] {len(self.frame_list)} frames from {len(self.video_list)} videos")
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build list of frames from video list.
        
        Each video's frames are sampled using the provided sampler,
        then each frame becomes an independent sample.
        Mask paths are paired with frame paths by index.
        
        Returns:
            list: List of frame dictionaries containing:
                - 'frame_path': str
                - 'mask_path': str or None
                - 'label': int
                - 'video_name': str
                - 'method': str
        """
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            masks = video_info.get('masks', [])
            has_masks = len(masks) > 0
            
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
            
            # Add each frame as a separate entry with corresponding mask
            for frame_path in sampled_frames:
                # Try to find matching mask
                mask_path = None
                if has_masks and video_info['label'] == 1:  # Only fake videos have meaningful masks
                    # Match mask by frame filename
                    frame_basename = os.path.basename(frame_path)
                    for mp in masks:
                        if os.path.basename(mp) == frame_basename:
                            mask_path = mp
                            break
                    # If no exact match, try by index
                    if mask_path is None and len(masks) > 0:
                        frame_idx = frames.index(frame_path) if frame_path in frames else 0
                        mask_idx = min(frame_idx, len(masks) - 1)
                        mask_path = masks[mask_idx]
                
                frame_list.append({
                    'frame_path': frame_path,
                    'mask_path': mask_path,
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
        Get a frame sample with mask.
        
        Args:
            index (int): Frame index
            
        Returns:
            dict: Dictionary containing:
                - 'image': torch.Tensor of shape (C, H, W)
                - 'label': int (0=real, 1=fake)
                - 'mask': torch.Tensor of shape (1, H, W)
                - 'video_name': str
                - 'method': str
        """
        frame_info = self.frame_list[index]
        
        # Load image
        image = self._load_image(frame_info['frame_path'])
        
        # Apply transform to image
        if self.transform is not None:
            image = self.transform(image)
        else:
            # Default: convert PIL to tensor
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        # Load mask
        mask = self._load_pcl_mask(frame_info['mask_path'], frame_info['label'])
        
        return {
            'image': image,
            'label': frame_info['label'],
            'mask': mask,
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
    
    def _load_pcl_mask(self, mask_path: str, label: int) -> torch.Tensor:
        """
        Load mask for PCL method.
        
        For real videos (label=0): returns zero mask.
        For fake videos (label=1): loads mask from file, resizes to resolution.
        
        Args:
            mask_path (str): Path to mask file (can be None)
            label (int): 0 for real, 1 for fake
            
        Returns:
            torch.Tensor: Mask of shape (1, H, W) with values in [0, 1]
        """
        if label == 0 or mask_path is None or not os.path.exists(str(mask_path)):
            # Real video or no mask available: return zero mask
            return torch.zeros(1, self.resolution, self.resolution)
        
        try:
            # Load mask as grayscale
            mask = Image.open(mask_path).convert('L')
            mask = mask.resize((self.resolution, self.resolution), Image.BILINEAR)
            
            # Convert to tensor and normalize to [0, 1]
            mask_np = np.array(mask).astype(np.float32) / 255.0
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)  # (1, H, W)
            
            return mask_tensor
        except Exception as e:
            print(f"Error loading mask {mask_path}: {e}")
            return torch.zeros(1, self.resolution, self.resolution)
