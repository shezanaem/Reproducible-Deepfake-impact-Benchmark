"""
FFD Dataset - Face Forensics Detector Dataset

For frame-level deepfake detection with FFD method.
Supports optional mask loading for attention map supervision.

Reference:
@inproceedings{dang2020detection,
  title={On the detection of digital face manipulation},
  author={Dang, Hao and Liu, Feng and Stehouwer, Joel and Liu, Xiaoming and Jain, Anil K},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern recognition},
  pages={5781--5790},
  year={2020}
}
"""

import random
import numpy as np
import torch
from typing import Dict, Any, List
from PIL import Image

from .base_dataset import BaseDataset


class FFDDataset(BaseDataset):
    """
    Dataset for FFD method (frame-level).
    
    Returns single frames for deepfake detection.
    Optionally returns mask for attention map supervision.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize FFD dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to images
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get FFD-specific parameters
        self.with_mask = config['dataset'].get('with_mask', False)
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get number of frames to sample per video
        self.num_frames = config['dataset'].get('num_frames', 32)
        
        # Build frame list (one entry per frame)
        self.frame_list = self._build_frame_list()
        
        print(f"[FFD-{mode.upper()}] {len(self.frame_list)} frames from {len(self.video_list)} videos")
        if self.with_mask:
            print(f"[FFD-{mode.upper()}] Mask supervision enabled")
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build list of frames from video list.
        
        Returns:
            list: List of frame dictionaries containing:
                - 'frame_path': str
                - 'label': int
                - 'video_name': str
                - 'method': str
                - 'mask_path': str (optional)
        """
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            masks = video_info.get('masks', [])
            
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
            
            # Handle mask paths if available
            if self.with_mask and len(masks) > 0:
                # Sample masks with same indices
                if self.sampler is not None:
                    sampled_masks = self.sampler.sample_frames(masks)
                else:
                    if len(masks) > self.num_frames:
                        indices = np.linspace(0, len(masks) - 1, self.num_frames, dtype=int)
                        sampled_masks = [masks[i] for i in indices]
                    else:
                        sampled_masks = masks
            else:
                sampled_masks = [None] * len(sampled_frames)
            
            # Add each frame as a separate entry
            for i, frame_path in enumerate(sampled_frames):
                frame_info = {
                    'frame_path': frame_path,
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                }
                
                if self.with_mask and i < len(sampled_masks):
                    frame_info['mask_path'] = sampled_masks[i]
                
                frame_list.append(frame_info)
        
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
                - 'mask': torch.Tensor (optional, if with_mask=True)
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
        
        # Build return dictionary
        result = {
            'image': image,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
        
        # Load mask if requested
        if self.with_mask and 'mask_path' in frame_info and frame_info['mask_path'] is not None:
            mask = self._load_mask_ffd(frame_info['mask_path'])
            result['mask'] = mask
        elif self.with_mask:
            # Provide None if mask not available
            result['mask'] = None
        
        return result
    
    def _load_mask_ffd(self, mask_path: str) -> torch.Tensor:
        """
        Load and preprocess mask for FFD.
        
        The mask is resized to match the feature map size (19x19 for 256x256 input
        going through Xception up to block7).
        
        Args:
            mask_path: Path to mask image
            
        Returns:
            torch.Tensor: Mask tensor of shape (1, 19, 19)
        """
        try:
            # Load mask as grayscale
            mask = Image.open(mask_path).convert('L')
            
            # Resize to feature map size (19x19)
            # This matches the attention map output size in FFD
            mask = mask.resize((19, 19), Image.BILINEAR)
            
            # Convert to tensor and normalize to [0, 1]
            mask_tensor = torch.from_numpy(np.array(mask)).float() / 255.0
            mask_tensor = mask_tensor.unsqueeze(0)  # (1, 19, 19)
            
            return mask_tensor
        except Exception as e:
            print(f"Error loading mask {mask_path}: {e}")
            # Return zero mask as fallback
            return torch.zeros(1, 19, 19)
