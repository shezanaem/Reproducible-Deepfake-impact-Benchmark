"""
Effort Dataset - Frame-level deepfake detection

Based on abstract dataset implementation.
Key features:
- Frame-level detection (sample frames uniformly from videos)
- CLIP-specific normalization
- Standard augmentation pipeline
"""

import random
import numpy as np
import torch
from typing import Dict, Any, List
from PIL import Image

from .base_dataset import BaseDataset


class EffortDataset(BaseDataset):
    """
    Dataset for Effort method (frame-level detection).
    
    Samples frames uniformly from videos and applies standard augmentation.
    Uses CLIP-specific normalization (different from typical ImageNet).
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize Effort dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform pipeline (should use CLIP normalization)
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Build frame list (one entry per frame)
        self.frame_list = self._build_frame_list()
        
        print(f"[Effort-{mode.upper()}] {len(self.frame_list)} frames loaded")
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build list of individual frames.
        
        Samples frames uniformly from each video using the provided sampler.
        
        Returns:
            list: List of frame info dicts
        """
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            label = video_info['label']
            video_name = video_info['video_name']
            method = video_info.get('method', 'unknown')
            
            # Sample frames if sampler is provided
            if self.sampler is not None:
                sampled_frames = self.sampler.sample_frames(frames)
            else:
                # No sampler: use all frames
                sampled_frames = frames
            
            # Add each frame to frame list
            for frame_path in sampled_frames:
                frame_list.append({
                    'frame_path': frame_path,
                    'label': label,
                    'video_name': video_name,
                    'method': method
                })
        
        return frame_list
    
    def __len__(self) -> int:
        """Return number of frames."""
        return len(self.frame_list)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single frame with augmentation.
        
        Args:
            idx (int): Frame index
        
        Returns:
            dict: Dictionary containing:
                - 'image': Tensor of shape (C, H, W)
                - 'label': Integer label (0=real, 1=fake)
                - 'video_name': Video name string
                - 'method': Method name string
        """
        frame_info = self.frame_list[idx]
        
        # Load image
        image = self._load_image(frame_info['frame_path'])
        
        # Apply transform
        if self.transform is not None:
            # CommonTransform or other transform classes handle PIL/numpy conversion internally
            image = self.transform(image)
        else:
            # No transform: convert to tensor manually
            if isinstance(image, Image.Image):
                image = np.array(image)
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Build output dict
        output = {
            'image': image,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
        
        return output
    
    def _load_image(self, image_path: str) -> Image.Image:
        """
        Load image from path.
        
        Args:
            image_path (str): Path to image file
        
        Returns:
            PIL.Image: RGB image
        """
        try:
            image = Image.open(image_path).convert('RGB')
            return image
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return black image as fallback
            resolution = self.config['dataset'].get('resolution', 224)
            return Image.new('RGB', (resolution, resolution), (0, 0, 0))
