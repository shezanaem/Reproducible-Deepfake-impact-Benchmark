"""
Capsule Network Dataset - Frame-Level Deepfake Detection

For frame-level methods that process individual frames.
Returns single frames from each video.

IMPORTANT: Uses the same image loading as :
- cv2.imread() + cv2.cvtColor(BGR->RGB)
- cv2.resize() with INTER_CUBIC interpolation
- torchvision.transforms.ToTensor() + Normalize()

Reference:
@inproceedings{nguyen2019capsule,
  title={Capsule-forensics: Using capsule networks to detect forged images and videos},
  author={Nguyen, Huy H and Yamagishi, Junichi and Echizen, Isao},
  booktitle={ICASSP 2019-2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={2307--2311},
  year={2019},
  organization={IEEE}
}
"""

import cv2
import random
import numpy as np
import torch
import torchvision.transforms as T
from typing import Dict, Any, List
from PIL import Image

from .base_dataset import BaseDataset


class CapsuleDataset(BaseDataset):
    """
    Dataset for Capsule Network method (frame-level).
    
    Returns single frames for deepfake detection.
    
    IMPORTANT: Uses the same image loading pipeline as :
    1. cv2.imread() to load image
    2. cv2.cvtColor() to convert BGR to RGB
    3. cv2.resize() with INTER_CUBIC interpolation
    4. ToTensor() + Normalize() (no data augmentation)
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize Capsule dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to images (ignored, we use pipeline)
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get Capsule-specific parameters
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get number of frames to sample per video
        self.num_frames = config['dataset'].get('num_frames', 32)
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Build frame list (one entry per frame)
        self.frame_list = self._build_frame_list()
        
        print(f"[Capsule-{mode.upper()}] {len(self.frame_list)} frames from {len(self.video_list)} videos")
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build list of frames from video list.
        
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
                total_frames = len(frames)
                if total_frames > self.num_frames:
                    # Select self.num_frames frames evenly distributed throughout the video
                    step = total_frames // self.num_frames
                    sampled_frames = [frames[i] for i in range(0, total_frames, step)][:self.num_frames]
                else:
                    sampled_frames = frames
            
            # Add each frame as a separate entry
            for frame_path in sampled_frames:
                frame_info = {
                    'frame_path': frame_path,
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                }
                frame_list.append(frame_info)
        
        # Shuffle for training
        if self.mode == 'train':
            random.shuffle(frame_list)
        
        return frame_list
    
    def _load_image_cv2(self, file_path: str) -> np.ndarray:
        """
        Load image using cv2 (same as load_rgb).
        
        Uses INTER_CUBIC interpolation for resize, matching  exactly.
        
        Args:
            file_path: Path to image file
            
        Returns:
            RGB numpy array of shape (H, W, 3), dtype=uint8
        """
        # Load with cv2 (returns BGR)
        img = cv2.imread(file_path)
        if img is None:
            raise ValueError(f'Failed to load image: {file_path}')
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize with INTER_CUBIC
        img = cv2.resize(img, (self.resolution, self.resolution), interpolation=cv2.INTER_CUBIC)
        
        return img
    
    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert numpy array to tensor (same as to_tensor)."""
        return T.ToTensor()(Image.fromarray(img))
    
    def _normalize(self, img: torch.Tensor) -> torch.Tensor:
        """Normalize tensor (same as normalize)."""
        normalize = T.Normalize(mean=self.mean, std=self.std)
        return normalize(img)
    
    def __len__(self) -> int:
        """Return the number of frames."""
        return len(self.frame_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a frame sample.
        
        Uses the exact same pipeline as :
        1. cv2.imread() + cv2.cvtColor(BGR->RGB) + cv2.resize(INTER_CUBIC)
        2. ToTensor() + Normalize() 
        3. NO data augmentation (use_data_augmentation: false in original config)
        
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
        
        # Load image using cv2
        try:
            image = self._load_image_cv2(frame_info['frame_path'])
        except Exception as e:
            print(f"Error loading image at index {index}: {e}")
            # Skip this image and return the first one
            return self.__getitem__(0)
        
        # To tensor and normalize
        image = self._normalize(self._to_tensor(image))
        
        # Build return dictionary
        result = {
            'image': image,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
        
        return result
