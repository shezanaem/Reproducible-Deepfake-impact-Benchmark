"""
UCF Dataset - Uncovering Common Features for Generalizable Deepfake Detection

Based on UCF implementation from reference implementation.
Paper: UCF: Uncovering Common Features for Generalizable Deepfake Detection (arXiv 2023)

Key features:
- Returns paired images (real + fake) for dual encoder training
- Supports specific manipulation method labels for multi-task learning
- Frame-level sampling with uniform selection
"""

import random
import numpy as np
import torch
from typing import Dict, Any, List
from PIL import Image

from .base_dataset import BaseDataset


class UCFDataset(BaseDataset):
    """
    Dataset for UCF method (frame-level with paired real+fake images).
    
    Returns paired images with shape (2*C, H, W) = (real, fake) concatenated.
    Also returns label_spe for specific manipulation method classification.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize UCF dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform pipeline
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get UCF-specific parameters
        aug_config = config.get('data_augmentation', {})
        self.pair = aug_config.get('pair', True)  # UCF requires pairs
        
        # Build label_spe mapping (manipulation method -> label)
        self._build_label_spe_mapping()
        
        # Build frame list (one entry per frame)
        self.frame_list = self._build_frame_list()
        
        print(f"[UCF-{mode.upper()}] {len(self.frame_list)} frames loaded")
        print(f"[UCF] Specific labels: {self.label_spe_dict}")
    
    def _build_label_spe_mapping(self):
        """
        Build mapping from manipulation method to specific label.
        
        For UCF multi-task learning:
        - Real methods: 0 (all real methods share label 0)
        - Fake method 1 (e.g., FF-DF): 1
        - Fake method 2 (e.g., FF-F2F): 2
        - Fake method 3 (e.g., FF-FS): 3
        - Fake method 4 (e.g., FF-NT): 4
        """
        # Auto-detect all real/fake methods by checking labels
        self.label_spe_dict = {}
        
        # Check all methods in dataset
        for method in self.data.keys():
            # Get first video from train split to check label
            if 'train' in self.data[method]:
                split_data = self.data[method]['train']
                if split_data:
                    first_video = next(iter(split_data.values()))
                    label_str = first_video.get('label', '').lower()
                    
                    if label_str == 'real':
                        # All real methods get label 0
                        self.label_spe_dict[method] = 0
        
        # Assign labels to manipulation methods (fake methods)
        for idx, method in enumerate(self.manipulation_methods, start=1):
            self.label_spe_dict[method] = idx
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build list of frames from videos.
        
        Returns:
            list: List of dicts containing frame info
        """
        frame_list = []
        
        for video_info in self.video_list:
            video_name = video_info['video_name']
            label = video_info['label']
            method = video_info['method']
            frames = video_info['frames']
            
            # Get specific label
            label_spe = self.label_spe_dict.get(method, 0)
            
            # Sample frames using sampler
            if self.sampler is not None and len(frames) > 0:
                sampled_frames = self.sampler.sample_frames(frames)
            else:
                sampled_frames = frames
            
            # Add each frame to list
            for frame_path in sampled_frames:
                frame_list.append({
                    'frame_path': frame_path,
                    'video_name': video_name,
                    'label': label,
                    'label_spe': label_spe,
                    'method': method
                })
        
        return frame_list
    
    def __len__(self) -> int:
        """Return dataset size (number of fake frames, since we index into fake_frames)."""
        # Build real/fake lists if not cached
        if not hasattr(self, '_real_frames'):
            self._real_frames = [f for f in self.frame_list if f['label'] == 0]
            self._fake_frames = [f for f in self.frame_list if f['label'] == 1]
        
        # Return number of fake frames (we index into _fake_frames in __getitem__)
        return len(self._fake_frames)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a paired sample (real + fake).
        
        Following pairDataset design:
        - Returns dict with 'real' and 'fake' keys
        - collate_fn concatenates them as [real_batch, fake_batch]
        
        Args:
            index: Index of the pair (index into fake_frames list)
            
        Returns:
            dict: {
                'real': (image_tensor, label, label_spe)
                'fake': (image_tensor, label, label_spe)
            }
        """
        # Lazily build real/fake frame lists (cached for efficiency)
        if not hasattr(self, '_real_frames'):
            self._real_frames = [f for f in self.frame_list if f['label'] == 0]
            self._fake_frames = [f for f in self.frame_list if f['label'] == 1]
        
        # Get fake frame (index into fake list)
        fake_frame_info = self._fake_frames[index]
        
        # Randomly select a real frame
        real_idx = torch.randint(0, len(self._real_frames), (1,)).item()
        real_frame_info = self._real_frames[real_idx]
        
        # Load images
        real_img = self._load_image(real_frame_info['frame_path'])
        fake_img = self._load_image(fake_frame_info['frame_path'])
        
        # Apply transforms independently
        if self.transform is not None:
            # Transform each image independently
            real_img_t = self.transform(real_img)
            fake_img_t = self.transform(fake_img)
        else:
            # Fallback: simple conversion
            import torchvision.transforms as T
            to_tensor = T.ToTensor()
            real_img_t = to_tensor(real_img)
            fake_img_t = to_tensor(fake_img)
        
        # Return in pairDataset format (add video_name and method for video-level aggregation)
        return {
            'real': (real_img_t, real_frame_info['label'], real_frame_info['label_spe'], 
                    real_frame_info['video_name'], real_frame_info['method']),
            'fake': (fake_img_t, fake_frame_info['label'], fake_frame_info['label_spe'],
                    fake_frame_info['video_name'], fake_frame_info['method'])
        }
    
    @staticmethod
    def collate_fn(batch):
        """
        Collate batch following  pairDataset.
        
        Concatenates real and fake as [real_batch, fake_batch].
        Also collects video_name and method for video-level aggregation.
        """
        # Separate real and fake (now includes video_name and method)
        real_data = [data['real'] for data in batch]
        fake_data = [data['fake'] for data in batch]
        
        real_images, real_labels, real_spe_labels, real_video_names, real_methods = zip(*real_data)
        fake_images, fake_labels, fake_spe_labels, fake_video_names, fake_methods = zip(*fake_data)
        
        # Stack within each group
        real_images = torch.stack(real_images, dim=0)
        real_labels = torch.LongTensor(real_labels)
        real_spe_labels = torch.LongTensor(real_spe_labels)
        
        fake_images = torch.stack(fake_images, dim=0)
        fake_labels = torch.LongTensor(fake_labels)
        fake_spe_labels = torch.LongTensor(fake_spe_labels)
        
        # Concatenate: [real_batch, fake_batch]
        images = torch.cat([real_images, fake_images], dim=0)  # (B*2, C, H, W)
        labels = torch.cat([real_labels, fake_labels], dim=0)  # (B*2,)
        spe_labels = torch.cat([real_spe_labels, fake_spe_labels], dim=0)  # (B*2,)
        
        # Concatenate video names and methods
        video_names = list(real_video_names) + list(fake_video_names)
        methods = list(real_methods) + list(fake_methods)
        
        return {
            'image': images,
            'label': labels,
            'label_spe': spe_labels,
            'video_name': video_names,  # List of video names for video-level aggregation
            'method': methods  # List of manipulation methods
        }


class UCFDatasetTest(BaseDataset):
    """
    UCF Dataset for testing (single frames, no pairing).
    
    During inference, UCF only needs single frames for classification.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'test', transform=None, sampler=None):
        """
        Initialize UCF test dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'test' or 'val'
            transform: Transform pipeline
            sampler: Frame sampler
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Build frame list
        self.frame_list = self._build_frame_list()
        
        print(f"[UCF-{mode.upper()}] {len(self.frame_list)} frames loaded")
    
    def _build_frame_list(self) -> List[Dict]:
        """Build list of frames from videos."""
        frame_list = []
        
        for video_info in self.video_list:
            video_name = video_info['video_name']
            label = video_info['label']
            method = video_info['method']
            frames = video_info['frames']
            
            # Sample frames using sampler
            if self.sampler is not None and len(frames) > 0:
                sampled_frames = self.sampler.sample_frames(frames)
            else:
                sampled_frames = frames
            
            # Add each frame to list
            for frame_path in sampled_frames:
                frame_list.append({
                    'frame_path': frame_path,
                    'video_name': video_name,
                    'label': label,
                    'method': method
                })
        
        return frame_list
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.frame_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a single frame sample.
        
        Args:
            index: Frame index
            
        Returns:
            dict: {
                'image': torch.Tensor of shape (C, H, W)
                'label': int
                'video_name': str
            }
        """
        frame_info = self.frame_list[index]
        
        # Load image
        img = self._load_image(frame_info['frame_path'])
        
        # Apply transform
        if self.transform is not None:
            img = self.transform(img)
        else:
            import torchvision.transforms as T
            to_tensor = T.ToTensor()
            img = to_tensor(img)
        
        return {
            'image': img,
            'label': frame_info['label'],
            'video_name': frame_info['video_name']
        }
