"""
LocalR Dataset - Local Relation Learning for Face Forgery Detection.

Frame-level dataset with additional IDCT (frequency domain) and mask support.
Each video is expanded into individual frame samples.

Key features:
- Computes IDCT (high-frequency DCT components) from each image on-the-fly
- Loads manipulation masks for segmentation loss
- Falls back to label-based masks if mask files are not available
"""

import cv2
import random
import numpy as np
import torch
from typing import Dict, Any, List
from PIL import Image

from .base_dataset import BaseDataset


class LocalRDataset(BaseDataset):
    """
    Dataset for LocalR (LRL) method.
    
    Expands each video into individual frame samples.
    Returns image, IDCT, and mask for each frame.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize LocalRDataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to frames
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get number of frames to sample per video
        self.num_frames = config['dataset'].get('num_frames', 8)
        
        # Get resolution
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Build frame list by expanding videos into individual frames
        self.frame_list = self._build_frame_list()
        
        print(f"[LocalR-{mode.upper()}] {len(self.frame_list)} frames from {len(self.video_list)} videos")
    
    def _build_frame_list(self) -> List[Dict]:
        """Build a flat list of frame entries from all videos."""
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            masks = video_info.get('masks', [])
            
            # Sample frames using sampler or uniform sampling
            if self.sampler is not None:
                sampled_indices = self._get_sample_indices(len(frames))
                sampled_frames = [frames[i] for i in sampled_indices]
                sampled_masks = [masks[i] for i in sampled_indices] if len(masks) == len(frames) else []
            else:
                if len(frames) > self.num_frames:
                    indices = np.linspace(0, len(frames) - 1, self.num_frames, dtype=int)
                    sampled_frames = [frames[i] for i in indices]
                    sampled_masks = [masks[i] for i in indices] if len(masks) == len(frames) else []
                else:
                    sampled_frames = frames
                    sampled_masks = masks if len(masks) == len(frames) else []
            
            for idx, frame_path in enumerate(sampled_frames):
                mask_path = sampled_masks[idx] if idx < len(sampled_masks) else None
                frame_list.append({
                    'frame_path': frame_path,
                    'mask_path': mask_path,
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                })
        
        if self.mode == 'train':
            random.shuffle(frame_list)
        
        return frame_list
    
    def _get_sample_indices(self, total_frames):
        """Get uniform sample indices."""
        if total_frames > self.num_frames:
            indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        else:
            indices = list(range(total_frames))
        return indices
    
    def multi_pass_filter(self, img, r1=0.33, r2=0.66):
        """Multi-pass frequency filter for DCT domain."""
        rows, cols = img.shape
        k = cols / rows

        mask = np.zeros((rows, cols), np.uint8)
        x, y = np.ogrid[:rows, :cols]
        mask_area = (k * x + y < r1 * cols)
        mask[mask_area] = 1
        low_mask = mask

        mask = np.ones((rows, cols), np.uint8)
        x, y = np.ogrid[:rows, :cols]
        mask_area = (k * x + y < r2 * cols)
        mask[mask_area] = 0
        high_mask = mask

        mask1 = np.zeros((rows, cols), np.uint8)
        mask1[low_mask == 0] = 1
        mask2 = np.zeros((rows, cols), np.uint8)
        mask2[high_mask == 0] = 1
        mid_mask = mask1 * mask2

        return low_mask, mid_mask, high_mask
    
    def image2dct(self, img):
        """Convert image to high-frequency IDCT representation."""
        img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img_gray = np.float32(img_gray)
        img_dct = cv2.dct(img_gray)

        low_mask, mid_mask, high_mask = self.multi_pass_filter(img_dct, r1=0.33, r2=0.33)
        img_dct_filterd = high_mask * img_dct
        img_idct = cv2.idct(img_dct_filterd)

        return img_idct
    
    def _load_mask_for_lrl(self, mask_path, label, resolution):
        """
        Load mask for LRL method.
        
        If mask_path is available, load the mask file.
        Otherwise, generate a simple label-based mask:
        - fake (label=1): all-ones mask
        - real (label=0): all-zeros mask
        """
        if mask_path is not None:
            try:
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    mask = cv2.resize(mask, (resolution, resolution))
                    mask = mask.astype(np.float32) / 255.0
                    mask = mask[np.newaxis, :, :]  # (1, H, W)
                    return mask
            except Exception as e:
                pass
        
        # Fallback: generate label-based mask
        if label == 1:  # fake
            mask = np.ones((1, resolution, resolution), dtype=np.float32)
        else:  # real
            mask = np.zeros((1, resolution, resolution), dtype=np.float32)
        return mask
    
    def __len__(self) -> int:
        """Return the number of frame samples."""
        return len(self.frame_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a frame sample with image, IDCT, and mask.
        
        Returns:
            dict: Dictionary containing:
                - 'image': torch.Tensor (C, H, W) - normalized RGB image
                - 'idct': torch.Tensor (1, H, W) - IDCT high-frequency component
                - 'mask': torch.Tensor (1, H, W) - segmentation mask
                - 'label': int (0=real, 1=fake)
                - 'video_name': str
                - 'method': str
        """
        frame_info = self.frame_list[index]
        
        # Load image
        image = self._load_image(frame_info['frame_path'])
        image_np = np.array(image)
        
        # Resize to target resolution
        image_np = cv2.resize(image_np, (self.resolution, self.resolution))
        
        # Compute IDCT from image (before normalization)
        img_idct = self.image2dct(image_np)
        # Normalize IDCT
        img_idct = (img_idct / 255 - 0.5) / 0.5
        img_idct_tensor = torch.from_numpy(img_idct).unsqueeze(0).float()  # (1, H, W)
        
        # Load mask
        mask = self._load_mask_for_lrl(
            frame_info['mask_path'], 
            frame_info['label'],
            self.resolution
        )
        mask_tensor = torch.from_numpy(mask).float()  # (1, H, W)
        
        # Apply transform to RGB image
        if self.transform is not None:
            image_pil = Image.fromarray(image_np)
            image_tensor = self.transform(image_pil)
        else:
            # Fallback: simple normalization
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image_tensor,
            'idct': img_idct_tensor,
            'mask': mask_tensor,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
    
    @staticmethod
    def collate_fn(batch):
        """Custom collate function for LocalR dataset."""
        images = torch.stack([item['image'] for item in batch], dim=0)
        idcts = torch.stack([item['idct'] for item in batch], dim=0)
        masks = torch.stack([item['mask'] for item in batch], dim=0)
        labels = torch.LongTensor([item['label'] for item in batch])
        video_names = [item['video_name'] for item in batch]
        methods = [item['method'] for item in batch]
        
        return {
            'image': images,
            'idct': idcts,
            'mask': masks,
            'label': labels,
            'video_name': video_names,
            'method': methods,
        }
