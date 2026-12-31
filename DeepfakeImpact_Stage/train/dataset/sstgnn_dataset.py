"""
SSTGNN Dataset - Spatiotemporal Spectral GNN for Video Deepfake Detection.

For the SSTGNN method, each video is split into sliding windows of 8 consecutive
frames. Each frame is resized to 224x224 and divided into a 7x7 grid of 32x32 patches.

Returns data in shape (T, num_patches, C, patch_H, patch_W) = (8, 49, 3, 32, 32).
"""

import numpy as np
import torch
import cv2
from PIL import Image
from typing import Dict, Any, List

from .base_dataset import BaseDataset


class SSTGNNDataset(BaseDataset):
    """
    Dataset for SSTGNN method.
    
    Splits each video into sliding windows of window_size frames.
    Each frame is divided into a grid of patches for GNN processing.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train',
                 transform=None, sampler=None):
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # SSTGNN-specific parameters
        dataset_config = config.get('dataset', {})
        model_config = config.get('model', {})
        self.window_size = model_config.get('num_frames', 8)
        self.patch_h = dataset_config.get('patch_size', [32, 32])[0]
        self.patch_w = dataset_config.get('patch_size', [32, 32])[1]
        self.frame_size = dataset_config.get('resolution', 224)
        self.max_windows = dataset_config.get('max_windows_per_video', 5)
        self.stride = dataset_config.get('window_stride', None)  # None = same as window_size
        if self.stride is None:
            self.stride = self.window_size
        
        # Expand video_list into clip samples (each window is a sample)
        self.clip_list = self._build_clip_list()
        
        print(f"[SSTGNN-{mode.upper()}] {len(self.video_list)} videos -> "
              f"{len(self.clip_list)} clips ({self.window_size} frames/clip)")
    
    def _build_clip_list(self) -> List[Dict]:
        """Expand videos into sliding window clips."""
        clip_list = []
        for video_info in self.video_list:
            frame_paths = video_info['frames']
            n_frames = len(frame_paths)
            
            if n_frames < self.window_size:
                # Pad with last frame to reach window_size
                padded = frame_paths + [frame_paths[-1]] * (self.window_size - n_frames)
                clip_list.append({
                    'frame_paths': padded[:self.window_size],
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                })
                continue
            
            count = 0
            for start in range(0, n_frames - self.window_size + 1, self.stride):
                window = frame_paths[start:start + self.window_size]
                clip_list.append({
                    'frame_paths': window,
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                })
                count += 1
                if count >= self.max_windows:
                    break
        
        return clip_list
    
    def __len__(self) -> int:
        return len(self.clip_list)
    
    def _frame_to_patches(self, frame: np.ndarray) -> torch.Tensor:
        """
        Divide a single frame into a grid of patches.
        
        Args:
            frame: numpy array of shape (H, W, C) with H=W=224
            
        Returns:
            tensor of shape (num_patches, C, patch_h, patch_w)
        """
        h, w, c = frame.shape
        nH = h // self.patch_h  # 224 // 32 = 7
        nW = w // self.patch_w  # 224 // 32 = 7
        
        patches = []
        for i in range(nH):
            for j in range(nW):
                patch = frame[i*self.patch_h:(i+1)*self.patch_h,
                             j*self.patch_w:(j+1)*self.patch_w, :]
                patches.append(torch.from_numpy(patch).permute(2, 0, 1))  # (C, pH, pW)
        
        return torch.stack(patches, dim=0)  # (num_patches, C, pH, pW)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        clip_info = self.clip_list[index]
        frame_paths = clip_info['frame_paths']
        
        frames_patches = []
        for path in frame_paths:
            # Load and resize frame
            img = self._load_image(path)
            img_np = np.array(img.resize((self.frame_size, self.frame_size)))
            
            # Apply transform if available (for data augmentation)
            if self.transform is not None:
                try:
                    # albumentations transform
                    result = self.transform(image=img_np)
                    if isinstance(result, dict):
                        img_np = result['image']
                        if isinstance(img_np, torch.Tensor):
                            # Transform already converted to tensor with normalization
                            # We need raw numpy for patching, so skip transform normalization
                            # and handle it ourselves
                            img_np = np.array(img.resize((self.frame_size, self.frame_size)))
                except Exception:
                    pass
            
            # Convert to float and normalize to [0, 1]
            img_np = img_np.astype(np.float32) / 255.0
            
            # Divide frame into patches
            patches = self._frame_to_patches(img_np)  # (49, 3, 32, 32)
            frames_patches.append(patches)
        
        # Stack: (T, num_patches, C, pH, pW)
        patch_tensor = torch.stack(frames_patches, dim=0)
        
        return {
            'image': patch_tensor,
            'label': clip_info['label'],
            'video_name': clip_info['video_name'],
            'method': clip_info['method']
        }
