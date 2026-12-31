"""
SLADD Dataset - Paired Frame-Level Dataset for SLADD Deepfake Detection.

SLADD requires paired (real, fake) samples during training for its adversarial
synthesizer module. During test/validation, it operates as a standard frame-level
dataset.

Key features:
- Training: Returns paired (fake_frame, real_frame) with landmarks and masks
- Test/Val: Returns single frames (standard frame-level)
- Landmarks: Estimated from alignment template (5-point → pseudo 68-point)
- Masks: Loaded from preprocessed files; zero masks for real videos
"""

import os
import random
import numpy as np
import cv2
import torch
from typing import Dict, Any, List
from .base_dataset import BaseDataset


def compute_template_landmarks(resolution=256, scale=1.3):
    """
    Compute pseudo 68-point landmarks from the alignment template.
    
    Since all faces are aligned to a standard template during preprocessing,
    the facial feature positions are approximately fixed. This function computes
    the landmark positions based on the alignment template used in preprocessing.
    
    The preprocessing uses MediaPipe 5-point landmarks and aligns faces to:
        left_eye, right_eye, nose, left_mouth, right_mouth
    using a standard template from ArcFace.
    
    Args:
        resolution (int): Output image resolution (default: 256)
        scale (float): Scale factor used in preprocessing (default: 1.3)
        
    Returns:
        np.ndarray: (68, 2) pseudo landmark array with key indices filled
    """
    # Standard face template (same as preprocessing/preprocess.py)
    dst = np.array([
        [30.2946, 51.6963],  # left eye
        [65.5318, 51.5014],  # right eye
        [48.0252, 71.7366],  # nose
        [33.5493, 92.3655],  # left mouth
        [62.7299, 92.2041]   # right mouth
    ], dtype=np.float32)
    
    # Adjust for 112x112 standard template
    dst[:, 0] += 8.0
    
    # Scale to output size
    dst[:, 0] = dst[:, 0] * resolution / 112
    dst[:, 1] = dst[:, 1] * resolution / 112
    
    # Apply margin
    margin_rate = scale - 1
    x_margin = resolution * margin_rate / 2.0
    y_margin = resolution * margin_rate / 2.0
    
    dst[:, 0] += x_margin
    dst[:, 1] += y_margin
    
    dst[:, 0] *= resolution / (resolution + 2 * x_margin)
    dst[:, 1] *= resolution / (resolution + 2 * y_margin)
    
    left_eye_center = dst[0]
    right_eye_center = dst[1]
    nose = dst[2]
    left_mouth = dst[3]
    right_mouth = dst[4]
    
    # Estimate inter-eye distance and eye dimensions
    inter_eye_dist = np.linalg.norm(right_eye_center - left_eye_center)
    eye_half_w = inter_eye_dist / 6.0
    eye_half_h = eye_half_w * 0.5
    
    # Build pseudo 68-point landmark array
    # Only fill indices used by SLADD's synthesizer:
    # 33 (nose tip), 36-41 (left eye), 42-47 (right eye), 48 (left mouth), 54 (right mouth)
    lmk68 = np.zeros((68, 2), dtype=np.float32)
    
    # Nose tip (index 33)
    lmk68[33] = nose
    
    # Left eye (indices 36-41)
    lmk68[36] = [left_eye_center[0] - eye_half_w, left_eye_center[1]]       # outer corner
    lmk68[37] = [left_eye_center[0] - eye_half_w * 0.5, left_eye_center[1] - eye_half_h]  # upper outer
    lmk68[38] = [left_eye_center[0] + eye_half_w * 0.5, left_eye_center[1] - eye_half_h]  # upper inner
    lmk68[39] = [left_eye_center[0] + eye_half_w, left_eye_center[1]]       # inner corner
    lmk68[40] = [left_eye_center[0] + eye_half_w * 0.5, left_eye_center[1] + eye_half_h]  # lower inner
    lmk68[41] = [left_eye_center[0] - eye_half_w * 0.5, left_eye_center[1] + eye_half_h]  # lower outer
    
    # Right eye (indices 42-47)
    lmk68[42] = [right_eye_center[0] - eye_half_w, right_eye_center[1]]     # inner corner
    lmk68[43] = [right_eye_center[0] - eye_half_w * 0.5, right_eye_center[1] - eye_half_h]
    lmk68[44] = [right_eye_center[0] + eye_half_w * 0.5, right_eye_center[1] - eye_half_h]
    lmk68[45] = [right_eye_center[0] + eye_half_w, right_eye_center[1]]     # outer corner
    lmk68[46] = [right_eye_center[0] + eye_half_w * 0.5, right_eye_center[1] + eye_half_h]
    lmk68[47] = [right_eye_center[0] - eye_half_w * 0.5, right_eye_center[1] + eye_half_h]
    
    # Mouth corners (indices 48, 54)
    lmk68[48] = left_mouth
    lmk68[54] = right_mouth
    
    return lmk68


# Pre-compute template landmarks (shared across all instances)
_TEMPLATE_LANDMARKS_256 = compute_template_landmarks(resolution=256, scale=1.3)


class SLADDDataset(BaseDataset):
    """
    Dataset for SLADD method.
    
    Training mode: Paired dataset returning (fake, real) frame pairs with landmarks and masks.
    Test/Val mode: Standard frame-level dataset returning individual frames.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize SLADD dataset.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train', 'val', or 'test'
            transform: Transform to apply to frames (for test/val mode)
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get template landmarks for this resolution
        scale = 1.3  # Same as preprocessing
        self.template_landmarks = compute_template_landmarks(self.resolution, scale)
        
        # Separate real and fake videos
        self.real_videos = [v for v in self.video_list if v['label'] == 0]
        self.fake_videos = [v for v in self.video_list if v['label'] == 1]
        
        if mode == 'train':
            # Build frame lists for paired sampling
            self.fake_frame_list = self._build_frame_list(self.fake_videos)
            self.real_frame_list = self._build_frame_list(self.real_videos)
            
            if len(self.fake_frame_list) == 0:
                raise ValueError("No fake frames found for SLADD paired training")
            if len(self.real_frame_list) == 0:
                raise ValueError("No real frames found for SLADD paired training")
            
            print(f"[SLADD-{mode.upper()}] {len(self.fake_frame_list)} fake frames, "
                  f"{len(self.real_frame_list)} real frames (paired mode)")
        else:
            # For test/val, use all frames as standard frame-level
            self.frame_list = self._build_frame_list(self.video_list)
            print(f"[SLADD-{mode.upper()}] {len(self.frame_list)} frames from {len(self.video_list)} videos")
    
    def _build_frame_list(self, video_list: List[Dict]) -> List[Dict]:
        """Build a flat list of individual frames from video list."""
        num_frames = self.config['dataset'].get('num_frames', 32)
        frame_list = []
        
        for video_info in video_list:
            frames = video_info['frames']
            masks = video_info.get('masks', [])
            
            # Sample frames
            if self.sampler is not None:
                sampled_indices = self._get_sampled_indices(frames)
            else:
                if len(frames) > num_frames:
                    indices = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
                    sampled_indices = indices.tolist()
                else:
                    sampled_indices = list(range(len(frames)))
            
            for idx in sampled_indices:
                frame_path = frames[idx]
                mask_path = masks[idx] if idx < len(masks) else None
                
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
    
    def _get_sampled_indices(self, frames):
        """Get sampled frame indices using sampler."""
        sampled_frames = self.sampler.sample_frames(frames)
        # Map sampled frames back to indices
        indices = []
        for sf in sampled_frames:
            try:
                idx = frames.index(sf)
                indices.append(idx)
            except ValueError:
                indices.append(0)
        return indices
    
    def _load_mask(self, mask_path, resolution=None):
        """
        Load mask image from file.
        
        Args:
            mask_path: Path to mask file, or None
            resolution: Target resolution
            
        Returns:
            np.ndarray: Mask of shape (H, W, 1), normalized to [0, 1]
        """
        if resolution is None:
            resolution = self.resolution
        
        if mask_path is not None and os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                mask = cv2.resize(mask, (resolution, resolution))
                mask = mask.astype(np.float32) / 255.0
                mask = np.expand_dims(mask, axis=-1)  # (H, W, 1)
                return mask
        
        # Return zero mask if no mask available
        return np.zeros((resolution, resolution, 1), dtype=np.float32)
    
    def __len__(self) -> int:
        if self.mode == 'train':
            return len(self.fake_frame_list)
        else:
            return len(self.frame_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self.mode == 'train':
            return self._getitem_train(index)
        else:
            return self._getitem_test(index)
    
    def _getitem_train(self, index: int) -> Dict[str, Any]:
        """
        Get a paired (fake, real) sample for training.
        
        Returns a tuple of (fake_data, real_data) dicts.
        The collate_fn will stack them as [real_batch, fake_batch].
        """
        # Get fake frame
        fake_info = self.fake_frame_list[index]
        fake_image = self._load_image(fake_info['frame_path'])
        fake_mask = self._load_mask(fake_info['mask_path'])
        fake_landmark = self.template_landmarks.copy()
        
        # Get random real frame
        real_idx = random.randint(0, len(self.real_frame_list) - 1)
        real_info = self.real_frame_list[real_idx]
        real_image = self._load_image(real_info['frame_path'])
        real_mask = self._load_mask(real_info['mask_path'])
        real_landmark = self.template_landmarks.copy()
        
        # Convert images to numpy arrays and resize
        fake_np = np.array(fake_image)
        real_np = np.array(real_image)
        
        if fake_np.shape[0] != self.resolution or fake_np.shape[1] != self.resolution:
            fake_np = cv2.resize(fake_np, (self.resolution, self.resolution))
        if real_np.shape[0] != self.resolution or real_np.shape[1] != self.resolution:
            real_np = cv2.resize(real_np, (self.resolution, self.resolution))
        
        # Normalize to [-1, 1] (matching SLADD's expected input range)
        # ToTensor: [0,255] -> [0,1], then Normalize(0.5, 0.5): [0,1] -> [-1,1]
        fake_tensor = torch.from_numpy(fake_np).permute(2, 0, 1).float() / 255.0
        fake_tensor = (fake_tensor - 0.5) / 0.5
        
        real_tensor = torch.from_numpy(real_np).permute(2, 0, 1).float() / 255.0
        real_tensor = (real_tensor - 0.5) / 0.5
        
        fake_data = {
            'image': fake_tensor,
            'landmark': torch.from_numpy(fake_landmark),
            'mask': torch.from_numpy(fake_mask),
            'label': fake_info['label'],
            'video_name': fake_info['video_name'],
            'method': fake_info['method']
        }
        
        real_data = {
            'image': real_tensor,
            'landmark': torch.from_numpy(real_landmark),
            'mask': torch.from_numpy(real_mask),
            'label': real_info['label'],
            'video_name': real_info['video_name'],
            'method': real_info['method']
        }
        
        return (fake_data, real_data)
    
    def _getitem_test(self, index: int) -> Dict[str, Any]:
        """Get a single frame for test/validation."""
        frame_info = self.frame_list[index]
        image = self._load_image(frame_info['frame_path'])
        
        # Apply transform if available
        if self.transform is not None:
            image = self.transform(image)
        else:
            image_np = np.array(image)
            if image_np.shape[0] != self.resolution or image_np.shape[1] != self.resolution:
                image_np = cv2.resize(image_np, (self.resolution, self.resolution))
            image = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
            image = (image - 0.5) / 0.5
        
        return {
            'image': image,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
    
    @staticmethod
    def collate_fn(batch):
        """
        Custom collate function for SLADD paired training.
        
        Each item in batch is a tuple of (fake_data, real_data).
        Stacks them as [real_batch, fake_batch] to match SLADD's syn_preprocess expectation.
        
        Returns:
            dict: Batch dictionary with keys:
                - 'image': (2*B, C, H, W) - [real_images, fake_images]
                - 'landmark': (2*B, 68, 2) - [real_landmarks, fake_landmarks]
                - 'mask': (2*B, H, W, 1) - [real_masks, fake_masks]
                - 'label': (2*B,) - [real_labels, fake_labels]
                - 'video_name': list of names
                - 'method': list of methods
        """
        fake_items = [item[0] for item in batch]
        real_items = [item[1] for item in batch]
        
        # Stack: [real_batch, fake_batch]
        images = torch.stack([item['image'] for item in real_items] + 
                           [item['image'] for item in fake_items])
        landmarks = torch.stack([item['landmark'] for item in real_items] + 
                              [item['landmark'] for item in fake_items])
        masks = torch.stack([item['mask'] for item in real_items] + 
                          [item['mask'] for item in fake_items])
        labels = torch.tensor([item['label'] for item in real_items] + 
                            [item['label'] for item in fake_items])
        video_names = [item['video_name'] for item in real_items] + \
                      [item['video_name'] for item in fake_items]
        methods = [item['method'] for item in real_items] + \
                 [item['method'] for item in fake_items]
        
        return {
            'image': images,
            'landmark': landmarks,
            'mask': masks,
            'label': labels,
            'video_name': video_names,
            'method': methods
        }
