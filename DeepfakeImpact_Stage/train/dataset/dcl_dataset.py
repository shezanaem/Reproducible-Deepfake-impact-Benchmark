"""
DCL Dataset - Dual Contrastive Learning for Face Forgery Detection

Based on official implementation: https://github.com/IamFive/DCL
Paper: Dual Contrastive Learning for General Face Forgery Detection (AAAI 2022)

Key features:
- Returns image pairs (q, k) for contrastive learning
- Supports 3 data view generation strategies:
  1. Different augmentations on same frame (default 50%)
  2. Frame shift: different frames from same video (diff_frame prob)
  3. High-frequency enhancement: SRM filter (srm prob)
- RandomPatch applied only to query image q
"""

import random
import numpy as np
import torch
from typing import Dict, Any, List
from PIL import Image

from .base_dataset import BaseDataset
from .utils.dcl_augmentations import RandomPatch, setup_srm_layer


class DCLDataset(BaseDataset):
    """
    Dataset for DCL method (frame-level with paired images).
    
    Returns paired images (q, k) with shape (2, C, H, W) for dual contrastive learning.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', transform=None, sampler=None):
        """
        Initialize DCL dataset.
        
        Args:
            config (dict): Configuration dictionary with data_augmentation section
            mode (str): 'train', 'val', or 'test'
            transform: Albumentations transform pipeline
            sampler: Frame sampler for selecting frames from videos
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        
        # Get DCL-specific parameters from data_augmentation config
        aug_config = config.get('data_augmentation', {})
        self.pair = aug_config.get('pair', True)  # DCL requires pairs
        self.diff_frame_prob = aug_config.get('diff_frame', 0.0)
        self.srm_prob = aug_config.get('srm', 0.0)
        random_patch_size = aug_config.get('random_patch', 0)
        self.has_mask = aug_config.get('has_mask', False)
        self.mask_size = aug_config.get('mask_size', 10)
        
        # Get balance parameter (DCL official uses balance=True for training)
        self.balance = aug_config.get('balance', False)
        
        # Initialize DCL augmentations (only for training)
        self.random_patch = None
        self.srm_conv = None
        
        if mode == 'train':
            # RandomPatch: 3x3 grid shuffle
            if random_patch_size > 0:
                self.random_patch = RandomPatch(grid_size=random_patch_size)
                print(f"[DCL] RandomPatch enabled: grid_size={random_patch_size}")
            
            # SRM: High-frequency noise enhancement
            if self.srm_prob > 0:
                self.srm_conv = setup_srm_layer(input_channels=3)
                print(f"[DCL] SRM enabled: prob={self.srm_prob}")
        
        # Build frame list (one entry per frame)
        self.frame_list = self._build_frame_list()
        
        # Apply dataset-level balancing if enabled (official DCL behavior)
        if self.balance and mode == 'train':
            self._apply_balance()
        
        # Build frame-to-video mapping for diff_frame selection
        if self.diff_frame_prob > 0 and mode == 'train':
            self._build_frame_to_video_mapping()
            self.diff_items = self._build_diff_items()
            
            # Verify lengths match
            if len(self.diff_items) != len(self.frame_list):
                raise ValueError(
                    f"Mismatch: diff_items has {len(self.diff_items)} entries "
                    f"but frame_list has {len(self.frame_list)} entries"
                )
            
            print(f"[DCL] Frame shift enabled: prob={self.diff_frame_prob}, "
                  f"diff_items={len(self.diff_items)}")
        else:
            self.diff_items = None
        
        print(f"[DCL-{mode.upper()}] {len(self.frame_list)} frames loaded")
    
    def _build_frame_list(self) -> List[Dict]:
        """
        Build list of individual frames.
        
        Official DCL sampling strategy:
        - For training fake videos: sample num_frames // 3 frames (e.g., 10 frames if num_frames=30)
        - For training real videos: sample num_frames frames (e.g., 30 frames)
        - For val/test: all videos sample num_frames frames
        
        Returns:
            list: List of frame info dicts with optional mask paths
        
        Note:
            - frames and masks are 1-to-1 corresponding (same index, same filename)
            - Real videos have empty masks list
        """
        frame_list = []
        
        for video_info in self.video_list:
            frames = video_info['frames']
            masks = video_info.get('masks', [])
            label = video_info['label']
            
            # Sample frames if sampler is provided
            if self.sampler is not None:
                # Official DCL: For training fake videos, use num_frames // 3
                # This reduces fake video overrepresentation
                if self.mode == 'train' and label == 1:
                    # Fake video: reduce sampling to 1/3
                    # UniformSampler uses 'num_frames', TemporalSegmentSampler uses 'num_segments'
                    if hasattr(self.sampler, 'num_frames'):
                        original_num = self.sampler.num_frames
                        self.sampler.num_frames = max(1, original_num // 3)
                        sampled_frames = self.sampler.sample_frames(frames)
                        self.sampler.num_frames = original_num
                    elif hasattr(self.sampler, 'num_segments'):
                        original_num = self.sampler.num_segments
                        self.sampler.num_segments = max(1, original_num // 3)
                        sampled_frames = self.sampler.sample_frames(frames)
                        self.sampler.num_segments = original_num
                    else:
                        # Fallback: just use default sampling
                        sampled_frames = self.sampler.sample_frames(frames)
                else:
                    # Real video or val/test: use full num_frames
                    sampled_frames = self.sampler.sample_frames(frames)
                
                # For masks, find corresponding masks by matching indices
                if len(masks) > 0:
                    sampled_indices = []
                    for sampled_frame in sampled_frames:
                        try:
                            idx = frames.index(sampled_frame)
                            sampled_indices.append(idx)
                        except ValueError:
                            continue
                    
                    sampled_masks = [masks[i] for i in sampled_indices if i < len(masks)]
                else:
                    sampled_masks = []
                
                frames = sampled_frames
                masks = sampled_masks
            
            # Build frame list with 1-to-1 frame-mask correspondence
            for i, frame_path in enumerate(frames):
                frame_dict = {
                    'frame_path': frame_path,
                    'label': label,
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                }
                
                # Add corresponding mask path (1-to-1 mapping with frame)
                if i < len(masks) and masks[i]:
                    frame_dict['mask_path'] = masks[i]
                else:
                    frame_dict['mask_path'] = None
                
                frame_list.append(frame_dict)
        
        return frame_list
    
    def _apply_balance(self):
        """
        Apply dataset-level balancing to ensure equal number of real and fake frames.
        
        This follows official DCL implementation (ffpp.py lines 93-100):
        - If more real frames than fake: downsample real to match fake
        - If more fake frames than real: downsample fake to match real
        
        This prevents batch imbalance by ensuring dataset has 50-50 real/fake distribution.
        """
        # Separate real and fake frames
        real_frames = [f for f in self.frame_list if f['label'] == 0]
        fake_frames = [f for f in self.frame_list if f['label'] == 1]
        
        pos_len = len(real_frames)
        neg_len = len(fake_frames)
        
        print(f'[DCL] Before balance: total={pos_len + neg_len} | real={pos_len}, fake={neg_len}')
        
        # Apply balancing
        np.random.seed(1234)  # Use same seed as official DCL for reproducibility
        
        if pos_len > neg_len:
            # Downsample real frames
            real_frames = list(np.random.choice(real_frames, neg_len, replace=False))
        elif neg_len > pos_len:
            # Downsample fake frames
            fake_frames = list(np.random.choice(fake_frames, pos_len, replace=False))
        
        # Combine and sort (official DCL sorts by img_path)
        self.frame_list = real_frames + fake_frames
        self.frame_list = sorted(self.frame_list, key=lambda x: x['frame_path'])
        
        balanced_len = len(real_frames)
        print(f'[DCL] After balance: total={balanced_len * 2} | real={balanced_len}, fake={balanced_len}')
    
    def _build_frame_to_video_mapping(self):
        """
        Build mapping from frame index to video index.
        
        IMPORTANT: This must match the exact same sampling done in _build_frame_list.
        We iterate through frame_list directly instead of re-sampling.
        """
        current_video_name = None
        current_video_idx = -1
        
        for frame_idx, frame_info in enumerate(self.frame_list):
            video_name = frame_info['video_name']
            
            # Find video index by matching video name
            if video_name != current_video_name:
                # Find this video in video_list
                for idx, video_info in enumerate(self.video_list):
                    if video_info['video_name'] == video_name:
                        current_video_idx = idx
                        current_video_name = video_name
                        break
            
            # Add video_idx to frame_info
            self.frame_list[frame_idx]['video_idx'] = current_video_idx
    
    def _build_diff_items(self) -> List[str]:
        """
        For each frame, pre-select a different frame from the same video.
        
        This implements DCL's "Frame shift" data view generation.
        """
        diff_items = []
        
        for frame_info in self.frame_list:
            video_idx = frame_info.get('video_idx', 0)
            video_info = self.video_list[video_idx]
            all_frames = video_info['frames']
            
            # Randomly select a frame (may be same or different)
            diff_frame = random.choice(all_frames)
            diff_items.append(diff_frame)
        
        return diff_items
    
    def _load_mask_dcl(self, image_path: str, label: int, binary: bool = True, 
                       flip: bool = False, mask_size: tuple = (10, 10)) -> torch.Tensor:
        """
        Load mask following DCL's official implementation.
        
        Args:
            image_path (str): Path to the image
            label (int): 0 for real, 1 for fake
            binary (bool): Whether to apply binary threshold
            flip (bool): Whether to flip mask horizontally
            mask_size (tuple): Target mask size (H, W)
            
        Returns:
            torch.Tensor: Mask tensor of shape mask_size
        """
        import cv2
        import os
        
        if label == 0:
            # Real images: all zeros mask
            mask = torch.zeros(mask_size)
        else:
            # Fake images: try to load corresponding mask
            # Extract path components
            # Expected format: .../method/c23/videos_v1/video_name/frame_xxxxx.png
            parts = image_path.replace('\\', '/').split('/')
            
            try:
                # Find method name (e.g., "Deepfakes", "Face2Face")
                method_idx = -5  # Relative to file: ...method/c23/videos_v1/video_name/frame.png
                method = parts[method_idx]
                
                video_name = parts[-2]  # video folder name
                frame_name = parts[-1]  # frame file name
                
                # Construct mask path
                # Replace "videos_v1" with "masks_v1" and keep same structure
                mask_parts = parts[:-3] + [f"{method}_masks", "images_v1", video_name, frame_name]
                mask_path = '/'.join(mask_parts)
                
                if not os.path.exists(mask_path):
                    # Mask file doesn't exist: all ones mask
                    mask = torch.ones(mask_size)
                else:
                    # Load mask
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    
                    if binary:
                        # Binary threshold at 40
                        _, mask = cv2.threshold(mask, 40, 255, 0)
                    else:
                        # Soft threshold
                        _, mask_hard = cv2.threshold(mask, 40, 1, 0)
                        mask = mask * mask_hard
                    
                    # Resize to target size
                    mask = cv2.resize(mask, mask_size)
                    
                    # Flip if needed
                    if flip:
                        mask = cv2.flip(mask, 1)
                    
                    # Convert to tensor and normalize to [0, 1]
                    mask = torch.from_numpy(mask).float() / 255.0
                    
            except Exception as e:
                print(f"Warning: Failed to load mask for {image_path}: {e}")
                # Fallback: all ones mask for fake images
                mask = torch.ones(mask_size)
        
        return mask
    
    def __len__(self) -> int:
        """Return the number of frames."""
        return len(self.frame_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        """
        Get a frame sample with DCL's paired image format.
        
        Following official DCL implementation for mask handling.
        
        Args:
            index (int): Frame index
            
        Returns:
            dict: Dictionary containing:
                - 'image': torch.Tensor of shape (2, C, H, W) - stacked [q, k]
                - 'label': int (0=real, 1=fake)
                - 'video_name': str
                - 'method': str
                - 'mask': torch.Tensor of shape (mask_size, mask_size) if has_mask=True
        """
        # Boundary check
        if index >= len(self.frame_list):
            raise IndexError(f"Index {index} out of range for frame_list (len={len(self.frame_list)})")
        
        frame_info = self.frame_list[index]
        label = frame_info['label']
        
        # 1. Load q (query) frame
        q_image = self._load_image(frame_info['frame_path'])
        
        # Random horizontal flip (only for training)
        flip = False
        if self.mode == 'train' and random.random() < 0.5:
            flip = True
            q_image = q_image.transpose(Image.FLIP_LEFT_RIGHT)
        
        # 2. Select k (key) frame
        if self.diff_items is not None and random.random() < self.diff_frame_prob:
            # Frame shift: use different frame from same video
            if index >= len(self.diff_items):
                raise IndexError(f"Index {index} out of range for diff_items (len={len(self.diff_items)})")
            k_path = self.diff_items[index]
            k_image = self._load_image(k_path)
        else:
            # Same frame (will be differentiated by random augmentation)
            k_image = q_image.copy()
        
        # 3. Apply transform (each call produces different random augmentation)
        if self.transform is not None:
            # Convert PIL to numpy
            q_np = np.array(q_image)
            k_np = np.array(k_image)
            
            # Apply transform - handle both dict and direct tensor returns
            transformed_q = self.transform(image=q_np)
            transformed_k = self.transform(image=k_np)
            
            # Extract tensor from result
            if isinstance(transformed_q, dict):
                q = transformed_q['image']
                k = transformed_k['image']
            else:
                q = transformed_q
                k = transformed_k
        else:
            # No transform - convert to tensor
            q = torch.from_numpy(np.array(q_image)).permute(2, 0, 1).float() / 255.0
            k = torch.from_numpy(np.array(k_image)).permute(2, 0, 1).float() / 255.0
        
        # 4. Apply SRM (High-frequency enhancement) - AFTER transform, BEFORE mask loading
        if self.srm_conv is not None and random.random() < self.srm_prob:
            # SRM expects (B, C, H, W), so add batch dimension
            q = q.unsqueeze(0)  # (1, C, H, W)
            srm_q = self.srm_conv(q)
            q = q + srm_q
            q = q.squeeze(0)  # (C, H, W)
            
            k = k.unsqueeze(0)
            srm_k = self.srm_conv(k)
            k = k + srm_k
            k = k.squeeze(0)
        
        # 5. Load mask AFTER transform (size = transformed image size)
        # Following official DCL: mask size matches q.shape[1:] before RandomPatch
        if self.has_mask:
            mask = self._load_mask_dcl(
                image_path=frame_info['frame_path'],
                label=label,
                binary=True,
                flip=flip,
                mask_size=(q.shape[1], q.shape[2])  # (H, W) of transformed image
            )
        
        # 6. Apply RandomPatch - ONLY to q (and mask if has_mask)
        if self.random_patch is not None:
            if self.has_mask:
                # RandomPatch shuffles both q and mask together
                # mask needs unsqueeze(0) to become (1, H, W)
                q, mask = self.random_patch(q, mask.unsqueeze(0))
                # mask becomes (1, H, W), squeeze to (H, W)
                mask = mask.squeeze(0)
                # Resize mask to final output size
                import cv2
                mask_np = mask.numpy()
                mask_np = cv2.resize(mask_np, (self.mask_size, self.mask_size))
                mask = torch.from_numpy(mask_np)
            else:
                q = self.random_patch(q)
        
        # 7. Stack into paired format: (2, C, H, W)
        image = torch.stack([q, k])
        
        # 8. Build result dict
        result = {
            'image': image,
            'label': label,
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
        
        # Add mask to result - ALWAYS add if has_mask=True (even for real images with zero mask)
        if self.has_mask:
            result['mask'] = mask
        
        return result
