"""
TALL Dataset - Video-level Dataset for TALL Deepfake Detection

For the TALL method that processes multiple frames as a thumbnail grid.
Returns a clip of frames from each video for Swin Transformer processing.

Key features:
- Returns multiple frames (clip_size frames, must be perfect square) from each video
- Frames are stacked as (T*C, H, W) format
- clip_size should be a perfect square (e.g., 4, 9, 16)
- Compatible with TALL's thumbnail layout architecture
"""

import numpy as np
import torch
from typing import Dict, Any

from .base_dataset import BaseDataset


class TALLDataset(BaseDataset):
    """
    Dataset for TALL video-level deepfake detection.

    Returns multiple frames from each video as a temporal clip.
    The frames are arranged in (T*C, H, W) format where:
    - T is the number of frames (clip_size, must be perfect square)
    - C is the number of channels (3 for RGB)
    - H, W are the spatial dimensions
    """

    def __init__(self, config: Dict[str, Any], mode: str = 'train',
                 transform=None, sampler=None):
        super().__init__(config, mode, transform)
        self.sampler = sampler
        self.clip_size = config['dataset'].get('clip_size', 4)
        self.resolution = config['dataset'].get('resolution', 224)

        assert int(self.clip_size ** 0.5) ** 2 == self.clip_size, \
            f'clip_size must be a perfect square, got {self.clip_size}'

        print(f"[TALL-{mode.upper()}] {len(self.video_list)} videos, "
              f"{self.clip_size} frames/clip, "
              f"{self.resolution}x{self.resolution}")

    def __len__(self) -> int:
        return len(self.video_list)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        video_info = self.video_list[index]
        frame_paths = video_info['frames']

        # Sample frames
        if self.sampler is not None:
            frame_paths = self.sampler.sample_frames(frame_paths)
        else:
            frame_paths = self._uniform_sample_frames(frame_paths)

        # Load images
        images = [self._load_image(path) for path in frame_paths]

        # Apply transform to each frame
        if self.transform is not None:
            images = self.transform(images)
        else:
            images = [torch.from_numpy(np.array(img)).permute(2, 0, 1).float()
                      / 255.0 for img in images]

        # Stack frames: (T, C, H, W) -> (T*C, H, W)
        images = torch.stack(images)  # (T, C, H, W)
        T, C, H, W = images.shape
        images = images.view(T * C, H, W)  # (T*C, H, W)

        return {
            'image': images,
            'label': video_info['label'],
            'video_name': video_info['video_name'],
            'method': video_info['method']
        }

    def _uniform_sample_frames(self, frame_paths: list) -> list:
        total_frames = len(frame_paths)

        if total_frames >= self.clip_size:
            indices = np.linspace(
                0, total_frames - 1, self.clip_size, dtype=int)
            selected_paths = [frame_paths[i] for i in indices]
        else:
            selected_paths = frame_paths.copy()
            while len(selected_paths) < self.clip_size:
                selected_paths.append(frame_paths[-1])

        return selected_paths
