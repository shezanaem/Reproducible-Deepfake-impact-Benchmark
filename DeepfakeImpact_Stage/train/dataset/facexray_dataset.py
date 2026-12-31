"""
FaceXray Dataset - Face X-ray for More General Face Forgery Detection

Implements the BI (Blended Images) data generation pipeline for training,
and standard frame-level classification for validation/testing.

Training mode (blend):
  - Uses only real frames with 81-point landmarks
  - Generates blended (fake) images on-the-fly by face swapping
  - Produces boundary masks as supervision signal (face x-ray)
  - Each __getitem__ returns a (fake, real) pair
  - Custom collate_fn combines and shuffles pairs

Val/Test mode:
  - Standard frame-level classification with real and fake frames

Reference:
@inproceedings{li2020face,
  title={Face x-ray for more general face forgery detection},
  author={Li, Lingzhi and Bao, Jianmin and Zhang, Ting and Yang, Hao and Chen, Dong
          and Wen, Fang and Guo, Baining},
  booktitle={CVPR},
  pages={5001--5010},
  year={2020}
}
"""

import random
import numpy as np
import cv2
import torch
from typing import Dict, Any, List, Tuple
from PIL import Image

import albumentations as A
from torchvision import transforms as T

from .base_dataset import BaseDataset
from .utils.face_blend import get_mask, get_boundary
from .utils.face_align import get_align_mat_new
from .utils import faceswap


class FaceXrayDataset(BaseDataset):
    """
    FaceXray dataset with BI (Blended Images) training pipeline.

    In training mode (dataset_type='blend'), only real frames with landmarks
    are used. Fake images are generated on-the-fly by blending two real faces.

    In val/test mode, standard frame-level classification is performed using
    both real and manipulated frames.
    """

    def __init__(self, config: Dict[str, Any], mode: str = 'train',
                 transform=None, sampler=None):
        super().__init__(config, mode, transform)
        self.sampler = sampler
        self.resolution = config['dataset'].get('resolution', 256)
        self.num_frames = config['dataset'].get('num_frames', 32)

        dataset_type = config['dataset'].get('dataset_type', 'frame')
        self.blend_mode = (mode == 'train' and dataset_type == 'blend')

        # Build image transforms
        mean = config.get('normalize', {}).get('mean', [0.5, 0.5, 0.5])
        std = config.get('normalize', {}).get('std', [0.5, 0.5, 0.5])
        self._to_tensor = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=mean, std=std)
        ])

        if self.blend_mode:
            self._blend_aug = A.Compose([
                A.RGBShift((-20, 20), (-20, 20), (-20, 20), p=0.3),
                A.HueSaturationValue(
                    hue_shift_limit=(-0.3, 0.3),
                    sat_shift_limit=(-0.3, 0.3),
                    val_shift_limit=(-0.3, 0.3), p=0.3),
                A.RandomBrightnessContrast(
                    brightness_limit=(-0.3, 0.3),
                    contrast_limit=(-0.3, 0.3), p=0.3),
                A.ImageCompression(quality_lower=40, quality_upper=100, p=0.5),
            ])
            self._data_aug = A.Compose([
                A.RGBShift((-20, 20), (-20, 20), (-20, 20), p=0.3),
                A.HueSaturationValue(
                    hue_shift_limit=(-0.3, 0.3),
                    sat_shift_limit=(-0.3, 0.3),
                    val_shift_limit=(-0.3, 0.3), p=1),
                A.RandomBrightnessContrast(
                    brightness_limit=(-0.1, 0.1),
                    contrast_limit=(-0.1, 0.1), p=1),
            ], p=1.0)
            self._build_blend_pool()
        else:
            self.frame_list = self._build_frame_list()

    # ------------------------------------------------------------------
    # Blend-mode helpers
    # ------------------------------------------------------------------

    def _build_blend_pool(self):
        """Build pool of real frames with landmarks for BI generation."""
        self.frame_pool: List[Dict[str, str]] = []

        for video_info in self.video_list:
            if video_info['label'] != 0:      # only real videos
                continue
            frames = video_info['frames']
            landmarks = video_info.get('landmarks', [])
            if len(landmarks) == 0:
                continue

            # Sample frames per video
            n = len(frames)
            if self.sampler is not None:
                sampled_frames = self.sampler.sample_frames(frames)
                sampled_lms = self.sampler.sample_frames(landmarks)
            else:
                if n > self.num_frames:
                    indices = np.linspace(0, n - 1, self.num_frames, dtype=int).tolist()
                else:
                    indices = list(range(n))
                sampled_frames = [frames[i] for i in indices]
                sampled_lms = [landmarks[i] for i in indices if i < len(landmarks)]

            for fp, lp in zip(sampled_frames, sampled_lms):
                self.frame_pool.append({
                    'frame_path': fp,
                    'landmark_path': lp,
                })

        random.shuffle(self.frame_pool)
        print(f"[FaceXray-BLEND] {len(self.frame_pool)} real frames with landmarks")

    def _load_rgb(self, path: str) -> np.ndarray:
        """Load an image as RGB numpy array, resized to self.resolution."""
        img = cv2.imread(path)
        if img is None:
            return np.zeros((self.resolution, self.resolution, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.resolution, self.resolution),
                         interpolation=cv2.INTER_CUBIC)
        return img.astype(np.uint8)

    def _blend_one(self, bg_info: dict, fg_info: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate a blended image from background and foreground.

        Returns:
            (blended_image, boundary_mask, bg_image)  — all numpy arrays.
        """
        # Load images & landmarks
        bg_img = self._load_rgb(bg_info['frame_path'])
        fg_img = self._load_rgb(fg_info['frame_path'])
        bg_lm = np.load(bg_info['landmark_path']).astype(np.int32)
        fg_lm = np.load(fg_info['landmark_path']).astype(np.int32)

        # Data augmentation on raw images
        bg_img = self._data_aug(image=bg_img)['image']
        fg_img = self._data_aug(image=fg_img)['image']

        # Generate masks
        fg_mask = get_mask(fg_lm, fg_img, deform=False)
        bg_mask_warped = get_mask(bg_lm, bg_img, deform=True)

        # Warp foreground face onto background
        H, W = bg_img.shape[:2]
        if random.random() < 0.5:
            # 2D affine warp
            aff = np.array(get_align_mat_new(fg_lm, bg_lm)).reshape(2, 3)
            warped_face = cv2.warpAffine(
                fg_img, aff, (W, H),
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            fg_mask_w = cv2.warpAffine(
                fg_mask, aff, (W, H),
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            fg_mask_bool = fg_mask_w > 0
        else:
            # 3D Delaunay warp
            warped_face = faceswap.warp_image_3d(
                fg_img,
                np.array(fg_lm[:48]),
                np.array(bg_lm[:48]),
                (H, W))
            fg_mask_bool = np.mean(warped_face, axis=2) > 0

        # Restrict bg mask to fg region
        bg_mask_warped[~fg_mask_bool] = 0

        # Color transfer + blend
        color_corrected = self._color_transfer(bg_img, warped_face, bg_mask_warped)
        blended = self._blend_images(color_corrected, bg_img, bg_mask_warped)

        # Boundary from mask
        boundary = get_boundary(bg_mask_warped)

        return blended, boundary, bg_img

    @staticmethod
    def _color_transfer(bg_img, warped_fg, mask):
        """Transfer colour statistics from bg to warped fg within mask."""
        mask_indices = np.where(mask != 0)
        if len(mask_indices[0]) == 0:
            return warped_fg
        masked_bg = bg_img[mask_indices[0], mask_indices[1]].astype(np.float32)
        masked_fg = warped_fg[mask_indices[0], mask_indices[1]].astype(np.float32)
        mean_bg = np.mean(masked_bg, axis=0)
        std_bg = np.std(masked_bg, axis=0) + 1e-6
        mean_fg = np.mean(masked_fg, axis=0)
        std_fg = np.std(masked_fg, axis=0) + 1e-6
        result = np.copy(warped_fg)
        transferred = (masked_fg - mean_fg) * (std_bg / std_fg) + mean_bg
        result[mask_indices[0], mask_indices[1]] = np.clip(transferred, 0, 255).astype(np.uint8)
        return result

    @staticmethod
    def _blend_images(color_corrected_fg, bg_img, bg_mask, feather_amount=0.2):
        """Alpha-feathered blending using distance transform (optimized)."""
        mask_binary = (bg_mask > 0).astype(np.uint8)
        if mask_binary.sum() == 0:
            return bg_img.copy()

        # Distance from mask boundary inward
        dist = cv2.distanceTransform(mask_binary, cv2.DIST_L2, 5)

        # Compute feathering amount based on face size
        ys, xs = np.where(mask_binary > 0)
        face_size = max(xs.max() - xs.min(), ys.max() - ys.min())
        feather = feather_amount * face_size

        # Normalize distances to weights [0, 1]
        weights = np.clip(dist / max(feather, 1e-6), 0, 1)

        # Alpha blend with 3-channel weights
        weights_3ch = weights[:, :, np.newaxis]
        blended = (weights_3ch * color_corrected_fg.astype(float)
                   + (1 - weights_3ch) * bg_img.astype(float))
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _post_proc(self, img: np.ndarray) -> torch.Tensor:
        """Apply blended-specific augmentation, convert BGR→RGB PIL, then to tensor."""
        img_aug = self._blend_aug(image=img)['image']
        img_pil = Image.fromarray(img_aug)
        return self._to_tensor(img_pil)

    # ------------------------------------------------------------------
    # Frame-level helpers (val / test)
    # ------------------------------------------------------------------

    def _build_frame_list(self) -> List[Dict]:
        """Build flat list of frames for standard classification."""
        frame_list = []
        for video_info in self.video_list:
            frames = video_info['frames']

            if self.sampler is not None:
                sampled = self.sampler.sample_frames(frames)
            else:
                if len(frames) > self.num_frames:
                    indices = np.linspace(0, len(frames) - 1,
                                          self.num_frames, dtype=int)
                    sampled = [frames[i] for i in indices]
                else:
                    sampled = frames

            for fp in sampled:
                frame_list.append({
                    'frame_path': fp,
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method'],
                })

        if self.mode == 'train':
            random.shuffle(frame_list)
        return frame_list

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        if self.blend_mode:
            return len(self.frame_pool)
        return len(self.frame_list)

    def __getitem__(self, index: int):
        if self.blend_mode:
            return self._getitem_blend(index)
        return self._getitem_frame(index)

    def _getitem_blend(self, index: int):
        """Return (fake_tuple, real_tuple) for blend training."""
        bg_info = self.frame_pool[index]

        # Pick a different frame as foreground
        fg_idx = random.randint(0, len(self.frame_pool) - 1)
        while fg_idx == index:
            fg_idx = random.randint(0, len(self.frame_pool) - 1)
        fg_info = self.frame_pool[fg_idx]

        try:
            blended, boundary, bg_img = self._blend_one(bg_info, fg_info)
        except Exception:
            # Fallback: use bg as both fg and bg (self-blend produces zero boundary)
            blended, boundary, bg_img = self._blend_one(bg_info, bg_info)

        fake_img = self._post_proc(blended)
        real_img = self._post_proc(bg_img)
        boundary_t = torch.from_numpy(boundary).unsqueeze(0).float()  # (1, H, W)

        fake_data = (fake_img, boundary_t, 1)
        real_data = (real_img, torch.zeros_like(boundary_t), 0)
        return fake_data, real_data

    def _getitem_frame(self, index: int) -> Dict[str, Any]:
        """Standard frame-level sample for val/test."""
        info = self.frame_list[index]
        image = self._load_image(info['frame_path'])

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(
                np.array(image)).permute(2, 0, 1).float() / 255.0

        return {
            'image': image,
            'label': info['label'],
            'video_name': info['video_name'],
            'method': info['method'],
        }

    # ------------------------------------------------------------------
    # Collate function (used only in blend training mode)
    # ------------------------------------------------------------------

    @staticmethod
    def collate_fn(batch):
        """
        Collate (fake, real) pairs into a shuffled data_dict.

        Each element of *batch* is ``(fake_tuple, real_tuple)`` where each
        tuple is ``(image_tensor, boundary_tensor, label_int)``.
        The collated output is a dict with keys ``image``, ``label``, ``mask``.
        """
        fake_data, real_data = zip(*batch)

        fake_images, fake_bounds, fake_labels = zip(*fake_data)
        real_images, real_bounds, real_labels = zip(*real_data)

        images = list(fake_images) + list(real_images)
        bounds = list(fake_bounds) + list(real_bounds)
        labels = list(fake_labels) + list(real_labels)

        combined = list(zip(images, bounds, labels))
        random.shuffle(combined)
        images, bounds, labels = zip(*combined)

        return {
            'image': torch.stack(images),
            'label': torch.tensor(labels, dtype=torch.long),
            'mask': torch.stack(bounds),
        }
