"""
SBI Dataset - Self-Blended Images for Deepfake Detection

This dataset implements the SBI training pipeline where:
- Training: Only real images are used, and fake samples are generated 
  on-the-fly via self-blending using facial landmarks
- Testing: Standard frame-level evaluation with both real and fake images

The self-blending pipeline, DeepFakeMask classes, and landmark extraction 
utility are all included in this file for self-containment.

Key features:
- On-the-fly 68-point facial landmark extraction using MediaPipe
- Self-blending with random hull masks (4 types)
- Dynamic blending with randomized blend ratios
- Custom collate_fn that doubles the batch (real + fake pairs)

Reference:
@inproceedings{shiohara2022detecting,
  title={Detecting deepfakes with self-blended images},
  author={Shiohara, Kaede and Yamasaki, Toshihiko},
  booktitle={CVPR},
  pages={18720--18729},
  year={2022}
}
"""

import os
import random
import numpy as np
import torch
import cv2
from copy import deepcopy
from typing import Dict, Any, List

import albumentations as alb

from .base_dataset import BaseDataset


# ============================================================================
# Landmark Extraction Utility (MediaPipe → 68-point format)
# ============================================================================

# MediaPipe Face Mesh indices that approximate dlib's 68-point landmark format
# Mapping verified against standard 68-point facial landmark convention:
#   0-16:  Jawline (17 points)
#   17-21: Right eyebrow (5 points)
#   22-26: Left eyebrow (5 points)
#   27-30: Nose bridge (4 points)
#   31-35: Lower nose (5 points)
#   36-41: Right eye (6 points)
#   42-47: Left eye (6 points)
#   48-59: Outer lip (12 points)
#   60-67: Inner lip (8 points)
MEDIAPIPE_TO_68 = [
    # Jawline (0-16)
    162, 234, 93, 132, 58, 172, 136, 150, 149,
    176, 148, 152, 377, 400, 378, 379, 365,
    # Right eyebrow (17-21)
    70, 63, 105, 66, 107,
    # Left eyebrow (22-26)
    336, 296, 334, 293, 300,
    # Nose bridge (27-30)
    168, 6, 197, 195,
    # Lower nose (31-35)
    5, 4, 1, 275, 440,
    # Right eye (36-41)
    33, 160, 158, 133, 153, 144,
    # Left eye (42-47)
    362, 385, 387, 263, 373, 380,
    # Outer lip (48-59)
    61, 39, 37, 0, 267, 269, 291, 321, 314, 17, 84, 181,
    # Inner lip (60-67)
    78, 82, 13, 312, 308, 317, 14, 87,
]


class LandmarkExtractor:
    """
    Extract 68-point facial landmarks using MediaPipe Face Mesh.
    
    MediaPipe's 468-point Face Mesh landmarks are mapped to the 
    standard 68-point format used by dlib, which is required by 
    SBI's DeepFakeMask hull generation.
    """
    
    def __init__(self):
        import mediapipe as mp
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3
        )
    
    def extract(self, image: np.ndarray) -> np.ndarray:
        """
        Extract 68-point landmarks from a face image.
        
        Args:
            image: BGR or RGB image as numpy array (H, W, 3)
            
        Returns:
            landmarks: (68, 2) np.ndarray of (x, y) coordinates,
                       or None if no face detected
        """
        H, W = image.shape[:2]
        
        # MediaPipe expects RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = image
        
        results = self.face_mesh.process(rgb_image)
        
        if not results.multi_face_landmarks:
            return None
        
        face_landmarks = results.multi_face_landmarks[0]
        
        # Map 468 landmarks to 68-point format
        landmarks_68 = np.zeros((68, 2), dtype=np.float32)
        for i, mp_idx in enumerate(MEDIAPIPE_TO_68):
            lm = face_landmarks.landmark[mp_idx]
            landmarks_68[i] = [lm.x * W, lm.y * H]
        
        return landmarks_68.astype(np.int32)
    
    def __del__(self):
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()


# ============================================================================
# DeepFakeMask - Face Hull Mask Generation
# ============================================================================
# Original source: /training/dataset/library/DeepFakeMask.py
# Authors: algohunt (Microsoft Research & Peking University)

class Mask:
    """Parent class for masks."""
    def __init__(self, landmarks, face, channels=4):
        self.landmarks = landmarks
        self.face = face
        self.channels = channels
        mask = self.build_mask()
        self.mask = self.merge_mask(mask)

    def build_mask(self):
        raise NotImplementedError

    def merge_mask(self, mask):
        assert self.channels in (1, 3, 4)
        assert mask.shape[2] == 1 and mask.ndim == 3
        if self.channels == 3:
            retval = np.tile(mask, 3)
        elif self.channels == 4:
            retval = np.concatenate((self.face, mask), -1)
        else:
            retval = mask
        return retval


class dfl_full(Mask):
    """DFL facial mask."""
    def build_mask(self):
        mask = np.zeros(self.face.shape[0:2] + (1,), dtype=np.float32)
        nose_ridge = (self.landmarks[27:31], self.landmarks[33:34])
        jaw = (self.landmarks[0:17],
               self.landmarks[48:68],
               self.landmarks[0:1],
               self.landmarks[8:9],
               self.landmarks[16:17])
        eyes = (self.landmarks[17:27],
                self.landmarks[0:1],
                self.landmarks[27:28],
                self.landmarks[16:17],
                self.landmarks[33:34])
        parts = [jaw, nose_ridge, eyes]
        for item in parts:
            merged = np.concatenate(item)
            cv2.fillConvexPoly(mask, cv2.convexHull(merged), 255.)
        return mask


class components(Mask):
    """Component model mask."""
    def build_mask(self):
        mask = np.zeros(self.face.shape[0:2] + (1,), dtype=np.float32)
        r_jaw = (self.landmarks[0:9], self.landmarks[17:18])
        l_jaw = (self.landmarks[8:17], self.landmarks[26:27])
        r_cheek = (self.landmarks[17:20], self.landmarks[8:9])
        l_cheek = (self.landmarks[24:27], self.landmarks[8:9])
        nose_ridge = (self.landmarks[19:25], self.landmarks[8:9],)
        r_eye = (self.landmarks[17:22],
                 self.landmarks[27:28],
                 self.landmarks[31:36],
                 self.landmarks[8:9])
        l_eye = (self.landmarks[22:27],
                 self.landmarks[27:28],
                 self.landmarks[31:36],
                 self.landmarks[8:9])
        nose = (self.landmarks[27:31], self.landmarks[31:36])
        parts = [r_jaw, l_jaw, r_cheek, l_cheek, nose_ridge, r_eye, l_eye, nose]
        for item in parts:
            merged = np.concatenate(item)
            cv2.fillConvexPoly(mask, cv2.convexHull(merged), 255.)
        return mask


class extended(Mask):
    """Extended mask."""
    def build_mask(self):
        mask = np.zeros(self.face.shape[0:2] + (1,), dtype=np.float32)
        landmarks = self.landmarks.copy()
        ml_pnt = (landmarks[36] + landmarks[0]) // 2
        mr_pnt = (landmarks[16] + landmarks[45]) // 2
        ql_pnt = (landmarks[36] + ml_pnt) // 2
        qr_pnt = (landmarks[45] + mr_pnt) // 2
        bot_l = np.array((ql_pnt, landmarks[36], landmarks[37], landmarks[38], landmarks[39]))
        bot_r = np.array((landmarks[42], landmarks[43], landmarks[44], landmarks[45], qr_pnt))
        top_l = landmarks[17:22]
        top_r = landmarks[22:27]
        landmarks[17:22] = top_l + ((top_l - bot_l) // 2)
        landmarks[22:27] = top_r + ((top_r - bot_r) // 2)
        r_jaw = (landmarks[0:9], landmarks[17:18])
        l_jaw = (landmarks[8:17], landmarks[26:27])
        r_cheek = (landmarks[17:20], landmarks[8:9])
        l_cheek = (landmarks[24:27], landmarks[8:9])
        nose_ridge = (landmarks[19:25], landmarks[8:9],)
        r_eye = (landmarks[17:22], landmarks[27:28], landmarks[31:36], landmarks[8:9])
        l_eye = (landmarks[22:27], landmarks[27:28], landmarks[31:36], landmarks[8:9])
        nose = (landmarks[27:31], landmarks[31:36])
        parts = [r_jaw, l_jaw, r_cheek, l_cheek, nose_ridge, r_eye, l_eye, nose]
        for item in parts:
            merged = np.concatenate(item)
            cv2.fillConvexPoly(mask, cv2.convexHull(merged), 255.)
        return mask


class facehull(Mask):
    """Basic face hull mask."""
    def build_mask(self):
        mask = np.zeros(self.face.shape[0:2] + (1,), dtype=np.float32)
        hull = cv2.convexHull(
            np.array(self.landmarks).reshape((-1, 2)))
        cv2.fillConvexPoly(mask, hull, 255.0, lineType=cv2.LINE_AA)
        return mask


# ============================================================================
# SBI Helper Functions
# ============================================================================
# Original source: /training/dataset/sbi_api.py
# Authors: Kaede Shiohara (The University of Tokyo)

def random_get_hull(landmark, img, hull_type):
    """Generate random face hull mask from landmarks."""
    if hull_type == 0:
        mask = dfl_full(landmarks=landmark.astype('int32'), face=img, channels=3).mask
        return mask / 255
    elif hull_type == 1:
        mask = extended(landmarks=landmark.astype('int32'), face=img, channels=3).mask
        return mask / 255
    elif hull_type == 2:
        mask = components(landmarks=landmark.astype('int32'), face=img, channels=3).mask
        return mask / 255
    elif hull_type == 3:
        mask = facehull(landmarks=landmark.astype('int32'), face=img, channels=3).mask
        return mask / 255


def get_blend_mask(mask):
    """Generate blurred blend mask with random parameters."""
    H, W = mask.shape
    size_h = np.random.randint(192, 257)
    size_w = np.random.randint(192, 257)
    mask = cv2.resize(mask, (size_w, size_h))
    kernel_1 = random.randrange(5, 26, 2)
    kernel_1 = (kernel_1, kernel_1)
    kernel_2 = random.randrange(5, 26, 2)
    kernel_2 = (kernel_2, kernel_2)

    mask_blured = cv2.GaussianBlur(mask, kernel_1, 0)
    mask_blured = mask_blured / (mask_blured.max())
    mask_blured[mask_blured < 1] = 0

    mask_blured = cv2.GaussianBlur(mask_blured, kernel_2, np.random.randint(5, 46))
    mask_blured = mask_blured / (mask_blured.max())
    mask_blured = cv2.resize(mask_blured, (W, H))
    return mask_blured.reshape((mask_blured.shape + (1,)))


def dynamic_blend(source, target, mask):
    """Blend source into target using dynamic blend ratio."""
    mask_blured = get_blend_mask(mask)
    blend_list = [0.25, 0.5, 0.75, 1, 1, 1]
    blend_ratio = blend_list[np.random.randint(len(blend_list))]
    mask_blured *= blend_ratio
    img_blended = (mask_blured * source + (1 - mask_blured) * target)
    return img_blended, mask_blured


class RandomDownScale(alb.core.transforms_interface.ImageOnlyTransform):
    """Random downscale augmentation for source transform."""
    def apply(self, img, **params):
        return self.randomdownscale(img)

    def randomdownscale(self, img):
        H, W, C = img.shape
        ratio_list = [2, 4]
        r = ratio_list[np.random.randint(len(ratio_list))]
        img_ds = cv2.resize(img, (int(W / r), int(H / r)), interpolation=cv2.INTER_NEAREST)
        img_ds = cv2.resize(img_ds, (W, H), interpolation=cv2.INTER_LINEAR)
        return img_ds


# ============================================================================
# SBI API - Self-Blending Image Generation
# ============================================================================

class SBI_API:
    """
    Self-Blended Image generation API.
    
    Generates fake images by blending a real face image with a transformed 
    version of itself using facial hull masks.
    
    Pipeline:
    1. Generate face hull mask from landmarks (4 random types)
    2. Apply source transforms (color/downscale augmentation)
    3. Random affine + elastic transform on source and mask
    4. Dynamic blend with randomized ratio
    5. Apply final transforms to both fake and real images
    """
    
    def __init__(self, phase='train', image_size=256):
        assert phase == 'train', \
            f"SBI_API only supports train phase, but got {phase}"
        self.image_size = (image_size, image_size)
        self.phase = phase
        self.transforms = self.get_transforms()
        self.source_transforms = self.get_source_transforms()

    def __call__(self, img, landmark=None):
        """
        Generate self-blended fake and corresponding real image.
        
        Args:
            img: Input real image (numpy array, uint8, BGR/RGB)
            landmark: 68-point facial landmarks (68, 2) np.ndarray
            
        Returns:
            (fake_image, real_image) or (None, None) if generation fails
        """
        try:
            assert landmark is not None, \
                "landmark of the facial image should not be None."
            img_r, img_f, mask_f = self.self_blending(
                img.copy(), landmark.copy())
            if self.phase == 'train':
                transformed = self.transforms(
                    image=img_f.astype('uint8'),
                    image1=img_r.astype('uint8'))
                img_f = transformed['image']
                img_r = transformed['image1']
            return img_f, img_r
        except Exception as e:
            return None, None

    def get_source_transforms(self):
        """Source-level color and downscale augmentations."""
        return alb.Compose([
            alb.Compose([
                alb.RGBShift((-20, 20), (-20, 20), (-20, 20), p=0.3),
                alb.HueSaturationValue(
                    hue_shift_limit=(-0.3, 0.3),
                    sat_shift_limit=(-0.3, 0.3),
                    val_shift_limit=(-0.3, 0.3), p=1),
                alb.RandomBrightnessContrast(
                    brightness_limit=(-0.1, 0.1),
                    contrast_limit=(-0.1, 0.1), p=1),
            ], p=1),
            alb.OneOf([
                RandomDownScale(p=1),
                alb.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1),
            ], p=1),
        ], p=1.)

    def get_transforms(self):
        """Final augmentation applied to both fake and real images."""
        return alb.Compose([
            alb.RGBShift((-20, 20), (-20, 20), (-20, 20), p=0.3),
            alb.HueSaturationValue(
                hue_shift_limit=(-0.3, 0.3),
                sat_shift_limit=(-0.3, 0.3),
                val_shift_limit=(-0.3, 0.3), p=0.3),
            alb.RandomBrightnessContrast(
                brightness_limit=(-0.3, 0.3),
                contrast_limit=(-0.3, 0.3), p=0.3),
            alb.ImageCompression(
                quality_lower=40, quality_upper=100, p=0.5),
        ],
            additional_targets={'image1': 'image'},
            p=1.)

    def randaffine(self, img, mask):
        """Apply random affine and elastic transforms."""
        f = alb.Affine(
            translate_percent={'x': (-0.03, 0.03), 'y': (-0.015, 0.015)},
            scale=[0.95, 1 / 0.95],
            fit_output=False,
            p=1)
        g = alb.ElasticTransform(
            alpha=50,
            sigma=7,
            alpha_affine=0,
            p=1)
        transformed = f(image=img, mask=mask)
        img = transformed['image']
        mask = transformed['mask']
        transformed = g(image=img, mask=mask)
        mask = transformed['mask']
        return img, mask

    def self_blending(self, img, landmark):
        """
        Core self-blending algorithm.
        
        1. Generate hull mask from landmarks
        2. Apply source transforms to create visual difference
        3. Random affine + elastic on source and mask
        4. Dynamic blend source into target
        """
        H, W = len(img), len(img[0])
        if np.random.rand() < 0.25:
            landmark = landmark[:68]
        hull_type = random.choice([0, 1, 2, 3])
        mask = random_get_hull(landmark, img, hull_type)[:, :, 0]

        source = img.copy()
        if np.random.rand() < 0.5:
            source = self.source_transforms(
                image=source.astype(np.uint8))['image']
        else:
            img = self.source_transforms(
                image=img.astype(np.uint8))['image']

        source, mask = self.randaffine(source, mask)

        img_blended, mask = dynamic_blend(source, img, mask)
        img_blended = img_blended.astype(np.uint8)
        img = img.astype(np.uint8)

        return img, img_blended, mask


# ============================================================================
# SBI Dataset
# ============================================================================

class SBIDataset(BaseDataset):
    """
    Dataset for SBI (Self-Blended Images) deepfake detection.
    
    Training mode:
    - Only uses real images from the dataset
    - Generates fake samples on-the-fly via self-blending
    - Returns paired (real, fake) samples via custom collate_fn
    - Actual batch size is doubled (B real + B fake = 2B)
    
    Validation/Test mode:
    - Standard frame-level evaluation with both real and fake images
    - Each frame is an independent sample (like EfficientNetDataset)
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train',
                 transform=None, sampler=None):
        """
        Initialize SBI dataset.
        
        Args:
            config: Configuration dictionary
            mode: 'train', 'val', or 'test'
            transform: Transform for images (Resize + Normalize + ToTensor)
            sampler: Frame sampler for video frame selection
        """
        super().__init__(config, mode, transform)
        self.sampler = sampler
        self.num_frames = config['dataset'].get('num_frames', 32)
        self.resolution = config['dataset'].get('resolution', 256)
        
        if mode == 'train':
            # Training: only use real images, generate fake via self-blending
            self._build_real_frame_list()
            # Initialize SBI API for self-blending generation
            self.sbi_api = SBI_API(phase='train', image_size=self.resolution)
            # Initialize landmark extractor
            self.landmark_extractor = LandmarkExtractor()
            print(f"[SBI-TRAIN] {len(self.real_frame_list)} real frames "
                  f"for self-blending")
        else:
            # Val/Test: standard frame-level evaluation
            self._build_eval_frame_list()
            print(f"[SBI-{mode.upper()}] {len(self.frame_list)} frames "
                  f"from {len(self.video_list)} videos")
    
    def _build_real_frame_list(self):
        """Build list of real image frames for training."""
        self.real_frame_list = []
        for video_info in self.video_list:
            if video_info['label'] != 0:
                continue  # Only use real images
            
            frames = video_info['frames']
            # Sample frames from each video
            if self.sampler is not None:
                sampled_frames = self.sampler.sample_frames(frames)
            else:
                if len(frames) > self.num_frames:
                    indices = np.linspace(
                        0, len(frames) - 1, self.num_frames, dtype=int)
                    sampled_frames = [frames[i] for i in indices]
                else:
                    sampled_frames = frames
            
            for frame_path in sampled_frames:
                self.real_frame_list.append({
                    'frame_path': frame_path,
                    'label': 0,
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                })
        
        random.shuffle(self.real_frame_list)
    
    def _build_eval_frame_list(self):
        """Build list of all frames for val/test evaluation."""
        self.frame_list = []
        for video_info in self.video_list:
            frames = video_info['frames']
            if self.sampler is not None:
                sampled_frames = self.sampler.sample_frames(frames)
            else:
                if len(frames) > self.num_frames:
                    indices = np.linspace(
                        0, len(frames) - 1, self.num_frames, dtype=int)
                    sampled_frames = [frames[i] for i in indices]
                else:
                    sampled_frames = frames
            
            for frame_path in sampled_frames:
                self.frame_list.append({
                    'frame_path': frame_path,
                    'label': video_info['label'],
                    'video_name': video_info['video_name'],
                    'method': video_info['method']
                })
    
    def __len__(self) -> int:
        if self.mode == 'train':
            return len(self.real_frame_list)
        else:
            return len(self.frame_list)
    
    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self.mode == 'train':
            return self._getitem_train(index)
        else:
            return self._getitem_eval(index)
    
    def _getitem_train(self, index: int) -> Dict[str, Any]:
        """
        Get a training sample with self-blending.
        
        Returns a dict with 'fake' and 'real' keys, each containing
        (image_tensor, label) tuples. The collate_fn will combine them.
        """
        frame_info = self.real_frame_list[index]
        
        # Load real image
        image = self._load_image(frame_info['frame_path'])
        image = np.array(image)  # PIL → numpy (RGB)
        # Convert RGB to BGR for OpenCV operations in SBI_API
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Extract 68-point landmarks from the image
        landmark = self.landmark_extractor.extract(image_bgr)
        
        if landmark is not None:
            # Generate self-blended fake image
            fake_image, real_image = self.sbi_api(image_bgr, landmark)
        else:
            fake_image, real_image = None, None
        
        if fake_image is None:
            # Self-blending failed: use original as both, mark fake as real
            fake_image_rgb = image.copy()
            real_image_rgb = image.copy()
            fake_label = 0
        else:
            # Convert back to RGB for transform
            fake_image_rgb = cv2.cvtColor(
                fake_image.astype(np.uint8), cv2.COLOR_BGR2RGB)
            real_image_rgb = cv2.cvtColor(
                real_image.astype(np.uint8), cv2.COLOR_BGR2RGB)
            fake_label = 1
        
        # Apply transform (resize + normalize + to_tensor)
        if self.transform is not None:
            fake_tensor = self.transform(fake_image_rgb)
            real_tensor = self.transform(real_image_rgb)
        else:
            fake_tensor = torch.from_numpy(
                fake_image_rgb).permute(2, 0, 1).float() / 255.0
            real_tensor = torch.from_numpy(
                real_image_rgb).permute(2, 0, 1).float() / 255.0
        
        return {
            "fake": (fake_tensor, fake_label),
            "real": (real_tensor, 0),
            "video_name": frame_info['video_name'],
            "method": frame_info['method']
        }
    
    def _getitem_eval(self, index: int) -> Dict[str, Any]:
        """Get a standard evaluation sample (single frame)."""
        frame_info = self.frame_list[index]
        
        image = self._load_image(frame_info['frame_path'])
        
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(
                np.array(image)).permute(2, 0, 1).float() / 255.0
        
        return {
            'image': image,
            'label': frame_info['label'],
            'video_name': frame_info['video_name'],
            'method': frame_info['method']
        }
    
    @staticmethod
    def collate_fn(batch):
        """
        Custom collate function for SBI training.
        
        Combines the paired (real, fake) samples from each item in the 
        batch. Actual batch size is doubled: B real + B fake = 2B.
        
        Args:
            batch: List of dicts from __getitem__, each containing
                   'fake' and 'real' tuples
                   
        Returns:
            data_dict with 'image', 'label', 'video_name', 'method' keys
        """
        # Check if this is train mode (has 'fake' key) or eval mode
        if 'fake' in batch[0]:
            # Training mode: combine real and fake pairs
            fake_images, fake_labels = zip(
                *[data["fake"] for data in batch])
            real_images, real_labels = zip(
                *[data["real"] for data in batch])
            video_names = [data["video_name"] for data in batch]
            methods = [data["method"] for data in batch]
            
            fake_images = torch.stack(fake_images, dim=0)
            fake_labels = torch.LongTensor(fake_labels)
            real_images = torch.stack(real_images, dim=0)
            real_labels = torch.LongTensor(real_labels)
            
            # Concatenate real and fake
            images = torch.cat([real_images, fake_images], dim=0)
            labels = torch.cat([real_labels, fake_labels], dim=0)
            
            # Double the video_names and methods to match
            all_video_names = video_names + video_names
            all_methods = methods + methods
            
            data_dict = {
                'image': images,
                'label': labels,
                'video_name': all_video_names,
                'method': all_methods,
            }
            return data_dict
        else:
            # Eval mode: standard collation
            images = torch.stack([data['image'] for data in batch])
            labels = torch.LongTensor([data['label'] for data in batch])
            video_names = [data['video_name'] for data in batch]
            methods = [data['method'] for data in batch]
            
            return {
                'image': images,
                'label': labels,
                'video_name': video_names,
                'method': methods,
            }
