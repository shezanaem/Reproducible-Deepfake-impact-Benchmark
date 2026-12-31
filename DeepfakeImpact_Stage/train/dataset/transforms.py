"""
Data Transforms for Gen_Deepfake Benchmark.

Provides image augmentation and preprocessing transforms with support for:
1. Common data augmentation (hardcoded pipeline, controlled by boolean flag)
2. Method-specific data augmentation (flexible composition based on config parameters)
"""

import cv2
import random
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
import torchvision.transforms as transforms
from PIL import Image
import torch

try:
    import albumentations as alb
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False
    print("Warning: albumentations not installed. Some augmentations may not be available.")


class CommonTransform:
    """
    Common transform for deepfake detection (unified for both frame and video level).
    
    Applies standard augmentation suitable for most methods.
    Frame-level methods: each frame gets independent augmentation
    Video-level methods: all frames get the same augmentation for temporal consistency
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train', level: str = 'video'):
        """
        Initialize transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
            level (str): 'frame' or 'video' (determines if augmentation is synchronized)
        """
        self.config = config
        self.mode = mode
        self.level = level
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Build transform
        self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build transform with simple common augmentation."""
        if self.mode == 'train' and ALBUMENTATIONS_AVAILABLE:
            # Simple common augmentation (not too extreme)
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.HorizontalFlip(p=0.5),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        elif self.mode == 'train':
            # Fallback to torchvision
            return transforms.Compose([
                transforms.Resize((self.resolution, self.resolution)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std)
            ])
        else:
            # Test mode: no augmentation
            if ALBUMENTATIONS_AVAILABLE:
                return alb.Compose([
                    alb.Resize(self.resolution, self.resolution),
                    alb.Normalize(mean=self.mean, std=self.std),
                    ToTensorV2()
                ])
            else:
                return transforms.Compose([
                    transforms.Resize((self.resolution, self.resolution)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=self.mean, std=self.std)
                ])
    
    def __call__(self, image):
        """
        Apply transform to image(s).
        
        For video clips (list of images), all frames share the same random
        augmentation seed so that temporal consistency is preserved (same as
        augmentation_seed mechanism).
        
        Args:
            image (list or single image): PIL Images or numpy arrays
            
        Returns:
            list or single tensor: Transformed tensors
        """
        if isinstance(image, list):
            # Video clip: synchronize augmentation across frames
            aug_seed = random.randint(0, 2**32 - 1)
            if ALBUMENTATIONS_AVAILABLE:
                transformed = []
                for img in image:
                    if isinstance(img, Image.Image):
                        img = np.array(img)
                    # Use same seed so every frame gets identical augmentation
                    random.seed(aug_seed)
                    np.random.seed(aug_seed % (2**31))
                    result = self.transform(image=img)
                    transformed.append(result['image'])
                return transformed
            else:
                transformed = []
                for img in image:
                    random.seed(aug_seed)
                    np.random.seed(aug_seed % (2**31))
                    transformed.append(self.transform(img))
                return transformed
        else:
            # Single image
            if ALBUMENTATIONS_AVAILABLE:
                if isinstance(image, Image.Image):
                    image = np.array(image)
                result = self.transform(image=image)
                return result['image']
            else:
                return self.transform(image)


def get_transforms(config: Dict[str, Any], mode: str = 'train', level: str = 'video', method: str = None):
    """
    Factory function to get transforms based on config and level.
    
    Two types of augmentation:
    1. Common augmentation: Simple standard pipeline (CommonTransform)
    2. Method-specific augmentation: Custom transform class for each method (DCLTransform, STILTransform, UCFTransform, etc.)
    
    Args:
        config (dict): Configuration dictionary
        mode (str): 'train' or 'test'
        level (str): 'frame' or 'video' (not used for method-specific transforms)
        method (str): Method name (e.g., 'dcl', 'stil', 'ucf')
        
    Returns:
        Transform object
    """
    # Get augmentation configuration
    data_aug_config = config.get('data_augmentation', {})
    use_method_specific = data_aug_config.get('use_method_specific', False)
    
    # Use method-specific transform if requested
    if use_method_specific and method:
        if method.lower() == 'dcl':
            return DCLTransform(config, mode)
        elif method.lower() == 'stil':
            return STILTransform(config, mode)
        elif method.lower() == 'ucf':
            return UCFTransform(config, mode)
        elif method.lower() == 'core':
            return CoreTransform(config, mode)
        elif method.lower() == 'ffd':
            return FFDTransform(config, mode)
        elif method.lower() == 'i3d':
            return I3DTransform(config, mode)
        elif method.lower() == 'timetransformer':
            return TimeSformerTransform(config, mode)
        elif method.lower() == 'capsule':
            return CapsuleTransform(config, mode)
        elif method.lower() == 'facexray':
            return FaceXrayTransform(config, mode)
        elif method.lower() == 'ftcn':
            return I3DTransform(config, mode)
        elif method.lower() == 'tall':
            return I3DTransform(config, mode)
        elif method.lower() == 'xceptionnet':
            return XceptionNetTransform(config, mode)
        elif method.lower() == 'efficientnet':
            return EfficientNetTransform(config, mode)
        elif method.lower() == 'cnn_aug':
            return CNNAugTransform(config, mode)
        elif method.lower() == 'recce':
            return RecceTransform(config, mode)
        elif method.lower() == 'rfm':
            # RFM uses the same data-level augmentation pipeline as XceptionNet
            # (same Xception backbone, same  augmentation)
            # The RFM-specific FAM-based masking is handled in the adapter's forward()
            return XceptionNetTransform(config, mode)
        elif method.lower() == 'sia':
            # SIA uses the same data augmentation pipeline as EfficientNet
            # (same EfficientNet-B4 backbone, same  augmentation)
            return EfficientNetTransform(config, mode)
        elif method.lower() == 'd3':
            return D3Transform(config, mode)
        elif method.lower() == 'mintime':
            return MINTIMETransform(config, mode)
    
    # Use common augmentation (default)
    return CommonTransform(config, mode, level)


class DCLTransform:
    """
    Transform for DCL method (preserves original paper's augmentation pipeline).
    
    Uses albumentations with DCL's specific augmentations:
    - Rotation (±30°)
    - Coarse Dropout (cutout)
    - Random Resized Crop
    - Horizontal Flip
    - ToGray
    - Gaussian Noise
    - Color Jitter (one of: brightness/contrast, FancyPCA, HSV)
    - Gaussian Blur
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize DCL transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)  # Use 256 to match preprocessing
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Build transform
        if not ALBUMENTATIONS_AVAILABLE:
            print("Warning: DCL requires albumentations. Falling back to basic transforms.")
            self.transform = self._build_basic_transform()
        else:
            self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build DCL's original augmentation pipeline using albumentations."""
        def _build_coarse_dropout():
            # Compatible with both albumentations 1.x and 2.x APIs.
            try:
                return alb.CoarseDropout(
                    num_holes_range=(1, 1),
                    hole_height_range=(25, 25),
                    hole_width_range=(25, 25),
                    p=0.1,
                )
            except TypeError:
                return alb.CoarseDropout(
                    max_holes=1,
                    max_height=25,
                    max_width=25,
                    p=0.1,
                )

        def _build_random_resized_crop():
            # Compatible with both albumentations 1.x and 2.x APIs.
            try:
                return alb.RandomResizedCrop((self.resolution, self.resolution), scale=(0.5, 1.0), p=0.5)
            except TypeError:
                return alb.RandomResizedCrop(self.resolution, self.resolution, scale=(0.5, 1.0), p=0.5)

        if self.mode == 'train':
            # DCL's original augmentation pipeline
            return alb.Compose([
                alb.Rotate(limit=30, p=1.0),
                _build_coarse_dropout(),
                _build_random_resized_crop(),
                alb.Resize(self.resolution, self.resolution),
                alb.HorizontalFlip(p=0.5),
                alb.ToGray(p=0.1),
                alb.GaussNoise(p=0.1),
                alb.OneOf([
                    alb.RandomBrightnessContrast(),
                    alb.FancyPCA(),
                    alb.HueSaturationValue(),
                ], p=0.7),
                alb.GaussianBlur(blur_limit=3, p=0.05),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Test mode: only resize and normalize
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        transform_list = []
        
        transform_list.append(transforms.Resize((self.resolution, self.resolution)))
        
        if self.mode == 'train':
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
            transform_list.append(transforms.RandomRotation(30))
        
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
        
        return transforms.Compose(transform_list)
    
    def __call__(self, image):
        """
        Apply transform to image.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            Transformed tensor
        """
        if ALBUMENTATIONS_AVAILABLE:
            # Convert PIL to numpy if needed
            if isinstance(image, Image.Image):
                image = np.array(image)
            
            # Apply albumentations transform
            transformed = self.transform(image=image)
            return transformed['image']
        else:
            # Use torchvision transforms
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            return self.transform(image)


class STILTransform:
    """
    Transform for STIL method (preserves original paper's augmentation pipeline).
    
    STIL uses a very simple augmentation:
    - HorizontalFlip (p=0.5, only in training)
    - Resize
    - Normalize
    
    Reference: baselines/STIL/common/data/base_transform.py
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize STIL transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.485, 0.456, 0.406])
        self.std = norm_config.get('std', [0.229, 0.224, 0.225])
        
        # Build transform
        if not ALBUMENTATIONS_AVAILABLE:
            print("Warning: STIL prefers albumentations. Using torchvision as fallback.")
            self.transform = self._build_basic_transform()
        else:
            self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build STIL's original augmentation pipeline using albumentations."""
        if self.mode == 'train':
            # STIL's original augmentation: only HorizontalFlip
            return alb.Compose([
                alb.HorizontalFlip(p=0.5),
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Test mode: no augmentation
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        transform_list = [
            transforms.Resize((self.resolution, self.resolution))
        ]
        
        if self.mode == 'train':
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
        
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
        
        return transforms.Compose(transform_list)
    
    def __call__(self, images):
        """
        Apply transform to images.
        
        Args:
            images (list or single image): PIL Images or numpy arrays
            
        Returns:
            list or single tensor: Transformed tensors
        """
        if isinstance(images, list):
            # Apply to list of images (video frames)
            if ALBUMENTATIONS_AVAILABLE:
                transformed = []
                for img in images:
                    if isinstance(img, Image.Image):
                        img = np.array(img)
                    result = self.transform(image=img)
                    transformed.append(result['image'])
                return transformed
            else:
                return [self.transform(img) for img in images]
        else:
            # Single image
            if ALBUMENTATIONS_AVAILABLE:
                if isinstance(images, Image.Image):
                    images = np.array(images)
                result = self.transform(image=images)
                return result['image']
            else:
                return self.transform(images)


class CoreTransform:
    """
    Transform for Core method (Consistent Representation Learning).
    
    Core uses a configurable data augmentation pipeline based on config parameters.
    Default augmentation includes:
    - HorizontalFlip
    - Rotation
    - Gaussian Blur
    - Brightness/Contrast adjustment
    - JPEG Compression (quality simulation)
    
    Reference: /training/config/detector/core.yaml
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize Core transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params (Core uses 0.5 normalization)
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Get data augmentation params from config
        self.data_aug = config.get('data_augmentation', {})
        
        # Build transform
        if not ALBUMENTATIONS_AVAILABLE:
            print("Warning: Core prefers albumentations. Using torchvision as fallback.")
            self.transform = self._build_basic_transform()
        else:
            self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build Core's augmentation pipeline using albumentations."""
        if self.mode == 'train':
            # Get augmentation parameters from config
            flip_prob = self.data_aug.get('flip_prob', 0.5)
            rotate_prob = self.data_aug.get('rotate_prob', 0.5)
            rotate_limit = self.data_aug.get('rotate_limit', [-10, 10])
            blur_prob = self.data_aug.get('blur_prob', 0.5)
            blur_limit = self.data_aug.get('blur_limit', [3, 7])
            brightness_prob = self.data_aug.get('brightness_prob', 0.5)
            brightness_limit = self.data_aug.get('brightness_limit', [-0.1, 0.1])
            contrast_limit = self.data_aug.get('contrast_limit', [-0.1, 0.1])
            quality_lower = self.data_aug.get('quality_lower', 40)
            quality_upper = self.data_aug.get('quality_upper', 100)
            
            # Build augmentation pipeline
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.HorizontalFlip(p=flip_prob),
                alb.Rotate(limit=rotate_limit, p=rotate_prob, border_mode=0),
                alb.GaussianBlur(blur_limit=blur_limit, p=blur_prob),
                alb.RandomBrightnessContrast(
                    brightness_limit=brightness_limit,
                    contrast_limit=contrast_limit,
                    p=brightness_prob
                ),
                alb.ImageCompression(quality_lower=quality_lower, quality_upper=quality_upper, p=0.5),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Test mode: no augmentation
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        transform_list = [
            transforms.Resize((self.resolution, self.resolution))
        ]
        
        if self.mode == 'train':
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
        
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
        
        return transforms.Compose(transform_list)
    
    def __call__(self, image):
        """
        Apply transform to image.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            Transformed tensor
        """
        if ALBUMENTATIONS_AVAILABLE:
            if isinstance(image, Image.Image):
                image = np.array(image)
            result = self.transform(image=image)
            return result['image']
        else:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            return self.transform(image)


class PairedImageTransform:
    """
    Transform for methods that require multiple views of the same image.
    
    Used for contrastive learning methods like DCL.
    Creates multiple independently augmented views of the same image.
    """
    
    def __init__(self, base_transform, num_views=2):
        """
        Initialize paired image transform.
        
        Args:
            base_transform: Base transform to apply
            num_views (int): Number of views to generate (default: 2 for contrastive learning)
        """
        self.base_transform = base_transform
        self.num_views = num_views
    
    def __call__(self, image):
        """
        Apply transform to create multiple views.
        
        Args:
            image: Input image
            
        Returns:
            Stacked tensor of shape (num_views, C, H, W) or single tensor if num_views=1
        """
        views = []
        for _ in range(self.num_views):
            # Each view gets independently augmented
            views.append(self.base_transform(image))
        
        if self.num_views == 1:
            return views[0]
        return torch.stack(views)  # (num_views, C, H, W)


class FFDTransform:
    """
    Transform for FFD method (Face Forensics Detector).
    
    FFD uses a comprehensive data augmentation pipeline from reference implementation:
    - HorizontalFlip
    - Rotation
    - Gaussian Blur
    - Brightness/Contrast adjustment
    - Isotropic Resize
    - Image Compression
    
    Reference: /training/config/detector/ffd.yaml
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize FFD transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params (FFD uses 0.5 normalization)
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Get data augmentation params from config
        self.data_aug = config.get('data_augmentation', {})
        
        # Build transform
        if not ALBUMENTATIONS_AVAILABLE:
            print("Warning: FFD prefers albumentations. Using torchvision as fallback.")
            self.transform = self._build_basic_transform()
        else:
            self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build FFD's augmentation pipeline using albumentations."""
        if self.mode == 'train':
            # Get augmentation parameters from config
            flip_prob = self.data_aug.get('flip_prob', 0.5)
            rotate_prob = self.data_aug.get('rotate_prob', 0.5)
            rotate_limit = self.data_aug.get('rotate_limit', [-10, 10])
            blur_prob = self.data_aug.get('blur_prob', 0.5)
            blur_limit = self.data_aug.get('blur_limit', [3, 7])
            brightness_prob = self.data_aug.get('brightness_prob', 0.5)
            brightness_limit = self.data_aug.get('brightness_limit', [-0.1, 0.1])
            contrast_limit = self.data_aug.get('contrast_limit', [-0.1, 0.1])
            quality_lower = self.data_aug.get('quality_lower', 40)
            quality_upper = self.data_aug.get('quality_upper', 100)
            
            # Build augmentation pipeline (following  abstract_dataset.py)
            return alb.Compose([
                alb.HorizontalFlip(p=flip_prob),
                alb.Rotate(limit=rotate_limit, p=rotate_prob, border_mode=0),
                alb.GaussianBlur(blur_limit=blur_limit, p=blur_prob),
                alb.Resize(self.resolution, self.resolution),
                alb.OneOf([
                    alb.RandomBrightnessContrast(
                        brightness_limit=brightness_limit,
                        contrast_limit=contrast_limit
                    ),
                    alb.FancyPCA(),
                    alb.HueSaturationValue()
                ], p=brightness_prob),
                alb.ImageCompression(quality_lower=quality_lower, quality_upper=quality_upper, p=0.5),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Test mode: no augmentation
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        transform_list = [
            transforms.Resize((self.resolution, self.resolution))
        ]
        
        if self.mode == 'train':
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
            transform_list.append(transforms.RandomRotation(10))
        
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
        
        return transforms.Compose(transform_list)
    
    def __call__(self, image):
        """
        Apply transform to image.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            Transformed tensor
        """
        if ALBUMENTATIONS_AVAILABLE:
            if isinstance(image, Image.Image):
                image = np.array(image)
            result = self.transform(image=image)
            return result['image']
        else:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            return self.transform(image)


class UCFTransform:
    """
    Transform for UCF method.
    
    UCF uses standard data augmentation from reference implementation.
    Supports both method-specific augmentation and common augmentation.
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize UCF transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Check if using method-specific augmentation
        aug_config = config.get('data_augmentation', {})
        self.use_method_specific = aug_config.get('use_method_specific', True)
        
        # Build transform
        self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build transform pipeline."""
        if not ALBUMENTATIONS_AVAILABLE:
            return self._build_basic_transform()
        
        if self.mode == 'train':
            if self.use_method_specific:
                # UCF-specific augmentation
                return alb.Compose([
                    alb.Resize(self.resolution, self.resolution),
                    alb.HorizontalFlip(p=0.5),
                    alb.Rotate(limit=10, p=0.5),
                    alb.OneOf([
                        alb.Blur(blur_limit=3, p=1.0),
                        alb.GaussianBlur(blur_limit=3, p=1.0),
                    ], p=0.5),
                    alb.OneOf([
                        alb.RandomBrightnessContrast(
                            brightness_limit=0.1,
                            contrast_limit=0.1,
                            p=1.0
                        ),
                        alb.HueSaturationValue(
                            hue_shift_limit=10,
                            sat_shift_limit=10,
                            val_shift_limit=10,
                            p=1.0
                        ),
                    ], p=0.5),
                    alb.ImageCompression(quality_lower=40, quality_upper=100, p=0.5),
                    alb.Normalize(mean=self.mean, std=self.std),
                    ToTensorV2()
                ])
            else:
                # Common augmentation
                return alb.Compose([
                    alb.Resize(self.resolution, self.resolution),
                    alb.HorizontalFlip(p=0.5),
                    alb.Normalize(mean=self.mean, std=self.std),
                    ToTensorV2()
                ])
        else:
            # Test mode: no augmentation
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform when albumentations not available."""
        transform_list = [
            transforms.Resize((self.resolution, self.resolution)),
        ]
        
        if self.mode == 'train':
            transform_list.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
            ])
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
        
        return transforms.Compose(transform_list)
    
    def __call__(self, image):
        """
        Apply transform to image(s).
        
        For UCF: supports both single image and list of images (for paired training).
        
        Args:
            image: Single image or list of images
            
        Returns:
            Transformed tensor or list of tensors
        """
        if isinstance(image, list):
            # List of images (for paired training)
            transformed = []
            for img in image:
                if ALBUMENTATIONS_AVAILABLE:
                    if isinstance(img, Image.Image):
                        img = np.array(img)
                    result = self.transform(image=img)
                    transformed.append(result['image'])
                else:
                    if isinstance(img, np.ndarray):
                        img = Image.fromarray(img)
                    transformed.append(self.transform(img))
            return transformed
        else:
            # Single image
            if ALBUMENTATIONS_AVAILABLE:
                if isinstance(image, Image.Image):
                    image = np.array(image)
                result = self.transform(image=image)
                return result['image']
            else:
                if isinstance(image, np.ndarray):
                    image = Image.fromarray(image)
                return self.transform(image)


class I3DTransform:
    """
    Transform for I3D method (Inflated 3D ConvNet).
    
    I3D uses a video-level augmentation pipeline suitable for 3D CNNs:
    - Scale jittering (training only)
    - Random crop (training only)
    - Horizontal flip (training only)
    - Resize to crop_size
    - Normalize with specific mean/std
    
    All frames in a video clip receive the same augmentation to maintain
    temporal consistency.
    
    Reference: SlowFast codebase and  i3d_detector.py
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize I3D transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        
        # I3D typically uses 224x224 input
        self.crop_size = config['dataset'].get('crop_size', 224)
        self.resolution = config['dataset'].get('resolution', 224)
        
        # Get jitter scales for training augmentation
        data_aug_config = config.get('data_augmentation', {})
        self.train_jitter_scales = data_aug_config.get('train_jitter_scales', [256, 320])
        self.random_flip = data_aug_config.get('random_flip', True)
        
        # I3D uses different normalization (0.45, 0.225)
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.45, 0.45, 0.45])
        self.std = norm_config.get('std', [0.225, 0.225, 0.225])
        
        # Build transform
        if not ALBUMENTATIONS_AVAILABLE:
            print("Warning: I3D prefers albumentations. Using torchvision as fallback.")
            self.transform = self._build_basic_transform()
        else:
            self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build I3D's augmentation pipeline using albumentations."""
        if self.mode == 'train':
            # I3D training augmentation
            # Scale jittering + random crop + horizontal flip
            min_scale = min(self.train_jitter_scales)
            max_scale = max(self.train_jitter_scales)
            
            return alb.Compose([
                # Scale jittering: resize to random size between min and max scale
                alb.SmallestMaxSize(max_size=max_scale, p=1.0),
                # Random crop
                alb.RandomCrop(height=self.crop_size, width=self.crop_size, p=1.0),
                # Horizontal flip
                alb.HorizontalFlip(p=0.5) if self.random_flip else alb.NoOp(),
                # Normalize
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Test mode: center crop, no augmentation
            return alb.Compose([
                alb.SmallestMaxSize(max_size=self.resolution, p=1.0),
                alb.CenterCrop(height=self.crop_size, width=self.crop_size, p=1.0),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform when albumentations not available."""
        if self.mode == 'train':
            transform_list = [
                transforms.Resize(max(self.train_jitter_scales)),
                transforms.RandomCrop(self.crop_size),
            ]
            if self.random_flip:
                transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
        else:
            transform_list = [
                transforms.Resize(self.resolution),
                transforms.CenterCrop(self.crop_size),
            ]
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
        
        return transforms.Compose(transform_list)
    
    def __call__(self, images):
        """
        Apply transform to video frames.
        
        For temporal consistency, all frames in a clip should receive
        the same augmentation parameters.
        
        Args:
            images (list or single image): List of PIL Images or numpy arrays
            
        Returns:
            list or single tensor: Transformed tensors
        """
        if isinstance(images, list):
            # Apply same augmentation to all frames for temporal consistency
            if ALBUMENTATIONS_AVAILABLE:
                # For training, we need to apply same random transform to all frames
                # Get the same replay for all images
                if self.mode == 'train' and len(images) > 0:
                    # Use ReplayCompose for consistent augmentation across frames
                    transformed = []
                    
                    # Process first image to get random parameters
                    first_img = images[0]
                    if isinstance(first_img, Image.Image):
                        first_img = np.array(first_img)
                    
                    # Apply transform to all images with same random seed
                    seed = random.randint(0, 2**32 - 1)
                    for img in images:
                        if isinstance(img, Image.Image):
                            img = np.array(img)
                        random.seed(seed)
                        np.random.seed(seed)
                        result = self.transform(image=img)
                        transformed.append(result['image'])
                    
                    return transformed
                else:
                    # Test mode: same deterministic transform
                    transformed = []
                    for img in images:
                        if isinstance(img, Image.Image):
                            img = np.array(img)
                        result = self.transform(image=img)
                        transformed.append(result['image'])
                    return transformed
            else:
                # Torchvision fallback
                if self.mode == 'train':
                    # Set seed for consistent augmentation
                    seed = random.randint(0, 2**32 - 1)
                    transformed = []
                    for img in images:
                        if isinstance(img, np.ndarray):
                            img = Image.fromarray(img)
                        random.seed(seed)
                        torch.manual_seed(seed)
                        transformed.append(self.transform(img))
                    return transformed
                else:
                    return [self.transform(img if isinstance(img, Image.Image) else Image.fromarray(img)) 
                            for img in images]
        else:
            # Single image
            if ALBUMENTATIONS_AVAILABLE:
                if isinstance(images, Image.Image):
                    images = np.array(images)
                result = self.transform(image=images)
                return result['image']
            else:
                if isinstance(images, np.ndarray):
                    images = Image.fromarray(images)
                return self.transform(images)


class TimeSformerTransform:
    """Transform for TimeSformer with synchronized augmentation across frames."""

    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 224)

        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])

        self.data_aug = config.get('data_augmentation', {})

        if not ALBUMENTATIONS_AVAILABLE:
            print("Warning: TimeSformer prefers albumentations. Using torchvision as fallback.")
            self.transform = self._build_basic_transform()
        else:
            self.transform = self._build_transform()

    def _build_transform(self):
        if self.mode == 'train':
            flip_prob = self.data_aug.get('flip_prob', 0.5)
            rotate_prob = self.data_aug.get('rotate_prob', 0.5)
            rotate_limit = self.data_aug.get('rotate_limit', [-10, 10])
            blur_prob = self.data_aug.get('blur_prob', 0.5)
            blur_limit = self.data_aug.get('blur_limit', [3, 7])
            brightness_prob = self.data_aug.get('brightness_prob', 0.5)
            brightness_limit = self.data_aug.get('brightness_limit', [-0.1, 0.1])
            contrast_limit = self.data_aug.get('contrast_limit', [-0.1, 0.1])
            quality_lower = self.data_aug.get('quality_lower', 40)
            quality_upper = self.data_aug.get('quality_upper', 100)

            return alb.Compose([
                alb.HorizontalFlip(p=flip_prob),
                alb.Rotate(limit=rotate_limit, p=rotate_prob, border_mode=0),
                alb.GaussianBlur(blur_limit=blur_limit, p=blur_prob),
                alb.Resize(self.resolution, self.resolution),
                alb.OneOf([
                    alb.RandomBrightnessContrast(
                        brightness_limit=brightness_limit,
                        contrast_limit=contrast_limit,
                    ),
                    alb.FancyPCA(),
                    alb.HueSaturationValue(),
                ], p=brightness_prob),
                alb.ImageCompression(quality_lower=quality_lower, quality_upper=quality_upper, p=0.5),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2(),
            ])

        return alb.Compose([
            alb.Resize(self.resolution, self.resolution),
            alb.Normalize(mean=self.mean, std=self.std),
            ToTensorV2(),
        ])

    def _build_basic_transform(self):
        transform_list = [transforms.Resize((self.resolution, self.resolution))]
        if self.mode == 'train':
            transform_list.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
            ])
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])
        return transforms.Compose(transform_list)

    def __call__(self, images):
        if isinstance(images, list):
            seed = random.randint(0, 2**32 - 1)
            transformed = []
            for img in images:
                if isinstance(img, Image.Image):
                    img = np.array(img)

                if ALBUMENTATIONS_AVAILABLE:
                    random.seed(seed)
                    np.random.seed(seed % (2**31))
                    result = self.transform(image=img)
                    transformed.append(result['image'])
                else:
                    if isinstance(img, np.ndarray):
                        img = Image.fromarray(img)
                    random.seed(seed)
                    np.random.seed(seed % (2**31))
                    transformed.append(self.transform(img))
            return transformed

        if ALBUMENTATIONS_AVAILABLE:
            if isinstance(images, Image.Image):
                images = np.array(images)
            result = self.transform(image=images)
            return result['image']

        if isinstance(images, np.ndarray):
            images = Image.fromarray(images)
        return self.transform(images)


class CapsuleTransform:
    """
    Transform for Capsule Network method (preserves original paper's augmentation pipeline).
    
    Capsule Network uses data augmentation similar to other deepfake detection methods:
    - HorizontalFlip
    - Rotation
    - Blur
    - Brightness/Contrast adjustment
    - JPEG compression
    
    Reference:  capsule_net.yaml configuration
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize Capsule transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Get augmentation params from config
        data_aug_config = config.get('data_augmentation', {})
        self.flip_prob = data_aug_config.get('flip_prob', 0.5)
        self.rotate_prob = data_aug_config.get('rotate_prob', 0.5)
        self.rotate_limit = data_aug_config.get('rotate_limit', [-10, 10])
        self.blur_prob = data_aug_config.get('blur_prob', 0.5)
        self.blur_limit = data_aug_config.get('blur_limit', [3, 7])
        self.brightness_prob = data_aug_config.get('brightness_prob', 0.5)
        self.brightness_limit = data_aug_config.get('brightness_limit', [-0.1, 0.1])
        self.contrast_limit = data_aug_config.get('contrast_limit', [-0.1, 0.1])
        self.quality_lower = data_aug_config.get('quality_lower', 40)
        self.quality_upper = data_aug_config.get('quality_upper', 100)
        
        # Build transform
        if not ALBUMENTATIONS_AVAILABLE:
            print("Warning: Capsule prefers albumentations. Using torchvision as fallback.")
            self.transform = self._build_basic_transform()
        else:
            self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build Capsule's augmentation pipeline using albumentations."""
        if self.mode == 'train':
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.HorizontalFlip(p=self.flip_prob),
                alb.Rotate(limit=self.rotate_limit, p=self.rotate_prob),
                alb.GaussianBlur(blur_limit=self.blur_limit, p=self.blur_prob),
                alb.RandomBrightnessContrast(
                    brightness_limit=self.brightness_limit,
                    contrast_limit=self.contrast_limit,
                    p=self.brightness_prob
                ),
                alb.ImageCompression(
                    quality_lower=self.quality_lower,
                    quality_upper=self.quality_upper,
                    p=0.5
                ),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Test mode: only resize and normalize
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        transform_list = [
            transforms.Resize((self.resolution, self.resolution))
        ]
        
        if self.mode == 'train':
            transform_list.append(transforms.RandomHorizontalFlip(p=self.flip_prob))
            transform_list.append(transforms.RandomRotation(degrees=max(abs(self.rotate_limit[0]), abs(self.rotate_limit[1]))))
        
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
        
        return transforms.Compose(transform_list)
    
    def __call__(self, image):
        """
        Apply transform to image.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            Transformed tensor
        """
        if ALBUMENTATIONS_AVAILABLE:
            # Convert PIL to numpy if needed
            if isinstance(image, Image.Image):
                image = np.array(image)
            
            # Apply albumentations transform
            transformed = self.transform(image=image)
            return transformed['image']
        else:
            # Use torchvision transforms
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            return self.transform(image)


class FaceXrayTransform:
    """
    Transform for Face X-ray method.
    
    Augmentation pipeline follows the original FFBlendDataset :
    - RGBShift, HueSaturationValue, RandomBrightnessContrast (color jitter)
    - RandomDownScale + Sharpen (quality perturbation)
    - ImageCompression (JPEG artifacts)
    
    Reference: /training/dataset/ff_blend.py
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        if not ALBUMENTATIONS_AVAILABLE:
            print("Warning: FaceXray prefers albumentations. Using torchvision as fallback.")
            self.transform = self._build_basic_transform()
        else:
            self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build FaceXray augmentation pipeline using albumentations."""
        if self.mode == 'train':
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.RGBShift(
                    r_shift_limit=(-20, 20),
                    g_shift_limit=(-20, 20),
                    b_shift_limit=(-20, 20),
                    p=0.3
                ),
                alb.HueSaturationValue(
                    hue_shift_limit=(-0.3, 0.3),
                    sat_shift_limit=(-0.3, 0.3),
                    val_shift_limit=(-0.3, 0.3),
                    p=1.0
                ),
                alb.RandomBrightnessContrast(
                    brightness_limit=(-0.1, 0.1),
                    contrast_limit=(-0.1, 0.1),
                    p=1.0
                ),
                alb.OneOf([
                    alb.Downscale(
                        scale_min=0.25,
                        scale_max=0.5,
                        p=1.0
                    ),
                    alb.Sharpen(
                        alpha=(0.2, 0.5),
                        lightness=(0.5, 1.0),
                        p=1.0
                    ),
                ], p=1.0),
                alb.ImageCompression(
                    quality_lower=40,
                    quality_upper=100,
                    p=0.5
                ),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        transform_list = [
            transforms.Resize((self.resolution, self.resolution))
        ]
        if self.mode == 'train':
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
            transform_list.append(transforms.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.3, hue=0.3
            ))
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
        return transforms.Compose(transform_list)
    
    def __call__(self, image):
        """Apply transform to image."""
        if ALBUMENTATIONS_AVAILABLE:
            if isinstance(image, Image.Image):
                image = np.array(image)
            transformed = self.transform(image=image)
            return transformed['image']
        else:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            return self.transform(image)


# ============================================================================
# IsotropicResize
# ============================================================================

def isotropically_resize_image(img, size, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC):
    """Resize image isotropically (maintaining aspect ratio) to fit within max_side."""
    h, w = img.shape[:2]
    if max(w, h) == size:
        return img
    if w > h:
        scale = size / w
        h = h * scale
        w = size
    else:
        scale = size / h
        w = w * scale
        h = size
    interpolation = interpolation_up if scale > 1 else interpolation_down
    resized = cv2.resize(img, (int(w), int(h)), interpolation=interpolation)
    return resized


if ALBUMENTATIONS_AVAILABLE:
    from albumentations.core.transforms_interface import DualTransform

    class IsotropicResize(DualTransform):
        """Isotropic resize transform (from reference implementation)."""
        def __init__(self, max_side, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC,
                     always_apply=False, p=1):
            super().__init__(always_apply, p)
            self.max_side = max_side
            self.interpolation_down = interpolation_down
            self.interpolation_up = interpolation_up

        def apply(self, img, interpolation_down=cv2.INTER_AREA, interpolation_up=cv2.INTER_CUBIC, **params):
            return isotropically_resize_image(img, size=self.max_side,
                                              interpolation_down=interpolation_down,
                                              interpolation_up=interpolation_up)

        def apply_to_mask(self, img, **params):
            return self.apply(img, interpolation_down=cv2.INTER_NEAREST, interpolation_up=cv2.INTER_NEAREST, **params)

        def get_transform_init_args_names(self):
            return ("max_side", "interpolation_down", "interpolation_up")


class XceptionNetTransform:
    """
    Transform for XceptionNet method (preserves original  augmentation pipeline).
    
    Training augmentation pipeline:
    1. HorizontalFlip (p=0.5)
    2. Rotate (p=0.0, disabled by default)
    3. GaussianBlur (p=0.5, blur_limit=[3,7])
    4. IsotropicResize (max_side=resolution, 3 interpolation variants, p=1)
    5. OneOf: RandomBrightnessContrast / FancyPCA / HueSaturationValue (p=0.5)
    6. ImageCompression (p=0.5, quality 40-100)
    7. Normalize (mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    8. ToTensor
    
    Test pipeline: Resize + Normalize + ToTensor (no augmentation)
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize XceptionNet transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Get augmentation params
        data_aug = config.get('data_augmentation', {})
        self.flip_prob = data_aug.get('flip_prob', 0.5)
        self.rotate_prob = data_aug.get('rotate_prob', 0.0)
        self.rotate_limit = data_aug.get('rotate_limit', [-10, 10])
        self.blur_prob = data_aug.get('blur_prob', 0.5)
        self.blur_limit = data_aug.get('blur_limit', [3, 7])
        self.brightness_limit = data_aug.get('brightness_limit', [-0.1, 0.1])
        self.contrast_limit = data_aug.get('contrast_limit', [-0.1, 0.1])
        self.quality_lower = data_aug.get('quality_lower', 40)
        self.quality_upper = data_aug.get('quality_upper', 100)
        
        # Build transform
        if ALBUMENTATIONS_AVAILABLE:
            self.transform = self._build_alb_transform()
        else:
            self.transform = self._build_basic_transform()
    
    def _build_alb_transform(self):
        """Build albumentations transform matching  XceptionNet pipeline."""
        if self.mode == 'train':
            return alb.Compose([
                alb.HorizontalFlip(p=self.flip_prob),
                alb.Rotate(limit=self.rotate_limit, p=self.rotate_prob),
                alb.GaussianBlur(blur_limit=self.blur_limit, p=self.blur_prob),
                alb.OneOf([
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_CUBIC),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_LINEAR),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_LINEAR,
                                    interpolation_up=cv2.INTER_LINEAR),
                ], p=1),
                alb.PadIfNeeded(min_height=self.resolution, min_width=self.resolution,
                                border_mode=cv2.BORDER_CONSTANT, value=0),
                alb.CenterCrop(height=self.resolution, width=self.resolution),
                alb.OneOf([
                    alb.RandomBrightnessContrast(
                        brightness_limit=self.brightness_limit,
                        contrast_limit=self.contrast_limit),
                    alb.FancyPCA(),
                    alb.HueSaturationValue()
                ], p=0.5),
                alb.ImageCompression(
                    quality_lower=self.quality_lower,
                    quality_upper=self.quality_upper,
                    p=0.5),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Test mode: only resize and normalize
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        transform_list = [
            transforms.Resize((self.resolution, self.resolution))
        ]
        if self.mode == 'train':
            transform_list.append(transforms.RandomHorizontalFlip(p=self.flip_prob))
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
        return transforms.Compose(transform_list)
    
    def __call__(self, image):
        """
        Apply transform to image.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            torch.Tensor: Transformed image (C, H, W)
        """
        if ALBUMENTATIONS_AVAILABLE:
            if isinstance(image, Image.Image):
                image = np.array(image)
            transformed = self.transform(image=image)
            return transformed['image']
        else:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            return self.transform(image)


class RecceTransform:
    """
    Transform for RECCE method (preserves original paper's augmentation pipeline).
    
    Original RECCE  has use_data_augmentation=false by default,
    meaning only Resize + Normalize is applied (no augmentation).
    This transform preserves that behavior as the method-specific transform.
    
    Pipeline:
    - Resize to resolution
    - Normalize with mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
    - ToTensor
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize RECCE transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Build transform
        if ALBUMENTATIONS_AVAILABLE:
            self.transform = self._build_alb_transform()
        else:
            self.transform = self._build_basic_transform()
    
    def _build_alb_transform(self):
        """Build albumentations transform matching original RECCE pipeline (no augmentation)."""
        return alb.Compose([
            alb.Resize(self.resolution, self.resolution),
            alb.Normalize(mean=self.mean, std=self.std),
            ToTensorV2()
        ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        return transforms.Compose([
            transforms.Resize((self.resolution, self.resolution)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])
    
    def __call__(self, image):
        """
        Apply transform to image.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            torch.Tensor: Transformed image (C, H, W)
        """
        if ALBUMENTATIONS_AVAILABLE:
            if isinstance(image, Image.Image):
                image = np.array(image)
            transformed = self.transform(image=image)
            return transformed['image']
        else:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            return self.transform(image)


class CNNAugTransform:
    """
    Transform for CNN-Aug (ResNet34) method (preserves original  augmentation pipeline).
    
    Training augmentation pipeline (from reference implementation resnet34 config):
    1. HorizontalFlip (p=0.5)
    2. Rotate (p=0.5, limit=[-10, 10])
    3. GaussianBlur (p=0.5, blur_limit=[3,7])
    4. IsotropicResize (max_side=resolution, 3 interpolation variants, p=1)
    5. OneOf: RandomBrightnessContrast / FancyPCA / HueSaturationValue (p=0.5)
    6. ImageCompression (p=0.5, quality 40-100)
    7. Normalize (mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    8. ToTensor
    
    Test pipeline: Resize + Normalize + ToTensor (no augmentation)
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize CNN-Aug transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Get augmentation params
        data_aug = config.get('data_augmentation', {})
        self.flip_prob = data_aug.get('flip_prob', 0.5)
        self.rotate_prob = data_aug.get('rotate_prob', 0.5)
        self.rotate_limit = data_aug.get('rotate_limit', [-10, 10])
        self.blur_prob = data_aug.get('blur_prob', 0.5)
        self.blur_limit = data_aug.get('blur_limit', [3, 7])
        self.brightness_limit = data_aug.get('brightness_limit', [-0.1, 0.1])
        self.contrast_limit = data_aug.get('contrast_limit', [-0.1, 0.1])
        self.quality_lower = data_aug.get('quality_lower', 40)
        self.quality_upper = data_aug.get('quality_upper', 100)
        
        # Build transform
        if ALBUMENTATIONS_AVAILABLE:
            self.transform = self._build_alb_transform()
        else:
            self.transform = self._build_basic_transform()
    
    def _build_alb_transform(self):
        """Build albumentations transform matching  ResNet34 pipeline."""
        if self.mode == 'train':
            return alb.Compose([
                alb.HorizontalFlip(p=self.flip_prob),
                alb.Rotate(limit=self.rotate_limit, p=self.rotate_prob),
                alb.GaussianBlur(blur_limit=self.blur_limit, p=self.blur_prob),
                alb.OneOf([
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_CUBIC),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_LINEAR),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_LINEAR,
                                    interpolation_up=cv2.INTER_LINEAR),
                ], p=1),
                alb.PadIfNeeded(min_height=self.resolution, min_width=self.resolution,
                                border_mode=cv2.BORDER_CONSTANT, value=0),
                alb.CenterCrop(height=self.resolution, width=self.resolution),
                alb.OneOf([
                    alb.RandomBrightnessContrast(
                        brightness_limit=self.brightness_limit,
                        contrast_limit=self.contrast_limit),
                    alb.FancyPCA(),
                    alb.HueSaturationValue()
                ], p=0.5),
                alb.ImageCompression(
                    quality_lower=self.quality_lower,
                    quality_upper=self.quality_upper,
                    p=0.5),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Test mode: only resize and normalize
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        transform_list = [
            transforms.Resize((self.resolution, self.resolution))
        ]
        if self.mode == 'train':
            transform_list.append(transforms.RandomHorizontalFlip(p=self.flip_prob))
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
        return transforms.Compose(transform_list)
    
    def __call__(self, image):
        """
        Apply transform to image.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            torch.Tensor: Transformed image (C, H, W)
        """
        if ALBUMENTATIONS_AVAILABLE:
            if isinstance(image, Image.Image):
                image = np.array(image)
            transformed = self.transform(image=image)
            return transformed['image']
        else:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            return self.transform(image)


class EfficientNetTransform:
    """
    Transform for EfficientNet method (preserves original  augmentation pipeline).
    
    Training augmentation pipeline (from reference implementation efficientnetb4 config):
    1. HorizontalFlip (p=0.5)
    2. Rotate (p=0.5, limit=[-10, 10])
    3. GaussianBlur (p=0.5, blur_limit=[3,7])
    4. IsotropicResize (max_side=resolution, 3 interpolation variants, p=1)
    5. OneOf: RandomBrightnessContrast / FancyPCA / HueSaturationValue (p=0.5)
    6. ImageCompression (p=0.5, quality 40-100)
    7. Normalize (mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    8. ToTensor
    
    Test pipeline: Resize + Normalize + ToTensor (no augmentation)
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        """
        Initialize EfficientNet transform.
        
        Args:
            config (dict): Configuration dictionary
            mode (str): 'train' or 'test'
        """
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 256)
        
        # Get normalization params
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.5, 0.5, 0.5])
        self.std = norm_config.get('std', [0.5, 0.5, 0.5])
        
        # Get augmentation params
        data_aug = config.get('data_augmentation', {})
        self.flip_prob = data_aug.get('flip_prob', 0.5)
        self.rotate_prob = data_aug.get('rotate_prob', 0.5)
        self.rotate_limit = data_aug.get('rotate_limit', [-10, 10])
        self.blur_prob = data_aug.get('blur_prob', 0.5)
        self.blur_limit = data_aug.get('blur_limit', [3, 7])
        self.brightness_limit = data_aug.get('brightness_limit', [-0.1, 0.1])
        self.contrast_limit = data_aug.get('contrast_limit', [-0.1, 0.1])
        self.quality_lower = data_aug.get('quality_lower', 40)
        self.quality_upper = data_aug.get('quality_upper', 100)
        
        # Build transform
        if ALBUMENTATIONS_AVAILABLE:
            self.transform = self._build_alb_transform()
        else:
            self.transform = self._build_basic_transform()
    
    def _build_alb_transform(self):
        """Build albumentations transform matching  EfficientNet pipeline."""
        if self.mode == 'train':
            return alb.Compose([
                alb.HorizontalFlip(p=self.flip_prob),
                alb.Rotate(limit=self.rotate_limit, p=self.rotate_prob),
                alb.GaussianBlur(blur_limit=self.blur_limit, p=self.blur_prob),
                alb.OneOf([
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_CUBIC),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_LINEAR),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_LINEAR,
                                    interpolation_up=cv2.INTER_LINEAR),
                ], p=1),
                alb.PadIfNeeded(min_height=self.resolution, min_width=self.resolution,
                                border_mode=cv2.BORDER_CONSTANT, value=0),
                alb.CenterCrop(height=self.resolution, width=self.resolution),
                alb.OneOf([
                    alb.RandomBrightnessContrast(
                        brightness_limit=self.brightness_limit,
                        contrast_limit=self.contrast_limit),
                    alb.FancyPCA(),
                    alb.HueSaturationValue()
                ], p=0.5),
                alb.ImageCompression(
                    quality_lower=self.quality_lower,
                    quality_upper=self.quality_upper,
                    p=0.5),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
        else:
            # Test mode: only resize and normalize
            return alb.Compose([
                alb.Resize(self.resolution, self.resolution),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ])
    
    def _build_basic_transform(self):
        """Build basic transform as fallback when albumentations is not available."""
        transform_list = [
            transforms.Resize((self.resolution, self.resolution))
        ]
        if self.mode == 'train':
            transform_list.append(transforms.RandomHorizontalFlip(p=self.flip_prob))
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=self.mean, std=self.std))
        return transforms.Compose(transform_list)
    
    def __call__(self, image):
        """
        Apply transform to image.
        
        Args:
            image: PIL Image or numpy array
            
        Returns:
            torch.Tensor: Transformed image (C, H, W)
        """
        if ALBUMENTATIONS_AVAILABLE:
            if isinstance(image, Image.Image):
                image = np.array(image)
            transformed = self.transform(image=image)
            return transformed['image']
        else:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            return self.transform(image)

# ============================================================================
# D3 Transform (CLIP normalization + blur/JPEG augmentation)
# ============================================================================

def _d3_gaussian_blur(img, sigma):
    """Apply Gaussian blur (from D3 original code)."""
    from scipy.ndimage.filters import gaussian_filter
    gaussian_filter(img[:, :, 0], output=img[:, :, 0], sigma=sigma)
    gaussian_filter(img[:, :, 1], output=img[:, :, 1], sigma=sigma)
    gaussian_filter(img[:, :, 2], output=img[:, :, 2], sigma=sigma)


def _d3_jpeg_compress(img, quality, method='pil'):
    """Apply JPEG compression (from D3 original code)."""
    from io import BytesIO
    if method == 'cv2':
        img_cv2 = img[:, :, ::-1]
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        result, encimg = cv2.imencode('.jpg', img_cv2, encode_param)
        decimg = cv2.imdecode(encimg, 1)
        return decimg[:, :, ::-1]
    else:  # pil
        out = BytesIO()
        pil_img = Image.fromarray(img)
        pil_img.save(out, format='jpeg', quality=quality)
        pil_img = Image.open(out)
        result = np.array(pil_img)
        out.close()
        return result


class D3Transform:
    """
    Transform for D3 method (Discrepancy Deepfake Detector).
    
    Applies D3's original augmentation:
    - Gaussian blur (sigma 0-3, p=0.5)
    - JPEG compression (quality 30-100, p=0.5)
    - Resize to 224x224
    - CLIP normalization
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 224)
        
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.48145466, 0.4578275, 0.40821073])
        self.std = norm_config.get('std', [0.26862954, 0.26130258, 0.27577711])
        
        data_aug = config.get('data_augmentation', {})
        self.blur_prob = data_aug.get('blur_prob', 0.5)
        self.blur_sig = data_aug.get('blur_sig', [0.0, 3.0])
        self.jpg_prob = data_aug.get('jpg_prob', 0.5)
        self.jpg_method = data_aug.get('jpg_method', ['cv2', 'pil'])
        self.jpg_qual = data_aug.get('jpg_qual', [30, 100])
        
        # Final normalize + resize transform
        self.final_transform = transforms.Compose([
            transforms.Resize((self.resolution, self.resolution)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std),
        ])
    
    def __call__(self, image):
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        if self.mode == 'train':
            # Gaussian blur
            if random.random() < self.blur_prob:
                sig_range = self.blur_sig
                sig = random.random() * (sig_range[1] - sig_range[0]) + sig_range[0]
                _d3_gaussian_blur(image, sig)
            
            # JPEG compression
            if random.random() < self.jpg_prob:
                method = random.choice(self.jpg_method)
                qual_range = self.jpg_qual
                qual = random.randint(int(qual_range[0]), int(qual_range[1]))
                image = _d3_jpeg_compress(image, qual, method)
        
        image = Image.fromarray(image)
        return self.final_transform(image)


# ============================================================================
# MINTIME Transform (video-level augmentation with temporal consistency)
# ============================================================================

class MINTIMETransform:
    """
    Transform for MINTIME method (SizeInvariantTimeSformer).
    
    Applies MINTIME's augmentation pipeline to video frames with temporal
    consistency (same augmentation applied to all frames in the clip).
    """
    
    def __init__(self, config: Dict[str, Any], mode: str = 'train'):
        self.config = config
        self.mode = mode
        self.resolution = config['dataset'].get('resolution', 224)
        
        norm_config = config.get('normalize', {})
        self.mean = norm_config.get('mean', [0.485, 0.456, 0.406])
        self.std = norm_config.get('std', [0.229, 0.224, 0.225])
        
        data_aug = config.get('data_augmentation', {})
        self.augmentation = data_aug.get('augmentation', 'max')
        self.flip_prob = data_aug.get('flip_prob', 0.5)
        self.rotate_prob = data_aug.get('rotate_prob', 0.5)
        self.rotate_limit = data_aug.get('rotate_limit', [-5, 5])
        self.blur_prob = data_aug.get('blur_prob', 0.1)
        self.blur_limit = data_aug.get('blur_limit', 3)
        self.quality_lower = int(data_aug.get('quality_lower', 60))
        self.quality_upper = int(data_aug.get('quality_upper', 100))
        self.shift_limit = data_aug.get('shift_limit', 0.1)
        self.scale_limit = data_aug.get('scale_limit', 0.2)
    
    def _build_train_transform(self, additional_targets):
        """Build MINTIME's augmentation pipeline (matching original code)."""
        if self.augmentation == 'min':
            rotate_limit = self.rotate_limit
            if isinstance(rotate_limit, list):
                rotate_limit = rotate_limit[1]  # albumentations uses symmetric [-limit, limit]
            return alb.Compose([
                alb.OneOf([
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_CUBIC),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_LINEAR),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_LINEAR,
                                    interpolation_up=cv2.INTER_LINEAR),
                ], p=1),
                alb.PadIfNeeded(min_height=self.resolution, min_width=self.resolution,
                                border_mode=cv2.BORDER_CONSTANT),
                alb.Resize(height=self.resolution, width=self.resolution),
                alb.ImageCompression(quality_lower=self.quality_lower,
                                     quality_upper=self.quality_upper, p=0.2),
                alb.GaussNoise(p=0.3),
                alb.GaussianBlur(blur_limit=self.blur_limit, p=0.05),
                alb.HorizontalFlip(p=self.flip_prob),
                alb.OneOf([alb.RandomBrightnessContrast(), alb.FancyPCA(),
                           alb.HueSaturationValue()], p=0.4),
                alb.ToGray(p=0.2),
                alb.ShiftScaleRotate(shift_limit=self.shift_limit,
                                     scale_limit=self.scale_limit,
                                     rotate_limit=rotate_limit,
                                     border_mode=cv2.BORDER_CONSTANT, p=self.rotate_prob),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ], additional_targets=additional_targets)
        else:  # 'max' mode
            rotate_limit = self.rotate_limit
            if isinstance(rotate_limit, list):
                rotate_limit = rotate_limit[1]
            return alb.Compose([
                alb.OneOf([
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_CUBIC),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_AREA,
                                    interpolation_up=cv2.INTER_LINEAR),
                    IsotropicResize(max_side=self.resolution,
                                    interpolation_down=cv2.INTER_LINEAR,
                                    interpolation_up=cv2.INTER_LINEAR),
                ], p=1),
                alb.PadIfNeeded(min_height=self.resolution, min_width=self.resolution,
                                border_mode=cv2.BORDER_CONSTANT),
                alb.Resize(height=self.resolution, width=self.resolution),
                alb.ImageCompression(quality_lower=self.quality_lower,
                                     quality_upper=self.quality_upper, p=0.2),
                alb.OneOf([alb.GaussianBlur(blur_limit=self.blur_limit), alb.MedianBlur(),
                           alb.GlassBlur(), alb.MotionBlur()], p=self.blur_prob),
                alb.HorizontalFlip(p=self.flip_prob),
                alb.OneOf([alb.RandomBrightnessContrast(), alb.RandomContrast(),
                           alb.RandomBrightness(), alb.FancyPCA(),
                           alb.HueSaturationValue()], p=0.5),
                alb.OneOf([alb.RGBShift(), alb.ColorJitter()], p=0.1),
                alb.OneOf([alb.MultiplicativeNoise(), alb.ISONoise(),
                           alb.GaussNoise()], p=0.3),
                alb.RandomGamma(p=0.1),
                alb.CLAHE(p=0.05),
                alb.ToGray(p=0.2),
                alb.ShiftScaleRotate(shift_limit=self.shift_limit,
                                     scale_limit=self.scale_limit,
                                     rotate_limit=rotate_limit,
                                     border_mode=cv2.BORDER_CONSTANT, p=self.rotate_prob),
                alb.Normalize(mean=self.mean, std=self.std),
                ToTensorV2()
            ], additional_targets=additional_targets)
    
    def _build_val_transform(self, additional_targets):
        return alb.Compose([
            IsotropicResize(max_side=self.resolution,
                            interpolation_down=cv2.INTER_AREA,
                            interpolation_up=cv2.INTER_CUBIC),
            alb.PadIfNeeded(min_height=self.resolution, min_width=self.resolution,
                            border_mode=cv2.BORDER_CONSTANT),
            alb.Resize(height=self.resolution, width=self.resolution),
            alb.Normalize(mean=self.mean, std=self.std),
            ToTensorV2()
        ], additional_targets=additional_targets)
    
    def __call__(self, images):
        """
        Apply transform to video frames with temporal consistency.
        
        Args:
            images: list of PIL Images or numpy arrays
            
        Returns:
            list of torch.Tensor (C, H, W)
        """
        if not isinstance(images, list):
            images = [images]
        
        num_frames = len(images)
        
        # Convert to numpy
        np_images = []
        for img in images:
            if isinstance(img, Image.Image):
                img = np.array(img)
            np_images.append(img)
        
        # Build additional_targets for temporal consistency
        additional_targets = {f'image{i}': 'image' for i in range(num_frames)}
        
        if self.mode == 'train' and ALBUMENTATIONS_AVAILABLE:
            transform = self._build_train_transform(additional_targets)
        elif ALBUMENTATIONS_AVAILABLE:
            transform = self._build_val_transform(additional_targets)
        else:
            # Fallback
            fallback = transforms.Compose([
                transforms.Resize((self.resolution, self.resolution)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std),
            ])
            return [fallback(Image.fromarray(img) if isinstance(img, np.ndarray) else img) for img in np_images]
        
        # Apply with additional_targets
        kwargs = {'image': np_images[0]}
        for i in range(1, num_frames):
            kwargs[f'image{i}'] = np_images[i]
        
        transformed = transform(**kwargs)
        
        result = [transformed['image']]
        for i in range(1, num_frames):
            result.append(transformed[f'image{i}'])
        
        return result