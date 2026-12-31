"""
DataLoader Factory for Gen_Deepfake Benchmark.

Creates dataloaders based on configuration and detection level.
Supports method-specific sampling strategies through sampler_factory.
"""

import torch
from torch.utils.data import DataLoader
from typing import Dict, Any

from .dcl_dataset import DCLDataset
from .stil_dataset import STILDataset
from .ucf_dataset import UCFDataset
from .effort_dataset import EffortDataset
from .core_dataset import CoreDataset
from .ffd_dataset import FFDDataset
from .i3d_dataset import I3DDataset
from .capsule_dataset import CapsuleDataset
from .facexray_dataset import FaceXrayDataset
from .ftcn_dataset import FTCNDataset
from .tall_dataset import TALLDataset
from .xceptionnet_dataset import XceptionNetDataset
from .efficientnet_dataset import EfficientNetDataset
from .cnn_aug_dataset import CNNAugDataset
from .recce_dataset import RecceDataset
from .rfm_dataset import RFMDataset
from .sia_dataset import SIADataset
from .uia_vit_dataset import UIAViTDataset
from .pcl_dataset import PCLDataset
from .multi_attention_dataset import MultiAttentionDataset
from .lsda_dataset import LSDADataset, LSDAGroupSampler
from .meso4_dataset import Meso4Dataset
from .sbi_dataset import SBIDataset
from .sladd_dataset import SLADDDataset
from .spsl_dataset import SPSLDataset
from .srm_dataset import SRMDataset
from .timetransformer_dataset import TimeSformerDataset
from .dspfwa_dataset import DSPFWADataset
from .localr_dataset import LocalRDataset
from .sstgnn_dataset import SSTGNNDataset
from .d3_dataset import D3Dataset
from .mintime_dataset import MINTIMEDataset
from .samplers.video_sampler import VideoFrameSampler
from .transforms import get_transforms, PairedImageTransform
from .samplers.sampler_factory import create_sampler


def create_dataset(config: Dict[str, Any], mode: str = 'train'):
    """
    Create dataset based on method and configuration.
    
    Routes to method-specific dataset classes:
    - 'dcl': DCLDataset (frame-level, paired images)
    - 'stil': STILDataset (video-level, temporal clips)
    - 'ucf': UCFDataset (frame-level, paired real+fake images)
    - 'i3d': I3DDataset (video-level, temporal clips for 3D CNN)
    - More methods can be added here
    
    Args:
        config (dict): Configuration dictionary containing:
            - method: Method name ('dcl', 'stil', 'ucf', etc.)
            - dataset: Dataset configuration with method-specific sampling parameters
        mode (str): 'train', 'val', or 'test'
        
    Returns:
        Dataset: Method-specific dataset instance
    """
    # Get method name
    method = config.get('method', 'default').lower()
    
    # Create frame sampler using method-aware sampler factory
    sampler = create_sampler(config, mode=mode)
    
    # Create transform based on method
    transform = get_transforms(config, mode=mode, method=method)
    
    # Route to method-specific dataset
    if method == 'dcl':
        dataset = DCLDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'stil':
        dataset = STILDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'ucf':
        # UCF: always use paired dataset
        dataset = UCFDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'effort':
        dataset = EffortDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'core':
        dataset = CoreDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'ffd':
        dataset = FFDDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'i3d':
        dataset = I3DDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'capsule':
        dataset = CapsuleDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'facexray':
        dataset = FaceXrayDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'ftcn':
        dataset = FTCNDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'tall':
        dataset = TALLDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'xceptionnet':
        dataset = XceptionNetDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'efficientnet':
        dataset = EfficientNetDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'cnn_aug':
        dataset = CNNAugDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'recce':
        dataset = RecceDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'rfm':
        dataset = RFMDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'sia':
        dataset = SIADataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'uia_vit':
        dataset = UIAViTDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'pcl':
        dataset = PCLDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'multi_attention':
        dataset = MultiAttentionDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'lsda':
        dataset = LSDADataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'meso4':
        dataset = Meso4Dataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'sbi':
        dataset = SBIDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'sladd':
        dataset = SLADDDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'spsl':
        dataset = SPSLDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'srm':
        dataset = SRMDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'timetransformer':
        dataset = TimeSformerDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'dspfwa':
        dataset = DSPFWADataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'localr':
        dataset = LocalRDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'sstgnn':
        dataset = SSTGNNDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'd3':
        dataset = D3Dataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    elif method == 'mintime':
        dataset = MINTIMEDataset(
            config=config,
            mode=mode,
            transform=transform,
            sampler=sampler
        )
    else:
        raise ValueError(
            f"Unknown method: {method}. "
            f"Supported methods: 'dcl', 'stil', 'ucf', 'effort', 'core', 'ffd', 'i3d', 'capsule', 'facexray', 'ftcn', 'tall', 'xceptionnet', 'efficientnet', 'cnn_aug', 'recce', 'rfm', 'sia', 'uia_vit', 'pcl', 'multi_attention', 'lsda', 'meso4', 'sbi', 'sladd', 'spsl', 'srm', 'timetransformer', 'dspfwa', 'localr', 'sstgnn', 'd3', 'mintime'. "
            f"Please add your method's dataset class to factory.py"
        )
    
    return dataset


def create_dataloader(config: Dict[str, Any], mode: str = 'train', **kwargs) -> DataLoader:
    """
    Create dataloader based on configuration.
    
    Args:
        config (dict): Configuration dictionary
        mode (str): 'train', 'val', or 'test'
        **kwargs: Additional arguments for DataLoader
        
    Returns:
        DataLoader: Created dataloader
    """
    # Create dataset
    dataset = create_dataset(config, mode)
    
    # Get batch size
    if mode == 'train':
        batch_size = config['training'].get('batch_size', 8)
        shuffle = True
    else:
        batch_size = config['evaluation'].get('batch_size', 16)
        shuffle = False
    
    # Get device config
    device_config = config.get('device', {})
    num_workers = device_config.get('num_workers', 4)
    pin_memory = device_config.get('pin_memory', True)
    
    # Check if using non-default GPU - may need to reduce workers to avoid fork issues
    gpu_ids = device_config.get('gpu_ids', [0])
    if gpu_ids[0] != 0 and num_workers > 0:
        # For non-default GPUs, reduce num_workers to avoid multiprocessing issues
        # You can still use multiprocessing, but be careful with CUDA context
        import warnings
        if num_workers > 2:
            warnings.warn(
                f"Using GPU {gpu_ids[0]} with num_workers={num_workers}. "
                f"If you encounter errors, try reducing num_workers or set to 0."
            )
    
    # Override with kwargs
    batch_size = kwargs.pop('batch_size', batch_size)
    shuffle = kwargs.pop('shuffle', shuffle)
    num_workers = kwargs.pop('num_workers', num_workers)
    pin_memory = kwargs.pop('pin_memory', pin_memory)
    
    # LSDA training requires custom sampler to maintain group ordering
    sampler = None
    method = config.get('method', 'default').lower()
    if method == 'lsda' and mode == 'train':
        # Align batch_size to videos_per_group
        vpg = dataset.videos_per_group
        if batch_size % vpg != 0:
            old_bs = batch_size
            batch_size = max(vpg, (batch_size // vpg) * vpg)
            print(f"[LSDA] Auto-adjusted batch_size: {old_bs} -> {batch_size} "
                  f"(must be multiple of videos_per_group={vpg})")
        sampler = LSDAGroupSampler(
            num_groups=dataset.num_groups,
            num_frames_per_vid=dataset.num_frames,
            videos_per_group=vpg,
            batch_size=batch_size,
        )
        shuffle = False  # sampler handles shuffling
    
    # Method-specific collate_fn
    collate_fn = None
    if method == 'ucf':
        # UCF always uses pairDataset collate_fn (train, val, test)
        collate_fn = UCFDataset.collate_fn
    elif method == 'facexray' and config['dataset'].get('dataset_type') == 'blend' and mode == 'train':
        # FaceXray blend training returns (fake, real) pairs
        collate_fn = FaceXrayDataset.collate_fn
    elif method == 'tall':
        # TALL dataset already returns (T*C, H, W) format; default collate works fine
        collate_fn = None
    elif method == 'ftcn':
        # FTCN dataset already returns (T*C, H, W) format; default collate works fine
        collate_fn = None
    elif method == 'lsda' and mode == 'train':
        # LSDA training requires custom collate_fn for grouped format
        collate_fn = LSDADataset.collate_fn
    elif method == 'sbi':
        # SBI uses paired (real, fake) collate_fn
        collate_fn = SBIDataset.collate_fn
    elif method == 'sladd' and mode == 'train':
        # SLADD training uses paired (fake, real) samples and needs custom collate
        collate_fn = SLADDDataset.collate_fn
    elif method == 'localr':
        # LocalR returns dict with image, idct, mask; needs custom collate_fn
        collate_fn = LocalRDataset.collate_fn
    
    # Create dataloader
    dl_kwargs = dict(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=(shuffle if sampler is None else False),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(mode == 'train' and sampler is None),
        collate_fn=collate_fn,
    )
    if sampler is not None:
        dl_kwargs['sampler'] = sampler
    dl_kwargs.update(kwargs)
    
    dataloader = DataLoader(**dl_kwargs)
    
    return dataloader


def create_dataloaders(config: Dict[str, Any]) -> Dict[str, DataLoader]:
    """
    Create train, val, and test dataloaders.
    
    Args:
        config (dict): Configuration dictionary
        
    Returns:
        dict: Dictionary with 'train', 'val', 'test' dataloaders
    """
    dataloaders = {}
    
    # Create train dataloader
    try:
        dataloaders['train'] = create_dataloader(config, mode='train')
        print(f"Created train dataloader: {len(dataloaders['train'])} batches")
    except Exception as e:
        print(f"Warning: Could not create train dataloader: {e}")
    
    # Create val dataloader
    try:
        dataloaders['val'] = create_dataloader(config, mode='val')
        print(f"Created val dataloader: {len(dataloaders['val'])} batches")
    except Exception as e:
        print(f"Warning: Could not create val dataloader: {e}")
    
    # Create test dataloader
    try:
        dataloaders['test'] = create_dataloader(config, mode='test')
        print(f"Created test dataloader: {len(dataloaders['test'])} batches")
    except Exception as e:
        print(f"Warning: Could not create test dataloader: {e}")
    
    return dataloaders


class DataLoaderManager:
    """
    Manager for multiple dataloaders.
    
    Useful for handling train/val/test splits.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize dataloader manager.
        
        Args:
            config (dict): Configuration dictionary
        """
        self.config = config
        self.dataloaders = create_dataloaders(config)
    
    def get_dataloader(self, mode: str) -> DataLoader:
        """
        Get dataloader for a specific mode.
        
        Args:
            mode (str): 'train', 'val', or 'test'
            
        Returns:
            DataLoader: The requested dataloader
        """
        if mode not in self.dataloaders:
            raise ValueError(f"Dataloader for mode '{mode}' not available")
        return self.dataloaders[mode]
    
    def has_dataloader(self, mode: str) -> bool:
        """
        Check if dataloader exists for a mode.
        
        Args:
            mode (str): 'train', 'val', or 'test'
            
        Returns:
            bool: True if dataloader exists
        """
        return mode in self.dataloaders
    
    def __repr__(self) -> str:
        modes = ', '.join(self.dataloaders.keys())
        return f"DataLoaderManager(modes=[{modes}])"
