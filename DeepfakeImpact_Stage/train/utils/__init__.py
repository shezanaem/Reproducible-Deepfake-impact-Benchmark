"""
Utility functions for Gen_Deepfake Benchmark training.
"""

import os
import yaml
import random
import logging
import numpy as np
import torch
from typing import Dict, Any, Optional


def find_project_root(start_path: Optional[str] = None, marker_dirs: list = None) -> str:
    """
    Find the project root directory by looking for marker directories.
    
    Args:
        start_path (str, optional): Starting path for search. If None, use current file's directory.
        marker_dirs (list, optional): List of directory names that indicate project root.
                                     Default: ['train', 'preprocessing', 'datasets']
    
    Returns:
        str: Absolute path to project root directory
    """
    if marker_dirs is None:
        marker_dirs = ['train', 'preprocessing', 'datasets']
    
    if start_path is None:
        # Start from the current file's directory
        start_path = os.path.dirname(os.path.abspath(__file__))
    
    current = os.path.abspath(start_path)
    
    # Search upwards for a directory containing the marker directories
    while True:
        # Check if current directory contains all marker directories
        if all(os.path.isdir(os.path.join(current, marker)) for marker in marker_dirs):
            return current
        
        # Move up one directory
        parent = os.path.dirname(current)
        
        # If we've reached the root of the filesystem, stop
        if parent == current:
            # Fallback: return the directory containing 'Gen_Deepfake benchmark'
            # or use the start path
            if 'Gen_Deepfake benchmark' in start_path:
                # Extract path up to and including 'Gen_Deepfake benchmark'
                parts = start_path.split(os.sep)
                try:
                    idx = parts.index('Gen_Deepfake benchmark')
                    return os.sep.join(parts[:idx+1])
                except ValueError:
                    pass
            
            return os.path.abspath(start_path)
        
        current = parent


def resolve_path(path: str, project_root: Optional[str] = None) -> str:
    """
    Resolve a path relative to the project root.
    
    If the path is already absolute, return it as-is.
    If the path is relative, resolve it relative to the project root.
    
    Args:
        path (str): Path to resolve (can be absolute or relative)
        project_root (str, optional): Project root directory. If None, auto-detect.
    
    Returns:
        str: Absolute path
    """
    # If already absolute, return as-is
    if os.path.isabs(path):
        return path
    
    # Find project root if not provided
    if project_root is None:
        project_root = find_project_root()
    
    # Resolve relative to project root
    return os.path.normpath(os.path.join(project_root, path))


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load YAML configuration file.
    
    Args:
        config_path (str): Path to the YAML config file
        
    Returns:
        dict: Configuration dictionary
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def set_seed(seed: int, deterministic: bool = True):
    """
    Set random seed for reproducibility.
    
    Args:
        seed (int): Random seed
        deterministic (bool): Whether to use deterministic algorithms
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


# Alias for compatibility
setup_seed = set_seed


def setup_cuda_environment(device_str: str = None, verbose: bool = True):
    """
    Setup CUDA environment properly for multi-GPU systems.
    
    Args:
        device_str: Device string like 'cuda:1', or None to use cuda:0
        verbose: Whether to print device information
    """
    if not torch.cuda.is_available():
        if verbose:
            print("CUDA is not available, using CPU")
        return
    
    # Print CUDA information
    if verbose:
        print(f"CUDA available: {torch.cuda.is_available()}")
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"CUDA version: {torch.version.cuda}")
        
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
    
    # Set device if specified
    if device_str and device_str.startswith('cuda'):
        device = torch.device(device_str)
        torch.cuda.set_device(device)
        if verbose:
            print(f"Set current CUDA device to: {device}")
            print(f"Current CUDA device: {torch.cuda.current_device()}")


def get_device(device_input=None) -> torch.device:
    """
    Get the computing device.
    
    Args:
        device_input: Can be:
            - None: Use config to determine device
            - Dict: Configuration dictionary with device settings
            - str: Device string like 'cpu', 'cuda', 'cuda:0'
            - torch.device: Already a device object
        
    Returns:
        torch.device: Computing device
    """
    # If already a torch.device, return it
    if isinstance(device_input, torch.device):
        return device_input
    
    # If string, parse and return device
    if isinstance(device_input, str):
        device = torch.device(device_input)
        # Initialize CUDA context if using CUDA device
        if device.type == 'cuda':
            torch.cuda.set_device(device)
            # Warm up CUDA
            _ = torch.zeros(1).to(device)
        return device
    
    # If dict (config), extract device settings
    if isinstance(device_input, dict):
        config = device_input
        device_config = config.get('device', {})
        use_cuda = device_config.get('cuda', True)
        
        if use_cuda and torch.cuda.is_available():
            gpu_ids = device_config.get('gpu_ids', [0])
            gpu_id = gpu_ids[0]
            device = torch.device(f'cuda:{gpu_id}')
            # Set as current device and initialize CUDA context
            torch.cuda.set_device(device)
            # Warm up CUDA to avoid lazy initialization issues
            _ = torch.zeros(1).to(device)
        else:
            device = torch.device('cpu')
        
        return device
    
    # Default: use CUDA if available
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        _ = torch.zeros(1).to(device)
        return device
    else:
        return torch.device('cpu')


def setup_logger(name: str, log_file: Optional[str] = None, level=logging.INFO) -> logging.Logger:
    """
    Setup logger for training.
    
    Args:
        name (str): Logger name
        log_file (str, optional): Path to log file
        level: Logging level
        
    Returns:
        logging.Logger: Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Prevent adding duplicate handlers
    if logger.handlers:
        # Logger already has handlers, clear them to avoid duplicates
        logger.handlers.clear()
    
    # Prevent propagation to root logger (avoids duplicate messages)
    logger.propagate = False
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def save_checkpoint(state: Dict[str, Any], filepath: str, is_best: bool = False):
    """
    Save training checkpoint.
    
    Args:
        state (dict): State dictionary containing model, optimizer, etc.
        filepath (str): Path to save the checkpoint
        is_best (bool): Whether this is the best model so far
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)
    
    if is_best:
        best_filepath = filepath.replace('.pth', '_best.pth')
        torch.save(state, best_filepath)


def load_checkpoint(filepath: str, model: torch.nn.Module, 
                   optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        filepath (str): Path to the checkpoint file
        model (nn.Module): Model to load weights into
        optimizer (Optimizer, optional): Optimizer to load state into
        
    Returns:
        dict: Checkpoint dictionary
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")
    
    checkpoint = torch.load(filepath, map_location='cpu')
    
    # Load model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    # Load optimizer state
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


class AverageMeter:
    """
    Computes and stores the average and current value.
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """
    Get current learning rate from optimizer.
    
    Args:
        optimizer: PyTorch optimizer
        
    Returns:
        float: Current learning rate
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)):
    """
    Compute top-k accuracy.
    
    Args:
        output (torch.Tensor): Model predictions (B, num_classes)
        target (torch.Tensor): Ground truth labels (B,)
        topk (tuple): Top-k values to compute
        
    Returns:
        list: List of top-k accuracies
    """
    maxk = max(topk)
    batch_size = target.size(0)
    
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size).item())
    
    return res


def print_config(config: Dict[str, Any], logger: Optional[logging.Logger] = None):
    """
    Pretty print configuration.
    
    Args:
        config (dict): Configuration dictionary
        logger (Logger, optional): Logger to use for printing
    """
    def _print(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg)
    
    _print("=" * 50)
    _print("Configuration:")
    _print("=" * 50)
    
    def _print_dict(d, indent=0):
        for key, value in d.items():
            if isinstance(value, dict):
                _print("  " * indent + f"{key}:")
                _print_dict(value, indent + 1)
            else:
                _print("  " * indent + f"{key}: {value}")
    
    _print_dict(config)
    _print("=" * 50)
