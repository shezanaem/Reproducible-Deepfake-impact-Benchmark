"""
Base Adapter Class for Gen_Deepfake Benchmark.

This is the abstract base class for all detection adapters.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, List


class BaseAdapter(nn.Module, ABC):
    """
    Abstract base class for all deepfake detection adapters.

    Each adapter should implement:
1. build_model: Construct the detection model
2. build_loss: Construct the loss function
3. forward: Forward pass
4. get_losses: Compute losses
5. get_train_metrics: Compute training metrics
6. get_test_metrics: Compute testing metrics (optional, uses get_train_metrics by default)

    Attributes:
        config (dict): Configuration dictionary
        model (nn.Module): The detection model
        loss_func (nn.Module): The loss function
        level (str): Detection level - 'frame' or 'video'
        task_type (str): Task type - 'deepfake', 'ai_generated', or 'both'
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the adapter.

        Args:
            config (dict): Configuration dictionary loaded from YAML
        """
        super().__init__()
        self.config = config

        # Get adapter metadata
        self.adapter_name = config.get('adapter_name', 'unknown')
        self.level = config.get('level', 'frame')  # 'frame' or 'video'
        self.task_type = config.get('task_type', 'deepfake')  # 'deepfake', 'ai_generated', or 'both'

        # Validate level
        assert self.level in ['frame', 'video'], \
            f"Invalid level: {self.level}. Must be 'frame' or 'video'"

        # Validate task_type
        assert self.task_type in ['deepfake', 'ai_generated', 'both'], \
            f"Invalid task_type: {self.task_type}. Must be 'deepfake', 'ai_generated', or 'both'"

        # Build model and loss function
        self.model = self.build_model(config)
        self.loss_func = self.build_loss(config)

    @abstractmethod
    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """
        Build the detection model.

        Args:
            config (dict): Configuration dictionary

        Returns:
            nn.Module: The constructed model
        """
        pass

    @abstractmethod
    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """
        Build the loss function.

        Args:
            config (dict): Configuration dictionary

        Returns:
            nn.Module: The constructed loss function
        """
        pass

    @abstractmethod
    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the adapter.

        Args:
            data_dict (dict): Dictionary containing:
- 'image': torch.Tensor of shape (B, C, H, W) for frame-level
                           or (B, T*C, H, W) for video-level where T is num_segments
- 'label': torch.Tensor of shape (B,) containing labels
- 'video_name': List of video names
- other task-specific keys
            inference (bool): Whether in inference mode

        Returns:
            dict: Dictionary containing:
- 'cls': torch.Tensor of shape (B, num_classes) - classification logits
- 'prob': torch.Tensor of shape (B, num_classes) - class probabilities
- 'feat': torch.Tensor - extracted features (optional)
        """
        pass

    @abstractmethod
    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute losses.

        Args:
            data_dict (dict): Dictionary containing ground truth data
            pred_dict (dict): Dictionary containing predictions from forward()

        Returns:
            tuple: (overall_loss, loss_dict)
- overall_loss (torch.Tensor): The total loss for backpropagation
- loss_dict (dict): Dictionary of individual loss components for logging
        """
        pass

    @abstractmethod
    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Extract and compute training metrics from predictions.

        Each adapter should implement this method to:
1. Extract relevant predictions (prob, logits, etc.) from pred_dict
2. Extract relevant ground truth from data_dict
3. Return a dictionary containing all necessary information for MetricsCalculator

        Args:
            data_dict (dict): Dictionary containing ground truth data (from dataset)
            pred_dict (dict): Dictionary containing predictions from forward()

        Returns:
            dict: Dictionary containing metrics information:
- 'predictions': torch.Tensor or np.ndarray - predicted labels (B,)
- 'probabilities': torch.Tensor or np.ndarray - class probabilities (B, num_classes) or (B,)
- 'labels': torch.Tensor or np.ndarray - ground truth labels (B,)
- 'batch_size': int - number of samples in batch
- other method-specific metrics (optional)
        """
        pass

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        Extract and compute testing metrics from predictions.

        By default, uses the same logic as get_train_metrics.
        Override this method if test-time metric computation differs from training.

        Args:
            data_dict (dict): Dictionary containing ground truth data (from dataset)
            pred_dict (dict): Dictionary containing predictions from forward()

        Returns:
            dict: Dictionary containing metrics information (same format as get_train_metrics)
- 'predictions': torch.Tensor or np.ndarray - predicted labels
- 'probabilities': torch.Tensor or np.ndarray - class probabilities  
- 'labels': torch.Tensor or np.ndarray - ground truth labels
- 'video_names': List[str] - video names (optional, for video-level aggregation)
- 'methods': List[str] - manipulation methods (optional)
- 'logits': torch.Tensor or np.ndarray - raw logits (optional)
- 'batch_size': int - number of samples
        """
        # Default implementation: use same logic as training
        return self.get_train_metrics(data_dict, pred_dict)

    @abstractmethod
    def get_device_keys(self) -> List[str]:
        """
        Return list of keys in data_dict that need to be moved to device.

        This method should return all keys from the dataset's __getitem__ output
        that contain torch.Tensor data and need to be moved to GPU/CPU.

        Returns:
            list: List of string keys (e.g., ['image', 'label', 'mask'])
        """
        pass

    @staticmethod
    def adjust_config(config: Dict[str, Any], dataloaders: Dict) -> None:
        """
        Optional hook to adjust config based on actual dataset properties.

        Called after dataloaders are created but before the adapter is instantiated.
        Override in subclasses that need to adapt model architecture to the dataset
        (e.g. dynamic number of forgery domains).

        Args:
            config: Configuration dictionary (modified in-place).
            dataloaders: Dict with 'train', 'val', 'test' DataLoaders.
        """
        pass

    def get_level(self) -> str:
        """
        Get the detection level of this adapter.

        Returns:
            str: 'frame' or 'video'
        """
        return self.level

    def get_task_type(self) -> str:
        """
        Get the task type of this adapter.

        Returns:
            str: 'deepfake', 'ai_generated', or 'both'
        """
        return self.task_type

    def supports_task(self, task: str) -> bool:
        """
        Check if this adapter supports a specific task.

        Args:
            task (str): Task name ('deepfake' or 'ai_generated')

        Returns:
            bool: True if the adapter supports the task
        """
        if self.task_type == 'both':
            return True
        return self.task_type == task

    def __repr__(self) -> str:
        """String representation of the adapter."""
        return (f"{self.__class__.__name__}("
                f"name={self.adapter_name}, "
                f"level={self.level}, "
                f"task_type={self.task_type})")
