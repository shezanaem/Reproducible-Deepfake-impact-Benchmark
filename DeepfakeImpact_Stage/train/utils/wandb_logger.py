"""
WandB Integration for Gen_Deepfake Benchmark

Provides experiment tracking and visualization using Weights & Biases.
"""

import os
import wandb
import numpy as np
import torch
from typing import Dict, Any, List, Optional
from PIL import Image

# Import path resolution utilities
from . import find_project_root, resolve_path


class WandBLogger:
    """
    Weights & Biases logger for experiment tracking.
    """
    
    def __init__(self, config: Dict[str, Any], enabled: bool = True):
        """
        Initialize WandB logger.
        
        Args:
            config (dict): Configuration dictionary
            enabled (bool): Whether to use WandB logging
        """
        self.enabled = enabled and config.get('logging', {}).get('use_wandb', False)
        self.config = config
        
        if self.enabled:
            self._init_wandb()
    
    def _init_wandb(self):
        """Initialize WandB run."""
        logging_config = self.config.get('logging', {})
        
        # Get WandB configuration
        project = logging_config.get('wandb_project', 'Gen_Deepfake_Benchmark')
        entity = logging_config.get('wandb_entity', None)
        name = logging_config.get('wandb_name', None)
        wandb_dir = logging_config.get('wandb_dir', './train/wandb_logs')
        
        # Resolve wandb_dir relative to project root
        project_root = find_project_root()
        wandb_dir = resolve_path(wandb_dir, project_root)
        
        # Create wandb directory if it doesn't exist
        os.makedirs(wandb_dir, exist_ok=True)
        
        # Initialize wandb
        self.run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            config=self.config,
            dir=wandb_dir,
            reinit=True
        )
        
        print(f"WandB initialized: {self.run.url}")
        print(f"WandB directory: {wandb_dir}")
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None, prefix: str = ""):
        """
        Log metrics to WandB.
        
        Args:
            metrics (dict): Dictionary of metric values
            step (int): Global step/epoch number
            prefix (str): Prefix for metric names (e.g., 'train/', 'val/')
        """
        if not self.enabled:
            return
        
        # Add prefix to metric names
        if prefix:
            metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
        
        # Log to WandB
        if step is not None:
            wandb.log(metrics, step=step)
        else:
            wandb.log(metrics)
    
    def log_images(self, images: List[np.ndarray], labels: List[int], 
                   predictions: List[int], probabilities: List[float],
                   max_images: int = 10, step: Optional[int] = None,
                   tag: str = "predictions"):
        """
        Log images with predictions to WandB.
        
        Args:
            images (list): List of images (numpy arrays)
            labels (list): Ground truth labels
            predictions (list): Predicted labels
            probabilities (list): Prediction probabilities
            max_images (int): Maximum number of images to log
            step (int): Global step number
            tag (str): Tag for the images
        """
        if not self.enabled:
            return
        
        wandb_images = []
        
        for i in range(min(len(images), max_images)):
            img = images[i]
            label = labels[i]
            pred = predictions[i]
            prob = probabilities[i]
            
            # Convert tensor to numpy if needed
            if isinstance(img, torch.Tensor):
                img = img.detach().cpu().numpy()
            
            # Handle different image formats
            if img.ndim == 3:
                # (C, H, W) -> (H, W, C)
                if img.shape[0] in [1, 3]:
                    img = np.transpose(img, (1, 2, 0))
            
            # Denormalize if needed (assuming normalized to [0, 1] or [-1, 1])
            if img.min() < 0:
                img = (img + 1) / 2
            
            img = np.clip(img * 255, 0, 255).astype(np.uint8)
            
            # Create caption
            caption = f"GT: {label} | Pred: {pred} | Prob: {prob:.3f}"
            
            # Add to wandb images
            wandb_images.append(wandb.Image(img, caption=caption))
        
        # Log images
        if step is not None:
            wandb.log({tag: wandb_images}, step=step)
        else:
            wandb.log({tag: wandb_images})
    
    def log_misclassified_samples(self, misclassified: List[Dict], 
                                   max_samples: int = 50, 
                                   step: Optional[int] = None,
                                   level: str = 'frame'):
        """
        Log misclassified samples information to WandB.
        
        Args:
            misclassified (list): List of misclassified sample information
            max_samples (int): Maximum number of samples to log
            step (int): Global step number
            level (str): 'frame' or 'video' level
        """
        if not self.enabled or len(misclassified) == 0:
            return
        
        # Determine if this is frame-level or video-level based on keys
        is_video_level = 'video_id' in misclassified[0]
        
        if is_video_level:
            # Video-level misclassified samples
            columns = ["Video ID", "Method", "True Label", "Predicted Label", 
                      "Avg P(fake)", "Min P(fake)", "Max P(fake)", 
                      "Num Frames", "Votes: Real", "Votes: Fake", "Aggregation"]
            data = []
            
            for sample in misclassified[:max_samples]:
                # Format probability values
                avg_prob = sample.get('avg_probability', None)
                min_prob = sample.get('min_probability', None)
                max_prob = sample.get('max_probability', None)
                
                row = [
                    sample.get('video_id', 'N/A'),
                    sample.get('method', 'N/A'),
                    sample.get('true_label', -1),
                    sample.get('predicted_label', -1),
                    f"{avg_prob:.4f}" if avg_prob is not None else 'N/A',
                    f"{min_prob:.4f}" if min_prob is not None else 'N/A',
                    f"{max_prob:.4f}" if max_prob is not None else 'N/A',
                    sample.get('num_frames', 0),
                    sample.get('frame_predictions', {}).get('real', 0),
                    sample.get('frame_predictions', {}).get('fake', 0),
                    sample.get('aggregation', 'N/A')
                ]
                data.append(row)
            
            table = wandb.Table(columns=columns, data=data)
            log_name = "test_video_misclassified"
        else:
            # Frame-level misclassified samples
            columns = ["Index", "Video Name", "Method", "True Label", 
                      "Predicted Label", "P(real)", "P(fake)"]
            data = []
            
            for sample in misclassified[:max_samples]:
                # Get probability values
                probs = sample.get('probabilities', [0.0, 0.0])
                prob_fake = probs[1] if len(probs) > 1 else sample.get('probability', 0.0)
                prob_real = probs[0] if len(probs) > 0 else (1.0 - prob_fake)
                
                row = [
                    sample.get('index', -1),
                    sample.get('video_name', 'N/A'),
                    sample.get('method', 'N/A'),
                    sample.get('true_label', -1),
                    sample.get('predicted_label', -1),
                    f"{prob_real:.4f}",
                    f"{prob_fake:.4f}"
                ]
                data.append(row)
            
            table = wandb.Table(columns=columns, data=data)
            log_name = "test_frame_misclassified"
        
        # Log the table
        if step is not None:
            wandb.log({log_name: table}, step=step)
        else:
            wandb.log({log_name: table})
    
    def log_confusion_matrix(self, predictions: np.ndarray, labels: np.ndarray,
                            class_names: List[str] = ['Real', 'Fake'],
                            step: Optional[int] = None):
        """
        Log confusion matrix to WandB.
        
        Args:
            predictions (np.ndarray): Predicted labels
            labels (np.ndarray): Ground truth labels
            class_names (list): Names of classes
            step (int): Global step number
        """
        if not self.enabled:
            return
        
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(labels, predictions)
        
        # Log confusion matrix
        if step is not None:
            wandb.log({
                "confusion_matrix": wandb.plot.confusion_matrix(
                    probs=None,
                    y_true=labels,
                    preds=predictions,
                    class_names=class_names
                )
            }, step=step)
        else:
            wandb.log({
                "confusion_matrix": wandb.plot.confusion_matrix(
                    probs=None,
                    y_true=labels,
                    preds=predictions,
                    class_names=class_names
                )
            })
    
    def log_roc_curve(self, probabilities: np.ndarray, labels: np.ndarray,
                     step: Optional[int] = None):
        """
        Log ROC curve to WandB.
        
        Args:
            probabilities (np.ndarray): Prediction probabilities for positive class (1D array)
                                       or full probability matrix (2D array with shape [n_samples, n_classes])
            labels (np.ndarray): Ground truth labels
            step (int): Global step number
        """
        if not self.enabled:
            return
        
        from sklearn.metrics import roc_curve, auc
        
        # Ensure probabilities is at least 1D
        if probabilities.ndim == 0:
            print("Warning: Cannot plot ROC curve with scalar probability value")
            return
        
        # If probabilities is 1D (positive class probabilities only),
        # convert to 2D format expected by wandb.plot.roc_curve
        if probabilities.ndim == 1:
            # Create 2D array: [P(class=0), P(class=1)]
            probs_2d = np.stack([1 - probabilities, probabilities], axis=1)
        else:
            probs_2d = probabilities
        
        # Compute ROC curve for reference
        if probabilities.ndim == 1:
            fpr, tpr, thresholds = roc_curve(labels, probabilities, pos_label=1)
        else:
            fpr, tpr, thresholds = roc_curve(labels, probabilities[:, 1], pos_label=1)
        roc_auc = auc(fpr, tpr)
        
        # Log ROC curve
        try:
            if step is not None:
                wandb.log({
                    "roc_curve": wandb.plot.roc_curve(labels, probs_2d),
                    "roc_auc": roc_auc
                }, step=step)
            else:
                wandb.log({
                    "roc_curve": wandb.plot.roc_curve(labels, probs_2d),
                    "roc_auc": roc_auc
                })
        except Exception as e:
            print(f"Warning: Failed to log ROC curve: {e}")
    
    def log_histogram(self, data: np.ndarray, name: str, step: Optional[int] = None):
        """
        Log histogram to WandB.
        
        Args:
            data (np.ndarray): Data to plot (must be at least 1D)
            name (str): Name of the histogram
            step (int): Global step number
        """
        if not self.enabled:
            return
        
        # Ensure data is at least 1D
        if isinstance(data, np.ndarray) and data.ndim == 0:
            print(f"Warning: Cannot plot histogram '{name}' with scalar value")
            return
        
        try:
            if step is not None:
                wandb.log({name: wandb.Histogram(data)}, step=step)
            else:
                wandb.log({name: wandb.Histogram(data)})
        except Exception as e:
            print(f"Warning: Failed to log histogram '{name}': {e}")
    
    def log_model_checkpoint(self, checkpoint_path: str, aliases: List[str] = None):
        """
        Log model checkpoint to WandB.
        
        Args:
            checkpoint_path (str): Path to checkpoint file
            aliases (list): Aliases for the checkpoint (e.g., ['best', 'latest'])
        """
        if not self.enabled:
            return
        
        artifact = wandb.Artifact(
            name=f"model-{self.run.id}",
            type='model',
            description='Model checkpoint'
        )
        artifact.add_file(checkpoint_path)
        
        if aliases:
            self.run.log_artifact(artifact, aliases=aliases)
        else:
            self.run.log_artifact(artifact)
    
    def finish(self):
        """Finish WandB run."""
        if self.enabled:
            wandb.finish()
    
    def watch_model(self, model: torch.nn.Module, log_freq: int = 100):
        """
        Watch model gradients and parameters.
        
        Args:
            model (nn.Module): Model to watch
            log_freq (int): Logging frequency
        """
        if self.enabled:
            wandb.watch(model, log='all', log_freq=log_freq)
