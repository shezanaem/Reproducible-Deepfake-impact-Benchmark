"""
Enhanced Metrics Module for Gen_Deepfake Benchmark

Provides comprehensive evaluation metrics including:
1. Basic metrics (acc, auc, eer, ap)
2. Video-level aggregation for frame-level methods
3. Detailed logging (probabilities, misclassified samples)
"""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, average_precision_score, roc_curve, confusion_matrix
from typing import Dict, List, Optional, Tuple
from collections import defaultdict


class MetricsCalculator:
    """
    Enhanced metrics calculator that supports both frame-level and video-level evaluation.
    """
    
    def __init__(self, metrics_list: List[str] = ['acc', 'auc', 'eer', 'ap']):
        """
        Initialize metrics calculator.
        
        Args:
            metrics_list (list): List of metrics to compute
        """
        self.metrics_list = metrics_list
        self.reset()
    
    def reset(self):
        """Reset all accumulators."""
        self.all_predictions = []
        self.all_probabilities = []
        self.all_labels = []
        self.all_video_names = []
        self.all_methods = []  # Store method info for FF++ dataset
        self.all_logits = []
    
    def update(self, predictions: torch.Tensor, labels: torch.Tensor, 
               probabilities: Optional[torch.Tensor] = None,
               video_names: Optional[List[str]] = None,
               methods: Optional[List[str]] = None,
               logits: Optional[torch.Tensor] = None):
        """
        Update metrics with new batch.
        
        Args:
            predictions: Predicted labels (B,)
            labels: Ground truth labels (B,)
            probabilities: Prediction probabilities (B,) or (B, num_classes)
                          For binary classification with shape (B, 2):
                          - probabilities[:, 0] = P(real/label=0)
                          - probabilities[:, 1] = P(fake/label=1)
            video_names: List of video names for each sample
            methods: List of method names for each sample (e.g., 'Deepfakes', 'Face2Face')
            logits: Raw logits (B, num_classes)
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().cpu().numpy()
        if probabilities is not None and isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.detach().cpu().numpy()
        if logits is not None and isinstance(logits, torch.Tensor):
            logits = logits.detach().cpu().numpy()
        
        self.all_predictions.extend(predictions)
        self.all_labels.extend(labels)
        
        if probabilities is not None:
            # For binary classification with shape (B, 2), extract positive class probability
            # probabilities[:, 1] represents P(fake/label=1)
            if probabilities.ndim == 2 and probabilities.shape[1] == 2:
                probabilities = probabilities[:, 1]  # Extract fake probability
            self.all_probabilities.extend(probabilities)
        
        if video_names is not None:
            self.all_video_names.extend(video_names)
        
        if methods is not None:
            self.all_methods.extend(methods)
        
        if logits is not None:
            self.all_logits.extend(logits)
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics.
        
        Returns:
            Dictionary of metric values
        """
        if len(self.all_predictions) == 0:
            return {}
        
        predictions = np.array(self.all_predictions)
        labels = np.array(self.all_labels)
        
        results = {}
        
        # Compute each metric
        if 'acc' in self.metrics_list:
            results['acc'] = self._compute_accuracy(predictions, labels)
        
        if len(self.all_probabilities) > 0:
            probabilities = np.array(self.all_probabilities)
            
            if 'auc' in self.metrics_list:
                results['auc'] = self._compute_auc(probabilities, labels)
            
            if 'eer' in self.metrics_list:
                results['eer'] = self._compute_eer(probabilities, labels)
            
            if 'ap' in self.metrics_list:
                results['ap'] = self._compute_ap(probabilities, labels)
        
        return results
    
    def _aggregate_video_predictions(self, aggregation: str, dataset_name: str) -> Dict:
        """
        Internal method to aggregate frame-level predictions to video-level.
        Returns all aggregation results for reuse.
        
        Args:
            aggregation: Aggregation method ('majority_vote' or 'average_prob')
            dataset_name: Name of the dataset for video ID generation strategy
            
        Returns:
            Dictionary containing:
                - video_ids: list of video IDs
                - video_preds: dict mapping video_id to list of frame predictions
                - video_probs: dict mapping video_id to list of frame probabilities
                - video_labels: dict mapping video_id to ground truth label
                - video_methods: dict mapping video_id to method name
                - aggregated_preds: list of aggregated predictions per video
                - aggregated_probs: list of aggregated probabilities per video (only for average_prob)
                - aggregated_labels: list of ground truth labels per video
        """
        # Determine video ID generation strategy based on dataset
        use_method_in_id = self._should_use_method_in_video_id(dataset_name)
        
        # Group by video with appropriate ID strategy
        video_preds = defaultdict(list)
        video_probs = defaultdict(list)
        video_labels = {}
        video_methods = {}
        
        for i, video_name in enumerate(self.all_video_names):
            # Generate unique video ID based on dataset type
            if use_method_in_id and i < len(self.all_methods):
                video_id = f"{self.all_methods[i]}_{video_name}"
                video_methods[video_id] = self.all_methods[i]
            else:
                video_id = video_name
            
            video_preds[video_id].append(self.all_predictions[i])
            if len(self.all_probabilities) > 0:
                video_probs[video_id].append(self.all_probabilities[i])
            video_labels[video_id] = self.all_labels[i]
        
        # Aggregate predictions
        aggregated_preds = []
        aggregated_probs = []
        aggregated_labels = []
        video_ids = []
        
        for video_id in video_preds.keys():
            preds = video_preds[video_id]
            
            if aggregation == 'majority_vote':
                pred = np.bincount(preds).argmax()
            elif aggregation == 'average_prob':
                if len(video_probs[video_id]) > 0:
                    probs = np.array(video_probs[video_id])
                    avg_prob = np.mean(probs)
                    pred = 1 if avg_prob > 0.5 else 0
                    aggregated_probs.append(avg_prob)
                else:
                    pred = np.bincount(preds).argmax()
            else:
                pred = np.bincount(preds).argmax()
            
            video_ids.append(video_id)
            aggregated_preds.append(pred)
            aggregated_labels.append(video_labels[video_id])
        
        return {
            'video_ids': video_ids,
            'video_preds': video_preds,
            'video_probs': video_probs,
            'video_labels': video_labels,
            'video_methods': video_methods,
            'aggregated_preds': np.array(aggregated_preds),
            'aggregated_probs': np.array(aggregated_probs) if aggregated_probs else np.array([]),
            'aggregated_labels': np.array(aggregated_labels)
        }
    
    def compute_video_level(self, aggregation: str = 'majority_vote', 
                           dataset_name: str = '') -> Dict[str, float]:
        """
        Compute video-level metrics by aggregating frame-level predictions.
        
        Args:
            aggregation: Aggregation method ('majority_vote' or 'average_prob')
            dataset_name: Name of the dataset for determining video ID generation strategy
        
        Returns:
            Dictionary of video-level metric values
        """
        if len(self.all_video_names) == 0:
            return self.compute()
        
        # Get aggregated results
        agg_results = self._aggregate_video_predictions(aggregation, dataset_name)
        
        # Compute metrics
        results = {}
        
        if 'acc' in self.metrics_list:
            results['video_acc'] = self._compute_accuracy(
                agg_results['aggregated_preds'], 
                agg_results['aggregated_labels']
            )
        
        # Only compute probability-based metrics for average_prob strategy
        if aggregation == 'average_prob' and len(agg_results['aggregated_probs']) > 0:
            if 'auc' in self.metrics_list:
                results['video_auc'] = self._compute_auc(
                    agg_results['aggregated_probs'], 
                    agg_results['aggregated_labels']
                )
            
            if 'eer' in self.metrics_list:
                results['video_eer'] = self._compute_eer(
                    agg_results['aggregated_probs'], 
                    agg_results['aggregated_labels']
                )
            
            if 'ap' in self.metrics_list:
                results['video_ap'] = self._compute_ap(
                    agg_results['aggregated_probs'], 
                    agg_results['aggregated_labels']
                )
        
        return results
    
    def get_misclassified_samples(self, level: str = 'frame') -> List[Dict]:
        """
        Get information about misclassified samples.
        
        Args:
            level: 'frame' for frame-level or 'video' for video-level misclassified samples
        
        Returns:
            List of dictionaries containing misclassified sample info
        """
        misclassified = []
        
        predictions = np.array(self.all_predictions)
        labels = np.array(self.all_labels)
        
        for i in range(len(predictions)):
            if predictions[i] != labels[i]:
                sample_info = {
                    'index': i,
                    'predicted_label': int(predictions[i]),
                    'true_label': int(labels[i]),
                }
                
                if len(self.all_video_names) > 0:
                    sample_info['video_name'] = self.all_video_names[i]
                
                if len(self.all_methods) > 0 and i < len(self.all_methods):
                    sample_info['method'] = self.all_methods[i]
                
                if len(self.all_probabilities) > 0:
                    # self.all_probabilities stores P(fake) after extraction
                    # For complete probability info, reconstruct [P(real), P(fake)]
                    prob_fake = float(self.all_probabilities[i])
                    prob_real = 1.0 - prob_fake
                    sample_info['probability'] = prob_fake  # Single value: P(fake)
                    sample_info['probabilities'] = [prob_real, prob_fake]  # Full distribution
                
                if len(self.all_logits) > 0:
                    sample_info['logits'] = self.all_logits[i].tolist()
                
                misclassified.append(sample_info)
        
        return misclassified
    
    def get_video_level_misclassified_samples(self, aggregation: str = 'majority_vote',
                                              dataset_name: str = '') -> List[Dict]:
        """
        Get information about misclassified videos after aggregation.
        
        Args:
            aggregation: Aggregation method ('majority_vote' or 'average_prob')
            dataset_name: Name of the dataset for video ID generation strategy
            
        Returns:
            List of dictionaries containing misclassified video info
        """
        if len(self.all_video_names) == 0:
            return []
        
        # Reuse aggregation results
        agg_results = self._aggregate_video_predictions(aggregation, dataset_name)
        
        # Find misclassified videos
        misclassified = []
        
        for idx, video_id in enumerate(agg_results['video_ids']):
            pred = agg_results['aggregated_preds'][idx]
            true_label = agg_results['aggregated_labels'][idx]
            
            # Check if misclassified
            if pred != true_label:
                preds = agg_results['video_preds'][video_id]
                
                sample_info = {
                    'video_id': video_id,
                    'predicted_label': int(pred),
                    'true_label': int(true_label),
                    'num_frames': len(preds),
                    'aggregation': aggregation
                }
                
                # Add method if available
                if video_id in agg_results['video_methods']:
                    sample_info['method'] = agg_results['video_methods'][video_id]
                
                # Add probability info only for average_prob strategy
                if aggregation == 'average_prob' and len(agg_results['video_probs'][video_id]) > 0:
                    probs = np.array(agg_results['video_probs'][video_id])
                    avg_prob = float(agg_results['aggregated_probs'][idx])
                    sample_info['avg_probability'] = avg_prob
                    sample_info['probabilities'] = [1.0 - avg_prob, avg_prob]
                    sample_info['min_probability'] = float(np.min(probs))
                    sample_info['max_probability'] = float(np.max(probs))
                
                # Add frame-level predictions distribution
                pred_counts = np.bincount(preds, minlength=2)
                sample_info['frame_predictions'] = {
                    'real': int(pred_counts[0]),
                    'fake': int(pred_counts[1])
                }
                
                misclassified.append(sample_info)
        
        return misclassified
    
    def get_prediction_details(self) -> Dict:
        """
        Get detailed prediction information.
        
        Returns:
            Dictionary with prediction details
        """
        return {
            'predictions': self.all_predictions,
            'labels': self.all_labels,
            'probabilities': self.all_probabilities if len(self.all_probabilities) > 0 else None,
            'logits': self.all_logits if len(self.all_logits) > 0 else None,
            'video_names': self.all_video_names if len(self.all_video_names) > 0 else None
        }
    
    def _should_use_method_in_video_id(self, dataset_name: str) -> bool:
        """
        Determine if method name should be included in video ID based on dataset.
        
        Args:
            dataset_name: Name of the dataset
            
        Returns:
            bool: True if method should be included in video ID
        """
        # FaceForensics++ dataset needs method in video ID
        # because same video can have multiple manipulation methods
        if dataset_name == 'FaceForensics++':
            return True
        
        # Add more datasets here if needed in the future
        # Example:
        # if dataset_name == 'Celeb-DF':
        #     return True
        
        # Default: use video_name only
        return False
    
    def _compute_accuracy(self, predictions, labels):
        """Compute accuracy."""
        # Flatten labels if needed (handle 2D labels)
        if labels.ndim > 1:
            labels = labels.flatten()
        if predictions.ndim > 1:
            predictions = predictions.flatten()
        
        correct = (predictions == labels).sum()
        total = len(labels)
        return float(correct / total) if total > 0 else 0.0
    
    def _compute_auc(self, probabilities, labels):
        """
        Compute AUC.
        
        Args:
            probabilities: 1D array of positive class (fake) probabilities
            labels: Ground truth labels (0=real, 1=fake)
        """
        # Flatten labels if needed
        if labels.ndim > 1:
            labels = labels.flatten()
        
        # Handle edge case: if probabilities is 2D, extract positive class
        if probabilities.ndim > 1 and probabilities.shape[1] == 2:
            probs = probabilities[:, 1]
        else:
            probs = probabilities
        
        if len(np.unique(labels)) < 2:
            return 0.0
        
        try:
            auc = roc_auc_score(labels, probs)
            return float(auc)
        except:
            return 0.0
    
    def _compute_eer(self, probabilities, labels):
        """
        Compute EER (Equal Error Rate).
        
        Args:
            probabilities: 1D array of positive class (fake) probabilities
            labels: Ground truth labels (0=real, 1=fake)
        """
        # Flatten labels if needed
        if labels.ndim > 1:
            labels = labels.flatten()
        
        # Handle edge case: if probabilities is 2D, extract positive class
        if probabilities.ndim > 1 and probabilities.shape[1] == 2:
            probs = probabilities[:, 1]
        else:
            probs = probabilities
        
        if len(np.unique(labels)) < 2:
            return 0.5
        
        try:
            fpr, tpr, thresholds = roc_curve(labels, probs, pos_label=1)
            fnr = 1 - tpr
            eer = fpr[np.nanargmin(np.absolute(fnr - fpr))]
            return float(eer)
        except:
            return 0.5
    
    def _compute_ap(self, probabilities, labels):
        """
        Compute Average Precision.
        
        Args:
            probabilities: 1D array of positive class (fake) probabilities
            labels: Ground truth labels (0=real, 1=fake)
        """
        # Flatten labels if needed
        if labels.ndim > 1:
            labels = labels.flatten()
        
        # Handle edge case: if probabilities is 2D, extract positive class
        if probabilities.ndim > 1 and probabilities.shape[1] == 2:
            probs = probabilities[:, 1]
        else:
            probs = probabilities
        
        if len(np.unique(labels)) < 2:
            return 0.0
        
        try:
            ap = average_precision_score(labels, probs)
            return float(ap)
        except:
            return 0.0
