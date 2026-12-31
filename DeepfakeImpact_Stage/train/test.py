"""
Test Script for Gen_Deepfake Benchmark.

Load trained checkpoint and evaluate on test dataset.
Supports both frame-level and video-level evaluation.
"""

import os
import sys
import copy
import json
import argparse
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from tqdm import tqdm

from utils import (
    load_config,
    set_seed,
    get_device,
    setup_logger,
    find_project_root,
    resolve_path
)
from utils.wandb_logger import WandBLogger
from dataset.factory import create_dataloaders
from adapters.registry import ADAPTER
from metrics.enhanced_metrics import MetricsCalculator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Test deepfake detection models')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint file (.pth)')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Directory to save test results')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cpu, cuda, cuda:0, etc.)')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Override batch size for testing')
    parser.add_argument('--no-wandb', action='store_true',
                       help='Disable WandB logging')
    parser.add_argument('--save-predictions', action='store_true',
                       help='Save detailed predictions to JSON')
    parser.add_argument('--video-level', action='store_true',
                       help='Compute video-level metrics (if video names available)')
    parser.add_argument('--aggregation', type=str, default='majority_vote',
                       choices=['majority_vote', 'average_prob'],
                       help='Video-level aggregation strategy (default: majority_vote)')
    return parser.parse_args()


def load_checkpoint(checkpoint_path, adapter, device, logger):
    """Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        adapter: Model adapter instance
        device: Device to load checkpoint on
        logger: Logger instance
        
    Returns:
        Dictionary with checkpoint info (epoch, metrics, etc.)
    """
    logger.info(f'Loading checkpoint from: {checkpoint_path}')
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        # Format from train.py
        state_dict = checkpoint['model_state_dict']
        epoch = checkpoint.get('epoch', 'unknown')
        metrics = checkpoint.get('val_metrics', checkpoint.get('metrics', {}))
    elif 'state_dict' in checkpoint:
        # Alternative format
        state_dict = checkpoint['state_dict']
        epoch = checkpoint.get('epoch', 'unknown')
        metrics = checkpoint.get('metrics', {})
    else:
        # Assume the checkpoint is just the state_dict
        state_dict = checkpoint
        epoch = 'unknown'
        metrics = {}
    
    # Load state dict into adapter
    adapter.load_state_dict(state_dict)
    
    logger.info(f'Checkpoint loaded successfully')
    logger.info(f'Epoch: {epoch}')
    if metrics:
        logger.info(f'Checkpoint metrics: {metrics}')
    
    return {
        'epoch': epoch,
        'metrics': metrics
    }


def test(adapter, dataloader, device, logger, args, dataset_name='', metrics_list=None, method_level='frame'):
    """Run inference on test dataset.
    
    Args:
        adapter: Model adapter
        dataloader: Test dataloader
        device: Device to run on
        logger: Logger instance
        args: Arguments
        dataset_name: Name of the dataset for video ID generation strategy
        metrics_list: List of metrics to compute
        method_level: 'frame' or 'video' - determines metric labeling
        
    Returns:
        Dictionary with test results
    """
    adapter.eval()
    
    if metrics_list is None:
        metrics_list = ['acc', 'auc', 'eer', 'ap', 'precision', 'recall', 'f1']
    
    # Initialize metrics calculator
    metrics_calculator = MetricsCalculator(metrics_list=metrics_list)
    
    # Storage for detailed predictions
    all_predictions = []
    
    # Get device keys from adapter
    device_keys = adapter.get_device_keys()
    
    logger.info('Starting inference...')
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc='Testing')):
            # Move to device using adapter's device keys
            for key in device_keys:
                if key in batch and batch[key] is not None:
                    batch[key] = batch[key].to(device)
            
            # Forward pass (inference mode)
            pred_dict = adapter.forward(batch, inference=True)
            
            # Get metrics from adapter
            batch_metrics = adapter.get_test_metrics(batch, pred_dict)
            
            # Update metrics calculator
            metrics_calculator.update(
                predictions=batch_metrics['predictions'],
                labels=batch_metrics['labels'],
                probabilities=batch_metrics['probabilities'],
                video_names=batch_metrics.get('video_names', None),
                methods=batch_metrics.get('methods', None),
                logits=batch_metrics.get('logits', None)
            )
            
            # Store detailed predictions if requested
            if args.save_predictions:
                probs = batch_metrics['probabilities']
                preds = batch_metrics['predictions']
                labels = batch_metrics['labels']
                
                # Convert to numpy if needed
                if isinstance(probs, torch.Tensor):
                    probs = probs.cpu().numpy()
                if isinstance(preds, torch.Tensor):
                    preds = preds.cpu().numpy()
                if isinstance(labels, torch.Tensor):
                    labels = labels.cpu().numpy()
                
                for i in range(len(labels)):
                    pred_info = {
                        'label': int(labels[i]),
                        'prediction': int(preds[i]),
                        'probability': probs[i].tolist() if probs.ndim > 1 else float(probs[i]),
                    }
                    
                    # Add video name if available
                    video_names = batch_metrics.get('video_names', None)
                    if video_names is not None:
                        pred_info['video_name'] = video_names[i]
                    
                    # Add image path if available
                    if 'image_path' in batch and batch['image_path'] is not None:
                        pred_info['image_path'] = batch['image_path'][i]
                    
                    all_predictions.append(pred_info)
    
    # Compute primary metrics (video-level for video methods, frame-level for frame methods)
    level_label = "VIDEO-LEVEL" if method_level == 'video' else "FRAME-LEVEL"
    logger.info('\n' + '='*60)
    logger.info(f'{level_label} METRICS')
    logger.info('='*60)
    
    primary_metrics = metrics_calculator.compute()
    
    for metric_name, metric_value in primary_metrics.items():
        logger.info(f'{metric_name.upper()}: {metric_value:.4f}')
    
    # Use correct key name based on method level
    metrics_key = 'video_level' if method_level == 'video' else 'frame_level'
    misclassified_key = 'video_misclassified' if method_level == 'video' else 'frame_misclassified'
    
    results = {
        metrics_key: primary_metrics,
        'method_level': method_level,
        'predictions': all_predictions if args.save_predictions else []
    }
    
    # Compute video-level aggregated metrics (only for frame-level methods when --video-level requested)
    if args.video_level and method_level == 'frame' and len(metrics_calculator.all_video_names) > 0:
        logger.info('\n' + '='*60)
        logger.info(f'VIDEO-LEVEL METRICS ({args.aggregation})')
        logger.info('='*60)
        
        video_metrics = metrics_calculator.compute_video_level(
            aggregation=args.aggregation,
            dataset_name=dataset_name
        )
        
        for metric_name, metric_value in video_metrics.items():
            logger.info(f'{metric_name.upper()}: {metric_value:.4f}')
        
        results['video_level'] = video_metrics
        
        # Get video-level misclassified samples
        video_misclassified = metrics_calculator.get_video_level_misclassified_samples(
            aggregation=args.aggregation,
            dataset_name=dataset_name
        )
        
        if len(video_misclassified) > 0:
            logger.info('\n' + '='*60)
            logger.info(f'VIDEO-LEVEL MISCLASSIFIED SAMPLES: {len(video_misclassified)}')
            logger.info('='*60)
            
            for i, sample in enumerate(video_misclassified[:5]):
                logger.info(f"Video {i+1}: {sample['video_id']}")
                logger.info(f"  True={sample['true_label']}, Pred={sample['predicted_label']}, "
                           f"Prob={sample.get('avg_probability', 0):.4f}")
                if 'method' in sample:
                    logger.info(f"  Method: {sample['method']}")
                if 'frame_predictions' in sample:
                    logger.info(f"  Frame votes: Real={sample['frame_predictions']['real']}, "
                               f"Fake={sample['frame_predictions']['fake']}")
            
            if len(video_misclassified) > 5:
                logger.info(f'... and {len(video_misclassified) - 5} more')
            
            results['video_misclassified'] = video_misclassified
    
    # Get misclassified samples
    misclassified = metrics_calculator.get_misclassified_samples()
    
    if len(misclassified) > 0:
        sample_label = "Video" if method_level == 'video' else "Frame"
        logger.info('\n' + '='*60)
        logger.info(f'{level_label} MISCLASSIFIED SAMPLES: {len(misclassified)}')
        logger.info('='*60)
        
        for i, sample in enumerate(misclassified[:5]):
            logger.info(f"{sample_label} {i+1}: True={sample['true_label']}, "
                       f"Pred={sample['predicted_label']}, "
                       f"Prob={sample['probability']:.4f}")
            if 'video_name' in sample and sample['video_name']:
                logger.info(f"  Video: {sample['video_name']}")
            if 'method' in sample:
                logger.info(f"  Method: {sample['method']}")
        
        if len(misclassified) > 5:
            logger.info(f'... and {len(misclassified) - 5} more')
        
        results[misclassified_key] = misclassified
    
    return results


def save_results(results, output_dir, config_name, checkpoint_name, logger):
    """Save test results to JSON file.
    
    Args:
        results: Dictionary with test results
        output_dir: Output directory
        config_name: Name of config file (for result filename)
        checkpoint_name: Name of checkpoint file (for result filename)
        logger: Logger instance
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate filename
    config_basename = Path(config_name).stem
    checkpoint_basename = Path(checkpoint_name).stem
    
    filename = f'{config_basename}_{checkpoint_basename}.json'
    output_path = os.path.join(output_dir, filename)
    
    # Determine method level
    method_level = results.get('method_level', 'frame')
    
    # Prepare data for JSON serialization
    json_data = {
        'config': config_name,
        'checkpoint': checkpoint_name,
    }
    
    if 'predictions' in results and len(results['predictions']) > 0:
        json_data['predictions'] = results['predictions']
    
    # Primary metrics (named by actual method level)
    if 'frame_level' in results:
        json_data['frame_level_metrics'] = results['frame_level']
    if 'video_level' in results:
        json_data['video_level_metrics'] = results['video_level']
    
    # Misclassified samples (save first 10)
    if 'frame_misclassified' in results and len(results['frame_misclassified']) > 0:
        json_data['frame_misclassified_count'] = len(results['frame_misclassified'])
        json_data['frame_misclassified_samples'] = results['frame_misclassified'][:10]
    if 'video_misclassified' in results and len(results['video_misclassified']) > 0:
        json_data['video_misclassified_count'] = len(results['video_misclassified'])
        json_data['video_misclassified_samples'] = results['video_misclassified'][:10]
    
    # Save to JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f'\nResults saved to: {output_path}')


def test_single_dataset(config, args, device, dataset_name, manipulation_methods, dataset_idx=0, total_datasets=1):
    """Test on a single dataset."""
    # Update config for this specific dataset
    config['dataset']['name'] = dataset_name
    config['dataset']['manipulation_methods'] = manipulation_methods
    
    # Setup logger
    logger = setup_logger('test', log_file=None)
    logger.info('='*60)
    logger.info(f'Testing Dataset [{dataset_idx + 1}/{total_datasets}]: {dataset_name}')
    logger.info('='*60)
    logger.info(f'Config: {args.config}')
    logger.info(f'Checkpoint: {args.checkpoint}')
    logger.info(f'Device: {device}')
    logger.info(f'Manipulation methods: {manipulation_methods}')
    logger.info(f'Output directory: {args.output_dir}')
    logger.info('='*60)
    
    # Initialize WandB if enabled
    wandb_logger = None
    if not args.no_wandb:
        # Update config with test-specific WandB settings
        if 'logging' not in config:
            config['logging'] = {}
        config['logging']['use_wandb'] = True
        config['logging']['wandb_name'] = f"test_{Path(args.checkpoint).stem}"
        
        wandb_logger = WandBLogger(config=config, enabled=True)
        logger.info('WandB logging enabled')
    
    # Create dataloader (only test set)
    logger.info('Creating test dataloader...')
    dataloaders = create_dataloaders(config)
    test_loader = dataloaders.get('test')
    
    if test_loader is None:
        raise ValueError('Test dataloader is None. Check your config file.')
    
    logger.info(f'Test dataset size: {len(test_loader.dataset)}')
    
    # Build adapter (model)
    # For cross-domain testing, the checkpoint may have been trained on a different dataset
    # with different manipulation methods (e.g., UCF's head_spe depends on method count).
    # Use the training config from the checkpoint to build the model with correct architecture.
    logger.info('Building model adapter...')
    adapter_name = config.get('method')
    logger.info(f"Using adapter: {adapter_name}")
    
    # Peek into checkpoint to get training config for model construction
    checkpoint_peek = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    train_config = checkpoint_peek.get('config', None)
    if train_config and train_config.get('dataset', {}).get('manipulation_methods') != config.get('dataset', {}).get('manipulation_methods'):
        # Cross-domain: use training config's dataset.manipulation_methods for model construction
        build_config = copy.deepcopy(config)
        build_config['dataset']['manipulation_methods'] = train_config['dataset']['manipulation_methods']
        logger.info(f"Cross-domain detected: building model with training methods {train_config['dataset']['manipulation_methods']}")
        adapter = ADAPTER.get(adapter_name)(build_config)
    else:
        adapter = ADAPTER.get(adapter_name)(config)
    del checkpoint_peek
    adapter = adapter.to(device)
    
    # Load checkpoint
    checkpoint_info = load_checkpoint(args.checkpoint, adapter, device, logger)
    
    # Get dataset name for video ID generation strategy
    dataset_name = config.get('dataset', {}).get('name', '')
    logger.info(f"Dataset: {dataset_name}")
    
    # Get aggregation method: command line arg takes priority over config
    if not hasattr(args, 'aggregation') or args.aggregation is None:
        args.aggregation = config.get('evaluation', {}).get('aggregation_method', 'majority_vote')
    logger.info(f"Video aggregation method: {args.aggregation}")
    
    # Get method level from config (frame or video)
    method_level = config.get('level', 'frame')
    
    # Run testing
    results = test(
        adapter=adapter,
        dataloader=test_loader,
        device=device,
        logger=logger,
        args=args,
        dataset_name=dataset_name,
        method_level=method_level
    )
    
    # Create dataset-specific output directory
    dataset_output_dir = os.path.join(args.output_dir, dataset_name)
    
    # Save results
    save_results(
        results=results,
        output_dir=dataset_output_dir,
        config_name=args.config,
        checkpoint_name=args.checkpoint,
        logger=logger
    )
    
    # Log to WandB
    if wandb_logger is not None:
        # Log frame-level metrics
        wandb_logger.log_metrics(results['frame_level'], prefix='test_frame/')
        
        # Log video-level metrics
        if 'video_level' in results:
            wandb_logger.log_metrics(results['video_level'], prefix='test_video/')
        
        # Log frame-level misclassified samples
        if 'frame_misclassified' in results and len(results['frame_misclassified']) > 0:
            wandb_logger.log_misclassified_samples(
                misclassified=results['frame_misclassified'], 
                max_samples=50,
                level='frame'
            )
        
        # Log video-level misclassified samples  
        if 'video_misclassified' in results and len(results['video_misclassified']) > 0:
            wandb_logger.log_misclassified_samples(
                misclassified=results['video_misclassified'], 
                max_samples=50,
                level='video'
            )
        
        wandb_logger.finish()
    
    logger.info('\n' + '='*60)
    logger.info(f'Testing on {dataset_name} completed!')
    logger.info('='*60)
    
    return {
        'dataset_name': dataset_name,
        'results': results,
        'output_dir': dataset_output_dir
    }


def main():
    """Main testing function - supports multiple datasets."""
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Resolve checkpoint path relative to project root
    if not os.path.isabs(args.checkpoint):
        args.checkpoint = resolve_path(args.checkpoint)
    
    # Override batch size if specified
    if args.batch_size is not None:
        if 'evaluation' not in config:
            config['evaluation'] = {}
        config['evaluation']['batch_size'] = args.batch_size
    
    # Set random seed
    set_seed(config.get('seed', 42))
    
    # Get device
    device = get_device(args.device if args.device else config)
    
    # Check if multiple datasets are specified
    dataset_config = config['dataset']
    dataset_names = dataset_config.get('name')
    manipulation_methods_list = dataset_config.get('manipulation_methods')
    
    # Convert to list if single dataset
    if isinstance(dataset_names, str):
        dataset_names = [dataset_names]
    if manipulation_methods_list and isinstance(manipulation_methods_list[0], str):
        # Single dataset case: methods are flat list
        manipulation_methods_list = [manipulation_methods_list]
    
    # Validate configuration
    if len(dataset_names) != len(manipulation_methods_list):
        raise ValueError(
            f"Number of datasets ({len(dataset_names)}) must match "
            f"number of manipulation_methods lists ({len(manipulation_methods_list)})"
        )
    
    print("=" * 60)
    print(f"Starting testing for {len(dataset_names)} dataset(s)")
    print("=" * 60)
    
    # Store results for all datasets
    all_results = []
    
    # Test on each dataset
    for idx, (dataset_name, manipulation_methods) in enumerate(zip(dataset_names, manipulation_methods_list)):
        print(f"\n{'='*60}")
        print(f"Processing dataset {idx + 1}/{len(dataset_names)}: {dataset_name}")
        print(f"Manipulation methods: {manipulation_methods}")
        print(f"{'='*60}\n")
        
        # Create dataset-specific config (deep copy to avoid cross-pollution)
        dataset_specific_config = copy.deepcopy(config)
        
        # Test on this dataset
        try:
            result = test_single_dataset(
                config=dataset_specific_config,
                args=args,
                device=device,
                dataset_name=dataset_name,
                manipulation_methods=manipulation_methods,
                dataset_idx=idx,
                total_datasets=len(dataset_names)
            )
            all_results.append(result)
            
            print(f"\n{'='*60}")
            print(f"[OK] Dataset {dataset_name} testing completed successfully!")
            mlevel = result['results'].get('method_level', 'frame')
            level_str = 'Video-level' if mlevel == 'video' else 'Frame-level'
            metrics_key = 'video_level' if mlevel == 'video' else 'frame_level'
            if metrics_key in result['results']:
                primary_auc = result['results'][metrics_key].get('auc', 0)
                print(f"  {level_str} AUC: {primary_auc:.4f}")
            # For frame-level methods with --video-level aggregation
            if mlevel == 'frame' and 'video_level' in result['results']:
                video_auc = result['results']['video_level'].get('video_auc', 0)
                print(f"  Video-level (aggregated) AUC: {video_auc:.4f}")
            print(f"  Results saved to: {result['output_dir']}")
            print(f"{'='*60}\n")
            
        except Exception as e:
            print(f"\n{'='*60}")
            print(f"[FAIL] Error testing on dataset {dataset_name}:")
            print(f"  {str(e)}")
            print(f"{'='*60}\n")
            import traceback
            traceback.print_exc()
            continue
    
    # Print summary
    print("\n" + "=" * 60)
    print("TESTING SUMMARY")
    print("=" * 60)
    for result in all_results:
        print(f"Dataset: {result['dataset_name']}")
        mlevel = result['results'].get('method_level', 'frame')
        level_str = 'Video-level' if mlevel == 'video' else 'Frame-level'
        metrics_key = 'video_level' if mlevel == 'video' else 'frame_level'
        if metrics_key in result['results']:
            primary_auc = result['results'][metrics_key].get('auc', 0)
            print(f"  {level_str} AUC: {primary_auc:.4f}")
        if mlevel == 'frame' and 'video_level' in result['results']:
            video_auc = result['results']['video_level'].get('video_auc', 0)
            print(f"  Video-level (aggregated) AUC: {video_auc:.4f}")
        print(f"  Results: {result['output_dir']}")
        print()
    print(f"Total datasets tested: {len(all_results)}/{len(dataset_names)}")
    print("=" * 60)


if __name__ == '__main__':
    main()
