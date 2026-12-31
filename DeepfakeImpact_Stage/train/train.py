"""
Enhanced Training Script for Gen_Deepfake Benchmark.

Features:
1. WandB integration for experiment tracking
2. Enhanced metrics with video-level aggregation
3. Detailed logging of predictions and misclassified samples
4. Support for both frame-level and video-level methods
"""

import os
import sys
import copy
import argparse
import warnings
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from datetime import datetime

# Suppress pydantic warnings from transformers/huggingface libraries
warnings.filterwarnings('ignore', category=UserWarning, module='pydantic')

from utils import (
    load_config,
    set_seed,
    get_device,
    setup_logger,
    save_checkpoint,
    AverageMeter,
    get_lr,
    find_project_root,
    resolve_path
)
from utils.wandb_logger import WandBLogger
from dataset.factory import create_dataloaders
from adapters.registry import ADAPTER
from metrics.enhanced_metrics import MetricsCalculator
from optimizers import get_optimizer, configure_optimizer_params
from schedulers import get_scheduler

# Internal parameter: print accumulated training metrics every N iterations.
# Set to None or 0 to disable and only print metrics at epoch end.
_EVAL_INTERVAL = 100


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train deepfake detection models')
    parser.add_argument('--config', type=str, required=True, 
                       help='Path to config file')
    parser.add_argument('--resume', type=str, default=None, 
                       help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cpu, cuda, cuda:0, etc.)')
    parser.add_argument('--no-wandb', action='store_true',
                       help='Disable WandB logging')
    parser.add_argument('--video-level', action='store_true',
                       help='Enable video-level evaluation during test (for frame-level methods)')
    parser.add_argument('--aggregation', type=str, default=None,
                       choices=['majority_vote', 'average_prob'],
                       help='Video-level aggregation strategy for frame-level methods (overrides config)')
    return parser.parse_args()


def train_one_epoch(adapter, dataloader, optimizer, device, epoch, logger, 
                    wandb_logger=None, accumulation_steps=1, config=None):
    """Train for one epoch."""
    adapter.train()
    
    # Debug mode: limit number of batches
    debug_config = (config or {}).get('debug', {})
    debug_enabled = debug_config.get('enabled', False)
    max_batches = debug_config.get('max_batches', 10) if debug_enabled else None
    
    # Set epoch for methods that need it (like DCL with warmup)
    if hasattr(adapter, 'set_epoch'):
        adapter.set_epoch(epoch)
    
    loss_meter = AverageMeter()
    metrics_calculator = MetricsCalculator(metrics_list=['acc','auc'])
    
    # Get device keys from adapter
    device_keys = adapter.get_device_keys()
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    
    for batch_idx, batch in enumerate(pbar):
        
        # Debug mode: break early after max_batches
        if max_batches is not None and batch_idx >= max_batches:
            logger.info(f'[Debug] Stopping training early after {max_batches} batches')
            break
        
        for key in device_keys:
            if key in batch and batch[key] is not None:
                batch[key] = batch[key].to(device)
        
        # Forward
        pred_dict = adapter.forward(batch)
        overall_loss, loss_dict = adapter.get_losses(batch, pred_dict)
        loss = overall_loss / accumulation_steps
        
        # Backward
        loss.backward()
        
        # Update with gradient accumulation
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        # Get metrics from adapter
        batch_metrics = adapter.get_train_metrics(batch, pred_dict)
        
        # Update metrics calculator
        metrics_calculator.update(
            predictions=batch_metrics['predictions'],
            labels=batch_metrics['labels'],
            probabilities=batch_metrics['probabilities']
        )
        
        # Update meters
        batch_size = batch_metrics['batch_size']
        loss_meter.update(loss.item() * accumulation_steps, batch_size)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'lr': f'{get_lr(optimizer):.6f}'
        })

        # Periodically print accumulated metrics within an epoch.
        if _EVAL_INTERVAL and (batch_idx + 1) % _EVAL_INTERVAL == 0:
            interim_metrics = metrics_calculator.compute()
            logger.info(
                f'[Epoch {epoch} iter {batch_idx+1}/{len(dataloader)}] '
                f'loss={loss_meter.avg:.4f}, '
                + ', '.join(f'{k}={v:.4f}' for k, v in interim_metrics.items())
            )
        
        # Log to WandB (use global step for consistency)
        if wandb_logger is not None and batch_idx % 100 == 0:
            global_step = epoch * len(dataloader) + batch_idx
            wandb_logger.log_metrics({
                'batch_loss': loss.item() * accumulation_steps,
                'learning_rate': get_lr(optimizer)
            }, step=global_step, prefix='train/')
    
    # Compute epoch metrics
    epoch_metrics = metrics_calculator.compute()
    print(epoch_metrics)
    epoch_metrics['loss'] = loss_meter.avg
    
    # Log epoch metrics to WandB (use global step at end of epoch)
    if wandb_logger is not None:
        global_step = (epoch + 1) * len(dataloader)
        wandb_logger.log_metrics(epoch_metrics, step=global_step, prefix='train_epoch/')
    
    return epoch_metrics


def validate(adapter, dataloader, device, logger, wandb_logger=None, epoch=None, mode='val', dataset_name='', config=None, args=None):
    """Validate the model."""
    if dataloader is None:
        return {}
    
    adapter.eval()
    
    loss_meter = AverageMeter()
    metrics_calculator = MetricsCalculator(metrics_list=['acc', 'auc', 'eer', 'ap'])
    
    # Get device keys from adapter
    device_keys = adapter.get_device_keys()
    
    # Debug mode: limit number of batches
    debug_config = (config or {}).get('debug', {})
    debug_enabled = debug_config.get('enabled', False)
    max_batches = debug_config.get('max_batches', 10) if debug_enabled else None
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f'{mode.capitalize()}')):
            
            # Debug mode: break early after max_batches
            if max_batches is not None and batch_idx >= max_batches:
                logger.info(f'[Debug] Stopping {mode} early after {max_batches} batches')
                break
            
            # Move to device using adapter's device keys
            for key in device_keys:
                if key in batch and batch[key] is not None:
                    batch[key] = batch[key].to(device)
             
            # Forward
            pred_dict = adapter.forward(batch, inference=True)
            overall_loss, loss_dict = adapter.get_losses(batch, pred_dict)
            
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
            
            batch_size = batch_metrics['batch_size']
            loss_meter.update(overall_loss.item(), batch_size)
    
    # Get method level to determine metric type
    method_level = config.get('level', 'frame')  # Get method level: 'frame' or 'video'
    
    # Compute metrics
    frame_metrics = metrics_calculator.compute()
    frame_metrics['loss'] = loss_meter.avg
    
    # Log results with correct level label
    level_label = "Video-level" if method_level == 'video' else "Frame-level"
    logger.info(f'{mode.capitalize()} ({level_label}) - Loss: {frame_metrics["loss"]:.4f}, '
               f'Acc: {frame_metrics["acc"]:.4f}, AUC: {frame_metrics["auc"]:.4f}, '
               f'EER: {frame_metrics["eer"]:.4f}, AP: {frame_metrics["ap"]:.4f}')
    
    # Compute video-level metrics if applicable (for frame-level methods)
    video_metrics = {}
    
    # Only compute video-level aggregated metrics for test mode when explicitly requested
    # This is for frame-level methods that need to aggregate frame predictions to video level
    if mode == 'test' and args and args.video_level and method_level == 'frame':
        # Get aggregation method: command line args > config > default
        if args.aggregation:
            aggregation_method = args.aggregation
        else:
            aggregation_method = config.get('evaluation', {}).get('aggregation_method', 'majority_vote')
        
        if len(metrics_calculator.all_video_names) > 0:
            video_metrics = metrics_calculator.compute_video_level(
                aggregation=aggregation_method,
                dataset_name=dataset_name
            )
            
            logger.info(f'{mode.capitalize()} (Video-level aggregated, {aggregation_method}) - '
                       f'Acc: {video_metrics.get("video_acc", 0):.4f}, '
                       f'AUC: {video_metrics.get("video_auc", 0):.4f}, '
                       f'EER: {video_metrics.get("video_eer", 0):.4f}, '
                       f'AP: {video_metrics.get("video_ap", 0):.4f}')
        else:
            logger.warning(f'{mode.capitalize()} - Video-level requested but video names not available in dataset')
    
    # Get misclassified samples
    misclassified = metrics_calculator.get_misclassified_samples()
    
    if len(misclassified) > 0:
        logger.info(f'{mode.capitalize()} - Misclassified samples: {len(misclassified)}')
        
        # Save detailed misclassified samples to local file
        if hasattr(logger, 'handlers') and len(logger.handlers) > 0:
            # Get log directory from logger's file handler
            log_file = None
            for handler in logger.handlers:
                if hasattr(handler, 'baseFilename'):
                    log_file = handler.baseFilename
                    break
            
            if log_file:
                log_dir = os.path.dirname(log_file)
                # Extract timestamp from log filename (e.g., train_20251110_143025.log)
                log_filename = os.path.basename(log_file)
                timestamp_match = log_filename.replace('train_', '').replace('.log', '')
                
                # Save misclassified samples to CSV
                import csv
                csv_path = os.path.join(log_dir, f'misclassified_{mode}_{timestamp_match}.csv')
                
                # Check if file exists to determine if we need to write header
                file_exists = os.path.exists(csv_path)
                
                with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                    fieldnames = ['epoch', 'index', 'video_name', 'method', 'true_label', 'predicted_label', 'prob_real', 'prob_fake']
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    
                    if not file_exists:
                        writer.writeheader()
                    
                    for sample in misclassified:
                        probs = sample.get('probabilities', [0.0, 0.0])
                        writer.writerow({
                            'epoch': epoch if epoch is not None else 'N/A',
                            'index': sample.get('index', 'N/A'),
                            'video_name': sample.get('video_name', 'N/A'),
                            'method': sample.get('method', 'N/A'),
                            'true_label': sample.get('true_label', 'N/A'),
                            'predicted_label': sample.get('predicted_label', 'N/A'),
                            'prob_real': f"{probs[0]:.4f}" if len(probs) > 0 else 'N/A',
                            'prob_fake': f"{probs[1]:.4f}" if len(probs) > 1 else 'N/A'
                        })
                
                logger.info(f'Saved misclassified samples to {csv_path}')
    
    # Log to WandB (use consistent global step)
    if wandb_logger is not None and epoch is not None:
        # Calculate global step for validation/test (after training batches)
        # Assume train_loader length is available in config or passed
        train_batches = config.get('_train_batches', 1000)  # Will be set during training
        global_step = (epoch + 1) * train_batches
        
        # Log frame-level metrics
        wandb_logger.log_metrics(frame_metrics, step=global_step, prefix=f'{mode}_frame/')
        
        # Log video-level metrics
        if video_metrics:
            wandb_logger.log_metrics(video_metrics, step=global_step, prefix=f'{mode}_video/')
        
        # Log misclassified samples
        if len(misclassified) > 0:
            wandb_logger.log_misclassified_samples(misclassified, max_samples=20, step=global_step)
        
        # Log confusion matrix and ROC curve
        if len(metrics_calculator.all_probabilities) > 0:
            preds_np = np.array(metrics_calculator.all_predictions)
            labels_np = np.array(metrics_calculator.all_labels)
            probs_np = np.array(metrics_calculator.all_probabilities)
            
            wandb_logger.log_confusion_matrix(preds_np, labels_np, step=global_step)
            wandb_logger.log_roc_curve(probs_np, labels_np, step=global_step)
            
            # Log probability histogram
            wandb_logger.log_histogram(probs_np, f'{mode}_probabilities', step=global_step)
    
    # Combine all metrics
    all_metrics = {**frame_metrics, **video_metrics}
    all_metrics['num_misclassified'] = len(misclassified)
    
    return all_metrics


def train_single_dataset(config, args, project_root, device, dataset_idx=0, total_datasets=1):
    """Train on a single dataset."""
    # Get dataset configuration
    dataset_config = config['dataset']
    dataset_name = dataset_config['name']
    manipulation_methods = dataset_config['manipulation_methods']
    
    # Create unified timestamp for this dataset's training session
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Setup logger - resolve log_dir relative to project root
    log_dir = config.get('logging', {}).get('log_dir', './train/logs')
    log_dir = resolve_path(log_dir, project_root)
    
    # Create dataset-specific log directory
    dataset_log_dir = os.path.join(log_dir, dataset_name)
    os.makedirs(dataset_log_dir, exist_ok=True)
    
    log_file = os.path.join(dataset_log_dir, f'train_{timestamp}.log')
    logger = setup_logger('training', log_file=log_file)
    
    # Initialize WandB with dataset-specific run name
    use_wandb = not args.no_wandb
    wandb_config = config.copy()
    if 'logging' in wandb_config and 'wandb_name' in wandb_config['logging']:
        wandb_config['logging']['wandb_name'] = f"{wandb_config['logging']['wandb_name']}_{dataset_name}"
    wandb_logger = WandBLogger(wandb_config, enabled=use_wandb)
    
    logger.info("=" * 80)
    logger.info(f"Training Dataset [{dataset_idx + 1}/{total_datasets}]: {dataset_name}")
    logger.info(f"Training session timestamp: {timestamp}")
    logger.info(f"Project root: {project_root}")
    logger.info(f"Log directory: {dataset_log_dir}")
    logger.info(f"Training {config.get('method', 'unknown')} on {device}")
    logger.info(f"Manipulation methods: {manipulation_methods}")
    logger.info("=" * 80)
    
    # Create dataloaders
    logger.info("Creating dataloaders...")
    dataloaders = create_dataloaders(config)
    train_loader = dataloaders.get('train')
    val_loader = dataloaders.get('val')
    test_loader = dataloaders.get('test')
    
    if train_loader is None:
        raise ValueError("Train dataloader could not be created")
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader) if val_loader else 0}")
    logger.info(f"Test batches: {len(test_loader) if test_loader else 0}")
    
    # Allow adapter to adjust config based on dataset (e.g. dynamic forgery_num)
    adapter_name = config.get('method', config.get('adapter_name', 'stil'))
    adapter_cls = ADAPTER.get(adapter_name)
    if hasattr(adapter_cls, 'adjust_config'):
        adapter_cls.adjust_config(config, dataloaders)
    
    # Get method name for checkpoint naming
    method_name = config.get('method', config.get('adapter_name', 'unknown'))
    
    # Define checkpoint paths using unified timestamp
    best_model_path = os.path.join(dataset_log_dir, f'best_{method_name}_{dataset_name}_{timestamp}.pth')
    
    # Create adapter
    logger.info(f"Building adapter: {adapter_name}")
    adapter = adapter_cls(config)
    adapter = adapter.to(device)
    
    # Verify all components are on the correct device
    logger.info(f"Model moved to device: {device}")
    if hasattr(adapter, 'model'):
        logger.info(f"  Main model device: {next(adapter.model.parameters()).device}")
    if hasattr(adapter, 'criterion') and isinstance(adapter.criterion, nn.Module):
        adapter.criterion = adapter.criterion.to(device)
        logger.info(f"  Criterion moved to: {device}")
    
    num_params = sum(p.numel() for p in adapter.parameters())
    num_trainable = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,} total, {num_trainable:,} trainable")
    
    # Watch model with WandB
    if wandb_logger.enabled:
        wandb_logger.watch_model(adapter, log_freq=100)
    
    # Create optimizer
    logger.info("Creating optimizer...")
    optimizer_config = config['training']['optimizer']
    
    if optimizer_config.get('use_param_groups', False):
        parameters = configure_optimizer_params(adapter, optimizer_config)
        logger.info("Using parameter groups with different learning rates")
    else:
        parameters = adapter.parameters()
    
    optimizer = get_optimizer(parameters, optimizer_config)
    logger.info(f"Optimizer: {optimizer_config['type']}")
    
    # Create learning rate scheduler
    scheduler_config = config['training'].get('scheduler', {})
    scheduler = get_scheduler(optimizer, scheduler_config)
    if scheduler:
        logger.info(f"Scheduler: {scheduler_config.get('type', 'none')}")
    
    # Resume from checkpoint
    # Priority: --resume CLI arg > config checkpoint.resume > no resume
    start_epoch = 0
    best_auc = 0.0
    
    resume_path = args.resume or config.get('checkpoint', {}).get('resume', None)
    if resume_path:
        # Resolve relative path
        if not os.path.isabs(resume_path):
            resume_path = os.path.join(project_root, resume_path)
        
        if not os.path.exists(resume_path):
            logger.warning(f"Resume checkpoint not found: {resume_path}, training from scratch")
        else:
            logger.info(f"Resuming from checkpoint: {resume_path}")
            checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
            
            # Load model weights
            if 'model_state_dict' in checkpoint:
                adapter.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                adapter.load_state_dict(checkpoint['state_dict'])
            else:
                # Assume the checkpoint is a raw state_dict
                adapter.load_state_dict(checkpoint)
                logger.warning("Checkpoint has no 'model_state_dict' key, loaded as raw state_dict. "
                             "Optimizer/scheduler states not available, training from epoch 0.")
                checkpoint = {}  # Prevent further key lookups
            
            # Load optimizer state
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            else:
                logger.warning("No optimizer state in checkpoint, optimizer starts fresh")
            
            # Resume epoch
            if 'epoch' in checkpoint:
                start_epoch = checkpoint['epoch'] + 1
                logger.info(f"Resuming from epoch {start_epoch}")
            else:
                logger.warning("No epoch info in checkpoint, starting from epoch 0")
            
            # Resume best AUC
            best_auc = checkpoint.get('best_auc', 0.0)
            
            # Resume scheduler state
            if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            elif scheduler and start_epoch > 0:
                # Scheduler state not saved but we're resuming from a later epoch.
                # Step the scheduler to catch up (so LR matches the resumed epoch).
                logger.warning(f"No scheduler state in checkpoint, stepping scheduler {start_epoch} times to catch up")
                for _ in range(start_epoch):
                    scheduler.step()
    
    # Training loop
    num_epochs = config['training']['num_epochs']
    save_ckpt = config['training'].get('save_ckpt', True)
    save_epoch = config['training'].get('save_epoch', 5)
    save_best = config.get('checkpoint', {}).get('save_best', True)
    accumulation_steps = config['training'].get('accumulation_steps', 1)
    
    # Store train_loader length for WandB step calculation
    config['_train_batches'] = len(train_loader)
    
    # Inform adapter of actual batches per epoch (needed by UIA-ViT for MVG/PCL timing)
    if hasattr(adapter, '_batch_per_epoch'):
        adapter.batch_per_epoch = len(train_loader)
    
    logger.info("=" * 80)
    logger.info(f"Starting training for {num_epochs} epochs (from epoch {start_epoch})...")
    if start_epoch > 0:
        logger.info(f"Resumed from epoch {start_epoch}, best AUC so far: {best_auc:.4f}")
    if save_ckpt:
        logger.info(f"Checkpoint saving: every {save_epoch} epochs" if save_epoch <= num_epochs else "Checkpoint saving: disabled (save_epoch > num_epochs)")
    else:
        logger.info("Checkpoint saving: disabled (save_ckpt=false), only best model will be saved")
    logger.info(f"Best model will be saved to: {best_model_path}")
    logger.info("=" * 80)
    
    for epoch in range(start_epoch, num_epochs):
        # Train
        train_metrics = train_one_epoch(
            adapter, train_loader, optimizer, device, 
            epoch, logger, wandb_logger, accumulation_steps, config=config
        )
        
        # Validate
        val_metrics = validate(adapter, val_loader, device, logger, wandb_logger, epoch, mode='val', dataset_name=dataset_name, config=config, args=args)
        
        # Update scheduler
        if scheduler is not None:
            scheduler.step()
        
        # Save checkpoint periodically (only if save_ckpt=true and save_epoch <= num_epochs)
        if save_ckpt and save_epoch <= num_epochs and (epoch + 1) % save_epoch == 0:
            checkpoint_path = os.path.join(dataset_log_dir, f'checkpoint_{method_name}_{dataset_name}_epoch{epoch+1}_{timestamp}.pth')
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': adapter.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'best_auc': best_auc,
                'config': config
            }, checkpoint_path)
            logger.info(f"Saved checkpoint to {checkpoint_path}")
        
        # Save best model (overwrite previous best model using same filename)
        current_auc = val_metrics.get('auc', val_metrics.get('video_auc', 0))
        if save_best and current_auc > best_auc:
            best_auc = current_auc
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': adapter.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'best_auc': best_auc,
                'val_metrics': val_metrics,
                'config': config
            }, best_model_path)
            logger.info(f"Saved best model (AUC: {best_auc:.4f}) to {best_model_path}")
            
            # Log best model to WandB - DISABLED (only save locally, not upload)
            # if wandb_logger.enabled:
            #     wandb_logger.log_model_checkpoint(best_model_path, aliases=['best'])
    
    # Final test evaluation
    if test_loader is not None:
        logger.info("=" * 80)
        logger.info("Running final test evaluation...")
        logger.info("=" * 80)
        
        # Load best model if it exists
        if os.path.exists(best_model_path):
            logger.info(f"Loading best model from {best_model_path}")
            best_checkpoint = torch.load(best_model_path, map_location=device)
            adapter.load_state_dict(best_checkpoint['model_state_dict'])
            logger.info(f"Loaded best model from epoch {best_checkpoint['epoch']} with AUC {best_checkpoint['best_auc']:.4f}")
        else:
            logger.warning(f"Best model not found at {best_model_path}, using current model")
        
        # Test
        test_metrics = validate(adapter, test_loader, device, logger, wandb_logger, 
                               epoch=num_epochs, mode='test', dataset_name=dataset_name, config=config, args=args)
        
        logger.info("=" * 80)
        logger.info("Test Results:")
        for key, value in test_metrics.items():
            logger.info(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
        logger.info("=" * 80)
    
    # Finish WandB
    wandb_logger.finish()
    
    return {
        'dataset_name': dataset_name,
        'best_auc': best_auc,
        'best_model_path': best_model_path,
        'log_dir': dataset_log_dir
    }


def main():
    """Main training function - supports multiple datasets."""
    # Parse arguments
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Find project root
    project_root = find_project_root()
    
    # Setup CUDA environment early
    from utils import setup_cuda_environment
    device_str = args.device if args.device else None
    if device_str is None and 'device' in config:
        device_config = config['device']
        if device_config.get('cuda', True) and torch.cuda.is_available():
            gpu_id = device_config.get('gpu_ids', [0])[0]
            device_str = f'cuda:{gpu_id}'
    setup_cuda_environment(device_str, verbose=True)
    
    # Setup
    set_seed(config.get('seed', 42))
    device = get_device(args.device or config)
    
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
    
    print("=" * 80)
    print(f"Starting training for {len(dataset_names)} dataset(s)")
    print("=" * 80)
    
    # Store results for all datasets
    all_results = []
    
    # Train on each dataset
    for idx, (dataset_name, manipulation_methods) in enumerate(zip(dataset_names, manipulation_methods_list)):
        print(f"\n{'='*80}")
        print(f"Processing dataset {idx + 1}/{len(dataset_names)}: {dataset_name}")
        print(f"Manipulation methods: {manipulation_methods}")
        print(f"{'='*80}\n")
        
        # Create dataset-specific config (deep copy to avoid cross-pollution)
        dataset_specific_config = copy.deepcopy(config)
        dataset_specific_config['dataset']['name'] = dataset_name
        dataset_specific_config['dataset']['manipulation_methods'] = manipulation_methods
        
        # Train on this dataset
        try:
            result = train_single_dataset(
                config=dataset_specific_config,
                args=args,
                project_root=project_root,
                device=device,
                dataset_idx=idx,
                total_datasets=len(dataset_names)
            )
            all_results.append(result)
            
            print(f"\n{'='*80}")
            print(f"[OK] Dataset {dataset_name} completed successfully!")
            print(f"  Best AUC: {result['best_auc']:.4f}")
            print(f"  Model saved to: {result['best_model_path']}")
            print(f"{'='*80}\n")
            
        except Exception as e:
            print(f"\n{'='*80}")
            print(f"[FAIL] Error training on dataset {dataset_name}:")
            print(f"  {str(e)}")
            print(f"{'='*80}\n")
            import traceback
            traceback.print_exc()
            continue
    
    # Print summary
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    for result in all_results:
        print(f"Dataset: {result['dataset_name']}")
        print(f"  Best AUC: {result['best_auc']:.4f}")
        print(f"  Model: {result['best_model_path']}")
        print(f"  Logs: {result['log_dir']}")
        print()
    print(f"Total datasets trained: {len(all_results)}/{len(dataset_names)}")
    print("=" * 80)


if __name__ == '__main__':
    main()
