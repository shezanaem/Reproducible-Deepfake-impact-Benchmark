"""Optimizer factory for training."""

import torch
from torch.optim import SGD, Adam, AdamW, RMSprop


def get_optimizer(parameters, config):
    """Create optimizer from config.
    
    Args:
        parameters: Model parameters to optimize.
        config (dict): Optimizer configuration with following keys:
            - type: Optimizer type ('sgd', 'adam', 'adamw', 'rmsprop')
            - lr: Learning rate
            - weight_decay: Weight decay (L2 penalty)
            - momentum: Momentum factor (for SGD, RMSprop)
            - betas: Betas for Adam optimizers
            - eps: Epsilon for numerical stability
    
    Returns:
        torch.optim.Optimizer: Configured optimizer.
    """
    optimizer_type = config.get('type', 'adam').lower()
    # ensure float conversion
    # ensure float conversion
    
    if optimizer_type == 'sgd':
        momentum = float(config.get('momentum', 0.9))
        nesterov = config.get('nesterov', True)
        return SGD(
            parameters,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov
        )
    
    elif optimizer_type == 'adam':
        betas = config.get('betas', (0.9, 0.999))
        # ensure betas is tuple of float type
        if isinstance(betas, (list, tuple)):
            betas = tuple(float(b) for b in betas)
        eps = float(config.get('eps', 1e-8))
        return Adam(
            parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )
    
    elif optimizer_type == 'adamw':
        betas = config.get('betas', (0.9, 0.999))
        # ensure betas is tuple of float type
        if isinstance(betas, (list, tuple)):
            betas = tuple(float(b) for b in betas)
        eps = float(config.get('eps', 1e-8))
        return AdamW(
            parameters,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )
    
    elif optimizer_type == 'rmsprop':
        momentum = float(config.get('momentum', 0.9))
        alpha = float(config.get('alpha', 0.99))
        eps = float(config.get('eps', 1e-8))
        return RMSprop(
            parameters,
            lr=lr,
            momentum=momentum,
            alpha=alpha,
            eps=eps,
            weight_decay=weight_decay
        )
    
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")


def configure_optimizer_params(model, config):
    """Configure parameter groups with different learning rates.
    
    This function allows setting different learning rates for different
    parts of the model, e.g., backbone vs. classifier.
    
    Args:
        model: PyTorch model.
        config (dict): Configuration with following keys:
            - backbone_lr_mult: Learning rate multiplier for backbone (default: 1.0)
            - classifier_lr_mult: Learning rate multiplier for classifier (default: 1.0)
    
    Returns:
        list: List of parameter groups.
    """
    backbone_lr_mult = float(config.get('backbone_lr_mult', 1.0))
    classifier_lr_mult = float(config.get('classifier_lr_mult', 1.0))
    base_lr = float(config.get('lr', 0.0001))
    
    # Separate backbone and classifier parameters
    backbone_params = []
    classifier_params = []
    other_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        if 'backbone' in name or 'encoder' in name:
            backbone_params.append(param)
        elif 'classifier' in name or 'fc' in name or 'head' in name:
            classifier_params.append(param)
        else:
            other_params.append(param)
    
    # Create parameter groups
    param_groups = []
    
    if backbone_params:
        param_groups.append({
            'params': backbone_params,
            'lr': base_lr * backbone_lr_mult
        })
    
    if classifier_params:
        param_groups.append({
            'params': classifier_params,
            'lr': base_lr * classifier_lr_mult
        })
    
    if other_params:
        param_groups.append({
            'params': other_params,
            'lr': base_lr
        })
    
    return param_groups if param_groups else model.parameters()
