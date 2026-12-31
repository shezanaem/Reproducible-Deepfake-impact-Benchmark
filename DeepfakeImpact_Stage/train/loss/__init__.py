"""
Loss functions package.
"""

from .cross_entropy import CrossEntropyLoss, BCELoss
from .dcl_loss import DCLLoss, IntraInstanceLoss, InterInstanceLoss, create_dcl_loss
from .ucf_loss import UCFLoss, ContrastiveRegularizationLoss, create_ucf_loss
from .consistency_loss import ConsistencyLoss, create_consistency_loss
from .l1_loss import L1Loss, MSELoss
from .capsule_loss import CapsuleLoss
from .am_softmax import AMSoftmaxLoss


def get_loss_function(config: dict):
    """
    Factory function to create loss function.
    
    Args:
        config (dict): Configuration dictionary
        
    Returns:
        nn.Module: Loss function
    """
    loss_config = config.get('loss', {})
    loss_type = loss_config.get('type', 'cross_entropy')
    
    if loss_type == 'cross_entropy':
        label_smoothing = loss_config.get('label_smoothing', 0.0)
        return CrossEntropyLoss(label_smoothing=label_smoothing)
    elif loss_type == 'bce':
        return BCELoss()
    elif loss_type == 'dcl':
        return create_dcl_loss(config)
    elif loss_type == 'ucf':
        return create_ucf_loss(config)
    elif loss_type == 'consistency_loss':
        return create_consistency_loss(config)
    elif loss_type == 'capsule':
        return CapsuleLoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


__all__ = [
    'CrossEntropyLoss', 
    'BCELoss', 
    'DCLLoss',
    'IntraInstanceLoss',
    'InterInstanceLoss',
    'create_dcl_loss',
    'UCFLoss',
    'ContrastiveRegularizationLoss',
    'L1Loss',
    'create_ucf_loss',
    'ConsistencyLoss',
    'create_consistency_loss',
    'CapsuleLoss',
    'AMSoftmaxLoss',
    'get_loss_function'
]
