"""Learning rate schedulers for training."""

import torch
from torch.optim.lr_scheduler import _LRScheduler
import math


class WarmupMultiStepLR(_LRScheduler):
    """Multi-step learning rate scheduler with warmup.
    
    Args:
        optimizer (Optimizer): Wrapped optimizer.
        milestones (list): List of epoch indices. Must be increasing.
        gamma (float): Multiplicative factor of learning rate decay. Default: 0.1.
        warmup_factor (float): The learning rate warmup factor. Default: 1./3.
        warmup_iters (int): Number of warmup iterations. Default: 500.
        warmup_method (str): Method to use for warmup. 
            Options: 'linear', 'constant'. Default: 'linear'.
        last_epoch (int): The index of last epoch. Default: -1.
    """
    
    def __init__(
        self,
        optimizer,
        milestones,
        gamma=0.1,
        warmup_factor=1./3,
        warmup_iters=500,
        warmup_method='linear',
        last_epoch=-1
    ):
        if not list(milestones) == sorted(milestones):
            raise ValueError(
                f"Milestones should be a list of increasing integers. Got {milestones}"
            )
        
        self.milestones = milestones
        self.gamma = gamma
        self.warmup_factor = warmup_factor
        self.warmup_iters = warmup_iters
        self.warmup_method = warmup_method
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        warmup_factor = self._get_warmup_factor(self.last_epoch)
        return [
            base_lr * warmup_factor * self.gamma ** bisect_right(self.milestones, self.last_epoch)
            for base_lr in self.base_lrs
        ]
    
    def _get_warmup_factor(self, epoch):
        """Get warmup factor for the given epoch."""
        if epoch >= self.warmup_iters:
            return 1.0
        
        if self.warmup_method == 'constant':
            return self.warmup_factor
        elif self.warmup_method == 'linear':
            alpha = epoch / self.warmup_iters
            return self.warmup_factor * (1 - alpha) + alpha
        else:
            raise ValueError(f"Unknown warmup method: {self.warmup_method}")


class CosineAnnealingWarmupRestarts(_LRScheduler):
    """Cosine annealing with warmup and restarts.
    
    Args:
        optimizer (Optimizer): Wrapped optimizer.
        T_0 (int): Number of iterations for the first restart.
        T_mult (int): A factor increases T_i after a restart. Default: 1.
        eta_min (float): Minimum learning rate. Default: 0.
        warmup_steps (int): Number of warmup steps. Default: 0.
        warmup_start_lr (float): Starting learning rate for warmup. Default: 0.
        gamma (float): Decrease rate of max learning rate by cycle. Default: 1.0.
        last_epoch (int): The index of last epoch. Default: -1.
    """
    
    def __init__(
        self,
        optimizer,
        T_0,
        T_mult=1,
        eta_min=0,
        warmup_steps=0,
        warmup_start_lr=0,
        gamma=1.0,
        last_epoch=-1
    ):
        self.T_0 = T_0
        self.T_i = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.warmup_steps = warmup_steps
        self.warmup_start_lr = warmup_start_lr
        self.gamma = gamma
        self.cycle = 0
        self.T_cur = last_epoch
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.T_cur == -1:
            return [self.warmup_start_lr] * len(self.base_lrs)
        elif self.T_cur < self.warmup_steps:
            return [
                (base_lr - self.warmup_start_lr) * self.T_cur / self.warmup_steps + self.warmup_start_lr
                for base_lr in self.base_lrs
            ]
        else:
            return [
                self.eta_min + (base_lr * self.gamma**self.cycle - self.eta_min) *
                (1 + math.cos(math.pi * (self.T_cur - self.warmup_steps) / (self.T_i - self.warmup_steps))) / 2
                for base_lr in self.base_lrs
            ]
    
    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.T_cur = self.T_cur + 1
            if self.T_cur >= self.T_i + self.warmup_steps:
                self.cycle += 1
                self.T_cur = self.T_cur - self.T_i - self.warmup_steps
                self.T_i = self.T_i * self.T_mult
        else:
            if epoch < 0:
                raise ValueError(f"Expected non-negative epoch, but got {epoch}")
            if epoch >= self.T_0 + self.warmup_steps:
                if self.T_mult == 1:
                    self.T_cur = (epoch - self.warmup_steps) % self.T_0
                    self.cycle = (epoch - self.warmup_steps) // self.T_0
                else:
                    n = int(math.log((epoch - self.warmup_steps) / self.T_0 * (self.T_mult - 1) + 1, self.T_mult))
                    self.cycle = n
                    self.T_i = self.T_0 * self.T_mult ** n
                    self.T_cur = epoch - self.warmup_steps - self.T_0 * (self.T_mult ** n - 1) / (self.T_mult - 1)
            else:
                self.T_cur = epoch
        
        self.last_epoch = math.floor(epoch)
        
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr


def bisect_right(a, x):
    """Binary search helper function."""
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if x < a[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def get_scheduler(optimizer, config):
    """Create learning rate scheduler from config.
    
    Args:
        optimizer: PyTorch optimizer.
        config (dict): Scheduler configuration.
    
    Returns:
        Learning rate scheduler or None.
    """
    if not config or not config.get('type'):
        return None
    
    scheduler_type = config['type']
    
    if scheduler_type == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.get('step_size', 5),
            gamma=config.get('gamma', 0.5)
        )
    
    elif scheduler_type == 'multistep':
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=config.get('milestones', [30, 60, 90]),
            gamma=config.get('gamma', 0.1)
        )
    
    elif scheduler_type == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(config.get('T_max', 100)),
            eta_min=float(config.get('eta_min', 0))
        )
    
    elif scheduler_type == 'warmup_multistep':
        return WarmupMultiStepLR(
            optimizer,
            milestones=config.get('milestones', [30, 60, 90]),
            gamma=config.get('gamma', 0.1),
            warmup_factor=config.get('warmup_factor', 1./3),
            warmup_iters=config.get('warmup_iters', 500),
            warmup_method=config.get('warmup_method', 'linear')
        )
    
    elif scheduler_type == 'cosine_warmup':
        return CosineAnnealingWarmupRestarts(
            optimizer,
            T_0=config.get('T_0', 10),
            T_mult=config.get('T_mult', 1),
            eta_min=config.get('eta_min', 0),
            warmup_steps=config.get('warmup_steps', 0),
            warmup_start_lr=config.get('warmup_start_lr', 0),
            gamma=config.get('gamma', 1.0)
        )
    
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
