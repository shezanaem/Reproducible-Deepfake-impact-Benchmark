"""
DCL Adapter - Dual Contrastive Learning for Face Forgery Detection

This file contains the complete DCL method implementation including:
1. BinaryClassifier backbone
2. DCL Model with momentum encoder and queue
3. DCL Adapter for the benchmark framework

All model components are self-contained in this single file.
Reference: Dual Contrastive Learning for Face Forgery Detection, AAAI2022
"""

import copy
import torch
import torch.nn as nn
import timm
from typing import Dict, Any, List, Tuple

from .base_adapter import BaseAdapter
from .registry import ADAPTER


# ============================================================================
# DCL Adapter
# ============================================================================

@ADAPTER.register_module(module_name='dcl')
class DCLAdapter(BaseAdapter):
    """
    DCL Adapter - Self-contained implementation.

    This adapter includes all components needed for DCL:
- BinaryClassifier backbone
- DCL model with contrastive learning
- Loss computation (CE + MoCo loss)
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.warmup_epochs = config['training'].get('warmup_epochs', 5)
        self.current_epoch = 0

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build DCL model."""
        model_config = config['model']

        encoder_name = model_config.get('encoder', 'tf_efficientnet_b4_ns')
        num_classes = model_config.get('num_classes', 2)
        drop_rate = model_config.get('drop_rate', 0.2)
        pretrained = model_config.get('pretrained', True)

        base_encoder = BinaryClassifier(
            encoder=encoder_name,
            num_classes=num_classes,
            drop_rate=drop_rate,
            has_feature=True,
            pretrained=pretrained
        )

        dim = model_config.get('feature_dim', 128)
        K = model_config.get('queue_size', 65536)
        m = model_config.get('momentum', 0.999)
        T = model_config.get('temperature', 0.07)
        threshold = model_config.get('hard_threshold', 5)

        model = DCL(
            base_encoder=base_encoder,
            dim=dim,
            K=K,
            m=m,
            T=T,
            threshold=threshold
        )

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        """Build loss function using DCLLoss from loss module."""
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        if inference:
            if data_dict['image'].dim() == 5:
                im_q = data_dict['image'][:, 0]
            else:
                im_q = data_dict['image']

            output_q, feature_map = self.model(im_q, im_k=None, labels=None)
            probs = torch.softmax(output_q, dim=1)

            return {
                'cls': output_q,
                'prob': probs,
                'feature': feature_map
            }
        else:
            if data_dict['image'].dim() == 5:
                im_q = data_dict['image'][:, 0]
                im_k = data_dict['image'][:, 1]
            else:
                im_q = data_dict['image']
                im_k = data_dict['image']

            labels = data_dict['label']
            mask = data_dict.get('mask', None)

            output_q, loss_moco = self.model(im_q=im_q, mask=mask, im_k=im_k, labels=labels)
            probs = torch.softmax(output_q, dim=1)

            return {
                'cls': output_q,
                'prob': probs,
                'loss_moco': loss_moco
            }

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute losses using DCLLoss from loss module."""
        if hasattr(self.loss_func, 'set_epoch'):
            self.loss_func.set_epoch(self.current_epoch)

        loss_moco = pred_dict.get('loss_moco', None)
        loss_dict = self.loss_func(
            cls_output=pred_dict['cls'],
            labels=data_dict['label'],
            loss_moco=loss_moco
        )
        overall_loss = loss_dict['overall']
        return overall_loss, loss_dict

    def set_epoch(self, epoch: int):
        """Set current epoch for warmup schedule."""
        self.current_epoch = epoch

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract training metrics for DCL."""
        probs = pred_dict['prob']
        preds = torch.argmax(probs, dim=1)

        labels = data_dict['label']
        if labels.dim() == 2:
            labels = labels.view(-1)

        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': labels,
            'batch_size': preds.size(0)
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Extract test metrics for DCL."""
        metrics_dict = self.get_train_metrics(data_dict, pred_dict)

        if 'video_name' in data_dict:
            metrics_dict['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics_dict['methods'] = data_dict['method']
        if 'cls' in pred_dict:
            metrics_dict['logits'] = pred_dict['cls']

        return metrics_dict

    def get_device_keys(self) -> List[str]:
        """Return keys that need to be moved to device for DCL."""
        return ['image', 'label', 'mask']


# ============================================================================
# BinaryClassifier (Base Encoder)
# ============================================================================

MODEL_DICTS = {}
MODEL_DICTS.update(timm.models.__dict__)


class BinaryClassifier(nn.Module):
    def __init__(self, encoder, num_classes=2, drop_rate=0.2, has_feature=False, pretrained=False, **kwargs) -> None:
        super().__init__()
        self.encoder = MODEL_DICTS[encoder](pretrained=pretrained, **kwargs)
        for k, v in kwargs.items():
            setattr(self, k, v)

        if hasattr(self.encoder, 'get_classifier'):
            self.num_features = self.encoder.get_classifier().in_features
        else:
            self.num_features = self.encoder.last_channel

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(drop_rate)
        self.has_feature = has_feature
        self.feature_squeeze = nn.Conv2d(self.num_features, 1, 1)
        self.fc = nn.Linear(self.num_features, num_classes)

    def forward(self, x):
        featuremap = self.encoder.forward_features(x)
        x = self.global_pool(featuremap).flatten(1)
        x = self.dropout(x)
        x = self.fc(x)
        if self.has_feature:
            return x, featuremap
        return x


# ============================================================================
# DCL Model
# ============================================================================

class DCL(nn.Module):
    def __init__(self, base_encoder, dim=128, K=65536, m=0.999, T=0.07, threshold=5):
        super(DCL, self).__init__()

        self.K = K
        self.m = m
        self.T = T
        self.threshold = threshold
        self.margin = 0.9
        self.criterion = nn.CrossEntropyLoss()

        self.encoder_q = base_encoder
        self.encoder_k = copy.deepcopy(base_encoder)

        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.requires_grad = False

        self.register_buffer("real_queue", torch.randn(dim))
        self.register_buffer("hard_fake_queue", torch.randn(dim, K + 128))
        self.register_buffer("hard_real_queue", torch.randn(dim, K + 128))
        self.register_buffer("ancor_queue", torch.randn(dim))

        self.real_queue = nn.functional.normalize(self.real_queue, dim=0)
        self.hard_fake_queue = nn.functional.normalize(self.hard_fake_queue, dim=0)
        self.hard_real_queue = nn.functional.normalize(self.hard_real_queue, dim=0)
        self.ancor_queue = nn.functional.normalize(self.ancor_queue, dim=0)

        self.register_buffer("real_queue_ptr_hard", torch.zeros(1, dtype=torch.long))
        self.register_buffer("fake_queue_ptr_hard", torch.zeros(1, dtype=torch.long))
        self.alpha = 0.9

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue_hard(self, keys, type_queue="real"):
        keys = concat_all_gather(keys)
        batch_size = keys.shape[0]
        if type_queue == "real":
            ptr = int(self.real_queue_ptr_hard)
            self.hard_real_queue[:, ptr:ptr + batch_size] = keys.T
            ptr = (ptr + batch_size) % self.K
            self.real_queue_ptr_hard[0] = ptr
        else:
            ptr = int(self.fake_queue_ptr_hard)
            self.hard_fake_queue[:, ptr:ptr + batch_size] = keys.T
            ptr = (ptr + batch_size) % self.K
            self.fake_queue_ptr_hard[0] = ptr

    @torch.no_grad()
    def _dequeue_and_enqueue_real(self, keys):
        keys = concat_all_gather(keys)
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        assert self.K % batch_size == 0
        self.queue[:, ptr:ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K
        self.queue_ptr[0] = ptr

    @torch.no_grad()
    def _batch_shuffle_ddp(self, x):
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            batch_size = x.shape[0]
            idx_shuffle = torch.arange(batch_size)
            if x.is_cuda:
                idx_shuffle = idx_shuffle.to(x.device)
            return x, idx_shuffle
        batch_size_this = x.shape[0]
        x_gather = concat_all_gather(x)
        batch_size_all = x_gather.shape[0]
        num_gpus = batch_size_all // batch_size_this
        idx_shuffle = torch.randperm(batch_size_all).to(x.device)
        torch.distributed.broadcast(idx_shuffle, src=0)
        idx_unshuffle = torch.argsort(idx_shuffle)
        gpu_idx = torch.distributed.get_rank()
        idx_this = idx_shuffle.view(num_gpus, -1)[gpu_idx]
        return x_gather[idx_this], idx_unshuffle

    @torch.no_grad()
    def _batch_unshuffle_ddp(self, x, idx_unshuffle):
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return x
        batch_size_this = x.shape[0]
        x_gather = concat_all_gather(x)
        batch_size_all = x_gather.shape[0]
        num_gpus = batch_size_all // batch_size_this
        gpu_idx = torch.distributed.get_rank()
        idx_this = idx_unshuffle.view(num_gpus, -1)[gpu_idx]
        return x_gather[idx_this]

    def _angular_norm(self, feature, w):
        feature = nn.functional.normalize(feature, dim=1)
        w = nn.functional.normalize(w, dim=1)
        feature = nn.functional.normalize((feature - w), dim=1)
        return feature

    def forward(self, im_q, mask=None, im_k=None, labels=None):
        output_q, feature_map = self.encoder_q(im_q)

        if im_k is None and labels is None:
            return output_q, feature_map

        q = self.encoder_q.feature_squeeze(feature_map).squeeze().view(feature_map.shape[0], -1)
        q = nn.functional.normalize(q, dim=1)
        feature_map = feature_map.view(feature_map.shape[0], feature_map.shape[1], -1)
        feature_map = nn.functional.normalize(feature_map, dim=1)

        with torch.no_grad():
            self._momentum_update_key_encoder()
            im_k, idx_unshuffle = self._batch_shuffle_ddp(im_k)
            _, feature_k = self.encoder_k(im_k)
            k = self.encoder_k.feature_squeeze(feature_k).squeeze().view(feature_k.shape[0], -1)
            k = nn.functional.normalize(k, dim=1)
            k = self._batch_unshuffle_ddp(k, idx_unshuffle)

        labels = labels.float()
        real_k = k[labels == 0.0]
        fake_k = k[labels == 1.0]

        real_q = q[labels == 0.0]
        fake_q = q[labels == 1.0]

        real_feat = feature_map[labels == 0.0]
        fake_feat = feature_map[labels == 1.0]
        loss_intra = 0

        if mask is not None:
            mask = mask.to(labels.device)
            mask = mask.view(mask.shape[0], -1)
            fake_mask = mask[labels == 1.0]

            has_real = real_feat.shape[0] > 0
            has_fake = fake_feat.shape[0] > 0

            if has_real and has_fake:
                fake_part_threshold = (fake_mask > 0.01).unsqueeze(1)
                real_part_threshold = (fake_mask == 0.0).unsqueeze(1)

                fake_part = fake_feat * fake_part_threshold
                real_part = fake_feat * real_part_threshold

                sim_positive1 = torch.bmm(real_feat.permute(0, 2, 1), real_feat).view(real_feat.shape[0], -1)
                sim_positive2 = torch.bmm(real_part.permute(0, 2, 1), real_part).view(real_part.shape[0], -1)
                sim_negative = torch.bmm(fake_part.permute(0, 2, 1), real_part).view(fake_part.shape[0], -1)

                l_real_sim1 = torch.sum(torch.exp(sim_positive1 / self.T), dim=1)
                l_real_sim2 = torch.sum(torch.exp(sim_positive2 / self.T), dim=1)
                l_negative_sim = torch.sum(torch.exp(sim_negative / self.T), dim=1)

                loss_real_intra = -torch.log(torch.sum(l_real_sim1))
                loss_fake_intra = -torch.log(
                    (torch.sum(l_real_sim2)) / (torch.sum(l_negative_sim) + torch.sum(l_real_sim2))
                )
                loss_intra = loss_fake_intra + 0.01 * loss_real_intra

        has_real = real_k.shape[0] > 0
        has_fake = fake_k.shape[0] > 0

        if not (has_real and has_fake):
            loss_inter = torch.tensor(0.0).to(labels.device)
        else:
            self.real_queue = self.alpha * self.real_queue + (1 - self.alpha) * torch.mean(real_k, dim=0)
            self.ancor_queue = self.alpha * self.ancor_queue + (1 - self.alpha) * torch.mean(fake_k, dim=0)

            l_real_pos = torch.einsum('nc,nc->n', [real_q, real_k]).unsqueeze(-1)
            l_fake_pos = torch.einsum('nc,nc->n', [fake_q, fake_k]).unsqueeze(-1)

            l_fake_real = torch.mean(
                torch.einsum('nc,ck->nk', [fake_k, self.real_queue.unsqueeze(-1).clone().detach()]),
                dim=1
            )
            l_real_fake = torch.mean(
                torch.einsum('nc,ck->nk', [real_k, self.ancor_queue.unsqueeze(-1).clone().detach()]),
                dim=1
            )

            _, fake_index = torch.sort(l_fake_real, dim=0, descending=True)
            _, real_index = torch.sort(l_real_fake, dim=0, descending=True)

            fake_k_hard = fake_k[fake_index[:self.threshold]].squeeze()
            real_k_hard = real_k[real_index[:self.threshold]].squeeze()

            if len(real_k_hard.shape) == 2:
                self._dequeue_and_enqueue_hard(real_k_hard, 'real')
            if len(fake_k_hard.shape) == 2:
                self._dequeue_and_enqueue_hard(fake_k_hard, 'fake')

            l_real_neg = torch.einsum('nc,ck->nk', [real_q, self.hard_fake_queue.clone().detach()])
            l_fake_neg = torch.einsum('nc,ck->nk', [fake_q, self.hard_real_queue.clone().detach()])

            l_neg = torch.cat([l_real_neg, l_fake_neg], dim=0) / self.T
            l_pos = torch.cat([l_real_pos, l_fake_pos], dim=0) / self.T
            logits1 = torch.cat([l_pos, l_neg], dim=1)
            target_labels = torch.zeros(logits1.shape[0], dtype=torch.long, device=logits1.device)

            loss_inter = self.criterion(logits1, target_labels)

        loss = loss_inter + 0.1 * loss_intra
        return output_q, loss


@torch.no_grad()
def concat_all_gather(tensor):
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return tensor
    tensors_gather = [torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)
    return torch.cat(tensors_gather, dim=0)
