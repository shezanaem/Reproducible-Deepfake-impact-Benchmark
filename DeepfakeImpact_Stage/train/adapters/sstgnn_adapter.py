"""
SSTGNN Adapter - Spatiotemporal Spectral Graph Neural Network for Deepfake Detection.

This file contains the complete SSTGNN method implementation including:
1. MMTGNN model (Spatial GAT + Temporal GAT + Spectral Feature Extractor)
2. SpectralFeatureExtractor module
3. SSTGNN Adapter for the benchmark framework

The model processes video clips by:
1. Dividing each frame into 7x7=49 patches of 32x32 pixels
2. Extracting features with a ResNet backbone
3. Building dual graphs (spatial within-frame + temporal cross-frame)
4. Applying GAT convolutions on spatial and temporal graphs
5. Extracting spectral features via Laplacian eigendecomposition
6. Concatenating spatial, spectral, temporal features for classification

This is a video-level method: processes 8-frame clips as a unit.

Reference: SSTGNN-main/
"""

import logging
import os
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from .base_adapter import BaseAdapter
from .registry import ADAPTER

logger = logging.getLogger(__name__)

# Check for torch_geometric availability
try:
    from torch_geometric.nn import GATConv, global_mean_pool
    from torch_geometric.data import Data, Batch
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    logger.warning("torch_geometric not installed. SSTGNN will not be available.")


# ============================================================================
# SSTGNN Adapter
# ============================================================================

@ADAPTER.register_module(module_name='sstgnn')
class SSTGNNAdapter(BaseAdapter):
    """
    SSTGNN Adapter - Spatiotemporal Spectral GNN for deepfake detection.

    Video-level method processing 8-frame clips through dual graph networks.
    """

    def __init__(self, config: Dict[str, Any]):
        if not TORCH_GEOMETRIC_AVAILABLE:
            raise ImportError(
                "SSTGNN requires torch_geometric. "
                "Install it with: pip install torch-geometric"
            )
        super().__init__(config)

    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        model_config = config.get('model', {})
        model = MMTGNN(
            num_features=model_config.get('num_features', 128),
            num_classes=model_config.get('num_classes', 2),
            back_method=model_config.get('back_method', 'resnet50'),
            hidden_dim=model_config.get('hidden_dim', 128),
            num_frame_layers=model_config.get('num_frame_layers', 3),
            num_diff_layers=model_config.get('num_diff_layers', 1),
            num_frames=model_config.get('num_frames', 8),
            num_patches=model_config.get('num_patches', 49),
            similarity_threshold=model_config.get('similarity_threshold', 0.8),
            dropout_rate=model_config.get('dropout_rate', 0.1),
            num_attention_heads=model_config.get('multi_head', -1),
            temporal_window=model_config.get('temporal_window', 2),
        )

        pretrained = model_config.get('pretrained', None)
        if pretrained and os.path.exists(pretrained):
            logger.info("[SSTGNN] Loading pretrained weights from %s", pretrained)
            try:
                checkpoint = torch.load(pretrained, map_location='cpu', weights_only=True)
            except TypeError:
                checkpoint = torch.load(pretrained, map_location='cpu')
            if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)
        elif pretrained:
            logger.warning("[SSTGNN] Pretrained weights not found at: %s", pretrained)

        return model

    def build_loss(self, config: Dict[str, Any]) -> nn.Module:
        from loss import get_loss_function
        return get_loss_function(config)

    def forward(self, data_dict: Dict[str, Any], inference: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            data_dict: Dictionary with:
                - 'image': torch.Tensor of shape (B, T, num_patches, C, pH, pW)
                - 'label': torch.Tensor of shape (B,)
        """
        patch_images = data_dict['image']
        logits = self.model(patch_images)
        probs = torch.softmax(logits, dim=1)
        return {'cls': logits, 'prob': probs}

    def get_losses(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        labels = data_dict['label']
        logits = pred_dict['cls']
        loss = self.loss_func(logits, labels)
        return loss, {'cls': loss, 'overall': loss}

    def get_train_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        labels = data_dict['label']
        probs = pred_dict['prob']
        preds = torch.argmax(probs, dim=1)
        return {
            'predictions': preds,
            'probabilities': probs,
            'labels': labels,
            'batch_size': labels.size(0),
        }

    def get_test_metrics(self, data_dict: Dict[str, Any], pred_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        metrics_dict = self.get_train_metrics(data_dict, pred_dict)
        if 'video_name' in data_dict:
            metrics_dict['video_names'] = data_dict['video_name']
        if 'method' in data_dict:
            metrics_dict['methods'] = data_dict['method']
        if 'cls' in pred_dict:
            metrics_dict['logits'] = pred_dict['cls']
        return metrics_dict

    def get_device_keys(self) -> List[str]:
        return ['image', 'label']


# ============================================================================
# Spectral Feature Extractor
# ============================================================================

class SpectralFeatureExtractor(nn.Module):
    """Laplacian eigendecomposition-based spectral filtering."""

    def __init__(self, in_dim, hidden_dim, feat_dim, dropout=0.1):
        super().__init__()
        self.activation = nn.ReLU()
        self.layernorm = nn.LayerNorm(feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, in_dim),
        )
        self.out_dropout = nn.Dropout(dropout)

    def batch_laplacian_spectral_decomposition(self, node_features, edge_index, edge_weights):
        device = node_features.device
        batch_size, num_nodes, _ = node_features.shape

        eigvecs_all = []
        eigvals_all = []

        for i in range(batch_size):
            edge_weight = torch.clamp(edge_weights[i], min=0.0, max=1.0)

            adj = torch.sparse_coo_tensor(
                indices=edge_index,
                values=edge_weight,
                size=(num_nodes, num_nodes),
                device=device,
            ).to_dense()
            adj = 0.5 * (adj + adj.T)

            deg = torch.clamp(adj.sum(dim=1), min=1e-6)
            deg_inv_sqrt = torch.nan_to_num(torch.pow(deg, -0.5), nan=0.0, posinf=0.0, neginf=0.0)
            d_inv_sqrt = torch.diag(deg_inv_sqrt)

            lap = torch.eye(num_nodes, device=device) - d_inv_sqrt @ adj @ d_inv_sqrt
            lap = 0.5 * (lap + lap.T) + torch.eye(num_nodes, device=device) * 1e-6

            try:
                eigvals, eigvecs = torch.linalg.eigh(lap.detach())
            except RuntimeError:
                try:
                    eigvecs, eigvals, _ = torch.linalg.svd(lap.detach())
                except RuntimeError:
                    eigvecs = torch.eye(num_nodes, device=device)
                    eigvals = torch.ones(num_nodes, device=device)

            if torch.isnan(eigvecs).any() or torch.isinf(eigvecs).any():
                eigvecs = torch.eye(num_nodes, device=device)
            if torch.isnan(eigvals).any() or torch.isinf(eigvals).any():
                eigvals = torch.ones(num_nodes, device=device)

            eigvecs_all.append(eigvecs)
            eigvals_all.append(eigvals)

        return torch.stack(eigvecs_all, dim=0), torch.stack(eigvals_all, dim=0)

    def forward(self, node_features, edge_index, edge_weights):
        eigvecs, eigvals = self.batch_laplacian_spectral_decomposition(
            node_features, edge_index, edge_weights
        )
        x = self.layernorm(node_features)
        x_residual = x
        x = self.activation(x)

        x1 = torch.bmm(eigvecs.transpose(1, 2), x)
        eigval_features = self.mlp(eigvals).unsqueeze(-1).expand_as(x1)
        out = torch.bmm(eigvecs, x1 * eigval_features) + x_residual
        return self.out_dropout(out)


# ============================================================================
# MMTGNN Model
# ============================================================================

class MMTGNN(nn.Module):
    """
    Multi-Modal Temporal Graph Neural Network for deepfake detection.
    """

    def __init__(
        self,
        num_features,
        num_classes,
        back_method="resnet50",
        hidden_dim=128,
        num_frame_layers=3,
        num_diff_layers=1,
        num_frames=8,
        num_patches=49,
        similarity_threshold=0.8,
        dropout_rate=0.1,
        num_attention_heads=-1,
        temporal_window=2,
    ):
        super().__init__()

        if back_method not in ("resnet18", "resnet50"):
            raise ValueError(f"Unsupported back_method: {back_method}. Use 'resnet18' or 'resnet50'.")

        self.num_frame_layers = num_frame_layers
        self.num_diff_layers = num_diff_layers
        self.num_frames = num_frames
        self.num_patches = num_patches
        self.temporal_window = temporal_window
        self.hidden_dim = hidden_dim
        self.num_attention_heads = num_attention_heads

        self.spatial_threshold = nn.Threshold(similarity_threshold, 0)
        self.temporal_threshold = nn.Threshold(similarity_threshold, 0)

        self.spatial_gat_conv1 = GATConv(hidden_dim, hidden_dim)
        self.spatial_relu1 = nn.ReLU()
        self.spatial_dropout1 = nn.Dropout(p=dropout_rate)

        self.spatial_gat_conv2 = GATConv(hidden_dim, hidden_dim)
        self.spatial_relu2 = nn.ReLU()
        self.spatial_dropout2 = nn.Dropout(p=dropout_rate)

        self.temporal_gat_conv = GATConv(hidden_dim, hidden_dim)
        self.temporal_relu = nn.ReLU()
        self.temporal_dropout = nn.Dropout(p=dropout_rate)

        self.feature_dropout = nn.Dropout(p=dropout_rate)

        if back_method == "resnet18":
            pretrain = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(
                pretrain.conv1, pretrain.bn1, pretrain.relu, pretrain.maxpool,
                pretrain.layer1, pretrain.layer2, pretrain.layer3, pretrain.layer4,
                pretrain.avgpool,
            )
            self.align = nn.Linear(512, hidden_dim)
        else:
            pretrain = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self.backbone = nn.Sequential(
                pretrain.conv1, pretrain.bn1, pretrain.relu, pretrain.maxpool,
                pretrain.layer1, pretrain.layer2, pretrain.avgpool,
            )
            # ResNet-50 layer2 outputs 512 channels; align to hidden_dim
            self.align = nn.Linear(512, hidden_dim)

        self.motion_encoders = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(num_diff_layers)
        ])

        self.register_buffer('spatial_edge_index', self._build_spatial_edges(num_patches))
        self.register_buffer(
            'temporal_edge_index',
            self._build_temporal_edges(num_frames, num_patches, num_diff_layers, temporal_window),
        )

        if num_attention_heads != -1:
            if hidden_dim % num_attention_heads != 0:
                raise ValueError("hidden_dim must be divisible by num_attention_heads")
            self.head_dim = hidden_dim // num_attention_heads
            self.attention_head_weights = nn.ModuleList([
                nn.ModuleList([nn.Linear(self.head_dim, self.head_dim) for _ in range(num_attention_heads)])
                for _ in range(5)
            ])
        else:
            self.projection_weights = nn.ModuleList([
                nn.Linear(hidden_dim, hidden_dim) for _ in range(5)
            ])

        frame_offset = max(0, num_diff_layers - 1)
        num_effective_frames = max(1, num_frames - frame_offset - 1)
        self.spectral_feature_extractor = SpectralFeatureExtractor(
            in_dim=num_effective_frames * num_patches,
            hidden_dim=64,
            feat_dim=hidden_dim,
        )

        # spatial(2 * hidden_dim) + spectral(hidden_dim) + temporal(hidden_dim) = 4 * hidden_dim
        self.classifier = nn.Linear(hidden_dim * 4, num_classes)

    def _build_spatial_edges(self, num_patches):
        edge_list = [[], []]
        for src in range(num_patches):
            for dst in range(num_patches):
                edge_list[0].append(src)
                edge_list[1].append(dst)
        return torch.tensor(edge_list, dtype=torch.int64)

    def _build_temporal_edges(self, num_frames, num_patches, num_diff_layers, temporal_window):
        frame_offset = max(0, num_diff_layers - 1)
        num_effective_frames = max(1, num_frames - frame_offset - 1)
        edge_list = [[], []]

        for patch_idx in range(num_patches):
            for frame_t1 in range(num_effective_frames):
                if temporal_window == -1:
                    frame_range = range(num_effective_frames)
                else:
                    frame_range = range(
                        frame_t1 + 1,
                        min(frame_t1 + temporal_window + 1, num_effective_frames),
                    )
                for frame_t2 in frame_range:
                    node_t1 = frame_t1 * num_patches + patch_idx
                    node_t2 = frame_t2 * num_patches + patch_idx
                    edge_list[0].extend([node_t1, node_t2])
                    edge_list[1].extend([node_t2, node_t1])

        return torch.tensor(edge_list, dtype=torch.int64)

    def patches2rep(self, patch):
        rep = self.backbone(patch)
        rep = torch.flatten(rep, 1)
        rep = self.feature_dropout(rep)
        return self.align(rep)

    def interpolate(self, img, factor):
        return F.interpolate(
            F.interpolate(img, scale_factor=factor, mode='nearest', recompute_scale_factor=True),
            scale_factor=1.0 / factor,
            mode='nearest',
            recompute_scale_factor=True,
        )

    def construct_dual_graphs(self, patch_images, use_npr=False):
        batch_size, num_frames, num_patches, channels, height, width = patch_images.shape
        flat_patches = patch_images.reshape(batch_size * num_frames * num_patches, channels, height, width)
        x_in = flat_patches - self.interpolate(flat_patches, 0.5) if use_npr else flat_patches

        patch_features = self.patches2rep(x_in).view(batch_size, num_frames, num_patches, -1)
        patch_features = patch_features.permute(1, 2, 0, 3)

        frame_offset = max(0, min(self.num_diff_layers - 1, len(self.motion_encoders) - 1))
        num_effective_frames = max(1, num_frames - frame_offset - 1)

        frame_pairs = []
        for frame_idx in range(num_effective_frames):
            next_idx = min(frame_idx + frame_offset + 1, num_frames - 1)
            frame_pairs.append(torch.cat([patch_features[frame_idx], patch_features[next_idx]], dim=-1))

        frame_pairs_flat = torch.stack(frame_pairs, dim=0).view(-1, self.hidden_dim * 2)
        motion_features = self.motion_encoders[frame_offset](frame_pairs_flat).view(
            num_effective_frames * num_patches, batch_size, self.hidden_dim
        )
        node_features = motion_features.permute(1, 0, 2)

        spatial_edge_weights_list = []
        for batch_idx in range(batch_size):
            batch_spatial_weights = []
            for frame_idx in range(num_effective_frames):
                fused = node_features[batch_idx, frame_idx * num_patches:(frame_idx + 1) * num_patches, :]
                normalized = F.normalize(fused, p=2, dim=1)
                sim = torch.matmul(normalized, normalized.t())
                batch_spatial_weights.append(self.spatial_threshold(sim).view(-1))
            spatial_edge_weights_list.append(torch.cat(batch_spatial_weights))
        spatial_edge_weights = torch.stack(spatial_edge_weights_list)

        temporal_edge_weights_list = []
        for batch_idx in range(batch_size):
            temporal_weights = []
            for patch_idx in range(num_patches):
                avg = node_features[batch_idx, patch_idx::num_patches, :]
                norm_feat = F.normalize(avg, p=2, dim=1)
                for frame_t1 in range(num_effective_frames):
                    if self.temporal_window == -1:
                        frame_range = range(num_effective_frames)
                    else:
                        frame_range = range(
                            frame_t1 + 1,
                            min(frame_t1 + self.temporal_window + 1, num_effective_frames),
                        )
                    for frame_t2 in frame_range:
                        diff = 1.0 - torch.dot(norm_feat[frame_t1], norm_feat[frame_t2])
                        temporal_weights.extend([diff, diff])
            temporal_edge_weights_list.append(torch.stack(temporal_weights))
        temporal_edge_weights = torch.stack(temporal_edge_weights_list)

        spatial_data_list = []
        temporal_data_list = []
        for batch_idx in range(batch_size):
            batch_node_feat = node_features[batch_idx]
            spatial_edges_combined = self._get_full_spatial_edge_index(num_effective_frames, num_patches)

            spatial_data_list.append(Data(
                x=batch_node_feat,
                edge_index=spatial_edges_combined,
                edge_attr=spatial_edge_weights[batch_idx],
            ))
            temporal_data_list.append(Data(
                x=batch_node_feat,
                edge_index=self.temporal_edge_index,
                edge_attr=temporal_edge_weights[batch_idx],
            ))

        return (
            Batch.from_data_list(spatial_data_list),
            Batch.from_data_list(temporal_data_list),
            node_features,
            spatial_edge_weights,
        )

    def _get_full_spatial_edge_index(self, num_effective_frames, num_patches):
        edges = [self.spatial_edge_index + (frame_idx * num_patches) for frame_idx in range(num_effective_frames)]
        return torch.cat(edges, dim=1)

    def _apply_heads(self, x, weight_idx):
        if self.num_attention_heads != -1:
            head_outputs = [
                self.attention_head_weights[weight_idx][head_idx](
                    x[:, head_idx * self.head_dim:(head_idx + 1) * self.head_dim]
                )
                for head_idx in range(self.num_attention_heads)
            ]
            return torch.cat(head_outputs, dim=1)
        return self.projection_weights[weight_idx](x)

    def forward(self, patch_images, return_intermediates=False):
        spatial_batch, temporal_batch, node_features, spatial_edge_weights = (
            self.construct_dual_graphs(patch_images, use_npr=True)
        )

        full_spatial_edge_index = self._get_full_spatial_edge_index(
            max(1, node_features.shape[1] // self.num_patches),
            self.num_patches,
        )

        spectral_features = self.spectral_feature_extractor(
            node_features, full_spatial_edge_index, spatial_edge_weights
        )

        spatial_out1 = self.spatial_dropout1(self.spatial_relu1(F.normalize(
            self._apply_heads(
                self.spatial_gat_conv1(spatial_batch.x, spatial_batch.edge_index, spatial_batch.edge_attr),
                0,
            ),
            p=2,
            dim=1,
        )))

        spatial_out2 = self.spatial_relu2(F.normalize(
            self._apply_heads(
                self.spatial_gat_conv2(spatial_out1, spatial_batch.edge_index, spatial_batch.edge_attr),
                1,
            ),
            p=2,
            dim=1,
        ))

        spatial_pooled = global_mean_pool(
            torch.cat([spatial_out1, spatial_out2], dim=1), batch=spatial_batch.batch
        )

        temporal_out = self.temporal_dropout(self.temporal_relu(F.normalize(
            self._apply_heads(
                self.temporal_gat_conv(temporal_batch.x, temporal_batch.edge_index, temporal_batch.edge_attr),
                2,
            ),
            p=2,
            dim=1,
        )))
        temporal_pooled = global_mean_pool(temporal_out, batch=temporal_batch.batch)

        spectral_pooled = global_mean_pool(
            spectral_features.reshape(-1, self.hidden_dim), batch=spatial_batch.batch
        )

        final_embedding = self.spatial_dropout2(
            torch.cat([spatial_pooled, spectral_pooled, temporal_pooled], dim=1)
        )
        logits = self.classifier(final_embedding)

        if return_intermediates:
            return logits, {
                'node_features': node_features,
                'full_spatial_edge_index': full_spatial_edge_index,
                'spatial_edge_weights': spatial_edge_weights,
            }
        return logits
