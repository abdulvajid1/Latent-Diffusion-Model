"""Perceptual reconstruction loss (LPIPS) using frozen VGG16 features.

Why this exists:
    Pixel losses like MSE treat every pixel independently and tend to produce
    blurry reconstructions. LPIPS compares two images in the feature space of a
    pretrained VGG16 network so the VAE preserves edges, shapes, and texture.

Input contract:
    x_pred, x_target: float tensors of shape (B, 3, H, W) with values in [-1, 1].
Output contract:
    Per-image perceptual distance of shape (B,). Lower is more similar (0 when identical).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16

from .config import LpipsConfig

# ImageNet normalization constants for inputs scaled to [0, 1].
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# Channel counts at VGG16's relu1_2, relu2_2, relu3_3, relu4_3, relu5_3 layers.
_VGG16_CHANNELS = (64, 128, 256, 512, 512)


class LPIPS(nn.Module):
    """Learned Perceptual Image Patch Similarity (VGG16 backbone).

    Note:
        This implementation uses fixed positive 1x1 projections initialized to
        1 / C (equivalent to channel-mean distance at each scale) and keeps all
        parameters frozen so it acts as a stable loss during VAE training.
        To use calibrated human-perceptual weights, load pretrained LPIPS
        linear weights into ``self.projections``.
    """

    def __init__(
        self,
        config: LpipsConfig | None = None,
        *,
        pretrained_weights: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.config = config or LpipsConfig()
        self.eps = eps

        if self.config.pretrained_model != "vgg":
            raise ValueError(
                f"Unsupported pretrained_model='{self.config.pretrained_model}'. "
                "Only 'vgg' (VGG16) is currently supported."
            )

        if len(self.config.feature_extract_layers) != len(_VGG16_CHANNELS):
            raise ValueError(
                f"Expected {len(_VGG16_CHANNELS)} VGG16 slice indices, "
                f"got {len(self.config.feature_extract_layers)}."
            )

        weights = VGG16_Weights.DEFAULT if pretrained_weights else None
        backbone = vgg16(weights=weights).features
        backbone.eval()

        # Freeze VGG16 so gradients only flow back into the VAE, never the loss network.
        for param in backbone.parameters():
            param.requires_grad_(False)

        self.feature_slices = self._build_slices(
            backbone, self.config.feature_extract_layers
        )
        self.projections = self._build_projections(
            _VGG16_CHANNELS, use_dropout=self.config.use_dropout
        )
        self.pool = nn.AdaptiveAvgPool2d(output_size=(1, 1))

        # Shift/scale ImageNet stats so inputs in [-1, 1] normalize identically to [0, 1]:
        # (x - (2*mean - 1)) / (2*std) == (x_01 - mean) / std
        mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1) * 2.0 - 1.0
        std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1) * 2.0
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    @staticmethod
    def _build_slices(
        backbone: nn.Sequential, end_indices: tuple[int, ...]
    ) -> nn.ModuleList:
        slices = nn.ModuleList()
        start = 0
        for end in end_indices:
            slices.append(backbone[start:end])
            start = end
        return slices

    @staticmethod
    def _build_projections(
        channel_counts: tuple[int, ...], *, use_dropout: bool
    ) -> nn.ModuleList:
        projections = nn.ModuleList()
        for in_channels in channel_counts:
            proj = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)
            # Uniform positive weights give non-negative, scale-balanced distances
            # and guarantee LPIPS(x, x) == 0.
            nn.init.constant_(proj.weight, 1.0 / in_channels)
            proj.weight.requires_grad_(False)

            layers: list[nn.Module] = [nn.Dropout2d(), proj] if use_dropout else [proj]
            projections.append(nn.Sequential(*layers))
        return projections

    def _to_imagenet_norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.std + self.eps)  # type: ignore[operator]

    def _unit_norm(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, p=2, dim=1, eps=self.eps)

    def _extract_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        for feature_slice in self.feature_slices:
            x = feature_slice(x)
            features.append(x)
        return features

    def forward(self, x_pred: torch.Tensor, x_target: torch.Tensor) -> torch.Tensor:
        # 1. Normalize both images from [-1, 1] into VGG16's ImageNet input space.
        x_pred = self._to_imagenet_norm(x_pred)
        x_target = self._to_imagenet_norm(x_target)

        # 2. Extract multi-scale feature maps from each frozen VGG16 stage.
        pred_features = self._extract_features(x_pred)
        target_features = self._extract_features(x_target)

        # 3. Accumulate spatially averaged L2 distance at each scale.
        batch_size = x_pred.shape[0]
        total_distance = x_pred.new_zeros(batch_size)

        for feat_pred, feat_target, proj in zip(
            pred_features, target_features, self.projections
        ):
            sq_diff = (self._unit_norm(feat_pred) - self._unit_norm(feat_target)) ** 2
            weighted = proj(sq_diff)  # (B, 1, H_l, W_l)
            total_distance = total_distance + self.pool(weighted).view(batch_size)

        return total_distance  # (B,)


if __name__ == "__main__":
    config = LpipsConfig()
    # pretrained_weights=False keeps the sanity check fast and offline.
    criterion = LPIPS(config, pretrained_weights=False)

    img_a = torch.randn(2, 3, 64, 64).clamp(-1, 1)
    img_b = torch.randn(2, 3, 64, 64).clamp(-1, 1)

    same_dist = criterion(img_a, img_a)
    diff_dist = criterion(img_a, img_b)

    print("Output shape:", same_dist.shape)
    print("Same image distance (expect ~0):", same_dist.tolist())
    print("Diff image distance (expect >0):", diff_dist.tolist())
