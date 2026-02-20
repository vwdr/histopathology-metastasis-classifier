from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import (
    ResNet50_Weights,
    ViT_B_16_Weights,
    resnet50,
    vit_b_16,
)


SUPPORTED_BACKBONES = {"resnet50", "vit_b_16"}


def create_model(backbone: str, pretrained: bool = True) -> nn.Module:
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone '{backbone}'. Supported: {sorted(SUPPORTED_BACKBONES)}")

    if backbone == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model

    weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    model = vit_b_16(weights=weights)
    model.heads.head = nn.Linear(model.heads.head.in_features, 1)
    return model


def backbone_default_image_size(backbone: str) -> int:
    if backbone == "vit_b_16":
        return 224
    return 96


def logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits)
