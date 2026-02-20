from __future__ import annotations

from typing import Optional

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F



def _normalize_map(heatmap: torch.Tensor) -> torch.Tensor:
    heatmap = heatmap - heatmap.min()
    denom = heatmap.max().clamp(min=1e-8)
    return heatmap / denom



def compute_saliency_map(model: torch.nn.Module, image_tensor: torch.Tensor) -> np.ndarray:
    model.eval()
    x = image_tensor.clone().detach().requires_grad_(True)
    logits = model(x)
    score = logits.squeeze()

    model.zero_grad(set_to_none=True)
    score.backward()

    grad = x.grad.detach().abs().squeeze(0)
    saliency = grad.max(dim=0).values
    saliency = _normalize_map(saliency)
    return saliency.cpu().numpy()



def compute_gradcam_map(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_layer: Optional[torch.nn.Module] = None,
) -> np.ndarray:
    if target_layer is None:
        if not hasattr(model, "layer4"):
            return compute_saliency_map(model, image_tensor)
        target_layer = model.layer4[-1]

    activations = []
    gradients = []

    def fwd_hook(_module, _input, output):
        activations.append(output.detach())

    def bwd_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.eval()
    logits = model(image_tensor)
    score = logits.squeeze()

    model.zero_grad(set_to_none=True)
    score.backward()

    h1.remove()
    h2.remove()

    if not activations or not gradients:
        return compute_saliency_map(model, image_tensor)

    acts = activations[-1]
    grads = gradients[-1]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1)
    cam = F.relu(cam)
    cam = F.interpolate(cam.unsqueeze(1), size=image_tensor.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam.squeeze(0).squeeze(0)
    cam = _normalize_map(cam)
    return cam.cpu().numpy()



def heatmap_overlay(base_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Creates RGB overlay from base image [0,1] and heatmap [0,1]."""
    base = np.clip(base_image, 0.0, 1.0)
    heat = np.clip(heatmap, 0.0, 1.0)
    colored = cm.jet(heat)[..., :3]
    overlay = (1 - alpha) * base + alpha * colored
    return np.clip(overlay, 0.0, 1.0)
