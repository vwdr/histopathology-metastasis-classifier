from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BinaryTargetDataset(Dataset):
    """Wraps torchvision PCAM to guarantee float labels in shape [1]."""

    def __init__(self, base_dataset: Dataset):
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        image, target = self.base_dataset[idx]
        if isinstance(target, (list, tuple)):
            target = target[0]
        if hasattr(target, "shape") and getattr(target, "shape", None) not in (None, ()):  # numpy scalar/array
            target = float(target[0])
        target_tensor = torch.tensor([float(target)], dtype=torch.float32)
        return image, target_tensor


@dataclass
class LoaderBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader



def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )



def maybe_subset(dataset: Dataset, fraction: Optional[float], seed: int) -> Dataset:
    if fraction is None or fraction >= 1.0:
        return dataset
    if fraction <= 0:
        raise ValueError("fraction must be > 0")

    subset_size = max(1, int(len(dataset) * fraction))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:subset_size].tolist()
    return Subset(dataset, indices)



def make_pcam_loaders(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    image_size: int,
    download: bool,
    train_fraction: Optional[float] = None,
    val_fraction: Optional[float] = None,
    test_fraction: Optional[float] = None,
    seed: int = 42,
) -> LoaderBundle:
    train_ds = datasets.PCAM(
        root=data_dir,
        split="train",
        transform=build_transforms(image_size=image_size, train=True),
        download=download,
    )
    val_ds = datasets.PCAM(
        root=data_dir,
        split="val",
        transform=build_transforms(image_size=image_size, train=False),
        download=download,
    )
    test_ds = datasets.PCAM(
        root=data_dir,
        split="test",
        transform=build_transforms(image_size=image_size, train=False),
        download=download,
    )

    train_ds = BinaryTargetDataset(maybe_subset(train_ds, train_fraction, seed))
    val_ds = BinaryTargetDataset(maybe_subset(val_ds, val_fraction, seed + 1))
    test_ds = BinaryTargetDataset(maybe_subset(test_ds, test_fraction, seed + 2))

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return LoaderBundle(train=train_loader, val=val_loader, test=test_loader)



def denormalize_tensor(image_tensor: torch.Tensor) -> torch.Tensor:
    """Converts normalized tensor back to image range [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=image_tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image_tensor.device).view(3, 1, 1)
    return (image_tensor * std + mean).clamp(0, 1)
