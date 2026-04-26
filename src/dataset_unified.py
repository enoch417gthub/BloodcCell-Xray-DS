"""
dataset_unified.py
Unified data loading for both Blood Cell and Chest X-ray tasks
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
import os
import numpy as np
from config_unified import get_config


def get_transforms(img_size=224, mean=None, std=None, mode="train"):
    """
    Get transformation pipeline for images.
    
    Args:
        img_size: Target image size
        mean: Per-channel mean (if None, use dataset-specific)
        std: Per-channel std (if None, use dataset-specific)
        mode: "train", "val", or "test"
    """
    if mean is None:
        # Default ImageNet stats (fallback)
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    
    normalize = transforms.Normalize(mean=mean, std=std)
    
    if mode == "train":
        return transforms.Compose([
            transforms.Resize((img_size + 20, img_size + 20)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ])


def compute_dataset_stats(data_dir, img_size=224):
    """
    Compute mean and std of dataset.
    
    Args:
        data_dir: Path to training images folder (with class subfolders)
        img_size: Target image size
    
    Returns:
        mean, std: Lists of 3 values each
    """
    raw_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    
    dataset = datasets.ImageFolder(
        os.path.join(data_dir, "train"),
        transform=raw_transform
    )
    
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)
    
    mean = torch.zeros(3)
    std = torch.zeros(3)
    n_samples = 0
    
    for imgs, _ in loader:
        batch_samples = imgs.size(0)
        mean += imgs.mean(dim=[0, 2, 3]) * batch_samples
        std += imgs.std(dim=[0, 2, 3]) * batch_samples
        n_samples += batch_samples
    
    mean /= n_samples
    std /= n_samples
    
    return mean.tolist(), std.tolist()


def get_dataloaders(task="blood_cell"):
    """
    Get dataloaders for specified task.
    
    Args:
        task: "blood_cell" or "chest_xray"
    
    Returns:
        loaders: dict of DataLoaders
        class_names: list of class names
        config: task-specific config
    """
    config = get_config(task)
    data_dir = config["data_dir"]
    batch_size = config["batch_size"]
    num_workers = config["num_workers"]
    img_size = config["img_size"]
    
    # Get mean/std (compute if not provided)
    mean = config.get("mean")
    std = config.get("std")
    
    if mean is None or std is None:
        print(f"Computing dataset statistics for {task}...")
        mean, std = compute_dataset_stats(data_dir, img_size)
        print(f"Mean: {mean}")
        print(f"Std: {std}")
    
    # Create datasets
    train_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "train"),
        transform=get_transforms(img_size, mean, std, mode="train")
    )
    
    val_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "val"),
        transform=get_transforms(img_size, mean, std, mode="val")
    )
    
    test_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "test"),
        transform=get_transforms(img_size, mean, std, mode="val")
    )
    
    # Handle class imbalance with WeightedRandomSampler
    class_counts = []
    for class_idx in range(len(train_dataset.classes)):
        class_counts.append(len([y for _, y in train_dataset.samples if y == class_idx]))
    
    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    sample_weights = [class_weights[label] for _, label in train_dataset.samples]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=config["pin_memory"],
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config["pin_memory"],
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config["pin_memory"],
    )
    
    loaders = {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
    
    return loaders, train_dataset.classes, config