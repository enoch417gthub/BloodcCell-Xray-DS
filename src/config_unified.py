"""
config_unified.py
Unified configuration for Medical AI Classifier (Blood Cells + Chest X-ray)
"""

import torch
import os

# ============================================================
# COMMON CONFIG
# ============================================================
COMMON_CONFIG = {
    "img_size": 224,
    "batch_size": 32,
    "num_workers": 4,
    "pin_memory": True,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
    
    # Training
    "num_epochs": 50,
    "optimizer": "adamw",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "momentum": 0.9,
    
    # Scheduler
    "scheduler": "cosine",
    "warmup_epochs": 5,
    "min_lr_ratio": 0.01,
    
    # Regularisation
    "dropout_rate": 0.4,
    "label_smoothing": 0.1,
    "patience": 10,
    
    # Paths
    "base_data_dir": "data",
    "checkpoint_dir": "checkpoints",
    "log_dir": "runs",
}

# ============================================================
# BLOOD CELL CONFIG (4 classes)
# ============================================================
BLOOD_CELL_CONFIG = {
    "name": "blood_cell",
    "task": "Blood Cell Classification",
    "num_classes": 4,
    "class_names": ["eosinophil", "lymphocyte", "monocyte", "neutrophil"],
    "data_dir": "data/blood_cell",
    "model_path": "checkpoints/blood_cell_best.pth",
    
    # Architecture
    "base_filters": 32,
    "num_blocks": 5,
    
    # Normalisation stats (computed from dataset)
    "mean": [0.6787, 0.6415, 0.6606],
    "std": [0.2624, 0.2616, 0.2591],
}

# ============================================================
# CHEST X-RAY CONFIG (3 classes)
# ============================================================
CHEST_XRAY_CONFIG = {
    "name": "chest_xray",
    "task": "Chest X-Ray Classification",
    "num_classes": 3,
    "class_names": ["normal", "pneumonia", "tuberculosis"],
    "data_dir": "data/chest_xray",
    "model_path": "checkpoints/chest_xray_best.pth",
    
    # Architecture
    "base_filters": 64,
    "num_blocks": 5,
    
    # Normalisation stats (UPDATED with computed values)
    "mean": [0.5031648874282837, 0.5082035660743713, 0.5101665258407593],
    "std": [0.24653802812099457, 0.24637344479560852, 0.24707625806331635],
}

# ============================================================
# UTILITIES
# ============================================================
def set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_config(task="blood_cell"):
    """Get configuration for specific task"""
    if task == "blood_cell":
        config = {**COMMON_CONFIG, **BLOOD_CELL_CONFIG}
    elif task == "chest_xray":
        config = {**COMMON_CONFIG, **CHEST_XRAY_CONFIG}
    else:
        raise ValueError(f"Unknown task: {task}")
    return config