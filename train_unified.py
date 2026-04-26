"""
train_unified.py
Unified training script for both blood cell and chest X-ray tasks
"""

import sys
import os
import argparse
sys.path.insert(0, 'src')

import torch
from tqdm import tqdm

from config_unified import get_config, set_seed
from model_unified import create_model
from dataset_unified import get_dataloaders


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    n_samples = 0
    
    pbar = tqdm(loader, desc="Train", leave=False)
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item() * imgs.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n_samples += imgs.size(0)
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    return total_loss / n_samples, correct / n_samples


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    n_samples = 0
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Val", leave=False)
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            
            total_loss += loss.item() * imgs.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            n_samples += imgs.size(0)
    
    return total_loss / n_samples, correct / n_samples


def train_task(task="blood_cell", epochs=None):
    """Train model for specific task"""
    
    config = get_config(task)
    
    if epochs:
        config["num_epochs"] = epochs
    
    set_seed(config["seed"])
    
    print(f"\n{'='*60}")
    print(f"Training: {config['task']}")
    print(f"Classes: {config['class_names']}")
    print(f"Number of classes: {config['num_classes']}")
    print(f"Device: {config['device']}")
    print(f"{'='*60}")
    
    # Load data
    print("\nLoading data...")
    loaders, class_names, config = get_dataloaders(task)
    print(f"Train samples: {len(loaders['train'].dataset)}")
    print(f"Val samples: {len(loaders['val'].dataset)}")
    print(f"Test samples: {len(loaders['test'].dataset)}")
    
    # Create model
    model = create_model(task).to(config["device"])
    params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {params:,}")
    
    # Loss and optimizer
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    
    # Simple scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["num_epochs"]
    )
    
    # Training
    best_val_acc = 0.0
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    
    print(f"\nStarting training for {config['num_epochs']} epochs...\n")
    
    for epoch in range(1, config["num_epochs"] + 1):
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], optimizer, criterion, config["device"]
        )
        val_loss, val_acc = validate(
            model, loaders["val"], criterion, config["device"]
        )
        scheduler.step()
        
        print(f"Epoch {epoch:3d}/{config['num_epochs']} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config["model_path"])
            print(f"  → New best model saved! (val_acc={val_acc:.4f})")
    
    print(f"\n{'='*60}")
    print(f"Training Complete for {config['task']}!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {config['model_path']}")
    print(f"{'='*60}")
    
    return model, loaders, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="blood_cell",
                        choices=["blood_cell", "chest_xray"])
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    
    train_task(args.task, args.epochs)


if __name__ == "__main__":
    # Required for Windows multiprocessing
    from torch.multiprocessing import freeze_support
    freeze_support()
    main()