"""
test_xray_model.py
Test the trained Chest X-Ray model (Windows-compatible)
"""

import sys
import os
sys.path.insert(0, 'src')

import torch
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def main():
    print("="*60)
    print("Testing Chest X-Ray Model")
    print("="*60)
    
    from config_unified import get_config
    from model_unified import create_model
    from dataset_unified import get_dataloaders
    
    # Load config and data
    config = get_config("chest_xray")
    loaders, class_names, _ = get_dataloaders("chest_xray")
    
    # Load model
    model = create_model("chest_xray").to(config["device"])
    model_path = config["model_path"]
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first:")
        print("  python train_unified.py --task chest_xray --epochs 50")
        return
    
    model.load_state_dict(torch.load(model_path, map_location=config["device"]))
    model.eval()
    print(f"✅ Model loaded from {model_path}")
    
    # Evaluate on validation set
    print("\n" + "="*60)
    print("VALIDATION SET EVALUATION")
    print("="*60)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for imgs, labels in loaders['val']:
            imgs = imgs.to(config["device"])
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix (counts):")
    print("Predicted →")
    print("         " + "".join(f"{name[:4]:>6}" for name in class_names))
    for i, name in enumerate(class_names):
        print(f"{name[:4]:<10} " + "".join(f"{cm[i][j]:>6}" for j in range(3)))
    
    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    for i, name in enumerate(class_names):
        correct = cm[i][i]
        total = sum(cm[i])
        acc = correct / total if total > 0 else 0
        print(f"  {name:12s}: {acc:.4f} ({correct}/{total})")
    
    overall_acc = np.sum(np.diag(cm)) / np.sum(cm)
    print(f"\nOverall Validation Accuracy: {overall_acc:.4f} ({overall_acc*100:.2f}%)")
    
    return all_preds, all_labels

if __name__ == "__main__":
    # Required for Windows multiprocessing
    from torch.multiprocessing import freeze_support
    freeze_support()
    main()