"""
test_xray_data.py
Quick test to verify X-ray data loading
"""

import sys
sys.path.insert(0, 'src')

import torch
from dataset_unified import get_dataloaders

def main():
    print("="*60)
    print("Testing Chest X-Ray Data Loading")
    print("="*60)
    
    try:
        loaders, class_names, config = get_dataloaders("chest_xray")
        
        print(f"\n✅ Data loaded successfully!")
        print(f"Classes: {class_names}")
        print(f"Train batches: {len(loaders['train'])}")
        print(f"Val batches: {len(loaders['val'])}")
        print(f"Test batches: {len(loaders['test'])}")
        
        # Get a sample batch
        imgs, labels = next(iter(loaders['train']))
        print(f"\nSample batch:")
        print(f"  Images shape: {imgs.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Labels range: {labels.min().item()} - {labels.max().item()}")
        print(f"  Image range: {imgs.min().item():.2f} - {imgs.max().item():.2f}")
        
        print("\n✅ All tests passed! Ready for training.")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()