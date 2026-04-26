"""
compute_xray_stats.py
Compute mean and std for chest X-ray dataset
"""

import sys
sys.path.insert(0, 'src')

from dataset_unified import compute_dataset_stats

if __name__ == "__main__":
    print("Computing Chest X-Ray dataset statistics...")
    print("This may take a few minutes...")
    
    mean, std = compute_dataset_stats("data/chest_xray", img_size=224)
    
    print("\n" + "="*50)
    print("UPDATE config_unified.py WITH THESE VALUES:")
    print("="*50)
    print(f"\nCHEST_XRAY_CONFIG['mean'] = {mean}")
    print(f"CHEST_XRAY_CONFIG['std'] = {std}")