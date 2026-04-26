"""
update_xray_config.py
Update the X-ray config with computed statistics
"""

import sys
sys.path.insert(0, 'src')

from dataset_unified import compute_dataset_stats

if __name__ == "__main__":
    print("="*60)
    print("Computing Chest X-Ray Dataset Statistics")
    print("="*60)
    
    mean, std = compute_dataset_stats("data/chest_xray", img_size=224)
    
    print("\n" + "="*60)
    print("ADD THESE TO config_unified.py:")
    print("="*60)
    print(f"""
# Update CHEST_XRAY_CONFIG in config_unified.py:
CHEST_XRAY_CONFIG = {{
    # ... other settings ...
    "mean": {mean},
    "std": {std},
}}
    """)
    
    # Also save to a file
    with open("xray_stats.txt", "w") as f:
        f.write(f"Mean: {mean}\n")
        f.write(f"Std: {std}\n")
    
    print("\n✅ Stats saved to xray_stats.txt")