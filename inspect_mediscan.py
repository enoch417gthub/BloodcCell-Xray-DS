"""
inspect_mediscan.py
Deep Inspection Tool for MediScan AI - FIXED for Windows Unicode
"""

import os
import sys
import datetime
import json
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch
import torch.nn as nn

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from model_unified import MedicalImageClassifier
from dataset_unified import get_transforms

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ============================================================
# CONFIGURATION
# ============================================================
TASK_CONFIGS = {
    "blood_cell": {
        "name": "Blood Cell Classification (HemaScan)",
        "num_classes": 4,
        "base_filters": 32,
        "dropout_rate": 0.4,
        "class_names": ["eosinophil", "lymphocyte", "monocyte", "neutrophil"],
        "model_path": "checkpoints/blood_cell_best.pth",
        "mean": [0.6787, 0.6415, 0.6606],
        "std": [0.2624, 0.2616, 0.2591],
        "class_colors": {
            "eosinophil": "#FF2D55",
            "lymphocyte": "#00FF9C", 
            "monocyte": "#FFB800",
            "neutrophil": "#BF7FFF"
        }
    },
    "chest_xray": {
        "name": "Chest X-Ray Classification (PulmoScan)",
        "num_classes": 3,
        "base_filters": 64,
        "dropout_rate": 0.4,
        "class_names": ["normal", "pneumonia", "tuberculosis"],
        "model_path": "checkpoints/chest_xray_best.pth",
        "mean": [0.5032, 0.5082, 0.5102],
        "std": [0.2465, 0.2464, 0.2471],
        "class_colors": {
            "normal": "#00FF9C",
            "pneumonia": "#00BFFF",
            "tuberculosis": "#FFB800"
        }
    }
}

# ============================================================
# FEATURE MAP CAPTURE USING FORWARD HOOKS
# ============================================================
class FeatureCapture:
    """Capture intermediate layer outputs using PyTorch forward hooks"""
    
    def __init__(self):
        self.captures = {}
        self.hooks = []
    
    def register(self, model):
        """Register hooks on all ConvBlocks and GAP"""
        
        # Hook each ConvBlock in model.features
        for i, block in enumerate(model.features):
            hook = block.register_forward_hook(
                lambda m, inp, out, idx=i: self._capture(f'block{idx+1}', out.detach())
            )
            self.hooks.append(hook)
            print(f"  ✅ Hook registered: block{i+1}")
        
        # Hook GAP layer
        hook_gap = model.gap.register_forward_hook(
            lambda m, inp, out: self._capture('gap', out.detach())
        )
        self.hooks.append(hook_gap)
        print(f"  ✅ Hook registered: GAP")
        
        # Hook classifier output (logits)
        hook_logits = model.classifier.register_forward_hook(
            lambda m, inp, out: self._capture('logits', out.detach())
        )
        self.hooks.append(hook_logits)
        print(f"  ✅ Hook registered: Classifier output")
    
    def _capture(self, name, tensor):
        self.captures[name] = tensor
    
    def remove(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        print("  ✅ All hooks removed")

# ============================================================
# MATHEMATICAL DOCUMENTATION GENERATION (FIXED UNICODE)
# ============================================================
def write_mathematical_report(filepath, cfg, tensor_stats, conv_stats, prediction):
    """Write detailed mathematical breakdown of each operation"""
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("MEDISCAN AI - DEEP INSPECTION MATHEMATICAL REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Task: {cfg['name']}\n")
        f.write(f"Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Image: {prediction['image_path']}\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("1. PREPROCESSING MATHEMATICS\n")
        f.write("-" * 80 + "\n\n")
        
        f.write("1.1 RESIZE (224x224)\n")
        f.write("    Formula: Bilinear interpolation\n")
        f.write("    Each output pixel = weighted average of 4 nearest input pixels\n")
        f.write(f"    Input shape: {tensor_stats['original_size']}\n")
        f.write(f"    Output shape: {tensor_stats['resized_size']}\n\n")
        
        f.write("1.2 ToTensor Conversion\n")
        f.write("    Formula: pixel_float = pixel_uint8 / 255.0\n")
        f.write("    Range: [0, 255] uint8 -> [0.0, 1.0] float32\n")
        f.write("    Shape: (H, W, C) -> (C, H, W)\n\n")
        
        f.write("1.3 Normalization\n")
        f.write("    Formula: output[c] = (input[c] - mean[c]) / std[c]\n")
        f.write(f"    Mean (R,G,B): {cfg['mean']}\n")
        f.write(f"    Std (R,G,B): {cfg['std']}\n")
        f.write(f"    Resulting range: [{tensor_stats['min']:.3f}, {tensor_stats['max']:.3f}]\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("2. CNN LAYER MATHEMATICS\n")
        f.write("-" * 80 + "\n\n")
        
        for block_info in conv_stats:
            f.write(f"2.{block_info['block_num']} {block_info['name']}\n")
            f.write(f"    Input shape: {block_info['in_shape']}\n")
            f.write(f"    Output shape: {block_info['out_shape']}\n")
            f.write(f"    Operations:\n")
            f.write(f"      * Conv2d: {block_info['conv_params']:,} parameters\n")
            f.write(f"      * Formula: output[k,i,j] = sum_c sum_u sum_v weight[k,c,u,v] * input[c,i+u,j+v]\n")
            f.write(f"      * Kernel: 3x3, padding=1, stride=1\n")
            f.write(f"      * BatchNorm: x_hat = (x - mu) / sqrt(sigma^2 + eps), output = gamma * x_hat + beta\n")
            f.write(f"      * ReLU: output = max(0, input)\n")
            if block_info.get('pool'):
                f.write(f"      * MaxPool2d: 2x2 kernel, stride=2 (halves dimensions)\n")
                f.write(f"      * Formula: output = max(2x2 window)\n")
            f.write(f"    Feature map range: [{block_info['min']:.4f}, {block_info['max']:.4f}]\n")
            f.write(f"    Mean activation: {block_info['mean']:.4f}\n")
            f.write(f"    Std activation: {block_info['std']:.4f}\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("3. GLOBAL AVERAGE POOLING\n")
        f.write("-" * 80 + "\n\n")
        
        f.write("    Formula: output[c] = (1/(HxW)) x sum_i sum_j input[c,i,j]\n")
        f.write(f"    Input: {conv_stats[-1]['out_shape'] if conv_stats else 'unknown'}\n")
        f.write(f"    Output: (C, 1, 1) -> each channel -> single scalar\n")
        f.write(f"    Number of channels: {conv_stats[-1]['out_channels'] if conv_stats else 'N/A'}\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("4. CLASSIFIER HEAD (FULLY CONNECTED LAYERS)\n")
        f.write("-" * 80 + "\n\n")
        
        f.write("4.1 Flatten\n")
        f.write("    Shape: (C, 1, 1) -> (C)\n\n")
        
        f.write("4.2 Linear Layer 1: 256 -> 256\n")
        f.write("    Formula: output = input @ W^T + b\n")
        f.write("    Parameters: 256x256 + 256 = 65,792\n")
        f.write("    BatchNorm1d + ReLU + Dropout(0.4)\n\n")
        
        f.write("4.3 Linear Layer 2: 256 -> 128\n")
        f.write("    Formula: output = input @ W^T + b\n")
        f.write("    Parameters: 256x128 + 128 = 32,896\n")
        f.write("    ReLU + Dropout(0.2)\n\n")
        
        f.write("4.4 Linear Layer 3 (Output): 128 -> num_classes\n")
        f.write("    Raw logits (no softmax here)\n")
        f.write(f"    Parameters: 128x{cfg['num_classes']} + {cfg['num_classes']} = {128*cfg['num_classes']+cfg['num_classes']:,}\n\n")
        
        f.write("-" * 80 + "\n")
        f.write("5. SOFTMAX PROBABILITIES\n")
        f.write("-" * 80 + "\n\n")
        
        f.write("    Formula: P(class_i) = exp(z_i) / sum_j exp(z_j)\n")
        f.write("    Properties: All probabilities in [0,1], sum P = 1.0\n\n")
        
        f.write("    Results:\n")
        f.write(f"    Predicted class: {prediction['class'].upper()}\n")
        f.write(f"    Confidence: {prediction['confidence']:.2%}\n\n")
        
        f.write("    Full probability distribution:\n")
        for name, prob in zip(cfg['class_names'], prediction['probabilities']):
            bar = '█' * int(prob * 50)
            f.write(f"      {name:15s} {prob*100:6.2f}% {bar}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 80 + "\n")

# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================

def save_preprocessing_stages(orig_image, tensor, cfg, out_dir):
    """Save all preprocessing stage visualizations"""
    
    # 1. Original image
    orig_image.save(os.path.join(out_dir, "01_original_image.png"))
    
    # 2. Resized image (224x224)
    resized = orig_image.resize((224, 224), Image.Resampling.LANCZOS)
    resized.save(os.path.join(out_dir, "02_resized_224x224.png"))
    
    # 3. Per-channel normalized views
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    channels = ['Red', 'Green', 'Blue']
    colors = ['#FF2D55', '#00FF9C', '#00BFFF']
    
    for i, (ch_name, color) in enumerate(zip(channels, colors)):
        ch_data = tensor[i].numpy()
        im = axes[i].imshow(ch_data, cmap='RdBu_r', vmin=-2, vmax=2)
        axes[i].set_title(f'{ch_name} Channel\nmin={ch_data.min():.3f}, max={ch_data.max():.3f}', 
                         fontsize=10)
        axes[i].axis('off')
        plt.colorbar(im, ax=axes[i], fraction=0.046)
    
    plt.suptitle(f'Normalized Channel Views - Task: {cfg["name"]}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03_normalized_channels.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Preprocessing statistics bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    
    means = [tensor[c].mean().item() for c in range(3)]
    stds = [tensor[c].std().item() for c in range(3)]
    
    x = np.arange(3)
    width = 0.35
    
    bars1 = ax.bar(x - width/2, means, width, label='Mean', color='#00BFFF', alpha=0.8)
    bars2 = ax.bar(x + width/2, stds, width, label='Std Dev', color='#FFB800', alpha=0.8)
    
    ax.set_xlabel('Channel', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title('Preprocessing Statistics - Normalized Tensor', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Red', 'Green', 'Blue'])
    ax.legend()
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    ax.grid(True, alpha=0.3)
    
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                f'{bar.get_height():.3f}', ha='center', va='bottom' if bar.get_height() > 0 else 'top', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "04_preprocessing_stats.png"), dpi=150, bbox_inches='tight')
    plt.close()

def save_feature_maps(fmap, out_dir, block_name, block_num):
    """Save feature maps as grid visualization"""
    
    fmap = fmap[0].cpu().numpy()
    n_channels = fmap.shape[0]
    n = min(n_channels, 32)
    cols = 8
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 1.8))
    fig.suptitle(f'Block {block_num} Feature Maps\n{block_name} | Shape: {fmap.shape} | {n_channels} channels total',
                fontsize=12, fontweight='bold')
    
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    for i in range(n):
        fm = fmap[i]
        vmin, vmax = fm.min(), fm.max()
        axes[i].imshow(fm, cmap='viridis', vmin=vmin, vmax=vmax)
        axes[i].set_title(f'ch{i}', fontsize=6)
        axes[i].axis('off')
    
    for i in range(n, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"05_block{block_num}_feature_maps.png"), dpi=120, bbox_inches='tight')
    plt.close()
    
    # Channel means bar chart
    channel_means = fmap.mean(axis=(1, 2))
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(len(channel_means)), channel_means, color='steelblue', alpha=0.7)
    ax.set_xlabel('Channel Index', fontsize=12)
    ax.set_ylabel('Mean Activation', fontsize=12)
    ax.set_title(f'Block {block_num} - Average Activation per Channel', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-1, min(n_channels, 100))
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"06_block{block_num}_channel_means.png"), dpi=120, bbox_inches='tight')
    plt.close()

def save_gap_visualization(gap_tensor, out_dir, cfg):
    """Save GAP activations as bar chart"""
    
    gap = gap_tensor[0, :, 0, 0].cpu().numpy()
    n_channels = len(gap)
    sorted_idx = np.argsort(gap)[::-1]
    top_k = min(20, n_channels)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.bar(range(n_channels), gap, color='steelblue', alpha=0.7)
    ax1.set_xlabel('Channel Index', fontsize=12)
    ax1.set_ylabel('Activation Value', fontsize=12)
    ax1.set_title(f'GAP Activations - All {n_channels} Channels', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    colors = [cfg['class_colors'].get(c, '#00BFFF') for c in list(cfg['class_names'])[:top_k]]
    ax2.bar(range(top_k), gap[sorted_idx[:top_k]], color=colors, alpha=0.8)
    ax2.set_xlabel('Top Channel Rank', fontsize=12)
    ax2.set_ylabel('Activation Value', fontsize=12)
    ax2.set_title(f'Top {top_k} Most Active Channels', fontsize=12, fontweight='bold')
    ax2.set_xticks(range(top_k))
    ax2.set_xticklabels([f'#{idx}' for idx in sorted_idx[:top_k]], rotation=45, ha='right', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Global Average Pooling - Channel Activations', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "07_gap_activations.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save CSV
    import csv
    with open(os.path.join(out_dir, "gap_activations.csv"), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Channel_Index', 'Activation_Value'])
        for i, val in enumerate(gap):
            writer.writerow([i, val])

def save_softmax_visualization(probs, pred_idx, cfg, out_dir):
    """Save softmax probabilities as bar chart with confidence coloring"""
    
    prob_list = probs.cpu().numpy().tolist()
    pred_class = cfg['class_names'][pred_idx]
    colors = [cfg['class_colors'].get(name, '#6c757d') for name in cfg['class_names']]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    bars = ax1.bar(cfg['class_names'], [p * 100 for p in prob_list], 
                   color=colors, alpha=0.8, edgecolor='black', linewidth=1)
    ax1.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=10, fontweight='bold')
    ax1.set_ylim(0, 105)
    ax1.set_ylabel('Probability (%)', fontsize=12)
    ax1.set_title(f'Softmax Probabilities\nPrediction: {pred_class.upper()} (Confidence: {prob_list[pred_idx]*100:.1f}%)',
                 fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    sizes = [prob_list[pred_idx], 1 - prob_list[pred_idx]]
    labels = [f'{pred_class.upper()}\n{prob_list[pred_idx]*100:.1f}%', 'Other Classes']
    colors_donut = [cfg['class_colors'].get(pred_class, '#00FF9C'), '#2a2a2a']
    
    wedges, texts, autotexts = ax2.pie(sizes, labels=labels, colors=colors_donut,
                                        autopct='%1.1f%%', startangle=90,
                                        textprops={'fontsize': 10, 'fontweight': 'bold'})
    
    centre_circle = plt.Circle((0, 0), 0.70, fc='white', linewidth=2, edgecolor='white')
    ax2.add_artist(centre_circle)
    ax2.set_title('Confidence Distribution', fontsize=12, fontweight='bold')
    
    plt.suptitle(f'Classification Results - {cfg["name"]}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "08_softmax_probabilities.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Save CSV
    import csv
    with open(os.path.join(out_dir, "predictions.csv"), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Class', 'Probability', 'Probability_%'])
        for name, prob in zip(cfg['class_names'], prob_list):
            writer.writerow([name, prob, f"{prob*100:.2f}%"])

def save_layer_statistics(conv_stats, out_dir):
    """Save layer-by-layer statistics as visualization"""
    
    if not conv_stats:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    blocks = [s['block_num'] for s in conv_stats]
    heights = [s['out_h'] for s in conv_stats]
    axes[0, 0].plot(blocks, heights, 'o-', linewidth=2, markersize=8, color='#00BFFF')
    axes[0, 0].set_xlabel('Block Number', fontsize=12)
    axes[0, 0].set_ylabel('Height/Width (pixels)', fontsize=12)
    axes[0, 0].set_title('Spatial Dimension Reduction', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')
    
    channels = [s['out_channels'] for s in conv_stats]
    axes[0, 1].bar(blocks, channels, color='#FF2D55', alpha=0.7)
    axes[0, 1].set_xlabel('Block Number', fontsize=12)
    axes[0, 1].set_ylabel('Number of Channels', fontsize=12)
    axes[0, 1].set_title('Channel Depth Progression', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    means = [s['mean'] for s in conv_stats]
    axes[1, 0].plot(blocks, means, 'o-', linewidth=2, markersize=8, color='#FFB800')
    axes[1, 0].set_xlabel('Block Number', fontsize=12)
    axes[1, 0].set_ylabel('Mean Activation', fontsize=12)
    axes[1, 0].set_title('Mean Activation per Block', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    stds = [s['std'] for s in conv_stats]
    axes[1, 1].plot(blocks, stds, 'o-', linewidth=2, markersize=8, color='#BF7FFF')
    axes[1, 1].set_xlabel('Block Number', fontsize=12)
    axes[1, 1].set_ylabel('Standard Deviation', fontsize=12)
    axes[1, 1].set_title('Activation Variance per Block', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Layer-by-Layer Statistics', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "09_layer_statistics.png"), dpi=150, bbox_inches='tight')
    plt.close()

# ============================================================
# MAIN INSPECTION FUNCTION
# ============================================================
def run_deep_inspection(image_path, task="blood_cell", model=None, transform=None):
    """Run complete deep inspection on an image."""
    
    print("\n" + "="*80)
    print(f"MediScan Deep Inspection - {task.upper()}")
    print("="*80)
    print(f"Image: {image_path}")
    
    cfg = TASK_CONFIGS[task]
    
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    base_name = Path(image_path).stem
    out_dir = os.path.join("mediscan_exports", f"{timestamp}_{base_name}_{task}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n✅ Output directory: {out_dir}")
    
    print("\n📷 Loading image...")
    original_image = Image.open(image_path).convert("RGB")
    original_size = original_image.size
    print(f"   Original size: {original_size[0]}x{original_size[1]}")
    
    if transform is None:
        print("\n🔧 Creating preprocessing pipeline...")
        transform = get_transforms(224, cfg['mean'], cfg['std'], 'val')
        print(f"   Resize: 224x224")
        print(f"   Normalization: mean={cfg['mean']}, std={cfg['std']}")
    
    print("\n⚙️ Applying preprocessing...")
    tensor = transform(original_image)
    print(f"   Tensor shape: {tensor.shape}")
    print(f"   Value range: [{tensor.min():.3f}, {tensor.max():.3f}]")
    print(f"   Mean per channel: [{tensor[0].mean():.3f}, {tensor[1].mean():.3f}, {tensor[2].mean():.3f}]")
    
    if model is None:
        print(f"\n🤖 Loading {task} model...")
        model = MedicalImageClassifier(
            num_classes=cfg['num_classes'],
            base_filters=cfg['base_filters'],
            dropout_rate=cfg['dropout_rate']
        )
        checkpoint = torch.load(cfg['model_path'], map_location='cpu')
        model.load_state_dict(checkpoint)
        model.eval()
        print(f"   Model loaded from: {cfg['model_path']}")
        print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n📡 Registering forward hooks for layer capture...")
    capture = FeatureCapture()
    capture.register(model)
    
    print("\n🚀 Running forward pass...")
    input_tensor = tensor.unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = probs.argmax().item()
        confidence = probs[pred_idx].item()
    
    capture.remove()
    print(f"\n✅ Forward pass complete!")
    print(f"   Prediction: {cfg['class_names'][pred_idx].upper()}")
    print(f"   Confidence: {confidence:.2%}")
    
    print("\n📊 Analyzing captured layers...")
    conv_stats = []
    for block_num in range(1, 6):
        fmap_key = f'block{block_num}'
        if fmap_key in capture.captures:
            fmap = capture.captures[fmap_key]
            shape = fmap.shape
            conv_stats.append({
                "block_num": block_num,
                "name": f"ConvBlock {block_num}",
                "in_shape": f"(1, {shape[1]}, {shape[2]}, {shape[3]})" if block_num == 1 else conv_stats[-1]['out_shape'] if conv_stats else "unknown",
                "out_shape": f"(1, {shape[1]}, {shape[2]}, {shape[3]})",
                "out_h": shape[2],
                "out_w": shape[3],
                "out_channels": shape[1],
                "conv_params": 0,
                "min": fmap.min().item(),
                "max": fmap.max().item(),
                "mean": fmap.mean().item(),
                "std": fmap.std().item(),
                "pool": block_num < 5
            })
            print(f"   Block {block_num}: shape={shape}, range=[{fmap.min():.4f}, {fmap.max():.4f}]")
    
    tensor_stats = {
        "original_size": original_size,
        "resized_size": (224, 224),
        "min": tensor.min().item(),
        "max": tensor.max().item(),
        "mean": tensor.mean().item(),
        "std": tensor.std().item()
    }
    
    prediction = {
        "image_path": image_path,
        "class": cfg['class_names'][pred_idx],
        "confidence": confidence,
        "probabilities": probs.cpu().numpy().tolist(),
        "logits": logits.cpu().numpy().tolist()
    }
    
    print("\n💾 Saving visualizations and reports...")
    save_preprocessing_stages(original_image, tensor, cfg, out_dir)
    print("   ✅ Preprocessing stages saved")
    
    for block_num in range(1, 6):
        fmap_key = f'block{block_num}'
        if fmap_key in capture.captures:
            save_feature_maps(capture.captures[fmap_key], out_dir, f"ConvBlock {block_num}", block_num)
    print("   ✅ Feature maps saved")
    
    if 'gap' in capture.captures:
        save_gap_visualization(capture.captures['gap'], out_dir, cfg)
        print("   ✅ GAP activations saved")
    
    save_softmax_visualization(probs, pred_idx, cfg, out_dir)
    print("   ✅ Probability visualizations saved")
    
    save_layer_statistics(conv_stats, out_dir)
    print("   ✅ Layer statistics saved")
    
    report_path = os.path.join(out_dir, "MATHEMATICAL_REPORT.txt")
    write_mathematical_report(report_path, cfg, tensor_stats, conv_stats, prediction)
    print("   ✅ Mathematical report saved")
    
    summary = {
        "timestamp": timestamp,
        "task": task,
        "image_path": image_path,
        "image_name": Path(image_path).name,
        "original_size": original_size,
        "prediction": prediction,
        "tensor_stats": tensor_stats,
        "layer_stats": conv_stats
    }
    
    with open(os.path.join(out_dir, "summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    print("   ✅ JSON summary saved")
    
    print("\n" + "="*80)
    print(f"✅ DEEP INSPECTION COMPLETE!")
    print(f"📁 Output folder: {out_dir}")
    print("="*80 + "\n")
    
    return out_dir

def batch_inspect(folder_path, task="blood_cell"):
    """Process all images in a folder"""
    
    supported = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    images = [f for f in os.listdir(folder_path) if f.lower().endswith(supported)]
    
    if not images:
        print(f"No supported images found in {folder_path}")
        return
    
    print(f"\n📁 Found {len(images)} images to process")
    
    for i, img_file in enumerate(images, 1):
        print(f"\n[{i}/{len(images)}] Processing: {img_file}")
        img_path = os.path.join(folder_path, img_file)
        try:
            run_deep_inspection(img_path, task)
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    print(f"\n✅ Batch processing complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MediScan Deep Inspection Tool')
    parser.add_argument('--image', type=str, help='Path to single image')
    parser.add_argument('--folder', type=str, help='Path to folder for batch processing')
    parser.add_argument('--task', type=str, default='blood_cell', 
                       choices=['blood_cell', 'chest_xray'],
                       help='Task to use for classification')
    parser.add_argument('--output', type=str, default='mediscan_exports',
                       help='Output directory (default: mediscan_exports)')
    
    args = parser.parse_args()
    
    if args.image:
        run_deep_inspection(args.image, args.task)
    elif args.folder:
        batch_inspect(args.folder, args.task)
    else:
        print("Please provide --image or --folder argument")
        print("\nExamples:")
        print("  python inspect_mediscan.py --image sample.jpg --task blood_cell")
        print("  python inspect_mediscan.py --folder ./test_images --task chest_xray")