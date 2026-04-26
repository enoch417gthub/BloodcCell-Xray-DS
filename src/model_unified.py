"""
model_unified.py
Unified CNN model that works for both Blood Cell and Chest X-ray tasks
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=True, spatial_dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if spatial_dropout > 0:
            layers.append(nn.Dropout2d(spatial_dropout))
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)


class MedicalImageClassifier(nn.Module):
    """
    Unified CNN for medical image classification.
    Works for both blood cell (4 classes) and chest X-ray (3 classes).
    
    Input shape: (batch, 3, 224, 224)
    Output shape: (batch, num_classes)
    """
    
    def __init__(self, num_classes=4, base_filters=32, dropout_rate=0.4):
        super().__init__()
        
        f = base_filters
        
        # Feature extractor
        self.features = nn.Sequential(
            ConvBlock(3, f, pool=True),           # 224 -> 112
            ConvBlock(f, 2*f, pool=True),         # 112 -> 56
            ConvBlock(2*f, 4*f, pool=True),       # 56 -> 28
            ConvBlock(4*f, 8*f, pool=True),       # 28 -> 14
            ConvBlock(8*f, 8*f, pool=False, spatial_dropout=0.1),  # 14 -> 14
        )
        
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(output_size=1)
        
        # Classifier head
        n_feat = 8 * f
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_feat, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x


def create_model(task="blood_cell"):
    """
    Factory function to create model for specific task.
    
    Args:
        task: "blood_cell" or "chest_xray"
    
    Returns:
        model: Initialized model
    """
    from config_unified import get_config
    
    config = get_config(task)
    
    model = MedicalImageClassifier(
        num_classes=config["num_classes"],
        base_filters=config["base_filters"],
        dropout_rate=config["dropout_rate"],
    )
    
    return model


if __name__ == "__main__":
    # Test both configurations
    print("Testing Blood Cell Model (4 classes):")
    model_bc = create_model("blood_cell")
    dummy = torch.randn(2, 3, 224, 224)
    out = model_bc(dummy)
    print(f"  Output shape: {out.shape}")
    params = sum(p.numel() for p in model_bc.parameters())
    print(f"  Parameters: {params:,}")
    
    print("\nTesting Chest X-Ray Model (3 classes):")
    model_cx = create_model("chest_xray")
    out = model_cx(dummy)
    print(f"  Output shape: {out.shape}")
    params = sum(p.numel() for p in model_cx.parameters())
    print(f"  Parameters: {params:,}")