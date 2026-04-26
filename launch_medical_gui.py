"""
launch_medical_gui.py
Launcher for MediScan AI
"""

import os
import sys

print("="*50)
print("  MediScan AI - Unified Medical Diagnostic System")
print("="*50)

# Check models
blood_model = "checkpoints/blood_cell_best.pth"
xray_model = "checkpoints/chest_xray_best.pth"

if not os.path.exists(blood_model):
    print(f"⚠️ Blood cell model not found at {blood_model}")
if not os.path.exists(xray_model):
    print(f"⚠️ X-ray model not found at {xray_model}")

print("\nLaunching GUI...")

from gui_unified import UnifiedMedicalAIGUI
app = UnifiedMedicalAIGUI()
app.run()