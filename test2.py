
import sys
sys.path.insert(0, 'src')
import torch
from config_unified import get_config
from model_unified import create_model
from dataset_unified import get_dataloaders
from sklearn.metrics import classification_report

config = get_config('chest_xray')
loaders, class_names, _ = get_dataloaders('chest_xray')

model = create_model('chest_xray').to(config['device'])
model.load_state_dict(torch.load(config['model_path']))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for imgs, labels in loaders['val']:
        imgs = imgs.to(config['device'])
        preds = model(imgs).argmax(1).cpu()
        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())

print('\nClassification Report:')
print(classification_report(all_labels, all_preds, target_names=class_names))
