import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import gradio as gr
import os

# ==========================================
# 1. DEFINE YOUR MODEL ARCHITECTURE
# ==========================================
class BloodCellCNN(nn.Module):
    def __init__(self):
        super(BloodCellCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 56 * 56, 128)
        self.fc2 = nn.Linear(128, 8)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ==========================================
# 2. LOAD MODEL & PREPROCESSING
# ==========================================
CLASS_NAMES = [
    'basophil', 'eosinophil', 'erythroblast', 'ig',
    'lymphocyte', 'monocyte', 'neutrophil', 'platelet'
]

# Initialize model on CPU for cloud hosting
model = BloodCellCNN()
# Resolve model path relative to this script so running from other CWDs still works
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'best_blood_cell_model.pth')
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Place the file there or update MODEL_PATH.")
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
model.eval()

# Transform pipeline matching training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==========================================
# 3. PREDICTION FUNCTION FOR GRADIO
# ==========================================
def predict(image):
    if image is None:
        return None
    
    # Preprocess image
    image = image.convert('RGB')
    tensor = transform(image).unsqueeze(0)
    
    # Inference
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = F.softmax(outputs, dim=1)[0]
    
    # Format dictionary for Gradio output (e.g., {'neutrophil': 0.94, 'monocyte': 0.03})
    results = {CLASS_NAMES[i]: float(probabilities[i]) for i in range(len(CLASS_NAMES))}
    return results

# ==========================================
# 4. BUILD GRADIO INTERFACE
# ==========================================
title = "🔬 Medical AI: Blood Cell Classifier"
description = "Upload a microscopic blood cell image to classify its cell type across 8 categories (Basophil, Eosinophil, Erythroblast, IG, Lymphocyte, Monocyte, Neutrophil, Platelet)."

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Microscopic Blood Cell Image"),
    outputs=gr.Label(num_top_classes=3, label="Top Predictions"),
    title=title,
    description=description,
    theme="soft"
)

if __name__ == "__main__":
    demo.launch()