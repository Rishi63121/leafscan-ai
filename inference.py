import os, json, torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io

NUM_CLASSES = 38
CLASS_INDEX = {}

def model_fn(model_dir):
    global CLASS_INDEX
    m = models.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, NUM_CLASSES)
    m.load_state_dict(torch.load(
        os.path.join(model_dir, "model.pth"), map_location="cpu"))
    m.eval()
    with open(os.path.join(model_dir, "class_index.json")) as f:
        raw = json.load(f)
        CLASS_INDEX = {v: k for k, v in raw.items()}
    return m

def input_fn(body, content_type):
    img = Image.open(io.BytesIO(body)).convert("RGB")
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    return tfm(img).unsqueeze(0)

def predict_fn(tensor, model):
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        idx   = probs.argmax().item()
    return {
        "label":      CLASS_INDEX.get(idx, "Unknown"),
        "confidence": round(probs[idx].item() * 100, 1),
        "is_healthy": "healthy" in CLASS_INDEX.get(idx, "").lower()
    }

def output_fn(pred, accept):
    return json.dumps(pred), "application/json"
