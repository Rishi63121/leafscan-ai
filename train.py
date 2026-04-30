import os, json, torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

train_dir = os.environ.get("SM_CHANNEL_TRAIN",      "/opt/ml/input/data/train")
val_dir   = os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation")
model_dir = os.environ.get("SM_MODEL_DIR",          "/opt/ml/model")

NUM_CLASSES = 38
EPOCHS      = 6
BATCH       = 32
LR          = 0.001

tfm_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.3,0.3,0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
tfm_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

train_ds = datasets.ImageFolder(train_dir, transform=tfm_train)
val_ds   = datasets.ImageFolder(val_dir,   transform=tfm_val)
train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=2)
val_dl   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=2)

print(f"Classes : {len(train_ds.classes)}")
print(f"Train   : {len(train_ds)} images")
print(f"Val     : {len(val_ds)}   images")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device  : {device}")

model = models.mobilenet_v2(weights="IMAGENET1K_V1")
model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
model = model.to(device)

# freeze base layers, only train classifier first
for param in model.features.parameters():
    param.requires_grad = False

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

for epoch in range(EPOCHS):
    # unfreeze all layers after epoch 3
    if epoch == 3:
        for param in model.features.parameters():
            param.requires_grad = True
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, labels in train_dl:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        correct      += (out.argmax(1) == labels).sum().item()
        total        += labels.size(0)

    train_acc = correct / total * 100
    print(f"Epoch {epoch+1}/{EPOCHS}  Loss: {running_loss/total:.4f}  "
          f"Train Acc: {train_acc:.1f}%")

    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for imgs, labels in val_dl:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            val_correct += (out.argmax(1) == labels).sum().item()
            val_total   += labels.size(0)
    print(f"           Val Acc: {val_correct/val_total*100:.1f}%")
    scheduler.step()

os.makedirs(model_dir, exist_ok=True)
torch.save(model.state_dict(), os.path.join(model_dir, "model.pth"))
with open(os.path.join(model_dir, "class_index.json"), "w") as f:
    json.dump(train_ds.class_to_idx, f)

print("✅ Model saved!")
