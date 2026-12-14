import os
import json
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from sklearn.metrics import classification_report, confusion_matrix, top_k_accuracy_score
import onnx

# 1. Reproducibility & Paths
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_NAME = "LeafNet"
BASE_DIR = os.path.expanduser("~/Desktop/LeafNet")
ART_DIR = os.path.join(BASE_DIR, f"{PROJECT_NAME}_artifacts")
os.makedirs(ART_DIR, exist_ok=True)

# Auto-locate train/val/test inside ~/Desktop/LeafNet/data
DATA_DIR = None
for root, dirs, _ in os.walk(os.path.join(BASE_DIR, "data")):
    if {"train", "val", "test"}.issubset(set(dirs)):
        DATA_DIR = root
        break

assert DATA_DIR is not None, (
    f"Could not find train/val/test inside {os.path.join(BASE_DIR, 'data')}. "
    "Make sure BPLD_256_split.zip is unzipped into ~/Desktop/LeafNet/data."
)

# 2. Apple Silicon Device & Hyperparameters
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BACKBONE_NAME = "mobilenetv3_large_100"  # Alternative: "tf_efficientnet_lite0"
IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 25
LR = 3e-4

print(f"Project        : {PROJECT_NAME}")
print(f"PyTorch version: {torch.__version__}")
print(f"timm version   : {timm.__version__}")
print(f"Compute device : {DEVICE}")
print(f"Dataset root   : {DATA_DIR}")
print(f"Artifacts dir  : {ART_DIR}\n")

# 3. Transforms & macOS-Safe DataLoaders
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_tf)
val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"),   transform=eval_tf)
test_ds  = datasets.ImageFolder(os.path.join(DATA_DIR, "test"),  transform=eval_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

num_classes = len(train_ds.classes)
labels_map = {i: name for i, name in enumerate(train_ds.classes)}
with open(os.path.join(ART_DIR, f"{PROJECT_NAME}_labels.json"), "w") as f:
    json.dump(labels_map, f, indent=2)

print(f"Loaded {num_classes} classes | Train: {len(train_ds):,}, Val: {len(val_ds):,}, Test: {len(test_ds):,}\n")

# 4. Model, Loss, Optimizer & Training Loop
LeafNet = timm.create_model(BACKBONE_NAME, pretrained=True, num_classes=num_classes, drop_rate=0.2).to(DEVICE)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = torch.optim.AdamW(LeafNet.parameters(), lr=LR, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

best_val_acc = 0.0
best_ckpt = os.path.join(ART_DIR, f"{PROJECT_NAME}_best.pt")
t0 = time.time()

for epoch in range(1, EPOCHS + 1):
    LeafNet.train()
    train_correct, train_total = 0, 0
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out = LeafNet(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        train_correct += (out.argmax(1) == y).sum().item()
        train_total += x.size(0)

    scheduler.step()

    LeafNet.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = LeafNet(x)
            val_correct += (out.argmax(1) == y).sum().item()
            val_total += x.size(0)

    val_acc = val_correct / val_total
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(LeafNet.state_dict(), best_ckpt)

    if epoch % 5 == 0 or epoch == 1 or val_acc == best_val_acc:
        elapsed_min = (time.time() - t0) / 60
        print(
            f"[{PROJECT_NAME}] Epoch {epoch:02d}/{EPOCHS} ({elapsed_min:.1f}m) | "
            f"Train Acc: {train_correct/train_total:.4f} | Val Acc: {val_acc:.4f} (Best: {best_val_acc:.4f})"
        )

# 5. Held-Out Test Evaluation & Threshold Calibration
LeafNet.load_state_dict(torch.load(best_ckpt, map_location=DEVICE, weights_only=True))
LeafNet.eval()

all_probs, all_targets = [], []
with torch.no_grad():
    for x, y in test_loader:
        probs = torch.softmax(LeafNet(x.to(DEVICE)), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_targets.append(y.numpy())

probs = np.concatenate(all_probs)
targets = np.concatenate(all_targets)
preds = probs.argmax(axis=1)

top1 = float(np.mean(preds == targets))
top3 = float(top_k_accuracy_score(targets, probs, k=3))
report_str = classification_report(targets, preds, target_names=test_ds.classes, digits=4)

print(f"\n{PROJECT_NAME} Test Top-1 Accuracy: {top1:.4f}")
print(f"{PROJECT_NAME} Test Top-3 Accuracy: {top3:.4f}\n")
print(report_str)

cm = confusion_matrix(targets, preds)
np.fill_diagonal(cm, 0)
pairs = []
for i in range(num_classes):
    for j in range(num_classes):
        if cm[i, j] > 0:
            pairs.append((cm[i, j], test_ds.classes[i], test_ds.classes[j]))

print("--- Top Misclassified Pairs (True -> Predicted) ---")
for count, true_cls, pred_cls in sorted(pairs, reverse=True)[:8]:
    print(f"  {true_cls:<18} -> {pred_cls:<18}: {count}")

print("\n--- Unknown-Species Confidence Threshold Calibration ---")
max_conf = probs.max(axis=1)
calib_lines = []
for thresh in [0.55, 0.65, 0.75, 0.85]:
    accepted = max_conf >= thresh
    if accepted.any():
        acc_when_accepted = np.mean(preds[accepted] == targets[accepted])
        coverage = np.mean(accepted)
        line = f"Threshold {thresh:.2f} -> Coverage: {coverage*100:5.1f}% | Precision on Accepted: {acc_when_accepted*100:5.2f}%"
        print(line)
        calib_lines.append(line)

with open(os.path.join(ART_DIR, f"{PROJECT_NAME}_eval_report.txt"), "w") as f:
    f.write(
        f"Model: {PROJECT_NAME} ({BACKBONE_NAME})\n"
        f"Top-1: {top1:.4f}\nTop-3: {top3:.4f}\n\n"
        f"{report_str}\n\n"
        + "\n".join(calib_lines)
    )

# 6. Export to ONNX & Validate Graph (No onnxruntime needed)
LeafNet_cpu = LeafNet.cpu().eval()
onnx_filename = f"{PROJECT_NAME}_fp32.onnx"
onnx_path = os.path.join(ART_DIR, onnx_filename)

torch.onnx.export(
    LeafNet_cpu,
    torch.randn(1, 3, 224, 224),
    onnx_path,
    input_names=["input"],
    output_names=["logits"],
    opset_version=17,
)

onnx_model = onnx.load(onnx_path)
onnx.checker.check_model(onnx_model)

size_mb = os.path.getsize(onnx_path) / (1024 ** 2)
print(f"\nExported & validated ONNX graph: {onnx_path} ({size_mb:.2f} MB)")
print("Saved artifacts:", sorted(os.listdir(ART_DIR)))