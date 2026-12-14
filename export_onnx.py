import os
import json
import torch
import timm
import onnx

PROJECT_NAME = "LeafNet"
ART_DIR = os.path.expanduser("~/Desktop/LeafNet/LeafNet_artifacts")
CKPT_PATH = os.path.join(ART_DIR, f"{PROJECT_NAME}_best.pt")
LABELS_PATH = os.path.join(ART_DIR, f"{PROJECT_NAME}_labels.json")
ONNX_PATH = os.path.join(ART_DIR, f"{PROJECT_NAME}_fp32.onnx")

# Remove any split external data file from the previous export
ext_data_path = ONNX_PATH + ".data"
if os.path.exists(ext_data_path):
    os.remove(ext_data_path)

with open(LABELS_PATH) as f:
    num_classes = len(json.load(f))

model = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=num_classes)
model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu", weights_only=True))
model.eval()

torch.onnx.export(
    model,
    torch.randn(1, 3, 224, 224),
    ONNX_PATH,
    input_names=["input"],
    output_names=["logits"],
    opset_version=18,
    external_data=False,
)

onnx_model = onnx.load(ONNX_PATH)
onnx.checker.check_model(onnx_model)

size_mb = os.path.getsize(ONNX_PATH) / (1024 ** 2)
print(f"Exported self-contained ONNX: {ONNX_PATH} ({size_mb:.2f} MB)")