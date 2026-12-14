# LeafNet

Fine-grained leaf classification for 18 Bangladeshi plant species, trained on
Apple Silicon with PyTorch and exported to ONNX for the **Leaflet** Flutter app.

The model is a MobileNetV3-Large (`mobilenetv3_large_100`, timm) fine-tuned on
the **BPLD** dataset. The exported graph is self-contained: a
`1 × 3 × 224 × 224` float32 NCHW input and an `18`-class logits output.

## Contents

| Path | Purpose |
| ---- | ------- |
| `train_leafnet_mac.py` | Training, validation, held-out test evaluation, threshold calibration |
| `export_onnx.py` | Exports the best checkpoint to a self-contained ONNX graph |
| `LeafNet_artifacts/` | Trained weights (`.pt`), ONNX graph, labels and eval report |
| `data/` | Dataset splits (ignored by git) |
| `requirements.txt` | Python dependencies |

## Results

Held-out test split, 1,072 images:

| Metric | Score |
| ------ | ----- |
| Top-1 accuracy | 0.9981 |
| Top-3 accuracy | 0.9991 |

Per-class precision/recall and confidence-threshold calibration are in
`LeafNet_artifacts/LeafNet_eval_report.txt`. At a 0.65 threshold the model
covers 96.2% of test images with 100% precision on accepted predictions, which
is the basis for the app's default confidence gate.

## Dataset

This project uses the **BPLD: Bangladeshi Plant Leave Dataset** \[1\], a
hierarchically labelled leaf image dataset created by **Tinny Biswas**
(Port City International University).

- **Record:** <https://zenodo.org/records/18772107>
- **DOI:** [10.5281/zenodo.18772107](https://doi.org/10.5281/zenodo.18772107)
- **Version:** 1.0 (published 2026-02-25)
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Size:** 7,200 images — 3 main classes (Flower, Fruit, Medicinal), 18
  subclasses, 400 balanced images per subclass
- **Files:** `flower.zip`, `fruit.zip`, `medicine.zip`

The 18 subclasses map to the model's label set:

| Main class | Subclasses |
| ---------- | ---------- |
| Flower | hibiscus, lotus, marigold, rose, rose_periwinkle, togor |
| Fruit | guava, jackfruit, lemon, mango, papaya, wood_apple |
| Medicinal | bitter_vine, neem, pathorkuchi, thankuni, tulsi, vasaka |

Download the archives from Zenodo, then prepare a split with `train/`, `val/`
and `test/` class folders. The training script auto-locates any directory under
`data/` that contains those three folders; the split used for the reported
results lives at `data/content/dataset/bpld_split/` and is never committed.

```bash
mkdir -p data/bpld
# unzip flower.zip fruit.zip medicine.zip into data/bpld/, then split by class
```

> **Acknowledgement.** The BPLD dataset was collected and published by Tinny
> Biswas. It is used here under the CC BY 4.0 licence; all images remain the
> property of their creator. If you use this model or the dataset, please cite
> the dataset record below.

### Citation

Biswas, T. (2026). *BPLD: Bangladeshi Plant Leave Dataset* (Version 1.0)
\[Data set\]. Zenodo. <https://doi.org/10.5281/zenodo.18772107>

```bibtex
@dataset{biswas_2026_bpld,
  author    = {Biswas, Tinny},
  title     = {BPLD: Bangladeshi Plant Leave Dataset},
  month     = feb,
  year      = 2026,
  publisher = {Zenodo},
  version   = {1.0},
  doi       = {10.5281/zenodo.18772107},
  url       = {https://doi.org/10.5281/zenodo.18772107}
}
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`train_leafnet_mac.py` currently resolves the project root as
`~/Desktop/LeafNet`. Move or copy the repository there (or edit `BASE_DIR`) so
that `data/` and `LeafNet_artifacts/` resolve.

## Train

```bash
python train_leafnet_mac.py
```

This writes the best checkpoint, labels map, evaluation report and an ONNX graph
into `LeafNet_artifacts/`. The script uses MPS when available, otherwise CPU.

## Export

```bash
python export_onnx.py
```

Produces `LeafNet_artifacts/LeafNet_fp32.onnx` (opset 18, no external data) and
runs `onnx.checker` on it. To push a fresh export into the Flutter app:

```bash
../leaflet/tool/sync_artifacts.sh "$PWD/LeafNet_artifacts"
```

## Preprocessing contract

Keep these in sync with the app's `lib/src/core/model_spec.dart`:

- Resize the short side to 256, then centre crop to 224 (evaluation pipeline)
- RGB, scaled to `[0, 1]`, ImageNet mean `[0.485, 0.456, 0.406]` / std
  `[0.229, 0.224, 0.225]`
- NCHW `float32`, batch size 1 at inference
