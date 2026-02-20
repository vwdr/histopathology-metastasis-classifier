# Histopathology Metastasis Classifier (PCam)

Fast + strong demo for predicting metastatic tissue in lymph-node patches using PatchCamelyon (PCam), with:
- Pretrained backbone fine-tuning (`resnet50` or `vit_b_16`)
- Post-hoc calibration (temperature scaling + reliability curve)
- Uncertain abstain option (confidence threshold)
- Explainability heatmaps (Grad-CAM for ResNet, saliency for ViT)

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Train + evaluate

Quick demo (fast):

```bash
python train.py \
  --backbone resnet50 \
  --epochs 4 \
  --batch-size 64 \
  --num-workers 0 \
  --train-fraction 0.2 \
  --test-fraction 0.2 \
  --output-dir outputs/run
```

Higher-quality run:

```bash
python train.py \
  --backbone resnet50 \
  --epochs 12 \
  --batch-size 128 \
  --num-workers 0 \
  --train-fraction 1.0 \
  --output-dir outputs/full_run
```

Notes:
- `torchvision.datasets.PCAM` downloads and manages PCam under `--data-dir` (default `data/`).
- Use `--backbone vit_b_16` for the ViT upgrade path.
- On Python 3.14, keep `--num-workers 0` (default in this repo) for PCam loader compatibility.

## 3) Launch web app

```bash
streamlit run app.py
```

In the sidebar, set checkpoint path (default: `outputs/run/model_for_app.pt`) and abstain threshold.

## 4) Report outputs

Training writes these to `--output-dir`:
- `metrics.json` with ROC-AUC, sensitivity@fixed-specificity, ECE, confusion matrix, abstain metrics
- `roc_curve.png`
- `reliability_curve.png`
- `confusion_matrix.png`
- `reliability_curve.csv`
- `confusion_matrix.csv`
- `best_model.pt`
- `model_for_app.pt`

## 5) Key metrics in this project

The code reports:
- ROC-AUC
- Sensitivity at fixed specificity (`--specificity-target`, default `0.95`)
- Calibration (ECE + reliability curve)
- Confusion matrix
- Abstain behavior (coverage, abstain rate, selective accuracy)
