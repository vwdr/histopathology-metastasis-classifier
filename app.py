from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.data import build_transforms, denormalize_tensor
from src.explainability import compute_gradcam_map, compute_saliency_map, heatmap_overlay
from src.models import create_model


st.set_page_config(page_title="PCam Metastasis Demo", layout="wide")
st.title("Histopathology Metastasis Classifier")
st.caption("PatchCamelyon (PCam) demo with calibrated probability and uncertainty abstain option.")


@st.cache_resource
def load_checkpoint(model_path: str):
    ckpt = torch.load(model_path, map_location="cpu")
    model = create_model(backbone=ckpt["backbone"], pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt



def infer_probability(model: torch.nn.Module, image_tensor: torch.Tensor, temperature: float) -> float:
    with torch.no_grad():
        logits = model(image_tensor).squeeze(1)
        scaled_logits = logits / float(temperature)
        prob = torch.sigmoid(scaled_logits).item()
    return float(prob)



def prediction_text(prob: float, abstain_confidence: float) -> str:
    confidence = abs(prob - 0.5) * 2.0
    if confidence < abstain_confidence:
        return "Uncertain (abstain)", confidence
    if prob >= 0.5:
        return "Metastatic", confidence
    return "Non-metastatic", confidence


with st.sidebar:
    model_path = st.text_input("Model checkpoint path", value="outputs/run/model_for_app.pt")
    abstain_conf = st.slider("Abstain if confidence <", min_value=0.0, max_value=0.5, value=0.20, step=0.01)

model_file = Path(model_path)
if not model_file.exists():
    st.error(f"Checkpoint not found: {model_file}")
    st.stop()

model, ckpt = load_checkpoint(str(model_file))
image_size = int(ckpt.get("image_size", 96))
temperature = float(ckpt.get("temperature", 1.0))
backbone = ckpt.get("backbone", "resnet50")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
transform = build_transforms(image_size=image_size, train=False)

uploaded = st.file_uploader("Upload lymph-node patch image", type=["png", "jpg", "jpeg", "tif", "tiff"])

if uploaded is None:
    st.info("Upload a patch image to run inference.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(device)

prob = infer_probability(model=model, image_tensor=input_tensor, temperature=temperature)
label_text, confidence = prediction_text(prob, abstain_conf)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Prediction")
    st.metric("Class", label_text)
    st.metric("Metastatic probability", f"{prob:.4f}")
    st.metric("Confidence", f"{confidence:.4f}")
    st.progress(min(max(confidence, 0.0), 1.0))

    st.write(f"Backbone: `{backbone}`")
    st.write(f"Temperature: `{temperature:.4f}`")

with col2:
    st.subheader("Input Image")
    st.image(image, use_container_width=True)

base_tensor = denormalize_tensor(input_tensor[0]).detach().cpu()
base_image_np = np.transpose(base_tensor.numpy(), (1, 2, 0))

if backbone == "resnet50":
    heatmap = compute_gradcam_map(model=model, image_tensor=input_tensor)
    map_title = "Grad-CAM heatmap"
else:
    heatmap = compute_saliency_map(model=model, image_tensor=input_tensor)
    map_title = "Saliency heatmap"

overlay = heatmap_overlay(base_image=base_image_np, heatmap=heatmap, alpha=0.45)

st.subheader(map_title)
st.image((overlay * 255).astype(np.uint8), use_container_width=True)
