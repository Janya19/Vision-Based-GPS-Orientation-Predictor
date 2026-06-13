import os
import math
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
import timm

import gradio as gr

# ----------------- Configuration -----------------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODELS_DIR = 'models'

# ----------------- Model Definitions -----------------
# 1. Direction/Angle Model
class AngleModel(nn.Module):
    def __init__(self, dropout_p=0.1, drop_path_rate=0.1):
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=False)
        feat_dim = self.backbone.embed_dim
        self.dropout = nn.Dropout(dropout_p)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p),
            nn.Linear(feat_dim // 2, 2),
        )

    def forward(self, x):
        feats = self.backbone(x)
        feats = self.dropout(feats)
        out   = self.head(feats)
        norm  = out.norm(dim=1, keepdim=True).clamp(min=1e-6)
        return out / norm

# 2. Coordinates (Lat/Long) Model
class CoordModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=False)
        feat_dim = self.backbone.embed_dim
        self.head = torch.nn.Sequential(
            torch.nn.Linear(feat_dim, feat_dim//2),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(feat_dim//2, 2),
        )

    def forward(self, x):
        f = self.backbone(x)
        return self.head(f)

# ----------------- Load Models -----------------
print("Loading models... This may take a moment.")

# Angle
angle_model = AngleModel().to(DEVICE)
try:
    angle_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'best_model_angle.pth'), map_location=DEVICE, weights_only=True))
except Exception as e:
    print(f"Warning: Could not load angle model weights: {e}")
angle_model.eval()

# LatLong
coord_model = CoordModel().to(DEVICE)
try:
    coord_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'best_model_denorm.pth'), map_location=DEVICE, weights_only=True))
except Exception as e:
    print(f"Warning: Could not load latlong model weights: {e}")
coord_model.eval()

# Region
try:
    region_model = timm.create_model('swin_base_patch4_window7_224', pretrained=False, num_classes=15).to(DEVICE)
    region_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'best_model_region.pth'), map_location=DEVICE, weights_only=True))
except Exception as e:
    print("Fallback to efficientnet_b0 for Region model")
    region_model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=15).to(DEVICE)
    try:
        region_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'best_model_region.pth'), map_location=DEVICE, weights_only=True))
    except Exception as e2:
        print(f"Warning: Could not load region model weights: {e2}")
region_model.eval()

# ----------------- Transforms -----------------
IMG_SIZE = 476
coord_tf = T.Compose([
    T.Resize(IMG_SIZE+20),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

region_tf = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

angle_tf = coord_tf

# Estimated Normalization Stats for coordinates (Assuming IIIT Hyderabad Campus)
LAT_MEAN, LAT_STD = 17.445, 0.005
LON_MEAN, LON_STD = 78.348, 0.005

def predict(image):
    if image is None:
        return "Please upload an image.", "N/A", "N/A"
    
    img_pil = Image.fromarray(image).convert('RGB')
    
    with torch.no_grad():
        # Region Prediction
        img_reg = region_tf(img_pil).unsqueeze(0).to(DEVICE)
        out_reg = region_model(img_reg)
        region_id = out_reg.argmax(1).item() + 1
        
        # Angle Prediction
        img_ang = angle_tf(img_pil).unsqueeze(0).to(DEVICE)
        out_ang = angle_model(img_ang)
        cos_val, sin_val = out_ang[0].cpu().numpy()
        angle_rad = math.atan2(sin_val, cos_val)
        angle_deg = (angle_rad * 180 / math.pi) % 360
        
        # Coord Prediction
        img_crd = coord_tf(img_pil).unsqueeze(0).to(DEVICE)
        out_crd = coord_model(img_crd)
        lat_norm, lon_norm = out_crd[0].cpu().numpy()
        lat = lat_norm * LAT_STD + LAT_MEAN
        lon = lon_norm * LON_STD + LON_MEAN

    direction_str = f"{angle_deg:.1f}°"
    coord_str = f"Lat: {lat:.5f}, Lon: {lon:.5f}"
    region_str = f"Region {region_id}"
    
    return region_str, coord_str, direction_str

# ----------------- Gradio UI -----------------
with gr.Blocks() as demo:
    gr.Markdown("### Vision-Based GPS & Orientation Predictor")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="numpy", label="Input Image")
            predict_btn = gr.Button("Run Inference")
            
        with gr.Column():
            out_region = gr.Textbox(label="Region ID")
            out_coord = gr.Textbox(label="Coordinates (Lat, Lon)")
            out_direction = gr.Textbox(label="Camera Orientation")

    predict_btn.click(fn=predict, inputs=input_image, outputs=[out_region, out_coord, out_direction])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
