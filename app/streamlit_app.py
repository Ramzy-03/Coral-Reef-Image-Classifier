import streamlit as st
import torch
from PIL import Image
import pandas as pd
import os
import sys
import random

# Add root directory to path to allow imports from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models import load_model
from src.data_loader import get_transforms

# -------------------------
# Page config
# -------------------------
st.set_page_config(
    page_title="🐠 Coral Reef Classifier",
    page_icon="🐠",
    layout="wide"
)

st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

st.markdown("<h1 style='text-align: center; color: #008080;'>🐠 Coral Reef Image Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.2em;'>Empowering Marine Conservation through Deep Learning</p>", unsafe_allow_html=True)
st.divider()

# -------------------------
# Constants
# -------------------------
DATA_DIR = "Dataset"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
MODELS_DIR = "saved_models"

# -------------------------
# Helper Functions
# -------------------------
@st.cache_data
def get_class_names():
    if not os.path.exists(TRAIN_DIR):
        return []
    return sorted([d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))])

class_names = get_class_names()
num_classes = len(class_names)

if num_classes == 0:
    st.error("❌ Dataset not found. Please ensure the 'Dataset/train' folder exists.")
    st.stop()

# -------------------------
# Sidebar
# -------------------------
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2933/2933931.png", width=100)
st.sidebar.title("🧠 AI Control Panel")
st.sidebar.caption("Marine Bio-Diversity Monitor")
st.sidebar.divider()

# Device selection
device_option = st.sidebar.radio("🖥️ Compute Device", ["Auto", "CPU", "GPU"], horizontal=True)
if device_option == "CPU":
    device = torch.device("cpu")
elif device_option == "GPU":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.sidebar.info(f"Currently using: **{device}**")

# Model selection
model_options = {
    "MobileNetV2": "mobilenet_v2_best.pth",
    "MobileNetV3-Large": "mobilenet_v3_large_best.pth",
    "EfficientNet-B0": "efficientnet_b0_best.pth",
    "ResNet-50": "resnet50_best.pth",
    "ConvNeXt": "convnext_base_best.pth",
    "Densenet121": "densenet121_best.pth",
    "ViT": "VIT_best.pth"
}

selected_model_name = st.sidebar.selectbox("🤖 Choose Model Architecture", list(model_options.keys()))
st.sidebar.divider()

# Image source
image_source = st.sidebar.radio("🖼️ Image Source", ["Upload Image", "Random From Validation"])
selected_class = None
if image_source == "Random From Validation":
    selected_class = st.sidebar.selectbox("Select Coral Class", class_names)

# -------------------------
# Model Loading
# -------------------------
@st.cache_resource
def load_selected_model(name, device):
    path = os.path.join(MODELS_DIR, model_options[name])
    if not os.path.exists(path):
        return None
    return load_model(name, num_classes, path, device)

with st.spinner(f"Loading {selected_model_name}..."):
    model = load_selected_model(selected_model_name, device)

if model is None:
    st.error(f"❌ Model file for {selected_model_name} not found in {MODELS_DIR}.")
    st.stop()

# -------------------------
# Prediction Logic
# -------------------------
val_transform = get_transforms()["val"]

def predict(image, model, device):
    tensor = val_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
    
    conf, pred = torch.max(probs, 1)
    k = min(5, num_classes)
    topk_prob, topk_idx = torch.topk(probs, k)
    
    results = []
    for i in range(k):
        results.append({
            "Class": class_names[topk_idx[0][i]],
            "Confidence": topk_prob[0][i].item()
        })
    
    return results

# -------------------------
# UI Main Content
# -------------------------
image = None
image_name = "Uploaded Image"

if image_source == "Upload Image":
    uploaded_file = st.file_uploader("Drop a coral reef image here", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        image_name = uploaded_file.name
else:
    if st.sidebar.button("🎲 Generate Random Image"):
        class_path = os.path.join(VAL_DIR, selected_class)
        images = [f for f in os.listdir(class_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if images:
            image_file = random.choice(images)
            image = Image.open(os.path.join(class_path, image_file)).convert("RGB")
            image_name = f"{selected_class} / {image_file}"
        else:
            st.warning("No images found in this class.")

if image is not None:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🖼️ Input Image")
        st.image(image, caption=image_name, use_container_width=True)
    
    with col2:
        st.subheader("📊 Analysis Results")
        with st.spinner("Analyzing coral species..."):
            predictions = predict(image, model, device)
            top_pred = predictions[0]
            
            st.metric(
                label="Primary Identification", 
                value=top_pred["Class"], 
                delta=f"{top_pred['Confidence']*100:.2f}% Match"
            )
            
            st.write("### Probability Distribution")
            df = pd.DataFrame(predictions)
            st.bar_chart(df.set_index("Class"))
            
            # Formatted table
            df["Confidence"] = df["Confidence"].apply(lambda x: f"{x*100:.2f}%")
            st.table(df)

# -------------------------
# Information Section
# -------------------------
st.divider()
exp1, exp2 = st.columns(2)

with exp1:
    with st.expander("ℹ️ About the Models"):
        st.write("""
        This application uses state-of-the-art Deep Learning architectures:
        - **ViT**: Vision Transformers for global feature attention.
        - **ConvNeXt**: Modernized CNNs with transformer-like performance.
        - **EfficientNet**: Optimally scaled CNNs for efficiency.
        - **MobileNet**: Lightweight models for edge deployment.
        """)

with exp2:
    with st.expander("🌊 Coral Conservation"):
        st.write("""
        Early identification of coral species and their health status is critical 
        for marine biology research. This tool helps researchers quickly classify 
        underwater imagery to monitor reef health globally.
        """)

st.markdown("<p style='text-align:center; color:gray; font-size: 0.8em;'>Coral Split Project • Built with PyTorch & Streamlit</p>", unsafe_allow_html=True)
