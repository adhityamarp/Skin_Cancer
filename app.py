import os
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model # type: ignore
from tensorflow.keras.preprocessing.image import img_to_array # type: ignore

# Set page configuration
st.set_page_config(
    page_title="Skin Cancer Detection",
    layout="wide",
    page_icon="🩺"
)

# NEW: Professional Healthcare UI Styling (Teal & Midnight Blue)
st.markdown("""
    <style>
    /* Gradient background for a deep, professional look */
    .stApp {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: #e0f2f1;
        font-family: 'Inter', sans-serif;
    }
    
    /* Clean Glassmorphism Cards */
    .card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 24px;
        color: #ffffff;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 20px;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0b1a21 !important;
    }

    /* Professional Action Buttons (Teal Gradient) */
    .stButton button {
        background: linear-gradient(to right, #00b09b, #96c93d);
        border: none;
        color: white;
        padding: 12px 30px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton button:hover {
        opacity: 0.9;
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0, 176, 155, 0.4);
    }
    
    /* Upload Box styling */
    .upload-box {
        border: 2px dashed #00b09b;
        border-radius: 12px;
        padding: 40px;
        text-align: center;
        background: rgba(0, 176, 155, 0.05);
        color: #00b09b;
        margin-top: 10px;
    }
    
    /* Headings */
    h1, h2, h3 {
        color: #00e5ff !important;
        font-weight: 700 !important;
    }
    
    /* Prediction highlight */
    .prediction-text {
        color: #00ff88;
        font-size: 24px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Load the pre-trained model
MODEL_PATH = "skin_cancer_mnist.h5"  
# Use try-except if the model file is missing during testing
try:
    model = load_model(MODEL_PATH)
except:
    st.error("Model file not found. Please ensure skin_cancer_mnist.h5 is in the directory.")

# Define class labels
class_labels = [
    "Actinic Keratoses", "Basal Cell Carcinoma", "Benign Keratosis",
    "Dermatofibroma", "Melanoma", "Nevus", "Vascular Lesion"
]

# Sidebar for navigation
with st.sidebar:
    st.markdown("<div class='card'><h3>🩺 Diagnostics Menu</h3></div>", unsafe_allow_html=True)
    selected = st.selectbox("Navigate", ["Home", "Upload Image"])

# Home Page
if selected == "Home":
    st.markdown("<div class='card'><h1>AI Dermatology Assistant</h1></div>", unsafe_allow_html=True)
    col1, col2 = st.columns([2, 1])
    with col1:
        st.write("""
        ### Early Detection Saves Lives
        This medical-grade AI system assists in identifying 7 types of skin lesions with high precision.
        
        **Target Pathologies:**
        * **Melanoma:** The most serious type of skin cancer.
        * **Basal Cell Carcinoma:** Common but slow-growing.
        * **Benign Lesions:** Nevi (moles) and Keratosis.
        """)
    with col2:
        st.info("💡 **Tip:** Use high-resolution images with clear lighting for the best prediction accuracy.")

# Upload Image Page
elif selected == "Upload Image":
    st.markdown("<div class='card'><h2>Analyze Skin Lesion</h2></div>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"], label_visibility="collapsed")

    if uploaded_file is not None:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.image(uploaded_file, width=400, caption="Source Image")
        
        # Preprocessing
        image = Image.open(uploaded_file).convert('RGB').resize((28, 28))
        image_array = img_to_array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        # Predict
        prediction = model.predict(image_array)
        predicted_class = np.argmax(prediction[0])
        confidence = np.max(prediction[0]) * 100
        class_name = class_labels[predicted_class]

        st.markdown(f"<h3>Result: <span class='prediction-text'>{class_name}</span></h3>", unsafe_allow_html=True)
        st.progress(int(confidence))
        st.write(f"Confidence: **{confidence:.2f}%**")
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='upload-box'>Drag and drop a dermatoscopic image here to begin analysis.</div>", unsafe_allow_html=True)