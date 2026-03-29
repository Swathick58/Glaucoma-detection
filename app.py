import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Load model
model = load_model("glaucoma_model.h5")

st.title("🧠 Glaucoma Detection")

uploaded_file = st.file_uploader("Upload Eye Image", type=["jpg", "png", "jpeg"])

def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image)
    image = np.expand_dims(image, axis=0)
    return image

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    processed = preprocess_image(image)
    prediction = model.predict(processed)[0][0]

    st.write("Prediction value:", prediction)

    # 🔥 CORRECT LOGIC (important)
    # Assuming class_names = ['glaucoma', 'normal']

    if prediction > 0.5:
        result = "✅ Normal Eye"
        confidence = prediction
    else:
        result = "❌ Glaucoma Detected"
        confidence = 1 - prediction

    st.subheader(result)
    st.write(f"Confidence: {confidence:.2f}")