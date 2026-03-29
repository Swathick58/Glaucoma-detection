# 🧠 Glaucoma Detection using CNN

## 📌 Project Description

This project uses a Convolutional Neural Network (CNN) to detect glaucoma from retinal (eye) images.
The model classifies images into two categories:

* Glaucoma
* Normal

---

## 🎯 Objective

To develop an AI-based system for early detection of glaucoma and assist in preventing vision loss.

---

## 🛠 Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* PIL (Image Processing)
* Streamlit

---

## 📂 Dataset Structure

dataset/
├── train/
│   ├── glaucoma/
│   └── normal/
└── val/
├── glaucoma/
└── normal/

---

## ⚙️ How to Run the Project

### 1. Train the Model

py -3.10 train_model.py

### 2. Run the Application

streamlit run app.py

---

## 📊 Output

* Upload an eye image
* Model predicts:

  * ❌ Glaucoma Detected
  * ✅ Normal Eye

---

## 📈 Accuracy

The model achieves approximately **85%–90% accuracy** depending on dataset quality.

---

## 🚀 Features

* Image classification using CNN
* Simple web interface using Streamlit
* Real-time prediction

---

## ⚠️ Limitations

* Accuracy depends on dataset
* Not a replacement for medical diagnosis

---

## 🔮 Future Improvements

* Use pretrained models (MobileNet)
* Increase dataset size
* Deploy as a web/mobile app

---


