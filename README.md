# 🌱 Plant Doctor AI

### AI-Powered Plant Disease Detection System

Plant Doctor AI is an AI-powered agricultural assistance system designed to identify crop diseases from leaf images using deep learning. It aims to help farmers identify visible plant health issues and take preliminary precautions.

## 🚀 Features

- Plant disease detection using leaf images.
- MobileNetV2-based deep learning model.
- Supports 38 plant disease and healthy-leaf classes.
- Image-based prediction through a Flask API.
- Displays predicted disease and confidence score.
- Designed for future real-world agricultural assistance.

## 🧠 Model Architecture

- Base model: MobileNetV2
- Pretrained weights: ImageNet
- Framework: Keras
- Input image size: 160 × 160
- Transfer learning and fine-tuning.
- Data augmentation for training.

## 📊 Model Evaluation – V1

| Dataset | Test Images | Accuracy |
|---|---:|---:|
| PlantVillage | 1,871 | 97.86% |
| PlantDoc | 236 | 56.36% |

**Important:** PlantVillage contains relatively controlled images, while PlantDoc includes more challenging real-world images. The difference in results highlights the need for better real-world generalization.

## 🛠️ Technology Stack

- Python
- TensorFlow / Keras
- MobileNetV2
- Flask
- HTML, CSS and JavaScript
- NumPy, Pandas and Scikit-learn

## 📁 Project Structure

```text
plant-doctor-ai/
├── backend/
├── frontend/
├── src/
├── data/
├── models/
├── weights/
├── reports/
├── test_data/
├── evaluate_model.py
└── README.md
```

## 🔍 Current Development Status

**Version 1 – Trained Model**

- Model training completed for 9 epochs.
- Evaluation completed on PlantVillage and PlantDoc test sets.
- Flask prediction API implemented.
- 38 supported classes.

## 🔮 Future Improvements – Version 2

- Improve PlantDoc real-world accuracy.
- Improve detection of visually similar diseases.
- Investigate class imbalance and label quality.
- Improve image preprocessing and augmentation.
- Explore nutrient deficiency identification.
- Provide preliminary precautions and next-step recommendations.
- Improve reliability under different lighting and backgrounds.

## ⚠️ Disclaimer

Plant Doctor AI provides preliminary image-based predictions. Its results are not a confirmed agricultural or scientific diagnosis. Farmers should seek expert advice before making important crop-treatment decisions.

## 👨‍💻 Developer

**Saran Karthikeyan**

- GitHub: [sarankarthi2316-oss](https://github.com/sarankarthi2316-oss)

---

*Plant Doctor AI – Using Artificial Intelligence to support healthier crops and smarter agriculture.*
