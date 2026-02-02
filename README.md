# Steel Surface Defect Classifier: A Hybrid Vision Approach

## 📌 Overview
This project focuses on the automated classification of surface defects in hot-rolled steel strips. Using the **NEU Surface Defect Database**, I developed a hybrid pipeline that combines **Classical Computer Vision** (for image enhancement) with **Deep Learning** (for robust classification).

The final model achieves a **95.28% accuracy** across 6 distinct defect categories.

## 🛠️ The Engineering Approach

### 1. Classical Preprocessing 
Industrial environments often suffer from inconsistent lighting. To mitigate this, I implemented **CLAHE (Contrast Limited Adaptive Histogram Equalization)** using OpenCV. 
* **Benefit:** It enhances the local contrast of the defects while preventing over-amplification of noise, making subtle patterns like *crazing* more visible to the neural network.
![CLAHE enhancement](analisis_neu_clahe.png)


### 2. Model Architecture
* **Backbone:** ResNet18 (Pre-trained on ImageNet).
* **Technique:** Transfer Learning. The initial layers were frozen to preserve general feature extraction, while the fully connected head was redesigned for our 6 specific classes.
* **Optimization:** Adam optimizer with Cross-Entropy Loss.

## 📊 Results & Performance

### Final Metrics:
* **Validation Accuracy:** 98.96%
* **Test Accuracy:** 95.28% (Evaluated on unseen data).

### Confusion Matrix Analysis
The model shows exceptional performance in almost all classes. The primary "confusion" occurs between *Inclusion* and *Scratches*, which is physically consistent with how inclusions elongate during the steel rolling process.
![Preprocessed images](confusion_matrix.png)


## 📂 Project Structure
```text
.
├── src/
│   ├── dataset.py      # Custom PyTorch Dataset with CLAHE integration
│   ├── model.py        # ResNet18 architecture definition
│   └── __init__.py
├── data/               # Dataset (organized in class subfolders)
├── train.py            # Main training and validation script
├── evaluate.py         # Performance metrics and Confusion Matrix generator
├── predict.py          # Single image inference script
└── requirements.txt    # Project dependencies