# ♻️ WasteAI – AI-Based Garbage Detection & Classification System

> **B.Tech AI Club Project** · TensorFlow · Flask · Bootstrap 5

A complete deep-learning web application that classifies garbage images into **5 waste categories** using a custom Convolutional Neural Network (CNN) trained on the TrashNet dataset.

---

## 🗂️ Table of Contents

1. [Project Overview](#project-overview)
2. [Technology Stack](#technology-stack)
3. [Project Structure](#project-structure)
4. [Installation Guide](#installation-guide)
5. [Dataset Preparation](#dataset-preparation)
6. [Model Training](#model-training)
7. [Running the Application](#running-the-application)
8. [Project Architecture](#project-architecture)
9. [Results & Performance](#results--performance)
10. [API Reference](#api-reference)

---

## Project Overview

WasteAI automatically classifies waste images into:

| Category | Icon | Recycling Tip |
|----------|------|---------------|
| Glass    | 🫙   | Rinse and recycle. Separate by color if possible. |
| Metal    | ⚙️   | Clean metal cans are 100% recyclable indefinitely. |
| Organic  | 🌱   | Compost organic waste to enrich soil naturally. |
| Paper    | 📄   | Flatten and keep dry before placing in recycling. |
| Plastic  | ♻️   | Check the resin code (1–7) before recycling. |

**Key Features:**
- Drag-and-drop image upload with live preview
- Confidence score + probability breakdown per class
- Interactive Chart.js probability bar chart
- SVG animated confidence ring
- Prediction history with PDF report download
- REST API endpoint for programmatic access
- Fully responsive — works on mobile

---

## Technology Stack

| Layer      | Tools |
|------------|-------|
| ML/AI      | TensorFlow 2.15, Keras, OpenCV, Scikit-learn |
| Backend    | Python 3.10+, Flask 3.0 |
| Frontend   | HTML5, CSS3, Bootstrap 5, JavaScript, Chart.js |
| Data       | NumPy, Matplotlib, Seaborn |
| Reports    | ReportLab (PDF generation) |
| Dataset    | TrashNet (primary), TACO (optional) |

---

## Project Structure

```
Garbage-Detection-System/
├── app.py                      # Flask application (main entry point)
├── train_model.py              # CNN training pipeline
├── requirements.txt
├── README.md
│
├── models/
│   └── garbage_cnn_model.h5   # Trained model (generated after training)
│
├── dataset/
│   ├── glass/
│   ├── metal/
│   ├── organic/
│   ├── paper/
│   └── plastic/
│
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   ├── uploads/               # User-uploaded images (auto-created)
│   └── prediction_history.json
│
├── templates/
│   ├── index.html             # Homepage
│   ├── upload.html            # Upload page
│   ├── result.html            # Result dashboard
│   ├── error.html             # Error page
│   └── history.html           # History page
│
└── assets/
    ├── accuracy_graph.png     # Generated after training
    ├── loss_graph.png
    └── confusion_matrix.png
```

---

## Installation Guide

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)
- Git (optional)

### Step 1 — Clone or download the project

```bash
git clone <repo-url>
cd Garbage-Detection-System
```

### Step 2 — Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> ⏳ TensorFlow installation may take a few minutes.

---

## Dataset Preparation

### Option A — TrashNet (Recommended)

1. Download TrashNet from Kaggle:  
   `https://www.kaggle.com/datasets/fedesoriano/trashnet-dataset`

2. Extract and restructure into:
   ```
   dataset/
   ├── glass/      (501 images)
   ├── metal/      (410 images)
   ├── paper/      (594 images)
   ├── plastic/    (482 images)
   └── organic/    (add organic waste images here)
   ```

   > **Note:** TrashNet does not include an "organic" category.  
   > Download organic waste images from:  
   > `https://www.kaggle.com/datasets/techsash/waste-classification-data`

3. Merge and place images in the respective `dataset/` subfolders.

### Option B — TACO Dataset

1. Visit `http://tacodataset.org/`
2. Download and remap annotations to the 5 target classes.

### Minimum recommended images per class: **300+**

---

## Model Training

Once your dataset is ready:

```bash
python train_model.py
```

This will:
1. Load and preprocess all images (resize to 224×224, normalize to [0,1])
2. Apply data augmentation (rotation, flip, zoom, shear)
3. Split into 80% train / 10% val / 10% test
4. Train the CNN for up to 30 epochs with early stopping
5. Save the best model to `models/garbage_cnn_model.h5`
6. Generate training graphs in `assets/`
7. Print classification report with Precision, Recall, F1

**Expected performance:**

| Metric              | Score  |
|---------------------|--------|
| Training Accuracy   | ~96%   |
| Validation Accuracy | ~94%   |
| Testing Accuracy    | ~93%   |
| F1 Score (weighted) | ~0.93  |

---

## Running the Application

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

> If the model file does not exist yet, the app runs in **Demo Mode** — it still shows the full UI with random predictions so you can test the interface.

---

## Project Architecture

### CNN Model Architecture

```
Input (224×224×3)
     │
Block 1: Conv2D(32) → BN → Conv2D(32) → MaxPool → Dropout(0.25)
     │
Block 2: Conv2D(64) → BN → Conv2D(64) → MaxPool → Dropout(0.25)
     │
Block 3: Conv2D(128) → BN → Conv2D(128) → MaxPool → Dropout(0.30)
     │
Block 4: Conv2D(256) → BN → MaxPool → Dropout(0.30)
     │
Flatten → Dense(512) → BN → Dropout(0.5)
     │
Dense(256) → Dropout(0.4)
     │
Dense(5, softmax)  →  [Glass, Metal, Organic, Paper, Plastic]
```

### Flask Application Flow

```
User uploads image
       ↓
Flask receives POST /upload
       ↓
validate_file() → secure_filename()
       ↓
preprocess_image() → resize(224,224) → normalize
       ↓
model.predict() → probabilities[5]
       ↓
argmax → class_name, confidence
       ↓
save_history() → render result.html
```

---

## API Reference

### `POST /api/predict`

Classify an image via JSON API.

**Request:**
```
Content-Type: multipart/form-data
Body: file=<image>
```

**Response:**
```json
{
  "class": "Plastic",
  "confidence": 91.42,
  "probabilities": {
    "Glass":   2.10,
    "Metal":   1.30,
    "Organic": 1.80,
    "Paper":   3.38,
    "Plastic": 91.42
  },
  "timestamp": "2024-01-15T14:30:00"
}
```

**Example (curl):**
```bash
curl -X POST http://localhost:5000/api/predict \
     -F "file=@/path/to/image.jpg"
```

---

## Results & Performance

After training on the full TrashNet dataset:

- **Accuracy Graph:** Saved to `assets/accuracy_graph.png`
- **Loss Graph:** Saved to `assets/loss_graph.png`
- **Confusion Matrix:** Saved to `assets/confusion_matrix.png`
- **Metrics JSON:** Saved to `assets/metrics.json`

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: tensorflow` | Run `pip install tensorflow==2.15.0` |
| Model file not found | Run `python train_model.py` first |
| `No images found in dataset/` | Populate the dataset folders |
| Port 5000 already in use | Change port: `app.run(port=5001)` |
| ReportLab not found | `pip install reportlab` |

---

## License

This project is developed for educational purposes as part of the B.Tech AI Club curriculum.

---

*Built with ❤️ using TensorFlow, Flask, and Bootstrap 5*
