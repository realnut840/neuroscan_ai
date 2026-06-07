# NeuroScan AI — Brain Tumor Malignancy Estimator

A Flask web application that analyses brain MRI images and estimates the likelihood of malignancy using image processing heuristics or a deep-learning backend (EfficientNetB0 via TensorFlow).

> **Research & Educational Use Only.** This tool is not approved for clinical use and must never replace professional radiological or oncological diagnosis.

---

## Features

- **Drag-and-drop image upload** — supports PNG, JPG, JPEG, TIFF, BMP, GIF, and WebP up to 32 MB
- **Dual backend inference** — heuristic mode (no dependencies beyond NumPy/Pillow) or full TensorFlow/EfficientNetB0 deep-learning mode when trained weights are present
- **Probabilistic output** — malignancy and benign percentages with an animated donut chart
- **Risk stratification** — Low / Moderate / High risk classification with clinical recommendation text
- **Extracted imaging features** — L–R asymmetry, high-intensity ratio, edge density, texture variance, and mean intensity displayed per scan
- **Health API** — `GET /api/health` returns the active backend and demo mode status

---

## How It Works

### Heuristic Backend (default / demo mode)

When TensorFlow is not installed or no trained weights file is found, the classifier extracts five hand-crafted features from the image:

| Feature | Description |
|---|---|
| L–R Asymmetry | Mean absolute difference between left and right brain halves — a proxy for midline deviation |
| High Intensity Ratio | Proportion of pixels above 75% brightness — a proxy for hyperintense lesions |
| Edge Density | Mean gradient magnitude computed via finite differences |
| Texture Variance | Mean local variance over 8 × 8 sliding windows |
| Mean Intensity | Overall greyscale mean of the scan |

These features are combined in a calibrated linear model passed through a sigmoid to produce a malignancy probability in the range [0.03, 0.97].

### Deep-Learning Backend (TensorFlow)

When `tensorflow` is installed and `brain_tumor_model.weights.h5` is present in the project root, the classifier uses:

- **Backbone:** EfficientNetB0 pre-trained on ImageNet (frozen during inference)
- **Head:** GlobalAveragePooling2D → BatchNorm → Dense(256, ReLU) → Dropout(0.4) → Dense(64, ReLU) → Dropout(0.2) → Dense(1, sigmoid)
- **Input size:** 224 × 224 × 3
- **Loss:** Binary cross-entropy | **Metrics:** Accuracy, AUC

### Risk Classification

| Malignancy Probability | Risk Level | Action |
|---|---|---|
| ≥ 65% | High Risk | Immediate neuro-oncology consultation advised |
| 35–64% | Moderate Risk | Follow-up MRI with contrast + specialist evaluation |
| < 35% | Low Risk | Periodic monitoring recommended |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Web framework | Flask 3.x |
| Image processing | Pillow, NumPy |
| Deep learning (optional) | TensorFlow 2.x, EfficientNetB0 |
| Frontend charts | Chart.js (doughnut) |
| WSGI server (production) | Gunicorn |

---

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/realnut840/neuroscan_ai.git
cd neuroscan_ai
pip install -r requirements.txt
```

To enable the deep-learning backend, also install TensorFlow:

```bash
pip install tensorflow
```

### Running Locally

```bash
python3 app.py
```

Open **http://127.0.0.1:5001** in your browser.

> **Note:** macOS reserves port 5000 for AirPlay Receiver. The app runs on port 5001 by default.

### Enabling the Deep-Learning Backend

1. Train or obtain a compatible `brain_tumor_model.weights.h5` file
2. Place it in the project root directory
3. Restart the app — the health endpoint will confirm `"backend": "tensorflow"` and `"demo_mode": false`

---

## API Reference

### `GET /api/health`

Returns the current classifier state.

```json
{
  "status": "ok",
  "backend": "heuristic",
  "demo_mode": true
}
```

| Field | Values |
|---|---|
| `backend` | `"heuristic"`, `"tensorflow-untrained"`, `"tensorflow"` |
| `demo_mode` | `true` when no trained weights are loaded |

### `POST /analyze`

Accepts a multipart form upload with field name `file`. Returns an HTML results page.

### `GET /uploads/<filename>`

Serves a previously uploaded image by UUID filename.

---

## Project Structure

```
neuroscan_ai/
├── app.py               # Flask routes and upload handling
├── model.py             # BrainTumorClassifier (heuristic + TF backends)
├── requirements.txt     # Python dependencies
├── Procfile             # Gunicorn start command for Render/Heroku
├── templates/
│   ├── base.html        # Shared layout
│   ├── index.html       # Upload page
│   └── result.html      # Results page with chart
├── static/
│   ├── css/style.css
│   └── js/main.js
└── uploads/             # Temporary image storage (git-ignored)
```

---

## Deployment (Render)

1. Push the repository to GitHub
2. Create a new **Web Service** on [Render](https://render.com) and connect the repo
3. Set the following:
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `gunicorn app:app`
4. Deploy — Render will provide a public HTTPS URL

---

## Disclaimer

This application is a **research and educational prototype**. It:

- Has **not** been validated on clinical patient populations
- Is **not** approved by any medical regulatory authority
- Must **never** be used as the sole or primary basis for any medical decision

Always consult qualified medical professionals — radiologists, neurologists, and oncologists — for diagnosis and treatment planning.

---

## License

This project is intended for educational use. No clinical warranty is provided.
