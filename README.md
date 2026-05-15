# INCLUDE — Indian Sign Language Gesture Recognition

A web-based application that recognizes **Indian Sign Language (ISL)** gestures from uploaded video files using deep learning. The system extracts hand and body pose keypoints via **MediaPipe**, processes them through a trained **Transformer/LSTM** model, and displays the predicted sign along with confidence scores.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask)
![MediaPipe](https://img.shields.io/badge/MediaPipe-latest-4285F4?logo=google)

---

## Features

- **Video Upload UI** — Drag-and-drop or browse to upload sign language video files (MP4, AVI, MOV, MKV, WebM)
- **Real-Time Processing** — Live progress bar with frame-by-frame status updates via Server-Sent Events (SSE)
- **Last Frame Output** — Displays the final video frame with the prediction and confidence overlaid (like the CLI output)
- **Top-5 Predictions** — Shows the top 5 predicted signs with animated confidence bars
- **Confidence Ring** — Visual confidence score indicator with gradient animation
- **Model Selection** — Choose between Transformer (Large) and LSTM models at inference time
- **263 Sign Classes** — Trained on the full INCLUDE dataset covering 263 ISL signs

---

## Project Structure

```
INCLUDE/
├── web_app.py                  # Flask web server (main entry point)
├── live_inference_lstm.py      # Core inference pipeline (keypoint extraction + model prediction)
├── configs.py                  # Model configurations (LstmConfig, TransformerConfig)
├── utils.py                    # Utility functions (label map loader, etc.)
├── models/
│   ├── __init__.py             # Model exports
│   ├── lstm.py                 # LSTM model architecture
│   └── transformer.py          # Transformer model architecture
├── label_maps/
│   ├── label_map_include.json  # 263-class label map
│   └── label_map_include50.json# 50-class label map
├── templates/
│   └── index.html              # Web UI template
├── static/
│   ├── style.css               # UI styling (glassmorphism dark theme)
│   └── app.js                  # Client-side logic (upload, progress, results)
├── augs_transformer.pth        # Pre-trained Transformer model checkpoint
├── augs_lstm.pth               # Pre-trained LSTM model checkpoint
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Tech Stack

| Component        | Technology                          |
|------------------|-------------------------------------|
| **Backend**      | Python, Flask                       |
| **Deep Learning**| PyTorch, Transformers (HuggingFace) |
| **Pose Estimation** | MediaPipe (Hands + Pose)         |
| **Frontend**     | HTML, CSS, JavaScript               |
| **Video Processing** | OpenCV                          |

---

## How It Works

```
Video Upload → Frame Extraction → MediaPipe Keypoint Detection → Keypoint Preprocessing
    → Model Inference (Transformer/LSTM) → Top-5 Predictions + Last Frame Output
```

1. **Upload** — User uploads a video of a person performing an ISL sign
2. **Keypoint Extraction** — Each frame is processed through MediaPipe to extract:
   - 25 pose keypoints (x, y)
   - 21 hand keypoints × 2 hands (x, y)
   - Total: **134 features per frame**
3. **Preprocessing** — Keypoints are interpolated, scaled, and padded to a fixed sequence length (169 frames)
4. **Inference** — The preprocessed sequence is fed through the Transformer/LSTM model
5. **Results** — The predicted sign label, confidence score, and annotated last frame are returned

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

```bash
# Clone or navigate to the project directory
cd INCLUDE

# Create a virtual environment (recommended)
python -m venv venv

# Activate the virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install flask
```

### Dependencies

- `torch` — Deep learning framework
- `transformers` — HuggingFace Transformers (for Bert-based Transformer config)
- `timm` — PyTorch Image Models
- `mediapipe` — Hand and pose keypoint detection
- `opencv-python` — Video processing
- `flask` — Web server
- `numpy`, `pandas` — Data manipulation
- `scikit-learn` — ML utilities

---

## Usage

### Start the Web App

```bash
python web_app.py
```

The server starts at **http://127.0.0.1:5000**

### Steps

1. Open `http://127.0.0.1:5000` in your browser
2. **Upload** a video file (drag-and-drop or click to browse)
3. Select the **model** (Transformer or LSTM) and **dataset** (INCLUDE 263 or INCLUDE 50)
4. Click **Analyze Video**
5. Watch the real-time progress as frames are processed
6. View the results:
   - Last frame with prediction overlay
   - Top-5 predicted signs with confidence scores
   - Processing metadata (model type, frames, duration)

### CLI Inference (Alternative)

You can also run inference directly from the command line:

```bash
python live_inference_lstm.py --camera "path/to/video.mp4" --model_path augs_transformer.pth --dataset include
```

| Argument        | Default               | Description                              |
|-----------------|-----------------------|------------------------------------------|
| `--model_path`  | `augs_lstm.pth`       | Path to `.pth` checkpoint                |
| `--dataset`     | `include`             | Label map: `include` (263) or `include50` |
| `--camera`      | `0`                   | Webcam index or video file path          |
| `--max_frame_len` | `169`               | Max frames expected by model             |
| `--min_frames`  | `24`                  | Min frames before first prediction       |
| `--device`      | `auto`                | `auto`, `cpu`, or `cuda`                 |
| `--model_type`  | `auto`                | `auto`, `lstm`, or `transformer`         |

---

## Supported Signs (263 Classes)

The model recognizes 263 ISL signs including common words like:

> hello, thankyou, howareyou, goodmorning, goodnight, family, friend, mother, father, brother, sister, doctor, teacher, student, school, hospital, happy, sad, beautiful, animal, car, train, book, computer, telephone, ...

See [`label_maps/label_map_include.json`](label_maps/label_map_include.json) for the full list.

---

## Model Details

| Model        | Architecture                     | Checkpoint             | Size    |
|--------------|----------------------------------|------------------------|---------|
| Transformer  | BERT-based (512 hidden, 8 heads, 4 layers) | `augs_transformer.pth` | ~196 MB |
| LSTM         | Bi-LSTM (256 hidden, 5 layers)   | `augs_lstm.pth`        | ~83 MB  |

Both models take **134-dimensional keypoint features** as input (no CNN visual features).

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- [INCLUDE Dataset](https://zenodo.org/record/4010759) — Indian Sign Language dataset
- [MediaPipe](https://mediapipe.dev/) — Real-time pose and hand tracking
- [PyTorch](https://pytorch.org/) — Deep learning framework
- [HuggingFace Transformers](https://huggingface.co/transformers/) — Transformer architecture
