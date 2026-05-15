"""
Flask web application for Sign Language Gesture Recognition.
Provides a drag-and-drop video upload UI, processes videos through
the existing INCLUDE inference pipeline, and streams real-time
progress updates to the browser via Server-Sent Events.
"""

import os
import sys
import time
import json
import uuid
import threading
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import base64
from flask import Flask, render_template, request, jsonify, Response, send_from_directory

# ── project imports ──────────────────────────────────────────────────
from configs import LstmConfig, TransformerConfig
from models import LSTM, Transformer
from utils import load_label_map

# ── reuse helpers from live_inference_lstm.py ────────────────────────
from live_inference_lstm import (
    process_landmarks,
    process_hand_keypoints,
    process_pose_keypoints,
    swap_hands,
    interpolate_and_scale,
    frame_to_keypoints,
    prepare_model_input,
    resolve_device,
    get_state_dict,
    build_model_from_checkpoint,
    create_pose_model,
    load_checkpoint,
    FRAME_WIDTH,
    FRAME_HEIGHT,
)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# ── in-memory job store ──────────────────────────────────────────────
jobs: dict = {}


# ── model singleton ──────────────────────────────────────────────────
_model_cache = {}


def get_model(model_path="augs_transformer.pth", dataset="include", device_arg="auto"):
    key = (model_path, dataset, device_arg)
    if key not in _model_cache:
        device = resolve_device(device_arg)
        ckpt = load_checkpoint(model_path, device)
        state_dict = get_state_dict(ckpt)
        model, model_type, n_classes = build_model_from_checkpoint(state_dict, device)
        model.eval()
        label_map = load_label_map(dataset)
        idx_to_label = {int(v): k for k, v in label_map.items()}
        _model_cache[key] = {
            "model": model,
            "model_type": model_type,
            "device": device,
            "idx_to_label": idx_to_label,
            "n_classes": n_classes,
        }
    return _model_cache[key]


# ── video processing worker ─────────────────────────────────────────
def process_video(job_id, video_path, model_path, dataset, max_frame_len=169, min_frames=24):
    """Process a video file through the sign-language recognition pipeline."""
    job = jobs[job_id]
    job["status"] = "loading_model"
    job["progress"] = 5
    job["message"] = "Loading model…"

    try:
        cache = get_model(model_path, dataset)
        model = cache["model"]
        device = cache["device"]
        idx_to_label = cache["idx_to_label"]
        model_type = cache["model_type"]

        job["status"] = "opening_video"
        job["progress"] = 10
        job["message"] = "Opening video…"

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            job["status"] = "error"
            job["message"] = "Could not open video file."
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        job["total_frames"] = total_frames
        job["fps"] = fps

        hands = mp.solutions.hands.Hands(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            max_num_hands=2,
        )
        pose = create_pose_model()

        frame_buffer = deque(maxlen=max_frame_len)
        frame_predictions = []
        frame_idx = 0
        last_frame = None

        job["status"] = "processing"
        job["progress"] = 15
        job["message"] = "Extracting keypoints & running inference…"

        with torch.no_grad():
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                last_frame = frame.copy()

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hand_results = hands.process(rgb)
                pose_results = pose.process(rgb)

                frame_kps = frame_to_keypoints(hand_results, pose_results)
                frame_buffer.append(frame_kps)
                frame_idx += 1

                # Predict every 5 frames to keep progress smooth
                if len(frame_buffer) >= min_frames and frame_idx % 5 == 0:
                    input_data = prepare_model_input(frame_buffer, max_frame_len).to(device)
                    output = model(input_data)
                    probs = torch.softmax(output, dim=-1)[0].detach().cpu().numpy()
                    pred_idx = int(np.argmax(probs))
                    confidence = float(probs[pred_idx])
                    pred_label = idx_to_label.get(pred_idx, f"class_{pred_idx}")

                    frame_predictions.append({
                        "frame": frame_idx,
                        "time": round(frame_idx / fps, 2),
                        "label": pred_label,
                        "confidence": round(confidence, 4),
                    })

                # Update progress
                pct = 15 + int((frame_idx / max(total_frames, 1)) * 80)
                job["progress"] = min(pct, 95)
                job["message"] = f"Processing frame {frame_idx}/{total_frames}…"
                job["current_frame"] = frame_idx

        cap.release()
        hands.close()
        pose.close()

        # ── aggregate final prediction ───────────────────────────
        if frame_predictions:
            # Final prediction = last prediction with the full buffer
            input_data = prepare_model_input(frame_buffer, max_frame_len).to(device)
            output = model(input_data)
            probs = torch.softmax(output, dim=-1)[0].detach().cpu().numpy()

            # Top-5
            top_indices = np.argsort(probs)[::-1][:5]
            top_predictions = []
            for idx in top_indices:
                top_predictions.append({
                    "label": idx_to_label.get(int(idx), f"class_{idx}"),
                    "confidence": round(float(probs[idx]) * 100, 2),
                })

            final_label = top_predictions[0]["label"]
            final_confidence = top_predictions[0]["confidence"]
        else:
            final_label = "No prediction"
            final_confidence = 0
            top_predictions = []

        # ── render last frame with prediction overlay ────────────
        last_frame_url = None
        if last_frame is not None:
            h, w = last_frame.shape[:2]
            overlay = last_frame.copy()
            # Semi-transparent dark banner at the top
            cv2.rectangle(overlay, (0, 0), (w, 110), (0, 0, 0), -1)
            last_frame = cv2.addWeighted(overlay, 0.6, last_frame, 0.4, 0)

            cv2.putText(
                last_frame,
                f"Prediction: {final_label}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                last_frame,
                f"Confidence: {final_confidence:.1f}%",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            result_filename = f"{job_id}.jpg"
            result_path = os.path.join(RESULTS_FOLDER, result_filename)
            cv2.imwrite(result_path, last_frame)
            last_frame_url = f"/results/{result_filename}"

        job["status"] = "done"
        job["progress"] = 100
        job["message"] = "Processing complete!"
        job["result"] = {
            "final_label": final_label,
            "final_confidence": final_confidence,
            "top_predictions": top_predictions,
            "total_frames_processed": frame_idx,
            "video_duration": round(frame_idx / fps, 2),
            "model_type": model_type,
            "timeline": frame_predictions[-20:],  # last 20 predictions
            "last_frame_url": last_frame_url,
        }

    except Exception as e:
        job["status"] = "error"
        job["progress"] = 0
        job["message"] = f"Error: {str(e)}"
        import traceback
        traceback.print_exc()

    finally:
        # Clean up video file
        try:
            os.remove(video_path)
        except OSError:
            pass


# ── routes ───────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/results/<filename>")
def serve_result(filename):
    return send_from_directory(RESULTS_FOLDER, filename)


@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "No video file uploaded"}), 400

    video = request.files["video"]
    if video.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    ext = os.path.splitext(video.filename)[1].lower()
    if ext not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        return jsonify({"error": "Unsupported video format. Use MP4, AVI, MOV, MKV, or WebM."}), 400

    job_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_FOLDER, f"{job_id}{ext}")
    video.save(save_path)

    model_path = request.form.get("model_path", "augs_transformer.pth")
    dataset = request.form.get("dataset", "include")

    jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": "Queued for processing…",
        "result": None,
        "current_frame": 0,
        "total_frames": 0,
        "filename": video.filename,
    }

    thread = threading.Thread(
        target=process_video,
        args=(job_id, save_path, model_path, dataset),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id):
    """SSE endpoint – streams JSON events until the job finishes."""

    def generate():
        while True:
            job = jobs.get(job_id)
            if job is None:
                yield f"data: {json.dumps({'error': 'Job not found'})}\n\n"
                break

            payload = {
                "status": job["status"],
                "progress": job["progress"],
                "message": job["message"],
                "current_frame": job.get("current_frame", 0),
                "total_frames": job.get("total_frames", 0),
            }

            if job["status"] == "done":
                payload["result"] = job["result"]
                yield f"data: {json.dumps(payload)}\n\n"
                break

            if job["status"] == "error":
                yield f"data: {json.dumps(payload)}\n\n"
                break

            yield f"data: {json.dumps(payload)}\n\n"
            time.sleep(0.5)

    return Response(generate(), mimetype="text/event-stream")


# ── entry point ──────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
