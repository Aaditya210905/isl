import argparse
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch

from configs import LstmConfig, TransformerConfig
from models import LSTM, Transformer
from utils import load_label_map


FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080


def process_landmarks(landmarks):
    x_list, y_list = [], []
    for landmark in landmarks.landmark:
        x_list.append(landmark.x)
        y_list.append(landmark.y)
    return x_list, y_list


def process_hand_keypoints(results):
    hand1_x, hand1_y, hand2_x, hand2_y = [], [], [], []
    if results.multi_hand_landmarks is not None:
        if len(results.multi_hand_landmarks) > 0:
            hand1_x, hand1_y = process_landmarks(results.multi_hand_landmarks[0])
        if len(results.multi_hand_landmarks) > 1:
            hand2_x, hand2_y = process_landmarks(results.multi_hand_landmarks[1])
    return hand1_x, hand1_y, hand2_x, hand2_y


def process_pose_keypoints(results):
    if results.pose_landmarks is None:
        return [], []
    pose_x, pose_y = process_landmarks(results.pose_landmarks)
    # Training pipeline expects 25 pose points.
    pose_x = pose_x[:25]
    pose_y = pose_y[:25]
    return pose_x, pose_y


def swap_hands(left_wrist, right_wrist, hand, input_hand):
    left_wrist_x, left_wrist_y = left_wrist
    right_wrist_x, right_wrist_y = right_wrist
    hand_x, hand_y = hand

    left_dist = (left_wrist_x - hand_x) ** 2 + (left_wrist_y - hand_y) ** 2
    right_dist = (right_wrist_x - hand_x) ** 2 + (right_wrist_y - hand_y) ** 2

    if left_dist < right_dist and input_hand == "h2":
        return True
    if right_dist < left_dist and input_hand == "h1":
        return True
    return False


def interpolate_and_scale(arr):
    arr_x = pd.DataFrame(arr[:, :, 0]).interpolate(
        method="linear", limit_direction="both"
    )
    arr_x = arr_x.to_numpy()

    arr_y = pd.DataFrame(arr[:, :, 1]).interpolate(
        method="linear", limit_direction="both"
    )
    arr_y = arr_y.to_numpy()

    if np.count_nonzero(~np.isnan(arr_x)) == 0:
        arr_x = np.zeros(arr_x.shape)
    if np.count_nonzero(~np.isnan(arr_y)) == 0:
        arr_y = np.zeros(arr_y.shape)

    arr_x = arr_x * FRAME_WIDTH
    arr_y = arr_y * FRAME_HEIGHT

    return np.stack([arr_x, arr_y], axis=-1).astype(np.float32)


def frame_to_keypoints(hand_results, pose_results):
    hand1_x, hand1_y, hand2_x, hand2_y = process_hand_keypoints(hand_results)
    pose_x, pose_y = process_pose_keypoints(pose_results)

    pose_x = pose_x if pose_x else [np.nan] * 25
    pose_y = pose_y if pose_y else [np.nan] * 25

    if len(hand1_x) > 0 and len(hand2_x) == 0:
        if swap_hands(
            left_wrist=(pose_x[15], pose_y[15]),
            right_wrist=(pose_x[16], pose_y[16]),
            hand=(hand1_x[0], hand1_y[0]),
            input_hand="h1",
        ):
            hand1_x, hand1_y, hand2_x, hand2_y = hand2_x, hand2_y, hand1_x, hand1_y
    elif len(hand1_x) == 0 and len(hand2_x) > 0:
        if swap_hands(
            left_wrist=(pose_x[15], pose_y[15]),
            right_wrist=(pose_x[16], pose_y[16]),
            hand=(hand2_x[0], hand2_y[0]),
            input_hand="h2",
        ):
            hand1_x, hand1_y, hand2_x, hand2_y = hand2_x, hand2_y, hand1_x, hand1_y

    hand1_x = hand1_x if hand1_x else [np.nan] * 21
    hand1_y = hand1_y if hand1_y else [np.nan] * 21
    hand2_x = hand2_x if hand2_x else [np.nan] * 21
    hand2_y = hand2_y if hand2_y else [np.nan] * 21

    pose = np.stack([np.array(pose_x, dtype=np.float32), np.array(pose_y, dtype=np.float32)], axis=-1)
    hand1 = np.stack([np.array(hand1_x, dtype=np.float32), np.array(hand1_y, dtype=np.float32)], axis=-1)
    hand2 = np.stack([np.array(hand2_x, dtype=np.float32), np.array(hand2_y, dtype=np.float32)], axis=-1)
    return {"pose": pose, "hand1": hand1, "hand2": hand2}


def prepare_model_input(frame_buffer, max_frame_len):
    pose = np.array([frame["pose"] for frame in frame_buffer], dtype=np.float32)
    hand1 = np.array([frame["hand1"] for frame in frame_buffer], dtype=np.float32)
    hand2 = np.array([frame["hand2"] for frame in frame_buffer], dtype=np.float32)

    pose = interpolate_and_scale(pose).reshape(-1, 50)
    hand1 = interpolate_and_scale(hand1).reshape(-1, 42)
    hand2 = interpolate_and_scale(hand2).reshape(-1, 42)

    final_data = np.concatenate((pose, hand1, hand2), axis=-1)

    if final_data.shape[0] < max_frame_len:
        final_data = np.pad(
            final_data,
            ((0, max_frame_len - final_data.shape[0]), (0, 0)),
            mode="constant",
        )

    return torch.FloatTensor(final_data).unsqueeze(0)


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def get_state_dict(ckpt):
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    return ckpt


def normalize_state_dict_keys(state_dict):
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint does not contain a valid state dict")

    if all(k.startswith("module.") for k in state_dict.keys()):
        return {k[len("module.") :]: v for k, v in state_dict.items()}

    return state_dict


def detect_model_type(state_dict):
    keys = state_dict.keys()
    if any(k.startswith("lstm.") for k in keys):
        return "lstm"
    if (
        "l2.weight" in state_dict
        or any(k.startswith("embedding.") for k in keys)
        or any(k.startswith("layers.") for k in keys)
    ):
        return "transformer"
    raise ValueError(
        "Could not infer model type from checkpoint. Pass a valid LSTM/Transformer checkpoint."
    )


def infer_n_classes(state_dict, model_type):
    key = "l1.weight" if model_type == "lstm" else "l2.weight"
    if key not in state_dict:
        raise ValueError(
            f"Could not infer number of classes for model type '{model_type}' from checkpoint"
        )
    return int(state_dict[key].shape[0])


def infer_input_size(state_dict, model_type):
    if model_type == "lstm":
        key = "lstm.weight_ih_l0"
        if key not in state_dict:
            raise ValueError("Could not infer LSTM input size from checkpoint")
        return int(state_dict[key].shape[1])

    key = "l1.weight"
    if key not in state_dict:
        raise ValueError("Could not infer Transformer input size from checkpoint")
    return int(state_dict[key].shape[1])


def infer_transformer_size(state_dict):
    key = "l1.weight"
    if key not in state_dict:
        raise ValueError("Could not infer Transformer size from checkpoint")

    hidden_size = int(state_dict[key].shape[0])
    if hidden_size == 256:
        return "small"
    if hidden_size == 512:
        return "large"
    raise ValueError(
        f"Unsupported Transformer hidden size in checkpoint: {hidden_size}. "
        "Expected 256 (small) or 512 (large)."
    )


def build_model_from_checkpoint(state_dict, device, requested_model_type="auto"):
    state_dict = normalize_state_dict_keys(state_dict)
    detected_model_type = detect_model_type(state_dict)

    if requested_model_type != "auto" and requested_model_type != detected_model_type:
        raise ValueError(
            f"Model type mismatch: requested '{requested_model_type}', but checkpoint is '{detected_model_type}'."
        )

    model_type = (
        detected_model_type if requested_model_type == "auto" else requested_model_type
    )
    n_classes = infer_n_classes(state_dict, model_type)

    input_size = infer_input_size(state_dict, model_type)
    if input_size != 134:
        raise ValueError(
            f"Checkpoint expects input_size={input_size}, but this script extracts 134-dim keypoint features. "
            "Use a non-CNN checkpoint (e.g., include_no_cnn_*)."
        )

    if model_type == "lstm":
        model = LSTM(config=LstmConfig(), n_classes=n_classes).to(device)
    else:
        transformer_size = infer_transformer_size(state_dict)
        model = Transformer(
            config=TransformerConfig(size=transformer_size), n_classes=n_classes
        ).to(device)

    model.load_state_dict(state_dict)
    return model, model_type, n_classes


def create_pose_model():
    try:
        return mp.solutions.pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            upper_body_only=True,
        )
    except TypeError:
        return mp.solutions.pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )


def load_checkpoint(path, device):
    try:
        # PyTorch >= 2.6 defaults to weights_only=True, which breaks older checkpoints.
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # PyTorch < 2.6 does not support weights_only argument.
        return torch.load(path, map_location=device)


def parse_camera_source(camera_arg):
    camera_arg = str(camera_arg).strip()
    if camera_arg.lstrip("+-").isdigit():
        return int(camera_arg)
    return camera_arg


def main(args):
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.model_path, device)
    state_dict = get_state_dict(ckpt)

    model, model_type, n_classes = build_model_from_checkpoint(
        state_dict, device, requested_model_type=args.model_type
    )
    model.eval()

    label_map = load_label_map(args.dataset)
    idx_to_label = {int(v): k for k, v in label_map.items()}

    if len(idx_to_label) != n_classes:
        print(
            f"Warning: label map size ({len(idx_to_label)}) and model output size ({n_classes}) differ. "
            "Use --dataset include or --dataset include50 to match your checkpoint."
        )

    camera_source = parse_camera_source(args.camera)
    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera/video source: {camera_source}")

    hands = mp.solutions.hands.Hands(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        max_num_hands=2,
    )
    pose = create_pose_model()

    frame_buffer = deque(maxlen=args.max_frame_len)
    pred_label = "collecting frames"
    confidence = 0.0

    print("Press 'q' to quit, 'c' to clear frame buffer")
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand_results = hands.process(rgb)
            pose_results = pose.process(rgb)

            frame_kps = frame_to_keypoints(hand_results, pose_results)
            frame_buffer.append(frame_kps)

            if len(frame_buffer) >= args.min_frames:
                input_data = prepare_model_input(frame_buffer, args.max_frame_len).to(device)
                output = model(input_data)
                probs = torch.softmax(output, dim=-1)[0].detach().cpu().numpy()
                pred_idx = int(np.argmax(probs))
                confidence = float(probs[pred_idx])
                pred_label = idx_to_label.get(pred_idx, f"class_{pred_idx}")
            else:
                pred_label = f"collecting frames ({len(frame_buffer)}/{args.min_frames})"

            cv2.putText(
                frame,
                f"Prediction: {pred_label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            cv2.putText(
                frame,
                f"Confidence: {confidence:.2f}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            cv2.imshow(f"INCLUDE {model_type.upper()} Live Inference", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                frame_buffer.clear()

    cap.release()
    hands.close()
    pose.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run live webcam/video inference with LSTM or Transformer"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="augs_lstm.pth",
        help="path to .pth checkpoint",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="include",
        choices=["include", "include50"],
        help="label map to decode class index",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="0",
        help="webcam index (e.g. 0) or path to a video file",
    )
    parser.add_argument(
        "--max_frame_len",
        type=int,
        default=169,
        help="number of frames expected by model",
    )
    parser.add_argument(
        "--min_frames",
        type=int,
        default=24,
        help="minimum frames before first prediction",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="device selection",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="auto",
        choices=["auto", "lstm", "transformer"],
        help="model architecture to load; auto infers from checkpoint",
    )
    main(parser.parse_args())