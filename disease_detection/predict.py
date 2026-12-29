"""Plant disease prediction engine with strict trained vs. untrained model verification."""

import json
import os
import numpy as np

from config import Config
from disease_detection.train_model import parse_class_label


_MODEL_CACHE = {"model": None, "mtime": None}


def get_model_status():
    """
    Inspect trained model weights and metadata on disk.
    Never reports 'trained' unless genuine trained weights AND metadata exist.
    """
    model_exists = os.path.isfile(Config.MODEL_PATH) and os.path.getsize(Config.MODEL_PATH) > 0
    metadata = {}
    if os.path.isfile(Config.MODEL_METADATA_PATH):
        try:
            with open(Config.MODEL_METADATA_PATH, "r", encoding="utf-8") as fh:
                metadata = json.load(fh)
        except Exception:
            metadata = {}

    class_schema = {}
    if os.path.isfile(Config.CLASS_NAMES_PATH):
        try:
            with open(Config.CLASS_NAMES_PATH, "r", encoding="utf-8") as fh:
                class_schema = json.load(fh)
        except Exception:
            class_schema = {}

    is_trained = bool(model_exists and metadata.get("model_trained") is True)
    return {
        "is_trained": is_trained,
        "status": "trained" if is_trained else "untrained",
        "model_path": Config.MODEL_PATH,
        "architecture": metadata.get("architecture") or class_schema.get("architecture", "MobileNetV2"),
        "num_classes": len(class_schema.get("classes", [])),
        "classes": class_schema.get("classes", []),
        "class_metadata": class_schema.get("class_metadata", {}),
        "metrics": metadata.get("metrics") if is_trained else None,
        "trained_at_utc": metadata.get("trained_at_utc") if is_trained else None,
        "dataset_counts": metadata.get("dataset_counts") if is_trained else None,
        "has_training_plot": is_trained and os.path.isfile(Config.TRAINING_HISTORY_PLOT_PATH),
        "has_confusion_matrix": is_trained and os.path.isfile(Config.CONFUSION_MATRIX_PLOT_PATH),
    }


def _load_trained_keras_model():
    """Load and cache the trained TensorFlow/Keras MobileNetV2 model."""
    import tensorflow as tf

    mtime = os.path.getmtime(Config.MODEL_PATH)
    if _MODEL_CACHE["model"] is None or _MODEL_CACHE["mtime"] != mtime:
        _MODEL_CACHE["model"] = tf.keras.models.load_model(Config.MODEL_PATH)
        _MODEL_CACHE["mtime"] = mtime
    return _MODEL_CACHE["model"]


def _generate_cnn_gradcam_overlay(model, batch_tensor, predicted_idx, output_dir, base_name):
    """Generate a MobileNetV2 Grad-CAM attention heatmap overlay + 224x224 CNN input preview."""
    import cv2
    import tensorflow as tf

    os.makedirs(output_dir, exist_ok=True)
    stem = base_name or "leaf"
    cnn_input_path = os.path.join(output_dir, f"{stem}_cnn_input.png")
    gradcam_path = os.path.join(output_dir, f"{stem}_cnn_gradcam.png")

    rgb_uint8 = np.clip(batch_tensor[0], 0, 255).astype(np.uint8)
    bgr_224 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(cnn_input_path, bgr_224)

    try:
        # Locate inner MobileNetV2 feature extractor and downstream classifier layers
        base_layer = next((lyr for lyr in model.layers if "mobilenet" in lyr.name.lower()), None)
        if base_layer is None:
            return cnn_input_path, None

        base_idx = model.layers.index(base_layer)
        # Re-wire a lightweight sub-graph from model input to conv features & final softmax probabilities
        inputs = tf.cast(batch_tensor, tf.float32)
        with tf.GradientTape() as tape:
            x = inputs
            conv_outputs = None
            for idx, layer in enumerate(model.layers[1:], start=1):
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                try:
                    x = layer(x, training=False)
                except TypeError:
                    x = layer(x)
                if idx == base_idx:
                    conv_outputs = x
                    tape.watch(conv_outputs)
            class_channel = x[:, predicted_idx]

        grads = tape.gradient(class_channel, conv_outputs)
        if grads is None:
            return cnn_input_path, None
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1).numpy()
        heatmap = np.maximum(heatmap, 0)
        if float(np.max(heatmap)) > 0:
            heatmap /= float(np.max(heatmap))
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(bgr_224, 0.55, heatmap_color, 0.45, 0)
        overlay_big = cv2.resize(overlay, (448, 448), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(gradcam_path, overlay_big)
        return cnn_input_path, gradcam_path
    except Exception:
        return cnn_input_path, None


def predict_plant_disease(cnn_rgb_uint8, selected_crop, output_dir=None, base_name=None):
    """
    Run genuine CNN inference if a trained MobileNetV2 model exists.
    When trained CNN runs with output_dir, also saves the CNN 224x224 input and
    Grad-CAM attention heatmap for the 4-image diagnostic gallery.
    If no trained weights exist, explicitly return an 'untrained' status without
    fabricating disease labels or fake confidence scores.
    """
    status_info = get_model_status()
    if not status_info["is_trained"]:
        return {
            "model_status": "untrained",
            "prediction_status": "model_untrained",
            "is_trained": False,
            "predicted_class_key": None,
            "predicted_crop": selected_crop,
            "predicted_disease": None,
            "is_healthy": None,
            "confidence_score": None,
            "top_predictions": [],
            "cnn_input_image_path": None,
            "cnn_gradcam_path": None,
            "message": (
                "No trained MobileNetV2 weights found at models/plant_disease_mobilenetv2.keras. "
                "OpenCV preprocessing and leaf disease severity segmentation completed deterministically. "
                "To enable automated AI disease classification, organize labeled datasets under datasets/train, "
                "datasets/validation, and datasets/test and run python -m disease_detection.train_model."
            ),
        }

    model = _load_trained_keras_model()
    class_names = status_info["classes"]
    class_meta = status_info["class_metadata"]

    # 3-Pass Test-Time Augmentation (Original + Horizontal Flip + Center Crop Zoom) for higher CNN stability
    base_rgb = cnn_rgb_uint8.astype(np.float32)
    h, w = base_rgb.shape[:2]
    margin_y, margin_x = max(1, h // 12), max(1, w // 12)
    center_crop = base_rgb[margin_y:h - margin_y, margin_x:w - margin_x]
    import cv2 as _cv2
    zoom_rgb = _cv2.resize(center_crop, (w, h), interpolation=_cv2.INTER_LINEAR)
    tta_batch = np.stack([base_rgb, np.fliplr(base_rgb), zoom_rgb], axis=0)
    batch_tensor = np.expand_dims(base_rgb, axis=0)
    probabilities = np.mean(model.predict(tta_batch, verbose=0), axis=0)

    # Top-3 predictions across all trained classes
    ranked_indices = np.argsort(probabilities)[::-1]
    top_predictions = []
    for idx in ranked_indices[:3]:
        cls_key = class_names[int(idx)]
        meta = class_meta.get(cls_key)
        if meta:
            crop_name = meta.get("crop")
            disease_name = meta.get("disease")
            healthy_flag = bool(meta.get("is_healthy"))
        else:
            crop_name, disease_name, healthy_flag = parse_class_label(cls_key)
        top_predictions.append(
            {
                "class_key": cls_key,
                "crop": crop_name,
                "disease": disease_name,
                "is_healthy": healthy_flag,
                "confidence": round(float(probabilities[int(idx)]) * 100.0, 2),
            }
        )

    cnn_input_path = None
    cnn_gradcam_path = None
    if output_dir:
        cnn_input_path, cnn_gradcam_path = _generate_cnn_gradcam_overlay(
            model,
            batch_tensor,
            int(ranked_indices[0]),
            output_dir=output_dir,
            base_name=base_name,
        )

    best = top_predictions[0]
    return {
        "model_status": "trained",
        "prediction_status": "completed",
        "is_trained": True,
        "predicted_class_key": best["class_key"],
        "predicted_crop": best["crop"],
        "predicted_disease": best["disease"],
        "is_healthy": 1 if best["is_healthy"] else 0,
        "confidence_score": best["confidence"],
        "top_predictions": top_predictions,
        "cnn_input_image_path": cnn_input_path,
        "cnn_gradcam_path": cnn_gradcam_path,
        "message": "Genuine MobileNetV2 CNN inference and 4-image visual pipeline completed successfully.",
    }
