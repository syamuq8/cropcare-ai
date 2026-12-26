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


def predict_plant_disease(cnn_rgb_uint8, selected_crop):
    """
    Run genuine CNN inference if a trained MobileNetV2 model exists.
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

    # MobileNetV2 model includes a preprocess_input Lambda layer expecting [0, 255] float32 RGB
    batch_tensor = np.expand_dims(cnn_rgb_uint8.astype(np.float32), axis=0)
    probabilities = model.predict(batch_tensor, verbose=0)[0]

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
        "message": "Genuine MobileNetV2 CNN inference completed successfully.",
    }
