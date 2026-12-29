"""Genuine MobileNetV2 transfer-learning training & evaluation pipeline for plant disease detection."""

import os
import json
import argparse
from datetime import datetime, timezone

import numpy as np

from config import Config
from disease_detection.dataset_setup import inspect_dataset_directories


def parse_class_label(class_key):
    """Parse canonical folder names like 'Tomato___Early_blight' into (crop, disease, is_healthy)."""
    if "___" in class_key:
        crop_raw, disease_raw = class_key.split("___", 1)
    else:
        crop_raw, disease_raw = "Unknown", class_key

    crop_map = {
        "Tomato": "Tomato",
        "Rice": "Paddy/Rice",
        "Paddy": "Paddy/Rice",
        "Corn": "Maize",
        "Corn_(maize)": "Maize",
        "Maize": "Maize",
        "Banana": "Banana",
    }
    crop_name = crop_map.get(crop_raw, crop_raw.replace("_", " ").strip())
    disease_clean = disease_raw.replace("_", " ").strip()
    is_healthy = "healthy" in disease_clean.lower()
    if is_healthy:
        disease_clean = "Healthy"
    return crop_name, disease_clean, is_healthy


def build_mobilenetv2_model(num_classes, input_shape=(224, 224, 3), learning_rate=1e-3, weights="imagenet"):
    """Build MobileNetV2 transfer-learning CNN with rich augmentation and regularized classification head."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers
    from tensorflow.keras.applications import MobileNetV2

    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.18),
            layers.RandomZoom(0.18),
            layers.RandomContrast(0.12),
            layers.RandomBrightness(0.1),
        ],
        name="leaf_augmentation",
    )

    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = data_augmentation(inputs)
    # Exact MobileNetV2 normalization [-1, 1] using Keras built-in Rescaling (Keras 3 safe-mode compatible)
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.L2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="AgriAI_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model, base_model


def _plot_training_curves(history_dict, output_path):
    """Save accuracy and loss plots from real Keras training history."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history_dict["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, history_dict["accuracy"], "o-", color="#1b5e20", label="Training Accuracy")
    axes[0].plot(epochs, history_dict["val_accuracy"], "s--", color="#4caf50", label="Validation Accuracy")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_dict["loss"], "o-", color="#b71c1c", label="Training Loss")
    axes[1].plot(epochs, history_dict["val_loss"], "s--", color="#ff7043", label="Validation Loss")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_confusion_matrix(cm, class_names, output_path):
    """Save confusion matrix heatmap computed on the test split."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig_size = max(7, min(18, len(class_names) * 0.75))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    short_labels = [c.replace("___", "\n") for c in class_names]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=short_labels,
        yticklabels=short_labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Test Set Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close(fig)


def train_and_evaluate(epochs=15, fine_tune_epochs=5, batch_size=32, learning_rate=1e-3):
    """Train MobileNetV2 on datasets/train & validation, evaluate on datasets/test, and persist artifacts."""
    Config.ensure_directories()
    ds_info = inspect_dataset_directories()
    if not ds_info["ready_for_training"]:
        raise RuntimeError(
            "Dataset directories are empty or incomplete. Place labeled class folders under "
            f"'{Config.TRAIN_DIR}', '{Config.VALIDATION_DIR}', and '{Config.TEST_DIR}' before training."
        )

    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score

    img_size = Config.MODEL_INPUT_SIZE
    train_ds = tf.keras.utils.image_dataset_from_directory(
        Config.TRAIN_DIR,
        label_mode="categorical",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        Config.VALIDATION_DIR,
        label_mode="categorical",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )
    eval_dir = Config.TEST_DIR if ds_info["test"]["total_images"] > 0 else Config.VALIDATION_DIR
    test_ds = tf.keras.utils.image_dataset_from_directory(
        eval_dir,
        label_mode="categorical",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
    )

    class_names = list(train_ds.class_names)
    num_classes = len(class_names)
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    test_ds = test_ds.prefetch(buffer_size=autotune)

    model, base_model = build_mobilenetv2_model(
        num_classes=num_classes,
        input_shape=(img_size[0], img_size[1], 3),
        learning_rate=learning_rate,
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
        ModelCheckpoint(Config.MODEL_PATH, monitor="val_accuracy", save_best_only=True),
    ]

    print(f"[Train Phase 1] Transfer learning MobileNetV2 head for {epochs} epochs on {num_classes} classes...")
    history_1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)

    merged_history = {
        k: [float(v) for v in vals]
        for k, vals in history_1.history.items()
        if k in ("accuracy", "val_accuracy", "loss", "val_loss")
    }

    if fine_tune_epochs > 0:
        print(f"[Train Phase 2] Fine-tuning upper MobileNetV2 layers for {fine_tune_epochs} epochs...")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            metrics=["accuracy"],
        )
        history_2 = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs, callbacks=callbacks)
        for k in ("accuracy", "val_accuracy", "loss", "val_loss"):
            if k in history_2.history:
                merged_history[k].extend(float(v) for v in history_2.history[k])

    # Load best checkpointed weights if created, else save current model
    if os.path.isfile(Config.MODEL_PATH):
        model = tf.keras.models.load_model(Config.MODEL_PATH)
    else:
        model.save(Config.MODEL_PATH)

    # Evaluate strictly on test_ds
    y_true = []
    y_pred = []
    for batch_images, batch_labels in test_ds:
        preds = model.predict(batch_images, verbose=0)
        y_true.extend(np.argmax(batch_labels.numpy(), axis=1).tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())

    test_accuracy = float(accuracy_score(y_true, y_pred))
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    _plot_training_curves(merged_history, Config.TRAINING_HISTORY_PLOT_PATH)
    _plot_confusion_matrix(cm, class_names, Config.CONFUSION_MATRIX_PLOT_PATH)

    # Update class_names.json and model_metadata.json honestly from actual training output
    class_metadata = {}
    for cls_key in class_names:
        crop, disease, is_healthy = parse_class_label(cls_key)
        class_metadata[cls_key] = {
            "crop": crop,
            "disease": disease,
            "is_healthy": is_healthy,
        }

    with open(Config.CLASS_NAMES_PATH, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "model_trained": True,
                "architecture": "MobileNetV2",
                "input_size": [img_size[0], img_size[1], 3],
                "classes": class_names,
                "class_metadata": class_metadata,
            },
            fh,
            indent=2,
        )

    metadata = {
        "model_trained": True,
        "architecture": "MobileNetV2 (ImageNet Transfer Learning)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_classes": num_classes,
        "classes": class_names,
        "dataset_counts": {
            "train": ds_info["train"]["total_images"],
            "validation": ds_info["validation"]["total_images"],
            "test": ds_info["test"]["total_images"],
            "evaluation_split": "test" if ds_info["test"]["total_images"] > 0 else "validation",
        },
        "metrics": {
            "test_accuracy": round(test_accuracy, 4),
            "weighted_precision": round(float(precision_w), 4),
            "weighted_recall": round(float(recall_w), 4),
            "weighted_f1": round(float(f1_w), 4),
            "final_train_accuracy": round(merged_history["accuracy"][-1], 4),
            "final_val_accuracy": round(merged_history["val_accuracy"][-1], 4),
            "final_train_loss": round(merged_history["loss"][-1], 4),
            "final_val_loss": round(merged_history["val_loss"][-1], 4),
        },
        "per_class_report": report_dict,
        "history": merged_history,
        "training_plot": os.path.basename(Config.TRAINING_HISTORY_PLOT_PATH),
        "confusion_matrix_plot": os.path.basename(Config.CONFUSION_MATRIX_PLOT_PATH),
    }

    with open(Config.MODEL_METADATA_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print(f"Training complete. Test Accuracy={test_accuracy:.4f}, Weighted F1={f1_w:.4f}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MobileNetV2 plant disease classifier.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    train_and_evaluate(
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
