"""Application configuration for the AI Plant Disease Detection & Fertilizer Recommendation System."""

import os
from datetime import timedelta


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
DATABASE_URL = (
    os.environ.get("POSTGRES_URL")
    or os.environ.get("DATABASE_URL")
    or os.environ.get("DATABASE_URL_UNPOOLED")
    or ""
).strip()
IS_POSTGRES = DATABASE_URL.startswith(("postgres://", "postgresql://"))
RUNTIME_BASE_DIR = (
    os.environ.get("AGRI_RUNTIME_DIR", "/tmp/cropcare_runtime")
    if IS_VERCEL
    else BASE_DIR
)


class Config:
    """Central configuration object for Flask, database, ML models, and file paths."""

    IS_VERCEL = IS_VERCEL
    IS_POSTGRES = IS_POSTGRES
    DATABASE_URL = DATABASE_URL
    SECRET_KEY = os.environ.get("AGRI_SECRET_KEY", "agri-plant-disease-btech-2026-secret-key-change-in-prod")
    PERMANENT_SESSION_LIFETIME = timedelta(hours=8)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    # Database (Neon Postgres when DATABASE_URL/POSTGRES_URL is set, otherwise SQLite)
    DATABASE_DIR = os.path.join(RUNTIME_BASE_DIR, "database")
    DATABASE_PATH = DATABASE_URL if IS_POSTGRES else os.path.join(DATABASE_DIR, "plant_disease.db")

    # File upload and generated artifacts
    UPLOAD_FOLDER = os.path.join(RUNTIME_BASE_DIR, "uploads")
    PROCESSED_FOLDER = os.path.join(UPLOAD_FOLDER, "processed")
    SEGMENTATION_FOLDER = os.path.join(UPLOAD_FOLDER, "segmented")
    REPORT_FOLDER = os.path.join(RUNTIME_BASE_DIR, "generated_reports")

    # Datasets and trained model artifacts
    DATASET_DIR = os.path.join(BASE_DIR, "datasets")
    TRAIN_DIR = os.path.join(DATASET_DIR, "train")
    VALIDATION_DIR = os.path.join(DATASET_DIR, "validation")
    TEST_DIR = os.path.join(DATASET_DIR, "test")

    MODEL_DIR = os.path.join(BASE_DIR, "models")
    MODEL_PATH = os.path.join(MODEL_DIR, "plant_disease_mobilenetv2.keras")
    CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
    MODEL_METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")
    TRAINING_HISTORY_PLOT_PATH = os.path.join(MODEL_DIR, "training_accuracy_loss.png")
    CONFUSION_MATRIX_PLOT_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")

    # Upload validation rules (Vercel serverless requests cap at 4.5 MB)
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    MAX_CONTENT_LENGTH = (4 * 1024 * 1024) if IS_VERCEL else (10 * 1024 * 1024)
    MIN_IMAGE_WIDTH = 64
    MIN_IMAGE_HEIGHT = 64

    # AI / Computer Vision defaults
    MODEL_INPUT_SIZE = (224, 224)

    # Supported crops
    SUPPORTED_CROPS = ["Tomato", "Paddy/Rice", "Maize", "Banana", "Cotton"]

    @staticmethod
    def ensure_directories():
        """Create required writable runtime directories if they do not exist."""
        writable_dirs = [
            Config.UPLOAD_FOLDER,
            Config.PROCESSED_FOLDER,
            Config.SEGMENTATION_FOLDER,
            Config.REPORT_FOLDER,
        ]
        if not Config.IS_POSTGRES:
            writable_dirs.append(Config.DATABASE_DIR)
        if not Config.IS_VERCEL:
            writable_dirs.extend([
                Config.TRAIN_DIR,
                Config.VALIDATION_DIR,
                Config.TEST_DIR,
                Config.MODEL_DIR,
                os.path.join(BASE_DIR, "static", "images"),
            ])
        for directory in writable_dirs:
            os.makedirs(directory, exist_ok=True)
