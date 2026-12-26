"""OpenCV image validation and preprocessing pipeline for plant leaf images."""

import os
import cv2
import numpy as np
from PIL import Image

from config import Config


def validate_image_file(file_path):
    """
    Validate that the uploaded file exists, has an allowed extension, is readable
    as a real image, and meets minimum spatial dimensions.
    """
    if not file_path or not os.path.isfile(file_path):
        raise ValueError("Uploaded image file does not exist.")

    ext = os.path.splitext(file_path)[1].lower().lstrip(".")
    if ext not in Config.ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file format. Only JPG, JPEG, and PNG images are accepted.")

    if os.path.getsize(file_path) == 0:
        raise ValueError("Uploaded image file is empty.")

    try:
        with Image.open(file_path) as img:
            img.verify()
    except Exception as exc:
        raise ValueError(f"Corrupted or invalid image file: {exc}")

    bgr = cv2.imread(file_path)
    if bgr is None or bgr.size == 0:
        raise ValueError("OpenCV could not decode the uploaded image.")

    height, width = bgr.shape[:2]
    if width < Config.MIN_IMAGE_WIDTH or height < Config.MIN_IMAGE_HEIGHT:
        raise ValueError(
            f"Image resolution ({width}x{height}) is too small. "
            f"Minimum required size is {Config.MIN_IMAGE_WIDTH}x{Config.MIN_IMAGE_HEIGHT} pixels."
        )
    return {"width": width, "height": height, "channels": bgr.shape[2] if bgr.ndim == 3 else 1}


def _suppress_background_for_display(bgr_image):
    """
    Create a mildly background-suppressed display image using border color estimation
    and vegetation/non-background masking so leaf structure stands out clearly.
    """
    h, w = bgr_image.shape[:2]
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    border_pixels = np.concatenate([
        hsv[0:max(4, h // 20), :].reshape(-1, 3),
        hsv[h - max(4, h // 20):h, :].reshape(-1, 3),
        hsv[:, 0:max(4, w // 20)].reshape(-1, 3),
        hsv[:, w - max(4, w // 20):w].reshape(-1, 3),
    ], axis=0)
    median_s = float(np.median(border_pixels[:, 1]))
    median_v = float(np.median(border_pixels[:, 2]))

    # Return mild shadow/background clean summary flag for metadata
    bg_type = "light" if (median_v > 175 and median_s < 50) else ("dark" if median_v < 65 else "textured")
    return bg_type


def preprocess_leaf_image(image_path, output_dir=None, base_name=None, target_size=(448, 448)):
    """
    Execute the full OpenCV preprocessing pipeline:
      1. Validate image integrity and minimum dimensions.
      2. Resize to standardized spatial dimensions (448x448 for CV analysis, 224x224 for CNN).
      3. Apply edge-preserving noise reduction (Gaussian + Bilateral filtering).
      4. Apply LAB-space CLAHE contrast enhancement without shifting plant hues.
      5. Convert BGR -> RGB and Grayscale.
      6. Produce normalized float32 tensor in [0, 1] for CNN inference.
      7. Persist enhanced RGB/BGR and grayscale images for side-by-side inspection.
    """
    meta = validate_image_file(image_path)
    bgr_original = cv2.imread(image_path)

    save_dir = output_dir or Config.PROCESSED_FOLDER
    os.makedirs(save_dir, exist_ok=True)
    stem = base_name or os.path.splitext(os.path.basename(image_path))[0]

    # Step 1: Resize with INTER_AREA for downscaling or INTER_CUBIC for upscaling
    interp = cv2.INTER_AREA if (meta["width"] >= target_size[0] and meta["height"] >= target_size[1]) else cv2.INTER_CUBIC
    bgr_resized = cv2.resize(bgr_original, target_size, interpolation=interp)

    # Step 2: Noise reduction (gentle Gaussian + edge-preserving Bilateral filter)
    bgr_gaussian = cv2.GaussianBlur(bgr_resized, (3, 3), 0)
    bgr_denoised = cv2.bilateralFilter(bgr_gaussian, d=5, sigmaColor=35, sigmaSpace=35)

    # Step 3: Contrast enhancement via CLAHE on L* channel in CIE LAB space
    lab = cv2.cvtColor(bgr_denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    lab_enhanced = cv2.merge((l_enhanced, a_chan, b_chan))
    bgr_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # Step 4: Color space conversions (RGB + Grayscale)
    rgb_enhanced = cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2RGB)
    gray_image = cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2GRAY)

    # Step 5: CNN tensor preparation (224x224 normalized float32 RGB)
    cnn_rgb = cv2.resize(cv2.cvtColor(bgr_denoised, cv2.COLOR_BGR2RGB), Config.MODEL_INPUT_SIZE, interpolation=cv2.INTER_AREA)
    normalized_array = cnn_rgb.astype(np.float32) / 255.0

    # Background analysis descriptor
    bg_type = _suppress_background_for_display(bgr_resized)

    # Save visual outputs
    preprocessed_filename = f"{stem}_preprocessed.png"
    grayscale_filename = f"{stem}_grayscale.png"
    preprocessed_path = os.path.join(save_dir, preprocessed_filename)
    grayscale_path = os.path.join(save_dir, grayscale_filename)

    cv2.imwrite(preprocessed_path, bgr_enhanced)
    cv2.imwrite(grayscale_path, gray_image)

    return {
        "original_dimensions": f"{meta['width']}x{meta['height']}",
        "processed_dimensions": f"{target_size[0]}x{target_size[1]}",
        "cnn_input_dimensions": f"{Config.MODEL_INPUT_SIZE[0]}x{Config.MODEL_INPUT_SIZE[1]}",
        "background_profile": bg_type,
        "mean_brightness": round(float(np.mean(gray_image)), 2),
        "contrast_std": round(float(np.std(gray_image)), 2),
        "bgr_denoised": bgr_denoised,
        "bgr_enhanced": bgr_enhanced,
        "rgb_enhanced": rgb_enhanced,
        "gray_image": gray_image,
        "cnn_rgb_uint8": cnn_rgb,
        "normalized_array": normalized_array,
        "preprocessed_image_path": preprocessed_path,
        "grayscale_image_path": grayscale_path,
    }
