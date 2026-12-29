"""OpenCV leaf segmentation and diseased lesion detection."""

import os
import cv2
import numpy as np

from config import Config


def _estimate_border_stats(hsv_img, lab_img):
    """Inspect image borders to infer whether background is uniform light, dark, or complex."""
    h, w = hsv_img.shape[:2]
    pad_y = max(6, h // 18)
    pad_x = max(6, w // 18)

    border_hsv = np.concatenate([
        hsv_img[:pad_y, :].reshape(-1, 3),
        hsv_img[h - pad_y:, :].reshape(-1, 3),
        hsv_img[:, :pad_x].reshape(-1, 3),
        hsv_img[:, w - pad_x:].reshape(-1, 3),
    ], axis=0)

    border_lab = np.concatenate([
        lab_img[:pad_y, :].reshape(-1, 3),
        lab_img[h - pad_y:, :].reshape(-1, 3),
        lab_img[:, :pad_x].reshape(-1, 3),
        lab_img[:, w - pad_x:].reshape(-1, 3),
    ], axis=0)

    return {
        "median_hsv": np.median(border_hsv, axis=0),
        "median_lab": np.median(border_lab, axis=0),
        "std_v": float(np.std(border_hsv[:, 2])),
        "std_s": float(np.std(border_hsv[:, 1])),
    }


def segment_leaf_region(bgr_img):
    """
    Segment the entire plant leaf (including green healthy lamina AND yellow/brown/black
    diseased lesions) from the background using multi-space color cues and morphology.
    """
    h, w = bgr_img.shape[:2]
    total_pixels = h * w
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    b_ch, g_ch, r_ch = cv2.split(bgr_img.astype(np.float32))

    # Excess Green and Excess Red indices for vegetation vs background separation
    exg = (2.0 * g_ch) - r_ch - b_ch
    exr = (1.4 * r_ch) - g_ch

    # Hue ranges for plant foliage (green, yellow-green, chlorotic yellow, necrotic brown/rust)
    green_mask = cv2.inRange(hsv, np.array([25, 22, 22]), np.array([98, 255, 255]))
    yellow_brown_mask = cv2.inRange(hsv, np.array([5, 22, 22]), np.array([34, 255, 255]))
    reddish_brown_mask = cv2.inRange(hsv, np.array([165, 25, 20]), np.array([179, 255, 255]))
    veg_cue = ((exg > 8.0) | ((exr > 5.0) & (hsv[:, :, 1] > 30))).astype(np.uint8) * 255

    plant_hue_mask = cv2.bitwise_or(green_mask, yellow_brown_mask)
    plant_hue_mask = cv2.bitwise_or(plant_hue_mask, reddish_brown_mask)
    plant_hue_mask = cv2.bitwise_or(plant_hue_mask, veg_cue)

    border = _estimate_border_stats(hsv, lab)
    med_s = float(border["median_hsv"][1])
    med_v = float(border["median_hsv"][2])

    # Background distance cue for uniform light (paper/white table) or dark (black cloth) backgrounds
    lab_dist = np.linalg.norm(lab.astype(np.float32) - border["median_lab"].astype(np.float32), axis=2)

    if med_v > 170 and med_s < 55:
        # Uniform light background (e.g. white paper/shop counter)
        non_bg = ((lab_dist > 22.0) | (hsv[:, :, 1] > 35) | (hsv[:, :, 2] < med_v - 42)).astype(np.uint8) * 255
        leaf_candidate = cv2.bitwise_or(plant_hue_mask, non_bg)
    elif med_v < 70 and border["std_v"] < 45:
        # Uniform dark background (e.g. PlantVillage black background)
        non_bg = ((lab_dist > 20.0) & (hsv[:, :, 2] > 28)).astype(np.uint8) * 255
        leaf_candidate = cv2.bitwise_or(plant_hue_mask, non_bg)
    else:
        # Natural / textured background: lean on plant color cues + central GrabCut refinement
        leaf_candidate = plant_hue_mask.copy()

    # Morphological cleanup: close internal necrotic holes, remove tiny background specks
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(leaf_candidate, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open, iterations=1)

    # Keep significant contours and fill interior holes so dead spots inside leaf stay in Total Leaf Area
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_mask = np.zeros((h, w), dtype=np.uint8)

    min_contour_area = max(150, int(total_pixels * 0.015))
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_contour_area]

    if valid_contours:
        # Keep the primary leaf and any large companion segments (>= 15% of largest contour)
        max_area = max(cv2.contourArea(c) for c in valid_contours)
        selected = [c for c in valid_contours if cv2.contourArea(c) >= max_area * 0.15]
        cv2.drawContours(leaf_mask, selected, -1, 255, thickness=cv2.FILLED)
    else:
        # Fallback: Otsu foreground or centered ellipse GrabCut when image is low contrast
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        otsu_contours, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if otsu_contours:
            largest = max(otsu_contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > total_pixels * 0.02:
                cv2.drawContours(leaf_mask, [largest], -1, 255, thickness=cv2.FILLED)
        if np.count_nonzero(leaf_mask) == 0:
            cv2.ellipse(leaf_mask, (w // 2, h // 2), (int(w * 0.35), int(h * 0.35)), 0, 0, 360, 255, -1)

    return leaf_mask


def detect_diseased_regions(bgr_img, leaf_mask):
    """
    Detect infected/symptomatic leaf pixels inside the segmented leaf mask using
    HSV and CIE LAB color thresholding plus morphological contour filtering.
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)

    h_ch, s_ch, v_ch = cv2.split(hsv)
    l_lab, a_lab, b_lab = cv2.split(lab)

    # 1. Healthy green chlorophyll-rich tissue signature
    healthy_hsv = (h_ch >= 33) & (h_ch <= 92) & (s_ch >= 26) & (v_ch >= 28)
    healthy_lab = (a_lab <= 125) & (l_lab >= 25)
    healthy_mask = (healthy_hsv & healthy_lab).astype(np.uint8) * 255

    # Exclude shaded dark-green leaf veins/creases (green a_lab < 123 & hue in green range)
    shaded_green_veins = (h_ch >= 30) & (h_ch <= 94) & (a_lab <= 123)

    # 2. Symptomatic lesion signatures inside the leaf boundary:
    # (a) Chlorosis / yellow halos / viral mottling
    yellow_lesions = (h_ch >= 15) & (h_ch < 33) & (s_ch >= 35) & (v_ch >= 42)
    # (b) Necrotic brown / rust / target spots / blight lesions
    brown_rust_lesions = (((h_ch <= 23) | (h_ch >= 164)) & (s_ch >= 22) & (v_ch >= 18)) | ((a_lab >= 128) & (l_lab < 200))
    # (c) Dark scorched necrosis / water-soaked black spots (exclude pure shaded green veins)
    dark_necrosis = (v_ch < 52) & (l_lab < 60) & (~shaded_green_veins)
    # (d) Powdery / grayish fungal centers inside leaf interior
    gray_mildew = (s_ch < 32) & (l_lab >= 125) & (a_lab >= 122)

    raw_lesions = (yellow_lesions | brown_rust_lesions | dark_necrosis | gray_mildew).astype(np.uint8) * 255

    # Exclude definitely healthy green pixels and strictly clamp inside leaf_mask
    lesion_mask = cv2.bitwise_and(raw_lesions, cv2.bitwise_not(healthy_mask))
    lesion_mask = cv2.bitwise_and(lesion_mask, leaf_mask)

    # Suppress isolated 1-2 pixel sensor flecks while preserving small septoria/rust spots
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, kernel_clean, iterations=1)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel_clean, iterations=1)
    lesion_mask = cv2.bitwise_and(lesion_mask, leaf_mask)

    # Contour filtering: reject tiny specks < 9 px^2
    contours, _ = cv2.findContours(lesion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered_lesion_mask = np.zeros_like(lesion_mask)
    lesion_contours = [c for c in contours if cv2.contourArea(c) >= 9.0]
    if lesion_contours:
        cv2.drawContours(filtered_lesion_mask, lesion_contours, -1, 255, thickness=cv2.FILLED)

    return filtered_lesion_mask, lesion_contours


def create_segmentation_visualizations(bgr_img, leaf_mask, lesion_mask, lesion_contours, output_dir=None, base_name="leaf"):
    """
    Generate and save:
      1. Segmented leaf image (background removed, leaf contour highlighted in emerald green).
      2. Highlighted diseased region image (infected regions shaded crimson + yellow/red lesion outlines).
    """
    save_dir = output_dir or Config.SEGMENTATION_FOLDER
    os.makedirs(save_dir, exist_ok=True)

    # 1. Segmented Leaf Visualization
    bg_canvas = np.full_like(bgr_img, fill_value=24)  # Deep dark-slate studio canvas
    segmented_leaf = np.where(leaf_mask[:, :, None] == 255, bgr_img, bg_canvas)
    leaf_contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(segmented_leaf, leaf_contours, -1, (72, 199, 116), 2)

    # 2. Highlighted Diseased Region Visualization
    highlighted = bgr_img.copy()
    # Dim non-leaf background slightly so leaf & lesions pop clearly
    non_leaf = leaf_mask == 0
    highlighted[non_leaf] = (highlighted[non_leaf].astype(np.float32) * 0.45).astype(np.uint8)

    # Overlay crimson red tint on infected pixels
    red_overlay = highlighted.copy()
    red_overlay[lesion_mask == 255] = (35, 35, 230)  # BGR crimson red
    cv2.addWeighted(red_overlay, 0.48, highlighted, 0.52, 0, highlighted)

    # Draw outer leaf contour (emerald) and lesion contours (amber/red)
    cv2.drawContours(highlighted, leaf_contours, -1, (80, 210, 120), 2)
    if lesion_contours:
        cv2.drawContours(highlighted, lesion_contours, -1, (0, 215, 255), 1)

    seg_path = os.path.join(save_dir, f"{base_name}_segmented_leaf.png")
    high_path = os.path.join(save_dir, f"{base_name}_highlighted_disease.png")

    cv2.imwrite(seg_path, segmented_leaf)
    cv2.imwrite(high_path, highlighted)

    return {
        "segmented_leaf_path": seg_path,
        "highlighted_disease_path": high_path,
        "leaf_contour_count": len(leaf_contours),
        "lesion_contour_count": len(lesion_contours),
    }


def profile_lesion_symptoms(bgr_img, leaf_mask, lesion_mask, lesion_contours):
    """
    Deterministically classify symptomatic pixels inside lesion_mask into measurable
    HSV/LAB visual symptom cues (chlorosis, necrotic blight, rust/canker, powdery mildew)
    so any crop species receives transparent visual morphology evidence.
    """
    total_lesion_px = int(np.count_nonzero(lesion_mask))
    total_leaf_px = max(1, int(np.count_nonzero(leaf_mask)))
    lesion_pct_of_leaf = (total_lesion_px / total_leaf_px) * 100.0

    if total_lesion_px == 0 or lesion_pct_of_leaf < 1.0:
        return {
            "chlorosis_pct": 0.0,
            "necrosis_blight_pct": 0.0,
            "rust_pustule_pct": 0.0,
            "powdery_mildew_pct": 0.0,
            "lesion_count": len(lesion_contours),
            "dominant_pattern": "Healthy / Asymptomatic Foliage",
            "inferred_disease_family": "Healthy",
        }

    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    l_lab, a_lab, _ = cv2.split(lab)
    lesion_bool = lesion_mask == 255

    chlorotic = lesion_bool & (h_ch >= 18) & (h_ch < 34) & (s_ch >= 35) & (v_ch >= 45)
    powdery = lesion_bool & (s_ch < 34) & (l_lab >= 122)
    rust = lesion_bool & ((((h_ch >= 4) & (h_ch <= 17)) | (h_ch >= 165)) & (s_ch >= 45) & (v_ch >= 35))
    necrotic = lesion_bool & (~chlorotic) & (~powdery) & (~rust)

    chlor_pct = round((int(np.count_nonzero(chlorotic)) / total_lesion_px) * 100.0, 1)
    powd_pct = round((int(np.count_nonzero(powdery)) / total_lesion_px) * 100.0, 1)
    rust_pct = round((int(np.count_nonzero(rust)) / total_lesion_px) * 100.0, 1)
    necr_pct = round(max(0.0, 100.0 - chlor_pct - powd_pct - rust_pct), 1)

    scores = {
        "Chlorosis": chlor_pct,
        "Mildew": powd_pct,
        "Rust": rust_pct,
        "Necrosis": necr_pct,
    }
    top_cue = max(scores, key=scores.get)
    if top_cue == "Mildew" and powd_pct >= 28.0:
        pattern = "Powdery / Downy Mildew Coating Pattern"
        family = "Powdery Mildew"
    elif top_cue == "Rust" and rust_pct >= 25.0:
        pattern = "Reddish-Brown Rust Pustule / Canker Pattern"
        family = "Rust / Fungal Pustules"
    elif top_cue == "Chlorosis" and chlor_pct >= 38.0:
        pattern = "Chlorotic Yellowing / Mosaic / Nutrient Stress Pattern"
        family = "Chlorosis / Viral or Micronutrient Stress"
    else:
        pattern = "Necrotic Blight / Fungal or Bacterial Spot Pattern"
        family = "Leaf Blight / Spot"

    return {
        "chlorosis_pct": chlor_pct,
        "necrosis_blight_pct": necr_pct,
        "rust_pustule_pct": rust_pct,
        "powdery_mildew_pct": powd_pct,
        "lesion_count": len(lesion_contours),
        "dominant_pattern": pattern,
        "inferred_disease_family": family,
    }
