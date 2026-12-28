"""Disease severity percentage calculation and R1-R4 classification."""

import numpy as np

from severity_detection.segmentation import (
    segment_leaf_region,
    detect_diseased_regions,
    create_segmentation_visualizations,
    profile_lesion_symptoms,
)


def classify_severity_level(severity_percentage):
    """
    Classify percentage severity into strictly bounded agricultural categories:
      R1: 0 - 25%         -> Low Severity
      R2: Above 25 - 50%  -> Moderate Severity
      R3: Above 50 - 75%  -> High Severity
      R4: Above 75%       -> Critical Severity
    """
    pct = max(0.0, min(100.0, float(severity_percentage)))
    if pct <= 25.0:
        return "R1", "Low Severity"
    if pct <= 50.0:
        return "R2", "Moderate Severity"
    if pct <= 75.0:
        return "R3", "High Severity"
    return "R4", "Critical Severity"


def analyze_disease_severity(bgr_img, output_dir=None, base_name="leaf"):
    """
    Run deterministic OpenCV segmentation and compute:
      Disease Severity (%) = (Infected Leaf Area / Total Leaf Area) * 100
    """
    leaf_mask = segment_leaf_region(bgr_img)
    lesion_mask, lesion_contours = detect_diseased_regions(bgr_img, leaf_mask)

    total_leaf_area_px = int(np.count_nonzero(leaf_mask))
    infected_leaf_area_px = int(np.count_nonzero(lesion_mask))
    healthy_leaf_area_px = max(0, total_leaf_area_px - infected_leaf_area_px)

    if total_leaf_area_px > 0:
        severity_pct = round((infected_leaf_area_px / total_leaf_area_px) * 100.0, 2)
    else:
        severity_pct = 0.0

    severity_category, severity_label = classify_severity_level(severity_pct)

    viz = create_segmentation_visualizations(
        bgr_img,
        leaf_mask,
        lesion_mask,
        lesion_contours,
        output_dir=output_dir,
        base_name=base_name,
    )
    symptom_profile = profile_lesion_symptoms(bgr_img, leaf_mask, lesion_mask, lesion_contours)

    return {
        "total_leaf_area_px": total_leaf_area_px,
        "infected_leaf_area_px": infected_leaf_area_px,
        "healthy_leaf_area_px": healthy_leaf_area_px,
        "severity_percentage": severity_pct,
        "severity_category": severity_category,
        "severity_label": severity_label,
        "lesion_count": viz["lesion_contour_count"],
        "leaf_contour_count": viz["leaf_contour_count"],
        "symptom_profile": symptom_profile,
        "segmented_leaf_path": viz["segmented_leaf_path"],
        "highlighted_disease_path": viz["highlighted_disease_path"],
        "_leaf_mask": leaf_mask,
        "_lesion_mask": lesion_mask,
        "_lesion_contours": lesion_contours,
    }
