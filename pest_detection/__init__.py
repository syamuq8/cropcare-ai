"""AI and OpenCV-based agricultural pest identification and IPM advisory package."""

from pest_detection.detector import (
    AGRICULTURAL_PEST_CATALOG,
    detect_pests_in_image,
    get_pest_catalog_list,
    lookup_pest_profile,
)

__all__ = [
    "AGRICULTURAL_PEST_CATALOG",
    "detect_pests_in_image",
    "get_pest_catalog_list",
    "lookup_pest_profile",
]
