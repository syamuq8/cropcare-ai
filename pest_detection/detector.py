"""Deterministic OpenCV + AI symptom/morphology pest detector and IPM advisory engine."""

import os
import re
import cv2
import numpy as np

from config import Config


AGRICULTURAL_PEST_CATALOG = {
    "whitefly": {
        "pest_id": "whitefly",
        "name": "Whitefly",
        "scientific_name": "Bemisia tabaci",
        "category": "Sap-Sucking Insect & Viral Vector",
        "affected_crops": ["Cotton", "Tomato", "Chilli", "Okra", "All Crops"],
        "visual_cues": ["white_specks", "chlorosis", "honeydew_sooty", "virus_curl"],
        "damage_explanation": (
            "Adults and nymphs pierce the underside of leaves to suck phloem sap, causing leaf yellowing (chlorosis), "
            "curling, downward cupping, and honeydew excretion that triggers black sooty mold. Critically, Whiteflies "
            "transmit destructive begomoviruses including Cotton Leaf Curl Virus and Tomato Yellow Leaf Curl Virus."
        ),
        "management_guidance": [
            "Install 10–12 yellow sticky traps per acre right above crop canopy height to monitor and trap adults.",
            "Spray cold-pressed Azadirachtin Neem Oil (1500–3000 PPM, 3–5 ml/L) thoroughly covering the underside of leaves in cool morning/evening hours.",
            "Avoid synthetic pyrethroids early in the season to preserve natural predators (Chrysoperla lacewings and Coccinellid ladybird beetles).",
            "Remove heavily virus-curled volunteer weeds around field bunds and halt excess Nitrogen (Urea) which creates soft sap-rich shoots.",
        ],
        "safety_precautions": "Spray early morning or late evening; avoid spraying active blossoms when honeybees are foraging.",
        "fertilizer_rationale": (
            "High Nitrogen makes foliage lush and accelerates Whitefly reproduction. Switch to Potassium (SOP/MOP), "
            "Boron, Calcium Nitrate, and Neem Cake soil application to thicken leaf cuticles and restore flower/boll vigor."
        ),
        "crop_fertilizer_map": {
            "Cotton": ["Multiplex BT Cotton Micronutrient", "Tata Solubor Boron 20%", "Sulphate of Potash (SOP)", "Neem Cake Organic Fertilizer"],
            "Tomato": ["Calcium Nitrate", "Sulphate of Potash (SOP)", "Geolife No-Virus Tomato & Chilli", "Neem Cake Organic Fertilizer"],
            "Chilli": ["Katyayani Chilli Complete Combo", "Geolife No-Virus Tomato & Chilli", "Sulphate of Potash (SOP)", "Neem Cake Organic Fertilizer"],
            "_default": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Neem Cake Organic Fertilizer"],
        },
        "target_fertilizer_keywords": ["potash", "boron", "calcium", "neem", "no-virus", "micronutrient", "cotton"],
    },
    "aphids": {
        "pest_id": "aphids",
        "name": "Aphids",
        "scientific_name": "Aphis gossypii / Myzus persicae",
        "category": "Sap-Sucking Insect Colony",
        "affected_crops": ["Cotton", "Tomato", "Chilli", "Banana", "Potato", "All Crops"],
        "visual_cues": ["dark_micro_colonies", "chlorosis", "honeydew_sooty"],
        "damage_explanation": (
            "Soft-bodied green or dark colonies cluster on young tender shoots and undersides of leaves, draining vascular sap. "
            "Feeding causes distorted curled new leaves, sticky honeydew coating, sooty mold blockage of photosynthesis, "
            "and transmission of mosaic and Bunchy Top viral pathogens."
        ),
        "management_guidance": [
            "Conserve ladybird beetles, hoverfly larvae, and parasitic wasps (Aphidius) which naturally collapse early aphid colonies.",
            "Wash colonies off localized hot-spots or apply cold-pressed Neem Oil 1500 PPM (3 ml/L) + insecticidal soap on tender leaf undersides.",
            "Remove ant trails along stems (ants farm and protect aphids for honeydew) and clear wild mustard/solanaceous weeds nearby.",
            "Avoid excess quick-release Urea top-dressing until colony populations fall below economic threshold.",
        ],
        "safety_precautions": "Wash sprayer tanks cleanly before switching between nutrient sprays and botanical insecticides.",
        "fertilizer_rationale": (
            "Excess Nitrogen stimulates tender juicy shoots that favor explosive aphid multiplication. Apply balanced Potassium, "
            "Humic/Seaweed extract recovery tonics, and Neem Cake basal nutrition."
        ),
        "crop_fertilizer_map": {
            "Cotton": ["Multiplex BT Cotton Micronutrient", "Sulphate of Potash (SOP)", "Utkarsh Huminoz-98 Humic Acid", "Neem Cake Organic Fertilizer"],
            "Banana": ["Sulphate of Potash (SOP)", "Utkarsh Zymoz Liquid Seaweed Extract", "Multiplex Sampurna Multi Micronutrient", "Neem Cake Organic Fertilizer"],
            "Tomato": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Utkarsh Zymoz Liquid Seaweed Extract", "Neem Cake Organic Fertilizer"],
            "_default": ["Sulphate of Potash (SOP)", "Utkarsh Zymoz Liquid Seaweed Extract", "Neem Cake Organic Fertilizer"],
        },
        "target_fertilizer_keywords": ["potash", "neem", "seaweed", "humic", "cotton", "micronutrient"],
    },
    "brown_planthopper": {
        "pest_id": "brown_planthopper",
        "name": "Brown Planthopper (BPH)",
        "scientific_name": "Nilaparvata lugens",
        "category": "Sap-Sucking Rice Pest",
        "affected_crops": ["Paddy/Rice"],
        "visual_cues": ["dark_micro_colonies", "chlorosis", "honeydew_sooty"],
        "damage_explanation": (
            "Adults and nymphs aggregate at the base of rice tillers near the waterline, sucking massive phloem sap. "
            "Leaves turn yellow-orange and dry up suddenly into circular dead patches known as 'hopperburn', while also "
            "transmitting Rice Ragged Stunt and Grassy Stunt viruses."
        ),
        "management_guidance": [
            "Drain standing paddy water periodically for 3–4 days ('alternate wetting and drying') to break micro-humidity at stem bases.",
            "Form 30 cm alleyway paths every 2 meters across lush transplanted fields to improve aeration and sunlight penetration.",
            "Immediately STOP Urea application and protect spiders and mirid bugs (Cyrtorhinus lividipennis) by avoiding early broad-spectrum sprays.",
            "At threshold (>10 hoppers/hill), spray Neem Oil 3000 PPM or consult ICAR-IIRR / KVK specialist for targeted IPM insecticide.",
        ],
        "safety_precautions": "Direct nozzles toward lower tiller stems where BPH hides rather than broadcasting over upper leaf tips.",
        "fertilizer_rationale": (
            "Excess Urea causes dense canopy shade that triggers BPH outbreaks. Silicon + Orthosilicic Acid and Potash (MOP) "
            "significantly thicken rice stem epidermis to deter stylet probing."
        ),
        "crop_fertilizer_map": {
            "Paddy/Rice": ["Utkarsh Silfert Silicon+Potash", "Utkarsh OSA-2 Orthosilicic Acid", "Muriate of Potash (MOP)", "Neem Cake Organic Fertilizer"],
            "_default": ["Utkarsh Silfert Silicon+Potash", "Muriate of Potash (MOP)", "Neem Cake Organic Fertilizer"],
        },
        "target_fertilizer_keywords": ["silicon", "silfert", "orthosilicic", "osa-2", "potash", "paddy", "neem"],
    },
    "rice_stem_borer": {
        "pest_id": "rice_stem_borer",
        "name": "Yellow Stem Borer",
        "scientific_name": "Scirpophaga incertulas",
        "category": "Boring Larval Pest",
        "affected_crops": ["Paddy/Rice"],
        "visual_cues": ["chewed_holes", "chlorosis", "necrosis"],
        "damage_explanation": (
            "Hatched caterpillars bore directly into rice leaf sheaths and inner stems, severing vascular transport. "
            "During tillering this kills the central shoot ('Dead Heart'), and during panicle emergence it turns developing "
            "heads sterile and empty-white ('White Earhead'), slashing grain yield."
        ),
        "management_guidance": [
            "Clip seedling leaf tips before transplanting (removes egg masses) and install 5 pheromone traps/acre to monitor male moths.",
            "Release Trichogramma japonicum egg cards (50,000 eggs/ha) weekly when moth catches cross threshold.",
            "Apply Neem Cake into paddy soil puddling and avoid excessive split Urea doses during late vegetative stages.",
            "Destroy stubbles by flooding/ploughing immediately after harvest to eliminate diapausing larvae.",
        ],
        "safety_precautions": "Follow local agriculture extension Economic Threshold Level (ETL: 1 egg mass or >5% dead hearts per sqm) before chemical treatment.",
        "fertilizer_rationale": (
            "Silicon and Orthosilicic Acid fortify silica bodies in rice stems, physically wearing down borer mandibles "
            "and lowering larval entry, paired with Neem Cake and Zinc Sulphate recovery support."
        ),
        "crop_fertilizer_map": {
            "Paddy/Rice": ["Utkarsh OSA-2 Orthosilicic Acid", "Utkarsh Silfert Silicon+Potash", "Katyayani Paddy 1st Spray Combo", "Zinc Sulphate Monohydrate (33% Zn)"],
            "_default": ["Utkarsh Silfert Silicon+Potash", "Neem Cake Organic Fertilizer"],
        },
        "target_fertilizer_keywords": ["silicon", "silfert", "osa-2", "orthosilicic", "paddy", "zinc", "neem"],
    },
    "fall_armyworm": {
        "pest_id": "fall_armyworm",
        "name": "Fall Armyworm",
        "scientific_name": "Spodoptera frugiperda",
        "category": "Chewing Caterpillar Pest",
        "affected_crops": ["Maize", "Paddy/Rice", "Sorghum", "Sugarcane", "All Crops"],
        "visual_cues": ["chewed_holes", "edge_bites", "frass_necrosis"],
        "damage_explanation": (
            "Young larvae scrape leaf epidermis leaving translucent papery 'windowpanes', and older caterpillars chew "
            "large ragged shot-holes symmetrically across unfurling maize/cereal whorls packed with sawdust-like frass, "
            "severely stunting growth and damaging ears/cobs."
        ),
        "management_guidance": [
            "Scout young whorls twice weekly; deploy 4–5 Spodoptera pheromone traps per acre for early moth detection.",
            "For early instar 'windowpane' stage, apply Azadirachtin 1500 PPM Neem Oil (5 ml/L) directly into central whorl funnels.",
            "Spot-apply dry sand + lime or entomopathogenic Metarhizium / Beauveria bassiana inside infested whorls cleanly.",
            "Consult local KVK entomologist when >10% whorls show fresh active feeding before applying label-verified larvicide.",
        ],
        "safety_precautions": "Wear protective mask, long sleeves, and gloves when treating tall whorls; observe pre-harvest intervals strictly.",
        "fertilizer_rationale": (
            "Silica and Zinc recovery sprays rebuild photosynthetic lamina quickly after whorl defoliation while strengthening outer leaf fibers."
        ),
        "crop_fertilizer_map": {
            "Maize": ["Katyayani Maize First Spray Combo", "Utkarsh ZinGap 12% EDTA Zinc", "Utkarsh Silfert Silicon+Potash", "Neem Cake Organic Fertilizer"],
            "Paddy/Rice": ["Utkarsh Silfert Silicon+Potash", "Zinc Sulphate Monohydrate (33% Zn)", "Katyayani Paddy 1st Spray Combo"],
            "_default": ["Utkarsh Silfert Silicon+Potash", "Utkarsh Stress Free Biostimulant", "Neem Cake Organic Fertilizer"],
        },
        "target_fertilizer_keywords": ["maize", "zinc", "silicon", "silfert", "neem", "potash"],
    },
    "cotton_bollworm": {
        "pest_id": "cotton_bollworm",
        "name": "Cotton Bollworm / Fruit Borer",
        "scientific_name": "Helicoverpa armigera / Pectinophora gossypiella",
        "category": "Chewing & Boring Larva",
        "affected_crops": ["Cotton", "Tomato", "Chilli", "All Crops"],
        "visual_cues": ["chewed_holes", "edge_bites", "necrosis"],
        "damage_explanation": (
            "Larvae feed on young foliage initially before boring circular holes into squares, flower buds, green cotton bolls, "
            "or tomato/chilli fruits. Feeding triggers flared/shed squares, stained lint (pink bollworm), secondary boll rot, "
            "and direct loss of harvestable produce."
        ),
        "management_guidance": [
            "Install 5–8 species-specific pheromone traps/acre during squaring and flowering to detect adult moth peaks.",
            "Spray Neem Seed Kernel Extract (NSKE 5%) or Cold-Pressed Neem Oil 1500 PPM as an oviposition deterrent to stop egg-laying.",
            "Hand-collect and destroy rosetted flowers and flared squares cleanly outside the field to break lifecycle buildup.",
            "Conserve Trichogramma predators and seek KVK approval before any curative spray after crossing ETL (>5% damaged bolls).",
        ],
        "safety_precautions": "Do not apply unlabelled cocktail mixes; strictly follow boll-stage resistance rotation rules.",
        "fertilizer_rationale": (
            "Prevent square/boll shedding caused by insect feeding stress by supplying Boron (20% Solubor), BT Cotton Micronutrients, "
            "Humic Acid, and Neem Cake basal soil conditioning."
        ),
        "crop_fertilizer_map": {
            "Cotton": ["Multiplex BT Cotton Micronutrient", "Tata Solubor Boron 20%", "Utkarsh Huminoz-98 Humic Acid", "Neem Cake Organic Fertilizer"],
            "Tomato": ["Calcium Nitrate", "Sulphate of Potash (SOP)", "Katyayani NPK 13-40-13 Vegetable", "Neem Cake Organic Fertilizer"],
            "Chilli": ["Katyayani Chilli Post-Picking Combo", "Tata Solubor Boron 20%", "Sulphate of Potash (SOP)"],
            "_default": ["Tata Solubor Boron 20%", "Utkarsh Stress Free Biostimulant", "Neem Cake Organic Fertilizer"],
        },
        "target_fertilizer_keywords": ["cotton", "boron", "micronutrient", "calcium", "humic", "neem"],
    },
    "thrips": {
        "pest_id": "thrips",
        "name": "Thrips",
        "scientific_name": "Thrips tabaci / Scirtothrips dorsalis",
        "category": "Rasping-Sucking Pest",
        "affected_crops": ["Cotton", "Chilli", "Onion", "Tomato", "All Crops"],
        "visual_cues": ["stippling", "white_specks", "virus_curl"],
        "damage_explanation": (
            "Minute slender insects rasp epidermal cells with asymmetrical mouthparts and suck exuding sap. Damaged leaves "
            "show silvery-bronzed streaking and characteristic upward boat-like edge curling ('Upward Leaf Curl'), choking vegetative vigor "
            "and vectoring Tospo/Bud Necrosis viruses."
        ),
        "management_guidance": [
            "Deploy 10 blue sticky traps per acre specifically calibrated to attract thrips adults.",
            "Maintain uniform soil moisture (dry water-stressed crops suffer severe thrips flare-ups) and prune heavily bronzed lower leaves.",
            "Apply Neem Oil 3000 PPM (2–3 ml/L) combined with wettable micronutrient carrier during cool evening hours.",
            "Consult local KVK center for label-approved bio-rational spinosad/botanical rotation if upward leaf curling crosses 10% hills.",
        ],
        "safety_precautions": "Avoid mixing alkaline soap sprays with metal chelate fertilizers in the same spray tank.",
        "fertilizer_rationale": (
            "Pair moisture stabilization with Potassium, Boron, and Amino/Seaweed biostimulants so rasped leaves recover green chlorophyll quickly."
        ),
        "crop_fertilizer_map": {
            "Cotton": ["Multiplex BT Cotton Micronutrient", "Sulphate of Potash (SOP)", "Utkarsh Huminoz-98 Humic Acid"],
            "Chilli": ["Katyayani Chilli Complete Combo", "Geolife No-Virus Tomato & Chilli", "Tata Solubor Boron 20%"],
            "Tomato": ["Geolife No-Virus Tomato & Chilli", "Calcium Nitrate", "Sulphate of Potash (SOP)"],
            "_default": ["Sulphate of Potash (SOP)", "Utkarsh Zymoz Liquid Seaweed Extract", "Neem Cake Organic Fertilizer"],
        },
        "target_fertilizer_keywords": ["potash", "boron", "chilli", "cotton", "no-virus", "seaweed"],
    },
    "spider_mite": {
        "pest_id": "spider_mite",
        "name": "Two-Spotted Spider Mite",
        "scientific_name": "Tetranychus urticae",
        "category": "Acari / Mite Pest",
        "affected_crops": ["Tomato", "Cotton", "Banana", "Chilli", "All Crops"],
        "visual_cues": ["stippling", "white_specks", "chlorosis"],
        "damage_explanation": (
            "Microscopic mites puncture leaf parenchyma from underneath, creating dense yellow-to-white stippling spots across upper leaves, "
            "rusty bronzing, fine silk webbing, and premature leaf drop in hot dry dusty weather."
        ),
        "management_guidance": [
            "Irrigate adequately and wash dust off road-border rows (dust suppresses predatory mites and fuels outbreaks).",
            "Spray Cold-Pressed Neem Oil (1500/3000 PPM) or wettable Sulphur suspension covering underside leaf webs thoroughly.",
            "Discontinue broad-spectrum pyrethroids immediately as they eliminate beneficial Amblyseius predatory mites.",
        ],
        "safety_precautions": "Do not apply oil sprays when ambient temperatures exceed 35 C to prevent phytotoxic leaf scorch.",
        "fertilizer_rationale": (
            "Mites prefer stressed, dry leaves. Sulphate of Potash (supplies 17.5% Sulphur + Potash) and liquid seaweed/micronutrient sprays "
            "mitigate mite pressure while restoring chlorophyll."
        ),
        "crop_fertilizer_map": {
            "Tomato": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Utkarsh Zymoz Liquid Seaweed Extract"],
            "Cotton": ["Multiplex BT Cotton Micronutrient", "Sulphate of Potash (SOP)", "Utkarsh Huminoz-98 Humic Acid"],
            "Banana": ["Sulphate of Potash (SOP)", "Utkarsh OSA-2 Orthosilicic Acid", "Multiplex Sampurna Multi Micronutrient"],
            "_default": ["Sulphate of Potash (SOP)", "Utkarsh Zymoz Liquid Seaweed Extract"],
        },
        "target_fertilizer_keywords": ["sulphate", "potash", "seaweed", "cotton", "micronutrient", "neem"],
    },
    "leaf_miner": {
        "pest_id": "leaf_miner",
        "name": "Serpentine Leaf Miner",
        "scientific_name": "Liriomyza trifolii",
        "category": "Leaf-Mining Maggot Pest",
        "affected_crops": ["Tomato", "Potato", "Chilli", "Cucumber", "All Crops"],
        "visual_cues": ["serpentine_tunnels", "white_specks", "necrosis"],
        "damage_explanation": (
            "Tiny fly larvae tunnel between upper and lower leaf epidermis feeding on green mesophyll tissue, etching characteristic "
            "winding silvery-white serpentine galleries. Heavy mining reduces photosynthetic area dramatically, scorches leaves, "
            "and invites Alternaria and bacterial secondary rot."
        ),
        "management_guidance": [
            "Pinch and destroy lower mined cotyledon/early leaves cleanly before maggots drop into soil to pupate.",
            "Hang yellow sticky cards across seedling beds and vegetable rows to trap egg-laying adult flies.",
            "Spray Azadirachtin Neem Oil 1500 PPM (3–5 ml/L) which acts systemically across leaf epidermis against feeding maggots.",
        ],
        "safety_precautions": "Avoid indiscriminate systemic insecticides that kill Diglyphus wasp parasitoids attacking miners inside tunnels.",
        "fertilizer_rationale": (
            "Incorporate Neem Cake around root zones to disrupt soil pupation while feeding Calcium Nitrate and 13-40-13 / SOP "
            "to repair mined foliage without soft nitrogen excess."
        ),
        "crop_fertilizer_map": {
            "Tomato": ["Katyayani NPK 13-40-13 Vegetable", "Calcium Nitrate", "Neem Cake Organic Fertilizer"],
            "Chilli": ["Katyayani Chilli Complete Combo", "Calcium Nitrate", "Neem Cake Organic Fertilizer"],
            "_default": ["Calcium Nitrate", "Katyayani NPK 13-40-13 Vegetable", "Neem Cake Organic Fertilizer"],
        },
        "target_fertilizer_keywords": ["neem", "cake", "calcium", "vegetable", "potash"],
    },
}


def get_pest_catalog_list():
    """Return sorted list of supported agricultural pest profiles for forms and admin/help views."""
    return sorted(AGRICULTURAL_PEST_CATALOG.values(), key=lambda p: p["name"])


def lookup_pest_profile(pest_name_or_id):
    """Find best matching Pest Profile by id, common name, or scientific alias."""
    raw = (pest_name_or_id or "").strip().lower()
    if not raw:
        return None
    if raw in AGRICULTURAL_PEST_CATALOG:
        return AGRICULTURAL_PEST_CATALOG[raw]
    for p in AGRICULTURAL_PEST_CATALOG.values():
        if raw in p["name"].lower() or raw in p["scientific_name"].lower() or p["pest_id"] in raw:
            return p
    # Keyword matching for free-text observations
    alias_tokens = [
        ("whitefl", "whitefly"),
        ("aphid", "aphids"),
        ("hopper", "brown_planthopper"),
        ("bph", "brown_planthopper"),
        ("borer", "rice_stem_borer"),
        ("stem borer", "rice_stem_borer"),
        ("armyworm", "fall_armyworm"),
        ("caterpillar", "fall_armyworm"),
        ("bollworm", "cotton_bollworm"),
        ("helicoverpa", "cotton_bollworm"),
        ("fruit borer", "cotton_bollworm"),
        ("thrip", "thrips"),
        ("mite", "spider_mite"),
        ("miner", "leaf_miner"),
        ("serpentine", "leaf_miner"),
    ]
    for tok, pid in alias_tokens:
        if tok in raw:
            return AGRICULTURAL_PEST_CATALOG[pid]
    return None


def _is_pest_relevant_to_crop(pest_profile, crop_name):
    """Ensure crop-specific pests (like Paddy BPH vs Cotton Bollworm) isolate accurately by crop."""
    c_low = (crop_name or "").lower().strip()
    affected = [a.lower() for a in pest_profile.get("affected_crops", [])]
    if any(c_low == a or c_low in a or a in c_low for a in affected):
        return True
    if "paddy" in c_low or "rice" in c_low:
        return any("paddy" in a or "rice" in a or "all crops" in a for a in affected)
    return "all crops" in affected


def _measure_opencv_pest_cues(bgr_img, leaf_mask, lesion_mask):
    """
    Deterministically measure entomological & pest-damage features inside leaf boundary:
      - Chewed interior shot-holes (gaps enclosed within filled foliage or bitten leaf margin)
      - Pinpoint dark sap-sucking colonies (aphid / BPH / mite clusters 6-140 px^2)
      - High-brightness oval whitefly/scale specks (V > 180, S < 45, 6-160 px^2)
      - Serpentine mining trails (thin high-aspect-ratio pale galleries)
      - Silvery bronzed stippling percentage (thrips / mite rasping)
    Returns numeric metrics + overlay visualization contours.
    """
    h, w = bgr_img.shape[:2]
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    l_lab, _a_lab, _b_lab = cv2.split(lab)

    total_leaf_px = max(1, int(np.count_nonzero(leaf_mask)))
    leaf_bool = leaf_mask == 255

    # Estimate image border background color for interior chewed shot-hole verification
    pad = max(6, min(h, w) // 18)
    border_lab = np.concatenate([
        lab[:pad, :].reshape(-1, 3),
        lab[h - pad:, :].reshape(-1, 3),
        lab[:, :pad].reshape(-1, 3),
        lab[:, w - pad:].reshape(-1, 3),
    ], axis=0)
    median_bg_lab = np.median(border_lab, axis=0).astype(np.float32)
    bg_dist = np.linalg.norm(lab.astype(np.float32) - median_bg_lab, axis=2)

    # 1. Chewed shot-holes: enclosed pockets inside leaf_mask matching background or deep void
    green_like = (h_ch >= 25) & (h_ch <= 98) & (s_ch >= 24)
    hole_candidates = (leaf_bool & (~green_like) & ((bg_dist < 24.0) | ((v_ch > 210) & (s_ch < 35)))).astype(np.uint8) * 255
    hole_contours_raw, _ = cv2.findContours(hole_candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shot_hole_contours = [c for c in hole_contours_raw if 35.0 <= cv2.contourArea(c) <= total_leaf_px * 0.28]

    # Check outer leaf contour jaggedness / margin feeding notch indicator
    outer_cnts, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge_bite_score = 0.0
    if outer_cnts:
        main_leaf = max(outer_cnts, key=cv2.contourArea)
        area_main = float(cv2.contourArea(main_leaf))
        hull = cv2.convexHull(main_leaf)
        hull_area = max(1.0, float(cv2.contourArea(hull)))
        solidity = area_main / hull_area
        if solidity < 0.86:
            edge_bite_score = round((0.88 - solidity) * 100.0, 1)

    # 2. Micro sap-sucking colonies (dark aphids / planthopper nymphs / mites)
    dark_blobs = (leaf_bool & (v_ch < 65) & (l_lab < 72)).astype(np.uint8) * 255
    dark_cnts_raw, _ = cv2.findContours(dark_blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    micro_colony_contours = [c for c in dark_cnts_raw if 6.0 <= cv2.contourArea(c) <= 150.0]

    # 3. Whitefly / mealy white specks on foliage
    white_specks = (leaf_bool & (v_ch > 182) & (s_ch < 44) & (l_lab > 175)).astype(np.uint8) * 255
    white_cnts_raw, _ = cv2.findContours(white_specks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    white_speck_contours = [c for c in white_cnts_raw if 6.0 <= cv2.contourArea(c) <= 165.0]

    # 4. Serpentine Leaf Miner tunnels (elongated pale winding contours inside green lamina)
    pale_trails = (leaf_bool & (~green_like) & (l_lab >= 128) & (s_ch <= 55)).astype(np.uint8) * 255
    trail_cnts_raw, _ = cv2.findContours(pale_trails, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mining_trail_contours = []
    for c in trail_cnts_raw:
        area = cv2.contourArea(c)
        if area < 45.0:
            continue
        _x, _y, bw, bh = cv2.boundingRect(c)
        aspect = max(bw, bh) / max(1, min(bw, bh))
        perim = cv2.arcLength(c, True)
        thinness = (perim * perim) / max(1.0, 4.0 * np.pi * area)
        if aspect >= 2.8 or thinness >= 4.2:
            mining_trail_contours.append(c)

    # 5. Silvery rasping / stippling pixels (thrips & spider mites)
    stipple_mask = leaf_bool & (s_ch < 48) & (v_ch >= 115) & (v_ch <= 212) & (~green_like)
    stippling_pct = round((int(np.count_nonzero(stipple_mask)) / total_leaf_px) * 100.0, 2)

    shot_hole_area_px = sum(int(cv2.contourArea(c)) for c in shot_hole_contours)
    damage_area_px = int(np.count_nonzero(lesion_mask)) + shot_hole_area_px
    damage_pct = round(min(100.0, (damage_area_px / total_leaf_px) * 100.0), 2)

    return {
        "shot_hole_count": len(shot_hole_contours),
        "shot_hole_area_px": shot_hole_area_px,
        "edge_bite_score": edge_bite_score,
        "micro_colony_count": len(micro_colony_contours),
        "white_speck_count": len(white_speck_contours),
        "mining_trail_count": len(mining_trail_contours),
        "stippling_pct": stippling_pct,
        "combined_damage_pct": damage_pct,
        "_contours": {
            "holes": shot_hole_contours,
            "colonies": micro_colony_contours,
            "white": white_speck_contours,
            "tunnels": mining_trail_contours,
        },
    }


def _create_pest_overlay(bgr_img, metrics_with_contours, pest_detected, output_dir, base_name):
    """Draw clean color-coded bounding boxes around OpenCV-detected pest & feeding signatures."""
    save_dir = output_dir or Config.SEGMENTATION_FOLDER
    os.makedirs(save_dir, exist_ok=True)
    canvas = bgr_img.copy()
    cnt_map = metrics_with_contours.get("_contours", {})

    # Color coding: Shot-holes (Amber), Micro Colonies (Magenta), White specks (Cyan), Tunnels (Lime-Cyan)
    styles = [
        ("holes", (0, 165, 255), "Hole"),
        ("colonies", (220, 40, 220), "Colony"),
        ("white", (255, 210, 0), "Speck"),
        ("tunnels", (255, 255, 80), "Tunnel"),
    ]
    drawn = 0
    for key, bgr_color, tag in styles:
        cnts = sorted(cnt_map.get(key, []), key=cv2.contourArea, reverse=True)[:12]
        for idx, c in enumerate(cnts):
            x, y, bw, bh = cv2.boundingRect(c)
            cv2.rectangle(canvas, (max(0, x - 3), max(0, y - 3)), (x + bw + 3, y + bh + 3), bgr_color, 2)
            if idx < 3 and drawn < 12:
                cv2.putText(
                    canvas,
                    tag,
                    (max(2, x), max(12, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    bgr_color,
                    1,
                    cv2.LINE_AA,
                )
            drawn += 1

    if not pest_detected or drawn == 0:
        cv2.putText(
            canvas,
            "OpenCV Pest Inspection: Scouting Telemetry Overlay",
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 180, 70),
            1,
            cv2.LINE_AA,
        )

    out_path = os.path.join(save_dir, f"{base_name}_pest_overlay.png")
    cv2.imwrite(out_path, canvas)
    return out_path


def _select_crop_fertilizers_for_pest(pest_profile, crop_name):
    """Return strict crop-isolated fertilizer names suited for recovery from the given pest."""
    cmap = pest_profile.get("crop_fertilizer_map", {})
    low = (crop_name or "").lower()
    if crop_name in cmap:
        return list(cmap[crop_name])
    if any(k in low for k in ("paddy", "rice", "dhan")):
        if "Paddy/Rice" in cmap:
            return list(cmap["Paddy/Rice"])
    if "cotton" in low or "kapas" in low:
        if "Cotton" in cmap:
            return list(cmap["Cotton"])
    for key in cmap:
        if key != "_default" and key.lower() in low:
            return list(cmap[key])
    return list(cmap.get("_default", ["Sulphate of Potash (SOP)", "Neem Cake Organic Fertilizer"]))


def detect_pests_in_image(
    bgr_img,
    leaf_mask,
    lesion_mask,
    lesion_contours,
    symptom_profile,
    selected_crop,
    predicted_disease=None,
    manual_pest_observation=None,
    custom_pest_observation=None,
    scan_mode="combined",
    output_dir=None,
    base_name="leaf",
):
    """
    Identify agricultural pests from uploaded crop/leaf images using deterministic OpenCV
    entomological morphology + disease-vector correlation + optional observation input.
    Returns pest identity, damage explanation, IPM guidance, pest overlay image path, and recovery fertilizers.
    """
    cv_metrics = _measure_opencv_pest_cues(bgr_img, leaf_mask, lesion_mask)
    clean_metrics = {k: v for k, v in cv_metrics.items() if k != "_contours"}

    observed_text = (custom_pest_observation or manual_pest_observation or "").strip()
    disease_low = (predicted_disease or "").lower()
    sp = symptom_profile or {}

    scored_candidates = []
    for profile in AGRICULTURAL_PEST_CATALOG.values():
        if not _is_pest_relevant_to_crop(profile, selected_crop):
            continue

        score = 0
        evidence = []
        cues = set(profile.get("visual_cues", []))

        # Explicit observation or vector-disease link
        if observed_text:
            obs_profile = lookup_pest_profile(observed_text)
            if obs_profile and obs_profile["pest_id"] == profile["pest_id"]:
                score += 68
                evidence.append(f"Field/User observation matched {profile['name']}")
            elif profile["name"].lower() in observed_text.lower():
                score += 68
                evidence.append(f"Direct pest match: {observed_text}")

        if ("spider mite" in disease_low or "mite" in disease_low) and profile["pest_id"] == "spider_mite":
            score += 60
            evidence.append("CNN / disease diagnosis identified Spider Mite infestation")
        if ("yellow leaf curl" in disease_low or "whitefly" in disease_low) and profile["pest_id"] == "whitefly":
            score += 48
            evidence.append("Begomovirus / Curl vector correlated with Whitefly activity")
        if "tungro" in disease_low and profile["pest_id"] == "brown_planthopper":
            score += 38
            evidence.append("Rice hopper vector symptom correlated with Paddy foliage")

        # Deterministic OpenCV visual cues
        if "chewed_holes" in cues and cv_metrics["shot_hole_count"] >= 1:
            pts = min(36, cv_metrics["shot_hole_count"] * 12)
            score += pts
            evidence.append(f"OpenCV detected {cv_metrics['shot_hole_count']} interior chewed shot-hole(s)")

        if "edge_bites" in cues and cv_metrics["edge_bite_score"] >= 4.0:
            score += min(24, int(cv_metrics["edge_bite_score"] * 1.5))
            evidence.append(f"Irregular defoliated margin concavity score: {cv_metrics['edge_bite_score']}%")

        if "serpentine_tunnels" in cues and cv_metrics["mining_trail_count"] >= 1:
            score += min(42, cv_metrics["mining_trail_count"] * 18)
            evidence.append(f"OpenCV isolated {cv_metrics['mining_trail_count']} serpentine pale feeding gallery/tunnel(s)")

        if "white_specks" in cues and cv_metrics["white_speck_count"] >= 4:
            score += min(34, cv_metrics["white_speck_count"] * 3)
            evidence.append(f"Detected {cv_metrics['white_speck_count']} pale pinpoint scale/whitefly speck(s)")

        if "dark_micro_colonies" in cues and cv_metrics["micro_colony_count"] >= 4:
            score += min(34, cv_metrics["micro_colony_count"] * 3)
            evidence.append(f"Detected {cv_metrics['micro_colony_count']} tiny sap-sucking colony cluster(s)")

        if "stippling" in cues and cv_metrics["stippling_pct"] >= 2.0:
            score += min(30, int(cv_metrics["stippling_pct"] * 4))
            evidence.append(f"Chlorotic/silvery rasping stippling covers {cv_metrics['stippling_pct']}% of leaf")

        if "chlorosis" in cues and float(sp.get("chlorosis_pct") or 0.0) >= 12.0:
            score += 12
            evidence.append(f"Sap-drainage chlorosis measured at {sp.get('chlorosis_pct')}%")

        if "honeydew_sooty" in cues and float(sp.get("necrosis_blight_pct") or 0.0) >= 18.0 and cv_metrics["micro_colony_count"] >= 2:
            score += 10
            evidence.append("Dark sooty-blotch & sap stress indicators present")

        # Crop priority tie-breaker for dedicated pest scans
        crop_low = (selected_crop or "").lower()
        if any(crop_low == a.lower() for a in profile["affected_crops"]):
            score += 8

        confidence_pct = round(min(96.0, max(18.0, 28.0 + score * 0.72)), 1)
        crop_ferts = _select_crop_fertilizers_for_pest(profile, selected_crop)

        scored_candidates.append(
            {
                "pest_id": profile["pest_id"],
                "name": profile["name"],
                "scientific_name": profile["scientific_name"],
                "category": profile["category"],
                "score": score,
                "confidence": confidence_pct,
                "evidence": evidence or [f"Primary candidate pest monitored on {selected_crop} crops"],
                "damage_explanation": profile["damage_explanation"],
                "management_guidance": profile["management_guidance"],
                "safety_precautions": profile["safety_precautions"],
                "fertilizer_rationale": profile["fertilizer_rationale"],
                "recommended_fertilizers": crop_ferts,
                "target_fertilizer_keywords": profile["target_fertilizer_keywords"],
            }
        )

    scored_candidates.sort(key=lambda x: (-x["score"], -x["confidence"], x["name"]))

    # Custom uncatalogued pest fallback if user typed a brand-new pest name
    if observed_text and not lookup_pest_profile(observed_text):
        custom_entry = {
            "pest_id": re.sub(r"[^a-z0-9]+", "_", observed_text.lower()).strip("_") or "custom_pest",
            "name": observed_text,
            "scientific_name": f"{selected_crop} Field Pest Observation",
            "category": "Field-Reported Agricultural Pest",
            "score": 90,
            "confidence": 88.0,
            "evidence": [
                f"Field observation input: {observed_text}",
                f"OpenCV surface metrics: {cv_metrics['shot_hole_count']} holes, {cv_metrics['micro_colony_count']} micro-colonies, {cv_metrics['stippling_pct']}% stippling",
            ],
            "damage_explanation": (
                f"{observed_text} damages {selected_crop} foliage and reproductive structures by chewing leaf lamina or extracting "
                "vascular sap, reducing photosynthesis, stunting growth, and inviting secondary fungal/bacterial entry through wounds."
            ),
            "management_guidance": [
                f"Scout adjacent {selected_crop} rows carefully and deploy yellow/blue sticky cards or pheromone traps matched to pest biology.",
                "Spray cold-pressed Azadirachtin Neem Oil (1500 PPM, 3–5 ml/L) covering both upper and lower leaf surfaces during cool morning hours.",
                "Remove and safely destroy heavily infested shoots/leaves away from healthy rows and pause excess Urea nitrogen.",
                f"Consult your Krishi Vigyan Kendra (KVK) entomologist with this report if {observed_text} population exceeds local ETL.",
            ],
            "safety_precautions": "Wear protective gloves and mask; avoid spraying open blossoms to protect bees and beneficial predators.",
            "fertilizer_rationale": (
                f"Strengthen {selected_crop} cell walls against {observed_text} damage using Potassium (SOP/MOP), Neem Cake soil conditioning, "
                "and crop-specific micronutrient recovery support rather than excess nitrogen."
            ),
            "recommended_fertilizers": _select_crop_fertilizers_for_pest(AGRICULTURAL_PEST_CATALOG["aphids"], selected_crop),
            "target_fertilizer_keywords": ["potash", "neem", "seaweed", "silicon", "micronutrient"],
        }
        scored_candidates.insert(0, custom_entry)

    # Determine whether active pest activity or pest-mode scan was triggered
    has_cv_pest_evidence = (
        cv_metrics["shot_hole_count"] >= 1
        or cv_metrics["mining_trail_count"] >= 1
        or cv_metrics["micro_colony_count"] >= 4
        or cv_metrics["white_speck_count"] >= 4
        or cv_metrics["stippling_pct"] >= 2.0
        or cv_metrics["edge_bite_score"] >= 5.0
        or bool(observed_text)
        or "mite" in disease_low
        or "curl" in disease_low
        or "tungro" in disease_low
    )
    pest_detected = bool(scored_candidates) and (scan_mode == "pest" or has_cv_pest_evidence)

    top_pests = scored_candidates[:2] if pest_detected else []
    primary = top_pests[0] if top_pests else (scored_candidates[0] if scored_candidates else None)

    # Risk level based on OpenCV damage percentage and colony density
    dmg = cv_metrics["combined_damage_pct"]
    if not pest_detected:
        risk_level = "None / Low Scouting Risk"
    elif dmg > 50.0 or cv_metrics["shot_hole_count"] >= 4 or cv_metrics["micro_colony_count"] >= 15:
        risk_level = "High Infestation Risk"
    elif dmg > 20.0 or cv_metrics["shot_hole_count"] >= 2 or cv_metrics["micro_colony_count"] >= 8:
        risk_level = "Moderate Infestation Risk"
    else:
        risk_level = "Early / Low Pest Activity"

    overlay_path = _create_pest_overlay(
        bgr_img,
        cv_metrics,
        pest_detected=pest_detected,
        output_dir=output_dir,
        base_name=base_name,
    )

    if pest_detected and primary:
        summary_label = f"{primary['name']} ({primary['scientific_name']})"
        damage_summary = primary["damage_explanation"]
        management_steps = primary["management_guidance"]
        fert_rationale = primary["fertilizer_rationale"]
        recommended_ferts = primary["recommended_fertilizers"]
        safety_note = primary["safety_precautions"]
    else:
        summary_label = "No Active Pest Infestation Detected"
        damage_summary = (
            f"OpenCV inspection found no pronounced chewing holes, mining galleries, or insect colonies on this {selected_crop} leaf. "
            "Maintain preventive scouting for early pests."
        )
        management_steps = (
            primary["management_guidance"]
            if primary
            else ["Continue weekly leaf-underside scouting and place yellow/blue sticky traps per acre."]
        )
        fert_rationale = (
            primary["fertilizer_rationale"]
            if primary
            else f"Maintain balanced Potassium and organic Neem Cake nutrition to keep {selected_crop} foliage naturally pest-resilient."
        )
        recommended_ferts = primary["recommended_fertilizers"] if primary else ["Sulphate of Potash (SOP)", "Neem Cake Organic Fertilizer"]
        safety_note = "Preserve beneficial predators; avoid unnecessary chemical insecticides when no active pest crosses ETL."

    return {
        "pest_detected": pest_detected,
        "scan_mode": scan_mode,
        "risk_level": risk_level,
        "primary_pest": primary if pest_detected else None,
        "primary_pest_name": summary_label,
        "identified_pests": top_pests,
        "damage_explanation": damage_summary,
        "management_guidance": management_steps,
        "safety_precautions": safety_note,
        "fertilizer_rationale": fert_rationale,
        "recommended_fertilizers": recommended_ferts,
        "target_fertilizer_keywords": primary.get("target_fertilizer_keywords", []) if primary else [],
        "visual_metrics": clean_metrics,
        "pest_overlay_path": overlay_path,
    }
