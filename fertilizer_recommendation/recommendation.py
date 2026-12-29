"""Rule-based agronomic fertilizer and disease management recommendation engine."""

import re
from database.db import db_session
from database.models import list_scraped_fertilizers, list_shop_inventory
from disease_detection.ann_engine import score_fertilizer_suitability_ann
from fertilizer_recommendation.scraper import DEFAULT_FALLBACK_IMAGE, get_fertilizer_image_map


SEVERITY_PROTOCOLS = {
    "R1": {
        "category": "R1",
        "title": "R1 — Low Severity (0–25% Infected Leaf Area)",
        "alert_level": "info",
        "action_summary": "Early disease-management recommendations apply. Focus on preventive field hygiene, early scouting, and balanced soil-test-based nutrition.",
        "management_steps": [
            "Inspect neighboring plants every 3–4 days to track lesion expansion.",
            "Manually prune and safely dispose of the few symptomatic lower leaves outside the field.",
            "Avoid overhead sprinkler irrigation during late afternoon or evening to reduce leaf wetness.",
            "Maintain balanced potassium and micronutrient nutrition strictly per Soil Health Card.",
        ],
        "expert_escalation": False,
    },
    "R2": {
        "category": "R2",
        "title": "R2 — Moderate Severity (Above 25–50% Infected Leaf Area)",
        "alert_level": "warning",
        "action_summary": "Moderate disease-management recommendations apply. Combine canopy sanitation with targeted plant protection and suspend excess nitrogen top-dressing.",
        "management_steps": [
            "Remove moderately infected leaves cleanly and burn or bury away from irrigation channels.",
            "Do NOT apply excess Urea or high-nitrogen foliar sprays while foliar lesions are actively expanding.",
            "Consult your local agricultural extension center / Krishi Vigyan Kendra (KVK) for label-verified protective treatment.",
            "Support plant cell wall resilience with Potassium (MOP/SOP) only when soil K is deficient or per Soil Health Card.",
        ],
        "expert_escalation": False,
    },
    "R3": {
        "category": "R3",
        "title": "R3 — High Severity (Above 50–75% Infected Leaf Area)",
        "alert_level": "orange",
        "action_summary": "Advanced management guidance required. Prioritize pathogen containment, strict nitrogen suspension, and supervised field protection.",
        "management_steps": [
            "Isolate severely affected patches and disinfect pruning tools between rows.",
            "Halt all nitrogenous fertilizers immediately; nutrient application alone cannot halt >50% foliar infection.",
            "Obtain prompt technical inspection from a KVK plant pathologist or state agriculture officer for approved curative sprays.",
            "Improve field drainage and remove alternate weed hosts around field bunds.",
        ],
        "expert_escalation": True,
    },
    "R4": {
        "category": "R4",
        "title": "R4 — Critical Severity (Above 75% Infected Leaf Area)",
        "alert_level": "danger",
        "action_summary": "CRITICAL WARNING: Severe canopy damage (>75%). Consult an agricultural expert / Krishi Vigyan Kendra (KVK) immediately while applying restorative root-zone & soil-conditioning fertilizers.",
        "management_steps": [
            "CRITICAL ADVISORY: Do not apply high-nitrogen Urea foliar pushes expecting recovery at >75% leaf necrosis; pair disease containment with restorative root/soil nutrition.",
            "Contact your district Agricultural Officer or Krishi Vigyan Kendra (KVK) specialist immediately for on-field assessment.",
            "Evaluate whether severely damaged plants should be rogued and safely destroyed to protect adjacent healthy crops.",
            "Restore rhizosphere health using organic manure, potassium, and phosphorus conditioning before next flush or replanting.",
        ],
        "expert_escalation": True,
    },
}


# Accurate Crop x Severity Percentage Tier (0-25% R1, >25-50% R2, >50-75% R3, >75-100% R4) mappings
# Ensuring every disease percentage always receives agronomically calibrated fertilizer recommendations.
# Strict Crop x Severity Percentage Tier (R1 0-25%, R2 >25-50%, R3 >50-75%, R4 >75-100%)
# Using crop-isolated, web-scraped fertilizers tailored to crop physiology & disease severity.
CROP_SEVERITY_FERTILIZERS = {
    "Tomato": {
        "R1": ["Katyayani NPK 13-40-13 Vegetable", "Geolife No-Virus Tomato & Chilli", "Calcium Nitrate"],
        "R2": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Geolife No-Virus Tomato & Chilli"],
        "R3": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Utkarsh Huminoz-98 Humic Acid"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Katyayani Bhumiraja Mycorrhiza VAM", "Calcium Nitrate"],
    },
    "Paddy/Rice": {
        "R1": ["Katyayani Paddy 1st Spray Combo", "Zinc Sulphate Monohydrate (33% Zn)", "Utkarsh Silfert Silicon+Potash"],
        "R2": ["Katyayani Dhan Bali Vikas Combo", "Utkarsh Silfert Silicon+Potash", "Muriate of Potash (MOP)"],
        "R3": ["Utkarsh OSA-2 Orthosilicic Acid", "Utkarsh Silfert Silicon+Potash", "Zinc Sulphate Monohydrate (33% Zn)"],
        "R4": ["Katyayani Bhumiraja Mycorrhiza VAM", "Single Super Phosphate (SSP)", "Enriched Vermicompost / Organic Manure"],
    },
    "Cotton": {
        "R1": ["Multiplex BT Cotton Micronutrient", "Tata Solubor Boron 20%", "Sulphate of Potash (SOP)"],
        "R2": ["Multiplex BT Cotton Micronutrient", "Utkarsh Huminoz-98 Humic Acid", "Tata Solubor Boron 20%"],
        "R3": ["Katyayani Bio NPK Consortia", "Utkarsh Huminoz-98 Humic Acid", "Sulphate of Potash (SOP)"],
        "R4": ["Katyayani Bhumiraja Mycorrhiza VAM", "Utkarsh Huminoz-98 Humic Acid", "Enriched Vermicompost / Organic Manure"],
    },
    "Maize": {
        "R1": ["Katyayani Maize Basal Dose Combo", "Utkarsh ZinGap 12% EDTA Zinc", "NPK 19-19-19 (Water Soluble)"],
        "R2": ["Katyayani Maize First Spray Combo", "Utkarsh ZinGap 12% EDTA Zinc", "Muriate of Potash (MOP)"],
        "R3": ["Muriate of Potash (MOP)", "Utkarsh Silfert Silicon+Potash", "Utkarsh ZinGap 12% EDTA Zinc"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)", "Muriate of Potash (MOP)"],
    },
    "Banana": {
        "R1": ["Multiplex Sampurna Multi Micronutrient", "NPK 13-0-45 (Potassium Nitrate)", "Sulphate of Potash (SOP)"],
        "R2": ["Utkarsh OSA-2 Orthosilicic Acid", "Sulphate of Potash (SOP)", "Calcium Nitrate"],
        "R3": ["Sulphate of Potash (SOP)", "Utkarsh OSA-2 Orthosilicic Acid", "Multiplex Sampurna Multi Micronutrient"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Katyayani Bhumiraja Mycorrhiza VAM", "Sulphate of Potash (SOP)"],
    },
    "Chilli": {
        "R1": ["Katyayani Chilli Complete Combo", "Geolife No-Virus Tomato & Chilli", "Calcium Nitrate"],
        "R2": ["Katyayani Chilli Post-Picking Combo", "Sulphate of Potash (SOP)", "Tata Solubor Boron 20%"],
        "R3": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Utkarsh Huminoz-98 Humic Acid"],
        "R4": ["Katyayani Bhumiraja Mycorrhiza VAM", "Enriched Vermicompost / Organic Manure", "Sulphate of Potash (SOP)"],
    },
    "_fruits": {
        "R1": ["Multiplex Sampurna Multi Micronutrient", "NPK 13-0-45 (Potassium Nitrate)", "Calcium Nitrate"],
        "R2": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Utkarsh OSA-2 Orthosilicic Acid"],
        "R3": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Katyayani Bhumiraja Mycorrhiza VAM", "Sulphate of Potash (SOP)"],
    },
    "_vegetables": {
        "R1": ["Katyayani NPK 13-40-13 Vegetable", "NPK 19-19-19 (Water Soluble)", "Calcium Nitrate"],
        "R2": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Tata Solubor Boron 20%"],
        "R3": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Utkarsh Huminoz-98 Humic Acid"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Calcium Nitrate", "Sulphate of Potash (SOP)"],
    },
    "_cereals": {
        "R1": ["Zinc Sulphate Monohydrate (33% Zn)", "Utkarsh Silfert Silicon+Potash", "NPK 19-19-19 (Water Soluble)"],
        "R2": ["Muriate of Potash (MOP)", "Utkarsh Silfert Silicon+Potash", "Single Super Phosphate (SSP)"],
        "R3": ["Muriate of Potash (MOP)", "Zinc Sulphate Monohydrate (33% Zn)", "Utkarsh Huminoz-98 Humic Acid"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)", "Zinc Sulphate Monohydrate (33% Zn)"],
    },
    "_oilseeds_fiber": {
        "R1": ["Tata Solubor Boron 20%", "NPK 19-19-19 (Water Soluble)", "Single Super Phosphate (SSP)"],
        "R2": ["Sulphate of Potash (SOP)", "Utkarsh Huminoz-98 Humic Acid", "Single Super Phosphate (SSP)"],
        "R3": ["Katyayani Bio NPK Consortia", "Sulphate of Potash (SOP)", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Katyayani Bhumiraja Mycorrhiza VAM", "Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)"],
    },
    "_default": {
        "R1": ["NPK 19-19-19 (Water Soluble)", "Sulphate of Potash (SOP)", "Enriched Vermicompost / Organic Manure"],
        "R2": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Utkarsh Huminoz-98 Humic Acid"],
        "R3": ["Sulphate of Potash (SOP)", "Utkarsh Huminoz-98 Humic Acid", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)", "Katyayani Bhumiraja Mycorrhiza VAM"],
    },
}

# Exclusive crop-only identifiers to guarantee e.g. Cotton never gets Paddy fertilizers & vice versa
CROP_EXCLUSIVE_MARKERS = {
    "Paddy/Rice": ("paddy", "dhan"),
    "Cotton": ("bt cotton", "cotton", "boll shedding"),
    "Maize": ("maize",),
    "Banana": ("banana", "sigatoka"),
    "Chilli": ("chilli",),
    "Tomato": ("tomato",),
}


def _canonical_crop_aliases(crop):
    low = (crop or "").lower().strip()
    if any(k in low for k in ("paddy", "rice", "dhan")):
        return {"paddy/rice", "paddy", "rice", "dhan"}
    if "cotton" in low or "kapas" in low:
        return {"cotton", "bt cotton", "kapas"}
    if "maize" in low or "corn" in low:
        return {"maize", "corn"}
    if "chilli" in low or "mirch" in low:
        return {"chilli", "mirch", "pepper"}
    return {low}


def _is_offer_valid_for_crop(offer, crop):
    """Reject any product explicitly formulated exclusively for another crop."""
    aliases = _canonical_crop_aliases(crop)
    tags_low = (offer.get("crop_tags") or "").lower()
    title_low = (offer.get("product_title") or "").lower()
    key_low = (offer.get("fertilizer_key") or "").lower()
    desc_low = (offer.get("description") or "").lower()

    # Check if product title/key carries another crop's exclusive brand marker
    for other_crop, markers in CROP_EXCLUSIVE_MARKERS.items():
        if other_crop.lower() in aliases:
            continue
        if any(m in title_low or m in key_low for m in markers):
            # Only keep if target crop is ALSO explicitly tagged
            if not any(a in tags_low or a in desc_low for a in aliases):
                return False

    # Also enforce crop_tags isolation when crop_tags lists specific crops (not 'All Crops')
    if tags_low and "all crops" not in tags_low and "healthy crops" not in tags_low:
        tag_items = {t.strip().lower() for t in tags_low.split(",") if t.strip()}
        if not (tag_items & aliases) and not any(a in desc_low or a in title_low for a in aliases):
            # Allow family fallbacks for custom crops outside the 6 explicitly tagged crops
            known_tagged = {"tomato", "paddy/rice", "cotton", "maize", "banana", "chilli"}
            if aliases & known_tagged:
                return False
    return True


def _score_offer_against_disease(offer, crop, disease_text, severity_category, symptom_profile=None, pest_result=None):
    """Score scraped product by crop isolation, severity percentage tier, pest match, and website description keywords."""
    if not _is_offer_valid_for_crop(offer, crop):
        return -999, ""

    score = 10
    aliases = _canonical_crop_aliases(crop)
    tags_low = (offer.get("crop_tags") or "").lower()
    title_low = (offer.get("product_title") or "").lower()
    desc_low = (offer.get("description") or "").lower()
    tiers_raw = (offer.get("severity_tiers") or "").upper()
    tiers = {t.strip() for t in tiers_raw.split(",") if t.strip()}

    if any(a in title_low for a in aliases) or any(a in tags_low for a in aliases):
        score += 55
    elif "all crops" in tags_low:
        score += 20

    if severity_category in tiers:
        score += 35

    matched_terms = []
    pest_tokens = set()
    if pest_result and pest_result.get("pest_detected"):
        p_obj = pest_result.get("primary_pest") or {}
        pest_tokens.update(tok.lower() for tok in p_obj.get("target_fertilizer_keywords", []))
        pest_tokens.update(re.findall(r"[a-z]{4,}", (p_obj.get("name") or "").lower()))

    disease_tokens = {
        tok
        for tok in re.findall(r"[a-z]{4,}", f"{disease_text or ''} {(symptom_profile or {}).get('inferred_disease_family', '')}".lower())
        if tok not in ("leaf", "plant", "disease", "crop", "severe", "mild", "with", "from")
    } | pest_tokens
    # Related agronomic stress keywords connected to plant pathology & pest recovery
    if any(k in (disease_text or "").lower() for k in ("blast", "blight", "spot", "rust", "mildew", "sigatoka")):
        disease_tokens.update({"silicon", "silica", "potash", "potassium", "cell", "fungal", "blight", "blast", "spot", "resistance"})
    if any(k in (disease_text or "").lower() for k in ("curl", "virus", "mosaic", "tungro")):
        disease_tokens.update({"virus", "immunity", "micronutrient", "vector", "organic", "neem"})
    if any(k in (disease_text or "").lower() for k in ("wilt", "rot", "redden", "deficien", "chlorosis")):
        disease_tokens.update({"root", "humic", "mycorrhiza", "zinc", "boron", "micronutrient", "reddening", "wilt"})

    for tok in sorted(disease_tokens):
        if tok in desc_low or tok in title_low:
            score += 12
            matched_terms.append(tok)

    snippet = (offer.get("description") or offer.get("product_title") or "")[:150]
    if matched_terms:
        reason = f"Matches {', '.join(matched_terms[:4])} in product description: \"{snippet}\""
    else:
        reason = f"Calibrated for {crop} at {severity_category}: \"{snippet}\""
    return score, reason


def _resolve_crop_matrix_key(crop):
    """Map any arbitrary crop name to its agronomic crop-family nutrition matrix."""
    if crop in CROP_SEVERITY_FERTILIZERS:
        return crop
    low = (crop or "").lower()
    if any(k in low for k in ("rice", "paddy", "wheat", "barley", "millet", "sorghum", "jowar", "bajra", "sugarcane", "oat", "ragi")):
        return "_cereals"
    if any(k in low for k in ("chilli", "pepper", "potato", "brinjal", "eggplant", "okra", "onion", "garlic", "cabbage", "cauliflower", "cucumber", "gourd", "bean", "pea", "spinach")):
        return "_vegetables"
    if any(k in low for k in ("mango", "grape", "apple", "citrus", "orange", "lemon", "papaya", "pomegranate", "guava", "watermelon", "melon", "peach", "cherry", "strawberry", "coconut")):
        return "_fruits"
    if any(k in low for k in ("cotton", "groundnut", "peanut", "soybean", "mustard", "sunflower", "sesame", "gram", "pulse", "turmeric", "ginger")):
        return "_oilseeds_fiber"
    return "_default"


def _select_percentage_fertilizers(crop, severity_category, rule_names, is_healthy=False):
    """Build non-empty crop- and severity-percentage-calibrated fertilizer list across 0-100%."""
    matrix_key = _resolve_crop_matrix_key(crop)
    crop_matrix = CROP_SEVERITY_FERTILIZERS.get(matrix_key, CROP_SEVERITY_FERTILIZERS["_default"])
    tier_picks = list(crop_matrix.get(severity_category, crop_matrix["R1"]))

    ordered = []
    for name in list(rule_names or []) + tier_picks:
        if not name:
            continue
        if not is_healthy and "Urea" in name and severity_category in ("R2", "R3", "R4"):
            continue
        if name not in ordered:
            ordered.append(name)
    return ordered[:3] if len(ordered) >= 3 else ordered


def _build_universal_disease_rule(crop, disease_text, severity_category, severity_percentage, severity_proto, symptom_profile=None):
    """Classify ANY disease name or OpenCV lesion symptom pattern into structured agronomic guidance."""
    low = (disease_text or "").lower()
    inferred_family = (symptom_profile or {}).get("inferred_disease_family", "")
    probe = low or inferred_family.lower()

    if "mildew" in probe:
        return {
            "fertilizer_justified": True,
            "recommended_names": ["Sulphate of Potash (SOP)", "Calcium Nitrate"],
            "nutrient_rationale": f"Powdery/Downy mildew in {crop} thrives on lush nitrogenous foliage; sulphur-rich SOP and Calcium harden leaf cuticle resistance.",
            "disease_management": "Improve airflow between plants, avoid evening overhead watering, prune heavily coated shoots, and consult KVK for approved sulphur/oomycete sprays.",
            "application_guidance": "Halt excess Urea top-dressing; deliver Potassium & Calcium via drip or soil basin separately from protective sprays.",
            "quantity_note": f"Calibrated for {crop} ({severity_category}: {severity_percentage}% severity) per Soil Health Card.",
            "safety_precautions": "Avoid tank-mixing Calcium Nitrate with SOP or sulphur fungicides.",
            "source_reference": "ICAR Integrated Powdery & Downy Mildew Management",
        }
    if "anthracnose" in probe or "canker" in probe or "scab" in probe or "tikka" in probe:
        return {
            "fertilizer_justified": True,
            "recommended_names": ["Sulphate of Potash (SOP)", "Zinc Sulphate Monohydrate (33% Zn)"],
            "nutrient_rationale": f"Lesion-forming fungal/canker stress in {crop} weakens leaf epidermis; Potassium + Zinc + Calcium fortify cell wall barriers.",
            "disease_management": "Prune infected twigs/leaves away from field, sanitize shears, avoid rain-splash wetting, and check KVK for copper/fungicide schedules.",
            "application_guidance": "Apply Potash & Zinc strictly per Soil Health Card separately from leaf sprays.",
            "quantity_note": f"Calibrated for {crop} ({severity_category}: {severity_percentage}% severity) per Soil Health Card.",
            "safety_precautions": "Wear gloves, mask, and wash tools after pruning infected tissues.",
            "source_reference": "ICAR Horticultural & Field Crop Pathology Guide",
        }
    if "wilt" in probe or "rot" in probe or "fusarium" in probe or "damping" in probe:
        return {
            "fertilizer_justified": True,
            "recommended_names": ["Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)", "Sulphate of Potash (SOP)"],
            "nutrient_rationale": f"Root/vascular wilt or rot in {crop} damages water uptake; organic carbon + phosphorus + potassium restore beneficial microbes & root hairs.",
            "disease_management": "Prevent field waterlogging immediately, improve drainage furrows, avoid soil movement from infected spots, and seek KVK bio-control/Trichoderma advice.",
            "application_guidance": "Apply well-decomposed organic amendment and potash gently at root zone rather than high-salt urea granules.",
            "quantity_note": f"Calibrated for {crop} ({severity_category}: {severity_percentage}% severity) per Soil Health Card.",
            "safety_precautions": "Disinfect footwear and tools between wilt-affected patches and clean blocks.",
            "source_reference": "ICAR Soil-Borne Disease & Root Recovery Protocol",
        }
    if "deficien" in probe or "chlorosis" in probe or "iron" in probe or "zinc" in probe or "boron" in probe:
        return {
            "fertilizer_justified": True,
            "recommended_names": ["Zinc Sulphate Monohydrate (33% Zn)", "NPK 19-19-19 (Water Soluble)", "Enriched Vermicompost / Organic Manure"],
            "nutrient_rationale": f"Chlorosis or nutrient deficiency stress on {crop} directly responds to balanced macronutrient NPK + Zinc/chelated micronutrients + organic matter.",
            "disease_management": "Confirm Soil Health Card N/P/K/Zn/pH levels and verify irrigation drainage so roots absorb applied nutrients.",
            "application_guidance": "Correct soil pH if alkaline/acidic and apply recommended NPK + Zinc Sulphate at soil or recommended foliar dilution.",
            "quantity_note": f"Match Soil Health Card test levels for {crop} ({severity_category}: {severity_percentage}%).",
            "safety_precautions": "Follow label dilution rates carefully to prevent foliar micronutrient scorch.",
            "source_reference": "ICAR Soil Health Card & Micronutrient Advisory",
        }
    if "rust" in probe or "smut" in probe or "blight" in probe or "spot" in probe or "mold" in probe or "sigatoka" in probe:
        return {
            "fertilizer_justified": True,
            "recommended_names": ["Sulphate of Potash (SOP)" if _resolve_crop_matrix_key(crop) in ("Tomato", "Banana", "_vegetables", "_fruits") else "Muriate of Potash (MOP)", "Zinc Sulphate Monohydrate (33% Zn)"],
            "nutrient_rationale": f"Foliar fungal lesions on {crop} spread faster with high nitrogen; balanced Potassium and Zinc fortify epidermal cell walls.",
            "disease_management": "Remove heavily spotted older foliage, improve canopy ventilation and drainage, and consult your local KVK for pathogen-specific protective fungicides.",
            "application_guidance": "Withhold extra Urea top-dressing; apply Potash and micronutrients according to Soil Health Card separately from spray schedules.",
            "quantity_note": f"Calibrated for {crop} ({severity_category}: {severity_percentage}% severity) per State Agricultural University guide.",
            "safety_precautions": "Wear gloves and mask during crop protection operations; keep fertilizers separate from fungicides.",
            "source_reference": "ICAR / State Agricultural University Integrated Crop Management",
        }
    if "bacterial" in probe:
        return DISEASE_AGRONOMIC_RULES["Bacterial Leaf Blight"]
    if "virus" in probe or "viral" in probe or "curl" in probe or "mosaic" in probe or "tungro" in probe:
        return DISEASE_AGRONOMIC_RULES["Yellow Leaf Curl Virus"]
    if any(k in probe for k in ("mite", "thrip", "aphid", "whitefly", "hopper", "borer", "pest")):
        return {
            "fertilizer_justified": True,
            "recommended_names": ["Sulphate of Potash (SOP)", "Enriched Vermicompost / Organic Manure"],
            "nutrient_rationale": f"Sucking/insect pest damage in {crop} worsens on soft nitrogen-flushed shoots; Potassium and organic soil care strengthen hardy foliage.",
            "disease_management": "Install yellow/blue sticky traps, avoid dusty dry stress and excess urea, conserve natural predators, and consult KVK for targeted pest control.",
            "application_guidance": "Avoid nitrogen top-dressing spikes; maintain balanced potassium and moisture.",
            "quantity_note": f"Calibrated for {crop} ({severity_category}: {severity_percentage}%).",
            "safety_precautions": "Observe pre-harvest waiting periods for any plant protection input.",
            "source_reference": "ICAR Integrated Pest & Nutrient Management",
        }

    # Universal fallback covering ANY other crop or disease name at any severity percentage
    crop_defaults = _select_percentage_fertilizers(crop, severity_category, [], is_healthy=False)
    return {
        "fertilizer_justified": True,
        "recommended_names": crop_defaults,
        "nutrient_rationale": (
            f"Calibrated for {crop} at {severity_percentage}% leaf severity ({severity_proto['title']}). "
            "Supports cellular resilience, root recovery, and balanced micronutrient availability without excessive nitrogen."
        ),
        "disease_management": (
            f"Measured {severity_percentage}% symptomatic leaf area on {crop} ({severity_proto['title']}). "
            "Follow severity-tier sanitation and consult a local agronomist / KVK if unfamiliar crop lesions expand."
        ),
        "application_guidance": "Deliver recommended potassium/calcium/micronutrient support cleanly at root zone or foliar dilution per growth stage; avoid excess Urea while lesions are active.",
        "quantity_note": f"Calibrated for {crop} ({severity_category}: {severity_percentage}% severity) — follow Soil Health Card and pack label rates.",
        "safety_precautions": "Keep plant protection sprays separate from nutrient solutions and wear protective gear.",
        "source_reference": "ICAR / KVK Universal Plant Health & Multi-Site Catalog",
    }


# Pathogen-group agronomic rules separating Disease Treatment from Nutrient Management
DISEASE_AGRONOMIC_RULES = {
    "Healthy": {
        "fertilizer_justified": True,
        "recommended_names": ["NPK 19-19-19 (Water Soluble)", "Enriched Vermicompost / Organic Manure"],
        "nutrient_rationale": "Leaf tissue appears free of symptomatic lesions. Maintain balanced stage-appropriate nutrition matched to Soil Health Card values.",
        "disease_management": "No curative chemical treatment needed. Continue preventive weekly scouting and clean bund/weed sanitation.",
        "application_guidance": "Deliver balanced NPK splits at root zone during active vegetative/reproductive demand; avoid unnecessary nitrogen luxury consumption.",
        "quantity_note": "Follow State Agricultural University / Soil Health Card dosage schedule for the crop and growth stage.",
        "safety_precautions": "Avoid prophylactic broad-spectrum pesticide sprays on healthy foliage to protect beneficial insects.",
        "source_reference": "ICAR / State Agricultural University Package of Practices",
    },
    "Rice Blast": {
        "fertilizer_justified": True,
        "recommended_names": ["Muriate of Potash (MOP)"],
        "nutrient_rationale": "Excess Nitrogen strongly aggravates Rice Blast (Magnaporthe oryzae). Potassium strengthens epidermal silica deposition; withhold Urea immediately.",
        "disease_management": "Maintain shallow continuous water (avoid mid-season drought stress), remove grassy weed hosts on bunds, and consult KVK for Blast-targeted fungicide.",
        "application_guidance": "STOP all Urea/Nitrogen top-dressing. Apply Potash ONLY if Soil Health Card indicates low/medium K.",
        "quantity_note": "No curative nitrogen dosage; apply K strictly within Soil Health Card limits.",
        "safety_precautions": "Do not tank-mix potassic fertilizers with unverified plant protection chemicals.",
        "source_reference": "IRRI Rice Knowledge Bank & ICAR-IIRR Blast Management",
    },
    "Bacterial Leaf Blight": {
        "fertilizer_justified": False,
        "recommended_names": ["Muriate of Potash (MOP)"],
        "nutrient_rationale": "Fertilizer CANNOT cure Xanthomonas oryzae bacterial blight. Excess Nitrogen accelerates bacterial ooze and vascular wilt; potassium is useful only as a preventive soil correction if K is low.",
        "disease_management": "Drain stagnant standing water temporarily, prevent field-to-field runoff, avoid clipping seedlings, and consult KVK for bacterial management.",
        "application_guidance": "Suspend nitrogen fertilization completely until disease spread halts. Use MOP only if soil test confirms K deficiency.",
        "quantity_note": "No curative fertilizer quantity recommended for active bacterial infection.",
        "safety_precautions": "Sanitize boots and implements when moving from infected paddy plots to clean fields.",
        "source_reference": "IRRI Rice Knowledge Bank — Bacterial Blight",
    },
    "Brown Spot": {
        "fertilizer_justified": True,
        "recommended_names": ["Zinc Sulphate Monohydrate (33% Zn)", "Muriate of Potash (MOP)"],
        "nutrient_rationale": "Rice Brown Spot (Bipolaris oryzae) is strongly linked to potassium, zinc, and silicon deficiency or moisture stress.",
        "disease_management": "Improve irrigation regularity, incorporate organic compost, use certified disease-free seed next season, and seek KVK fungicide guidance if >25% severity.",
        "application_guidance": "Apply Zinc Sulphate and Potash separately from phosphatic fertilizers when soil test or Soil Health Card confirms deficiency.",
        "quantity_note": "Calibrate Zinc Sulphate and MOP strictly to Soil Health Card and state rice recommendations.",
        "safety_precautions": "Never mix Zinc Sulphate directly with DAP or SSP in the same application pass.",
        "source_reference": "IRRI & ICAR-NRRI Nutrient-Disease Interaction Advisory",
    },
    "Early Blight": {
        "fertilizer_justified": True,
        "recommended_names": ["Sulphate of Potash (SOP)", "Calcium Nitrate"],
        "nutrient_rationale": "Adequate Potassium and Calcium reinforce Tomato cell walls against Alternaria solani expansion, whereas heavy Nitrogen worsens blight.",
        "disease_management": "Prune infected lower leaves, mulch soil to stop rain splash, avoid overhead irrigation, and consult KVK for protective fungicide options.",
        "application_guidance": "Prefer chloride-free SOP and Calcium Nitrate separately (different tank/application cycles) during vegetative-to-fruiting stages.",
        "quantity_note": "Apply strictly as per Tomato Soil Health Card / ICAR-IIHR fertigation schedule.",
        "safety_precautions": "Do not mix Calcium Nitrate with Sulphate of Potash in concentrated stock tanks (causes gypsum precipitation).",
        "source_reference": "ICAR-IIHR & TNAU Tomato Production Guide",
    },
    "Late Blight": {
        "fertilizer_justified": False,
        "recommended_names": [],
        "nutrient_rationale": "Fertilizers DO NOT cure Phytophthora infestans (Late Blight). Applying nitrogenous fertilizers accelerates succulent growth and disease collapse.",
        "disease_management": "Emergency field sanitation required: remove and destroy blighted foliage away from field, stop evening irrigation, and consult KVK immediately for oomycete protection.",
        "application_guidance": "Pause all top-dressed fertilizers during active Late Blight outbreaks until infection is stabilized by plant protection measures.",
        "quantity_note": "No curative fertilizer quantity — prioritize emergency disease containment.",
        "safety_precautions": "Avoid working in wet tomato canopies to prevent spreading spores mechanically.",
        "source_reference": "ICAR / FAO Late Blight Integrated Management",
    },
    "Yellow Leaf Curl Virus": {
        "fertilizer_justified": False,
        "recommended_names": ["Enriched Vermicompost / Organic Manure"],
        "nutrient_rationale": "Viral diseases (TYLCV) CANNOT be cured by any fertilizer. Balanced organic/micronutrient soil health supports surviving healthy plants only.",
        "disease_management": "Control whitefly vectors (yellow sticky traps, insect-proof nets, KVK vector guidance) and rogue severely stunted early-infected plants.",
        "application_guidance": "Do not push heavy chemical fertilizers into virus-infected plants; focus investment on vector control and protecting healthy plants.",
        "quantity_note": "No curative fertilizer dosage for viral infections.",
        "safety_precautions": "Wash hands and destroy rogued viral plants away from nursery beds.",
        "source_reference": "ICAR-IIHR Viral Disease Vector Management Guide",
    },
    "Tomato Mosaic Virus": {
        "fertilizer_justified": False,
        "recommended_names": [],
        "nutrient_rationale": "Viral infections cannot be reversed with fertilizers. Nutrient sprays will not eliminate systemic mosaic virus.",
        "disease_management": "Rogue infected plants early, disinfect pruning knives/hands (milk or trisodium phosphate solution), and plant TMV-resistant hybrids next season.",
        "application_guidance": "Withhold extra fertilizer applications on confirmed mosaic-infected plants.",
        "quantity_note": "No curative fertilizer dosage for viral infections.",
        "safety_precautions": "Avoid tobacco handling before touching tomato seedlings to prevent mechanical TMV transmission.",
        "source_reference": "ICAR / FAO Vegetable Virus Sanitation Guide",
    },
    "Tungro Virus": {
        "fertilizer_justified": False,
        "recommended_names": [],
        "nutrient_rationale": "Rice Tungro is a viral complex transmitted by green leafhoppers; fertilizers cannot cure infected plants.",
        "disease_management": "Rogue infected hills promptly, manage green leafhopper vectors per KVK schedule, and synchronize community planting.",
        "application_guidance": "Avoid top-dressing urea on Tungro-affected patches as lush foliage attracts more leafhopper vectors.",
        "quantity_note": "No curative fertilizer dosage for Rice Tungro.",
        "safety_precautions": "Follow local agricultural officer vector-control advisory and PPE rules.",
        "source_reference": "IRRI Rice Knowledge Bank — Tungro Management",
    },
    "Black Sigatoka": {
        "fertilizer_justified": True,
        "recommended_names": ["Sulphate of Potash (SOP)", "Muriate of Potash (MOP)"],
        "nutrient_rationale": "Potassium improves leaf emergence vigor and canopy tolerance in Banana, though fungal spore control requires de-leafing and fungicide management.",
        "disease_management": "De-leaf severely necrotic older leaves, improve surface drainage, widen spacing, and consult KVK for Sigatoka fungicide rotation.",
        "application_guidance": "Maintain potassium nutrition via root basin or drip according to banana growth stage while performing weekly leaf pruning.",
        "quantity_note": "Follow ICAR-NRCB Banana potassium schedule calibrated to Soil Health Card.",
        "safety_precautions": "Remove pruned Sigatoka leaves from plantation floor to lower ascospore inoculum.",
        "source_reference": "ICAR-NRCB Banana Sigatoka Management Manual",
    },
}


def _evaluate_soil_context(soil_type, growth_stage, soil_nutrients):
    """Interpret soil type, growth stage, and optional Soil Health Card N-P-K-pH values."""
    notes = []
    soil_lower = (soil_type or "").lower()
    if "sandy" in soil_lower:
        notes.append("Sandy / light soil: split mobile nutrients (especially Potassium) into smaller, more frequent applications to reduce leaching.")
    elif "black" in soil_lower or "clay" in soil_lower:
        notes.append("Clay / Black Cotton soil: avoid waterlogging during irrigation and ensure good surface drainage to prevent root stress and foliar disease.")
    elif "red" in soil_lower or "laterite" in soil_lower:
        notes.append("Red / Lateritic soil: often benefits from organic matter (vermicompost) and micronutrients (Zinc/Calcium) based on soil testing.")
    else:
        notes.append(f"{soil_type or 'Loam'} soil: maintain balanced organic carbon and moisture conservation.")

    notes.append(f"Current crop growth stage: {growth_stage or 'Vegetative'} — align any nutrient support strictly with stage demand.")

    npk_summary = {}
    if soil_nutrients:
        n_val = soil_nutrients.get("soil_n")
        p_val = soil_nutrients.get("soil_p")
        k_val = soil_nutrients.get("soil_k")
        ph_val = soil_nutrients.get("soil_ph")
        if n_val is not None:
            status = "Low" if n_val < 280 else ("Medium" if n_val <= 560 else "High")
            npk_summary["N"] = f"{n_val} kg/ha ({status})"
        if p_val is not None:
            status = "Low" if p_val < 10 else ("Medium" if p_val <= 25 else "High")
            npk_summary["P"] = f"{p_val} kg/ha ({status})"
        if k_val is not None:
            status = "Low" if k_val < 110 else ("Medium" if k_val <= 280 else "High")
            npk_summary["K"] = f"{k_val} kg/ha ({status})"
        if ph_val is not None:
            status = "Acidic" if ph_val < 6.0 else ("Neutral" if ph_val <= 7.5 else "Alkaline")
            npk_summary["pH"] = f"{ph_val} ({status})"

    return notes, npk_summary


def _evaluate_npk_suitability(
    crop,
    disease_text,
    severity_category,
    is_healthy,
    growth_stage,
    soil_nutrients=None,
    pest_result=None,
):
    """
    Evaluate suitability of Urea (46-0-0), DAP (18-46-0), and Potash (MOP 0-0-60 / SOP 0-0-50)
    based on crop, disease/pest pathology, severity tier, growth stage, and Soil Health Card.
    """
    sn = soil_nutrients or {}
    low_dis = (disease_text or "").lower()
    stage_low = (growth_stage or "").lower()
    pest_active = bool(pest_result and pest_result.get("pest_detected"))

    n_val = float(sn["soil_n"]) if sn.get("soil_n") not in (None, "") else None
    p_val = float(sn["soil_p"]) if sn.get("soil_p") not in (None, "") else None
    k_val = float(sn["soil_k"]) if sn.get("soil_k") not in (None, "") else None

    nitrogen_aggravated = any(
        k in low_dis for k in ("blast", "blight", "mildew", "rot", "rust", "virus", "curl", "tungro", "sigatoka")
    )
    if is_healthy:
        urea_suitability = {
            "fertilizer_key": "Neem Coated Urea",
            "label": "Urea (46-0-0 / Liquid-N)",
            "suitable": True,
            "status_key": "suitable_badge",
            "status": "Suitable",
            "reason": "Healthy foliage detected — apply split Neem Coated Urea or Liquid-N matched to vegetative stage per Leaf Color Chart.",
        }
    elif (not nitrogen_aggravated and not pest_active and severity_category == "R1" and (n_val is not None and n_val < 240)):
        urea_suitability = {
            "fertilizer_key": "Neem Coated Urea",
            "label": "Urea (46-0-0 / Liquid-N)",
            "suitable": True,
            "status_key": "suitable_badge",
            "status": "Suitable (Mild Split Only)",
            "reason": f"Low Soil N ({n_val:.0f} kg/ha) at mild R1 stress — use light split Urea/Liquid-N; avoid heavy nitrogen surge.",
        }
    else:
        urea_suitability = {
            "fertilizer_key": "Neem Coated Urea",
            "label": "Urea (46-0-0 / Liquid-N)",
            "suitable": False,
            "status_key": "caution_withhold_badge",
            "status": "Caution / Withhold",
            "reason": (
                "Withhold heavy Urea top-dressing during active foliar lesions or sap-sucking pests — "
                "excess soft nitrogen accelerates Blast, Blight, Whitefly, and BPH outbreaks."
            ),
        }

    early_root_stage = any(s in stage_low for s in ("seedling", "establishment", "tillering", "vegetative", "squaring"))
    root_damage = any(k in low_dis for k in ("wilt", "root", "damping", "rot")) or severity_category == "R4"
    dap_suitable = is_healthy or early_root_stage or root_damage or (p_val is not None and p_val < 22)
    if dap_suitable:
        dap_reason = (
            f"Suitable for root vigor and phosphorus replenishment during {growth_stage or 'crop establishment'}"
            + (f" (Low Soil P: {p_val:.0f} kg/ha)." if p_val is not None and p_val < 22 else "; apply in soil away from Zinc Sulphate passes.")
        )
        dap_status = "Suitable"
        dap_key = "suitable_badge"
    else:
        dap_status = "Basal Only"
        dap_key = "basal_only_badge"
        dap_reason = (
            f"Crop is at {growth_stage or 'reproductive'} stage; prioritize soluble potash/micronutrients over late-stage granular DAP."
        )
    dap_suitability = {
        "fertilizer_key": "Diammonium Phosphate (DAP)",
        "label": "DAP (18-46-0 / Bio-DAP)",
        "suitable": dap_suitable,
        "status_key": dap_key,
        "status": dap_status,
        "reason": dap_reason,
    }

    is_vegetable_fruit = any(k in (crop or "").lower() for k in ("tomato", "chilli", "banana", "grape", "strawberry", "potato", "onion"))
    potash_key = "Sulphate of Potash (SOP)" if is_vegetable_fruit else "Muriate of Potash (MOP)"
    potash_reason = (
        f"Highly suitable at {severity_category} ({crop}): Potassium thickens cell walls, aids stomatal stress recovery, and supports "
        + ("pest resilience" if pest_active else "foliar disease tolerance")
        + (f" (Low Soil K: {k_val:.0f} kg/ha)." if k_val is not None and k_val < 140 else ".")
    )
    potash_suitability = {
        "fertilizer_key": potash_key,
        "label": f"Potash ({'SOP 0-0-50' if is_vegetable_fruit else 'MOP 0-0-60'})",
        "suitable": True,
        "status_key": "highly_suitable_badge",
        "status": "Highly Suitable",
        "reason": potash_reason,
    }

    return {
        "urea": urea_suitability,
        "dap": dap_suitability,
        "potash": potash_suitability,
    }


def _fetch_db_recommendations(crop, disease_name, severity_category, db_path=None):
    """Query curated recommendations stored in SQLite (allows Admin customization)."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT r.*, f.name AS fertilizer_name, f.category, f.npk_ratio, f.nutrients,
                   f.formulation, f.unit, f.unit_price
            FROM recommendations r
            LEFT JOIN crops c ON c.id = r.crop_id
            LEFT JOIN diseases d ON d.id = r.disease_id
            LEFT JOIN fertilizers f ON f.id = r.fertilizer_id
            WHERE (c.name = ? OR r.crop_id IS NULL)
              AND (d.name = ? OR r.disease_id IS NULL)
              AND (r.severity_category = ? OR r.severity_category = 'ALL')
            ORDER BY CASE WHEN r.severity_category = ? THEN 0 ELSE 1 END, r.id ASC
            """,
            (crop, disease_name or "", severity_category, severity_category),
        ).fetchall()
        return [dict(r) for r in rows]


def generate_recommendation(
    crop,
    disease_name,
    severity_category,
    severity_percentage,
    soil_type,
    crop_growth_stage,
    soil_nutrients=None,
    model_trained=False,
    shop_owner_id=None,
    db_path=None,
    symptom_profile=None,
    pest_result=None,
    ann_result=None,
    land_area=None,
    land_unit="Acres",
):
    """
    Generate separated Disease Treatment and Nutrient/Fertilizer Guidance
    for ANY crop and ANY disease severity percentage using verified agronomic
    rules, OpenCV lesion symptom cues, SQLite/Postgres rules, and web-scraped prices.
    """
    severity_proto = SEVERITY_PROTOCOLS.get(severity_category, SEVERITY_PROTOCOLS["R1"])
    soil_notes, npk_summary = _evaluate_soil_context(soil_type, crop_growth_stage, soil_nutrients)

    # Check if disease is known/predicted, manually entered, or inferred via OpenCV lesion morphology
    effective_disease = (disease_name or "").strip() or None
    is_viral = bool(effective_disease and ("virus" in effective_disease.lower() or "curl" in effective_disease.lower() or "mosaic" in effective_disease.lower()))
    is_healthy = bool(effective_disease and effective_disease.lower() == "healthy")
    core_npk = _evaluate_npk_suitability(
        crop=crop,
        disease_text=effective_disease,
        severity_category=severity_category,
        is_healthy=is_healthy,
        growth_stage=crop_growth_stage,
        soil_nutrients=soil_nutrients,
        pest_result=pest_result,
    )

    # Exact seeded rule first, otherwise universal pathogen/crop-family resolver (never None)
    rule = DISEASE_AGRONOMIC_RULES.get(effective_disease) if effective_disease else None
    if not rule:
        rule = _build_universal_disease_rule(
            crop=crop,
            disease_text=effective_disease,
            severity_category=severity_category,
            severity_percentage=severity_percentage,
            severity_proto=severity_proto,
            symptom_profile=symptom_profile,
        )

    # Check DB rules for any admin-maintained overrides or additions
    db_recs = _fetch_db_recommendations(crop, effective_disease, severity_category, db_path=db_path)

    # Always provide calibrated fertilizer support across every severity percentage (0-100%, R1-R4)
    fertilizer_justified = True

    # Match recommended fertilizer names with crop + severity percentage + live shop inventory + scraped web prices
    inventory_items = list_shop_inventory(shop_owner_id=shop_owner_id, db_path=db_path)
    inv_by_name = {item["name"]: item for item in inventory_items}

    # Rank & filter web-scraped fertilizers strictly by target crop + severity percentage + website product description
    all_scraped = list_scraped_fertilizers(db_path=db_path)
    scored_scraped = []
    for srow in all_scraped:
        sc, match_reason = _score_offer_against_disease(
            srow,
            crop=crop,
            disease_text=effective_disease,
            severity_category=severity_category,
            symptom_profile=symptom_profile,
            pest_result=pest_result,
        )
        if sc > 0:
            enriched_offer = dict(srow)
            enriched_offer["match_score"] = sc
            enriched_offer["description_match_reason"] = match_reason
            scored_scraped.append(enriched_offer)

    scored_scraped.sort(key=lambda r: (-r["match_score"], float(r.get("price") or 0)))

    # Assemble crop-isolated target names combining severity matrix + pest-matched fertilizers + scraped matches
    matrix_key = _resolve_crop_matrix_key(crop)
    crop_matrix_picks = list(CROP_SEVERITY_FERTILIZERS.get(matrix_key, CROP_SEVERITY_FERTILIZERS["_default"]).get(severity_category, []))

    target_names = []
    # 1. When a crop pest is detected or explicitly scanned, prioritize its crop-isolated pest-recovery & neem inputs
    if pest_result and pest_result.get("pest_detected"):
        for pfert in pest_result.get("recommended_fertilizers", []):
            if pfert not in target_names and not ("Urea" in pfert and severity_category in ("R2", "R3", "R4")):
                target_names.append(pfert)
            if len(target_names) >= 2:
                break

    # 2. Top description-scored crop-valid specialty scraped keys (up to 2)
    for srow in scored_scraped:
        fkey = srow["fertilizer_key"]
        if severity_category in {t.strip() for t in (srow.get("severity_tiers") or "").upper().split(",") if t.strip()}:
            if fkey not in target_names and not (not is_healthy and "Urea" in fkey and severity_category in ("R2", "R3", "R4")):
                target_names.append(fkey)
        if len(target_names) >= (4 if (pest_result and pest_result.get("pest_detected")) else 2):
            break

    # 3. Guarantee agronomically suitable Core Urea / DAP / Potash picks matched to crop, stage, & soil NPK
    if core_npk["potash"]["fertilizer_key"] not in target_names:
        target_names.append(core_npk["potash"]["fertilizer_key"])
    if core_npk["dap"]["suitable"] and "Diammonium Phosphate (DAP)" not in target_names:
        target_names.append("Diammonium Phosphate (DAP)")
    if core_npk["urea"]["suitable"] and "Neem Coated Urea" not in target_names:
        target_names.append("Neem Coated Urea")

    # 4. Fill remaining slots with severity-tier crop defaults & any crop-valid DB recommendations
    for fname in crop_matrix_picks:
        if fname not in target_names:
            target_names.append(fname)
    for rec in db_recs:
        fname = rec.get("fertilizer_name")
        if fname and fname not in target_names:
            if not is_healthy and "Urea" in fname and severity_category in ("R2", "R3", "R4"):
                continue
            target_names.append(fname)
    target_names = target_names[:6]

    scraped_by_key = {}
    for srow in scored_scraped:
        scraped_by_key.setdefault(srow["fertilizer_key"], []).append(srow)
    image_fallbacks = get_fertilizer_image_map()

    matched_products = []
    web_listings = []
    for fname in target_names:
        prod = inv_by_name.get(fname)
        web_offers = scraped_by_key.get(fname, [])
        primary_offer = web_offers[0] if web_offers else {}
        img_url = (
            primary_offer.get("image_url")
            or (prod or {}).get("image_url")
            or image_fallbacks.get(fname)
            or DEFAULT_FALLBACK_IMAGE
        )
        desc_reason = primary_offer.get("description_match_reason") or (
            f"Calibrated for {crop} at {severity_percentage}% ({severity_category}) based on nutrient stress profile."
        )
        suit_pct, ann_reason = score_fertilizer_suitability_ann(
            fertilizer_name=(prod or {}).get("name") or (primary_offer.get("fertilizer_key") or fname),
            category=(prod or {}).get("category") or "",
            crop=crop,
            severity_category=severity_category,
            is_healthy=is_healthy,
            growth_stage=crop_growth_stage,
            soil_nutrients=soil_nutrients,
            pest_detected=bool(pest_result and pest_result.get("pest_detected")),
            ann_result=ann_result,
        )

        if prod:
            price_val = float(prod.get("selling_price") or primary_offer.get("price") or 0)
            matched_products.append(
                {
                    "fertilizer_id": prod["fertilizer_id"],
                    "name": prod["name"],
                    "category": prod["category"],
                    "npk_ratio": prod["npk_ratio"],
                    "nutrients": prod["nutrients"],
                    "formulation": prod["formulation"],
                    "unit": prod["unit"],
                    "selling_price": round(price_val, 2),
                    "stock_quantity": prod["stock_quantity"],
                    "in_stock": float(prod["stock_quantity"]) > 0,
                    "application_notes": prod.get("application_notes") or rule["application_guidance"],
                    "image_url": img_url,
                    "source_site": primary_offer.get("source_site") or prod.get("source_site") or "Shop Catalog",
                    "source_url": primary_offer.get("product_url") or prod.get("source_url") or "",
                    "web_price": primary_offer.get("price") or round(price_val, 2),
                    "description": primary_offer.get("description") or prod.get("description") or "",
                    "description_match_reason": desc_reason,
                    "suitability_pct": suit_pct,
                    "ann_suitability_reason": ann_reason,
                    "matched_crop": crop,
                    "matched_severity": f"{severity_percentage}% ({severity_category})",
                    "web_offers": web_offers[:3],
                }
            )
        elif primary_offer:
            matched_products.append(
                {
                    "fertilizer_id": None,
                    "name": primary_offer.get("fertilizer_key") or fname,
                    "category": f"{crop} Scraped Match",
                    "npk_ratio": primary_offer.get("npk_ratio", "-"),
                    "nutrients": primary_offer.get("product_title", fname),
                    "formulation": "Web-Scraped Marketplace Grade",
                    "unit": primary_offer.get("unit_label", "1 kg"),
                    "selling_price": float(primary_offer.get("price", 0)),
                    "stock_quantity": 0,
                    "in_stock": False,
                    "application_notes": rule["application_guidance"],
                    "image_url": img_url,
                    "source_site": primary_offer.get("source_site", "Agri Marketplace"),
                    "source_url": primary_offer.get("product_url", ""),
                    "web_price": float(primary_offer.get("price", 0)),
                    "description": primary_offer.get("description", ""),
                    "description_match_reason": desc_reason,
                    "suitability_pct": suit_pct,
                    "ann_suitability_reason": ann_reason,
                    "matched_crop": crop,
                    "matched_severity": f"{severity_percentage}% ({severity_category})",
                    "web_offers": web_offers[:3],
                }
            )
        for offer in web_offers[:3]:
            if offer not in web_listings:
                web_listings.append(offer)

    matched_products.sort(key=lambda p: (-int(p.get("suitability_pct") or 0), not bool(p.get("in_stock"))))

    # Supplement web_listings with top remaining crop-valid scraped items so multi-site comparisons stay rich
    for srow in scored_scraped:
        if len(web_listings) >= 6:
            break
        if all(w.get("product_url") != srow.get("product_url") for w in web_listings):
            web_listings.append(srow)

    # Also expose general shop products for reference
    other_shop_products = [
        {
            "fertilizer_id": item["fertilizer_id"],
            "name": item["name"],
            "category": item["category"],
            "npk_ratio": item["npk_ratio"],
            "selling_price": item["selling_price"],
            "stock_quantity": item["stock_quantity"],
            "unit": item["unit"],
            "in_stock": float(item["stock_quantity"]) > 0,
            "image_url": item.get("image_url") or DEFAULT_FALLBACK_IMAGE,
        }
        for item in inventory_items
        if item["name"] not in target_names
    ][:6]

    # If soil N is explicitly low AND plant is healthy, suggest balanced N check
    if npk_summary.get("N", "").endswith("(Low)") and is_healthy:
        soil_notes.append("Soil Health Card shows Low Nitrogen: consider split Neem Coated Urea per crop stage schedule.")
    if npk_summary.get("K", "").endswith("(Low)") and not is_viral:
        soil_notes.append("Soil Health Card shows Low Potassium: prioritizing Potash correction strengthens foliar stress tolerance.")

    # Use DB rule text if available and specific to this disease
    db_specific = next((r for r in db_recs if r.get("disease_id") is not None), None)

    inferred_display = (symptom_profile or {}).get("dominant_pattern")
    disease_label = effective_disease or (f"OpenCV Symptom Profile: {inferred_display}" if inferred_display else "Severity-Matched Crop Advisory")

    area_ctx = f" (Plot: {land_area} {land_unit})" if land_area else ""
    qty_note = (db_specific["recommended_quantity_note"] if db_specific else rule["quantity_note"]) + area_ctx

    return {
        "crop": crop,
        "disease": disease_label,
        "model_trained": model_trained,
        "fertilizer_justified": fertilizer_justified,
        "severity_percentage": severity_percentage,
        "severity_category": severity_category,
        "symptom_profile": symptom_profile or {},
        "ann_analysis": ann_result or {},
        "pest_analysis": pest_result or {},
        "agronomic_notice": (
            "Fertilizer supports plant nutrition and stress recovery matched to your crop, disease severity, and pest impact; "
            "always keep disease/pest control sprays separate from root/foliar nutrient applications."
        ),
        "severity_protocol": severity_proto,
        "nutrient_management": {
            "rationale": db_specific["nutrient_rationale"] if db_specific else rule["nutrient_rationale"],
            "application_guidance": db_specific["application_guidance"] if db_specific else rule["application_guidance"],
            "recommended_quantity_note": qty_note,
            "soil_and_stage_notes": soil_notes,
            "soil_npk_summary": npk_summary,
            "core_npk_suitability": core_npk,
            "recommended_products": matched_products,
            "web_scraped_listings": web_listings,
            "scraped_sites": sorted({w["source_site"] for w in web_listings}),
        },
        "disease_management": {
            "advice": db_specific["disease_management_advice"] if db_specific else rule["disease_management"],
            "severity_steps": severity_proto["management_steps"],
            "safety_precautions": db_specific["safety_precautions"] if db_specific else rule["safety_precautions"],
        },
        "other_shop_products": other_shop_products,
        "source_reference": db_specific["source_reference"] if db_specific else rule["source_reference"],
    }
