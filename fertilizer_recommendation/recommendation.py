"""Rule-based agronomic fertilizer and disease management recommendation engine."""

from database.db import db_session
from database.models import list_scraped_fertilizers, list_shop_inventory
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
CROP_SEVERITY_FERTILIZERS = {
    "Tomato": {
        "R1": ["Sulphate of Potash (SOP)", "NPK 19-19-19 (Water Soluble)", "Calcium Nitrate"],
        "R2": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Enriched Vermicompost / Organic Manure"],
        "R3": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Calcium Nitrate", "Sulphate of Potash (SOP)"],
    },
    "Paddy/Rice": {
        "R1": ["Zinc Sulphate Monohydrate (33% Zn)", "Muriate of Potash (MOP)", "NPK 19-19-19 (Water Soluble)"],
        "R2": ["Muriate of Potash (MOP)", "Zinc Sulphate Monohydrate (33% Zn)", "Single Super Phosphate (SSP)"],
        "R3": ["Muriate of Potash (MOP)", "Zinc Sulphate Monohydrate (33% Zn)", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)", "Zinc Sulphate Monohydrate (33% Zn)"],
    },
    "Maize": {
        "R1": ["NPK 19-19-19 (Water Soluble)", "Zinc Sulphate Monohydrate (33% Zn)", "Muriate of Potash (MOP)"],
        "R2": ["Muriate of Potash (MOP)", "Zinc Sulphate Monohydrate (33% Zn)", "NPK 13-0-45 (Potassium Nitrate)"],
        "R3": ["Sulphate of Potash (SOP)", "Zinc Sulphate Monohydrate (33% Zn)", "Muriate of Potash (MOP)"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)", "Muriate of Potash (MOP)"],
    },
    "Banana": {
        "R1": ["Sulphate of Potash (SOP)", "NPK 13-0-45 (Potassium Nitrate)", "Enriched Vermicompost / Organic Manure"],
        "R2": ["Sulphate of Potash (SOP)", "Muriate of Potash (MOP)", "Calcium Nitrate"],
        "R3": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Sulphate of Potash (SOP)", "Single Super Phosphate (SSP)"],
    },
    "_fruits": {
        "R1": ["Sulphate of Potash (SOP)", "NPK 13-0-45 (Potassium Nitrate)", "Calcium Nitrate"],
        "R2": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Enriched Vermicompost / Organic Manure"],
        "R3": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Sulphate of Potash (SOP)", "Single Super Phosphate (SSP)"],
    },
    "_vegetables": {
        "R1": ["NPK 19-19-19 (Water Soluble)", "Sulphate of Potash (SOP)", "Calcium Nitrate"],
        "R2": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Zinc Sulphate Monohydrate (33% Zn)"],
        "R3": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Calcium Nitrate", "Sulphate of Potash (SOP)"],
    },
    "_cereals": {
        "R1": ["Zinc Sulphate Monohydrate (33% Zn)", "Muriate of Potash (MOP)", "NPK 19-19-19 (Water Soluble)"],
        "R2": ["Muriate of Potash (MOP)", "Zinc Sulphate Monohydrate (33% Zn)", "Single Super Phosphate (SSP)"],
        "R3": ["Muriate of Potash (MOP)", "Zinc Sulphate Monohydrate (33% Zn)", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)", "Zinc Sulphate Monohydrate (33% Zn)"],
    },
    "_oilseeds_fiber": {
        "R1": ["NPK 19-19-19 (Water Soluble)", "Muriate of Potash (MOP)", "Single Super Phosphate (SSP)"],
        "R2": ["Sulphate of Potash (SOP)", "Zinc Sulphate Monohydrate (33% Zn)", "Single Super Phosphate (SSP)"],
        "R3": ["Muriate of Potash (MOP)", "Sulphate of Potash (SOP)", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)", "Muriate of Potash (MOP)"],
    },
    "_default": {
        "R1": ["NPK 19-19-19 (Water Soluble)", "Sulphate of Potash (SOP)", "Enriched Vermicompost / Organic Manure"],
        "R2": ["Sulphate of Potash (SOP)", "Calcium Nitrate", "Zinc Sulphate Monohydrate (33% Zn)"],
        "R3": ["Sulphate of Potash (SOP)", "Zinc Sulphate Monohydrate (33% Zn)", "Enriched Vermicompost / Organic Manure"],
        "R4": ["Enriched Vermicompost / Organic Manure", "Single Super Phosphate (SSP)", "Sulphate of Potash (SOP)"],
    },
}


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

    target_names = _select_percentage_fertilizers(
        crop=crop,
        severity_category=severity_category,
        rule_names=rule.get("recommended_names", []),
        is_healthy=is_healthy,
    )
    for rec in db_recs:
        fname = rec.get("fertilizer_name")
        if fname and fname not in target_names:
            if not is_healthy and "Urea" in fname and severity_category in ("R2", "R3", "R4"):
                continue
            target_names.append(fname)

    # Load web-scraped product listings (images, multi-site prices, URLs) for the matched fertilizers
    scraped_rows = list_scraped_fertilizers(fertilizer_keys=target_names, db_path=db_path)
    scraped_by_key = {}
    for srow in scraped_rows:
        scraped_by_key.setdefault(srow["fertilizer_key"], []).append(srow)
    image_fallbacks = get_fertilizer_image_map()

    matched_products = []
    web_listings = []
    for fname in target_names:
        prod = inv_by_name.get(fname)
        web_offers = scraped_by_key.get(fname, [])
        primary_offer = web_offers[0] if web_offers else {}
        img_url = (
            (prod or {}).get("image_url")
            or primary_offer.get("image_url")
            or image_fallbacks.get(fname)
            or DEFAULT_FALLBACK_IMAGE
        )
        if img_url == DEFAULT_FALLBACK_IMAGE and primary_offer.get("image_url"):
            img_url = primary_offer["image_url"]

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
                    "matched_crop": crop,
                    "matched_severity": f"{severity_percentage}% ({severity_category})",
                    "web_offers": web_offers[:3],
                }
            )
        elif primary_offer:
            matched_products.append(
                {
                    "fertilizer_id": None,
                    "name": fname,
                    "category": "Web-Scraped Match",
                    "npk_ratio": primary_offer.get("npk_ratio", "-"),
                    "nutrients": primary_offer.get("product_title", fname),
                    "formulation": "Standard",
                    "unit": primary_offer.get("unit_label", "1 kg"),
                    "selling_price": float(primary_offer.get("price", 0)),
                    "stock_quantity": 0,
                    "in_stock": False,
                    "application_notes": rule["application_guidance"],
                    "image_url": img_url,
                    "source_site": primary_offer.get("source_site", "Agri Marketplace"),
                    "source_url": primary_offer.get("product_url", ""),
                    "web_price": float(primary_offer.get("price", 0)),
                    "matched_crop": crop,
                    "matched_severity": f"{severity_percentage}% ({severity_category})",
                    "web_offers": web_offers[:3],
                }
            )
        for offer in web_offers[:3]:
            web_listings.append(offer)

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

    return {
        "crop": crop,
        "disease": disease_label,
        "model_trained": model_trained,
        "fertilizer_justified": fertilizer_justified,
        "severity_percentage": severity_percentage,
        "severity_category": severity_category,
        "symptom_profile": symptom_profile or {},
        "agronomic_notice": (
            "Fertilizer supports plant nutrition and stress recovery matched to your crop and disease severity percentage; "
            "always keep disease-control sprays separate from root/foliar nutrient applications."
        ),
        "severity_protocol": severity_proto,
        "nutrient_management": {
            "rationale": db_specific["nutrient_rationale"] if db_specific else rule["nutrient_rationale"],
            "application_guidance": db_specific["application_guidance"] if db_specific else rule["application_guidance"],
            "recommended_quantity_note": db_specific["recommended_quantity_note"] if db_specific else rule["quantity_note"],
            "soil_and_stage_notes": soil_notes,
            "soil_npk_summary": npk_summary,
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
