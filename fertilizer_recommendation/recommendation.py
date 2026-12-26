"""Rule-based agronomic fertilizer and disease management recommendation engine."""

from database.db import db_session
from database.models import list_shop_inventory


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
        "action_summary": "CRITICAL WARNING: Severe canopy damage (>75%). Consult an agricultural expert / Krishi Vigyan Kendra (KVK) immediately before applying any inputs.",
        "management_steps": [
            "CRITICAL ADVISORY: Do not purchase or apply unverified fertilizer mixes expecting recovery at >75% leaf necrosis.",
            "Contact your district Agricultural Officer or Krishi Vigyan Kendra (KVK) specialist immediately for on-field assessment.",
            "Evaluate whether severely damaged plants should be rogued and safely destroyed to protect adjacent healthy crops.",
            "Plan soil solarization, organic matter restoration, and crop rotation with tolerant cultivars for the next season.",
        ],
        "expert_escalation": True,
    },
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
):
    """
    Generate separated Disease Treatment and Nutrient/Fertilizer Guidance
    using verified agronomic rules, SQLite recommendations, and live shop inventory.
    """
    severity_proto = SEVERITY_PROTOCOLS.get(severity_category, SEVERITY_PROTOCOLS["R1"])
    soil_notes, npk_summary = _evaluate_soil_context(soil_type, crop_growth_stage, soil_nutrients)

    # Check if disease is known/predicted or pending AI model training
    effective_disease = disease_name
    is_viral = bool(effective_disease and "virus" in effective_disease.lower())
    is_healthy = bool(effective_disease and effective_disease.lower() == "healthy")

    # Select rule profile
    rule = None
    if effective_disease:
        rule = DISEASE_AGRONOMIC_RULES.get(effective_disease)
        if not rule:
            # Generic pathogen-aware rule when disease exists in DB but not special-cased above
            if is_viral:
                rule = DISEASE_AGRONOMIC_RULES["Yellow Leaf Curl Virus"]
            elif "bacterial" in effective_disease.lower():
                rule = DISEASE_AGRONOMIC_RULES["Bacterial Leaf Blight"]
            elif "blight" in effective_disease.lower() or "rust" in effective_disease.lower() or "spot" in effective_disease.lower() or "mold" in effective_disease.lower() or "sigatoka" in effective_disease.lower():
                rule = {
                    "fertilizer_justified": True,
                    "recommended_names": ["Sulphate of Potash (SOP)" if crop in ("Tomato", "Banana") else "Muriate of Potash (MOP)"],
                    "nutrient_rationale": f"Balanced potassium supports foliar tissue resilience in {crop}, while avoiding excess nitrogen that accelerates fungal/foliar spread.",
                    "disease_management": "Remove heavily infected leaves, ensure canopy ventilation and drainage, and consult your local KVK for approved fungicide scheduling.",
                    "application_guidance": "Apply Potash ONLY if soil test / Soil Health Card indicates low or medium Potassium; keep disease spray and nutrient feeding separate.",
                    "quantity_note": "Strictly follow Soil Health Card / State Agricultural University rates; no arbitrary dosage.",
                    "safety_precautions": "Wear gloves and mask during crop protection sprays; wash hands thoroughly.",
                    "source_reference": "ICAR / State Agricultural University Integrated Crop Management",
                }
            elif "mite" in effective_disease.lower():
                rule = {
                    "fertilizer_justified": False,
                    "recommended_names": [],
                    "nutrient_rationale": "Spider mite infestation is an arthropod pest issue, not a nutrient deficiency; fertilizers will not control mites.",
                    "disease_management": "Maintain adequate soil moisture, avoid dusty conditions, conserve predatory mites, and consult KVK for approved acaricide guidance.",
                    "application_guidance": "Avoid excessive nitrogen which creates tender mite-attracting foliage.",
                    "quantity_note": "No curative fertilizer dosage for pest/mite infestation.",
                    "safety_precautions": "Follow label safety intervals before vegetable harvesting.",
                    "source_reference": "ICAR-IIHR Tomato Pest Management Advisory",
                }

    if not effective_disease:
        # AI model untrained and no manual disease specified -> give deterministic severity + soil/stage guidance
        rule = {
            "fertilizer_justified": severity_category in ("R1",) and False,
            "recommended_names": ["Enriched Vermicompost / Organic Manure"] if severity_category == "R1" else [],
            "nutrient_rationale": (
                "Automated disease classification is awaiting a trained CNN model. "
                "Because fertilizer is not a cure for plant diseases, only general soil-health support is shown until the specific pathogen is confirmed."
            ),
            "disease_management": (
                f"Severity analysis measured {severity_percentage}% symptomatic leaf area ({severity_proto['title']}). "
                "Follow the severity-tier management protocol below and consult an agricultural specialist for pathogen confirmation."
            ),
            "application_guidance": "Confirm pathogen type (fungal, bacterial, viral, or nutrient deficiency) before applying targeted fertilizers.",
            "quantity_note": "Refer to farmer's Soil Health Card; do not guess fertilizer or pesticide quantities.",
            "safety_precautions": "Keep plant protection products separate from fertilizers and store out of children's reach.",
            "source_reference": "ICAR / KVK Evidence-Based Agronomy Protocol",
        }

    # Check DB rules for any admin-maintained overrides or additions
    db_recs = _fetch_db_recommendations(crop, effective_disease, severity_category, db_path=db_path)

    # For R4 Critical Severity (>75%), never promote heavy fertilizer purchase as a cure
    fertilizer_justified = bool(rule["fertilizer_justified"])
    if severity_category == "R4" and not is_healthy:
        fertilizer_justified = False

    # Match recommended fertilizer names with live shop inventory
    inventory_items = list_shop_inventory(shop_owner_id=shop_owner_id, db_path=db_path)
    inv_by_name = {item["name"]: item for item in inventory_items}

    target_names = list(rule.get("recommended_names", []))
    for rec in db_recs:
        if rec.get("fertilizer_name") and rec["fertilizer_name"] not in target_names and fertilizer_justified:
            target_names.append(rec["fertilizer_name"])

    matched_products = []
    if fertilizer_justified or (is_healthy and target_names):
        for fname in target_names:
            prod = inv_by_name.get(fname)
            if prod:
                matched_products.append(
                    {
                        "fertilizer_id": prod["fertilizer_id"],
                        "name": prod["name"],
                        "category": prod["category"],
                        "npk_ratio": prod["npk_ratio"],
                        "nutrients": prod["nutrients"],
                        "formulation": prod["formulation"],
                        "unit": prod["unit"],
                        "selling_price": prod["selling_price"],
                        "stock_quantity": prod["stock_quantity"],
                        "in_stock": float(prod["stock_quantity"]) > 0,
                        "application_notes": prod.get("application_notes") or rule["application_guidance"],
                    }
                )

    # Also expose general shop products for reference (marked whether currently recommended)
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

    return {
        "crop": crop,
        "disease": effective_disease or "Unclassified (AI Model Untrained)",
        "model_trained": model_trained,
        "fertilizer_justified": fertilizer_justified,
        "agronomic_notice": (
            "Fertilizer supports plant nutrition and tolerance ONLY — it is not a direct cure for fungal, bacterial, or viral plant diseases. "
            "Disease treatment and nutrient management are intentionally separated below."
        ),
        "severity_protocol": severity_proto,
        "nutrient_management": {
            "rationale": db_specific["nutrient_rationale"] if db_specific else rule["nutrient_rationale"],
            "application_guidance": db_specific["application_guidance"] if db_specific else rule["application_guidance"],
            "recommended_quantity_note": db_specific["recommended_quantity_note"] if db_specific else rule["quantity_note"],
            "soil_and_stage_notes": soil_notes,
            "soil_npk_summary": npk_summary,
            "recommended_products": matched_products,
        },
        "disease_management": {
            "advice": db_specific["disease_management_advice"] if db_specific else rule["disease_management"],
            "severity_steps": severity_proto["management_steps"],
            "safety_precautions": db_specific["safety_precautions"] if db_specific else rule["safety_precautions"],
        },
        "other_shop_products": other_shop_products,
        "source_reference": db_specific["source_reference"] if db_specific else rule["source_reference"],
    }
