"""Multilingual (Telugu, Hindi, English) AI Agronomy Assistant & WhatsApp Order Helper."""

import re
from urllib.parse import quote_plus

from utils.i18n import translate_term


def build_whatsapp_order_url(
    whatsapp_digits,
    message=None,
    *,
    farmer=None,
    analysis=None,
    selected_products=None,
    lang="en",
    shop_contact=None,
):
    """Build a direct wa.me URL pre-filled with the farmer's fertilizer order to the Shop Owner."""
    digits = "".join(ch for ch in str(whatsapp_digits or "") if ch.isdigit()) or "917013639099"
    if len(digits) == 10:
        digits = f"91{digits}"

    text = (message or "").strip()
    if not text:
        shop_name = (shop_contact or {}).get("shop_name") or "GreenLeaf Agro Kendra"
        owner_name = (shop_contact or {}).get("owner_name") or "Suresh Patel"
        farmer_name = (farmer or {}).get("farmer_name") or (analysis or {}).get("farmer_name") or "Farmer"
        mobile = (farmer or {}).get("mobile_number") or (analysis or {}).get("mobile_number") or ""
        village = (farmer or {}).get("village") or (analysis or {}).get("village") or ""
        district = (farmer or {}).get("district") or (analysis or {}).get("district") or ""
        crop = (analysis or {}).get("selected_crop") or (farmer or {}).get("crop") or "Crop"

        prods = selected_products
        if prods is None and analysis:
            prods = (
                ((analysis.get("recommendation") or {}).get("nutrient_management") or {}).get("recommended_products")
                or []
            )[:3]

        subtotal = 0.0
        item_lines = []
        for idx, p in enumerate(prods or [], start=1):
            if not p.get("name"):
                continue
            rate = float(p.get("selling_price") or 0.0)
            qty = float(p.get("qty") or 1.0)
            pct = int(float(p.get("pct") or 100))
            unit = p.get("unit") or "kg"
            line_total = rate * qty
            subtotal += line_total
            item_lines.append(f"{idx}. {p.get('name')}")
            item_lines.append(f"   Need: {pct}% | Qty: {qty:g} {unit} x Rs.{rate:.2f} = Rs.{line_total:.2f}")

        header_title = (
            "CROPCARE AI - ఎరువుల ఆర్డర్ బిల్లు"
            if lang == "te"
            else ("CROPCARE AI - उर्वरक ऑर्डर बिल" if lang == "hi" else "CROPCARE AI - FERTILIZER ORDER BILL")
        )
        lines = [
            "================================",
            header_title,
            "================================",
            f"Shop      : {shop_name} (+{digits})",
            f"Owner     : {owner_name}",
            f"Farmer    : {farmer_name} ({mobile})",
            f"Village   : {village}, {district}",
            f"Crop      : {crop}",
        ]
        if analysis:
            dis = (analysis.get("recommendation") or {}).get("disease") or analysis.get("predicted_disease") or "Leaf Scan"
            lines.append(
                f"Scan Ref  : {analysis.get('analysis_code', '')} | {dis} | {analysis.get('severity_category', '')} ({analysis.get('severity_percentage', 0)}%)"
            )
        lines.append("--------------------------------")
        if item_lines:
            lines.extend(item_lines)
            gst = subtotal * 0.05
            grand = subtotal + gst
            lines.append("--------------------------------")
            lines.append(f"Subtotal   : Rs.{subtotal:.2f}")
            lines.append(f"GST (5%)   : Rs.{gst:.2f}")
            lines.append(f"Grand Total: Rs.{grand:.2f}")
        lines.append("================================")
        lines.append(
            "దయచేసి స్టాక్ మరియు డెలివరీ సమయం నిర్ధారించండి."
            if lang == "te"
            else "Please confirm stock availability & delivery time."
        )
        text = "\n".join(lines)

    return f"https://wa.me/{digits}?text={quote_plus(text)}"


def detect_query_language(text, fallback_lang="en"):
    """Detect Telugu script/phonetics or Devanagari Hindi script automatically from voice/text queries."""
    raw = (text or "").strip()
    if re.search(r"[\u0C00-\u0C7F]", raw):
        return "te"
    if re.search(r"[\u0900-\u097F]", raw):
        return "hi"
    low = raw.lower()
    if any(w in low for w in ("telugu", "eruvu", "eruvulu", "tegulu", "cheppandi", "panta", "variki", "patthi", "rythu")):
        return "te"
    if any(w in low for w in ("hindi", "khad", "fasal", "kisan", "batao")):
        return "hi"
    return fallback_lang if fallback_lang in ("en", "te", "hi") else "en"


def build_report_voice_summary(analysis, lang="te", shop_contact=None):
    """Build a clean, speakable voice/text summary of an analysis report in Telugu, Hindi, or English."""
    if not analysis:
        if lang == "te":
            return "ప్రస్తుతం మీ పంట పరీక్ష రిపోర్టులు లేవు. ముందుగా ఆకు ఫోటోను స్కాన్ చేయండి."
        if lang == "hi":
            return "अभी आपकी फसल की कोई जांच रिपोर्ट नहीं है। कृपया पहले पत्ती की फोटो स्कैन करें।"
        return "No scan report found yet. Please upload a leaf image first to get an AI diagnosis."

    rec = analysis.get("recommendation") or {}
    nutrient = rec.get("nutrient_management") or {}
    pest_info = rec.get("pest_analysis") or {}
    ann_info = rec.get("ann_analysis") or {}
    prods = nutrient.get("recommended_products") or []
    core_npk = nutrient.get("core_npk_suitability") or {}

    crop = analysis.get("selected_crop") or "Crop"
    crop_loc = translate_term(crop, lang)
    farmer_name = analysis.get("farmer_name") or ""
    sev_cat = analysis.get("severity_category") or "R1"
    sev_pct = analysis.get("severity_percentage") or 0
    sev_lbl = translate_term(analysis.get("severity_label") or "", lang)
    dis_name = analysis.get("predicted_disease") or rec.get("disease") or "OpenCV Symptom Profile"
    dis_loc = translate_term(dis_name, lang)

    top_fert_names = ", ".join(p.get("name", "") for p in prods[:3] if p.get("name"))
    shop_name = (shop_contact or {}).get("shop_name") or "GreenLeaf Agro Kendra"

    if lang == "te":
        parts = [f"నమస్కారం {farmer_name} గారు. మీ {crop_loc} పంట విశ్లేషణ రిపోర్ట్ వివరాలు ఇవి."]
        parts.append(f"ఆకు వ్యాధి తీవ్రత {sev_pct} శాతం, ఇది {sev_cat} — {sev_lbl} స్థాయిలో ఉంది.")
        parts.append(f"గుర్తించిన స్థితి: {dis_loc}.")
        if ann_info.get("predicted_pathology"):
            parts.append(
                f"న్యూరల్ నెట్‌వర్క్ (ANN) అంచనా ప్రకారం {ann_info['predicted_pathology']} "
                f"({ann_info.get('confidence_pct', 0)} శాతం విశ్వాసం)."
            )
        if pest_info.get("pest_detected") and pest_info.get("primary_pest"):
            p_loc = translate_term(pest_info["primary_pest"]["name"], "te")
            parts.append(f"పురుగుల గుర్తింపు: {p_loc} గుర్తించబడింది. వేప నూనె 3000 PPM పిచికారీ చేసి అట్ల పెట్టండి.")
        if top_fert_names:
            parts.append(f"మీ పంటకు సరిపోయే సిఫార్సు ఎరువులు: {top_fert_names}.")
        if core_npk.get("urea") and not core_npk["urea"].get("suitable"):
            parts.append("ముఖ్య గమనిక: ప్రస్తుతం ఆకు తెగులు ఉన్నందున యూరియా వాడకం తాత్కాలికంగా ఆపండి, పొటాష్ వాడండి.")
        parts.append(f"ఈ ఎరువులను నేరుగా {shop_name} షాపుకు వాట్సాప్ ఆర్డర్ పంపి తెప్పించుకోవచ్చు.")
        return " ".join(parts)

    if lang == "hi":
        parts = [f"नमस्ते {farmer_name} जी। आपकी {crop_loc} फसल जांच रिपोर्ट का विवरण इस प्रकार है।"]
        parts.append(f"रोग गंभीरता {sev_pct} प्रतिशत है, स्तर {sev_cat} — {sev_lbl} है।")
        parts.append(f"पहचानी गई स्थिति: {dis_loc}।")
        if pest_info.get("pest_detected") and pest_info.get("primary_pest"):
            p_loc = translate_term(pest_info["primary_pest"]["name"], "hi")
            parts.append(f"कीट पहचान: {p_loc} पाया गया है। नीम तेल 3000 PPM का छिड़काव करें।")
        if top_fert_names:
            parts.append(f"अनुशंसित फसल उर्वरक: {top_fert_names}।")
        if core_npk.get("urea") and not core_npk["urea"].get("suitable"):
            parts.append("महत्वपूर्ण सलाह: सक्रिय रोग के दौरान यूरिया रोकें और पोटाश का उपयोग करें।")
        parts.append(f"आप {shop_name} को व्हाट्सएप से सीधे खाद ऑर्डर भेज सकते हैं।")
        return " ".join(parts)

    parts = [f"Hello {farmer_name}. Here is your {crop} analysis report summary."]
    parts.append(f"Measured leaf severity is {sev_pct}% ({sev_cat} — {sev_lbl}) with condition {dis_name}.")
    if ann_info.get("predicted_pathology"):
        parts.append(f"Neural network pathology: {ann_info['predicted_pathology']} ({ann_info.get('confidence_pct', 0)}% confidence).")
    if pest_info.get("pest_detected") and pest_info.get("primary_pest"):
        parts.append(f"Pest detected: {pest_info['primary_pest']['name']}. Follow Neem Oil IPM steps.")
    if top_fert_names:
        parts.append(f"Recommended fertilizers: {top_fert_names}.")
    parts.append(f"You can order these directly from {shop_name} via WhatsApp.")
    return " ".join(parts)


def answer_agronomy_query(query, ui_lang="en", farmer=None, latest_analysis=None, shop_contact=None):
    """Answer farmer or shop owner AI questions with contextual crop report, pest/disease, NPK, and WhatsApp links."""
    lang = detect_query_language(query, fallback_lang=ui_lang)
    low = (query or "").strip().lower()
    crop_name = (latest_analysis or {}).get("selected_crop") or (farmer or {}).get("crop") or "Crop"
    shop = shop_contact or {
        "shop_name": "GreenLeaf Agro Kendra",
        "owner_name": "Suresh Patel",
        "whatsapp_digits": "917013639099",
        "owner_phone": "7013639099",
    }

    rec = (latest_analysis or {}).get("recommendation") or {}
    nutrient = rec.get("nutrient_management") or {}
    prods = nutrient.get("recommended_products") or []
    fert_list_str = ", ".join(f"{p['name']} (Rs.{p.get('selling_price', 0)})" for p in prods[:3] if p.get("name"))

    # Pre-built WhatsApp order URL for instant farmer-to-shop-owner ordering
    farmer_label = (farmer or {}).get("farmer_name") or "Farmer"
    village_label = (farmer or {}).get("village") or ""
    wa_msg = (
        f"Hello {shop.get('owner_name', 'Shop Owner')} ({shop.get('shop_name', '')}), "
        f"I am {farmer_label} from {village_label}. "
        f"Please pack fertilizers for {crop_name}: {fert_list_str or 'MOP Potash, Bio DAP, Neem Oil'}."
    )
    wa_url = build_whatsapp_order_url(shop.get("whatsapp_digits"), wa_msg)

    # 1. Explicit Report Summary / Read Aloud (only if not specifically asking about NPK, WhatsApp order, or pests)
    has_specific_topic = any(
        k in low
        for k in (
            "urea", "dap", "potash", "patas", "mop", "sop", "యూరియా", "డిఎపి", "పొటాష్", "यूरिया", "पोटाश",
            "whatsapp", "order", "buy", "వాట్సాప్", "ఆర్డర్", "व्हाट्सएप", "ऑर्डर",
            "pest", "insect", "worm", "పురుగు", "దోమ", "कीट",
        )
    )
    if not has_specific_topic and any(
        k in low
        for k in ("report", "result", "my crop", "summary", "రిపోర్ట్", "రిపోర్టు", "నా పంట", "వివరాలు", "చెప్పు", "ఫలితం", "रिपोर्ट", "मेरी फसल")
    ):
        reply = build_report_voice_summary(latest_analysis, lang=lang, shop_contact=shop)
        return {
            "reply": reply,
            "voice_text": reply,
            "detected_lang": lang,
            "whatsapp_order_url": wa_url if latest_analysis else "",
            "suggestions": _default_suggestions(lang),
        }

    # 2. WhatsApp Fertilizer Ordering
    if any(k in low for k in ("whatsapp", "order", "buy", "shop", "వాట్సాప్", "ఆర్డర్", "షాప్", "కొనాలి", "ఎరువులు పంప", "व्हाट्सएप", "ऑर्डर", "दुकान", "खरीद")):
        if lang == "te":
            reply = (
                f"మీ ఎరువుల ఆర్డర్‌ను నేరుగా {shop['shop_name']} ({shop['owner_name']} — {shop['owner_phone']}) "
                f"షాపు యజమాని వాట్సాప్ నంబర్‌కు పంపడానికి సిద్ధంగా ఉంది. "
                + (f"సిఫార్సు ఎరువులు: {fert_list_str}. " if fert_list_str else "")
                + "క్రింద ఉన్న 'వాట్సాప్ ఆర్డర్ పంపండి' బటన్‌ను నొక్కండి."
            )
        elif lang == "hi":
            reply = (
                f"आपका खाद ऑर्डर सीधे {shop['shop_name']} ({shop['owner_name']} — {shop['owner_phone']}) "
                f"के व्हाट्सएप पर भेजने के लिए तैयार है। नीचे दिए गए व्हाट्सएप बटन पर क्लिक करें।"
            )
        else:
            reply = (
                f"Your fertilizer order is ready for {shop['shop_name']} ({shop['owner_name']} — {shop['owner_phone']}) on WhatsApp. "
                + (f"Recommended items: {fert_list_str}. " if fert_list_str else "")
                + "Click the WhatsApp Order button below to send directly to the shop owner."
            )
        return {
            "reply": reply,
            "voice_text": reply,
            "detected_lang": lang,
            "whatsapp_order_url": wa_url,
            "suggestions": _default_suggestions(lang),
        }

    # 3. Urea / DAP / Potash Guidance
    if any(k in low for k in ("urea", "dap", "potash", "patas", "mop", "sop", "యూరియా", "డిఎపి", "పొటాష్", "నత్రజని", "यूरिया", "पोटाश")):
        core_npk = nutrient.get("core_npk_suitability") or {}
        if lang == "te":
            u_state = "వాడవచ్చు (ఆరోగ్యకరమైన పంటకు మాత్రమే)" if (core_npk.get("urea") or {}).get("suitable") else "ప్రస్తుతం యూరియా ఆపండి (తెగులు/పురుగు ఉధృతిని పెంచుతుంది)"
            d_state = "వేర్ల బలం & ప్రారంభ దశకు DAP అనుకూలం" if (core_npk.get("dap", {}).get("suitable", True)) else "ప్రారంభ దశలోనే DAP వేయాలి"
            reply = (
                f"యూరియా, DAP & పొటాష్ సలహా ({translate_term(crop_name, 'te')}): "
                f"1) యూరియా: {u_state}. "
                f"2) DAP: {d_state} — జింక్ సల్ఫేట్‌తో కలిపి వేయకండి. "
                f"3) పొటాష్ (MOP / SOP): ఆకు కణాలను గట్టిపరచి తెగులు మరియు పురుగుల తట్టుకునే శక్తిని ఇస్తుంది — ఖచ్చితంగా అనుకూలం."
            )
        elif lang == "hi":
            reply = (
                f"यूरिया, DAP एवं पोटाश सलाह ({translate_term(crop_name, 'hi')}): "
                "रोग या रस चूसक कीट होने पर यूरिया रोकें; शुरुआती जड़ विकास हेतु DAP उपयोगी है (जिंक के साथ न मिलाएं); "
                "तथा पोटाश (MOP/SOP) रोग प्रतिरोधक क्षमता बढ़ाने के लिए सबसे उपयुक्त है।"
            )
        else:
            reply = (
                f"Urea, DAP & Potash Guide for {crop_name}: "
                "Avoid heavy Urea during active fungal blight/blast or sucking pests; apply DAP at root/early establishment stages "
                "(separate from Zinc); apply Potash (MOP/SOP) across R1–R4 to fortify leaf cell walls and boost recovery."
            )
        return {
            "reply": reply,
            "voice_text": reply,
            "detected_lang": lang,
            "whatsapp_order_url": wa_url,
            "suggestions": _default_suggestions(lang),
        }

    # 4. Crop-Specific Disease & Pest Advisory (Paddy / Cotton / Tomato / Maize / Pest keywords)
    if any(k in low for k in ("paddy", "rice", "వరి", "ధాన్యం", "అగ్గి", "సుడిదోమ", "धान", "blast")):
        if lang == "te":
            reply = (
                "వరి పంట సలహా: అగ్గి తెగులు (Rice Blast) లేదా గోధుమ మచ్చ ఉంటే యూరియా పూర్తిగా నిలిపివేయండి. "
                "Utkarsh Silfert (సిలికాన్ + పొటాష్) లేదా OSA-2 ఆర్థోసిలిసిక్ ఆమ్లం మరియు MOP పొటాష్ వాడండి. "
                "సుడిదోమ (BPH) కనిపిస్తే పొలంలో నీరు 3 రోజులు తీసివేసి, వేప నూనె 3000 PPM పిచికారీ చేయండి."
            )
        elif lang == "hi":
            reply = (
                "धान फसल सलाह: ब्लास्ट या ब्राउन स्पॉट में यूरिया बंद करें। सिलिकॉन + पोटाश (Silfert/OSA-2) और जिंक सल्फेट दें। "
                "भूरा फुदका (BPH) के लिए पानी निकालें और नीम तेल 3000 PPM छिड़कें।"
            )
        else:
            reply = (
                "Paddy Advisory: Halt Urea during Rice Blast or Brown Spot. Apply Silicon + Potash (Utkarsh Silfert / OSA-2) and Muriate of Potash; "
                "for Brown Planthopper, drain water for 3 days and spray Neem Oil 3000 PPM."
            )
        return {
            "reply": reply,
            "voice_text": reply,
            "detected_lang": lang,
            "whatsapp_order_url": wa_url,
            "suggestions": _default_suggestions(lang),
        }

    if any(k in low for k in ("cotton", "పత్తి", "తెల్లదోమ", "కాయతొలుచు", "కాయ", "bollworm", "whitefly", "कपास")):
        if lang == "te":
            reply = (
                "పత్తి పంట సలహా: ఆకు ఎరుపు, తెగులు మరియు కాయ రాలకుండా Multiplex BT Cotton సూక్ష్మపోషకాలు, "
                "Tata Solubor బోరాన్ 20%, మరియు Utkarsh Huminoz-98 వాడండి. "
                "తెల్లదోమ లేదా కాయతొలుచు పురుగు కనిపిస్తే ఎకరాకు 10 పసుపు అట్టలు పెట్టి, 3000 PPM వేప నూనె మరియు వేప పిండి వాడండి."
            )
        elif lang == "hi":
            reply = (
                "कपास फसल सलाह: लाल पट्टी व बॉल झड़ने से रोकने के लिए Multiplex BT Cotton सूक्ष्म पोषक तत्व, टाटा सोलूबोर बोरोन 20% और ह्यूमिनोज-98 दें। "
                "सफेद मक्खी व सुंडी नियंत्रण हेतु पीले चिपचिपे ट्रैप और नीम तेल 3000 PPM का उपयोग करें।"
            )
        else:
            reply = (
                "Cotton Advisory: Apply Multiplex BT Cotton Micronutrient, Tata Solubor Boron 20%, and Utkarsh Huminoz-98. "
                "For Whitefly/Bollworm pests, set 10 yellow sticky traps/acre and spray Neem Oil 3000 PPM."
            )
        return {
            "reply": reply,
            "voice_text": reply,
            "detected_lang": lang,
            "whatsapp_order_url": wa_url,
            "suggestions": _default_suggestions(lang),
        }

    if any(k in low for k in ("pest", "insect", "worm", "mite", "aphid", "పురుగు", "దోమ", "పేను", "నల్లి", "కీట", "कीट", "इल्ली")):
        if lang == "te":
            reply = (
                "పురుగుల సమగ్ర నివారణ (IPM): ఆకుపై రంధ్రాలు, సొరంగాలు లేదా రసం పీల్చే దోమలు ఉంటే "
                "పసుపు/నీలం అట్టలు (Yellow/Blue Sticky Traps) పెట్టండి, సాయంత్రం వేళ చల్లగా ఉన్నప్పుడు వేప నూనె (Neem Oil 1500/3000 PPM) పిచికారీ చేయండి, "
                "మరియు మొక్క కోలుకోవడానికి పొటాష్ + సముద్రపు నాచు (Zymoz Seaweed) + వేప పిండి వాడండి."
            )
        elif lang == "hi":
            reply = (
                "समेकित कीट प्रबंधन (IPM): पत्तियों में छेद, सुरंग या रस चूसने वाले कीट दिखने पर पीले/नीले चिपचिपे ट्रैप लगाएं, "
                "नीम तेल (1500/3000 PPM) का छिड़काव करें और पोटाश व नीम खली का उपयोग करें।"
            )
        else:
            reply = (
                "Integrated Pest Management: Deploy yellow/blue sticky or pheromone traps, apply cold-pressed Neem Oil 3000 PPM on leaf undersides, "
                "halt Urea nitrogen surges, and apply Potash + Neem Cake + Seaweed extract for rapid foliage recovery."
            )
        return {
            "reply": reply,
            "voice_text": reply,
            "detected_lang": lang,
            "whatsapp_order_url": wa_url,
            "suggestions": _default_suggestions(lang),
        }

    # 5. General / Fertilizer Overview with Farmer Context
    if lang == "te":
        reply = (
            f"నమస్కారం! నేను మీ CropCare AI తెలుగు వాయిస్ & వ్యవసాయ సహాయకుడిని. "
            + (f"మీ తాజా {translate_term(crop_name, 'te')} పంటకు సిఫార్సు చేసిన ఎరువులు: {fert_list_str}. " if fert_list_str else "")
            + "మీరు మైక్ బటన్ నొక్కి తెలుగులో మీ పంట రిపోర్ట్, యూరియా/DAP/పొటాష్ వాడకం, పురుగుల మందులు లేదా షాపుకు వాట్సాప్ ఆర్డర్ గురించి అడగవచ్చు."
        )
    elif lang == "hi":
        reply = (
            f"नमस्ते! मैं आपका CropCare AI कृषि सहायक हूँ। "
            + (f"आपकी {translate_term(crop_name, 'hi')} फसल के लिए मुख्य उर्वरक: {fert_list_str}। " if fert_list_str else "")
            + "आप अपनी रिपोर्ट, यूरिया/DAP/पोटाश, कीट नियंत्रण या व्हाट्सएप खाद ऑर्डर के बारे में पूछ सकते हैं।"
        )
    else:
        reply = (
            f"Hello! I am your CropCare AI Assistant. "
            + (f"Top matched fertilizers for {crop_name}: {fert_list_str}. " if fert_list_str else "")
            + "You can ask in English, Telugu (తెలుగు), or Hindi about your scan report, Urea/DAP/Potash suitability, pests, or ordering on WhatsApp."
        )

    return {
        "reply": reply,
        "voice_text": reply,
        "detected_lang": lang,
        "whatsapp_order_url": wa_url if (latest_analysis or farmer) else "",
        "suggestions": _default_suggestions(lang),
    }


def _default_suggestions(lang):
    if lang == "te":
        return [
            "నా పంట రిపోర్ట్ తెలుగులో చెప్పు",
            "యూరియా, DAP, పొటాష్ ఎప్పుడు వేయాలి?",
            "పురుగుల నివారణ & ఎరువులు చెప్పండి",
            "షాపుకు వాట్సాప్ ఆర్డర్ పంపండి",
        ]
    if lang == "hi":
        return [
            "मेरी फसल की रिपोर्ट बताएं",
            "यूरिया, DAP और पोटाश कब डालें?",
            "कीट प्रबंधन और खाद बताएं",
            "दुकानदार को व्हाट्सएप ऑर्डर भेजें",
        ]
    return [
        "Explain my latest crop report",
        "When should I apply Urea, DAP & Potash?",
        "Pest management & Neem fertilizers",
        "Order recommended fertilizers on WhatsApp",
    ]
