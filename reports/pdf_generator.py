"""Professional PDF agricultural analysis report generator using ReportLab."""

import os
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import Config
from storage.blob_storage import ensure_local_copy


DARK_GREEN = colors.HexColor("#1B5E20")
MED_GREEN = colors.HexColor("#2E7D32")
LIGHT_GREEN = colors.HexColor("#E8F5E9")
BORDER_GREEN = colors.HexColor("#A5D6A7")
DARK_TEXT = colors.HexColor("#1E293B")
MUTED_TEXT = colors.HexColor("#475569")
WARN_BG = colors.HexColor("#FEF3C7")
DANGER_BG = colors.HexColor("#FEE2E2")


def _safe_image(path, width=2.2 * inch, height=1.75 * inch):
    """Return a ReportLab Image flowable if the path or cloud URL is readable, else a fallback Paragraph."""
    local_path = ensure_local_copy(path, temp_dir=Config.UPLOAD_FOLDER)
    if local_path and os.path.isfile(local_path):
        try:
            return RLImage(local_path, width=width, height=height, kind="proportional")
        except Exception:
            pass
    styles = getSampleStyleSheet()
    return Paragraph("<i>Image unavailable</i>", styles["Normal"])


def generate_analysis_pdf(analysis_record, output_dir=None):
    """
    Create a comprehensive PDF diagnostic & fertilizer recommendation report
    and return its absolute file path.
    """
    save_dir = output_dir or Config.REPORT_FOLDER
    os.makedirs(save_dir, exist_ok=True)

    code = analysis_record["analysis_code"]
    filename = f"{code}_Report.pdf"
    pdf_path = os.path.join(save_dir, filename)

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=32,
        leftMargin=32,
        topMargin=28,
        bottomMargin=28,
        title=f"Plant Disease Diagnostic Report - {code}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AgriTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.white,
        leading=20,
    )
    subtitle_style = ParagraphStyle(
        "AgriSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#DCFCE7"),
        leading=12,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=DARK_GREEN,
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyClean",
        parent=styles["Normal"],
        fontSize=9.2,
        textColor=DARK_TEXT,
        leading=13,
    )
    small_style = ParagraphStyle(
        "SmallClean",
        parent=styles["Normal"],
        fontSize=8.2,
        textColor=MUTED_TEXT,
        leading=11,
    )

    elements = []

    # 1. Banner Header
    generated_ts = str(analysis_record.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    header_table = Table(
        [
            [
                Paragraph("CropCare AI — Plant Disease & Severity Diagnostic Report", title_style),
                Paragraph(f"<b>Report ID:</b> {code}<br/><b>Date:</b> {generated_ts}", subtitle_style),
            ],
            [
                Paragraph("AI-Based Plant Disease Detection, OpenCV Severity Analysis & Fertilizer Advisory", subtitle_style),
                "",
            ],
        ],
        colWidths=[4.7 * inch, 2.5 * inch],
    )
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), DARK_GREEN),
                ("SPAN", (0, 1), (1, 1)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(header_table)
    elements.append(Spacer(1, 10))

    # 2. Farmer & Crop Profile
    elements.append(Paragraph("1. Farmer & Field Profile", section_style))
    farmer_data = [
        ["Farmer Name:", analysis_record.get("farmer_name", "-"), "Mobile Number:", analysis_record.get("mobile_number", "-")],
        ["Village / District:", f"{analysis_record.get('village', '-')}, {analysis_record.get('district', '-')}", "State:", analysis_record.get("state", "-")],
        ["Selected Crop:", analysis_record.get("selected_crop", "-"), "Land Area:", f"{analysis_record.get('land_area', '-')} {analysis_record.get('land_unit', 'Acres')}"],
        ["Soil Type:", analysis_record.get("soil_type", "-"), "Growth Stage:", analysis_record.get("crop_growth_stage", "-")],
    ]
    farmer_table = Table(farmer_data, colWidths=[1.35 * inch, 2.25 * inch, 1.35 * inch, 2.25 * inch])
    farmer_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_GREEN),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_GREEN),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(farmer_table)
    elements.append(Spacer(1, 8))

    # 3. AI Disease Prediction & OpenCV Severity Results
    elements.append(Paragraph("2. Disease Classification & Leaf Severity Analysis", section_style))

    model_status = analysis_record.get("model_status", "untrained")
    if model_status == "trained" and analysis_record.get("predicted_disease"):
        pred_text = analysis_record["predicted_disease"]
        conf_text = f"{analysis_record.get('confidence_score', 0):.2f}%"
    else:
        pred_text = (
            f"{analysis_record.get('predicted_disease')} (Manual Observation)"
            if analysis_record.get("predicted_disease")
            else "Pending (Trained CNN Weights Unavailable)"
        )
        conf_text = "N/A (Model Untrained)"

    sev_cat = analysis_record.get("severity_category", "R1")
    sev_pct = analysis_record.get("severity_percentage", 0.0)
    sev_label = analysis_record.get("severity_label", "Low Severity")
    rec_top = analysis_record.get("recommendation") or {}
    sym_prof = rec_top.get("symptom_profile") or {}
    ann_prof = rec_top.get("ann_analysis") or {}
    pattern_text = sym_prof.get("dominant_pattern") or rec_top.get("disease") or pred_text
    ann_text = (
        f"{ann_prof.get('predicted_pathology')} ({ann_prof.get('confidence_pct')}% — {ann_prof.get('architecture')})"
        if ann_prof.get("predicted_pathology")
        else "OpenCV Lesion Profile"
    )

    diag_data = [
        ["AI Model Status:", "Trained MobileNetV2 CNN + ANN" if model_status == "trained" else "Multi-Crop OpenCV + 14-24-12-7 ANN", "Crop Identified:", analysis_record.get("selected_crop") or analysis_record.get("predicted_crop")],
        ["Condition / Disease:", pred_text, "Confidence Score:", conf_text],
        ["ANN Pathology Engine:", ann_text, "Lesion Spot Count:", f"{sym_prof.get('lesion_count', 0)} contour(s)"],
        ["Visual Symptom Pattern:", pattern_text, "Leaf Area / Infected:", f"{analysis_record.get('total_leaf_area_px', 0):,} / {analysis_record.get('infected_leaf_area_px', 0):,} px"],
        ["Disease Severity (%):", f"{sev_pct:.2f}%", "Severity Category:", f"{sev_cat} — {sev_label}"],
    ]
    diag_table = Table(diag_data, colWidths=[1.45 * inch, 2.15 * inch, 1.45 * inch, 2.15 * inch])
    sev_bg = DANGER_BG if sev_cat == "R4" else (WARN_BG if sev_cat in ("R2", "R3") else LIGHT_GREEN)
    diag_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_GREEN),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_GREEN),
                ("BACKGROUND", (3, 4), (3, 4), sev_bg),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 4), (3, 4), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.6),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(diag_table)
    elements.append(Spacer(1, 8))

    # 4. Visual Inspection Images (Full 4-Stage CNN & Computer Vision Pipeline)
    elements.append(Paragraph("3. CNN & Computer Vision Processing Evidence (4 Processed Images)", section_style))
    cnn_vis = (analysis_record.get("recommendation") or {}).get("cnn_visuals") or {}
    stage2_img = cnn_vis.get("cnn_input_image_path") or analysis_record.get("preprocessed_image_path")
    stage4_img = cnn_vis.get("cnn_gradcam_path") or analysis_record.get("highlighted_disease_path")
    img_table = Table(
        [
            [
                _safe_image(analysis_record.get("original_image_path"), width=2.9 * inch, height=1.7 * inch),
                _safe_image(stage2_img, width=2.9 * inch, height=1.7 * inch),
            ],
            [
                Paragraph("<b>1. Original Uploaded Image</b>", small_style),
                Paragraph("<b>2. CNN Preprocessed / Enhanced Leaf</b>", small_style),
            ],
            [
                _safe_image(analysis_record.get("segmented_leaf_path"), width=2.9 * inch, height=1.7 * inch),
                _safe_image(stage4_img, width=2.9 * inch, height=1.7 * inch),
            ],
            [
                Paragraph("<b>3. Segmented Leaf Boundary</b>", small_style),
                Paragraph("<b>4. Highlighted Infected Region / CNN Map</b>", small_style),
            ],
        ],
        colWidths=[3.6 * inch, 3.6 * inch],
    )
    img_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(img_table)
    elements.append(Spacer(1, 8))

    # 5. Fertilizer Recommendations & Disease Management Guidance
    rec = analysis_record.get("recommendation") or {}
    nutrient_mgmt = rec.get("nutrient_management") or {}
    disease_mgmt = rec.get("disease_management") or {}
    sev_proto = rec.get("severity_protocol") or {}

    elements.append(Paragraph("4. Nutrient & Fertilizer Recommendations (Separated from Disease Cure)", section_style))
    elements.append(Paragraph(f"<i>Note: {rec.get('agronomic_notice', '')}</i>", small_style))
    elements.append(Spacer(1, 4))
    elements.append(Paragraph(f"<b>Agronomic Rationale:</b> {nutrient_mgmt.get('rationale', '-')}", body_style))
    elements.append(Paragraph(f"<b>Application Guidance:</b> {nutrient_mgmt.get('application_guidance', '-')}", body_style))
    elements.append(Paragraph(f"<b>Dosage / Quantity Reference:</b> {nutrient_mgmt.get('recommended_quantity_note', '-')}", body_style))
    core_npk_pdf = nutrient_mgmt.get("core_npk_suitability") or {}
    if core_npk_pdf:
        u_inf = core_npk_pdf.get("urea") or {}
        d_inf = core_npk_pdf.get("dap") or {}
        p_inf = core_npk_pdf.get("potash") or {}
        elements.append(
            Paragraph(
                f"<b>Urea / DAP / Potash Suitability:</b> "
                f"Urea: {u_inf.get('status', '-')}; DAP: {d_inf.get('status', '-')}; Potash: {p_inf.get('status', '-')}.",
                body_style,
            )
        )

    products = nutrient_mgmt.get("recommended_products") or []
    if products:
        elements.append(Spacer(1, 4))
        prod_rows = [["Fertilizer & Crop/Severity Match", "NPK", "Source Website", "Shop Stock", "Price (INR)"]]
        for p in products:
            prod_rows.append(
                [
                    Paragraph(
                        f"<b>{p.get('name', '-')}</b> ({p.get('suitability_pct', 75)}% AI Match)<br/>"
                        f"<font size=7 color='#475569'>{p.get('category', '-')} | {p.get('ann_suitability_reason') or p.get('matched_crop', '-')}</font>",
                        small_style,
                    ),
                    p.get("npk_ratio", "-"),
                    p.get("source_site", "Shop Catalog"),
                    f"{p.get('stock_quantity', 0)} {p.get('unit', 'kg')}",
                    f"INR {float(p.get('selling_price', 0)):.2f}",
                ]
            )
        prod_table = Table(prod_rows, colWidths=[2.65 * inch, 1.05 * inch, 1.3 * inch, 1.05 * inch, 1.15 * inch])
        prod_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), MED_GREEN),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        elements.append(prod_table)
    else:
        elements.append(Paragraph("<b>Recommended Products:</b> Balanced soil/root support advised per Soil Health Card.", body_style))

    elements.append(Spacer(1, 8))
    elements.append(Paragraph("5. Disease Management & Safety Protocol", section_style))
    elements.append(Paragraph(f"<b>Severity Action Tier:</b> {sev_proto.get('title', sev_cat)} — {sev_proto.get('action_summary', '')}", body_style))
    elements.append(Paragraph(f"<b>Disease Control Advice:</b> {disease_mgmt.get('advice', '-')}", body_style))
    for step in disease_mgmt.get("severity_steps", []):
        elements.append(Paragraph(f"• {step}", body_style))
    elements.append(Paragraph(f"<b>Safety Precautions:</b> {disease_mgmt.get('safety_precautions', '-')}", body_style))

    # 6. AI Agricultural Pest Detection & IPM Protocol
    pest_info = rec.get("pest_analysis") or {}
    if pest_info:
        elements.append(Spacer(1, 8))
        elements.append(Paragraph("6. AI-Based Pest Detection, Damage & IPM Management", section_style))
        p_primary = pest_info.get("primary_pest")
        if pest_info.get("pest_detected") and p_primary:
            pest_rows = [
                ["Identified Pest:", f"{p_primary.get('name', '-')} ({p_primary.get('scientific_name', '-')})", "Category:", p_primary.get("category", "-")],
                ["Infestation Risk:", pest_info.get("risk_level", "-"), "CV Evidence Score:", f"{p_primary.get('confidence', 0)}%"],
                ["Chewed Holes / Colonies:", f"{pest_info.get('visual_metrics', {}).get('shot_hole_count', 0)} holes / {pest_info.get('visual_metrics', {}).get('micro_colony_count', 0)} colonies", "Leaf Tunnels / Stippling:", f"{pest_info.get('visual_metrics', {}).get('mining_trail_count', 0)} tunnels / {pest_info.get('visual_metrics', {}).get('stippling_pct', 0)}%"],
            ]
            pest_tbl = Table(pest_rows, colWidths=[1.5 * inch, 2.1 * inch, 1.45 * inch, 2.15 * inch])
            pest_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (0, -1), LIGHT_GREEN),
                        ("BACKGROUND", (2, 0), (2, -1), LIGHT_GREEN),
                        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
                        ("PADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            elements.append(pest_tbl)
            elements.append(Spacer(1, 4))
            elements.append(Paragraph(f"<b>Damage Explanation:</b> {pest_info.get('damage_explanation', '-')}", body_style))
            elements.append(Paragraph(f"<b>Fertilizer & Bio-Recovery Support:</b> {pest_info.get('fertilizer_rationale', '-')}", body_style))
            for idx_p, pstep in enumerate(pest_info.get("management_guidance", []), start=1):
                elements.append(Paragraph(f"• IPM Step {idx_p}: {pstep}", body_style))
            overlay_p = pest_info.get("pest_overlay_path")
            if overlay_p:
                elements.append(Spacer(1, 4))
                elements.append(_safe_image(overlay_p, width=2.8 * inch, height=1.65 * inch))
        else:
            elements.append(Paragraph(f"<b>Pest Inspection Status:</b> {pest_info.get('primary_pest_name', 'No Active Pest Detected')} ({pest_info.get('risk_level', 'Low Risk')})", body_style))
            elements.append(Paragraph(f"<b>Preventive Scouting Note:</b> {pest_info.get('damage_explanation', '-')}", body_style))

    elements.append(Spacer(1, 6))
    elements.append(Paragraph(f"<b>Agronomic Reference Source:</b> {rec.get('source_reference', 'ICAR / State Agricultural University')}", small_style))

    doc.build(elements)
    return pdf_path


def generate_whatsapp_order_receipt_pdf(receipt_data):
    """
    Build a cleanly aligned PDF bill receipt for a Farmer WhatsApp Fertilizer Order
    and return raw PDF bytes ready for Flask send_file(io.BytesIO(...)).
    """
    import io

    buf = io.BytesIO()
    order_no = receipt_data.get("order_no") or f"WA-ORD-{datetime.now().strftime('%Y%m%d%H%M')}"
    generated_ts = receipt_data.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=32,
        leftMargin=32,
        topMargin=28,
        bottomMargin=28,
        title=f"WhatsApp Fertilizer Order Receipt - {order_no}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "WaTitle",
        parent=styles["Heading1"],
        fontSize=15.5,
        textColor=colors.white,
        leading=19,
    )
    sub_style = ParagraphStyle(
        "WaSub",
        parent=styles["Normal"],
        fontSize=9.0,
        textColor=colors.HexColor("#DCFCE7"),
        leading=12,
    )
    section_style = ParagraphStyle(
        "WaSec",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=DARK_GREEN,
        spaceBefore=10,
        spaceAfter=5,
    )
    cell_style = ParagraphStyle(
        "WaCell",
        parent=styles["Normal"],
        fontSize=8.6,
        textColor=DARK_TEXT,
        leading=11.5,
    )
    cell_right = ParagraphStyle(
        "WaCellRight",
        parent=cell_style,
        alignment=2,
    )
    cell_center = ParagraphStyle(
        "WaCellCenter",
        parent=cell_style,
        alignment=1,
    )
    small_muted = ParagraphStyle(
        "WaSmallMuted",
        parent=styles["Normal"],
        fontSize=8.0,
        textColor=MUTED_TEXT,
        leading=10.5,
    )

    elements = []

    # 1. Banner Header
    banner = Table(
        [
            [
                Paragraph("CropCare AI — WhatsApp Fertilizer Order Bill Receipt", title_style),
                Paragraph(f"<b>Receipt No:</b> {order_no}<br/><b>Date:</b> {generated_ts}", sub_style),
            ],
            [
                Paragraph("Verified Agri-Shop Order Estimate & Selected Dosage Schedule", sub_style),
                "",
            ],
        ],
        colWidths=[4.7 * inch, 2.5 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), DARK_GREEN),
                ("SPAN", (0, 1), (1, 1)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(banner)
    elements.append(Spacer(1, 10))

    # 2. Shop Owner & Farmer Alignment Grid
    shop = receipt_data.get("shop") or {}
    farmer = receipt_data.get("farmer") or {}
    analysis_code = receipt_data.get("analysis_code") or "Direct Shop Selection"
    disease_label = receipt_data.get("disease") or "-"
    severity_label = receipt_data.get("severity") or "-"

    meta_table = Table(
        [
            [
                Paragraph("<b>Fertilizer Shop Details (Recipient)</b>", cell_style),
                Paragraph("<b>Farmer & Crop Profile</b>", cell_style),
            ],
            [
                Paragraph(
                    f"<b>Shop Name:</b> {shop.get('shop_name', 'GreenLeaf Agro Kendra')}<br/>"
                    f"<b>Owner:</b> {shop.get('owner_name', 'Suresh Patel')}<br/>"
                    f"<b>WhatsApp No:</b> +{shop.get('whatsapp_digits', '917013639099')}<br/>"
                    f"<b>Location:</b> {shop.get('district', 'Guntur')}, {shop.get('state', 'Andhra Pradesh')}",
                    cell_style,
                ),
                Paragraph(
                    f"<b>Farmer:</b> {farmer.get('farmer_name', 'Farmer')} ({farmer.get('mobile_number', '-')})<br/>"
                    f"<b>Village / Dist:</b> {farmer.get('village', '-')}, {farmer.get('district', '-')}<br/>"
                    f"<b>Crop & Area:</b> {farmer.get('crop', '-')} ({farmer.get('land_area', '-')} {farmer.get('land_unit', 'Acres')})<br/>"
                    f"<b>Scan Ref:</b> {analysis_code} | {disease_label} ({severity_label})",
                    cell_style,
                ),
            ],
        ],
        colWidths=[3.6 * inch, 3.6 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_GREEN),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 10))

    # 3. Cleanly Aligned Selected Products & Dosage Table
    elements.append(Paragraph("Selected Fertilizers, Need Percentage & Quantities", section_style))

    items = receipt_data.get("items") or []
    rows = [
        [
            Paragraph("<font color='white'><b>#</b></font>", cell_center),
            Paragraph("<font color='white'><b>Product Name &amp; NPK</b></font>", cell_style),
            Paragraph("<font color='white'><b>Need %</b></font>", cell_center),
            Paragraph("<font color='white'><b>Qty</b></font>", cell_center),
            Paragraph("<font color='white'><b>Rate (INR)</b></font>", cell_right),
            Paragraph("<font color='white'><b>Total (INR)</b></font>", cell_right),
        ]
    ]
    subtotal = 0.0
    for idx, item in enumerate(items, start=1):
        name = str(item.get("name") or "Fertilizer")
        npk = str(item.get("npk_ratio") or "").strip()
        pct = int(float(item.get("pct") or 100))
        qty = float(item.get("qty") or 1)
        unit = str(item.get("unit") or "kg")
        rate = float(item.get("price") or 0.0)
        line_total = round(rate * qty, 2)
        subtotal += line_total
        qty_str = f"{qty:g} {unit}"
        label_html = f"<b>{name}</b>" + (f"<br/><font size=7 color='#475569'>NPK: {npk}</font>" if npk and npk != "-" else "")
        rows.append(
            [
                Paragraph(str(idx), cell_center),
                Paragraph(label_html, cell_style),
                Paragraph(f"<b>{pct}%</b>", cell_center),
                Paragraph(qty_str, cell_center),
                Paragraph(f"{rate:,.2f}", cell_right),
                Paragraph(f"<b>{line_total:,.2f}</b>", cell_right),
            ]
        )

    if not items:
        rows.append(
            [
                Paragraph("-", cell_center),
                Paragraph("No items selected", cell_style),
                Paragraph("-", cell_center),
                Paragraph("-", cell_center),
                Paragraph("0.00", cell_right),
                Paragraph("0.00", cell_right),
            ]
        )

    item_table = Table(
        rows,
        colWidths=[0.42 * inch, 2.58 * inch, 0.85 * inch, 0.95 * inch, 1.15 * inch, 1.25 * inch],
    )
    table_styles = [
        ("BACKGROUND", (0, 0), (-1, 0), DARK_GREEN),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    for r_idx in range(1, len(rows)):
        bg = LIGHT_GREEN if r_idx % 2 == 0 else colors.white
        table_styles.append(("BACKGROUND", (0, r_idx), (-1, r_idx), bg))
    item_table.setStyle(TableStyle(table_styles))
    elements.append(item_table)
    elements.append(Spacer(1, 8))

    # 4. Aligned Totals Summary Table (Flush Right)
    subtotal = round(subtotal, 2)
    gst_amount = round(subtotal * 0.05, 2)
    grand_total = round(subtotal + gst_amount, 2)

    totals_table = Table(
        [
            ["", Paragraph("Subtotal (Selected Products):", cell_right), Paragraph(f"INR {subtotal:,.2f}", cell_right)],
            ["", Paragraph("Estimated Agri GST (5%):", cell_right), Paragraph(f"INR {gst_amount:,.2f}", cell_right)],
            ["", Paragraph("<b>Estimated Order Payable:</b>", cell_right), Paragraph(f"<b>INR {grand_total:,.2f}</b>", cell_right)],
        ],
        colWidths=[3.8 * inch, 2.15 * inch, 1.25 * inch],
    )
    totals_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (1, 2), (2, 2), LIGHT_GREEN),
                ("BOX", (1, 0), (2, 2), 0.7, BORDER_GREEN),
                ("INNERGRID", (1, 0), (2, 2), 0.4, BORDER_GREEN),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(totals_table)
    elements.append(Spacer(1, 14))

    elements.append(
        Paragraph(
            "<i>This bill receipt summarizes the farmer's selected Need % and product quantities prepared for WhatsApp "
            f"dispatch to +{shop.get('whatsapp_digits', '917013639099')}. Final tax invoice and batch allocation are issued "
            "at shop billing.</i>",
            small_muted,
        )
    )

    doc.build(elements)
    return buf.getvalue()


def generate_sale_bill_pdf(sale_record):
    """Generate a cleanly aligned customer fertilizer invoice PDF bytes for a saved sale bill."""
    import io

    buf = io.BytesIO()
    bill_no = sale_record.get("bill_number") or f"BILL-{sale_record.get('id', '0')}"
    created_ts = str(sale_record.get("created_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=32,
        leftMargin=32,
        topMargin=28,
        bottomMargin=28,
        title=f"Customer Fertilizer Bill - {bill_no}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BillTitle", parent=styles["Heading1"], fontSize=15.5, textColor=colors.white, leading=19
    )
    sub_style = ParagraphStyle(
        "BillSub", parent=styles["Normal"], fontSize=9.0, textColor=colors.HexColor("#DCFCE7"), leading=12
    )
    cell_style = ParagraphStyle("BillCell", parent=styles["Normal"], fontSize=8.8, textColor=DARK_TEXT, leading=12)
    cell_center = ParagraphStyle("BillCenter", parent=cell_style, alignment=1)
    cell_right = ParagraphStyle("BillRight", parent=cell_style, alignment=2)
    small_muted = ParagraphStyle("BillMuted", parent=styles["Normal"], fontSize=8.0, textColor=MUTED_TEXT, leading=11)

    elements = []
    banner = Table(
        [
            [
                Paragraph(f"{sale_record.get('shop_name', 'GreenLeaf Agro Kendra')} — Tax Invoice / Bill", title_style),
                Paragraph(f"<b>Bill No:</b> {bill_no}<br/><b>Date:</b> {created_ts}", sub_style),
            ],
            [
                Paragraph(
                    f"GSTIN: {sale_record.get('gst_number') or 'N/A'} | Payment: {sale_record.get('payment_method', 'Cash')} ({sale_record.get('payment_status', 'Paid')})",
                    sub_style,
                ),
                "",
            ],
        ],
        colWidths=[4.7 * inch, 2.5 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), DARK_GREEN),
                ("SPAN", (0, 1), (1, 1)),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(banner)
    elements.append(Spacer(1, 10))

    meta_table = Table(
        [
            [
                Paragraph("<b>Billed By (Fertilizer Shop)</b>", cell_style),
                Paragraph("<b>Billed To (Farmer)</b>", cell_style),
            ],
            [
                Paragraph(
                    f"<b>{sale_record.get('shop_name', 'GreenLeaf Agro Kendra')}</b><br/>"
                    f"Proprietor: {sale_record.get('owner_name', '-')}<br/>"
                    f"Phone / WhatsApp: {sale_record.get('owner_phone', '7013639099')}<br/>"
                    f"{sale_record.get('shop_address', '')}, {sale_record.get('shop_district', '')}, {sale_record.get('shop_state', '')}",
                    cell_style,
                ),
                Paragraph(
                    f"<b>{sale_record.get('farmer_name', '-')}</b><br/>"
                    f"Mobile: {sale_record.get('mobile_number', '-')}<br/>"
                    f"Village / Dist: {sale_record.get('village', '-')}, {sale_record.get('farmer_district', '-')}<br/>"
                    f"Crop: {sale_record.get('farmer_crop', '-')} ({sale_record.get('land_area', '-')} {sale_record.get('land_unit', 'Acres')})",
                    cell_style,
                ),
            ],
        ],
        colWidths=[3.6 * inch, 3.6 * inch],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_GREEN),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 10))

    rows = [
        [
            Paragraph("<font color='white'><b>#</b></font>", cell_center),
            Paragraph("<font color='white'><b>Fertilizer Product &amp; NPK</b></font>", cell_style),
            Paragraph("<font color='white'><b>Qty</b></font>", cell_center),
            Paragraph("<font color='white'><b>Unit Price (INR)</b></font>", cell_right),
            Paragraph("<font color='white'><b>Line Total (INR)</b></font>", cell_right),
        ]
    ]
    for idx, it in enumerate(sale_record.get("items") or [], start=1):
        qty = float(it.get("quantity") or 0)
        unit = it.get("unit") or "kg"
        npk = it.get("npk_ratio") or "-"
        rows.append(
            [
                Paragraph(str(idx), cell_center),
                Paragraph(f"<b>{it.get('fertilizer_name', '-')}</b><br/><font size=7 color='#475569'>NPK: {npk}</font>", cell_style),
                Paragraph(f"{qty:g} {unit}", cell_center),
                Paragraph(f"{float(it.get('unit_price') or 0):,.2f}", cell_right),
                Paragraph(f"<b>{float(it.get('line_total') or 0):,.2f}</b>", cell_right),
            ]
        )

    item_table = Table(rows, colWidths=[0.45 * inch, 3.30 * inch, 1.05 * inch, 1.15 * inch, 1.25 * inch])
    t_style = [
        ("BACKGROUND", (0, 0), (-1, 0), DARK_GREEN),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GREEN),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]
    for r_i in range(1, len(rows)):
        t_style.append(("BACKGROUND", (0, r_i), (-1, r_i), LIGHT_GREEN if r_i % 2 == 0 else colors.white))
    item_table.setStyle(TableStyle(t_style))
    elements.append(item_table)
    elements.append(Spacer(1, 8))

    subtotal = float(sale_record.get("subtotal") or 0)
    discount = float(sale_record.get("discount") or 0)
    tax = float(sale_record.get("tax_amount") or 0)
    total = float(sale_record.get("total_amount") or 0)
    totals_table = Table(
        [
            ["", Paragraph("Subtotal:", cell_right), Paragraph(f"INR {subtotal:,.2f}", cell_right)],
            ["", Paragraph("Discount:", cell_right), Paragraph(f"- INR {discount:,.2f}", cell_right)],
            ["", Paragraph("GST (5%):", cell_right), Paragraph(f"INR {tax:,.2f}", cell_right)],
            ["", Paragraph("<b>Grand Total Payable:</b>", cell_right), Paragraph(f"<b>INR {total:,.2f}</b>", cell_right)],
        ],
        colWidths=[3.8 * inch, 2.15 * inch, 1.25 * inch],
    )
    totals_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (1, 3), (2, 3), LIGHT_GREEN),
                ("BOX", (1, 0), (2, 3), 0.7, BORDER_GREEN),
                ("INNERGRID", (1, 0), (2, 3), 0.4, BORDER_GREEN),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(totals_table)
    elements.append(Spacer(1, 14))
    elements.append(Paragraph("<i>Generated by CropCare AI Fertilizer Shop Billing Module. Thank you for visiting!</i>", small_muted))

    doc.build(elements)
    return buf.getvalue()
