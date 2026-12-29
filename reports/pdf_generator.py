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
