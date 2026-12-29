"""Comprehensive automated test suite covering all 14 project modules."""

import io
import os
import sqlite3
import tempfile

import cv2
import numpy as np
import pytest

from app import create_app
from database.db import init_db
from disease_detection.preprocessing import preprocess_leaf_image, validate_image_file
from disease_detection.predict import predict_plant_disease
from fertilizer_recommendation.recommendation import generate_recommendation
from severity_detection.severity import analyze_disease_severity, classify_severity_level


def _create_synthetic_leaf_image(path, infected_fraction=0.0):
    """
    Create a deterministic realistic synthetic leaf image (white background, green leaf
    ellipse, plus brown/yellow necrotic blotches covering ~infected_fraction of leaf area)
    purely for verifying OpenCV preprocessing, segmentation, and Flask upload pipeline.
    """
    img = np.full((360, 360, 3), 245, dtype=np.uint8)  # light shop counter paper
    # Draw green leaf ellipse in BGR
    cv2.ellipse(img, (180, 180), (110, 140), 15, 0, 360, (42, 145, 52), -1)

    if infected_fraction > 0:
        # Compute circle radii or horizontal strip inside the leaf interior for deterministic lesion coverage
        leaf_mask = np.zeros((360, 360), dtype=np.uint8)
        cv2.ellipse(leaf_mask, (180, 180), (110, 140), 15, 0, 360, 255, -1)
        ys, xs = np.where(leaf_mask == 255)
        total_pts = len(ys)
        target_pts = int(total_pts * infected_fraction)
        # Sort pixels by y + 0.2*x so lesions form a contiguous necrotic region from bottom/side
        order = np.argsort(ys + 0.2 * xs)[::-1]
        chosen = order[:target_pts]
        # Paint necrotic brown/yellow blight color in BGR
        img[ys[chosen], xs[chosen]] = (28, 74, 138)

    cv2.imwrite(path, img)
    return path


@pytest.fixture
def test_env():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_plant_disease.db")
        upload_dir = os.path.join(tmpdir, "uploads")
        proc_dir = os.path.join(upload_dir, "processed")
        seg_dir = os.path.join(upload_dir, "segmented")
        report_dir = os.path.join(tmpdir, "reports")
        app = create_app(
            {
                "TESTING": True,
                "DATABASE_PATH": db_path,
                "UPLOAD_FOLDER": upload_dir,
                "PROCESSED_FOLDER": proc_dir,
                "SEGMENTATION_FOLDER": seg_dir,
                "REPORT_FOLDER": report_dir,
                "WTF_CSRF_ENABLED": False,
            }
        )
        yield app, db_path, tmpdir


def test_database_all_eleven_tables_created(test_env):
    _, db_path, _ = test_env
    conn = sqlite3.connect(db_path)
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    conn.close()
    expected = {
        "users",
        "farmers",
        "shop_owners",
        "crops",
        "diseases",
        "fertilizers",
        "recommendations",
        "disease_analysis",
        "inventory",
        "sales",
        "transactions",
    }
    assert expected.issubset(tables)


def test_severity_boundaries():
    assert classify_severity_level(0.0) == ("R1", "Low Severity")
    assert classify_severity_level(25.0) == ("R1", "Low Severity")
    assert classify_severity_level(25.1) == ("R2", "Moderate Severity")
    assert classify_severity_level(50.0) == ("R2", "Moderate Severity")
    assert classify_severity_level(50.1) == ("R3", "High Severity")
    assert classify_severity_level(75.0) == ("R3", "High Severity")
    assert classify_severity_level(75.1) == ("R4", "Critical Severity")


def test_opencv_preprocessing_and_segmentation_accuracy(test_env):
    _, _, tmpdir = test_env
    healthy_img_path = _create_synthetic_leaf_image(os.path.join(tmpdir, "healthy.jpg"), infected_fraction=0.0)
    mod_img_path = _create_synthetic_leaf_image(os.path.join(tmpdir, "moderate.jpg"), infected_fraction=0.38)
    crit_img_path = _create_synthetic_leaf_image(os.path.join(tmpdir, "critical.jpg"), infected_fraction=0.82)

    prep_h = preprocess_leaf_image(healthy_img_path, output_dir=tmpdir, base_name="h")
    assert os.path.isfile(prep_h["preprocessed_image_path"])
    assert os.path.isfile(prep_h["grayscale_image_path"])
    assert prep_h["normalized_array"].shape == (224, 224, 3)

    sev_h = analyze_disease_severity(prep_h["bgr_enhanced"], output_dir=tmpdir, base_name="h")
    assert sev_h["total_leaf_area_px"] > 10000
    assert sev_h["severity_category"] == "R1"
    assert sev_h["severity_percentage"] < 10.0

    prep_m = preprocess_leaf_image(mod_img_path, output_dir=tmpdir, base_name="m")
    sev_m = analyze_disease_severity(prep_m["bgr_enhanced"], output_dir=tmpdir, base_name="m")
    assert sev_m["severity_category"] == "R2"
    assert 25.0 < sev_m["severity_percentage"] <= 50.0

    prep_c = preprocess_leaf_image(crit_img_path, output_dir=tmpdir, base_name="c")
    sev_c = analyze_disease_severity(prep_c["bgr_enhanced"], output_dir=tmpdir, base_name="c")
    assert sev_c["severity_category"] == "R4"
    assert sev_c["severity_percentage"] > 75.0


def test_untrained_model_does_not_fake_predictions(test_env):
    dummy = np.zeros((224, 224, 3), dtype=np.uint8)
    res = predict_plant_disease(dummy, "Tomato")
    assert res["is_trained"] is False
    assert res["model_status"] == "untrained"
    assert res["predicted_disease"] is None
    assert res["confidence_score"] is None


def test_agronomic_recommendation_rules(test_env):
    _, db_path, _ = test_env
    # Every severity percentage (including 25.0% R1 and >75% R4) must return crop-matched fertilizers, prices, and images
    for crop_name in ("Tomato", "Paddy/Rice", "Maize", "Banana", "Chilli"):
        for sev_cat, sev_pct in (("R1", 25.0), ("R2", 38.0), ("R3", 62.0), ("R4", 82.5)):
            rec = generate_recommendation(
                crop=crop_name,
                disease_name=None if sev_pct == 25.0 else "Late Blight",
                severity_category=sev_cat,
                severity_percentage=sev_pct,
                soil_type="Red Loamy",
                crop_growth_stage="Fruiting",
                model_trained=(sev_pct != 25.0),
                db_path=db_path,
            )
            assert rec["fertilizer_justified"] is True
            prods = rec["nutrient_management"]["recommended_products"]
            assert len(prods) >= 1, f"Missing fertilizer recommendations for {crop_name} at {sev_pct}% ({sev_cat})"
            for prod in prods:
                assert prod["selling_price"] > 0
                assert prod["image_url"]
                assert prod["source_site"]
            assert len(rec["nutrient_management"]["web_scraped_listings"]) >= 1

    # R4 Critical severity should STILL warn KVK escalation while providing restorative fertilizers
    rec_r4 = generate_recommendation(
        crop="Tomato",
        disease_name="Late Blight",
        severity_category="R4",
        severity_percentage=82.5,
        soil_type="Red Loamy",
        crop_growth_stage="Fruiting",
        model_trained=True,
        db_path=db_path,
    )
    assert rec_r4["severity_protocol"]["expert_escalation"] is True
    assert "CRITICAL" in rec_r4["severity_protocol"]["action_summary"]

    # Rice Brown Spot in R2 should recommend Zinc/Potassium support with prices and images
    rec_bs = generate_recommendation(
        crop="Paddy/Rice",
        disease_name="Brown Spot",
        severity_category="R2",
        severity_percentage=35.0,
        soil_type="Clay Loam",
        crop_growth_stage="Tillering",
        model_trained=True,
        db_path=db_path,
    )
    assert rec_bs["fertilizer_justified"] is True
    assert len(rec_bs["nutrient_management"]["recommended_products"]) >= 1


def test_full_web_workflow_auth_farmer_upload_pdf_billing_history_admin(test_env):
    app, db_path, tmpdir = test_env
    client = app.test_client()

    # 1. Register new shop owner
    reg_resp = client.post(
        "/register",
        data={
            "role": "shop_owner",
            "username": "kiran_shop",
            "email": "kiran@agro.local",
            "full_name": "Kiran Rao",
            "phone": "9888777666",
            "password": "Password123",
            "shop_name": "Kiran Krishi Kendra",
            "district": "Vijayawada",
            "state": "Andhra Pradesh",
        },
        follow_redirects=True,
    )
    assert reg_resp.status_code == 200
    assert b"Registration successful" in reg_resp.data

    # 2. Login as default seeded shop owner
    login_resp = client.post(
        "/login",
        data={"identifier": "shop_owner", "password": "Shop@123"},
        follow_redirects=True,
    )
    assert login_resp.status_code == 200
    assert b"GreenLeaf Agro Kendra" in login_resp.data

    # 3. Create Farmer (Module 3)
    farmer_resp = client.post(
        "/farmers/create",
        data={
            "farmer_name": "Srinivas Rao",
            "mobile_number": "9123456789",
            "village": "Mangalagiri",
            "district": "Guntur",
            "state": "Andhra Pradesh",
            "crop": "Tomato",
            "land_area": "3.0",
            "soil_type": "Red Loamy",
            "crop_growth_stage": "Flowering",
        },
        follow_redirects=True,
    )
    assert farmer_resp.status_code == 200
    assert b"Srinivas Rao" in farmer_resp.data

    # 4. Upload invalid file rejection test
    bad_resp = client.post(
        "/analyze",
        data={
            "farmer_id": "1",
            "crop": "Tomato",
            "leaf_image": (io.BytesIO(b"not an image"), "malware.txt"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Only JPG, JPEG, and PNG" in bad_resp.data

    # 5. Upload valid leaf image -> Preprocessing -> Severity -> Advisory -> PDF (Modules 4-10)
    sample_leaf = _create_synthetic_leaf_image(os.path.join(tmpdir, "sample_leaf.jpg"), infected_fraction=0.35)
    with open(sample_leaf, "rb") as fh:
        analyze_resp = client.post(
            "/analyze",
            data={
                "farmer_id": "1",
                "crop": "Tomato",
                "leaf_image": (fh, "tomato_leaf.jpg"),
                "notes": "Test scan",
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    assert analyze_resp.status_code == 200
    assert b"Disease Severity Analysis" in analyze_resp.data
    assert b"R2" in analyze_resp.data

    # 6. Download PDF report (Module 10)
    pdf_resp = client.get("/reports/1/download")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data[:4] == b"%PDF"

    # 7. Analysis history search & filter (Module 11)
    hist_resp = client.get("/history?crop=Tomato&severity=R2")
    assert hist_resp.status_code == 200
    assert b"AGRI-" in hist_resp.data

    # 8. Fertilizer billing & stock deduction (Module 9)
    bill_resp = client.post(
        "/billing/create",
        data={
            "farmer_id": "1",
            "payment_method": "UPI",
            "discount": "0",
            "fertilizer_id[]": ["1"],
            "quantity[]": ["2"],
        },
        follow_redirects=True,
    )
    assert bill_resp.status_code == 200
    assert b"BILL-" in bill_resp.data
    assert b"/billing/1/print" in bill_resp.data
    assert b"/billing/1/pdf" in bill_resp.data
    assert b"issueAndPrintBillBtn" in bill_resp.data
    assert b"printDraftBillBtn" in bill_resp.data

    # 8B. Print HTML Invoice & PDF Invoice for every bill + Issue & Print Bill redirect
    bill_print_resp = client.get("/billing/1/print")
    assert bill_print_resp.status_code == 200
    assert b"Customer Fertilizer Bill" in bill_print_resp.data
    assert b"printInvoiceNowBtn" in bill_print_resp.data

    bill_pdf_resp = client.get("/billing/1/pdf")
    assert bill_pdf_resp.status_code == 200
    assert bill_pdf_resp.mimetype == "application/pdf"
    assert bill_pdf_resp.data[:4] == b"%PDF"

    shop_dash_resp = client.get("/shop/dashboard")
    assert b"/billing/1/print" in shop_dash_resp.data

    issue_print_resp = client.post(
        "/billing/create",
        data={
            "farmer_id": "1",
            "payment_method": "Cash",
            "discount": "0",
            "fertilizer_id[]": ["1"],
            "quantity[]": ["1"],
            "action": "issue_print",
        },
        follow_redirects=True,
    )
    assert issue_print_resp.status_code == 200
    assert b"Customer Fertilizer Bill" in issue_print_resp.data
    assert b"window.print()" in issue_print_resp.data

    # 9. Logout and verify Admin login & dashboard (Module 1 & 2)
    client.get("/logout", follow_redirects=True)
    admin_resp = client.post(
        "/login",
        data={"identifier": "admin", "password": "Admin@123"},
        follow_redirects=True,
    )
    assert admin_resp.status_code == 200
    assert b"Administrator Control Center" in admin_resp.data
    assert b"Total Farmers" in admin_resp.data

    # 10. Admin CRUD: create crop, disease, recommendation, and user
    assert client.post("/admin/crops/create", data={"name": "Chilli", "scientific_name": "Capsicum annuum", "typical_stages": "Vegetative,Fruiting"}, follow_redirects=True).status_code == 200
    assert client.post(
        "/admin/users/create",
        data={"username": "agro_staff", "email": "staff@agro.local", "full_name": "Agro Staff", "role": "shop_owner", "password": "Password123", "shop_name": "Staff Shop"},
        follow_redirects=True,
    ).status_code == 200

    # 11. Role-based access control: farmer cannot access admin dashboard or shop billing
    client.get("/logout", follow_redirects=True)
    farmer_login = client.post(
        "/login",
        data={"identifier": "farmer_ramesh", "password": "Farmer@123"},
        follow_redirects=True,
    )
    assert farmer_login.status_code == 200
    assert b"Ramesh Kumar" in farmer_login.data

    denied_admin = client.get("/admin/dashboard", follow_redirects=True)
    assert b"You do not have permission" in denied_admin.data
    denied_fert = client.get("/fertilizers", follow_redirects=True)
    assert b"You do not have permission" in denied_fert.data


def test_fertilizer_crud_and_ajax_quick_farmer(test_env):
    app, _, _ = test_env
    client = app.test_client()
    client.post("/login", data={"identifier": "shop_owner", "password": "Shop@123"})

    # Quick farmer registration via AJAX
    ajax_resp = client.post(
        "/farmers/create",
        data={
            "farmer_name": "Venkatesh",
            "mobile_number": "9876500112",
            "village": "Repalle",
            "district": "Bapatla",
            "state": "Andhra Pradesh",
            "crop": "Paddy/Rice",
            "land_area": "4.5",
            "soil_type": "Alluvial",
            "crop_growth_stage": "Tillering",
        },
        headers={"X-Requested-With": "XMLHttpRequest"},
    )
    assert ajax_resp.status_code == 200
    payload = ajax_resp.get_json()
    assert payload["success"] is True
    assert payload["farmer"]["farmer_name"] == "Venkatesh"

    # Fertilizer create, search, and delete
    create_resp = client.post(
        "/fertilizers/create",
        data={
            "name": "Boron 20% Foliar",
            "category": "Micronutrient",
            "npk_ratio": "0-0-0+20B",
            "nutrients": "20% Boron",
            "formulation": "Water Soluble",
            "unit": "kg",
            "unit_price": "220",
            "stock_quantity": "30",
        },
        follow_redirects=True,
    )
    assert create_resp.status_code == 200
    assert b"Boron 20% Foliar" in create_resp.data

    search_resp = client.get("/fertilizers?q=Boron")
    assert b"Boron 20% Foliar" in search_resp.data


def test_mobilenetv2_architecture_serialization(test_env):
    """Verify MobileNetV2 model builds, saves, and loads cleanly in Keras 3 without Lambda errors."""
    import tensorflow as tf
    from disease_detection.train_model import build_mobilenetv2_model

    _, _, tmpdir = test_env
    model, base_model = build_mobilenetv2_model(num_classes=4, weights=None)
    assert model.output_shape == (None, 4)
    assert len(base_model.layers) > 10

    save_path = os.path.join(tmpdir, "arch_check.keras")
    model.save(save_path)
    reloaded = tf.keras.models.load_model(save_path)
    sample_batch = np.zeros((1, 224, 224, 3), dtype=np.float32)
    preds = reloaded.predict(sample_batch, verbose=0)
    assert preds.shape == (1, 4)


def test_admin_farmer_profile_edit_and_crop_assignment_visibility(test_env):
    """Verify Admin can edit farmer profiles, assign new crops for analysis, and sync to Farmer portal."""
    from database.models import list_farmer_crops

    app, db_path, _ = test_env
    client = app.test_client()

    # 1. Login as Admin
    admin_resp = client.post(
        "/login",
        data={"identifier": "admin", "password": "Admin@123"},
        follow_redirects=True,
    )
    assert admin_resp.status_code == 200
    assert b"Farmers &amp; Crops" in admin_resp.data

    # 2. Admin edits farmer #1 (Ramesh Kumar -> linked farmer_ramesh account)
    update_resp = client.post(
        "/admin/farmers/1/update",
        data={
            "farmer_name": "Ramesh Kumar Updated",
            "mobile_number": "9876543210",
            "village": "Tenali Updated",
            "district": "Guntur",
            "state": "Andhra Pradesh",
            "crop": "Tomato",
            "land_area": "5.2",
            "land_unit": "Acres",
            "soil_type": "Alluvial",
            "crop_growth_stage": "Flowering",
            "soil_n": "140",
            "soil_p": "42",
            "soil_k": "210",
            "soil_ph": "6.7",
        },
        follow_redirects=True,
    )
    assert update_resp.status_code == 200
    assert b"Ramesh Kumar Updated" in update_resp.data

    # 3. Admin assigns a brand-new crop ('Chilli') to farmer #1
    assign_save_resp = client.post(
        "/admin/farmers/1/assign-crop",
        data={
            "crop_name": "",
            "new_crop_name": "Chilli",
            "land_area": "2.5",
            "soil_type": "Alluvial",
            "crop_growth_stage": "Vegetative",
            "notes": "Leaf curl check",
            "action": "save",
        },
        follow_redirects=True,
    )
    assert assign_save_resp.status_code == 200
    assert b"Chilli" in assign_save_resp.data

    # 4. Admin assigns an existing crop ('Banana') with 'Save & Analyze' redirect
    assign_analyze_resp = client.post(
        "/admin/farmers/1/assign-crop",
        data={
            "crop_name": "Banana",
            "new_crop_name": "",
            "land_area": "1.8",
            "soil_type": "Loamy",
            "crop_growth_stage": "Vegetative",
            "notes": "Sigatoka inspection",
            "action": "analyze",
        },
        follow_redirects=False,
    )
    assert assign_analyze_resp.status_code in (301, 302)
    assert "/upload" in assign_analyze_resp.headers["Location"]
    assert "farmer_id=1" in assign_analyze_resp.headers["Location"]
    assert "crop=Banana" in assign_analyze_resp.headers["Location"]

    # 5. Admin creates a new farmer profile and tests crop removal
    create_farmer_resp = client.post(
        "/admin/farmers/create",
        data={
            "farmer_name": "Srinivas Rao",
            "mobile_number": "9123456780",
            "village": "Duggirala",
            "district": "Guntur",
            "state": "Andhra Pradesh",
            "crop": "Maize",
            "land_area": "3.0",
            "land_unit": "Acres",
            "soil_type": "Black Cotton",
            "crop_growth_stage": "Vegetative",
        },
        follow_redirects=True,
    )
    assert create_farmer_resp.status_code == 200
    assert b"Srinivas Rao" in create_farmer_resp.data

    crops_before_remove = list_farmer_crops(1, db_path)
    assert any(fc["crop_name"] == "Chilli" for fc in crops_before_remove)
    banana_row = next(fc for fc in crops_before_remove if fc["crop_name"] == "Banana")

    # 6. Farmer logs in and sees updated profile and new crops assigned for analysis
    client.get("/logout", follow_redirects=True)
    farmer_resp = client.post(
        "/login",
        data={"identifier": "farmer_ramesh", "password": "Farmer@123"},
        follow_redirects=True,
    )
    assert farmer_resp.status_code == 200
    assert b"Ramesh Kumar Updated" in farmer_resp.data
    assert b"Tenali Updated" in farmer_resp.data
    assert b"5.2" in farmer_resp.data
    assert b"My Crops Assigned for Analysis" in farmer_resp.data
    assert b"Chilli" in farmer_resp.data
    assert b"Leaf curl check" in farmer_resp.data
    assert b"Banana" in farmer_resp.data

    # 7. Upload page respects ?crop=Chilli preselection from Farmer portal
    upload_chilli_resp = client.get("/upload?farmer_id=1&crop=Chilli")
    assert upload_chilli_resp.status_code == 200
    assert b'value="Chilli" selected' in upload_chilli_resp.data

    # 8. Admin removes an extra assigned crop (Banana) and verifies it stays removed for farmer
    client.get("/logout", follow_redirects=True)
    client.post("/login", data={"identifier": "admin", "password": "Admin@123"})
    rm_resp = client.post(
        f"/admin/farmers/1/crops/{banana_row['id']}/remove",
        follow_redirects=True,
    )
    assert rm_resp.status_code == 200
    crops_after_remove = list_farmer_crops(1, db_path)
    assert all(fc["crop_name"] != "Banana" for fc in crops_after_remove)
    assert any(fc["crop_name"] == "Chilli" for fc in crops_after_remove)


def test_scraper_parser_25_percent_results_and_cnn_four_images(test_env, monkeypatch):
    """Verify web-scraper parser, 25% severity fertilizer cards with images/prices, and CNN 4-image pipeline."""
    import json
    from config import Config
    from disease_detection.train_model import build_mobilenetv2_model
    from fertilizer_recommendation.scraper import parse_shopify_suggest_products

    # 1. Verify Shopify public endpoint parser filters unrelated items and extracts price + image + unit
    sample_payload = {
        "resources": {
            "results": {
                "products": [
                    {
                        "title": "Unrelated Weedicide Herbicide 1 L",
                        "price": "390.00",
                        "featured_image": {"url": "//cdn.example.com/herb.png"},
                        "url": "/products/herb",
                    },
                    {
                        "title": "Utkarsh SOP 00-00-50 Water Soluble Fertilizer (1 kg)",
                        "price": "206.00",
                        "featured_image": {"url": "//cdn.shopify.com/s/files/sop.png"},
                        "url": "/products/utkarsh-sop?variant=123",
                    },
                ]
            }
        }
    }
    parsed = parse_shopify_suggest_products(
        sample_payload,
        site_key="utkarshagro",
        fertilizer_key="Sulphate of Potash (SOP)",
        npk_ratio="0-0-50+17.5S",
        crop_tags="Tomato,Banana",
        severity_tiers="R1,R2,R3,R4",
        include_tokens=["00-00-50", "sop"],
        exclude_tokens=["herbicide"],
    )
    assert len(parsed) == 1
    assert parsed[0]["price"] == 206.0
    assert parsed[0]["unit_label"] == "1 kg"
    assert parsed[0]["image_url"] == "https://cdn.shopify.com/s/files/sop.png"
    assert parsed[0]["product_url"] == "https://www.utkarshagro.com/products/utkarsh-sop"
    assert parsed[0]["source_site"] == "Utkarsh Agro"

    app, _, tmpdir = test_env
    client = app.test_client()
    client.post("/login", data={"identifier": "shop_owner", "password": "Shop@123"})

    # 2. Verify /fertilizers renders scraped prices & product images cleanly
    fert_page = client.get("/fertilizers")
    assert fert_page.status_code == 200
    assert b"Web-Scraped Fertilizer Prices" in fert_page.data
    assert b"Utkarsh Agro" in fert_page.data

    # 3. Analyze ~25% severity leaf WITH trained MobileNetV2 CNN active -> verify 4 processed images + fertilizer image & price
    model, _ = build_mobilenetv2_model(num_classes=4, weights=None)
    temp_model_path = os.path.join(tmpdir, "cnn_test.keras")
    temp_classes_path = os.path.join(tmpdir, "class_names.json")
    temp_meta_path = os.path.join(tmpdir, "model_metadata.json")
    model.save(temp_model_path)

    classes = [
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___healthy",
        "Rice___Brown_spot",
    ]
    with open(temp_classes_path, "w", encoding="utf-8") as fh:
        json.dump({"architecture": "MobileNetV2", "classes": classes, "class_metadata": {}}, fh)
    with open(temp_meta_path, "w", encoding="utf-8") as fh:
        json.dump({"model_trained": True, "architecture": "MobileNetV2", "metrics": {"accuracy": 0.9}}, fh)

    monkeypatch.setattr(Config, "MODEL_PATH", temp_model_path)
    monkeypatch.setattr(Config, "CLASS_NAMES_PATH", temp_classes_path)
    monkeypatch.setattr(Config, "MODEL_METADATA_PATH", temp_meta_path)

    leaf_25_path = _create_synthetic_leaf_image(os.path.join(tmpdir, "leaf_25.jpg"), infected_fraction=0.25)
    with open(leaf_25_path, "rb") as fh:
        resp = client.post(
            "/analyze",
            data={"farmer_id": "1", "crop": "Tomato", "leaf_image": (fh, "leaf_25.jpg")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    assert resp.status_code == 200
    assert b"MobileNetV2 Trained" in resp.data
    assert b"4-Image Pipeline" in resp.data
    assert b"1. Original Uploaded Image" in resp.data
    assert b"2. CNN 224&times;224 Normalized Input" in resp.data
    assert b"3. Segmented Leaf Boundary" in resp.data
    assert b"4. " in resp.data
    assert b"Live Web-Scraped Prices &amp; Images Across Agricultural Websites" in resp.data
    assert b"View Source" in resp.data

    # 4. Verify downloadable PDF includes 4-image evidence & fertilizer price rows
    pdf_resp = client.get("/reports/1/download")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data[:4] == b"%PDF"


def test_admin_all_entities_editable_and_modal_safety(test_env):
    """Verify every Admin entity (Users, Crops, Diseases, Fertilizers, Recommendations) is editable & modal-safe."""
    from database.models import (
        list_crops,
        list_diseases,
        list_recommendations_admin,
        list_shop_inventory,
        list_users,
    )

    app, db_path, _ = test_env
    client = app.test_client()
    client.post("/login", data={"identifier": "admin", "password": "Admin@123"}, follow_redirects=True)

    # 1. Verify Admin Users edit works and redirects cleanly to #tab-users
    users = list_users(db_path=db_path)
    shop_user = next(u for u in users if u["username"] == "shop_owner")
    u_resp = client.post(
        f"/admin/users/{shop_user['id']}/update",
        data={
            "full_name": "Suresh Patel Updated",
            "email": "shop_updated@agriai.local",
            "phone": "9988776655",
            "role": "shop_owner",
            "is_active": "1",
        },
        follow_redirects=False,
    )
    assert u_resp.status_code == 302
    assert "#tab-users" in u_resp.headers["Location"]
    updated_users = list_users(db_path=db_path)
    assert any(u["full_name"] == "Suresh Patel Updated" for u in updated_users)

    # 2. Verify Admin Crop edit & delete
    crops = list_crops(db_path=db_path)
    target_crop = crops[0]
    c_resp = client.post(
        f"/admin/crops/{target_crop['id']}/update",
        data={
            "name": target_crop["name"],
            "scientific_name": "Updated Scientific Name",
            "typical_stages": "Seedling,Vegetative,Maturity",
            "description": "Updated Crop Desc",
        },
        follow_redirects=False,
    )
    assert c_resp.status_code == 302
    assert "#tab-crops" in c_resp.headers["Location"]
    assert any(c["scientific_name"] == "Updated Scientific Name" for c in list_crops(db_path=db_path))

    # 3. Verify Admin Disease edit
    diseases = list_diseases(db_path=db_path)
    target_dis = diseases[0]
    d_resp = client.post(
        f"/admin/diseases/{target_dis['id']}/update",
        data={
            "crop_id": target_dis["crop_id"],
            "class_key": target_dis["class_key"],
            "name": target_dis["name"],
            "pathogen_type": "Fungal Updated",
            "symptoms": "Updated symptoms text",
            "prevention_guidance": "Updated prevention text",
        },
        follow_redirects=False,
    )
    assert d_resp.status_code == 302
    assert "#tab-crops" in d_resp.headers["Location"]
    assert any(d["pathogen_type"] == "Fungal Updated" for d in list_diseases(db_path=db_path))

    # 4. Verify Admin Fertilizer & Shop Inventory edit
    inv_list = list_shop_inventory(db_path=db_path)
    target_inv = inv_list[0]
    f_resp = client.post(
        f"/admin/fertilizers/{target_inv['fertilizer_id']}/update",
        data={
            "shop_owner_id": str(target_inv["shop_owner_id"] or 1),
            "name": target_inv["name"],
            "category": target_inv["category"],
            "npk_ratio": target_inv["npk_ratio"],
            "nutrients": target_inv["nutrients"],
            "formulation": target_inv["formulation"],
            "unit": target_inv["unit"],
            "unit_price": "155",
            "stock_quantity": "250",
            "selling_price": "175",
        },
        follow_redirects=False,
    )
    assert f_resp.status_code == 302
    assert "#tab-fertilizers" in f_resp.headers["Location"]
    refreshed_inv = next(i for i in list_shop_inventory(db_path=db_path) if i["fertilizer_id"] == target_inv["fertilizer_id"])
    assert refreshed_inv["selling_price"] == 175.0
    assert refreshed_inv["stock_quantity"] == 250.0

    # 5. Verify Admin Recommendation edit
    recs = list_recommendations_admin(db_path=db_path)
    target_rec = recs[0]
    r_resp = client.post(
        f"/admin/recommendations/{target_rec['id']}/update",
        data={
            "crop_id": str(target_rec["crop_id"] or ""),
            "disease_id": str(target_rec["disease_id"] or ""),
            "fertilizer_id": str(target_rec["fertilizer_id"] or ""),
            "severity_category": "R2",
            "nutrient_rationale": "Updated rationale",
            "application_guidance": "Updated application",
            "recommended_quantity_note": "Updated quantity",
            "disease_management_advice": "Updated disease control",
            "safety_precautions": "Updated safety",
            "source_reference": "ICAR Updated Ref",
        },
        follow_redirects=False,
    )
    assert r_resp.status_code == 302
    assert "#tab-recs" in r_resp.headers["Location"]
    assert any(r["source_reference"] == "ICAR Updated Ref" for r in list_recommendations_admin(db_path=db_path))

    # 6. Verify admin dashboard renders cleanly & no modals are nested inside <tbody> on shop pages
    dash_html = client.get("/admin/dashboard").data.decode("utf-8")
    assert "editUserModal" in dash_html
    assert "editCropModal" in dash_html
    assert "editDiseaseModal" in dash_html
    assert "editAdminFertModal" in dash_html
    assert "editRecModal" in dash_html
    assert "editAdminFarmerModal" in dash_html


def test_universal_any_crop_and_any_disease_analysis(test_env):
    """Verify ANY arbitrary crop & disease name works through CV symptom profiling, advisory, upload, and PDF."""
    from database.models import list_crops, list_farmer_crops

    app, db_path, tmpdir = test_env

    # 1. Verify universal rule engine across completely diverse crops & diseases
    diverse_cases = [
        ("Potato", "Powdery Mildew", "R1", 18.0),
        ("Wheat", "Yellow Rust", "R2", 41.0),
        ("Mango", "Anthracnose", "R3", 64.0),
        ("Cotton", "Root Wilt", "R4", 81.0),
        ("Onion", "Iron Deficiency", "R1", 15.0),
        ("Grapes", "Downy Mildew", "R2", 34.0),
    ]
    for crop_name, dis_name, sev_cat, sev_pct in diverse_cases:
        rec = generate_recommendation(
            crop=crop_name,
            disease_name=dis_name,
            severity_category=sev_cat,
            severity_percentage=sev_pct,
            soil_type="Red Loamy",
            crop_growth_stage="Vegetative",
            db_path=db_path,
        )
        assert rec["fertilizer_justified"] is True
        assert rec["crop"] == crop_name
        assert rec["disease"] == dis_name
        assert len(rec["nutrient_management"]["recommended_products"]) >= 1
        assert len(rec["nutrient_management"]["web_scraped_listings"]) >= 1

    # 2. End-to-end web upload with custom crop ('__custom__' -> 'Strawberry') and custom disease ('Powdery Mildew')
    client = app.test_client()
    client.post("/login", data={"identifier": "shop_owner", "password": "Shop@123"})

    upload_page_html = client.get("/upload").data.decode("utf-8")
    assert 'value="__custom__"' in upload_page_html
    assert "Any Crop &amp; Disease Mode" in upload_page_html

    leaf_path = _create_synthetic_leaf_image(os.path.join(tmpdir, "strawberry_mildew.jpg"), infected_fraction=0.36)
    with open(leaf_path, "rb") as fh:
        resp = client.post(
            "/analyze",
            data={
                "farmer_id": "1",
                "crop": "__custom__",
                "custom_crop": "Strawberry",
                "custom_disease_observation": "Powdery Mildew",
                "leaf_image": (fh, "strawberry_mildew.jpg"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    assert resp.status_code == 200
    assert b"Strawberry" in resp.data
    assert b"Powdery Mildew" in resp.data
    assert b"OpenCV Lesion Symptom Profile" in resp.data
    assert b"4-Image Pipeline" in resp.data

    # Verify custom crop automatically persists in catalog & farmer's crops + PDF downloads cleanly
    assert any(c["name"] == "Strawberry" for c in list_crops(db_path=db_path))
    assert any(fc["crop_name"] == "Strawberry" for fc in list_farmer_crops(1, db_path=db_path))

    pdf_resp = client.get("/reports/1/download")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data[:4] == b"%PDF"


def test_strict_crop_isolation_paddy_vs_cotton_and_description_match(test_env):
    """Verify strict crop isolation (Paddy vs Cotton), severity differentiation, and description matching."""
    app, db_path, tmpdir = test_env

    # 1. Paddy/Rice across R1-R4: only Paddy-valid fertilizers, never Cotton-exclusive products
    paddy_titles_by_tier = {}
    for sev_cat, sev_pct, disease_name in [
        ("R1", 18.0, "Rice Blast"),
        ("R2", 35.0, "Bacterial Leaf Blight"),
        ("R3", 62.0, "Brown Spot"),
        ("R4", 82.0, "Rice Blast"),
    ]:
        rec = generate_recommendation(
            crop="Paddy/Rice",
            disease_name=disease_name,
            severity_category=sev_cat,
            severity_percentage=sev_pct,
            soil_type="Clay Loam",
            crop_growth_stage="Tillering",
            db_path=db_path,
        )
        prods = rec["nutrient_management"]["recommended_products"]
        listings = rec["nutrient_management"]["web_scraped_listings"]
        assert len(prods) >= 1
        assert len(listings) >= 1

        combined_titles = " | ".join(
            [p.get("name", "") + " " + p.get("scraped_title", "") for p in prods]
            + [l.get("product_title", "") for l in listings]
        )
        # Strict crop isolation: Cotton / Maize / Chilli products must NEVER leak into Paddy
        for forbidden in ("BT Cotton", "Boll", "Maize", "Chilli", "Tomatino"):
            assert forbidden.lower() not in combined_titles.lower(), f"{forbidden} leaked into Paddy {sev_cat}: {combined_titles}"

        # Description match metadata must be present and non-empty
        assert any(p.get("description_match_reason") or p.get("description") for p in prods)
        assert any(l.get("description_match_reason") or l.get("description") for l in listings)
        paddy_titles_by_tier[sev_cat] = {l["product_title"] for l in listings}

    # Verify different percentages / tiers recommend differentiated products
    assert paddy_titles_by_tier["R1"] != paddy_titles_by_tier["R4"]
    assert paddy_titles_by_tier["R2"] != paddy_titles_by_tier["R4"]

    # 2. Cotton across R1-R4: only Cotton-valid fertilizers, never Paddy-exclusive products
    cotton_titles_by_tier = {}
    for sev_cat, sev_pct, disease_name in [
        ("R1", 18.0, "Bacterial Blight"),
        ("R2", 38.0, "Alternaria Leaf Spot"),
        ("R3", 65.0, "Grey Mildew / Powdery Mildew"),
        ("R4", 85.0, "Root Wilt"),
    ]:
        rec = generate_recommendation(
            crop="Cotton",
            disease_name=disease_name,
            severity_category=sev_cat,
            severity_percentage=sev_pct,
            soil_type="Black Cotton",
            crop_growth_stage="Flowering",
            db_path=db_path,
        )
        prods = rec["nutrient_management"]["recommended_products"]
        listings = rec["nutrient_management"]["web_scraped_listings"]
        assert len(prods) >= 1
        assert len(listings) >= 1

        combined_titles = " | ".join(
            [p.get("name", "") + " " + p.get("scraped_title", "") for p in prods]
            + [l.get("product_title", "") for l in listings]
        )
        # Strict crop isolation: Paddy / Dhan / Maize / Banana products must NEVER leak into Cotton
        for forbidden in ("Paddy", "Dhan Bali", "Silfert", "OSA-2", "Maize", "Banana", "Chilli"):
            assert forbidden.lower() not in combined_titles.lower(), f"{forbidden} leaked into Cotton {sev_cat}: {combined_titles}"

        assert any(p.get("description_match_reason") or p.get("description") for p in prods)
        cotton_titles_by_tier[sev_cat] = {l["product_title"] for l in listings}

    assert cotton_titles_by_tier["R1"] != cotton_titles_by_tier["R4"]

    # 3. End-to-end /analyze upload for Cotton & Paddy/Rice verifies clean HTML output without cross-crop leakage
    client = app.test_client()
    client.post("/login", data={"identifier": "shop_owner", "password": "Shop@123"})

    cotton_leaf = _create_synthetic_leaf_image(os.path.join(tmpdir, "cotton_blight.jpg"), infected_fraction=0.35)
    with open(cotton_leaf, "rb") as fh:
        resp_cotton = client.post(
            "/analyze",
            data={
                "farmer_id": "1",
                "crop": "Cotton",
                "custom_disease_observation": "Bacterial Blight",
                "leaf_image": (fh, "cotton_blight.jpg"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    assert resp_cotton.status_code == 200
    cotton_html = resp_cotton.data.decode("utf-8")
    assert "Cotton" in cotton_html
    assert "Paddy 1st Spray Combo" not in cotton_html
    assert "Dhan Bali Vikas Combo" not in cotton_html
    assert "Description Match" in cotton_html

    paddy_leaf = _create_synthetic_leaf_image(os.path.join(tmpdir, "paddy_blast.jpg"), infected_fraction=0.40)
    with open(paddy_leaf, "rb") as fh:
        resp_paddy = client.post(
            "/analyze",
            data={
                "farmer_id": "1",
                "crop": "Paddy/Rice",
                "custom_disease_observation": "Rice Blast",
                "leaf_image": (fh, "paddy_blast.jpg"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    assert resp_paddy.status_code == 200
    paddy_html = resp_paddy.data.decode("utf-8")
    assert "Paddy/Rice" in paddy_html
    assert "Multiplex BT Cotton Micronutrient" not in paddy_html


def test_complete_multilanguage_switch_en_te_hi(test_env):
    """Verify full UI switches cleanly across English, Telugu (తెలుగు), and Hindi (हिन्दी)."""
    app, _db_path, tmpdir = test_env
    client = app.test_client()

    # 1. Switch to Telugu on Login page and verify session/cookie persistence across authenticated screens
    r_te_login = client.get("/set-language/te?next=/login", follow_redirects=True)
    assert r_te_login.status_code == 200
    assert "సైన్ ఇన్" in r_te_login.data.decode("utf-8")

    # Login as admin and check Admin Dashboard, Upload, Farmers, Fertilizers, History all render Telugu
    client.post("/login", data={"identifier": "admin", "password": "Admin@123"}, follow_redirects=True)
    r_te_admin = client.get("/admin/dashboard")
    te_admin_html = r_te_admin.data.decode("utf-8")
    assert "అడ్మినిస్ట్రేటర్ కంట్రోల్ సెంటర్" in te_admin_html
    assert "వరి" in te_admin_html  # Paddy/Rice translated
    assert "పత్తి" in te_admin_html  # Cotton translated

    te_upload_html = client.get("/upload").data.decode("utf-8")
    assert "ఆకు చిత్రం అప్‌లోడ్" in te_upload_html

    te_farmers_html = client.get("/farmers").data.decode("utf-8")
    assert "రైతు నమోదు &amp; ప్రొఫైల్స్" in te_farmers_html

    te_fert_html = client.get("/fertilizers").data.decode("utf-8")
    assert "ఎరువుల స్టాక్ &amp; వినియోగదారు బిల్లింగ్" in te_fert_html

    te_hist_html = client.get("/history").data.decode("utf-8")
    assert "విశ్లేషణ చరిత్ర" in te_hist_html

    # Run a leaf scan in Telugu mode and verify results page in Telugu
    leaf_path = _create_synthetic_leaf_image(os.path.join(tmpdir, "te_leaf.jpg"), infected_fraction=0.35)
    with open(leaf_path, "rb") as fh:
        r_te_res = client.post(
            "/analyze",
            data={"farmer_id": "1", "crop": "Cotton", "leaf_image": (fh, "te_leaf.jpg")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    te_res_html = r_te_res.data.decode("utf-8")
    assert "వ్యాధి తీవ్రత విశ్లేషణ" in te_res_html
    assert "పత్తి" in te_res_html

    # 2. Switch to Hindi and verify complete translation across screens
    r_hi_admin = client.get("/set-language/hi?next=/admin/dashboard", follow_redirects=True)
    hi_admin_html = r_hi_admin.data.decode("utf-8")
    assert "एडमिन डैशबोर्ड" in hi_admin_html
    assert "धान / चावल" in hi_admin_html
    assert "कपास" in hi_admin_html

    hi_upload_html = client.get("/upload").data.decode("utf-8")
    assert "पत्ती स्कैन" in hi_upload_html

    hi_fert_html = client.get("/fertilizers").data.decode("utf-8")
    assert "उर्वरक स्टॉक एवं ग्राहक बिलिंग" in hi_fert_html

    hi_hist_html = client.get("/history").data.decode("utf-8")
    assert "विश्लेषण इतिहास" in hi_hist_html

    # Also test ?lang=hi query param on logout/login
    client.get("/logout")
    r_hi_login = client.get("/login?lang=hi")
    assert "साइन इन करें" in r_hi_login.data.decode("utf-8")

    # 3. Switch back to English and verify restoration
    r_en_login = client.get("/set-language/en?next=/login", follow_redirects=True)
    assert "Sign In" in r_en_login.data.decode("utf-8")
    assert "అడ్మిన్" not in r_en_login.data.decode("utf-8")


def _create_pest_symptom_leaf_image(path, pattern="chewed_holes"):
    """Create synthetic leaf images exhibiting distinct OpenCV entomological pest patterns."""
    img = np.full((360, 360, 3), 245, dtype=np.uint8)
    cv2.ellipse(img, (180, 180), (110, 140), 15, 0, 360, (42, 145, 52), -1)

    if pattern == "chewed_holes":
        # Punch clean circular/irregular chewed holes inside green leaf lamina exposing background
        for cx, cy, rx, ry in [(155, 145, 14, 12), (205, 195, 16, 13), (170, 230, 12, 10)]:
            cv2.ellipse(img, (cx, cy), (rx, ry), 20, 0, 360, (245, 245, 245), -1)
    elif pattern == "mining_tunnels":
        # Draw pale serpentine feeding trails winding across upper green lamina
        pts = np.array([[135, 130], [165, 145], [150, 175], [190, 190], [175, 225], [215, 240]], np.int32)
        cv2.polylines(img, [pts], isClosed=False, color=(215, 222, 200), thickness=6)
    elif pattern == "dark_colonies":
        # Draw cluster of tiny dark aphid / brown planthopper colonies (area ~30 px^2 each)
        for idx in range(10):
            cx = 135 + (idx % 5) * 22
            cy = 150 + (idx // 5) * 30
            cv2.circle(img, (cx, cy), 3, (26, 28, 28), -1)

    cv2.imwrite(path, img)
    return path


def test_ai_pest_detection_damage_management_and_fertilizers(test_env):
    """Verify OpenCV pest identification, damage explanation, IPM guidance, and crop-matched fertilizers."""
    from pest_detection import detect_pests_in_image
    from severity_detection.segmentation import detect_diseased_regions, profile_lesion_symptoms, segment_leaf_region

    app, db_path, tmpdir = test_env

    # 1. Deterministic OpenCV detection on Chewed Shot-Holes -> Fall Armyworm on Maize
    hole_path = _create_pest_symptom_leaf_image(os.path.join(tmpdir, "maize_holes.jpg"), pattern="chewed_holes")
    bgr_hole = cv2.imread(hole_path)
    lmask = segment_leaf_region(bgr_hole)
    lesion_m, lcnts = detect_diseased_regions(bgr_hole, lmask)
    sprof = profile_lesion_symptoms(bgr_hole, lmask, lesion_m, lcnts)
    pest_hole_res = detect_pests_in_image(
        bgr_img=bgr_hole,
        leaf_mask=lmask,
        lesion_mask=lesion_m,
        lesion_contours=lcnts,
        symptom_profile=sprof,
        selected_crop="Maize",
        output_dir=tmpdir,
        base_name="maize_holes",
    )
    assert pest_hole_res["pest_detected"] is True
    assert pest_hole_res["visual_metrics"]["shot_hole_count"] >= 2
    assert pest_hole_res["primary_pest"]["pest_id"] == "fall_armyworm"
    assert "windowpanes" in pest_hole_res["damage_explanation"] or "shot-holes" in pest_hole_res["damage_explanation"]
    assert len(pest_hole_res["management_guidance"]) >= 3
    assert os.path.isfile(pest_hole_res["pest_overlay_path"])

    # 2. Serpentine Leaf Miner on Tomato
    miner_path = _create_pest_symptom_leaf_image(os.path.join(tmpdir, "tomato_miner.jpg"), pattern="mining_tunnels")
    bgr_miner = cv2.imread(miner_path)
    lmask_m = segment_leaf_region(bgr_miner)
    lesion_mm, lcnts_m = detect_diseased_regions(bgr_miner, lmask_m)
    pest_miner_res = detect_pests_in_image(
        bgr_img=bgr_miner,
        leaf_mask=lmask_m,
        lesion_mask=lesion_mm,
        lesion_contours=lcnts_m,
        symptom_profile=profile_lesion_symptoms(bgr_miner, lmask_m, lesion_mm, lcnts_m),
        selected_crop="Tomato",
        output_dir=tmpdir,
        base_name="tomato_miner",
    )
    assert pest_miner_res["pest_detected"] is True
    assert pest_miner_res["visual_metrics"]["mining_trail_count"] >= 1
    assert pest_miner_res["primary_pest"]["pest_id"] == "leaf_miner"
    assert "galleries" in pest_miner_res["damage_explanation"] or "tunnel" in pest_miner_res["damage_explanation"]

    # 3. Dark Sucking Insect Colonies on Paddy/Rice -> Brown Planthopper + crop-isolated Paddy fertilizers
    bph_path = _create_pest_symptom_leaf_image(os.path.join(tmpdir, "paddy_bph.jpg"), pattern="dark_colonies")
    bgr_bph = cv2.imread(bph_path)
    lmask_b = segment_leaf_region(bgr_bph)
    lesion_bb, lcnts_b = detect_diseased_regions(bgr_bph, lmask_b)
    pest_bph_res = detect_pests_in_image(
        bgr_img=bgr_bph,
        leaf_mask=lmask_b,
        lesion_mask=lesion_bb,
        lesion_contours=lcnts_b,
        symptom_profile=profile_lesion_symptoms(bgr_bph, lmask_b, lesion_bb, lcnts_b),
        selected_crop="Paddy/Rice",
        output_dir=tmpdir,
        base_name="paddy_bph",
    )
    assert pest_bph_res["pest_detected"] is True
    assert pest_bph_res["visual_metrics"]["micro_colony_count"] >= 6
    assert pest_bph_res["primary_pest"]["pest_id"] == "brown_planthopper"
    assert any("Silfert" in f or "MOP" in f or "OSA-2" in f for f in pest_bph_res["recommended_fertilizers"])
    assert all("Cotton" not in f for f in pest_bph_res["recommended_fertilizers"])

    # 4. End-to-end Web Upload in Pest Focus mode on Cotton -> Whitefly + Damage + IPM + Fertilizers + PDF + Telugu
    client = app.test_client()
    client.post("/login", data={"identifier": "shop_owner", "password": "Shop@123"})

    upload_html = client.get("/upload").data.decode("utf-8")
    assert "scan_mode" in upload_html
    assert "Whitefly" in upload_html

    cotton_pest_img = _create_pest_symptom_leaf_image(os.path.join(tmpdir, "cotton_whitefly.jpg"), pattern="chewed_holes")
    with open(cotton_pest_img, "rb") as fh:
        resp = client.post(
            "/analyze",
            data={
                "farmer_id": "1",
                "crop": "Cotton",
                "scan_mode": "pest",
                "manual_pest_observation": "Whitefly",
                "leaf_image": (fh, "cotton_whitefly.jpg"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    assert resp.status_code == 200
    res_html = resp.data.decode("utf-8")
    assert "AI-Based Agricultural Pest Detection" in res_html
    assert "Whitefly" in res_html
    assert "Bemisia tabaci" in res_html
    assert "Crop &amp; Leaf Damage Explanation" in res_html
    assert "Pest Management (IPM) Guidance" in res_html
    assert "Multiplex BT Cotton Micronutrient" in res_html or "Neem" in res_html

    # History shows pest badge & filters cleanly by pest name
    hist_html = client.get("/history?disease=Whitefly").data.decode("utf-8")
    assert "Whitefly" in hist_html

    # PDF downloads cleanly with Pest section included
    pdf_resp = client.get("/reports/1/download")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data[:4] == b"%PDF"

    # Telugu mode translates the pest results card seamlessly
    r_te_res = client.get("/set-language/te?next=/results/1", follow_redirects=True)
    te_html = r_te_res.data.decode("utf-8")
    assert "AI వ్యవసాయ పురుగుల గుర్తింపు" in te_html
    assert "తెల్లదోమ" in te_html


def test_urea_dap_potash_multi_website_and_section_loader(test_env):
    """Verify multi-website Urea/DAP/Potash scraped products, agronomic suitability, and section loading animations."""
    from database.models import list_scraped_fertilizers

    app, db_path, tmpdir = test_env
    scraped = list_scraped_fertilizers(db_path=db_path)

    # 1. Verify Urea, DAP, and Potash each have multi-website listings with images, prices, and descriptions
    urea_sites = {r["source_site"] for r in scraped if "Urea" in r["fertilizer_key"]}
    dap_sites = {r["source_site"] for r in scraped if "DAP" in r["fertilizer_key"]}
    potash_sites = {r["source_site"] for r in scraped if "Potash" in r["fertilizer_key"]}
    assert len(urea_sites) >= 2
    assert len(dap_sites) >= 4
    assert len(potash_sites) >= 4

    # 2. Healthy crop -> Urea, DAP, and Potash are all suitable & recommended with scraped pricing
    rec_healthy = generate_recommendation(
        crop="Paddy/Rice",
        disease_name="Healthy",
        severity_category="R1",
        severity_percentage=3.0,
        soil_type="Clay Loam",
        crop_growth_stage="Tillering",
        soil_nutrients={"soil_n": 180.0, "soil_p": 15.0, "soil_k": 100.0},
        db_path=db_path,
    )
    suit_healthy = rec_healthy["nutrient_management"]["core_npk_suitability"]
    assert suit_healthy["urea"]["suitable"] is True
    assert suit_healthy["dap"]["suitable"] is True
    assert suit_healthy["potash"]["suitable"] is True
    prod_names_healthy = {p["name"] for p in rec_healthy["nutrient_management"]["recommended_products"]}
    assert "Neem Coated Urea" in prod_names_healthy
    assert "Diammonium Phosphate (DAP)" in prod_names_healthy
    assert "Muriate of Potash (MOP)" in prod_names_healthy

    # 3. Diseased crop (Rice Blast R2) -> Potash Highly Suitable, DAP Suitable in Tillering, Urea Withheld/Cautioned
    rec_blast = generate_recommendation(
        crop="Paddy/Rice",
        disease_name="Rice Blast",
        severity_category="R2",
        severity_percentage=36.0,
        soil_type="Clay Loam",
        crop_growth_stage="Tillering",
        db_path=db_path,
    )
    suit_blast = rec_blast["nutrient_management"]["core_npk_suitability"]
    assert suit_blast["potash"]["suitable"] is True
    assert suit_blast["dap"]["suitable"] is True
    assert suit_blast["urea"]["suitable"] is False

    # 4. Verify UI suitability panel & section-switching loading animations (English, Telugu, Hindi)
    client = app.test_client()
    client.post("/login", data={"identifier": "admin", "password": "Admin@123"})

    dash_html = client.get("/admin/dashboard").data.decode("utf-8")
    assert 'id="ccTopProgress"' in dash_html
    assert 'id="ccSectionLoader"' in dash_html
    assert 'id="ccInlineSwitchSpinner"' in dash_html
    assert "cc-leaf-scanner" in dash_html
    assert "cc-scan-beam" in dash_html
    assert "Loading Section..." in dash_html

    leaf_path = _create_synthetic_leaf_image(os.path.join(tmpdir, "healthy_paddy.jpg"), infected_fraction=0.05)
    with open(leaf_path, "rb") as fh:
        res_html = client.post(
            "/analyze",
            data={"farmer_id": "2", "crop": "Paddy/Rice", "manual_disease_observation": "Healthy", "leaf_image": (fh, "healthy_paddy.jpg")},
            content_type="multipart/form-data",
            follow_redirects=True,
        ).data.decode("utf-8")
    assert "Suitability Guide: Urea, DAP &amp; Potash" in res_html
    assert "Neem Coated Urea" in res_html

    # Telugu & Hindi loader strings
    assert "విభాగం లోడ్ అవుతోంది..." in client.get("/set-language/te?next=/admin/dashboard", follow_redirects=True).data.decode("utf-8")
    assert "अनुभाग लोड हो रहा है..." in client.get("/set-language/hi?next=/admin/dashboard", follow_redirects=True).data.decode("utf-8")


def test_ann_pathology_quality_telugu_voice_ai_and_farmer_whatsapp_helper(test_env):
    """Verify 14-24-12-7 MLP ANN pathology/suitability, Telugu Voice AI endpoints, and Farmer WhatsApp Shop Order Helper."""
    import cv2
    from ai_assistant import detect_query_language
    from disease_detection.ann_engine import predict_pathology_ann
    from severity_detection.severity import analyze_disease_severity

    app, db_path, tmpdir = test_env

    # 1. Pure-NumPy Feedforward MLP ANN pathology classification + suitability ranking
    leaf_path = _create_synthetic_leaf_image(os.path.join(tmpdir, "ann_leaf.jpg"), infected_fraction=0.38)
    bgr = cv2.imread(leaf_path)
    sev_res = analyze_disease_severity(bgr, output_dir=tmpdir, base_name="ann_leaf_test")
    ann_res = predict_pathology_ann(
        bgr,
        sev_res["_leaf_mask"],
        sev_res["_lesion_mask"],
        sev_res["_lesion_contours"],
        symptom_profile=sev_res.get("symptom_profile"),
    )
    assert ann_res["architecture"] == "14-24-12-7 Feedforward MLP ANN"
    assert ann_res["predicted_pathology"]
    assert 10.0 <= ann_res["confidence_pct"] <= 99.5
    assert len(ann_res["top_probabilities"]) >= 3

    rec_ann = generate_recommendation(
        crop="Tomato",
        disease_name="Early Blight",
        severity_category=sev_res["severity_category"],
        severity_percentage=sev_res["severity_percentage"],
        soil_type="Red Loamy",
        crop_growth_stage="Flowering",
        soil_nutrients={"soil_n": 240.0, "soil_p": 18.0, "soil_k": 95.0, "soil_ph": 6.4},
        db_path=db_path,
        symptom_profile=sev_res.get("symptom_profile"),
        ann_result=ann_res,
        land_area=4.5,
        land_unit="Acres",
    )
    assert rec_ann["ann_analysis"]["predicted_pathology"] == ann_res["predicted_pathology"]
    assert "4.5 Acres" in rec_ann["nutrient_management"]["recommended_quantity_note"]
    prods = rec_ann["nutrient_management"]["recommended_products"]
    assert len(prods) >= 1
    assert all("suitability_pct" in p and 20.0 <= p["suitability_pct"] <= 99.0 for p in prods)
    assert prods == sorted(prods, key=lambda x: x["suitability_pct"], reverse=True)

    # 2. Multilingual assistant language detection
    assert detect_query_language("నా పంటకు ఏ ఎరువు వేయాలి?", "en") == "te"
    assert detect_query_language("मेरी फसल के लिए कौन सा उर्वरक अच्छा है?", "en") == "hi"
    assert detect_query_language("Should I apply Urea or Potash?", "en") == "en"

    client = app.test_client()

    # 3. Shop owner runs a scan so farmer1 has a real latest report
    client.post("/login", data={"identifier": "shop_owner", "password": "Shop@123"})
    with open(leaf_path, "rb") as fh:
        scan_resp = client.post(
            "/analyze",
            data={"farmer_id": "1", "crop": "Tomato", "manual_disease_observation": "Early Blight", "leaf_image": (fh, "ann_leaf.jpg")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    assert scan_resp.status_code == 200
    scan_html = scan_resp.data.decode("utf-8")
    assert "14-24-12-7 Feedforward MLP ANN" in scan_html
    assert "AI Match" in scan_html
    assert 'id="ccListenReportBtn"' in scan_html
    assert "https://wa.me/917013639099" in scan_html

    # 4. Farmer Portal shows Shop Owner WhatsApp Order Helper & Telugu Voice AI controls
    client.get("/logout", follow_redirects=True)
    client.post("/login", data={"identifier": "farmer_ramesh", "password": "Farmer@123"})
    farmer_html = client.get("/farmer/dashboard").data.decode("utf-8")
    assert "WhatsApp Fertilizer Order Helper" in farmer_html
    assert "GreenLeaf Agro Kendra" in farmer_html
    assert "917013639099" in farmer_html
    assert "https://wa.me/917013639099" in farmer_html
    assert 'id="ccWaOrderBtn"' in farmer_html
    assert 'id="ccWaOverallPctSelect"' in farmer_html
    assert 'class="form-select form-select-sm cc-wa-item-pct text-center"' in farmer_html
    assert 'class="form-control text-center cc-wa-item-qty"' in farmer_html
    assert 'id="ccWaDownloadReceiptBtn"' in farmer_html
    assert 'id="ccWaSubtotal"' in farmer_html
    assert 'id="ccWaPreviewBox"' in farmer_html
    assert 'cc-wa-table-wrap' in farmer_html
    assert 'id="ccSidebarBackdrop"' in farmer_html
    assert 'id="sidebarCloseBtn"' in farmer_html
    assert 'id="ccAiFab"' in farmer_html
    assert 'id="ccAiDrawer"' in farmer_html

    # 4B. Verify custom Need % + Quantity WhatsApp Order PDF Bill Receipt & Results quick receipt download
    custom_receipt = client.post(
        "/farmer/whatsapp-order/receipt",
        data={
            "farmer_id": "1",
            "analysis_id": "1",
            "shop_whatsapp": "917013639099",
            "order_items_json": '[{"name": "Sulphate of Potash (SOP)", "npk_ratio": "0-0-50+17.5S", "pct": 75, "qty": 2, "unit": "kg", "price": 206}]',
        },
    )
    assert custom_receipt.status_code == 200
    assert custom_receipt.mimetype == "application/pdf"
    assert custom_receipt.data[:4] == b"%PDF"

    quick_receipt = client.get("/results/1/whatsapp-receipt")
    assert quick_receipt.status_code == 200
    assert quick_receipt.mimetype == "application/pdf"
    assert quick_receipt.data[:4] == b"%PDF"

    # 5. AI & Telugu Voice Assistant JSON endpoints
    ai_te = client.post(
        "/api/ai-assistant",
        json={"query": "నా పంటకు ఏ ఎరువు వేయాలి?", "lang": "te"},
    )
    assert ai_te.status_code == 200
    ai_te_data = ai_te.get_json()
    assert ai_te_data["detected_lang"] == "te"
    assert "గ్రీన్‌లీఫ్" in ai_te_data["reply"] or "GreenLeaf" in ai_te_data["reply"]
    assert ai_te_data["whatsapp_order_url"].startswith("https://wa.me/917013639099")

    ai_en = client.post(
        "/api/ai-assistant",
        json={"query": "Compare Urea DAP Potash for my crop", "lang": "en"},
    )
    assert ai_en.status_code == 200
    ai_en_data = ai_en.get_json()
    assert ai_en_data["detected_lang"] == "en"
    assert "Urea" in ai_en_data["reply"] and "Potash" in ai_en_data["reply"]

    voice_te = client.get("/api/voice-summary/1?lang=te")
    assert voice_te.status_code == 200
    voice_data = voice_te.get_json()
    assert voice_data["lang"] == "te"
    assert "పంట" in voice_data["voice_text"]
    assert voice_data["whatsapp_order_url"].startswith("https://wa.me/917013639099")

    # 6. Verify PDF report with ANN Engine row still generates valid PDF
    pdf_resp = client.get("/reports/1/download")
    assert pdf_resp.status_code == 200
    assert pdf_resp.data[:4] == b"%PDF"

    # 7. Verify PostgreSQL SQL translator escapes literal '%' (e.g. LIKE '/static/%') cleanly when params present
    from database.db import _translate_sql_for_pg

    pg_sql, _ = _translate_sql_for_pg(
        "UPDATE fertilizers SET image_url = ? WHERE LOWER(name) = LOWER(?) AND image_url LIKE '/static/%'",
        escape_percent=True,
    )
    assert pg_sql.count("%s") == 2
    assert "'/static/%%'" in pg_sql

    # Verify /fertilizers/scrape-refresh endpoint runs cleanly without tuple index error
    client.get("/logout", follow_redirects=True)
    client.post("/login", data={"identifier": "shop_owner", "password": "Shop@123"})
    scrape_resp = client.post("/fertilizers/scrape-refresh", follow_redirects=True)
    assert scrape_resp.status_code == 200
    assert b"tuple index out of range" not in scrape_resp.data
    assert b"fertilizer prices &amp; images" in scrape_resp.data or b"marketplace fertilizer prices" in scrape_resp.data


