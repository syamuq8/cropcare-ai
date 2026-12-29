"""Main Flask web application for AI-Based Plant Disease Detection, Severity Analysis & Fertilizer Recommendation."""

import io
import os
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import wraps

from flask import (
    Flask,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename

from config import Config
from database.db import init_db, is_postgres_target
from storage.blob_storage import fetch_blob_bytes, is_blob_configured, is_remote_url, upload_file_to_blob
from database.models import (
    assign_crop_to_farmer,
    authenticate_user,
    create_crop,
    create_disease,
    create_farmer,
    create_fertilizer,
    create_recommendation_rule,
    create_sale_bill,
    create_user_account,
    delete_crop,
    delete_disease,
    delete_farmer,
    delete_fertilizer,
    delete_recommendation_rule,
    delete_user,
    ensure_crop_exists,
    get_analysis_by_id,
    get_dashboard_analytics,
    get_default_shop_owner,
    get_farmer_by_id,
    get_farmer_by_user_id,
    get_sale_by_id,
    get_shop_contact_for_farmer,
    get_user_by_id,
    list_analysis_history,
    list_crops,
    list_diseases,
    list_farmer_crops,
    list_farmers,
    list_fertilizers,
    list_recommendations_admin,
    list_sales_history,
    list_scraped_fertilizers,
    list_shop_contacts,
    list_shop_inventory,
    list_users,
    remove_farmer_crop,
    save_disease_analysis,
    toggle_user_status,
    update_analysis_pdf_path,
    update_crop,
    update_disease,
    update_farmer,
    update_fertilizer_and_inventory,
    update_inventory_stock_price,
    update_recommendation_rule,
    update_user_account,
)
from disease_detection.ann_engine import predict_pathology_ann
from disease_detection.dataset_setup import inspect_dataset_directories
from disease_detection.predict import get_model_status, predict_plant_disease
from disease_detection.preprocessing import preprocess_leaf_image
from fertilizer_recommendation.recommendation import generate_recommendation
from fertilizer_recommendation.scraper import refresh_scraped_fertilizers
from reports.pdf_generator import generate_analysis_pdf, generate_sale_bill_pdf, generate_whatsapp_order_receipt_pdf
from severity_detection.severity import analyze_disease_severity
from pest_detection import detect_pests_in_image, get_pest_catalog_list
from ai_assistant import answer_agronomy_query, build_report_voice_summary, build_whatsapp_order_url
from utils.i18n import (
    SUPPORTED_LANGUAGES,
    VALID_LANG_CODES,
    get_js_i18n_bundle,
    get_localized_severity_banner,
    get_translator,
    translate_term,
)


SOIL_TYPES = [
    "Red Loamy",
    "Black Cotton",
    "Clay Loam",
    "Sandy Loam",
    "Alluvial",
    "Laterite",
]

GROWTH_STAGES = [
    "Seedling",
    "Vegetative",
    "Tillering",
    "Flowering",
    "Fruiting",
    "Grain Filling",
    "Bunch Development",
    "Maturity",
]


def create_app(test_config=None):
    """Application factory creating and configuring the Flask instance."""
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    Config.ensure_directories()
    init_db(app.config.get("DATABASE_PATH"))

    @app.before_request
    def ensure_runtime_ready():
        """Ensure writable dirs, database, and selected UI language persist across requests."""
        q_lang = (request.args.get("lang") or "").strip().lower()
        if q_lang in VALID_LANG_CODES:
            session["lang"] = q_lang
        elif not session.get("lang"):
            cookie_lang = (request.cookies.get("cropcare_lang") or "").strip().lower()
            if cookie_lang in VALID_LANG_CODES:
                session["lang"] = cookie_lang

        db_path = app.config.get("DATABASE_PATH")
        for d in (
            app.config.get("UPLOAD_FOLDER"),
            app.config.get("PROCESSED_FOLDER"),
            app.config.get("SEGMENTATION_FOLDER"),
            app.config.get("REPORT_FOLDER"),
        ):
            if d:
                os.makedirs(d, exist_ok=True)
        if db_path:
            if is_postgres_target(db_path):
                init_db(db_path)
            elif not os.path.isfile(db_path):
                init_db(db_path)

    # ------------------------------------------------------------------
    # Helpers & Context Processors
    # ------------------------------------------------------------------

    def to_media_url(abs_path):
        """Convert an absolute local path or cloud Blob URL into an accessible URL."""
        if not abs_path:
            return None
        if is_remote_url(abs_path):
            return abs_path
        abs_norm = os.path.abspath(abs_path)
        upload_root = os.path.abspath(app.config["UPLOAD_FOLDER"])
        model_root = os.path.abspath(app.config["MODEL_DIR"])
        if abs_norm.startswith(upload_root):
            rel = os.path.relpath(abs_norm, upload_root).replace("\\", "/")
            return url_for("serve_media", category="uploads", subpath=rel)
        if abs_norm.startswith(model_root):
            rel = os.path.relpath(abs_norm, model_root).replace("\\", "/")
            return url_for("serve_media", category="models", subpath=rel)
        return None

    def _get_current_user():
        if hasattr(g, "_cached_user"):
            return g._cached_user
        user = None
        if session.get("user_id"):
            user = get_user_by_id(session["user_id"], db_path=app.config.get("DATABASE_PATH"))
            if not user:
                session.clear()
        g._cached_user = user
        return user

    @app.context_processor
    def inject_global_context():
        user = _get_current_user()
        lang = session.get("lang") or request.cookies.get("cropcare_lang") or "en"
        if lang not in VALID_LANG_CODES:
            lang = "en"
        return {
            "current_user": user,
            "current_lang": lang,
            "supported_languages": SUPPORTED_LANGUAGES,
            "t": get_translator(lang),
            "tr_term": lambda v: translate_term(v, lang),
            "sev_banner": lambda cat, title, summary: get_localized_severity_banner(cat, lang, title, summary),
            "js_i18n": get_js_i18n_bundle(lang),
            "model_status": get_model_status(),
            "supported_crops": app.config["SUPPORTED_CROPS"],
            "soil_types": SOIL_TYPES,
            "growth_stages": GROWTH_STAGES,
            "to_media_url": to_media_url,
            "is_vercel": Config.IS_VERCEL,
        }

    def login_required(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if not session.get("user_id"):
                flash("Please sign in to access this page.", "warning")
                return redirect(url_for("login", next=request.path))
            user = _get_current_user()
            if not user:
                flash("Session expired or server instance reset. Please sign in again.", "warning")
                return redirect(url_for("login"))
            return fn(*args, **kwargs)

        return wrapper

    def role_required(*roles):
        def decorator(fn):
            @wraps(fn)
            def wrapper(*args, **kwargs):
                if not session.get("user_id"):
                    flash("Please sign in to continue.", "warning")
                    return redirect(url_for("login"))
                if session.get("role") not in roles:
                    flash("You do not have permission to access that section.", "danger")
                    return redirect(url_for("dashboard_redirect"))
                return fn(*args, **kwargs)

            return wrapper

        return decorator

    def _allowed_extension(filename):
        return (
            "." in filename
            and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]
        )

    def _active_shop_owner_id():
        db_path = app.config.get("DATABASE_PATH")
        if session.get("role") == "shop_owner":
            shop = get_default_shop_owner(user_id=session.get("user_id"), db_path=db_path)
            if shop:
                return shop["id"]
        shop = get_default_shop_owner(db_path=db_path)
        return shop["id"] if shop else None

    # ------------------------------------------------------------------
    # Authentication & Dashboard Routing (Module 1)
    # ------------------------------------------------------------------

    @app.route("/set-language/<lang_code>", methods=["GET", "POST"])
    def set_language(lang_code):
        code = (lang_code or "en").strip().lower()
        if code not in VALID_LANG_CODES:
            code = "en"
        session["lang"] = code
        target = request.form.get("next") or request.args.get("next") or request.referrer or url_for("index")
        if not target.startswith("/"):
            # Strip scheme/host if referrer was absolute same-origin URL
            from urllib.parse import urlparse
            parsed = urlparse(target)
            target = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        resp = redirect(target)
        resp.set_cookie("cropcare_lang", code, max_age=365 * 24 * 3600, samesite="Lax")
        return resp

    @app.route("/")
    def index():
        if session.get("user_id"):
            return redirect(url_for("dashboard_redirect"))
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if session.get("user_id"):
            return redirect(url_for("dashboard_redirect"))
        if request.method == "POST":
            identifier = request.form.get("identifier", "").strip()
            password = request.form.get("password", "")
            try:
                user = authenticate_user(identifier, password, db_path=app.config.get("DATABASE_PATH"))
            except ValueError as exc:
                flash(str(exc), "danger")
                return render_template("login.html")

            if not user:
                flash("Invalid credentials or inactive account.", "danger")
                return render_template("login.html")

            session.clear()
            session.permanent = True
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["full_name"] = user["full_name"]
            session["role"] = user["role"]
            session["shop_owner_id"] = user.get("shop_owner_id")
            session["farmer_profile_id"] = user.get("farmer_profile_id")

            flash(f"Welcome back, {user['full_name']}!", "success")
            return redirect(url_for("dashboard_redirect"))

        return render_template("login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if session.get("user_id"):
            return redirect(url_for("dashboard_redirect"))
        if request.method == "POST":
            role = request.form.get("role", "shop_owner").strip()
            if role not in ("shop_owner", "farmer"):
                flash("Self-registration is available for Fertilizer Shop Owners and Farmers.", "danger")
                return render_template("register.html")

            try:
                create_user_account(
                    username=request.form.get("username"),
                    email=request.form.get("email"),
                    full_name=request.form.get("full_name"),
                    password=request.form.get("password"),
                    role=role,
                    phone=request.form.get("phone"),
                    shop_details={
                        "shop_name": request.form.get("shop_name"),
                        "license_number": request.form.get("license_number"),
                        "address": request.form.get("address"),
                        "district": request.form.get("district"),
                        "state": request.form.get("state"),
                        "gst_number": request.form.get("gst_number"),
                    },
                    farmer_details={
                        "mobile_number": request.form.get("phone"),
                        "village": request.form.get("village"),
                        "district": request.form.get("district"),
                        "state": request.form.get("state"),
                        "crop": request.form.get("crop"),
                        "land_area": request.form.get("land_area") or 2.0,
                        "soil_type": request.form.get("soil_type"),
                        "crop_growth_stage": request.form.get("crop_growth_stage"),
                    },
                    db_path=app.config.get("DATABASE_PATH"),
                )
                flash("Registration successful! Please sign in with your credentials.", "success")
                return redirect(url_for("login"))
            except ValueError as exc:
                flash(str(exc), "danger")
            except Exception as exc:
                flash(f"Registration failed: {exc}", "danger")

        return render_template("register.html")

    @app.route("/logout")
    def logout():
        session.clear()
        flash("You have been logged out securely.", "info")
        return redirect(url_for("login"))

    @app.route("/dashboard")
    @login_required
    def dashboard_redirect():
        role = session.get("role")
        if role == "admin":
            return redirect(url_for("admin_dashboard"))
        if role == "shop_owner":
            return redirect(url_for("shop_dashboard"))
        return redirect(url_for("farmer_dashboard"))

    # ------------------------------------------------------------------
    # Role Dashboards (Module 2 & Role Views)
    # ------------------------------------------------------------------

    @app.route("/admin/dashboard")
    @role_required("admin")
    def admin_dashboard():
        db_path = app.config.get("DATABASE_PATH")
        analytics = get_dashboard_analytics(db_path=db_path)
        users = list_users(db_path=db_path)
        return render_template(
            "admin_dashboard.html",
            analytics=analytics,
            users=users,
            farmer_users=[u for u in users if u["role"] == "farmer"],
            farmers=list_farmers(db_path=db_path),
            crops=list_crops(db_path=db_path),
            diseases=list_diseases(db_path=db_path),
            fertilizers=list_fertilizers(db_path=db_path),
            recommendations=list_recommendations_admin(db_path=db_path),
            inventory=list_shop_inventory(db_path=db_path),
            scraped_offers=list_scraped_fertilizers(db_path=db_path),
            dataset_info=inspect_dataset_directories(),
        )

    @app.route("/admin/farmers/create", methods=["POST"])
    @role_required("admin")
    def admin_create_farmer():
        db_path = app.config.get("DATABASE_PATH")
        try:
            farmer_id = create_farmer(
                request.form.to_dict(),
                registered_by_user_id=session.get("user_id"),
                db_path=db_path,
            )
            flash("Farmer profile registered from Admin Portal.", "success")
            if request.form.get("next") == "upload":
                return redirect(url_for("upload_page", farmer_id=farmer_id))
        except Exception as exc:
            flash(f"Could not register farmer: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-farmers")

    @app.route("/admin/farmers/<int:farmer_id>/update", methods=["POST"])
    @role_required("admin")
    def admin_update_farmer(farmer_id):
        try:
            update_farmer(farmer_id, request.form.to_dict(), db_path=app.config.get("DATABASE_PATH"))
            flash("Farmer profile updated successfully.", "success")
        except Exception as exc:
            flash(f"Could not update farmer profile: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-farmers")

    @app.route("/admin/farmers/<int:farmer_id>/assign-crop", methods=["POST"])
    @role_required("admin")
    def admin_assign_crop_to_farmer(farmer_id):
        db_path = app.config.get("DATABASE_PATH")
        custom_crop = (request.form.get("new_crop_name") or "").strip()
        selected_crop = (request.form.get("crop_name") or "").strip()
        crop_to_assign = custom_crop or selected_crop
        try:
            _, canonical_crop = assign_crop_to_farmer(
                farmer_id=farmer_id,
                crop_name=crop_to_assign,
                land_area=request.form.get("land_area"),
                soil_type=request.form.get("soil_type"),
                crop_growth_stage=request.form.get("crop_growth_stage"),
                notes=request.form.get("notes", ""),
                assigned_by_user_id=session.get("user_id"),
                make_primary=(request.form.get("make_primary") == "1"),
                db_path=db_path,
            )
            flash(f"Crop '{canonical_crop}' added to farmer for analysis and visible in Farmer login.", "success")
            if request.form.get("action") == "analyze":
                return redirect(url_for("upload_page", farmer_id=farmer_id, crop=canonical_crop))
        except Exception as exc:
            flash(f"Could not assign crop to farmer: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-farmers")

    @app.route("/admin/farmers/<int:farmer_id>/crops/<int:farmer_crop_id>/remove", methods=["POST"])
    @role_required("admin")
    def admin_remove_farmer_crop(farmer_id, farmer_crop_id):
        try:
            remove_farmer_crop(farmer_crop_id, farmer_id=farmer_id, db_path=app.config.get("DATABASE_PATH"))
            flash("Assigned crop removed from farmer.", "info")
        except Exception as exc:
            flash(f"Could not remove crop: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-farmers")

    @app.route("/admin/users/create", methods=["POST"])
    @role_required("admin")
    def admin_create_user():
        try:
            create_user_account(
                username=request.form.get("username"),
                email=request.form.get("email"),
                full_name=request.form.get("full_name"),
                password=request.form.get("password"),
                role=request.form.get("role", "shop_owner"),
                phone=request.form.get("phone"),
                shop_details={"shop_name": request.form.get("shop_name")},
                db_path=app.config.get("DATABASE_PATH"),
            )
            flash("User account created successfully.", "success")
        except Exception as exc:
            flash(f"Could not create user: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-users")

    @app.route("/admin/users/<int:user_id>/update", methods=["POST"])
    @role_required("admin")
    def admin_update_user(user_id):
        payload = request.form.to_dict()
        if user_id == session.get("user_id"):
            payload["role"] = "admin"
            payload["is_active"] = "1"
        try:
            update_user_account(user_id, payload, db_path=app.config.get("DATABASE_PATH"))
            flash("User account updated successfully.", "success")
        except Exception as exc:
            flash(f"Could not update user: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-users")

    @app.route("/admin/users/<int:user_id>/toggle", methods=["POST"])
    @role_required("admin")
    def admin_toggle_user(user_id):
        if user_id == session.get("user_id"):
            flash("You cannot deactivate your own active admin account.", "warning")
            return redirect(url_for("admin_dashboard") + "#tab-users")
        target = get_user_by_id(user_id, db_path=app.config.get("DATABASE_PATH"))
        if target:
            toggle_user_status(user_id, not bool(target["is_active"]), db_path=app.config.get("DATABASE_PATH"))
            flash(f"Updated status for {target['username']}.", "success")
        return redirect(url_for("admin_dashboard") + "#tab-users")

    @app.route("/admin/users/<int:user_id>/delete", methods=["POST"])
    @role_required("admin")
    def admin_delete_user(user_id):
        if user_id == session.get("user_id"):
            flash("Cannot delete your own logged-in account.", "danger")
            return redirect(url_for("admin_dashboard") + "#tab-users")
        delete_user(user_id, db_path=app.config.get("DATABASE_PATH"))
        flash("User deleted.", "info")
        return redirect(url_for("admin_dashboard") + "#tab-users")

    @app.route("/admin/crops/create", methods=["POST"])
    @role_required("admin")
    def admin_create_crop():
        try:
            create_crop(
                name=request.form.get("name"),
                scientific_name=request.form.get("scientific_name"),
                typical_stages=request.form.get("typical_stages"),
                description=request.form.get("description"),
                db_path=app.config.get("DATABASE_PATH"),
            )
            flash("Crop added to catalog.", "success")
        except Exception as exc:
            flash(f"Could not add crop: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-crops")

    @app.route("/admin/crops/<int:crop_id>/update", methods=["POST"])
    @role_required("admin")
    def admin_update_crop(crop_id):
        try:
            update_crop(
                crop_id=crop_id,
                name=request.form.get("name"),
                scientific_name=request.form.get("scientific_name"),
                typical_stages=request.form.get("typical_stages"),
                description=request.form.get("description"),
                is_supported=(request.form.get("is_supported", "1") == "1"),
                db_path=app.config.get("DATABASE_PATH"),
            )
            flash("Crop updated successfully.", "success")
        except Exception as exc:
            flash(f"Could not update crop: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-crops")

    @app.route("/admin/crops/<int:crop_id>/delete", methods=["POST"])
    @role_required("admin")
    def admin_delete_crop(crop_id):
        try:
            delete_crop(crop_id, db_path=app.config.get("DATABASE_PATH"))
            flash("Crop removed from catalog.", "info")
        except Exception as exc:
            flash(f"Could not remove crop: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-crops")

    @app.route("/admin/diseases/create", methods=["POST"])
    @role_required("admin")
    def admin_create_disease():
        try:
            create_disease(
                crop_id=int(request.form.get("crop_id")),
                class_key=request.form.get("class_key"),
                name=request.form.get("name"),
                pathogen_type=request.form.get("pathogen_type"),
                symptoms=request.form.get("symptoms"),
                prevention_guidance=request.form.get("prevention_guidance"),
                is_healthy=1 if request.form.get("is_healthy") == "1" else 0,
                db_path=app.config.get("DATABASE_PATH"),
            )
            flash("Disease definition added.", "success")
        except Exception as exc:
            flash(f"Could not add disease: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-crops")

    @app.route("/admin/diseases/<int:disease_id>/update", methods=["POST"])
    @role_required("admin")
    def admin_update_disease(disease_id):
        try:
            update_disease(
                disease_id=disease_id,
                crop_id=int(request.form.get("crop_id")),
                class_key=request.form.get("class_key"),
                name=request.form.get("name"),
                pathogen_type=request.form.get("pathogen_type"),
                symptoms=request.form.get("symptoms"),
                prevention_guidance=request.form.get("prevention_guidance"),
                is_healthy=1 if request.form.get("is_healthy") == "1" else 0,
                db_path=app.config.get("DATABASE_PATH"),
            )
            flash("Disease updated successfully.", "success")
        except Exception as exc:
            flash(f"Could not update disease: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-crops")

    @app.route("/admin/diseases/<int:disease_id>/delete", methods=["POST"])
    @role_required("admin")
    def admin_delete_disease(disease_id):
        try:
            delete_disease(disease_id, db_path=app.config.get("DATABASE_PATH"))
            flash("Disease deleted from catalog.", "info")
        except Exception as exc:
            flash(f"Could not delete disease: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-crops")

    @app.route("/admin/fertilizers/<int:fertilizer_id>/update", methods=["POST"])
    @role_required("admin")
    def admin_update_fertilizer(fertilizer_id):
        db_path = app.config.get("DATABASE_PATH")
        shop_id = request.form.get("shop_owner_id", type=int) or _active_shop_owner_id()
        try:
            update_fertilizer_and_inventory(
                fertilizer_id,
                request.form.to_dict(),
                shop_owner_id=shop_id,
                db_path=db_path,
            )
            flash("Fertilizer & shop inventory updated successfully.", "success")
        except Exception as exc:
            flash(f"Could not update fertilizer: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-fertilizers")

    @app.route("/admin/recommendations/create", methods=["POST"])
    @role_required("admin")
    def admin_create_recommendation():
        try:
            create_recommendation_rule(request.form.to_dict(), db_path=app.config.get("DATABASE_PATH"))
            flash("Agronomic recommendation rule saved.", "success")
        except Exception as exc:
            flash(f"Could not save recommendation rule: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-recs")

    @app.route("/admin/recommendations/<int:rec_id>/update", methods=["POST"])
    @role_required("admin")
    def admin_update_recommendation(rec_id):
        try:
            update_recommendation_rule(rec_id, request.form.to_dict(), db_path=app.config.get("DATABASE_PATH"))
            flash("Recommendation rule updated successfully.", "success")
        except Exception as exc:
            flash(f"Could not update recommendation rule: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-recs")

    @app.route("/admin/recommendations/<int:rec_id>/delete", methods=["POST"])
    @role_required("admin")
    def admin_delete_recommendation(rec_id):
        try:
            delete_recommendation_rule(rec_id, db_path=app.config.get("DATABASE_PATH"))
            flash("Recommendation rule deleted.", "info")
        except Exception as exc:
            flash(f"Could not delete recommendation rule: {exc}", "danger")
        return redirect(url_for("admin_dashboard") + "#tab-recs")

    @app.route("/shop/dashboard")
    @role_required("shop_owner", "admin")
    def shop_dashboard():
        db_path = app.config.get("DATABASE_PATH")
        shop_id = _active_shop_owner_id()
        analytics = get_dashboard_analytics(db_path=db_path)
        inventory = list_shop_inventory(shop_owner_id=shop_id, db_path=db_path)
        low_stock_items = [i for i in inventory if float(i["stock_quantity"]) <= float(i["reorder_level"])]
        sales = list_sales_history(shop_owner_id=shop_id, db_path=db_path)[:6]
        farmers = list_farmers(db_path=db_path)[:6]
        shop = get_default_shop_owner(user_id=session.get("user_id"), db_path=db_path)
        return render_template(
            "shop_dashboard.html",
            analytics=analytics,
            shop=shop,
            inventory=inventory,
            low_stock_items=low_stock_items,
            sales=sales,
            recent_farmers=farmers,
            dataset_info=inspect_dataset_directories(),
        )

    @app.route("/farmer/dashboard")
    @role_required("farmer", "admin")
    def farmer_dashboard():
        db_path = app.config.get("DATABASE_PATH")
        farmer = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)
        if not farmer and session.get("role") == "admin":
            farmers = list_farmers(db_path=db_path)
            farmer = farmers[0] if farmers else None
        analyses = (
            list_analysis_history(farmer_id=farmer["id"], db_path=db_path)
            if farmer
            else []
        )
        farmer_crops = list_farmer_crops(farmer["id"], db_path=db_path) if farmer else []
        shop_contact = get_shop_contact_for_farmer(farmer=farmer, db_path=db_path)
        shop_contacts = list_shop_contacts(db_path=db_path)
        shop_inventory = list_shop_inventory(
            shop_owner_id=(shop_contact.get("shop_owner_id") or shop_contact.get("id")) if shop_contact else None,
            db_path=db_path,
        )
        latest_analysis = get_analysis_by_id(analyses[0]["id"], db_path=db_path) if analyses else None
        rec_products = (
            ((latest_analysis.get("recommendation") or {}).get("nutrient_management") or {}).get("recommended_products")
            or []
        ) if latest_analysis else []
        if not rec_products and shop_inventory:
            rec_products = [
                {
                    "name": item.get("name"),
                    "selling_price": item.get("selling_price", 0),
                    "unit": item.get("unit", "kg"),
                    "suitability_pct": None,
                    "stock_quantity": item.get("stock_quantity", 0),
                    "npk_ratio": item.get("npk_ratio", "-"),
                }
                for item in shop_inventory[:6]
            ]
        default_wa_url = build_whatsapp_order_url(
            shop_contact.get("whatsapp_digits") if shop_contact else "",
            farmer=farmer,
            analysis=latest_analysis,
            selected_products=rec_products[:3],
            lang=session.get("lang", "en"),
            shop_contact=shop_contact,
        )
        return render_template(
            "farmer_dashboard.html",
            farmer=farmer,
            farmer_crops=farmer_crops,
            analyses=analyses,
            crops=list_crops(db_path=db_path),
            shop_contact=shop_contact,
            shop_contacts=shop_contacts,
            shop_inventory=shop_inventory,
            latest_analysis=latest_analysis,
            recommended_order_items=rec_products,
            default_wa_url=default_wa_url,
        )

    # ------------------------------------------------------------------
    # Farmer Management (Module 3)
    # ------------------------------------------------------------------

    @app.route("/farmers")
    @role_required("shop_owner", "admin")
    def farmer_management():
        db_path = app.config.get("DATABASE_PATH")
        q = request.args.get("q", "").strip()
        farmers = list_farmers(search_query=q, db_path=db_path)
        crops = list_crops(db_path=db_path)
        return render_template(
            "farmer_management.html",
            farmers=farmers,
            crops=crops,
            search_query=q,
        )

    @app.route("/farmers/create", methods=["POST"])
    @role_required("shop_owner", "admin")
    def farmer_create():
        db_path = app.config.get("DATABASE_PATH")
        try:
            farmer_id = create_farmer(
                request.form.to_dict(),
                registered_by_user_id=session.get("user_id"),
                db_path=db_path,
            )
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                farmer = get_farmer_by_id(farmer_id, db_path=db_path)
                return jsonify({"success": True, "farmer": farmer})
            flash("Farmer registered successfully.", "success")
            next_url = request.form.get("next")
            if next_url == "upload":
                return redirect(url_for("upload_page", farmer_id=farmer_id))
        except Exception as exc:
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"success": False, "error": str(exc)}), 400
            flash(f"Farmer registration error: {exc}", "danger")
        return redirect(url_for("farmer_management"))

    @app.route("/farmers/<int:farmer_id>/update", methods=["POST"])
    @role_required("shop_owner", "admin")
    def farmer_update(farmer_id):
        try:
            update_farmer(farmer_id, request.form.to_dict(), db_path=app.config.get("DATABASE_PATH"))
            flash("Farmer details updated successfully.", "success")
        except Exception as exc:
            flash(f"Update error: {exc}", "danger")
        return redirect(url_for("farmer_management"))

    @app.route("/farmers/<int:farmer_id>/delete", methods=["POST"])
    @role_required("shop_owner", "admin")
    def farmer_remove(farmer_id):
        try:
            delete_farmer(farmer_id, db_path=app.config.get("DATABASE_PATH"))
            flash("Farmer record deleted.", "info")
        except Exception as exc:
            flash(f"Cannot delete farmer: {exc}", "danger")
        return redirect(url_for("farmer_management"))

    # ------------------------------------------------------------------
    # Image Upload, Preprocessing, AI Disease Detection & Severity (Modules 4-8)
    # ------------------------------------------------------------------

    @app.route("/upload")
    @login_required
    def upload_page():
        db_path = app.config.get("DATABASE_PATH")
        selected_farmer_id = request.args.get("farmer_id", type=int)
        selected_crop = request.args.get("crop", "").strip()
        if session.get("role") == "farmer":
            farmer = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)
            farmers = [farmer] if farmer else []
            selected_farmer_id = farmer["id"] if farmer else None
            if not selected_crop and farmer:
                selected_crop = farmer["crop"]
        else:
            farmers = list_farmers(db_path=db_path)
        crops = list_crops(db_path=db_path)
        diseases = list_diseases(db_path=db_path)
        pests = get_pest_catalog_list()
        return render_template(
            "upload.html",
            farmers=farmers,
            crops=crops,
            diseases=diseases,
            pests=pests,
            selected_farmer_id=selected_farmer_id,
            selected_crop=selected_crop,
            dataset_info=inspect_dataset_directories(),
        )

    @app.route("/analyze", methods=["POST"])
    @login_required
    def analyze_leaf():
        db_path = app.config.get("DATABASE_PATH")
        farmer_id = request.form.get("farmer_id", type=int)
        selected_crop = request.form.get("crop", "").strip()
        custom_crop = request.form.get("custom_crop", "").strip()
        notes = request.form.get("notes", "").strip()
        scan_mode = (request.form.get("scan_mode", "combined") or "combined").strip().lower()
        if scan_mode not in ("combined", "disease", "pest"):
            scan_mode = "combined"
        manual_observation = request.form.get("manual_disease_observation", "").strip()
        custom_disease = request.form.get("custom_disease_observation", "").strip()
        manual_pest = request.form.get("manual_pest_observation", "").strip()
        custom_pest = request.form.get("custom_pest_observation", "").strip()

        if session.get("role") == "farmer":
            own_farmer = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)
            if own_farmer:
                farmer_id = own_farmer["id"]

        farmer = get_farmer_by_id(farmer_id, db_path=db_path) if farmer_id else None
        if not farmer:
            flash("Please select or register a farmer before uploading a leaf image.", "danger")
            return redirect(url_for("upload_page"))

        if selected_crop == "__custom__" or custom_crop:
            selected_crop = custom_crop or farmer["crop"]
        if not selected_crop:
            selected_crop = farmer["crop"]
        selected_crop = ensure_crop_exists(selected_crop, db_path=db_path)

        file = request.files.get("leaf_image")
        if not file or not file.filename:
            flash("Please choose or capture a plant leaf image (JPG, JPEG, or PNG).", "danger")
            return redirect(url_for("upload_page", farmer_id=farmer_id))

        if not _allowed_extension(file.filename):
            flash("Invalid file format. Only JPG, JPEG, and PNG images are accepted.", "danger")
            return redirect(url_for("upload_page", farmer_id=farmer_id))

        analysis_code = f"AGRI-{datetime.now().strftime('%Y%m%d%H%M%S')}-F{farmer['id']}-{uuid.uuid4().hex[:4].upper()}"
        safe_orig = secure_filename(file.filename)
        base_name = f"{analysis_code}_{os.path.splitext(safe_orig)[0][:24]}"
        ext = os.path.splitext(safe_orig)[1].lower() or ".jpg"
        original_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{base_name}_original{ext}")
        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
        file.save(original_path)

        try:
            # Module 5: OpenCV Preprocessing
            prep_res = preprocess_leaf_image(
                original_path,
                output_dir=app.config["PROCESSED_FOLDER"],
                base_name=base_name,
            )

            # Module 6: Genuine CNN Inference (returns explicit untrained status if no trained weights exist)
            pred_res = predict_plant_disease(
                prep_res["cnn_rgb_uint8"],
                selected_crop,
                output_dir=app.config["PROCESSED_FOLDER"],
                base_name=base_name,
            )

            # Module 7: Deterministic OpenCV Leaf Segmentation & R1-R4 Severity Analysis
            sev_res = analyze_disease_severity(
                prep_res["bgr_enhanced"],
                output_dir=app.config["SEGMENTATION_FOLDER"],
                base_name=base_name,
            )

            # Module 7B: AI & OpenCV Agricultural Pest Detection + Damage/IPM Assessment
            observed_disease = custom_disease or manual_observation
            observed_pest = custom_pest or manual_pest
            pest_res = detect_pests_in_image(
                bgr_img=prep_res["bgr_enhanced"],
                leaf_mask=sev_res["_leaf_mask"],
                lesion_mask=sev_res["_lesion_mask"],
                lesion_contours=sev_res["_lesion_contours"],
                symptom_profile=sev_res.get("symptom_profile"),
                selected_crop=selected_crop or pred_res["predicted_crop"],
                predicted_disease=observed_disease or pred_res["predicted_disease"],
                manual_pest_observation=manual_pest,
                custom_pest_observation=custom_pest,
                scan_mode=scan_mode,
                output_dir=app.config["SEGMENTATION_FOLDER"],
                base_name=base_name,
            )
            if observed_pest:
                ptag = f"Field/custom pest input: {observed_pest}"
                notes = f"{notes} | {ptag}" if notes else ptag

            # Module 6B: Pure-NumPy Feedforward MLP ANN Pathology & Nutrient Pattern Classifier
            ann_res = predict_pathology_ann(
                prep_res["bgr_enhanced"],
                sev_res["_leaf_mask"],
                sev_res["_lesion_mask"],
                sev_res["_lesion_contours"],
                symptom_profile=sev_res.get("symptom_profile"),
                pest_metrics=pest_res.get("visual_metrics"),
            )

            # Ensure live multi-site scraped fertilizer catalog is populated when online
            if not app.config.get("TESTING"):
                try:
                    cached_live = [r for r in list_scraped_fertilizers(db_path=db_path) if r.get("is_live")]
                    if not cached_live:
                        refresh_scraped_fertilizers(db_path=db_path, timeout=3.0)
                except Exception:
                    pass

            # Module 8: Universal Agronomic Fertilizer, Pest IPM & Disease Management Recommendation
            advisory_disease = observed_disease or pred_res["predicted_disease"]
            if observed_disease:
                tag = f"Field/custom disease input used for advisory: {observed_disease}"
                notes = f"{notes} | {tag}" if notes else tag

            recommendation = generate_recommendation(
                crop=selected_crop or pred_res["predicted_crop"],
                disease_name=advisory_disease,
                severity_category=sev_res["severity_category"],
                severity_percentage=sev_res["severity_percentage"],
                soil_type=farmer["soil_type"],
                crop_growth_stage=farmer["crop_growth_stage"],
                soil_nutrients={
                    "soil_n": farmer.get("soil_n"),
                    "soil_p": farmer.get("soil_p"),
                    "soil_k": farmer.get("soil_k"),
                    "soil_ph": farmer.get("soil_ph"),
                },
                model_trained=pred_res["is_trained"],
                shop_owner_id=_active_shop_owner_id(),
                db_path=db_path,
                symptom_profile=sev_res.get("symptom_profile"),
                pest_result=pest_res,
                ann_result=ann_res,
                land_area=farmer.get("land_area"),
                land_unit=farmer.get("land_unit", "Acres"),
            )

            # Upload images in parallel to permanent Vercel Blob storage when configured
            upload_jobs = [
                (original_path, f"analyses/{analysis_code}/{os.path.basename(original_path)}"),
                (prep_res["preprocessed_image_path"], f"analyses/{analysis_code}/{os.path.basename(prep_res['preprocessed_image_path'])}"),
                (prep_res["grayscale_image_path"], f"analyses/{analysis_code}/{os.path.basename(prep_res['grayscale_image_path'])}"),
                (sev_res["segmented_leaf_path"], f"analyses/{analysis_code}/{os.path.basename(sev_res['segmented_leaf_path'])}"),
                (sev_res["highlighted_disease_path"], f"analyses/{analysis_code}/{os.path.basename(sev_res['highlighted_disease_path'])}"),
            ]
            if is_blob_configured():
                with ThreadPoolExecutor(max_workers=6) as pool:
                    stored_urls = list(pool.map(lambda job: upload_file_to_blob(job[0], job[1]), upload_jobs))
            else:
                stored_urls = [job[0] for job in upload_jobs]

            stored_original, stored_preprocessed, stored_grayscale, stored_segmented, stored_highlighted = stored_urls

            pest_overlay_local = pest_res.get("pest_overlay_path")
            if pest_overlay_local and os.path.isfile(pest_overlay_local):
                stored_pest_overlay = (
                    upload_file_to_blob(
                        pest_overlay_local,
                        f"analyses/{analysis_code}/{os.path.basename(pest_overlay_local)}",
                    )
                    if is_blob_configured()
                    else pest_overlay_local
                )
                recommendation.setdefault("pest_analysis", {})["pest_overlay_path"] = stored_pest_overlay

            cnn_gradcam_stored = None
            cnn_input_stored = None
            if pred_res.get("cnn_input_image_path") and os.path.isfile(pred_res["cnn_input_image_path"]):
                cnn_input_stored = (
                    upload_file_to_blob(
                        pred_res["cnn_input_image_path"],
                        f"analyses/{analysis_code}/{os.path.basename(pred_res['cnn_input_image_path'])}",
                    )
                    if is_blob_configured()
                    else pred_res["cnn_input_image_path"]
                )
            if pred_res.get("cnn_gradcam_path") and os.path.isfile(pred_res["cnn_gradcam_path"]):
                cnn_gradcam_stored = (
                    upload_file_to_blob(
                        pred_res["cnn_gradcam_path"],
                        f"analyses/{analysis_code}/{os.path.basename(pred_res['cnn_gradcam_path'])}",
                    )
                    if is_blob_configured()
                    else pred_res["cnn_gradcam_path"]
                )
            recommendation["cnn_visuals"] = {
                "processed_by_cnn": bool(pred_res.get("is_trained")),
                "cnn_input_image_path": cnn_input_stored,
                "cnn_gradcam_path": cnn_gradcam_stored,
                "four_stage_images": [
                    stored_original,
                    cnn_input_stored or stored_preprocessed,
                    stored_segmented,
                    cnn_gradcam_stored or stored_highlighted,
                ],
            }

            # Module 12: Persist analysis in database (Neon Postgres on Vercel / SQLite locally)
            analysis_record = {
                "analysis_code": analysis_code,
                "farmer_id": farmer["id"],
                "analyzed_by_user_id": session.get("user_id"),
                "selected_crop": selected_crop,
                "predicted_crop": pred_res["predicted_crop"],
                "predicted_disease": pred_res["predicted_disease"],
                "predicted_class_key": pred_res["predicted_class_key"],
                "is_healthy": pred_res["is_healthy"],
                "model_status": pred_res["model_status"],
                "prediction_status": pred_res["prediction_status"],
                "confidence_score": pred_res["confidence_score"],
                "top_predictions": pred_res["top_predictions"],
                "total_leaf_area_px": sev_res["total_leaf_area_px"],
                "infected_leaf_area_px": sev_res["infected_leaf_area_px"],
                "healthy_leaf_area_px": sev_res["healthy_leaf_area_px"],
                "severity_percentage": sev_res["severity_percentage"],
                "severity_category": sev_res["severity_category"],
                "severity_label": sev_res["severity_label"],
                "original_image_path": stored_original,
                "preprocessed_image_path": stored_preprocessed,
                "grayscale_image_path": stored_grayscale,
                "segmented_leaf_path": stored_segmented,
                "highlighted_disease_path": stored_highlighted,
                "recommendation": recommendation,
                "notes": notes,
            }
            analysis_id = save_disease_analysis(analysis_record, db_path=db_path)
            assign_crop_to_farmer(
                farmer_id=farmer["id"],
                crop_name=selected_crop,
                land_area=farmer["land_area"],
                soil_type=farmer["soil_type"],
                crop_growth_stage=farmer["crop_growth_stage"],
                notes="Analyzed via diagnostic upload",
                assigned_by_user_id=session.get("user_id"),
                make_primary=False,
                db_path=db_path,
            )

            # Module 10: Generate PDF Report using local scratch images, then upload PDF to Blob if configured
            saved_full = get_analysis_by_id(analysis_id, db_path=db_path)
            saved_full_local = dict(saved_full)
            saved_full_local["original_image_path"] = original_path
            saved_full_local["preprocessed_image_path"] = prep_res["preprocessed_image_path"]
            saved_full_local["segmented_leaf_path"] = sev_res["segmented_leaf_path"]
            saved_full_local["highlighted_disease_path"] = sev_res["highlighted_disease_path"]
            if pest_overlay_local and os.path.isfile(pest_overlay_local):
                saved_full_local["recommendation"] = dict(saved_full_local.get("recommendation") or {})
                saved_full_local["recommendation"]["pest_analysis"] = dict(saved_full_local["recommendation"].get("pest_analysis") or {})
                saved_full_local["recommendation"]["pest_analysis"]["pest_overlay_path"] = pest_overlay_local
            pdf_local_path = generate_analysis_pdf(saved_full_local, output_dir=app.config["REPORT_FOLDER"])
            stored_pdf_path = upload_file_to_blob(pdf_local_path, f"reports/{os.path.basename(pdf_local_path)}", content_type="application/pdf")
            update_analysis_pdf_path(analysis_id, stored_pdf_path, db_path=db_path)

            flash_msg = f"Analysis {analysis_code} completed: {sev_res['severity_category']} ({sev_res['severity_percentage']}% infected area)."
            if pest_res.get("pest_detected") and pest_res.get("primary_pest"):
                flash_msg += f" Pest identified: {pest_res['primary_pest']['name']} ({pest_res['risk_level']})."
            flash(flash_msg, "success")
            return redirect(url_for("analysis_results", analysis_id=analysis_id))

        except ValueError as exc:
            if os.path.isfile(original_path):
                try:
                    os.remove(original_path)
                except OSError:
                    pass
            flash(f"Image validation failed: {exc}", "danger")
            return redirect(url_for("upload_page", farmer_id=farmer_id))
        except Exception as exc:
            flash(f"Analysis failed: {exc}", "danger")
            return redirect(url_for("upload_page", farmer_id=farmer_id))

    @app.route("/results/<int:analysis_id>")
    @login_required
    def analysis_results(analysis_id):
        db_path = app.config.get("DATABASE_PATH")
        analysis = get_analysis_by_id(analysis_id, db_path=db_path)
        if not analysis:
            abort(404)
        if session.get("role") == "farmer":
            farmer = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)
            if farmer and analysis["farmer_id"] != farmer["id"]:
                flash("You can only view your own analysis reports.", "danger")
                return redirect(url_for("farmer_dashboard"))
        farmer_row = get_farmer_by_id(analysis["farmer_id"], db_path=db_path)
        shop_contact = get_shop_contact_for_farmer(farmer=farmer_row, db_path=db_path)
        whatsapp_order_url = build_whatsapp_order_url(
            shop_contact.get("whatsapp_digits") if shop_contact else "",
            farmer=farmer_row,
            analysis=analysis,
            lang=session.get("lang", "en"),
            shop_contact=shop_contact,
        )
        return render_template(
            "results.html",
            analysis=analysis,
            shop_contact=shop_contact,
            whatsapp_order_url=whatsapp_order_url,
        )

    # ------------------------------------------------------------------
    # PDF Report Download (Module 10)
    # ------------------------------------------------------------------

    @app.route("/reports/<int:analysis_id>/download")
    @login_required
    def download_report(analysis_id):
        db_path = app.config.get("DATABASE_PATH")
        analysis = get_analysis_by_id(analysis_id, db_path=db_path)
        if not analysis:
            abort(404)
        if session.get("role") == "farmer":
            farmer = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)
            if farmer and analysis["farmer_id"] != farmer["id"]:
                abort(403)
        pdf_path = analysis.get("pdf_report_path")
        if pdf_path and is_remote_url(pdf_path):
            try:
                pdf_bytes = fetch_blob_bytes(pdf_path)
                return send_file(
                    io.BytesIO(pdf_bytes),
                    mimetype="application/pdf",
                    as_attachment=True,
                    download_name=f"{analysis['analysis_code']}_Report.pdf",
                )
            except Exception:
                pdf_path = None

        if not pdf_path or not os.path.isfile(pdf_path):
            pdf_local = generate_analysis_pdf(analysis, output_dir=app.config["REPORT_FOLDER"])
            pdf_path = upload_file_to_blob(pdf_local, f"reports/{os.path.basename(pdf_local)}", content_type="application/pdf")
            update_analysis_pdf_path(analysis_id, pdf_path, db_path=db_path)
            if is_remote_url(pdf_path):
                pdf_bytes = fetch_blob_bytes(pdf_path)
                return send_file(
                    io.BytesIO(pdf_bytes),
                    mimetype="application/pdf",
                    as_attachment=True,
                    download_name=f"{analysis['analysis_code']}_Report.pdf",
                )
        return send_file(
            pdf_path,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=os.path.basename(pdf_path),
        )

    # ------------------------------------------------------------------
    # Fertilizer Shop Management & Billing (Module 9)
    # ------------------------------------------------------------------

    @app.route("/fertilizers")
    @role_required("shop_owner", "admin")
    def fertilizer_management():
        db_path = app.config.get("DATABASE_PATH")
        q = request.args.get("q", "").strip()
        shop_id = _active_shop_owner_id()
        inventory = list_shop_inventory(shop_owner_id=shop_id, search_query=q, db_path=db_path)
        scraped_offers = list_scraped_fertilizers(search_query=q, db_path=db_path)
        farmers = list_farmers(db_path=db_path)
        sales = list_sales_history(shop_owner_id=shop_id, db_path=db_path)
        preselect_farmer = request.args.get("farmer_id", type=int)
        preselect_analysis = request.args.get("analysis_id", type=int)
        return render_template(
            "fertilizer.html",
            inventory=inventory,
            scraped_offers=scraped_offers,
            farmers=farmers,
            sales=sales,
            search_query=q,
            preselect_farmer=preselect_farmer,
            preselect_analysis=preselect_analysis,
        )

    @app.route("/fertilizers/scrape-refresh", methods=["POST"])
    @role_required("shop_owner", "admin")
    def fertilizers_scrape_refresh():
        db_path = app.config.get("DATABASE_PATH")
        try:
            summary = refresh_scraped_fertilizers(db_path=db_path, timeout=4.5)
            sites_label = ", ".join(summary["sites"])
            if summary["mode"] == "live":
                flash(
                    f"Web-scraped {summary['live_count']} live fertilizer prices & images from {sites_label}.",
                    "success",
                )
            else:
                flash(
                    f"Loaded {summary['live_count']} verified marketplace fertilizer prices & images ({sites_label}).",
                    "info",
                )
        except Exception as exc:
            flash(f"Web scraping refresh failed: {exc}", "danger")
        if request.form.get("next") == "admin":
            return redirect(url_for("admin_dashboard") + "#tab-fertilizers")
        return redirect(url_for("fertilizer_management"))

    @app.route("/fertilizers/create", methods=["POST"])
    @role_required("shop_owner", "admin")
    def fertilizer_create():
        db_path = app.config.get("DATABASE_PATH")
        shop_id = _active_shop_owner_id()
        try:
            create_fertilizer(
                request.form.to_dict(),
                shop_owner_id=shop_id,
                initial_stock=request.form.get("stock_quantity") or 0,
                db_path=db_path,
            )
            flash("Fertilizer added and stocked in inventory.", "success")
        except Exception as exc:
            flash(f"Could not add fertilizer: {exc}", "danger")
        return redirect(url_for("fertilizer_management"))

    @app.route("/fertilizers/<int:fertilizer_id>/update", methods=["POST"])
    @role_required("shop_owner", "admin")
    def fertilizer_update(fertilizer_id):
        db_path = app.config.get("DATABASE_PATH")
        shop_id = _active_shop_owner_id()
        try:
            update_fertilizer_and_inventory(
                fertilizer_id,
                request.form.to_dict(),
                shop_owner_id=shop_id,
                db_path=db_path,
            )
            flash("Fertilizer and stock details updated.", "success")
        except Exception as exc:
            flash(f"Could not update fertilizer: {exc}", "danger")
        return redirect(url_for("fertilizer_management"))

    @app.route("/fertilizers/<int:fertilizer_id>/delete", methods=["POST"])
    @role_required("shop_owner", "admin")
    def fertilizer_remove(fertilizer_id):
        try:
            delete_fertilizer(fertilizer_id, db_path=app.config.get("DATABASE_PATH"))
            flash("Fertilizer deleted from catalog.", "info")
        except Exception as exc:
            flash(f"Cannot delete fertilizer: {exc}", "danger")
        if request.form.get("next") == "admin":
            return redirect(url_for("admin_dashboard") + "#tab-fertilizers")
        return redirect(url_for("fertilizer_management"))

    @app.route("/inventory/<int:inventory_id>/update", methods=["POST"])
    @role_required("shop_owner", "admin")
    def inventory_quick_update(inventory_id):
        db_path = app.config.get("DATABASE_PATH")
        shop_id = _active_shop_owner_id() if session.get("role") == "shop_owner" else None
        try:
            update_inventory_stock_price(
                inventory_id,
                request.form.get("stock_quantity"),
                request.form.get("selling_price"),
                shop_owner_id=shop_id,
                db_path=db_path,
            )
            flash("Inventory stock and price updated.", "success")
        except Exception as exc:
            flash(f"Inventory update error: {exc}", "danger")
        return redirect(url_for("fertilizer_management"))

    @app.route("/billing/create", methods=["POST"])
    @role_required("shop_owner", "admin")
    def create_bill():
        db_path = app.config.get("DATABASE_PATH")
        shop_id = _active_shop_owner_id()
        if not shop_id:
            flash("No active fertilizer shop profile found.", "danger")
            return redirect(url_for("fertilizer_management"))

        farmer_id = request.form.get("farmer_id", type=int)
        analysis_id = request.form.get("analysis_id", type=int)
        discount = request.form.get("discount", 0.0)
        payment_method = request.form.get("payment_method", "Cash")

        fert_ids = request.form.getlist("fertilizer_id[]")
        quantities = request.form.getlist("quantity[]")
        items = []

        try:
            for fid, qty in zip(fert_ids, quantities):
                if fid and qty and float(qty) > 0:
                    items.append({"fertilizer_id": int(fid), "quantity": float(qty)})
            sale_id, bill_no = create_sale_bill(
                shop_owner_id=shop_id,
                farmer_id=farmer_id,
                items=items,
                discount=discount,
                payment_method=payment_method,
                analysis_id=analysis_id,
                db_path=db_path,
            )
            flash(f"Customer bill {bill_no} generated and stock updated!", "success")
            if request.form.get("action") == "issue_print":
                return redirect(url_for("print_sale_bill", sale_id=sale_id, auto=1))
        except Exception as exc:
            flash(f"Billing failed: {exc}", "danger")
        return redirect(url_for("fertilizer_management"))

    @app.route("/billing/<int:sale_id>/print")
    @role_required("shop_owner", "admin")
    def print_sale_bill(sale_id):
        db_path = app.config.get("DATABASE_PATH")
        sale = get_sale_by_id(sale_id, db_path=db_path)
        if not sale:
            abort(404)
        if session.get("role") == "shop_owner":
            active_shop = _active_shop_owner_id()
            if active_shop and sale["shop_owner_id"] != active_shop:
                abort(403)
        auto_print = request.args.get("auto") in ("1", "true", "yes")
        return render_template("bill_receipt.html", sale=sale, auto_print=auto_print)

    @app.route("/billing/<int:sale_id>/pdf")
    @role_required("shop_owner", "admin")
    def download_sale_bill_pdf(sale_id):
        db_path = app.config.get("DATABASE_PATH")
        sale = get_sale_by_id(sale_id, db_path=db_path)
        if not sale:
            abort(404)
        if session.get("role") == "shop_owner":
            active_shop = _active_shop_owner_id()
            if active_shop and sale["shop_owner_id"] != active_shop:
                abort(403)
        pdf_bytes = generate_sale_bill_pdf(sale)
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"{sale['bill_number']}.pdf",
        )

    # ------------------------------------------------------------------
    # History & Filtering (Module 11)
    # ------------------------------------------------------------------

    @app.route("/history")
    @login_required
    def analysis_history():
        db_path = app.config.get("DATABASE_PATH")
        q = request.args.get("q", "").strip()
        crop_filter = request.args.get("crop", "").strip()
        disease_filter = request.args.get("disease", "").strip()
        severity_filter = request.args.get("severity", "").strip()

        farmer_id = None
        if session.get("role") == "farmer":
            farmer = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)
            farmer_id = farmer["id"] if farmer else -1

        records = list_analysis_history(
            search_query=q,
            crop_filter=crop_filter,
            disease_filter=disease_filter,
            severity_filter=severity_filter,
            farmer_id=farmer_id,
            db_path=db_path,
        )
        crops = list_crops(db_path=db_path)
        diseases = list_diseases(db_path=db_path)
        return render_template(
            "history.html",
            records=records,
            crops=crops,
            diseases=diseases,
            filters={
                "q": q,
                "crop": crop_filter,
                "disease": disease_filter,
                "severity": severity_filter,
            },
        )

    # ------------------------------------------------------------------
    # Media & JSON APIs
    # ------------------------------------------------------------------

    @app.route("/media/<category>/<path:subpath>")
    @login_required
    def serve_media(category, subpath):
        if category == "uploads":
            return send_from_directory(app.config["UPLOAD_FOLDER"], subpath)
        if category == "models":
            return send_from_directory(app.config["MODEL_DIR"], subpath)
        abort(404)

    @app.route("/health")
    def health_check():
        return jsonify(
            {
                "status": "ok",
                "vercel": Config.IS_VERCEL,
                "database_backend": "postgres" if is_postgres_target(app.config.get("DATABASE_PATH")) else "sqlite",
                "blob_storage": is_blob_configured(),
                "model_status": get_model_status()["status"],
            }
        )

    @app.route("/api/analytics")
    @login_required
    def api_analytics():
        return jsonify(get_dashboard_analytics(db_path=app.config.get("DATABASE_PATH")))

    @app.route("/api/model-status")
    @login_required
    def api_model_status():
        return jsonify(
            {
                "model": get_model_status(),
                "datasets": inspect_dataset_directories(),
            }
        )

    @app.route("/api/ai-assistant", methods=["POST"])
    @login_required
    def api_ai_assistant():
        db_path = app.config.get("DATABASE_PATH")
        payload = request.get_json(silent=True) or request.form or {}
        query = (payload.get("query") or "").strip()
        req_lang = (payload.get("lang") or session.get("lang") or "en").strip().lower()
        if req_lang not in VALID_LANG_CODES:
            req_lang = session.get("lang", "en")

        farmer = None
        if session.get("role") == "farmer":
            farmer = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)

        latest_analysis = None
        raw_aid = payload.get("analysis_id")
        if raw_aid:
            try:
                aid = int(raw_aid)
                candidate = get_analysis_by_id(aid, db_path=db_path)
                if candidate:
                    if session.get("role") != "farmer" or (farmer and candidate["farmer_id"] == farmer["id"]):
                        latest_analysis = candidate
                        if not farmer:
                            farmer = get_farmer_by_id(candidate["farmer_id"], db_path=db_path)
            except (TypeError, ValueError):
                pass

        if not latest_analysis:
            if farmer:
                hist = list_analysis_history(farmer_id=farmer["id"], db_path=db_path)
            else:
                hist = list_analysis_history(db_path=db_path)
            if hist:
                latest_analysis = get_analysis_by_id(hist[0]["id"], db_path=db_path)
                if not farmer:
                    farmer = get_farmer_by_id(latest_analysis["farmer_id"], db_path=db_path)

        shop_contact = get_shop_contact_for_farmer(farmer=farmer, db_path=db_path)
        result = answer_agronomy_query(
            query,
            ui_lang=req_lang,
            farmer=farmer,
            latest_analysis=latest_analysis,
            shop_contact=shop_contact,
        )
        return jsonify(result)

    @app.route("/api/voice-summary/<int:analysis_id>")
    @login_required
    def api_voice_summary(analysis_id):
        db_path = app.config.get("DATABASE_PATH")
        analysis = get_analysis_by_id(analysis_id, db_path=db_path)
        if not analysis:
            abort(404)
        farmer = get_farmer_by_id(analysis["farmer_id"], db_path=db_path)
        if session.get("role") == "farmer":
            logged_farmer = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)
            if logged_farmer and analysis["farmer_id"] != logged_farmer["id"]:
                abort(403)
        req_lang = (request.args.get("lang") or session.get("lang") or "te").strip().lower()
        if req_lang not in VALID_LANG_CODES:
            req_lang = "te"
        shop_contact = get_shop_contact_for_farmer(farmer=farmer, db_path=db_path)
        voice_text = build_report_voice_summary(analysis, lang=req_lang, shop_contact=shop_contact)
        wa_url = build_whatsapp_order_url(
            shop_contact.get("whatsapp_digits") if shop_contact else "",
            farmer=farmer,
            analysis=analysis,
            lang=req_lang,
            shop_contact=shop_contact,
        )
        return jsonify(
            {
                "analysis_id": analysis_id,
                "lang": req_lang,
                "voice_text": voice_text,
                "whatsapp_order_url": wa_url,
            }
        )

    @app.route("/farmer/whatsapp-order/receipt", methods=["POST"])
    @login_required
    def download_whatsapp_order_receipt():
        import json as _json
        from datetime import datetime as _dt

        db_path = app.config.get("DATABASE_PATH")
        payload = request.get_json(silent=True) or {}
        if not payload:
            raw_items = request.form.get("order_items_json") or "[]"
            try:
                parsed_items = _json.loads(raw_items)
            except Exception:
                parsed_items = []
            payload = {
                "items": parsed_items,
                "analysis_id": request.form.get("analysis_id"),
                "farmer_id": request.form.get("farmer_id"),
                "shop_whatsapp": request.form.get("shop_whatsapp"),
                "shop_name": request.form.get("shop_name"),
                "owner_name": request.form.get("owner_name"),
            }

        farmer = None
        if session.get("role") == "farmer":
            farmer = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)
        if not farmer and payload.get("farmer_id"):
            try:
                farmer = get_farmer_by_id(int(payload["farmer_id"]), db_path=db_path)
            except (TypeError, ValueError):
                pass
        if not farmer:
            farmers = list_farmers(db_path=db_path)
            farmer = farmers[0] if farmers else {}

        analysis = None
        if payload.get("analysis_id"):
            try:
                cand = get_analysis_by_id(int(payload["analysis_id"]), db_path=db_path)
                if cand and (session.get("role") != "farmer" or cand["farmer_id"] == farmer.get("id")):
                    analysis = cand
            except (TypeError, ValueError):
                pass

        shop_contact = dict(get_shop_contact_for_farmer(farmer=farmer, db_path=db_path) or {})
        if payload.get("shop_whatsapp"):
            digits = "".join(ch for ch in str(payload["shop_whatsapp"]) if ch.isdigit())
            if len(digits) == 10:
                digits = f"91{digits}"
            if digits:
                shop_contact["whatsapp_digits"] = digits
        if payload.get("shop_name"):
            shop_contact["shop_name"] = str(payload["shop_name"])
        if payload.get("owner_name"):
            shop_contact["owner_name"] = str(payload["owner_name"])

        clean_items = []
        for raw_it in payload.get("items") or []:
            if not isinstance(raw_it, dict) or not raw_it.get("name"):
                continue
            try:
                qty = max(0.5, float(raw_it.get("qty") or 1))
                pct = max(10, min(200, int(float(raw_it.get("pct") or 100))))
                price = max(0.0, float(raw_it.get("price") or 0))
            except (TypeError, ValueError):
                continue
            clean_items.append(
                {
                    "name": str(raw_it["name"]),
                    "npk_ratio": str(raw_it.get("npk_ratio") or "-"),
                    "pct": pct,
                    "qty": qty,
                    "unit": str(raw_it.get("unit") or "kg"),
                    "price": price,
                }
            )

        if not clean_items and analysis:
            prods = (
                ((analysis.get("recommendation") or {}).get("nutrient_management") or {}).get("recommended_products")
                or []
            )[:3]
            for p in prods:
                clean_items.append(
                    {
                        "name": p.get("name"),
                        "npk_ratio": p.get("npk_ratio", "-"),
                        "pct": 100,
                        "qty": 1,
                        "unit": p.get("unit", "kg"),
                        "price": float(p.get("selling_price") or 0),
                    }
                )

        order_no = f"WA-ORD-{_dt.now().strftime('%Y%m%d%H%M%S')}"
        pdf_bytes = generate_whatsapp_order_receipt_pdf(
            {
                "order_no": order_no,
                "shop": shop_contact,
                "farmer": farmer,
                "analysis_code": (analysis or {}).get("analysis_code") or "Direct Shop Order",
                "disease": ((analysis or {}).get("recommendation") or {}).get("disease") or (analysis or {}).get("predicted_disease") or "-",
                "severity": (
                    f"{analysis.get('severity_category')} ({analysis.get('severity_percentage')}%)"
                    if analysis
                    else "-"
                ),
                "items": clean_items,
            }
        )
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"{order_no}_Receipt.pdf",
        )

    @app.route("/results/<int:analysis_id>/whatsapp-receipt")
    @login_required
    def quick_results_whatsapp_receipt(analysis_id):
        from datetime import datetime as _dt

        db_path = app.config.get("DATABASE_PATH")
        analysis = get_analysis_by_id(analysis_id, db_path=db_path)
        if not analysis:
            abort(404)
        farmer = get_farmer_by_id(analysis["farmer_id"], db_path=db_path)
        if session.get("role") == "farmer":
            logged = get_farmer_by_user_id(session.get("user_id"), db_path=db_path)
            if logged and analysis["farmer_id"] != logged["id"]:
                abort(403)
        shop_contact = get_shop_contact_for_farmer(farmer=farmer, db_path=db_path)
        prods = (
            ((analysis.get("recommendation") or {}).get("nutrient_management") or {}).get("recommended_products")
            or []
        )[:4]
        items = [
            {
                "name": p.get("name"),
                "npk_ratio": p.get("npk_ratio", "-"),
                "pct": 100,
                "qty": 1,
                "unit": p.get("unit", "kg"),
                "price": float(p.get("selling_price") or 0),
            }
            for p in prods
            if p.get("name")
        ]
        order_no = f"WA-{analysis['analysis_code']}"
        pdf_bytes = generate_whatsapp_order_receipt_pdf(
            {
                "order_no": order_no,
                "shop": shop_contact,
                "farmer": farmer,
                "analysis_code": analysis.get("analysis_code"),
                "disease": (analysis.get("recommendation") or {}).get("disease") or analysis.get("predicted_disease") or "-",
                "severity": f"{analysis.get('severity_category')} ({analysis.get('severity_percentage')}%)",
                "items": items,
            }
        )
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"{order_no}_Order_Receipt.pdf",
        )

    return app


app = create_app()
application = app


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
