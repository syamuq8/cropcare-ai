"""Validated database query and persistence helpers across all 11 SQLite tables."""

import json
import re
import uuid
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

from database.db import db_session


MOBILE_REGEX = re.compile(r"^[0-9+\-\s]{10,15}$")


def validate_non_empty(value, field_name):
    """Ensure required string fields are non-empty after stripping whitespace."""
    if value is None or not str(value).strip():
        raise ValueError(f"{field_name} is required.")
    return str(value).strip()


def validate_positive_float(value, field_name, allow_zero=False):
    """Parse and validate numeric quantities."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a valid number.")
    if allow_zero:
        if num < 0:
            raise ValueError(f"{field_name} cannot be negative.")
    else:
        if num <= 0:
            raise ValueError(f"{field_name} must be greater than zero.")
    return num


def validate_optional_float(value, field_name):
    """Parse optional float fields such as soil N, P, K, pH."""
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a valid number.")


# ---------------------------------------------------------------------------
# Users & Authentication
# ---------------------------------------------------------------------------

def get_user_by_id(user_id, db_path=None):
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT u.*, so.id AS shop_owner_id, so.shop_name, f.id AS farmer_profile_id
            FROM users u
            LEFT JOIN shop_owners so ON so.user_id = u.id
            LEFT JOIN farmers f ON f.user_id = u.id
            WHERE u.id = ?
            """,
            (user_id,),
        ).fetchone()
        return dict(row) if row else None


def get_user_by_login(identifier, db_path=None):
    """Lookup user by username or email."""
    ident = validate_non_empty(identifier, "Username or Email")
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT u.*, so.id AS shop_owner_id, so.shop_name, f.id AS farmer_profile_id
            FROM users u
            LEFT JOIN shop_owners so ON so.user_id = u.id
            LEFT JOIN farmers f ON f.user_id = u.id
            WHERE LOWER(u.username) = LOWER(?) OR LOWER(u.email) = LOWER(?)
            """,
            (ident, ident),
        ).fetchone()
        return dict(row) if row else None


def authenticate_user(identifier, password, db_path=None):
    """Verify credentials and return user dict if valid and active."""
    user = get_user_by_login(identifier, db_path=db_path)
    if not user:
        return None
    if not user["is_active"]:
        return None
    if not check_password_hash(user["password_hash"], password or ""):
        return None
    return user


def create_user_account(
    username,
    email,
    full_name,
    password,
    role,
    phone="",
    shop_details=None,
    farmer_details=None,
    db_path=None,
):
    """Create a user and optionally create linked shop_owners or farmers profile."""
    username = validate_non_empty(username, "Username")
    email = validate_non_empty(email, "Email")
    full_name = validate_non_empty(full_name, "Full Name")
    password = validate_non_empty(password, "Password")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    if role not in ("admin", "shop_owner", "farmer"):
        raise ValueError("Invalid role specified.")

    with db_session(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)",
            (username, email),
        ).fetchone()
        if existing:
            raise ValueError("An account with this username or email already exists.")

        cursor = conn.execute(
            """
            INSERT INTO users (username, email, full_name, password_hash, role, phone)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (username, email, full_name, generate_password_hash(password), role, (phone or "").strip()),
        )
        user_id = cursor.lastrowid

        if role == "shop_owner":
            details = shop_details or {}
            shop_name = validate_non_empty(details.get("shop_name") or f"{full_name} Agro Shop", "Shop Name")
            conn.execute(
                """
                INSERT INTO shop_owners (user_id, shop_name, license_number, address, district, state, gst_number)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    shop_name,
                    (details.get("license_number") or "").strip(),
                    (details.get("address") or "").strip(),
                    (details.get("district") or "").strip(),
                    (details.get("state") or "").strip(),
                    (details.get("gst_number") or "").strip(),
                ),
            )

        elif role == "farmer":
            details = farmer_details or {}
            mobile = (details.get("mobile_number") or phone or "9999999999").strip()
            crop_name = (details.get("crop") or "Tomato").strip()
            land_area = validate_positive_float(details.get("land_area") or 2.0, "Land Area")
            soil_type = (details.get("soil_type") or "Red Loamy").strip()
            growth_stage = (details.get("crop_growth_stage") or "Vegetative").strip()
            f_cur = conn.execute(
                """
                INSERT INTO farmers (
                    user_id, registered_by_user_id, farmer_name, mobile_number,
                    village, district, state, crop, land_area, land_unit,
                    soil_type, crop_growth_stage, soil_n, soil_p, soil_k, soil_ph
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    user_id,
                    full_name,
                    mobile,
                    (details.get("village") or "Local Village").strip(),
                    (details.get("district") or "Local District").strip(),
                    (details.get("state") or "Andhra Pradesh").strip(),
                    crop_name,
                    land_area,
                    (details.get("land_unit") or "Acres").strip(),
                    soil_type,
                    growth_stage,
                    validate_optional_float(details.get("soil_n"), "Soil N"),
                    validate_optional_float(details.get("soil_p"), "Soil P"),
                    validate_optional_float(details.get("soil_k"), "Soil K"),
                    validate_optional_float(details.get("soil_ph"), "Soil pH"),
                ),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO farmer_crops (
                    farmer_id, crop_name, land_area, soil_type, crop_growth_stage, notes, assigned_by_user_id
                ) VALUES (?, ?, ?, ?, ?, 'Primary farm crop', ?)
                """,
                (f_cur.lastrowid, crop_name, land_area, soil_type, growth_stage, user_id),
            )

        return user_id


def list_users(db_path=None):
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT u.id, u.username, u.email, u.full_name, u.role, u.phone, u.is_active, u.created_at,
                   so.shop_name, f.village, f.district
            FROM users u
            LEFT JOIN shop_owners so ON so.user_id = u.id
            LEFT JOIN farmers f ON f.user_id = u.id
            ORDER BY u.created_at DESC, u.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def update_user_account(user_id, data, db_path=None):
    """Update user profile, role, active state, and optional password reset."""
    full_name = validate_non_empty(data.get("full_name"), "Full Name")
    email = validate_non_empty(data.get("email"), "Email")
    role = validate_non_empty(data.get("role"), "Role")
    if role not in ("admin", "shop_owner", "farmer"):
        raise ValueError("Invalid role specified.")
    phone = (data.get("phone") or "").strip()
    is_active = 1 if str(data.get("is_active", "1")) in ("1", "true", "True", "on") else 0
    new_password = (data.get("new_password") or "").strip()
    if new_password and len(new_password) < 6:
        raise ValueError("New password must be at least 6 characters long.")

    with db_session(db_path) as conn:
        dup = conn.execute(
            "SELECT id FROM users WHERE LOWER(email) = LOWER(?) AND id != ?",
            (email, user_id),
        ).fetchone()
        if dup:
            raise ValueError("Another account already uses this email address.")

        if new_password:
            conn.execute(
                """
                UPDATE users SET
                    full_name = ?, email = ?, phone = ?, role = ?, is_active = ?,
                    password_hash = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (full_name, email, phone, role, is_active, generate_password_hash(new_password), user_id),
            )
        else:
            conn.execute(
                """
                UPDATE users SET
                    full_name = ?, email = ?, phone = ?, role = ?, is_active = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (full_name, email, phone, role, is_active, user_id),
            )

        if role == "shop_owner":
            has_shop = conn.execute("SELECT id FROM shop_owners WHERE user_id = ?", (user_id,)).fetchone()
            if not has_shop:
                shop_name = (data.get("shop_name") or f"{full_name} Agro Shop").strip()
                conn.execute("INSERT INTO shop_owners (user_id, shop_name) VALUES (?, ?)", (user_id, shop_name))


def toggle_user_status(user_id, is_active, db_path=None):
    with db_session(db_path) as conn:
        conn.execute(
            "UPDATE users SET is_active = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (1 if is_active else 0, user_id),
        )


def delete_user(user_id, db_path=None):
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))


# ---------------------------------------------------------------------------
# Farmers
# ---------------------------------------------------------------------------

def create_farmer(data, registered_by_user_id=None, db_path=None):
    farmer_name = validate_non_empty(data.get("farmer_name"), "Farmer Name")
    mobile_number = validate_non_empty(data.get("mobile_number"), "Mobile Number")
    if not MOBILE_REGEX.match(mobile_number):
        raise ValueError("Mobile number must be 10 to 15 digits.")
    village = validate_non_empty(data.get("village"), "Village")
    district = validate_non_empty(data.get("district"), "District")
    state = validate_non_empty(data.get("state"), "State")
    crop = validate_non_empty(data.get("crop"), "Crop")
    land_area = validate_positive_float(data.get("land_area"), "Land Area")
    land_unit = (data.get("land_unit") or "Acres").strip()
    soil_type = validate_non_empty(data.get("soil_type"), "Soil Type")
    crop_growth_stage = validate_non_empty(data.get("crop_growth_stage"), "Crop Growth Stage")
    soil_n = validate_optional_float(data.get("soil_n"), "Soil Nitrogen (N)")
    soil_p = validate_optional_float(data.get("soil_p"), "Soil Phosphorus (P)")
    soil_k = validate_optional_float(data.get("soil_k"), "Soil Potassium (K)")
    soil_ph = validate_optional_float(data.get("soil_ph"), "Soil pH")

    with db_session(db_path) as conn:
        user_id_raw = data.get("user_id")
        linked_user_id = int(user_id_raw) if str(user_id_raw or "").strip().isdigit() else None
        cur = conn.execute(
            """
            INSERT INTO farmers (
                user_id, registered_by_user_id, farmer_name, mobile_number, village, district,
                state, crop, land_area, land_unit, soil_type, crop_growth_stage,
                soil_n, soil_p, soil_k, soil_ph
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                linked_user_id,
                registered_by_user_id,
                farmer_name,
                mobile_number,
                village,
                district,
                state,
                crop,
                land_area,
                land_unit,
                soil_type,
                crop_growth_stage,
                soil_n,
                soil_p,
                soil_k,
                soil_ph,
            ),
        )
        new_farmer_id = cur.lastrowid
        conn.execute(
            """
            INSERT OR IGNORE INTO farmer_crops (
                farmer_id, crop_name, land_area, soil_type, crop_growth_stage, notes, assigned_by_user_id
            ) VALUES (?, ?, ?, ?, ?, 'Primary farm crop', ?)
            """,
            (new_farmer_id, crop, land_area, soil_type, crop_growth_stage, registered_by_user_id),
        )
        return new_farmer_id


def update_farmer(farmer_id, data, db_path=None):
    farmer_name = validate_non_empty(data.get("farmer_name"), "Farmer Name")
    mobile_number = validate_non_empty(data.get("mobile_number"), "Mobile Number")
    if not MOBILE_REGEX.match(mobile_number):
        raise ValueError("Mobile number must be 10 to 15 digits.")
    village = validate_non_empty(data.get("village"), "Village")
    district = validate_non_empty(data.get("district"), "District")
    state = validate_non_empty(data.get("state"), "State")
    crop = validate_non_empty(data.get("crop"), "Crop")
    land_area = validate_positive_float(data.get("land_area"), "Land Area")
    land_unit = (data.get("land_unit") or "Acres").strip()
    soil_type = validate_non_empty(data.get("soil_type"), "Soil Type")
    crop_growth_stage = validate_non_empty(data.get("crop_growth_stage"), "Crop Growth Stage")
    soil_n = validate_optional_float(data.get("soil_n"), "Soil Nitrogen (N)")
    soil_p = validate_optional_float(data.get("soil_p"), "Soil Phosphorus (P)")
    soil_k = validate_optional_float(data.get("soil_k"), "Soil Potassium (K)")
    soil_ph = validate_optional_float(data.get("soil_ph"), "Soil pH")

    with db_session(db_path) as conn:
        # Ensure crop exists in catalog if edited to a custom crop name
        existing_crop = conn.execute("SELECT id FROM crops WHERE LOWER(name) = LOWER(?)", (crop,)).fetchone()
        if not existing_crop:
            conn.execute(
                """
                INSERT INTO crops (name, scientific_name, typical_stages, description, is_supported)
                VALUES (?, '', 'Seedling,Vegetative,Flowering,Maturity', 'Added via farmer profile update', 1)
                """,
                (crop,),
            )

        if "user_id" in data:
            raw_uid = str(data.get("user_id") or "").strip()
            linked_uid = int(raw_uid) if raw_uid.isdigit() else None
            if linked_uid is not None:
                conflict = conn.execute(
                    "SELECT id FROM farmers WHERE user_id = ? AND id != ?",
                    (linked_uid, farmer_id),
                ).fetchone()
                if conflict:
                    raise ValueError("Selected farmer login account is already linked to another farmer profile.")
            conn.execute(
                """
                UPDATE farmers SET
                    user_id = ?, farmer_name = ?, mobile_number = ?, village = ?, district = ?, state = ?,
                    crop = ?, land_area = ?, land_unit = ?, soil_type = ?, crop_growth_stage = ?,
                    soil_n = ?, soil_p = ?, soil_k = ?, soil_ph = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    linked_uid,
                    farmer_name,
                    mobile_number,
                    village,
                    district,
                    state,
                    crop,
                    land_area,
                    land_unit,
                    soil_type,
                    crop_growth_stage,
                    soil_n,
                    soil_p,
                    soil_k,
                    soil_ph,
                    farmer_id,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE farmers SET
                    farmer_name = ?, mobile_number = ?, village = ?, district = ?, state = ?,
                    crop = ?, land_area = ?, land_unit = ?, soil_type = ?, crop_growth_stage = ?,
                    soil_n = ?, soil_p = ?, soil_k = ?, soil_ph = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    farmer_name,
                    mobile_number,
                    village,
                    district,
                    state,
                    crop,
                    land_area,
                    land_unit,
                    soil_type,
                    crop_growth_stage,
                    soil_n,
                    soil_p,
                    soil_k,
                    soil_ph,
                    farmer_id,
                ),
            )

        conn.execute(
            """
            INSERT OR IGNORE INTO farmer_crops (
                farmer_id, crop_name, land_area, soil_type, crop_growth_stage, notes
            ) VALUES (?, ?, ?, ?, ?, 'Primary farm crop')
            """,
            (farmer_id, crop, land_area, soil_type, crop_growth_stage),
        )


def delete_farmer(farmer_id, db_path=None):
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM farmers WHERE id = ?", (farmer_id,))


def list_farmers(search_query="", db_path=None):
    with db_session(db_path) as conn:
        sql = """
            SELECT f.*, u.username AS linked_username,
                   (SELECT COUNT(*) FROM disease_analysis da WHERE da.farmer_id = f.id) AS total_analyses
            FROM farmers f
            LEFT JOIN users u ON u.id = f.user_id
        """
        params = []
        if search_query and search_query.strip():
            q = f"%{search_query.strip()}%"
            sql += " WHERE f.farmer_name LIKE ? OR f.mobile_number LIKE ? OR f.village LIKE ? OR f.district LIKE ? OR f.crop LIKE ?"
            params.extend([q, q, q, q, q])
        sql += " ORDER BY f.created_at DESC, f.id DESC"
        farmers = [dict(r) for r in conn.execute(sql, params).fetchall()]
        fc_rows = conn.execute("SELECT * FROM farmer_crops ORDER BY created_at ASC, id ASC").fetchall()
        fc_map = {}
        for row in fc_rows:
            fc_map.setdefault(row["farmer_id"], []).append(dict(row))
        for f in farmers:
            f["assigned_crops"] = fc_map.get(f["id"], [])
        return farmers


def assign_crop_to_farmer(
    farmer_id,
    crop_name,
    land_area=None,
    soil_type=None,
    crop_growth_stage=None,
    notes="",
    assigned_by_user_id=None,
    make_primary=False,
    db_path=None,
):
    """Assign an existing or brand-new crop to a farmer for analysis and update catalog."""
    crop_name = validate_non_empty(crop_name, "Crop Name")
    area_val = validate_optional_float(land_area, "Land Area")
    if area_val is not None and area_val <= 0:
        raise ValueError("Land Area must be greater than zero.")

    with db_session(db_path) as conn:
        farmer = conn.execute("SELECT * FROM farmers WHERE id = ?", (farmer_id,)).fetchone()
        if not farmer:
            raise ValueError("Farmer profile not found.")

        existing_crop = conn.execute("SELECT id, name FROM crops WHERE LOWER(name) = LOWER(?)", (crop_name,)).fetchone()
        if existing_crop:
            canonical_crop = existing_crop["name"]
        else:
            canonical_crop = crop_name
            conn.execute(
                """
                INSERT INTO crops (name, scientific_name, typical_stages, description, is_supported)
                VALUES (?, '', 'Seedling,Vegetative,Flowering,Maturity', 'Added by Administrator for Farmer Analysis', 1)
                """,
                (canonical_crop,),
            )

        effective_area = area_val if area_val is not None else float(farmer["land_area"])
        effective_soil = (soil_type or farmer["soil_type"]).strip()
        effective_stage = (crop_growth_stage or farmer["crop_growth_stage"]).strip()
        note_text = (notes or "Assigned by Administrator for analysis").strip()

        existing_fc = conn.execute(
            "SELECT id FROM farmer_crops WHERE farmer_id = ? AND LOWER(crop_name) = LOWER(?)",
            (farmer_id, canonical_crop),
        ).fetchone()
        if existing_fc:
            conn.execute(
                """
                UPDATE farmer_crops SET
                    crop_name = ?, land_area = ?, soil_type = ?, crop_growth_stage = ?,
                    notes = ?, assigned_by_user_id = ?
                WHERE id = ?
                """,
                (canonical_crop, effective_area, effective_soil, effective_stage, note_text, assigned_by_user_id, existing_fc["id"]),
            )
            fc_id = existing_fc["id"]
        else:
            cur = conn.execute(
                """
                INSERT INTO farmer_crops (
                    farmer_id, crop_name, land_area, soil_type, crop_growth_stage, notes, assigned_by_user_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (farmer_id, canonical_crop, effective_area, effective_soil, effective_stage, note_text, assigned_by_user_id),
            )
            fc_id = cur.lastrowid

        if make_primary:
            conn.execute(
                """
                UPDATE farmers SET crop = ?, land_area = ?, soil_type = ?, crop_growth_stage = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (canonical_crop, effective_area, effective_soil, effective_stage, farmer_id),
            )
        return fc_id, canonical_crop


def list_farmer_crops(farmer_id, db_path=None):
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT fc.*,
                   (SELECT COUNT(*) FROM disease_analysis da WHERE da.farmer_id = fc.farmer_id AND LOWER(da.selected_crop) = LOWER(fc.crop_name)) AS analysis_count
            FROM farmer_crops fc
            WHERE fc.farmer_id = ?
            ORDER BY fc.created_at DESC, fc.id DESC
            """,
            (farmer_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def remove_farmer_crop(farmer_crop_id, farmer_id=None, db_path=None):
    with db_session(db_path) as conn:
        if farmer_id:
            conn.execute("DELETE FROM farmer_crops WHERE id = ? AND farmer_id = ?", (farmer_crop_id, farmer_id))
        else:
            conn.execute("DELETE FROM farmer_crops WHERE id = ?", (farmer_crop_id,))


def get_farmer_by_id(farmer_id, db_path=None):
    with db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM farmers WHERE id = ?", (farmer_id,)).fetchone()
        return dict(row) if row else None


def get_farmer_by_user_id(user_id, db_path=None):
    with db_session(db_path) as conn:
        row = conn.execute("SELECT * FROM farmers WHERE user_id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Crops, Diseases & Recommendations (Admin & Advisory)
# ---------------------------------------------------------------------------

def list_crops(db_path=None):
    with db_session(db_path) as conn:
        rows = conn.execute("SELECT * FROM crops ORDER BY name ASC").fetchall()
        return [dict(r) for r in rows]


def create_crop(name, scientific_name, typical_stages, description, db_path=None):
    name = validate_non_empty(name, "Crop Name")
    typical_stages = validate_non_empty(typical_stages or "Vegetative,Flowering,Maturity", "Growth Stages")
    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO crops (name, scientific_name, typical_stages, description, is_supported)
            VALUES (?, ?, ?, ?, 1)
            """,
            (name, (scientific_name or "").strip(), typical_stages, (description or "").strip()),
        )
        return cur.lastrowid


def ensure_crop_exists(crop_name, db_path=None):
    """Return canonical crop name, inserting custom user-entered crops idempotently into catalog."""
    clean = validate_non_empty(crop_name, "Crop Name")
    with db_session(db_path) as conn:
        row = conn.execute("SELECT name FROM crops WHERE LOWER(name) = LOWER(?)", (clean,)).fetchone()
        if row:
            return row["name"]
        conn.execute(
            """
            INSERT INTO crops (name, scientific_name, typical_stages, description, is_supported)
            VALUES (?, '', 'Seedling,Vegetative,Flowering,Maturity', 'Added dynamically via leaf analysis', 1)
            """,
            (clean,),
        )
        return clean


def update_crop(crop_id, name, scientific_name, typical_stages, description="", is_supported=1, db_path=None):
    name = validate_non_empty(name, "Crop Name")
    typical_stages = validate_non_empty(typical_stages or "Vegetative,Flowering,Maturity", "Growth Stages")
    with db_session(db_path) as conn:
        dup = conn.execute(
            "SELECT id FROM crops WHERE LOWER(name) = LOWER(?) AND id != ?",
            (name, crop_id),
        ).fetchone()
        if dup:
            raise ValueError(f"Crop '{name}' already exists.")
        conn.execute(
            """
            UPDATE crops SET name = ?, scientific_name = ?, typical_stages = ?, description = ?, is_supported = ?
            WHERE id = ?
            """,
            (name, (scientific_name or "").strip(), typical_stages, (description or "").strip(), 1 if is_supported else 0, crop_id),
        )


def delete_crop(crop_id, db_path=None):
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM crops WHERE id = ?", (crop_id,))


def list_diseases(crop_name=None, db_path=None):
    with db_session(db_path) as conn:
        sql = """
            SELECT d.*, c.name AS crop_name
            FROM diseases d
            JOIN crops c ON c.id = d.crop_id
        """
        params = []
        if crop_name:
            sql += " WHERE c.name = ?"
            params.append(crop_name)
        sql += " ORDER BY c.name ASC, d.is_healthy ASC, d.name ASC"
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def upsert_scraped_fertilizers(items, sync_catalog=True, db_path=None):
    """Store scraped agricultural marketplace offers and optionally update catalog images."""
    if not items:
        return 0
    saved = 0
    with db_session(db_path) as conn:
        for item in items:
            fkey = item["fertilizer_key"]
            site = item["source_site"]
            existing = conn.execute(
                "SELECT id FROM scraped_fertilizers WHERE fertilizer_key = ? AND source_site = ?",
                (fkey, site),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE scraped_fertilizers SET
                        product_title = ?, npk_ratio = ?, price = ?, unit_label = ?,
                        image_url = ?, product_url = ?, crop_tags = ?, severity_tiers = ?,
                        description = ?, is_live = ?, scraped_at = ?
                    WHERE id = ?
                    """,
                    (
                        item["product_title"],
                        item.get("npk_ratio", ""),
                        float(item["price"]),
                        item.get("unit_label", "1 kg"),
                        item["image_url"],
                        item["product_url"],
                        item.get("crop_tags", "All Crops"),
                        item.get("severity_tiers", "R1,R2,R3,R4"),
                        item.get("description", ""),
                        int(item.get("is_live", 1)),
                        item.get("scraped_at", ""),
                        existing["id"],
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO scraped_fertilizers (
                        fertilizer_key, product_title, npk_ratio, price, unit_label,
                        image_url, product_url, source_site, crop_tags, severity_tiers, description, is_live, scraped_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fkey,
                        item["product_title"],
                        item.get("npk_ratio", ""),
                        float(item["price"]),
                        item.get("unit_label", "1 kg"),
                        item["image_url"],
                        item["product_url"],
                        site,
                        item.get("crop_tags", "All Crops"),
                        item.get("severity_tiers", "R1,R2,R3,R4"),
                        item.get("description", ""),
                        int(item.get("is_live", 1)),
                        item.get("scraped_at", ""),
                    ),
                )
            saved += 1

            if sync_catalog:
                conn.execute(
                    """
                    UPDATE fertilizers SET
                        image_url = COALESCE(NULLIF(?, ''), image_url),
                        source_site = COALESCE(NULLIF(?, ''), source_site),
                        source_url = COALESCE(NULLIF(?, ''), source_url)
                    WHERE LOWER(name) = LOWER(?) AND (image_url IS NULL OR image_url = '' OR image_url LIKE '/static/%')
                    """,
                    (item["image_url"], site, item["product_url"], fkey),
                )
    return saved


def list_scraped_fertilizers(fertilizer_keys=None, search_query="", db_path=None):
    """Return stored web-scraped fertilizer listings sorted by live status and price."""
    with db_session(db_path) as conn:
        sql = "SELECT * FROM scraped_fertilizers"
        where = []
        params = []
        if fertilizer_keys:
            placeholders = ",".join(["?"] * len(fertilizer_keys))
            where.append(f"fertilizer_key IN ({placeholders})")
            params.extend(fertilizer_keys)
        if search_query and search_query.strip():
            q = f"%{search_query.strip()}%"
            where.append("(fertilizer_key LIKE ? OR product_title LIKE ? OR source_site LIKE ? OR crop_tags LIKE ?)")
            params.extend([q, q, q, q])
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY is_live DESC, price ASC, id ASC"
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def create_disease(crop_id, class_key, name, pathogen_type, symptoms, prevention_guidance, is_healthy=0, db_path=None):
    class_key = validate_non_empty(class_key, "Class Key")
    name = validate_non_empty(name, "Disease Name")
    pathogen_type = validate_non_empty(pathogen_type, "Pathogen Type")
    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO diseases (crop_id, class_key, name, pathogen_type, symptoms, prevention_guidance, is_healthy)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (crop_id, class_key, name, pathogen_type, (symptoms or "").strip(), (prevention_guidance or "").strip(), 1 if is_healthy else 0),
        )
        return cur.lastrowid


def update_disease(disease_id, crop_id, class_key, name, pathogen_type, symptoms="", prevention_guidance="", is_healthy=0, db_path=None):
    class_key = validate_non_empty(class_key, "Class Key")
    name = validate_non_empty(name, "Disease Name")
    pathogen_type = validate_non_empty(pathogen_type, "Pathogen Type")
    with db_session(db_path) as conn:
        dup = conn.execute(
            "SELECT id FROM diseases WHERE LOWER(class_key) = LOWER(?) AND id != ?",
            (class_key, disease_id),
        ).fetchone()
        if dup:
            raise ValueError(f"Class key '{class_key}' is already used by another disease.")
        conn.execute(
            """
            UPDATE diseases SET
                crop_id = ?, class_key = ?, name = ?, pathogen_type = ?,
                symptoms = ?, prevention_guidance = ?, is_healthy = ?
            WHERE id = ?
            """,
            (int(crop_id), class_key, name, pathogen_type, (symptoms or "").strip(), (prevention_guidance or "").strip(), 1 if is_healthy else 0, disease_id),
        )


def delete_disease(disease_id, db_path=None):
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM diseases WHERE id = ?", (disease_id,))


def list_recommendations_admin(db_path=None):
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT r.*, c.name AS crop_name, d.name AS disease_name, f.name AS fertilizer_name
            FROM recommendations r
            LEFT JOIN crops c ON c.id = r.crop_id
            LEFT JOIN diseases d ON d.id = r.disease_id
            LEFT JOIN fertilizers f ON f.id = r.fertilizer_id
            ORDER BY r.id DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def create_recommendation_rule(data, db_path=None):
    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO recommendations (
                crop_id, disease_id, severity_category, fertilizer_id,
                nutrient_rationale, application_guidance, recommended_quantity_note,
                disease_management_advice, safety_precautions, source_reference
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                data.get("crop_id") or None,
                data.get("disease_id") or None,
                data.get("severity_category", "ALL"),
                data.get("fertilizer_id") or None,
                validate_non_empty(data.get("nutrient_rationale"), "Nutrient Rationale"),
                validate_non_empty(data.get("application_guidance"), "Application Guidance"),
                validate_non_empty(data.get("recommended_quantity_note"), "Recommended Quantity Note"),
                validate_non_empty(data.get("disease_management_advice"), "Disease Management Advice"),
                validate_non_empty(data.get("safety_precautions"), "Safety Precautions"),
                validate_non_empty(data.get("source_reference") or "ICAR / State Agricultural University", "Source Reference"),
            ),
        )
        return cur.lastrowid


def update_recommendation_rule(rec_id, data, db_path=None):
    with db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE recommendations SET
                crop_id = ?, disease_id = ?, severity_category = ?, fertilizer_id = ?,
                nutrient_rationale = ?, application_guidance = ?, recommended_quantity_note = ?,
                disease_management_advice = ?, safety_precautions = ?, source_reference = ?
            WHERE id = ?
            """,
            (
                data.get("crop_id") or None,
                data.get("disease_id") or None,
                data.get("severity_category", "ALL"),
                data.get("fertilizer_id") or None,
                validate_non_empty(data.get("nutrient_rationale"), "Nutrient Rationale"),
                validate_non_empty(data.get("application_guidance"), "Application Guidance"),
                validate_non_empty(data.get("recommended_quantity_note"), "Recommended Quantity Note"),
                validate_non_empty(data.get("disease_management_advice"), "Disease Management Advice"),
                validate_non_empty(data.get("safety_precautions"), "Safety Precautions"),
                validate_non_empty(data.get("source_reference") or "ICAR / State Agricultural University", "Source Reference"),
                rec_id,
            ),
        )


def delete_recommendation_rule(rec_id, db_path=None):
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM recommendations WHERE id = ?", (rec_id,))


# ---------------------------------------------------------------------------
# Fertilizers, Shop Inventory, Sales & Transactions
# ---------------------------------------------------------------------------

def _format_whatsapp_digits(phone_raw):
    digits = "".join(ch for ch in str(phone_raw or "") if ch.isdigit())
    if not digits:
        return ""
    if len(digits) == 10:
        return f"91{digits}"
    if digits.startswith("0") and len(digits) == 11:
        return f"91{digits[1:]}"
    return digits


def get_default_shop_owner(user_id=None, db_path=None):
    with db_session(db_path) as conn:
        if user_id:
            row = conn.execute("SELECT * FROM shop_owners WHERE user_id = ?", (user_id,)).fetchone()
            if row:
                return dict(row)
        row = conn.execute("SELECT * FROM shop_owners ORDER BY id ASC LIMIT 1").fetchone()
        return dict(row) if row else None


def list_shop_contacts(db_path=None):
    """List fertilizer shops joined with owner user name and phone for farmer WhatsApp ordering."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT so.id, so.user_id, so.shop_name, so.address, so.district, so.state,
                   u.full_name AS owner_name, u.phone AS owner_phone
            FROM shop_owners so
            JOIN users u ON u.id = so.user_id
            ORDER BY so.id ASC
            """
        ).fetchall()
        contacts = []
        for r in rows:
            d = dict(r)
            d["shop_owner_id"] = d.get("id")
            wa = _format_whatsapp_digits(d.get("owner_phone"))
            d["whatsapp_digits"] = wa or "917013639099"
            contacts.append(d)
        return contacts


def get_shop_contact_for_farmer(farmer=None, db_path=None):
    """Resolve the fertilizer shop owner contact for a farmer profile (registered shop first, fallback primary shop)."""
    contacts = list_shop_contacts(db_path=db_path)
    if not contacts:
        return {
            "id": 1,
            "shop_owner_id": 1,
            "shop_name": "GreenLeaf Agro Kendra",
            "owner_name": "Suresh Patel",
            "owner_phone": "7013639099",
            "whatsapp_digits": "917013639099",
            "district": "",
            "state": "",
            "address": "",
        }
    reg_uid = (farmer or {}).get("registered_by_user_id") if farmer else None
    if reg_uid:
        for c in contacts:
            if c.get("user_id") == reg_uid:
                return c
    return contacts[0]


def list_fertilizers(search_query="", db_path=None):
    with db_session(db_path) as conn:
        sql = "SELECT * FROM fertilizers"
        params = []
        if search_query and search_query.strip():
            q = f"%{search_query.strip()}%"
            sql += " WHERE name LIKE ? OR category LIKE ? OR nutrients LIKE ? OR npk_ratio LIKE ?"
            params.extend([q, q, q, q])
        sql += " ORDER BY name ASC"
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def upsert_scraped_fertilizers(items, sync_catalog=True, db_path=None):
    """Store scraped agricultural marketplace offers and optionally update catalog images."""
    if not items:
        return 0
    saved = 0
    with db_session(db_path) as conn:
        for item in items:
            fkey = item["fertilizer_key"]
            site = item["source_site"]
            existing = conn.execute(
                "SELECT id FROM scraped_fertilizers WHERE fertilizer_key = ? AND source_site = ?",
                (fkey, site),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE scraped_fertilizers SET
                        product_title = ?, npk_ratio = ?, price = ?, unit_label = ?,
                        image_url = ?, product_url = ?, crop_tags = ?, severity_tiers = ?,
                        description = ?, is_live = ?, scraped_at = ?
                    WHERE id = ?
                    """,
                    (
                        item["product_title"],
                        item.get("npk_ratio", ""),
                        float(item["price"]),
                        item.get("unit_label", "1 kg"),
                        item["image_url"],
                        item["product_url"],
                        item.get("crop_tags", "All Crops"),
                        item.get("severity_tiers", "R1,R2,R3,R4"),
                        item.get("description", ""),
                        int(item.get("is_live", 1)),
                        item.get("scraped_at", ""),
                        existing["id"],
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO scraped_fertilizers (
                        fertilizer_key, product_title, npk_ratio, price, unit_label,
                        image_url, product_url, source_site, crop_tags, severity_tiers, description, is_live, scraped_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fkey,
                        item["product_title"],
                        item.get("npk_ratio", ""),
                        float(item["price"]),
                        item.get("unit_label", "1 kg"),
                        item["image_url"],
                        item["product_url"],
                        site,
                        item.get("crop_tags", "All Crops"),
                        item.get("severity_tiers", "R1,R2,R3,R4"),
                        item.get("description", ""),
                        int(item.get("is_live", 1)),
                        item.get("scraped_at", ""),
                    ),
                )
            saved += 1

            if sync_catalog:
                conn.execute(
                    """
                    UPDATE fertilizers SET
                        image_url = COALESCE(NULLIF(?, ''), image_url),
                        source_site = COALESCE(NULLIF(?, ''), source_site),
                        source_url = COALESCE(NULLIF(?, ''), source_url)
                    WHERE LOWER(name) = LOWER(?) AND (image_url IS NULL OR image_url = '' OR image_url LIKE '/static/%')
                    """,
                    (item["image_url"], site, item["product_url"], fkey),
                )
    return saved


def list_scraped_fertilizers(fertilizer_keys=None, search_query="", db_path=None):
    """Return stored web-scraped fertilizer listings sorted by live status and price."""
    with db_session(db_path) as conn:
        sql = "SELECT * FROM scraped_fertilizers"
        where = []
        params = []
        if fertilizer_keys:
            placeholders = ",".join(["?"] * len(fertilizer_keys))
            where.append(f"fertilizer_key IN ({placeholders})")
            params.extend(fertilizer_keys)
        if search_query and search_query.strip():
            q = f"%{search_query.strip()}%"
            where.append("(fertilizer_key LIKE ? OR product_title LIKE ? OR source_site LIKE ? OR crop_tags LIKE ?)")
            params.extend([q, q, q, q])
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY is_live DESC, price ASC, id ASC"
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def create_fertilizer(data, shop_owner_id=None, initial_stock=0.0, db_path=None):
    name = validate_non_empty(data.get("name"), "Fertilizer Name")
    category = validate_non_empty(data.get("category"), "Category")
    npk_ratio = validate_non_empty(data.get("npk_ratio"), "NPK Ratio")
    nutrients = validate_non_empty(data.get("nutrients"), "Nutrients")
    formulation = validate_non_empty(data.get("formulation") or "Granular", "Formulation")
    unit = validate_non_empty(data.get("unit") or "kg", "Unit")
    unit_price = validate_positive_float(data.get("unit_price"), "Unit Price", allow_zero=True)
    stock_qty = validate_positive_float(initial_stock, "Initial Stock", allow_zero=True)

    with db_session(db_path) as conn:
        existing = conn.execute("SELECT id FROM fertilizers WHERE LOWER(name) = LOWER(?)", (name,)).fetchone()
        if existing:
            raise ValueError(f"Fertilizer '{name}' already exists.")
        cur = conn.execute(
            """
            INSERT INTO fertilizers (
                name, category, npk_ratio, nutrients, formulation, unit, unit_price,
                description, application_notes, safety_precautions, image_url, source_site, source_url
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                category,
                npk_ratio,
                nutrients,
                formulation,
                unit,
                unit_price,
                (data.get("description") or "").strip(),
                (data.get("application_notes") or "").strip(),
                (data.get("safety_precautions") or "").strip(),
                (data.get("image_url") or "/static/images/fertilizers/fertilizer-pack.svg").strip(),
                (data.get("source_site") or "Shop Catalog").strip(),
                (data.get("source_url") or "").strip(),
            ),
        )
        fert_id = cur.lastrowid

        if shop_owner_id:
            selling_price = validate_positive_float(
                data.get("selling_price") if data.get("selling_price") not in (None, "") else unit_price,
                "Selling Price",
                allow_zero=True,
            )
            inv_cur = conn.execute(
                """
                INSERT INTO inventory (
                    shop_owner_id, fertilizer_id, stock_quantity, reorder_level,
                    selling_price, batch_number, expiry_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    shop_owner_id,
                    fert_id,
                    stock_qty,
                    validate_positive_float(data.get("reorder_level") or 15, "Reorder Level", allow_zero=True),
                    selling_price,
                    (data.get("batch_number") or f"BATCH-{datetime.now().strftime('%Y%m')}").strip(),
                    (data.get("expiry_date") or "2028-12-31").strip(),
                ),
            )
            if stock_qty > 0:
                conn.execute(
                    """
                    INSERT INTO transactions (
                        sale_id, inventory_id, fertilizer_id, quantity, unit_price, line_total, transaction_type, notes
                    ) VALUES (NULL, ?, ?, ?, ?, ?, 'RESTOCK', 'Initial stock entry')
                    """,
                    (inv_cur.lastrowid, fert_id, stock_qty, selling_price, round(stock_qty * selling_price, 2)),
                )
        return fert_id


def update_fertilizer_and_inventory(fertilizer_id, data, shop_owner_id=None, db_path=None):
    name = validate_non_empty(data.get("name"), "Fertilizer Name")
    category = validate_non_empty(data.get("category"), "Category")
    npk_ratio = validate_non_empty(data.get("npk_ratio"), "NPK Ratio")
    nutrients = validate_non_empty(data.get("nutrients"), "Nutrients")
    formulation = validate_non_empty(data.get("formulation") or "Granular", "Formulation")
    unit = validate_non_empty(data.get("unit") or "kg", "Unit")
    unit_price = validate_positive_float(data.get("unit_price"), "Unit Price", allow_zero=True)

    with db_session(db_path) as conn:
        conn.execute(
            """
            UPDATE fertilizers SET
                name = ?, category = ?, npk_ratio = ?, nutrients = ?,
                formulation = ?, unit = ?, unit_price = ?,
                description = ?, application_notes = ?, safety_precautions = ?,
                image_url = COALESCE(NULLIF(?, ''), image_url),
                source_site = COALESCE(NULLIF(?, ''), source_site),
                source_url = COALESCE(NULLIF(?, ''), source_url)
            WHERE id = ?
            """,
            (
                name,
                category,
                npk_ratio,
                nutrients,
                formulation,
                unit,
                unit_price,
                (data.get("description") or "").strip(),
                (data.get("application_notes") or "").strip(),
                (data.get("safety_precautions") or "").strip(),
                (data.get("image_url") or "").strip(),
                (data.get("source_site") or "").strip(),
                (data.get("source_url") or "").strip(),
                fertilizer_id,
            ),
        )
        if shop_owner_id and data.get("stock_quantity") not in (None, ""):
            stock_qty = validate_positive_float(data.get("stock_quantity"), "Stock Quantity", allow_zero=True)
            selling_price = validate_positive_float(
                data.get("selling_price") if data.get("selling_price") not in (None, "") else unit_price,
                "Selling Price",
                allow_zero=True,
            )
            reorder_level = validate_positive_float(data.get("reorder_level") or 15, "Reorder Level", allow_zero=True)
            existing_inv = conn.execute(
                "SELECT id FROM inventory WHERE shop_owner_id = ? AND fertilizer_id = ?",
                (shop_owner_id, fertilizer_id),
            ).fetchone()
            if existing_inv:
                conn.execute(
                    """
                    UPDATE inventory SET
                        stock_quantity = ?, reorder_level = ?, selling_price = ?,
                        batch_number = COALESCE(NULLIF(?, ''), batch_number),
                        expiry_date = COALESCE(NULLIF(?, ''), expiry_date),
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (
                        stock_qty,
                        reorder_level,
                        selling_price,
                        (data.get("batch_number") or "").strip(),
                        (data.get("expiry_date") or "").strip(),
                        existing_inv["id"],
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO inventory (shop_owner_id, fertilizer_id, stock_quantity, reorder_level, selling_price)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (shop_owner_id, fertilizer_id, stock_qty, reorder_level, selling_price),
                )


def delete_fertilizer(fertilizer_id, db_path=None):
    with db_session(db_path) as conn:
        tx_ref = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE fertilizer_id = ? AND transaction_type = 'SALE'",
            (fertilizer_id,),
        ).fetchone()[0]
        if tx_ref > 0:
            raise ValueError("Cannot delete a fertilizer with existing sales transactions.")
        conn.execute("DELETE FROM fertilizers WHERE id = ?", (fertilizer_id,))


def list_shop_inventory(shop_owner_id=None, search_query="", db_path=None):
    with db_session(db_path) as conn:
        sql = """
            SELECT f.id AS fertilizer_id, f.name, f.category, f.npk_ratio, f.nutrients,
                   f.formulation, f.unit, f.unit_price, f.description, f.application_notes, f.safety_precautions,
                   COALESCE(NULLIF(f.image_url, ''), '/static/images/fertilizers/fertilizer-pack.svg') AS image_url,
                   COALESCE(NULLIF(f.source_site, ''), 'Shop Catalog') AS source_site,
                   COALESCE(f.source_url, '') AS source_url,
                   i.id AS inventory_id, i.shop_owner_id, COALESCE(i.stock_quantity, 0) AS stock_quantity,
                   COALESCE(i.reorder_level, 10) AS reorder_level,
                   COALESCE(i.selling_price, f.unit_price) AS selling_price,
                   i.batch_number, i.expiry_date, i.updated_at,
                   so.shop_name
            FROM fertilizers f
            LEFT JOIN inventory i ON i.fertilizer_id = f.id
        """
        params = []
        where_clauses = []
        if shop_owner_id:
            sql = sql.replace(
                "LEFT JOIN inventory i ON i.fertilizer_id = f.id",
                "LEFT JOIN inventory i ON i.fertilizer_id = f.id AND i.shop_owner_id = ?",
            )
            params.append(shop_owner_id)
        sql += " LEFT JOIN shop_owners so ON so.id = i.shop_owner_id"
        if search_query and search_query.strip():
            q = f"%{search_query.strip()}%"
            where_clauses.append("(f.name LIKE ? OR f.category LIKE ? OR f.nutrients LIKE ? OR f.npk_ratio LIKE ?)")
            params.extend([q, q, q, q])
        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)
        sql += " ORDER BY f.name ASC"
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def upsert_scraped_fertilizers(items, sync_catalog=True, db_path=None):
    """Store scraped agricultural marketplace offers and optionally update catalog images."""
    if not items:
        return 0
    saved = 0
    with db_session(db_path) as conn:
        for item in items:
            fkey = item["fertilizer_key"]
            site = item["source_site"]
            existing = conn.execute(
                "SELECT id FROM scraped_fertilizers WHERE fertilizer_key = ? AND source_site = ?",
                (fkey, site),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE scraped_fertilizers SET
                        product_title = ?, npk_ratio = ?, price = ?, unit_label = ?,
                        image_url = ?, product_url = ?, crop_tags = ?, severity_tiers = ?,
                        description = ?, is_live = ?, scraped_at = ?
                    WHERE id = ?
                    """,
                    (
                        item["product_title"],
                        item.get("npk_ratio", ""),
                        float(item["price"]),
                        item.get("unit_label", "1 kg"),
                        item["image_url"],
                        item["product_url"],
                        item.get("crop_tags", "All Crops"),
                        item.get("severity_tiers", "R1,R2,R3,R4"),
                        item.get("description", ""),
                        int(item.get("is_live", 1)),
                        item.get("scraped_at", ""),
                        existing["id"],
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO scraped_fertilizers (
                        fertilizer_key, product_title, npk_ratio, price, unit_label,
                        image_url, product_url, source_site, crop_tags, severity_tiers, description, is_live, scraped_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fkey,
                        item["product_title"],
                        item.get("npk_ratio", ""),
                        float(item["price"]),
                        item.get("unit_label", "1 kg"),
                        item["image_url"],
                        item["product_url"],
                        site,
                        item.get("crop_tags", "All Crops"),
                        item.get("severity_tiers", "R1,R2,R3,R4"),
                        item.get("description", ""),
                        int(item.get("is_live", 1)),
                        item.get("scraped_at", ""),
                    ),
                )
            saved += 1

            if sync_catalog:
                conn.execute(
                    """
                    UPDATE fertilizers SET
                        image_url = COALESCE(NULLIF(?, ''), image_url),
                        source_site = COALESCE(NULLIF(?, ''), source_site),
                        source_url = COALESCE(NULLIF(?, ''), source_url)
                    WHERE LOWER(name) = LOWER(?) AND (image_url IS NULL OR image_url = '' OR image_url LIKE '/static/%')
                    """,
                    (item["image_url"], site, item["product_url"], fkey),
                )
    return saved


def list_scraped_fertilizers(fertilizer_keys=None, search_query="", db_path=None):
    """Return stored web-scraped fertilizer listings sorted by live status and price."""
    with db_session(db_path) as conn:
        sql = "SELECT * FROM scraped_fertilizers"
        where = []
        params = []
        if fertilizer_keys:
            placeholders = ",".join(["?"] * len(fertilizer_keys))
            where.append(f"fertilizer_key IN ({placeholders})")
            params.extend(fertilizer_keys)
        if search_query and search_query.strip():
            q = f"%{search_query.strip()}%"
            where.append("(fertilizer_key LIKE ? OR product_title LIKE ? OR source_site LIKE ? OR crop_tags LIKE ?)")
            params.extend([q, q, q, q])
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY is_live DESC, price ASC, id ASC"
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def update_inventory_stock_price(inventory_id, stock_quantity, selling_price, shop_owner_id=None, db_path=None):
    stock_quantity = validate_positive_float(stock_quantity, "Stock Quantity", allow_zero=True)
    selling_price = validate_positive_float(selling_price, "Selling Price", allow_zero=True)
    with db_session(db_path) as conn:
        inv = conn.execute("SELECT * FROM inventory WHERE id = ?", (inventory_id,)).fetchone()
        if not inv:
            raise ValueError("Inventory record not found.")
        if shop_owner_id and inv["shop_owner_id"] != shop_owner_id:
            raise ValueError("Unauthorized inventory update.")
        delta = stock_quantity - float(inv["stock_quantity"])
        conn.execute(
            """
            UPDATE inventory SET stock_quantity = ?, selling_price = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (stock_quantity, selling_price, inventory_id),
        )
        if abs(delta) > 1e-6:
            conn.execute(
                """
                INSERT INTO transactions (
                    sale_id, inventory_id, fertilizer_id, quantity, unit_price, line_total, transaction_type, notes
                ) VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inventory_id,
                    inv["fertilizer_id"],
                    abs(delta),
                    selling_price,
                    round(abs(delta) * selling_price, 2),
                    "RESTOCK" if delta > 0 else "ADJUSTMENT",
                    "Manual stock/price adjustment",
                ),
            )


def create_sale_bill(shop_owner_id, farmer_id, items, discount=0.0, payment_method="Cash", analysis_id=None, db_path=None):
    """Create a multi-item fertilizer sale bill, deduct inventory atomically, and log transactions."""
    if not items:
        raise ValueError("Please add at least one fertilizer item to generate a bill.")
    discount = validate_positive_float(discount or 0.0, "Discount", allow_zero=True)

    with db_session(db_path) as conn:
        farmer = conn.execute("SELECT id, farmer_name FROM farmers WHERE id = ?", (farmer_id,)).fetchone()
        if not farmer:
            raise ValueError("Selected farmer does not exist.")

        subtotal = 0.0
        prepared_items = []
        for item in items:
            fert_id = int(item["fertilizer_id"])
            qty = validate_positive_float(item["quantity"], "Quantity")
            inv = conn.execute(
                """
                SELECT i.*, f.name AS fertilizer_name
                FROM inventory i
                JOIN fertilizers f ON f.id = i.fertilizer_id
                WHERE i.shop_owner_id = ? AND i.fertilizer_id = ?
                """,
                (shop_owner_id, fert_id),
            ).fetchone()
            if not inv:
                fert = conn.execute("SELECT id, name, unit_price FROM fertilizers WHERE id = ?", (fert_id,)).fetchone()
                if not fert:
                    raise ValueError(f"Fertilizer ID {fert_id} not found.")
                raise ValueError(f"{fert['name']} is not yet stocked in this shop's inventory.")

            if float(inv["stock_quantity"]) < qty:
                raise ValueError(
                    f"Insufficient stock for {inv['fertilizer_name']} "
                    f"(Available: {inv['stock_quantity']}, Requested: {qty})."
                )
            unit_price = float(inv["selling_price"])
            line_total = round(qty * unit_price, 2)
            subtotal += line_total
            prepared_items.append(
                {
                    "inventory_id": inv["id"],
                    "fertilizer_id": fert_id,
                    "quantity": qty,
                    "unit_price": unit_price,
                    "line_total": line_total,
                }
            )

        subtotal = round(subtotal, 2)
        if discount > subtotal:
            raise ValueError("Discount cannot exceed bill subtotal.")
        taxable = round(subtotal - discount, 2)
        tax_amount = round(taxable * 0.05, 2)  # 5% GST on agricultural fertilizers
        total_amount = round(taxable + tax_amount, 2)

        bill_number = f"BILL-{datetime.now().strftime('%Y%m%d%H%M%S')}-{farmer_id}-{uuid.uuid4().hex[:4].upper()}"
        sale_cur = conn.execute(
            """
            INSERT INTO sales (
                bill_number, shop_owner_id, farmer_id, analysis_id,
                subtotal, discount, tax_amount, total_amount, payment_method, payment_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'Paid')
            """,
            (
                bill_number,
                shop_owner_id,
                farmer_id,
                analysis_id,
                subtotal,
                discount,
                tax_amount,
                total_amount,
                payment_method or "Cash",
            ),
        )
        sale_id = sale_cur.lastrowid

        for line in prepared_items:
            conn.execute(
                """
                UPDATE inventory SET stock_quantity = stock_quantity - ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (line["quantity"], line["inventory_id"]),
            )
            conn.execute(
                """
                INSERT INTO transactions (
                    sale_id, inventory_id, fertilizer_id, quantity, unit_price, line_total, transaction_type, notes
                ) VALUES (?, ?, ?, ?, ?, ?, 'SALE', ?)
                """,
                (
                    sale_id,
                    line["inventory_id"],
                    line["fertilizer_id"],
                    line["quantity"],
                    line["unit_price"],
                    line["line_total"],
                    f"Sale billed under {bill_number}",
                ),
            )
        return sale_id, bill_number


def list_sales_history(shop_owner_id=None, db_path=None):
    with db_session(db_path) as conn:
        sql = """
            SELECT s.*, f.farmer_name, f.mobile_number, f.village, so.shop_name
            FROM sales s
            JOIN farmers f ON f.id = s.farmer_id
            JOIN shop_owners so ON so.id = s.shop_owner_id
        """
        params = []
        if shop_owner_id:
            sql += " WHERE s.shop_owner_id = ?"
            params.append(shop_owner_id)
        sql += " ORDER BY s.created_at DESC, s.id DESC"
        sales = [dict(r) for r in conn.execute(sql, params).fetchall()]
        for sale in sales:
            txs = conn.execute(
                """
                SELECT t.*, f.name AS fertilizer_name, f.unit
                FROM transactions t
                JOIN fertilizers f ON f.id = t.fertilizer_id
                WHERE t.sale_id = ?
                """,
                (sale["id"],),
            ).fetchall()
            sale["items"] = [dict(t) for t in txs]
        return sales


def get_sale_by_id(sale_id, db_path=None):
    """Fetch a single fertilizer sale bill with shop, farmer, and line-item details for printing/PDF."""
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT s.*, f.farmer_name, f.mobile_number, f.village, f.district AS farmer_district,
                   f.crop AS farmer_crop, f.land_area, f.land_unit,
                   so.shop_name, so.address AS shop_address, so.district AS shop_district,
                   so.state AS shop_state, so.gst_number,
                   u.full_name AS owner_name, u.phone AS owner_phone
            FROM sales s
            JOIN farmers f ON f.id = s.farmer_id
            JOIN shop_owners so ON so.id = s.shop_owner_id
            LEFT JOIN users u ON u.id = so.user_id
            WHERE s.id = ?
            """,
            (sale_id,),
        ).fetchone()
        if not row:
            return None
        sale = dict(row)
        txs = conn.execute(
            """
            SELECT t.*, f.name AS fertilizer_name, f.unit, f.npk_ratio
            FROM transactions t
            JOIN fertilizers f ON f.id = t.fertilizer_id
            WHERE t.sale_id = ?
            ORDER BY t.id ASC
            """,
            (sale_id,),
        ).fetchall()
        sale["items"] = [dict(t) for t in txs]
        return sale


# ---------------------------------------------------------------------------
# Disease Analysis & History
# ---------------------------------------------------------------------------

def save_disease_analysis(record, db_path=None):
    with db_session(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO disease_analysis (
                analysis_code, farmer_id, analyzed_by_user_id, selected_crop,
                predicted_crop, predicted_disease, predicted_class_key, is_healthy,
                model_status, prediction_status, confidence_score, top_predictions_json,
                total_leaf_area_px, infected_leaf_area_px, healthy_leaf_area_px,
                severity_percentage, severity_category, severity_label,
                original_image_path, preprocessed_image_path, grayscale_image_path,
                segmented_leaf_path, highlighted_disease_path,
                recommendation_json, pdf_report_path, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["analysis_code"],
                record["farmer_id"],
                record.get("analyzed_by_user_id"),
                record["selected_crop"],
                record.get("predicted_crop"),
                record.get("predicted_disease"),
                record.get("predicted_class_key"),
                record.get("is_healthy"),
                record["model_status"],
                record["prediction_status"],
                record.get("confidence_score"),
                json.dumps(record.get("top_predictions", [])),
                record["total_leaf_area_px"],
                record["infected_leaf_area_px"],
                record["healthy_leaf_area_px"],
                record["severity_percentage"],
                record["severity_category"],
                record["severity_label"],
                record["original_image_path"],
                record["preprocessed_image_path"],
                record.get("grayscale_image_path"),
                record["segmented_leaf_path"],
                record["highlighted_disease_path"],
                json.dumps(record["recommendation"]),
                record.get("pdf_report_path"),
                record.get("notes", ""),
            ),
        )
        return cur.lastrowid


def update_analysis_pdf_path(analysis_id, pdf_path, db_path=None):
    with db_session(db_path) as conn:
        conn.execute(
            "UPDATE disease_analysis SET pdf_report_path = ? WHERE id = ?",
            (pdf_path, analysis_id),
        )


def get_analysis_by_id(analysis_id, db_path=None):
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT da.*, f.farmer_name, f.mobile_number, f.village, f.district, f.state,
                   f.crop AS farmer_crop, f.land_area, f.land_unit, f.soil_type,
                   f.crop_growth_stage, f.soil_n, f.soil_p, f.soil_k, f.soil_ph,
                   u.full_name AS analyst_name
            FROM disease_analysis da
            JOIN farmers f ON f.id = da.farmer_id
            LEFT JOIN users u ON u.id = da.analyzed_by_user_id
            WHERE da.id = ?
            """,
            (analysis_id,),
        ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["top_predictions"] = json.loads(data["top_predictions_json"] or "[]")
        data["recommendation"] = json.loads(data["recommendation_json"] or "{}")
        return data


def list_analysis_history(
    search_query="",
    crop_filter="",
    disease_filter="",
    severity_filter="",
    farmer_id=None,
    limit=100,
    db_path=None,
):
    with db_session(db_path) as conn:
        sql = """
            SELECT da.*, f.farmer_name, f.mobile_number, f.village, f.district, f.soil_type, f.crop_growth_stage
            FROM disease_analysis da
            JOIN farmers f ON f.id = da.farmer_id
            WHERE 1=1
        """
        params = []
        if farmer_id:
            sql += " AND da.farmer_id = ?"
            params.append(farmer_id)
        if crop_filter and crop_filter.strip():
            sql += " AND da.selected_crop = ?"
            params.append(crop_filter.strip())
        if disease_filter and disease_filter.strip():
            sql += " AND (da.predicted_disease LIKE ? OR COALESCE(da.recommendation_json, '') LIKE ?)"
            params.extend([f"%{disease_filter.strip()}%", f"%{disease_filter.strip()}%"])
        if severity_filter and severity_filter.strip():
            sql += " AND da.severity_category = ?"
            params.append(severity_filter.strip())
        if search_query and search_query.strip():
            q = f"%{search_query.strip()}%"
            sql += " AND (da.analysis_code LIKE ? OR f.farmer_name LIKE ? OR f.village LIKE ? OR da.selected_crop LIKE ? OR COALESCE(da.predicted_disease, '') LIKE ? OR COALESCE(da.recommendation_json, '') LIKE ?)"
            params.extend([q, q, q, q, q, q])
        sql += " ORDER BY da.created_at DESC, da.id DESC LIMIT ?"
        params.append(limit)
        rows = conn.execute(sql, params).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["recommendation"] = json.loads(item["recommendation_json"] or "{}")
            results.append(item)
        return results


# ---------------------------------------------------------------------------
# Dashboard Analytics
# ---------------------------------------------------------------------------

def get_dashboard_analytics(db_path=None):
    with db_session(db_path) as conn:
        total_farmers = conn.execute("SELECT COUNT(*) FROM farmers").fetchone()[0]
        total_shop_owners = conn.execute("SELECT COUNT(*) FROM shop_owners").fetchone()[0]
        total_analyses = conn.execute("SELECT COUNT(*) FROM disease_analysis").fetchone()[0]
        healthy_plants = conn.execute("SELECT COUNT(*) FROM disease_analysis WHERE is_healthy = 1").fetchone()[0]
        diseased_plants = conn.execute("SELECT COUNT(*) FROM disease_analysis WHERE is_healthy = 0").fetchone()[0]
        unclassified_plants = conn.execute("SELECT COUNT(*) FROM disease_analysis WHERE is_healthy IS NULL").fetchone()[0]
        total_sales_value = conn.execute("SELECT COALESCE(SUM(total_amount), 0) FROM sales").fetchone()[0]
        low_stock_count = conn.execute(
            "SELECT COUNT(*) FROM inventory WHERE stock_quantity <= reorder_level"
        ).fetchone()[0]

        most_detected_diseases = [
            dict(r)
            for r in conn.execute(
                """
                SELECT COALESCE(predicted_disease, 'Pending AI Model') AS disease, COUNT(*) AS count
                FROM disease_analysis
                GROUP BY COALESCE(predicted_disease, 'Pending AI Model')
                ORDER BY count DESC
                LIMIT 6
                """
            ).fetchall()
        ]

        crop_wise_rows = conn.execute(
            """
            SELECT selected_crop AS crop, COUNT(*) AS count,
                   AVG(severity_percentage) AS avg_severity
            FROM disease_analysis
            GROUP BY selected_crop
            ORDER BY count DESC
            """
        ).fetchall()
        crop_wise_analysis = [
            {
                "crop": r["crop"],
                "count": r["count"],
                "avg_severity": round(float(r["avg_severity"] or 0), 2),
            }
            for r in crop_wise_rows
        ]

        severity_distribution = [
            dict(r)
            for r in conn.execute(
                """
                SELECT severity_category, COUNT(*) AS count
                FROM disease_analysis
                GROUP BY severity_category
                ORDER BY severity_category ASC
                """
            ).fetchall()
        ]

        recent_analyses = [
            dict(r)
            for r in conn.execute(
                """
                SELECT da.id, da.analysis_code, da.selected_crop, da.predicted_disease,
                       da.severity_percentage, da.severity_category, da.model_status,
                       da.created_at, f.farmer_name, f.village
                FROM disease_analysis da
                JOIN farmers f ON f.id = da.farmer_id
                ORDER BY da.created_at DESC, da.id DESC
                LIMIT 8
                """
            ).fetchall()
        ]

        recent_sales = [
            dict(r)
            for r in conn.execute(
                """
                SELECT s.id, s.bill_number, s.total_amount, s.created_at, f.farmer_name
                FROM sales s
                JOIN farmers f ON f.id = s.farmer_id
                ORDER BY s.created_at DESC, s.id DESC
                LIMIT 5
                """
            ).fetchall()
        ]

        return {
            "total_farmers": total_farmers,
            "total_shop_owners": total_shop_owners,
            "total_analyses": total_analyses,
            "healthy_plants": healthy_plants,
            "diseased_plants": diseased_plants,
            "unclassified_plants": unclassified_plants,
            "total_sales_value": round(float(total_sales_value or 0), 2),
            "low_stock_count": low_stock_count,
            "most_detected_diseases": most_detected_diseases,
            "crop_wise_analysis": crop_wise_analysis,
            "severity_distribution": severity_distribution,
            "recent_analyses": recent_analyses,
            "recent_sales": recent_sales,
        }
