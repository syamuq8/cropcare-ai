"""Database initialization, SQLite/Neon Postgres dual backend, and verified agricultural seed data."""

import datetime as _dt
import decimal as _dec
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from werkzeug.security import generate_password_hash

from config import Config


PG_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin', 'shop_owner', 'farmer')),
    phone TEXT,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS shop_owners (
    id SERIAL PRIMARY KEY,
    user_id INTEGER UNIQUE NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    shop_name TEXT NOT NULL,
    license_number TEXT,
    address TEXT,
    district TEXT,
    state TEXT,
    gst_number TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS farmers (
    id SERIAL PRIMARY KEY,
    user_id INTEGER UNIQUE REFERENCES users(id) ON DELETE SET NULL,
    registered_by_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    farmer_name TEXT NOT NULL,
    mobile_number TEXT NOT NULL,
    village TEXT NOT NULL,
    district TEXT NOT NULL,
    state TEXT NOT NULL,
    crop TEXT NOT NULL,
    land_area DOUBLE PRECISION NOT NULL CHECK(land_area > 0),
    land_unit TEXT NOT NULL DEFAULT 'Acres',
    soil_type TEXT NOT NULL,
    crop_growth_stage TEXT NOT NULL,
    soil_n DOUBLE PRECISION,
    soil_p DOUBLE PRECISION,
    soil_k DOUBLE PRECISION,
    soil_ph DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS crops (
    id SERIAL PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    scientific_name TEXT,
    typical_stages TEXT NOT NULL,
    description TEXT,
    is_supported INTEGER NOT NULL DEFAULT 1 CHECK(is_supported IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS diseases (
    id SERIAL PRIMARY KEY,
    crop_id INTEGER NOT NULL REFERENCES crops(id) ON DELETE CASCADE,
    class_key TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    pathogen_type TEXT NOT NULL,
    symptoms TEXT,
    prevention_guidance TEXT,
    is_healthy INTEGER NOT NULL DEFAULT 0 CHECK(is_healthy IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fertilizers (
    id SERIAL PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    category TEXT NOT NULL,
    npk_ratio TEXT NOT NULL,
    nutrients TEXT NOT NULL,
    formulation TEXT NOT NULL,
    unit TEXT NOT NULL DEFAULT 'kg',
    unit_price DOUBLE PRECISION NOT NULL CHECK(unit_price >= 0),
    description TEXT,
    application_notes TEXT,
    safety_precautions TEXT,
    image_url TEXT,
    source_site TEXT,
    source_url TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS recommendations (
    id SERIAL PRIMARY KEY,
    crop_id INTEGER REFERENCES crops(id) ON DELETE CASCADE,
    disease_id INTEGER REFERENCES diseases(id) ON DELETE CASCADE,
    severity_category TEXT NOT NULL CHECK(severity_category IN ('R1', 'R2', 'R3', 'R4', 'ALL')),
    fertilizer_id INTEGER REFERENCES fertilizers(id) ON DELETE SET NULL,
    nutrient_rationale TEXT NOT NULL,
    application_guidance TEXT NOT NULL,
    recommended_quantity_note TEXT NOT NULL,
    disease_management_advice TEXT NOT NULL,
    safety_precautions TEXT NOT NULL,
    source_reference TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS disease_analysis (
    id SERIAL PRIMARY KEY,
    analysis_code TEXT UNIQUE NOT NULL,
    farmer_id INTEGER NOT NULL REFERENCES farmers(id) ON DELETE CASCADE,
    analyzed_by_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    selected_crop TEXT NOT NULL,
    predicted_crop TEXT,
    predicted_disease TEXT,
    predicted_class_key TEXT,
    is_healthy INTEGER,
    model_status TEXT NOT NULL CHECK(model_status IN ('trained', 'untrained')),
    prediction_status TEXT NOT NULL CHECK(prediction_status IN ('completed', 'model_untrained')),
    confidence_score DOUBLE PRECISION,
    top_predictions_json TEXT,
    total_leaf_area_px INTEGER NOT NULL CHECK(total_leaf_area_px >= 0),
    infected_leaf_area_px INTEGER NOT NULL CHECK(infected_leaf_area_px >= 0),
    healthy_leaf_area_px INTEGER NOT NULL CHECK(healthy_leaf_area_px >= 0),
    severity_percentage DOUBLE PRECISION NOT NULL CHECK(severity_percentage >= 0 AND severity_percentage <= 100),
    severity_category TEXT NOT NULL CHECK(severity_category IN ('R1', 'R2', 'R3', 'R4')),
    severity_label TEXT NOT NULL,
    original_image_path TEXT NOT NULL,
    preprocessed_image_path TEXT NOT NULL,
    grayscale_image_path TEXT,
    segmented_leaf_path TEXT NOT NULL,
    highlighted_disease_path TEXT NOT NULL,
    recommendation_json TEXT NOT NULL,
    pdf_report_path TEXT,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS inventory (
    id SERIAL PRIMARY KEY,
    shop_owner_id INTEGER NOT NULL REFERENCES shop_owners(id) ON DELETE CASCADE,
    fertilizer_id INTEGER NOT NULL REFERENCES fertilizers(id) ON DELETE CASCADE,
    stock_quantity DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK(stock_quantity >= 0),
    reorder_level DOUBLE PRECISION NOT NULL DEFAULT 10 CHECK(reorder_level >= 0),
    selling_price DOUBLE PRECISION NOT NULL CHECK(selling_price >= 0),
    batch_number TEXT,
    expiry_date TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (shop_owner_id, fertilizer_id)
);

CREATE TABLE IF NOT EXISTS sales (
    id SERIAL PRIMARY KEY,
    bill_number TEXT UNIQUE NOT NULL,
    shop_owner_id INTEGER NOT NULL REFERENCES shop_owners(id) ON DELETE CASCADE,
    farmer_id INTEGER NOT NULL REFERENCES farmers(id) ON DELETE RESTRICT,
    analysis_id INTEGER REFERENCES disease_analysis(id) ON DELETE SET NULL,
    subtotal DOUBLE PRECISION NOT NULL CHECK(subtotal >= 0),
    discount DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK(discount >= 0),
    tax_amount DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK(tax_amount >= 0),
    total_amount DOUBLE PRECISION NOT NULL CHECK(total_amount >= 0),
    payment_method TEXT NOT NULL DEFAULT 'Cash',
    payment_status TEXT NOT NULL DEFAULT 'Paid',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS transactions (
    id SERIAL PRIMARY KEY,
    sale_id INTEGER REFERENCES sales(id) ON DELETE CASCADE,
    inventory_id INTEGER REFERENCES inventory(id) ON DELETE SET NULL,
    fertilizer_id INTEGER NOT NULL REFERENCES fertilizers(id) ON DELETE RESTRICT,
    quantity DOUBLE PRECISION NOT NULL CHECK(quantity > 0),
    unit_price DOUBLE PRECISION NOT NULL CHECK(unit_price >= 0),
    line_total DOUBLE PRECISION NOT NULL CHECK(line_total >= 0),
    transaction_type TEXT NOT NULL DEFAULT 'SALE' CHECK(transaction_type IN ('SALE', 'RESTOCK', 'ADJUSTMENT')),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS farmer_crops (
    id SERIAL PRIMARY KEY,
    farmer_id INTEGER NOT NULL REFERENCES farmers(id) ON DELETE CASCADE,
    crop_name TEXT NOT NULL,
    land_area DOUBLE PRECISION,
    soil_type TEXT,
    crop_growth_stage TEXT,
    notes TEXT,
    assigned_by_user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (farmer_id, crop_name)
);

CREATE TABLE IF NOT EXISTS scraped_fertilizers (
    id SERIAL PRIMARY KEY,
    fertilizer_key TEXT NOT NULL,
    product_title TEXT NOT NULL,
    npk_ratio TEXT,
    price DOUBLE PRECISION NOT NULL CHECK(price >= 0),
    unit_label TEXT DEFAULT '1 kg',
    image_url TEXT NOT NULL,
    product_url TEXT NOT NULL,
    source_site TEXT NOT NULL,
    crop_tags TEXT,
    severity_tiers TEXT,
    description TEXT,
    is_live INTEGER NOT NULL DEFAULT 1,
    scraped_at TEXT,
    UNIQUE (fertilizer_key, source_site)
);

CREATE INDEX IF NOT EXISTS idx_farmers_crop ON farmers(crop);
CREATE INDEX IF NOT EXISTS idx_farmer_crops_farmer ON farmer_crops(farmer_id);
CREATE INDEX IF NOT EXISTS idx_scraped_fert_key ON scraped_fertilizers(fertilizer_key);
CREATE INDEX IF NOT EXISTS idx_analysis_farmer ON disease_analysis(farmer_id);
CREATE INDEX IF NOT EXISTS idx_analysis_crop ON disease_analysis(selected_crop);
CREATE INDEX IF NOT EXISTS idx_analysis_severity ON disease_analysis(severity_category);
CREATE INDEX IF NOT EXISTS idx_sales_shop ON sales(shop_owner_id);
CREATE INDEX IF NOT EXISTS idx_inventory_shop ON inventory(shop_owner_id);
"""


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin', 'shop_owner', 'farmer')),
    phone TEXT,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS shop_owners (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER UNIQUE NOT NULL,
    shop_name TEXT NOT NULL,
    license_number TEXT,
    address TEXT,
    district TEXT,
    state TEXT,
    gst_number TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS farmers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER UNIQUE,
    registered_by_user_id INTEGER,
    farmer_name TEXT NOT NULL,
    mobile_number TEXT NOT NULL,
    village TEXT NOT NULL,
    district TEXT NOT NULL,
    state TEXT NOT NULL,
    crop TEXT NOT NULL,
    land_area REAL NOT NULL CHECK(land_area > 0),
    land_unit TEXT NOT NULL DEFAULT 'Acres',
    soil_type TEXT NOT NULL,
    crop_growth_stage TEXT NOT NULL,
    soil_n REAL,
    soil_p REAL,
    soil_k REAL,
    soil_ph REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL,
    FOREIGN KEY (registered_by_user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS crops (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    scientific_name TEXT,
    typical_stages TEXT NOT NULL,
    description TEXT,
    is_supported INTEGER NOT NULL DEFAULT 1 CHECK(is_supported IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS diseases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    crop_id INTEGER NOT NULL,
    class_key TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    pathogen_type TEXT NOT NULL,
    symptoms TEXT,
    prevention_guidance TEXT,
    is_healthy INTEGER NOT NULL DEFAULT 0 CHECK(is_healthy IN (0, 1)),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (crop_id) REFERENCES crops(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS fertilizers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    category TEXT NOT NULL,
    npk_ratio TEXT NOT NULL,
    nutrients TEXT NOT NULL,
    formulation TEXT NOT NULL,
    unit TEXT NOT NULL DEFAULT 'kg',
    unit_price REAL NOT NULL CHECK(unit_price >= 0),
    description TEXT,
    application_notes TEXT,
    safety_precautions TEXT,
    image_url TEXT,
    source_site TEXT,
    source_url TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    crop_id INTEGER,
    disease_id INTEGER,
    severity_category TEXT NOT NULL CHECK(severity_category IN ('R1', 'R2', 'R3', 'R4', 'ALL')),
    fertilizer_id INTEGER,
    nutrient_rationale TEXT NOT NULL,
    application_guidance TEXT NOT NULL,
    recommended_quantity_note TEXT NOT NULL,
    disease_management_advice TEXT NOT NULL,
    safety_precautions TEXT NOT NULL,
    source_reference TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (crop_id) REFERENCES crops(id) ON DELETE CASCADE,
    FOREIGN KEY (disease_id) REFERENCES diseases(id) ON DELETE CASCADE,
    FOREIGN KEY (fertilizer_id) REFERENCES fertilizers(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS disease_analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_code TEXT UNIQUE NOT NULL,
    farmer_id INTEGER NOT NULL,
    analyzed_by_user_id INTEGER,
    selected_crop TEXT NOT NULL,
    predicted_crop TEXT,
    predicted_disease TEXT,
    predicted_class_key TEXT,
    is_healthy INTEGER,
    model_status TEXT NOT NULL CHECK(model_status IN ('trained', 'untrained')),
    prediction_status TEXT NOT NULL CHECK(prediction_status IN ('completed', 'model_untrained')),
    confidence_score REAL,
    top_predictions_json TEXT,
    total_leaf_area_px INTEGER NOT NULL CHECK(total_leaf_area_px >= 0),
    infected_leaf_area_px INTEGER NOT NULL CHECK(infected_leaf_area_px >= 0),
    healthy_leaf_area_px INTEGER NOT NULL CHECK(healthy_leaf_area_px >= 0),
    severity_percentage REAL NOT NULL CHECK(severity_percentage >= 0 AND severity_percentage <= 100),
    severity_category TEXT NOT NULL CHECK(severity_category IN ('R1', 'R2', 'R3', 'R4')),
    severity_label TEXT NOT NULL,
    original_image_path TEXT NOT NULL,
    preprocessed_image_path TEXT NOT NULL,
    grayscale_image_path TEXT,
    segmented_leaf_path TEXT NOT NULL,
    highlighted_disease_path TEXT NOT NULL,
    recommendation_json TEXT NOT NULL,
    pdf_report_path TEXT,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (farmer_id) REFERENCES farmers(id) ON DELETE CASCADE,
    FOREIGN KEY (analyzed_by_user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS inventory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    shop_owner_id INTEGER NOT NULL,
    fertilizer_id INTEGER NOT NULL,
    stock_quantity REAL NOT NULL DEFAULT 0 CHECK(stock_quantity >= 0),
    reorder_level REAL NOT NULL DEFAULT 10 CHECK(reorder_level >= 0),
    selling_price REAL NOT NULL CHECK(selling_price >= 0),
    batch_number TEXT,
    expiry_date TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (shop_owner_id, fertilizer_id),
    FOREIGN KEY (shop_owner_id) REFERENCES shop_owners(id) ON DELETE CASCADE,
    FOREIGN KEY (fertilizer_id) REFERENCES fertilizers(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sales (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    bill_number TEXT UNIQUE NOT NULL,
    shop_owner_id INTEGER NOT NULL,
    farmer_id INTEGER NOT NULL,
    analysis_id INTEGER,
    subtotal REAL NOT NULL CHECK(subtotal >= 0),
    discount REAL NOT NULL DEFAULT 0 CHECK(discount >= 0),
    tax_amount REAL NOT NULL DEFAULT 0 CHECK(tax_amount >= 0),
    total_amount REAL NOT NULL CHECK(total_amount >= 0),
    payment_method TEXT NOT NULL DEFAULT 'Cash',
    payment_status TEXT NOT NULL DEFAULT 'Paid',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (shop_owner_id) REFERENCES shop_owners(id) ON DELETE CASCADE,
    FOREIGN KEY (farmer_id) REFERENCES farmers(id) ON DELETE RESTRICT,
    FOREIGN KEY (analysis_id) REFERENCES disease_analysis(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sale_id INTEGER,
    inventory_id INTEGER,
    fertilizer_id INTEGER NOT NULL,
    quantity REAL NOT NULL CHECK(quantity > 0),
    unit_price REAL NOT NULL CHECK(unit_price >= 0),
    line_total REAL NOT NULL CHECK(line_total >= 0),
    transaction_type TEXT NOT NULL DEFAULT 'SALE' CHECK(transaction_type IN ('SALE', 'RESTOCK', 'ADJUSTMENT')),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (sale_id) REFERENCES sales(id) ON DELETE CASCADE,
    FOREIGN KEY (inventory_id) REFERENCES inventory(id) ON DELETE SET NULL,
    FOREIGN KEY (fertilizer_id) REFERENCES fertilizers(id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS farmer_crops (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    farmer_id INTEGER NOT NULL,
    crop_name TEXT NOT NULL,
    land_area REAL,
    soil_type TEXT,
    crop_growth_stage TEXT,
    notes TEXT,
    assigned_by_user_id INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (farmer_id, crop_name),
    FOREIGN KEY (farmer_id) REFERENCES farmers(id) ON DELETE CASCADE,
    FOREIGN KEY (assigned_by_user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS scraped_fertilizers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fertilizer_key TEXT NOT NULL,
    product_title TEXT NOT NULL,
    npk_ratio TEXT,
    price REAL NOT NULL CHECK(price >= 0),
    unit_label TEXT DEFAULT '1 kg',
    image_url TEXT NOT NULL,
    product_url TEXT NOT NULL,
    source_site TEXT NOT NULL,
    crop_tags TEXT,
    severity_tiers TEXT,
    description TEXT,
    is_live INTEGER NOT NULL DEFAULT 1,
    scraped_at TEXT,
    UNIQUE (fertilizer_key, source_site)
);

CREATE INDEX IF NOT EXISTS idx_farmers_crop ON farmers(crop);
CREATE INDEX IF NOT EXISTS idx_farmer_crops_farmer ON farmer_crops(farmer_id);
CREATE INDEX IF NOT EXISTS idx_scraped_fert_key ON scraped_fertilizers(fertilizer_key);
CREATE INDEX IF NOT EXISTS idx_analysis_farmer ON disease_analysis(farmer_id);
CREATE INDEX IF NOT EXISTS idx_analysis_crop ON disease_analysis(selected_crop);
CREATE INDEX IF NOT EXISTS idx_analysis_severity ON disease_analysis(severity_category);
CREATE INDEX IF NOT EXISTS idx_sales_shop ON sales(shop_owner_id);
CREATE INDEX IF NOT EXISTS idx_inventory_shop ON inventory(shop_owner_id);
"""


def _normalize_pg_value(val):
    """Normalize Postgres datetime and Decimal objects to JSON-safe Python primitives."""
    if isinstance(val, _dt.datetime):
        return val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(val, _dt.date):
        return val.isoformat()
    if isinstance(val, _dec.Decimal):
        return float(val)
    return val


class CompatRow(dict):
    """Row dictionary supporting both column-name lookup and integer-index lookup."""

    def __init__(self, raw_dict):
        cleaned = {k: _normalize_pg_value(v) for k, v in raw_dict.items()}
        super().__init__(cleaned)
        self._ordered = list(cleaned.values())

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._ordered[key]
        return super().__getitem__(key)


def _translate_sql_for_pg(sql, escape_percent=False):
    """Convert SQLite-flavored SQL (?, LIKE, INSERT OR IGNORE) into PostgreSQL syntax."""
    out = []
    in_single = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single and i + 1 < len(sql) and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single = not in_single
        elif ch == "?" and not in_single:
            out.append("%s")
        elif ch == "%" and escape_percent:
            out.append("%%")
        else:
            out.append(ch)
        i += 1

    translated = "".join(out)
    # Case-insensitive LIKE parity with SQLite
    translated = re.sub(r"\bLIKE\b", "ILIKE", translated, flags=re.IGNORECASE)

    # INSERT OR IGNORE -> INSERT ... ON CONFLICT DO NOTHING
    had_ignore = False
    if re.search(r"INSERT\s+OR\s+IGNORE\s+INTO", translated, flags=re.IGNORECASE):
        had_ignore = True
        translated = re.sub(
            r"INSERT\s+OR\s+IGNORE\s+INTO",
            "INSERT INTO",
            translated,
            count=1,
            flags=re.IGNORECASE,
        )
        if "ON CONFLICT" not in translated.upper():
            translated = translated.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"

    is_insert = bool(re.match(r"^\s*INSERT\s+INTO\b", translated, flags=re.IGNORECASE))
    wants_returning = is_insert and not had_ignore and "RETURNING" not in translated.upper()
    if wants_returning:
        translated = translated.rstrip().rstrip(";") + " RETURNING id"

    return translated, wants_returning


class PgCompatCursor:
    """Cursor adapter providing sqlite3-compatible lastrowid, fetchone, and fetchall."""

    def __init__(self, raw_cursor):
        self._cur = raw_cursor
        self.lastrowid = None

    def execute(self, sql, params=None):
        pg_sql, wants_returning = _translate_sql_for_pg(sql, escape_percent=(params is not None))
        self._cur.execute(pg_sql, tuple(params) if params is not None else None)
        if wants_returning:
            row = self._cur.fetchone()
            self.lastrowid = row["id"] if row else None
        return self

    def fetchone(self):
        row = self._cur.fetchone()
        return CompatRow(row) if row is not None else None

    def fetchall(self):
        return [CompatRow(r) for r in self._cur.fetchall()]


class PgCompatConnection:
    """Connection adapter exposing sqlite3-like .execute, .executemany, and .executescript."""

    def __init__(self, raw_conn, pool=None):
        self._conn = raw_conn
        self._pool = pool
        self._broken = False

    def execute(self, sql, params=None):
        from psycopg2.extras import RealDictCursor

        cur = PgCompatCursor(self._conn.cursor(cursor_factory=RealDictCursor))
        return cur.execute(sql, params)

    def executemany(self, sql, seq_of_params):
        for params in seq_of_params:
            self.execute(sql, params)

    def executescript(self, sql_script):
        with self._conn.cursor() as cur:
            for stmt in sql_script.split(";"):
                clean = stmt.strip()
                if clean:
                    cur.execute(clean)

    def commit(self):
        self._conn.commit()

    def rollback(self):
        try:
            self._conn.rollback()
        except Exception:
            self._broken = True

    def close(self):
        if self._pool is not None:
            is_dead = self._broken or getattr(self._conn, "closed", 1) != 0
            try:
                self._pool.putconn(self._conn, close=is_dead)
            except Exception:
                try:
                    self._conn.close()
                except Exception:
                    pass
        else:
            self._conn.close()


_PG_POOLS = {}
_PG_POOL_LOCK = threading.Lock()


def _get_pg_pool(dsn):
    with _PG_POOL_LOCK:
        pool = _PG_POOLS.get(dsn)
        if pool is None:
            from psycopg2.pool import ThreadedConnectionPool

            pool = ThreadedConnectionPool(minconn=1, maxconn=8, dsn=dsn, connect_timeout=15)
            _PG_POOLS[dsn] = pool
        return pool


def is_postgres_target(db_path=None):
    """Determine whether the target database is a PostgreSQL connection URL."""
    target = db_path if db_path is not None else Config.DATABASE_PATH
    return bool(target and str(target).startswith(("postgres://", "postgresql://")))


def get_connection(db_path=None):
    """Create and return a configured database connection (pooled Neon Postgres or SQLite)."""
    target = db_path if db_path is not None else Config.DATABASE_PATH
    if is_postgres_target(target):
        import psycopg2

        pool = _get_pg_pool(target)
        raw_conn = pool.getconn()
        # Verify pooled connection is alive in case Neon suspended an idle socket
        try:
            if getattr(raw_conn, "closed", 1) != 0:
                raise psycopg2.InterfaceError("Closed pooled connection")
            with raw_conn.cursor() as cur:
                cur.execute("SELECT 1")
            raw_conn.commit()
        except Exception:
            try:
                pool.putconn(raw_conn, close=True)
            except Exception:
                pass
            raw_conn = pool.getconn()
        return PgCompatConnection(raw_conn, pool=pool)

    os.makedirs(os.path.dirname(target), exist_ok=True)
    conn = sqlite3.connect(target, timeout=30.0, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path=None):
    """Context manager handling SQLite or PostgreSQL transactions safely."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_schema_columns(conn, is_pg=False):
    """Ensure new columns exist when upgrading an existing SQLite or PostgreSQL database."""
    if is_pg:
        for col in ("image_url", "source_site", "source_url"):
            conn.execute(f"ALTER TABLE fertilizers ADD COLUMN IF NOT EXISTS {col} TEXT")
        conn.execute("ALTER TABLE scraped_fertilizers ADD COLUMN IF NOT EXISTS description TEXT")
    else:
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(fertilizers)").fetchall()}
        for col in ("image_url", "source_site", "source_url"):
            if col not in existing:
                conn.execute(f"ALTER TABLE fertilizers ADD COLUMN {col} TEXT")
        sf_existing = {row["name"] for row in conn.execute("PRAGMA table_info(scraped_fertilizers)").fetchall()}
        if "description" not in sf_existing:
            conn.execute("ALTER TABLE scraped_fertilizers ADD COLUMN description TEXT")


def _seed_scraped_fertilizers(conn):
    """Populate crop-specific web-scraped listings & backfill descriptions and images."""
    from fertilizer_recommendation.scraper import get_baseline_scraped_records, get_fertilizer_image_map

    img_map = get_fertilizer_image_map()
    baseline = get_baseline_scraped_records()

    for item in baseline:
        existing_sf = conn.execute(
            "SELECT id, description, product_title FROM scraped_fertilizers WHERE fertilizer_key = ? AND source_site = ?",
            (item["fertilizer_key"], item["source_site"]),
        ).fetchone()
        if not existing_sf:
            conn.execute(
                """
                INSERT OR IGNORE INTO scraped_fertilizers (
                    fertilizer_key, product_title, npk_ratio, price, unit_label,
                    image_url, product_url, source_site, crop_tags, severity_tiers, description, is_live, scraped_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["fertilizer_key"],
                    item["product_title"],
                    item["npk_ratio"],
                    item["price"],
                    item["unit_label"],
                    item["image_url"],
                    item["product_url"],
                    item["source_site"],
                    item["crop_tags"],
                    item["severity_tiers"],
                    item["description"],
                    item["is_live"],
                    item["scraped_at"],
                ),
            )
        elif not existing_sf["description"] or existing_sf["product_title"] != item["product_title"]:
            conn.execute(
                """
                UPDATE scraped_fertilizers
                SET product_title = COALESCE(NULLIF(?, ''), product_title),
                    npk_ratio = ?, price = ?, unit_label = ?, image_url = ?, product_url = ?,
                    description = ?, crop_tags = ?, severity_tiers = ?
                WHERE id = ? AND is_live = 0
                """,
                (
                    item["product_title"],
                    item["npk_ratio"],
                    item["price"],
                    item["unit_label"],
                    item["image_url"],
                    item["product_url"],
                    item["description"],
                    item["crop_tags"],
                    item["severity_tiers"],
                    existing_sf["id"],
                ),
            )

    best_by_key = {}
    for item in baseline:
        if item["fertilizer_key"] not in best_by_key:
            best_by_key[item["fertilizer_key"]] = item

    ferts = conn.execute("SELECT id, name, image_url FROM fertilizers").fetchall()
    for f in ferts:
        if not f["image_url"]:
            info = best_by_key.get(f["name"])
            img = info["image_url"] if info else img_map.get(f["name"], "/static/images/fertilizers/fertilizer-pack.svg")
            site = info["source_site"] if info else "CropCare Catalog"
            url = info["product_url"] if info else ""
            conn.execute(
                "UPDATE fertilizers SET image_url = ?, source_site = COALESCE(NULLIF(source_site, ''), ?), source_url = COALESCE(NULLIF(source_url, ''), ?) WHERE id = ?",
                (img, site, url, f["id"]),
            )


def _sync_farmer_primary_crops(conn):
    """Ensure every farmer's primary crop has a corresponding entry in farmer_crops."""
    fc_count = conn.execute("SELECT COUNT(*) FROM farmer_crops").fetchone()[0]
    f_count = conn.execute("SELECT COUNT(*) FROM farmers").fetchone()[0]
    if f_count > 0 and fc_count == 0:
        rows = conn.execute(
            "SELECT id, crop, land_area, soil_type, crop_growth_stage, registered_by_user_id FROM farmers"
        ).fetchall()
        for r in rows:
            conn.execute(
                """
                INSERT OR IGNORE INTO farmer_crops (
                    farmer_id, crop_name, land_area, soil_type, crop_growth_stage, notes, assigned_by_user_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (r["id"], r["crop"], r["land_area"], r["soil_type"], r["crop_growth_stage"], "Primary farm crop", r["registered_by_user_id"]),
            )


def _seed_initial_data(conn):
    """Populate default users, crops, diseases, fertilizers, verified recommendations, and shop stock."""
    # Ensure default seeded shop owner WhatsApp number reflects configured shop phone on existing DBs too
    conn.execute(
        "UPDATE users SET phone = '7013639099' WHERE username = 'shop_owner' AND (phone IS NULL OR phone = '' OR phone = '9876543210')"
    )
    # Fast-path exit on already-initialized databases (saves ~40 round-trips per serverless cold start)
    user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if user_count > 0:
        crop_count = conn.execute("SELECT COUNT(*) FROM crops").fetchone()[0]
        fert_count = conn.execute("SELECT COUNT(*) FROM fertilizers").fetchone()[0]
        if crop_count >= 4 and fert_count >= 10:
            conn.execute(
                """
                INSERT OR IGNORE INTO crops (name, scientific_name, typical_stages, description, is_supported)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "Cotton",
                    "Gossypium hirsutum",
                    "Seedling,Vegetative,Squaring,Flowering,Boll Development,Maturity",
                    "Major fiber cash crop sensitive to Bacterial Blight, Alternaria Leaf Spot, Grey Mildew, and Boll Rot.",
                    1,
                ),
            )
            for p_fert in (
                (
                    "Neem Cake Organic Fertilizer",
                    "Organic Amendment",
                    "Organic+Azadirachtin",
                    "Azadirachtin, Organic Nitrogen, Natural Pest Deterrent",
                    "Powder",
                    "kg",
                    220.00,
                    "Pure organic Neem Khali enriching soil fertility while deterring soil pupae, borers, whiteflies, and root pests.",
                    "Incorporate around root zone at planting or side-dressing.",
                    "Store in dry shaded bags.",
                ),
                (
                    "Katyayani Activated Neem Oil 3000 PPM",
                    "Organic Bio-Protectant",
                    "Azadirachtin 3000 PPM",
                    "Botanical Azadirachtin 3000 PPM Emulsion",
                    "Liquid",
                    "L",
                    227.00,
                    "Broad-spectrum botanical bio-insecticide controlling sucking and chewing crop pests cleanly.",
                    "Dilute 2-3 ml/L water and spray evenly onto leaf undersides during cool morning or evening hours.",
                    "Avoid spraying during midday heat or peak bee foraging hours.",
                ),
                (
                    "Utkarsh Zymoz Liquid Seaweed Extract",
                    "Organic Amendment",
                    "Seaweed+Cytokinin+K",
                    "Marine Ascophyllum Seaweed Bioactives & Chelated K",
                    "Liquid",
                    "L",
                    190.00,
                    "Stimulates vigorous canopy regeneration after pest sap-sucking or foliar lesion stress.",
                    "Foliar spray 2-3 ml/L during vegetative or post-stress recovery.",
                    "Store away from direct sunlight.",
                ),
            ):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO fertilizers (
                        name, category, npk_ratio, nutrients, formulation, unit, unit_price,
                        description, application_notes, safety_precautions
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    p_fert,
                )
            _sync_farmer_primary_crops(conn)
            _seed_scraped_fertilizers(conn)
            return

    # 1. Seed default accounts if no users exist
    if user_count == 0:
        users_seed = [
            (
                "admin",
                "admin@agriai.local",
                "System Administrator",
                generate_password_hash("Admin@123"),
                "admin",
                "9000000001",
            ),
            (
                "shop_owner",
                "shop@agriai.local",
                "Suresh Patel",
                generate_password_hash("Shop@123"),
                "shop_owner",
                "7013639099",
            ),
            (
                "farmer_ramesh",
                "farmer@agriai.local",
                "Ramesh Kumar",
                generate_password_hash("Farmer@123"),
                "farmer",
                "9845012345",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO users (username, email, full_name, password_hash, role, phone)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            users_seed,
        )

        shop_user = conn.execute("SELECT id FROM users WHERE username = 'shop_owner'").fetchone()
        farmer_user = conn.execute("SELECT id FROM users WHERE username = 'farmer_ramesh'").fetchone()

        if shop_user:
            conn.execute(
                """
                INSERT INTO shop_owners (user_id, shop_name, license_number, address, district, state, gst_number)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    shop_user["id"],
                    "GreenLeaf Agro Kendra",
                    "AGRI-FERT-2026-4412",
                    "Market Yard Road, Shop No. 14",
                    "Guntur",
                    "Andhra Pradesh",
                    "37AABCG1234F1Z5",
                ),
            )

        if farmer_user:
            farmers_seed = [
                (
                    farmer_user["id"],
                    shop_user["id"] if shop_user else None,
                    "Ramesh Kumar",
                    "9845012345",
                    "Pedakakani",
                    "Guntur",
                    "Andhra Pradesh",
                    "Tomato",
                    3.5,
                    "Acres",
                    "Red Loamy",
                    "Vegetative",
                    210.0,
                    38.0,
                    185.0,
                    6.6,
                ),
                (
                    None,
                    shop_user["id"] if shop_user else None,
                    "Lakshmi Narayana",
                    "9701234567",
                    "Tenali",
                    "Guntur",
                    "Andhra Pradesh",
                    "Paddy/Rice",
                    5.0,
                    "Acres",
                    "Clay Loam",
                    "Tillering",
                    195.0,
                    42.0,
                    160.0,
                    6.8,
                ),
                (
                    None,
                    shop_user["id"] if shop_user else None,
                    "Mahesh Reddy",
                    "9912345678",
                    "Nandikotkur",
                    "Kurnool",
                    "Andhra Pradesh",
                    "Maize",
                    4.0,
                    "Acres",
                    "Black Cotton",
                    "Flowering",
                    240.0,
                    45.0,
                    220.0,
                    7.4,
                ),
            ]
            conn.executemany(
                """
                INSERT INTO farmers (
                    user_id, registered_by_user_id, farmer_name, mobile_number,
                    village, district, state, crop, land_area, land_unit,
                    soil_type, crop_growth_stage, soil_n, soil_p, soil_k, soil_ph
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                farmers_seed,
            )

    # 2. Seed supported crops
    crops_seed = [
        (
            "Tomato",
            "Solanum lycopersicum",
            "Seedling,Vegetative,Flowering,Fruiting,Maturity",
            "High-value vegetable crop susceptible to early/late blight, bacterial spot, and viral curls.",
            1,
        ),
        (
            "Paddy/Rice",
            "Oryza sativa",
            "Seedling,Tillering,Panicle Initiation,Flowering,Grain Filling",
            "Staple cereal crop sensitive to Rice Blast, Bacterial Leaf Blight, Brown Spot, and Tungro.",
            1,
        ),
        (
            "Maize",
            "Zea mays",
            "Seedling,Vegetative,Tasseling/Flowering,Grain Filling,Maturity",
            "Major cereal crop affected by Gray Leaf Spot, Common Rust, and Northern Corn Leaf Blight.",
            1,
        ),
        (
            "Banana",
            "Musa acuminata",
            "Establishment,Vegetative,Shooting/Flowering,Bunch Development,Maturity",
            "Perennial fruit crop prone to Sigatoka, Cordana, and Pestalotiopsis foliar diseases.",
            1,
        ),
        (
            "Cotton",
            "Gossypium hirsutum",
            "Seedling,Vegetative,Squaring,Flowering,Boll Development,Maturity",
            "Major fiber cash crop sensitive to Bacterial Blight, Alternaria Leaf Spot, Grey Mildew, and Boll Rot.",
            1,
        ),
    ]
    for crop_row in crops_seed:
        conn.execute(
            """
            INSERT OR IGNORE INTO crops (name, scientific_name, typical_stages, description, is_supported)
            VALUES (?, ?, ?, ?, ?)
            """,
            crop_row,
        )

    crop_map = {
        row["name"]: row["id"]
        for row in conn.execute("SELECT id, name FROM crops").fetchall()
    }

    # 3. Seed diseases aligned with models/class_names.json
    diseases_seed = [
        # Tomato
        ("Tomato", "Tomato___Bacterial_spot", "Bacterial Spot", "Bacterial",
         "Small water-soaked dark brown to black spots with yellow halos on leaves and raised scabby spots on fruit.",
         "Use disease-free certified seed, avoid overhead irrigation, remove infected lower foliage, and sanitize tools.", 0),
        ("Tomato", "Tomato___Early_blight", "Early Blight", "Fungal",
         "Dark brown concentric ring ('target-board') lesions on older lower leaves with surrounding yellowing.",
         "Maintain balanced potassium nutrition, mulch soil to prevent splash dispersal, prune lower infected leaves, and rotate crops.", 0),
        ("Tomato", "Tomato___Late_blight", "Late Blight", "Oomycete",
         "Irregular water-soaked pale green to dark brown/black lesions on leaves with white mold growth under humid undersides.",
         "Ensure air circulation, avoid evening irrigation, destroy heavily infected plants promptly, and consult KVK for protective fungicides.", 0),
        ("Tomato", "Tomato___Leaf_Mold", "Leaf Mold", "Fungal",
         "Pale green to yellow spots on upper leaf surface with olive-green to grayish-purple velvety mold underneath.",
         "Reduce canopy humidity, increase plant spacing and greenhouse ventilation, and water at the root zone.", 0),
        ("Tomato", "Tomato___Septoria_leaf_spot", "Septoria Leaf Spot", "Fungal",
         "Circular spots with dark brown margins and gray-tan centers speckled with tiny black pycnidia.",
         "Remove crop debris after harvest, avoid working in wet foliage, and apply mulch.", 0),
        ("Tomato", "Tomato___Spider_mites Two-spotted_spider_mite", "Two-Spotted Spider Mite", "Pest/Mite",
         "Fine yellow stippling on upper leaf surface, bronzing, and delicate webbing under dry dusty conditions.",
         "Maintain adequate soil moisture, avoid dust buildup and broad-spectrum pyrethroid overuse that kills predatory mites.", 0),
        ("Tomato", "Tomato___Target_Spot", "Target Spot", "Fungal",
         "Necrotic lesions with light brown centers and concentric rings causing premature defoliation.",
         "Improve canopy airflow, avoid excess nitrogen, and remove severely blighted leaves.", 0),
        ("Tomato", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Yellow Leaf Curl Virus", "Viral",
         "Upward leaf curling, marginal yellowing, stunted shoot growth, and reduced flower/fruit set transmitted by whiteflies.",
         "Control Bemisia tabaci whitefly vectors using yellow sticky traps and insect-proof nets; rogue infected young plants.", 0),
        ("Tomato", "Tomato___Tomato_mosaic_virus", "Tomato Mosaic Virus", "Viral",
         "Light and dark green mottling, fern-like leaf distortion, and stunted growth spread mechanically.",
         "Disinfect hands and pruning tools with milk or trisodium phosphate, use resistant varieties, and avoid tobacco handling.", 0),
        ("Tomato", "Tomato___healthy", "Healthy", "Healthy",
         "Uniform dark-green turgid foliage free from necrotic lesions, chlorotic halos, or curling.",
         "Continue balanced soil-test-based nutrition and preventive scouting every 5-7 days.", 1),

        # Paddy/Rice
        ("Paddy/Rice", "Rice___Bacterial_blight", "Bacterial Leaf Blight", "Bacterial",
         "Water-soaked yellow-to-straw-colored wavy stripes starting from leaf tips and margins, with bacterial ooze in morning dew.",
         "Drain standing water temporarily if severe, avoid excess top-dressed nitrogen, and keep bunds weed-free.", 0),
        ("Paddy/Rice", "Rice___Blast", "Rice Blast", "Fungal",
         "Diamond or spindle-shaped lesions with whitish-gray centers and brown margins on leaves; can affect nodes and neck.",
         "Avoid excessive nitrogen fertilization, maintain continuous shallow flooding rather than drought stress, and grow tolerant varieties.", 0),
        ("Paddy/Rice", "Rice___Brown_spot", "Brown Spot", "Fungal",
         "Oval to circular dark brown spots with yellow halos; commonly associated with nutrient-deficient or potassium/silicon-poor soils.",
         "Correct soil potassium, zinc, and silicon deficiencies based on soil testing and improve water management.", 0),
        ("Paddy/Rice", "Rice___Tungro", "Tungro Virus", "Viral",
         "Yellow-orange discoloration from leaf tips downward and severe stunting, vectored by green leafhoppers.",
         "Rogue infected hills early, synchronize planting across neighboring fields, and manage green leafhopper vectors.", 0),
        ("Paddy/Rice", "Rice___healthy", "Healthy", "Healthy",
         "Healthy upright green rice blades without spindle spots, streaks, or orange discoloration.",
         "Maintain recommended split NPK fertilization and alternate wetting/drying water schedule.", 1),

        # Maize
        ("Maize", "Maize___Cercospora_leaf_spot Gray_leaf_spot", "Gray Leaf Spot", "Fungal",
         "Rectangular tan-to-gray lesions strictly bounded by parallel leaf veins.",
         "Rotate maize with non-host legumes, incorporate infected residue, and maintain adequate potassium nutrition.", 0),
        ("Maize", "Maize___Common_rust_", "Common Rust", "Fungal",
         "Cinnamon-brown elongated pustules scattered on both upper and lower leaf surfaces.",
         "Plant resistant hybrids and monitor early vegetative stages during cool humid periods.", 0),
        ("Maize", "Maize___Northern_Leaf_Blight", "Northern Leaf Blight", "Fungal",
         "Long cigar-shaped grayish-green to tan necrotic lesions parallel to leaf margins.",
         "Use resistant hybrids, manage crop residue, and ensure balanced NPK fertilization.", 0),
        ("Maize", "Maize___healthy", "Healthy", "Healthy",
         "Vigorous green leaves with intact lamina and no pustules or elongated necrotic streaks.",
         "Follow growth-stage nitrogen splits and potassium balance per soil health card.", 1),

        # Banana
        ("Banana", "Banana___Cordana", "Cordana Leaf Spot", "Fungal",
         "Large oval pale-brown spots with concentric zonate bands and bright yellow margins near leaf edges.",
         "Prune and destroy heavily spotted older leaves, improve drainage, and maintain potassium nutrition.", 0),
        ("Banana", "Banana___Pestalotiopsis", "Pestalotiopsis Leaf Spot", "Fungal",
         "Irregular grayish-brown necrotic patches with dark borders on older banana leaves.",
         "Ensure adequate soil drainage, avoid drought/sunscald stress, and apply balanced potash and micronutrients.", 0),
        ("Banana", "Banana___Sigatoka", "Black Sigatoka", "Fungal",
         "Reddish-brown specks elongating into dark streaks that coalesce into large necrotic patches.",
         "De-leaf severely infected foliage, maintain wider spacing and drainage, and follow potassium-rich feeding.", 0),
        ("Banana", "Banana___healthy", "Healthy", "Healthy",
         "Broad lush green banana leaves without marginal necrosis or yellow-halo streaks.",
         "Maintain regular drip/basin moisture and potash-rich nutrition during vegetative and bunch stages.", 1),

        # Cotton
        ("Cotton", "Cotton___Bacterial_blight", "Bacterial Blight", "Bacterial",
         "Angular water-soaked leaf spots along veins turning dark brown to black with premature shedding.",
         "Use acid-delinted certified seed, remove infected volunteer cotton, and maintain potassium and micronutrient vigor.", 0),
        ("Cotton", "Cotton___Alternaria_leaf_spot", "Alternaria Leaf Spot", "Fungal",
         "Small brown circular spots with concentric rings and cracked dry centers on lower mature leaves.",
         "Maintain balanced potash, zinc, and humic root health; avoid moisture stress and dense canopy.", 0),
        ("Cotton", "Cotton___Powdery_mildew", "Grey Mildew / Powdery Mildew", "Fungal",
         "Whitish-grey powdery fungal growth on leaf undersides leading to yellowing and premature defoliation.",
         "Ensure proper spacing, remove lower diseased foliage, and balance potassium/boron nutrition.", 0),
        ("Cotton", "Cotton___healthy", "Healthy", "Healthy",
         "Healthy green five-lobed cotton foliage with uniform lamina and intact squaring buds.",
         "Follow split nutrition, boron-micronutrient foliar sprays at squaring, and regular whitefly scouting.", 1),
    ]

    for crop_name, class_key, d_name, pathogen, symptoms, prevention, is_healthy in diseases_seed:
        crop_id = crop_map.get(crop_name)
        if crop_id:
            conn.execute(
                """
                INSERT OR IGNORE INTO diseases (
                    crop_id, class_key, name, pathogen_type, symptoms, prevention_guidance, is_healthy
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (crop_id, class_key, d_name, pathogen, symptoms, prevention, is_healthy),
            )

    # 4. Seed verified agricultural fertilizers
    fertilizers_seed = [
        (
            "Muriate of Potash (MOP)",
            "Potassic",
            "0-0-60",
            "60% K2O (Potassium)",
            "Granular",
            "kg",
            18.50,
            "Concentrated potassium fertilizer supporting cell wall strength, stomatal regulation, and foliar disease tolerance.",
            "Apply as basal or split top-dressing near root zone in moist soil; avoid chloride-sensitive stages where SOP is preferred.",
            "Store in dry moisture-proof bags; wash hands after handling.",
        ),
        (
            "Sulphate of Potash (SOP)",
            "Potassic",
            "0-0-50+17.5S",
            "50% K2O, 17.5% Sulphur",
            "Water Soluble",
            "kg",
            95.00,
            "Chloride-free potassium and sulphur source ideal for Tomato, Banana, and foliar/fertigation support.",
            "Suitable for drip fertigation or foliar spray as per Soil Health Card and crop stage.",
            "Avoid mixing with high-calcium solutions in the same tank to prevent precipitation.",
        ),
        (
            "NPK 19-19-19 (Water Soluble)",
            "NPK Complex",
            "19-19-19",
            "19% N, 19% P2O5, 19% K2O",
            "Water Soluble",
            "kg",
            125.00,
            "Balanced water-soluble nutrient blend for healthy vegetative growth and recovery when soil nutrients are low.",
            "Use strictly when active fungal/bacterial spread is under control and nitrogen excess is not contraindicated.",
            "Do not apply during midday heat; keep out of reach of children and livestock.",
        ),
        (
            "NPK 13-0-45 (Potassium Nitrate)",
            "NPK Complex",
            "13-0-45",
            "13% N, 45% K2O",
            "Water Soluble",
            "kg",
            140.00,
            "High-potassium, low-chloride water-soluble nutrient supporting flowering, fruiting, and stress resilience.",
            "Apply via fertigation or recommended foliar dilution during flowering/fruiting stages.",
            "Oxidizer; store away from flammable materials and direct heat.",
        ),
        (
            "Neem Coated Urea",
            "Nitrogenous",
            "46-0-0",
            "46% Nitrogen",
            "Granular",
            "kg",
            6.50,
            "Standard nitrogen source for healthy cereal and vegetable vegetative stages; AVOID excess during Blast or Bacterial Blight.",
            "Apply in split doses ONLY on healthy crops or non-nitrogen-aggravated deficiency conditions per Soil Health Card.",
            "Never over-apply on diseased paddy/tomato foliage as excess N increases disease susceptibility.",
        ),
        (
            "Diammonium Phosphate (DAP)",
            "Phosphatic",
            "18-46-0",
            "18% Nitrogen, 46% P2O5",
            "Granular",
            "kg",
            27.00,
            "Basal phosphorus and starter nitrogen fertilizer supporting early root development.",
            "Incorporate at planting/basal stage; not intended for late-stage foliar disease treatment.",
            "Avoid direct contact with germinating seeds at high concentration.",
        ),
        (
            "Single Super Phosphate (SSP)",
            "Phosphatic",
            "0-16-0+11S+19Ca",
            "16% P2O5, 11% S, 19% Ca",
            "Granular",
            "kg",
            11.00,
            "Phosphorus, sulphur, and calcium source strengthening root vigor and cell walls.",
            "Best used as basal soil amendment at land preparation.",
            "Wear mask and gloves when broadcasting powdered grades.",
        ),
        (
            "Calcium Nitrate",
            "Secondary Nutrient",
            "15.5-0-0+18.5Ca",
            "15.5% N, 18.5% Ca",
            "Water Soluble",
            "kg",
            85.00,
            "Soluble calcium source strengthening plant cell walls in Tomato and Banana.",
            "Apply via drip/soil drench during flowering and fruit development; do not mix with sulphates or phosphates.",
            "Hygroscopic; keep container tightly sealed.",
        ),
        (
            "Zinc Sulphate Monohydrate (33% Zn)",
            "Micronutrient",
            "0-0-0+33Zn",
            "33% Zinc, 15% Sulphur",
            "Powder",
            "kg",
            110.00,
            "Corrects zinc deficiency in Paddy/Rice and Maize soils, improving overall plant vigor against Brown Spot.",
            "Apply based on soil test / deficiency confirmation; avoid mixing directly with phosphatic fertilizers.",
            "Wear protective gloves and avoid inhalation of fine dust.",
        ),
        (
            "Enriched Vermicompost / Organic Manure",
            "Organic Amendment",
            "1.5-1.0-1.5",
            "Organic Carbon, Humic Substances, Slow-release NPK",
            "Granular",
            "kg",
            12.00,
            "Improves soil microbial diversity, moisture retention, and long-term root resilience across all soil types.",
            "Incorporate into root zone during basal preparation or side-dressing.",
            "Use well-decomposed compost only to avoid introducing soil-borne pathogens.",
        ),
        (
            "Neem Cake Organic Fertilizer",
            "Organic Amendment",
            "Organic+Azadirachtin",
            "Azadirachtin, Organic Nitrogen, Natural Pest Deterrent",
            "Powder",
            "kg",
            220.00,
            "Pure organic Neem Khali enriching soil fertility while deterring soil pupae, borers, whiteflies, and root pests.",
            "Incorporate around root zone at planting or side-dressing.",
            "Store in dry shaded bags.",
        ),
        (
            "Katyayani Activated Neem Oil 3000 PPM",
            "Organic Bio-Protectant",
            "Azadirachtin 3000 PPM",
            "Botanical Azadirachtin 3000 PPM Emulsion",
            "Liquid",
            "L",
            227.00,
            "Broad-spectrum botanical bio-insecticide controlling sucking and chewing crop pests cleanly.",
            "Dilute 2-3 ml/L water and spray evenly onto leaf undersides during cool morning or evening hours.",
            "Avoid spraying during midday heat or peak bee foraging hours.",
        ),
        (
            "Utkarsh Zymoz Liquid Seaweed Extract",
            "Organic Amendment",
            "Seaweed+Cytokinin+K",
            "Marine Ascophyllum Seaweed Bioactives & Chelated K",
            "Liquid",
            "L",
            190.00,
            "Stimulates vigorous canopy regeneration after pest sap-sucking or foliar lesion stress.",
            "Foliar spray 2-3 ml/L during vegetative or post-stress recovery.",
            "Store away from direct sunlight.",
        ),
    ]

    for fert in fertilizers_seed:
        conn.execute(
            """
            INSERT OR IGNORE INTO fertilizers (
                name, category, npk_ratio, nutrients, formulation, unit, unit_price,
                description, application_notes, safety_precautions
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            fert,
        )

    fert_map = {
        row["name"]: row["id"]
        for row in conn.execute("SELECT id, name FROM fertilizers").fetchall()
    }
    disease_map = {
        row["class_key"]: (row["id"], row["crop_id"])
        for row in conn.execute("SELECT id, crop_id, class_key FROM diseases").fetchall()
    }

    # 5. Seed baseline verified recommendations if empty
    rec_count = conn.execute("SELECT COUNT(*) FROM recommendations").fetchone()[0]
    if rec_count == 0:
        rec_seed = [
            (
                "Tomato___Early_blight",
                "ALL",
                "Sulphate of Potash (SOP)",
                "Potassium strengthens epidermal cell walls and slows Alternaria solani lesion expansion; avoid excessive nitrogen top-dressing.",
                "Apply SOP only if soil K is low/medium and crop is in vegetative-to-fruiting stage; pair with protective copper/fungicide advisory from KVK.",
                "Follow Soil Health Card K recommendation; do not exceed recommended K split rate without soil test.",
                "Prune heavily spotted lower leaves, mulch soil bed, switch to drip/furrow irrigation, and consult KVK for label-approved fungicide.",
                "Separate disease-control sprays from nutrient sprays; wear gloves, mask, and eye protection during any spray operation.",
                "ICAR-IIHR / TNAU Tomato Crop Production & Protection Guide",
            ),
            (
                "Tomato___Late_blight",
                "ALL",
                "Calcium Nitrate",
                "Fertilizer does NOT cure Late Blight (Phytophthora infestans). Maintain balanced calcium and potassium only to support un-infected tissue vigor; withhold excess nitrogen.",
                "Suspend nitrogenous top-dressing immediately; prioritize field sanitation and emergency oomycete control per agricultural officer advice.",
                "No curative fertilizer dosage — maintain basal/soil-test calcium & potassium levels only.",
                "Remove and destroy severely blighted foliage away from field; eliminate overhead wetting; seek urgent KVK fungicide guidance.",
                "Do not enter wet fields during active sporulation to avoid spreading zoospores across healthy rows.",
                "ICAR / FAO Integrated Management of Tomato Late Blight",
            ),
            (
                "Tomato___healthy",
                "ALL",
                "NPK 19-19-19 (Water Soluble)",
                "Healthy crop detected — maintain balanced NPK nutrition matched to growth stage and soil nutrient test.",
                "Apply balanced vegetative/fruiting nutrition via fertigation or split soil application according to Soil Health Card.",
                "Calibrate strictly to local State Agricultural University package of practices & Soil Health Card values.",
                "Continue weekly field scouting for early foliar spots or whitefly vectors.",
                "Avoid unnecessary chemical sprays on healthy plants to preserve beneficial pollinators and natural predators.",
                "ICAR / State Agricultural University Package of Practices",
            ),
            (
                "Rice___Blast",
                "ALL",
                "Muriate of Potash (MOP)",
                "Excess Nitrogen severely aggravates Rice Blast (Magnaporthe oryzae). Balanced Potassium improves silica deposition and tissue resistance.",
                "STOP nitrogen top-dressing immediately during active Blast infection. Provide potassium support only if soil K is deficient.",
                "Do not apply Urea; calibrate MOP strictly to soil test / state rice recommendation.",
                "Maintain shallow uniform water level (avoid drought stress), remove weed hosts on bunds, and consult KVK for Blast-specific fungicide.",
                "Never mix fertilizer inputs blindly with plant protection chemicals without compatibility verification.",
                "IRRI Rice Knowledge Bank & ICAR-IIRR Blast Management Advisory",
            ),
            (
                "Rice___Bacterial_blight",
                "ALL",
                "Muriate of Potash (MOP)",
                "Fertilizer cannot cure Xanthomonas oryzae bacterial blight; excess nitrogen worsens disease spread. Potassium supports stalk strength.",
                "Withhold urea/nitrogen immediately; drain stagnant water partially and apply potash only if soil test indicates K deficiency.",
                "No curative fertilizer dosage; avoid N fertilization until symptoms stabilize.",
                "Drain excess field water, keep bunds clean, avoid clipping leaf tips during transplanting, and consult agricultural officer.",
                "Prevent irrigation water runoff from infected plots into healthy neighboring paddy fields.",
                "IRRI Rice Knowledge Bank — Bacterial Blight Management",
            ),
            (
                "Rice___Brown_spot",
                "ALL",
                "Zinc Sulphate Monohydrate (33% Zn)",
                "Rice Brown Spot (Bipolaris oryzae) is strongly linked with nutrient-stressed, potassium- or zinc-deficient soils.",
                "Correct underlying soil K and Zn deficiencies based on soil testing alongside seed/foliar disease management.",
                "Apply Zinc Sulphate / Potash strictly per Soil Health Card and state agricultural guidelines.",
                "Correct water stress, use certified treated seed next season, and balance soil organic matter with compost.",
                "Do not mix Zinc Sulphate directly with DAP or high-phosphate fertilizers in the same application pass.",
                "IRRI Rice Knowledge Bank & ICAR-NRRI Nutrient-Disease Interaction Guide",
            ),
            (
                "Rice___healthy",
                "ALL",
                "Neem Coated Urea",
                "Healthy paddy foliage — maintain split nitrogen and balanced potash schedule appropriate for tillering/panicle stage.",
                "Follow recommended split nitrogen application alongside adequate K and Zn per Soil Health Card.",
                "Follow State Agricultural Department split dosage chart for Paddy/Rice.",
                "Monitor regularly with Leaf Color Chart (LCC) to avoid excess nitrogen application.",
                "Maintain clean bunds and balanced water management.",
                "IRRI / ICAR Rice Nutrient Management Guidelines",
            ),
            (
                "Maize___Northern_Leaf_Blight",
                "ALL",
                "Muriate of Potash (MOP)",
                "Balanced potassium improves stalk and foliar integrity; avoid heavy nitrogen surges during active foliar blight.",
                "Maintain potassium adequacy if soil K is low; treat active fungal lesions through agronomic/KVK plant protection guidance.",
                "Calibrate MOP to Soil Health Card; avoid extra Urea top-dressings on infected plants.",
                "Incorporate infected crop residue after harvest, rotate with legumes, and select tolerant hybrids next season.",
                "Follow standard protective equipment rules during field operations.",
                "ICAR-IIMR Maize Production & Disease Management Guide",
            ),
            (
                "Maize___healthy",
                "ALL",
                "NPK 19-19-19 (Water Soluble)",
                "Healthy maize foliage — sustain balanced macro- and micronutrient supply matched to vegetative or flowering stage.",
                "Apply stage-appropriate NPK split per Soil Health Card.",
                "Follow State Agricultural University Maize package of practices.",
                "Inspect lower leaves weekly for Gray Leaf Spot, Rust, or Northern Leaf Blight.",
                "Ensure timely irrigation at tasseling and grain-filling stages.",
                "ICAR-IIMR Maize Agronomy Advisory",
            ),
            (
                "Banana___Sigatoka",
                "ALL",
                "Sulphate of Potash (SOP)",
                "Banana requires high potassium for leaf canopy vigor; adequate K slows foliar necrosis recovery, though fungal control requires sanitation/fungicide.",
                "Apply potash nutrition to support healthy emerging leaves while removing severely necrotic older leaves.",
                "Apply SOP/MOP per Banana Soil Health Card schedule; no fertilizer cures fungal spores directly.",
                "De-leaf heavily infected leaf sections, ensure field drainage, maintain wider spacing, and consult KVK for Sigatoka spray schedule.",
                "Dispose of pruned infected banana leaves away from healthy suckers to lower inoculum load.",
                "ICAR-NRCB (National Research Centre for Banana) Sigatoka Advisory",
            ),
            (
                "Banana___healthy",
                "ALL",
                "NPK 13-0-45 (Potassium Nitrate)",
                "Healthy banana crop — support vigorous canopy and bunch formation with potassium-focused nutrition.",
                "Deliver stage-matched fertigation/soil splits as per Soil Health Card.",
                "Follow ICAR-NRCB / State Horticulture Department banana nutrient calendar.",
                "Continue preventive de-suckering and monthly monitoring for Sigatoka specks.",
                "Maintain proper drainage channels to avoid root suffocation.",
                "ICAR-NRCB Banana Nutrient Management Manual",
            ),
        ]

        for class_key, sev, fert_name, rationale, app_guide, qty_note, dm_advice, safety, source in rec_seed:
            d_info = disease_map.get(class_key)
            f_id = fert_map.get(fert_name)
            if d_info and f_id:
                d_id, c_id = d_info
                conn.execute(
                    """
                    INSERT INTO recommendations (
                        crop_id, disease_id, severity_category, fertilizer_id,
                        nutrient_rationale, application_guidance, recommended_quantity_note,
                        disease_management_advice, safety_precautions, source_reference
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (c_id, d_id, sev, f_id, rationale, app_guide, qty_note, dm_advice, safety, source),
                )

    # 6. Seed default shop inventory if shop exists and inventory is empty
    shop_row = conn.execute("SELECT id FROM shop_owners ORDER BY id ASC LIMIT 1").fetchone()
    if shop_row:
        inv_count = conn.execute("SELECT COUNT(*) FROM inventory").fetchone()[0]
        if inv_count == 0:
            fertilizers = conn.execute("SELECT id, unit_price FROM fertilizers").fetchall()
            stock_defaults = [180.0, 95.0, 60.0, 50.0, 420.0, 250.0, 300.0, 75.0, 45.0, 500.0]
            for idx, fert in enumerate(fertilizers):
                qty = stock_defaults[idx % len(stock_defaults)]
                conn.execute(
                    """
                    INSERT INTO inventory (
                        shop_owner_id, fertilizer_id, stock_quantity, reorder_level,
                        selling_price, batch_number, expiry_date
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        shop_row["id"],
                        fert["id"],
                        qty,
                        20.0,
                        round(float(fert["unit_price"]) * 1.08, 2),
                        f"BATCH-2026-{idx + 101}",
                        "2027-12-31",
                    ),
                )

    _sync_farmer_primary_crops(conn)
    _seed_scraped_fertilizers(conn)
    conn.execute(
        "UPDATE users SET phone = '7013639099' WHERE username = 'shop_owner' AND phone = '9876543210'"
    )


_INITIALIZED_POSTGRES_TARGETS = set()


def init_db(db_path=None):
    """Initialize SQLite or PostgreSQL schema and seed default records idempotently."""
    target_path = db_path if db_path is not None else Config.DATABASE_PATH
    if is_postgres_target(target_path):
        if target_path in _INITIALIZED_POSTGRES_TARGETS:
            return target_path
        with db_session(target_path) as conn:
            conn.execute("SELECT pg_advisory_xact_lock(982451)")
            conn.executescript(PG_SCHEMA_SQL)
            _migrate_schema_columns(conn, is_pg=True)
            _seed_initial_data(conn)
        _INITIALIZED_POSTGRES_TARGETS.add(target_path)
        return target_path

    with db_session(target_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _migrate_schema_columns(conn, is_pg=False)
        _seed_initial_data(conn)
    return target_path
