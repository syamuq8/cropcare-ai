# AI-Based Plant Disease Detection, Severity Analysis and Fertilizer Recommendation System

An end-to-end full-stack agricultural decision support web application designed for **fertilizer shops**, **agricultural administrators**, and **farmers** using Python, Flask, SQLite, OpenCV, TensorFlow/Keras (MobileNetV2), Bootstrap 5, Chart.js, and ReportLab.

---

## Key Capabilities

1. **Role-Based Authentication & Access Control**
   - Supports **Administrator**, **Fertilizer Shop Owner**, and **Farmer** roles with secure Werkzeug password hashing and session management.
2. **Farmer Management**
   - Registers and tracks farmer profiles (name, mobile, village, district, state, crop, land area, soil type, crop growth stage, and optional Soil Health Card N/P/K/pH values) in SQLite.
3. **Interactive Leaf Image Upload & Validation**
   - Drag-and-drop upload, file browser, mobile camera capture (`capture="environment"`), live preview, and strict JPG/JPEG/PNG format and resolution validation.
4. **OpenCV Image Preprocessing Pipeline**
   - Standardized resizing, Gaussian + edge-preserving Bilateral denoising, LAB-space CLAHE contrast enhancement, RGB & Grayscale conversion, background profiling, and `[0, 1]` normalization.
5. **AI Disease Classification (MobileNetV2 Transfer Learning)**
   - Genuine TensorFlow/Keras `MobileNetV2` classifier with data augmentation, two-phase training & fine-tuning, confusion matrix plotting, accuracy/loss plots, and precision/recall/F1 evaluation across **Tomato**, **Paddy/Rice**, **Maize**, and **Banana**.
   - **Strict Integrity Policy**: Never produces fake predictions or synthetic confidence scores. When trained weights (`models/plant_disease_mobilenetv2.keras`) are absent, the UI and database clearly report `Untrained` while running deterministic OpenCV severity analysis.
6. **Deterministic OpenCV Leaf & Lesion Severity Analysis (R1–R4)**
   - Segments total leaf area and symptomatic diseased lesions using HSV/LAB/vegetation cues + contour hole filling and computes:
     $$\text{Disease Severity (\%)} = \frac{\text{Infected Leaf Area}}{\text{Total Leaf Area}} \times 100$$
   - Classifies severity strictly into:
     - **R1 (0–25%)**: Low Severity
     - **R2 (>25–50%)**: Moderate Severity
     - **R3 (>50–75%)**: High Severity
     - **R4 (>75%)**: Critical Severity (triggers critical advisory & KVK expert consultation recommendation)
7. **Agronomically Verified Rule-Based Recommendation Engine**
   - Explicitly separates **Disease Management** from **Nutrient/Fertilizer Support**.
   - Recommends fertilizers only when agronomically justified (e.g., withholding Urea/Nitrogen during Rice Blast, Late Blight, or Bacterial Leaf Blight; recommending Potassium/Zinc where supported; never fabricating pesticide dosages).
   - Matches recommendations against live shop fertilizer inventory and selling prices.
8. **Fertilizer Shop Inventory & Customer Billing**
   - Add, edit, delete, and search fertilizers, update stock & prices, generate itemized GST customer bills with atomic stock deduction, and review purchase history.
9. **Downloadable PDF Reports & Analysis History**
   - Generates multi-section ReportLab PDF reports with farmer details, visual preprocessing/segmentation grids, severity metrics, recommendations, and timestamps; supports browser printing and searchable/filterable analysis history.

---

## Default Login Credentials

The SQLite database automatically seeds the following demonstration accounts on first run:

| Role | Username | Email | Password |
| :--- | :--- | :--- | :--- |
| **Administrator** | `admin` | `admin@agriai.local` | `Admin@123` |
| **Fertilizer Shop Owner** | `shop_owner` | `shop@agriai.local` | `Shop@123` |
| **Farmer** | `farmer_ramesh` | `farmer@agriai.local` | `Farmer@123` |

---

## Windows 11 Setup & Execution Instructions

Open **PowerShell** or **VS Code Terminal** inside `plant_disease_project/`:

```powershell
# 1. Create virtual environment
python -m venv venv

# 2. Activate virtual environment
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run automated verification tests (optional)
pytest tests/test_app.py -v

# 5. Start the Flask web application
python app.py
```

Open your browser and navigate to: **http://127.0.0.1:5000**

---

## Dataset Setup & MobileNetV2 Model Training

To activate automated CNN disease classification:

1. **Obtain Public Crop Leaf Datasets**:
   - **Tomato & Maize**: [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)
   - **Paddy/Rice**: Mendeley / Kaggle Rice Leaf Disease Dataset (`Rice___Bacterial_blight`, `Rice___Blast`, `Rice___Brown_spot`, `Rice___Tungro`, `Rice___healthy`)
   - **Banana**: Mendeley BananaLSD (`Banana___Cordana`, `Banana___Pestalotiopsis`, `Banana___Sigatoka`, `Banana___healthy`)

2. **Organize Splits (or use the built-in splitter)**:
   Place unsplit class folders under a raw folder (e.g., `raw_dataset/`) and split automatically (70% train / 15% validation / 15% test):
   ```powershell
   python -m disease_detection.dataset_setup --split path\to\raw_dataset
   python -m disease_detection.dataset_setup --inspect
   ```

3. **Train & Evaluate MobileNetV2**:
   ```powershell
   python -m disease_detection.train_model --epochs 15 --fine-tune-epochs 5 --batch-size 32
   ```
   This saves:
   - `models/plant_disease_mobilenetv2.keras`
   - `models/class_names.json`
   - `models/model_metadata.json` (real test accuracy, precision, recall, F1-score)
   - `models/training_accuracy_loss.png`
   - `models/confusion_matrix.png`

---

## Project Structure

```
plant_disease_project/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── database/
│   ├── db.py
│   └── models.py
├── disease_detection/
│   ├── dataset_setup.py
│   ├── preprocessing.py
│   ├── train_model.py
│   └── predict.py
├── severity_detection/
│   ├── segmentation.py
│   └── severity.py
├── fertilizer_recommendation/
│   └── recommendation.py
├── reports/
│   └── pdf_generator.py
├── templates/
│   ├── base.html
│   ├── login.html
│   ├── register.html
│   ├── admin_dashboard.html
│   ├── shop_dashboard.html
│   ├── farmer_dashboard.html
│   ├── farmer_management.html
│   ├── upload.html
│   ├── results.html
│   ├── fertilizer.html
│   └── history.html
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── images/
├── datasets/
│   ├── train/
│   ├── validation/
│   └── test/
├── models/
│   └── class_names.json
├── uploads/
├── generated_reports/
└── tests/
    └── test_app.py
```

---

## Database Schema (11 SQLite Tables)

`users`, `shop_owners`, `farmers`, `crops`, `diseases`, `fertilizers`, `recommendations`, `disease_analysis`, `inventory`, `sales`, `transactions` — configured with `PRAGMA foreign_keys = ON` and validated repository helpers in `database/models.py`.

---

## Vercel Deployment Configuration

This repository includes production Vercel serverless configuration:
- `.python-version` (`3.12`)
- `pyproject.toml` (`[tool.vercel] entrypoint = "app:app"`, `opencv-python-headless` for Linux serverless compatibility)
- `vercel.json` (Fluid Compute enabled, `maxDuration: 300`)
- `.vercelignore` (excludes local `venv/`, datasets, `.db`, and runtime uploads)

### Notes for Vercel Serverless Execution
- **Permanent Database (Neon Postgres)**: When `DATABASE_URL` or `POSTGRES_URL` is configured (auto-provisioned via Neon Postgres `cropcare-db` on Vercel), all 11 relational tables, users, farmers, analyses, shop inventory, sales, and transactions persist permanently in PostgreSQL. Locally (without `DATABASE_URL`), the application continues using SQLite at `database/plant_disease.db`.
- **Permanent Media & PDF Storage (Vercel Blob)**: When `BLOB_READ_WRITE_TOKEN` is configured (auto-provisioned via Vercel Blob `cropcare-media`), uploaded leaf images, OpenCV segmented/highlighted visuals, and generated PDF reports are persisted in Vercel Blob instead of ephemeral `/tmp`.
- **GitHub Repository**: https://github.com/syamuq8/cropcare-ai
- **Live Production URL**: https://cropcare-ai-syam-a366.vercel.app (auto-deploys from `main`)

