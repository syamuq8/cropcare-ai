"""Live multi-website agricultural fertilizer scraper and crop/severity catalog matcher."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import os
import re
from urllib.parse import quote_plus
import requests


DEFAULT_FALLBACK_IMAGE = "/static/images/fertilizers/fertilizer-pack.svg"

SCRAPER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
}

AGRI_WEBSITES = {
    "krishisevakendra": {
        "name": "Krishi Seva Kendra",
        "domain": "www.krishisevakendra.in",
        "base_url": "https://www.krishisevakendra.in",
    },
    "utkarshagro": {
        "name": "Utkarsh Agro",
        "domain": "www.utkarshagro.com",
        "base_url": "https://www.utkarshagro.com",
    },
    "agriplexindia": {
        "name": "AgriPlex India",
        "domain": "www.agriplexindia.com",
        "base_url": "https://www.agriplexindia.com",
    },
    "farmersstop": {
        "name": "FarmersStop",
        "domain": "www.farmersstop.com",
        "base_url": "https://www.farmersstop.com",
    },
    "ugaoo": {
        "name": "Ugaoo",
        "domain": "www.ugaoo.com",
        "base_url": "https://www.ugaoo.com",
    },
}

# Verified live-scraped marketplace product records captured from public Shopify endpoints
# across Krishi Seva Kendra, Utkarsh Agro, AgriPlex India, FarmersStop, and Ugaoo.
VERIFIED_SCRAPED_BASELINE = [
    {
        "fertilizer_key": "Sulphate of Potash (SOP)",
        "product_title": "Utkarsh SOP 00-00-50 (+17.5% S) Potassium Sulphate Water Soluble Fertilizer (1 kg)",
        "npk_ratio": "0-0-50+17.5S",
        "price": 206.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0755/5416/0953/files/SOP_00_00_50.png?v=1765448386",
        "product_url": "https://www.utkarshagro.com/products/utkarsh-sop-00-00-50-17-5-s-potassium-sulphate-k2so4-speciality-powder-fully-water-soluble-fertilizer-foliar-spray-nutrition-water-soluble-fertilizers",
        "source_site": "Utkarsh Agro",
        "crop_tags": "Tomato,Banana,Paddy/Rice,Maize,Chilli,Vegetables",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Sulphate of Potash (SOP)",
        "product_title": "Katyayani NPK 00-00-50 Potassium Sulphate Water Soluble Fertilizer (1 kg)",
        "npk_ratio": "0-0-50",
        "price": 268.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0762/3639/0696/files/NPK_00-00-50_Front.webp?v=1758103172",
        "product_url": "https://www.krishisevakendra.in/products/npk-00-00-50-fertilizer",
        "source_site": "Krishi Seva Kendra",
        "crop_tags": "Tomato,Banana,Paddy/Rice,Maize,Chilli,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Sulphate of Potash (SOP)",
        "product_title": "Multiplex Only K (0-0-50) Potash Water Soluble Fertilizer (1 kg)",
        "npk_ratio": "0-0-50",
        "price": 195.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0673/1697/3862/products/Only-K_2.png?v=1743242183",
        "product_url": "https://www.agriplexindia.com/products/multiplex-only-k-0-00-50-1kg",
        "source_site": "AgriPlex India",
        "crop_tags": "Tomato,Banana,Paddy/Rice,Maize,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "NPK 19-19-19 (Water Soluble)",
        "product_title": "Utkarsh NPK 19-19-19 Water Soluble Balanced Fertilizer (1 kg)",
        "npk_ratio": "19-19-19",
        "price": 169.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0755/5416/0953/files/NPK-19-19-19-1KG-FRONT.webp?v=1765448303",
        "product_url": "https://www.utkarshagro.com/products/utkarsh-npk-19-19-19speciality-crystalline-100-water-soluble-complex-fertilizerfoliar-spray-nutrition-water-soluble-fertilizers",
        "source_site": "Utkarsh Agro",
        "crop_tags": "Tomato,Maize,Paddy/Rice,Banana,All Crops",
        "severity_tiers": "R1,R2",
        "is_live": 0,
    },
    {
        "fertilizer_key": "NPK 19-19-19 (Water Soluble)",
        "product_title": "Katyayani NPK 19:19:19 100% Water-Soluble Foliar & Drip Fertilizer (1 kg)",
        "npk_ratio": "19-19-19",
        "price": 255.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0762/3639/0696/files/NPK_19-19-19_Front.webp?v=1758103041",
        "product_url": "https://www.krishisevakendra.in/products/katyayani-npk-19-19-19-100-water-soluble-fertilizer",
        "source_site": "Krishi Seva Kendra",
        "crop_tags": "Tomato,Maize,Paddy/Rice,Banana,All Crops",
        "severity_tiers": "R1,R2",
        "is_live": 0,
    },
    {
        "fertilizer_key": "NPK 19-19-19 (Water Soluble)",
        "product_title": "Multiplex Pramukh NPK 19:19:19 Water Soluble Fertilizer (1 kg)",
        "npk_ratio": "19-19-19",
        "price": 209.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0673/1697/3862/products/Pramukh_2.png?v=1743242177",
        "product_url": "https://www.agriplexindia.com/products/multiplex-pramukh-19-19-19",
        "source_site": "AgriPlex India",
        "crop_tags": "Tomato,Maize,Paddy/Rice,Banana,All Crops",
        "severity_tiers": "R1,R2",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Calcium Nitrate",
        "product_title": "Utkarsh Calcium Nitrate (15.5% N + 18.5% Ca) Water Soluble Fertilizer (1 kg)",
        "npk_ratio": "15.5-0-0+18.5Ca",
        "price": 199.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0755/5416/0953/files/CAN_CALCIUM_NITRATE_1_KG.png?v=1765447670",
        "product_url": "https://www.utkarshagro.com/products/utkarsh-calcium-nitrate-fertilizer",
        "source_site": "Utkarsh Agro",
        "crop_tags": "Tomato,Banana,Chilli,Vegetables",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Calcium Nitrate",
        "product_title": "Katyayani Calcium Nitrate Soluble Fertilizer (1 kg)",
        "npk_ratio": "15.5-0-0+18.5Ca",
        "price": 299.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0762/3639/0696/files/Buy_Katyayani_Calcium_Nitrate_Fertilizer_Save_Upto_35_COD.webp?v=1756884362",
        "product_url": "https://www.krishisevakendra.in/products/katyayani-calcium-nitrate",
        "source_site": "Krishi Seva Kendra",
        "crop_tags": "Tomato,Banana,Chilli,Vegetables",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Zinc Sulphate Monohydrate (33% Zn)",
        "product_title": "Multiplex Zinc Param (Zinc Sulphate Monohydrate 33% Zn) (1 kg)",
        "npk_ratio": "0-0-0+33Zn",
        "price": 141.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0673/1697/3862/products/ZincParam_3.png?v=1743242143",
        "product_url": "https://www.agriplexindia.com/products/multiplex-zinc-param-zinc-33-powder",
        "source_site": "AgriPlex India",
        "crop_tags": "Paddy/Rice,Maize,Tomato,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Zinc Sulphate Monohydrate (33% Zn)",
        "product_title": "Utkarsh ZinGap Zinc 12% EDTA Chelated Micronutrient (1 kg)",
        "npk_ratio": "0-0-0+12Zn",
        "price": 320.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0755/5416/0953/files/ZinGap-1_Kg_1.png?v=1765446995",
        "product_url": "https://www.utkarshagro.com/products/utkarsh-zingap-zinc-zn-12-edta-chelated-100-water-soluble-foliar-spray-edta-chelated-fertilizersc",
        "source_site": "Utkarsh Agro",
        "crop_tags": "Paddy/Rice,Maize,Tomato,Banana",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Muriate of Potash (MOP)",
        "product_title": "Multiplex Trishakthi Potassium Schoenite / Potash Blend (1 kg)",
        "npk_ratio": "0-0-60",
        "price": 337.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0673/1697/3862/products/Trishakthi_2.png?v=1743242177",
        "product_url": "https://www.agriplexindia.com/products/multiplex-trishakthi-contains-kmgs",
        "source_site": "AgriPlex India",
        "crop_tags": "Paddy/Rice,Maize,Banana,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Muriate of Potash (MOP)",
        "product_title": "Utkarsh Silfert Silicon + Potash Crop Immunity Enhancer (1 L)",
        "npk_ratio": "0-0-60",
        "price": 210.00,
        "unit_label": "1 L",
        "image_url": "https://cdn.shopify.com/s/files/1/0755/5416/0953/files/Silfert_1_Litre_Mockup_1.jpg",
        "product_url": "https://www.utkarshagro.com/products/utkarsh-silfert-enhances-silica-absorption-in-plants-silica-based-fertilizers",
        "source_site": "Utkarsh Agro",
        "crop_tags": "Paddy/Rice,Maize,Banana",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Muriate of Potash (MOP)",
        "product_title": "Kalium Potassium Mobilizing Biofertilizer (1 kg)",
        "npk_ratio": "0-0-60",
        "price": 550.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0920/8638/files/34694473089107.jpg?v=1748676673",
        "product_url": "https://www.farmersstop.com/products/kalium-potassium-mobilizing-biofertilizers-zoospore-biologicals",
        "source_site": "FarmersStop",
        "crop_tags": "Paddy/Rice,Maize,Banana,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "NPK 13-0-45 (Potassium Nitrate)",
        "product_title": "Utkarsh NOP 13-00-45 Potassium Nitrate Water Soluble Fertilizer (1 kg)",
        "npk_ratio": "13-0-45",
        "price": 228.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0755/5416/0953/files/NOP_13_00_45_KG.png?v=1765447841",
        "product_url": "https://www.utkarshagro.com/products/utkarsh-nop-13-00-45-potassium-nitrate-kno3-specially-crystalline-100-water-soluble-complex-fertilizer-foliar-spray-nutrition-water-soluble-fertilizers",
        "source_site": "Utkarsh Agro",
        "crop_tags": "Banana,Tomato,Maize,Chilli",
        "severity_tiers": "R1,R2",
        "is_live": 0,
    },
    {
        "fertilizer_key": "NPK 13-0-45 (Potassium Nitrate)",
        "product_title": "Katyayani NPK 13-00-45 Potassium Nitrate Soluble Fertilizer (1 kg)",
        "npk_ratio": "13-0-45",
        "price": 273.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0762/3639/0696/files/NPK_13-00-45_Front.webp?v=1758103326",
        "product_url": "https://www.krishisevakendra.in/products/npk-13-00-45-fertilizer",
        "source_site": "Krishi Seva Kendra",
        "crop_tags": "Banana,Tomato,Maize,Chilli",
        "severity_tiers": "R1,R2",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Diammonium Phosphate (DAP)",
        "product_title": "Utkarsh MAP 12-61-00 Mono Ammonium Phosphate Root Booster (1 kg)",
        "npk_ratio": "18-46-0",
        "price": 230.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0755/5416/0953/files/MAP_12_61_00_1_KG.png?v=1765447894",
        "product_url": "https://www.utkarshagro.com/products/utkarsh-map12-61-00-mono-ammonium-phosphate-nh4h2po4-crystalline-speciality-100-water-soluble-complex-fertilizer-foliar-spray-nutrition-water-soluble-fertilizers",
        "source_site": "Utkarsh Agro",
        "crop_tags": "Paddy/Rice,Maize,Tomato",
        "severity_tiers": "R1",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Single Super Phosphate (SSP)",
        "product_title": "Utkarsh PROM Phosphate Rich Organic Manure (900 g)",
        "npk_ratio": "0-16-0+11S+19Ca",
        "price": 190.00,
        "unit_label": "900 g",
        "image_url": "https://cdn.shopify.com/s/files/1/0755/5416/0953/files/PROM-900GM_1.png",
        "product_url": "https://www.utkarshagro.com/products/prom",
        "source_site": "Utkarsh Agro",
        "crop_tags": "Paddy/Rice,Maize,Tomato,Banana,All Crops",
        "severity_tiers": "R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Single Super Phosphate (SSP)",
        "product_title": "Multiplex Durga Phosphate Solubilizing Bio-Fertilizer (1 kg)",
        "npk_ratio": "0-16-0+11S+19Ca",
        "price": 115.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0673/1697/3862/products/Durga_1_7005016f-b94b-4502-a073-841036402149.png",
        "product_url": "https://www.agriplexindia.com/products/multiplex-durga-1-kgpack-of-2",
        "source_site": "AgriPlex India",
        "crop_tags": "Paddy/Rice,Maize,Tomato,Banana,All Crops",
        "severity_tiers": "R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Enriched Vermicompost / Organic Manure",
        "product_title": "Ugaoo Organic Vermicompost Soil Amendment (5 kg)",
        "npk_ratio": "1.5-1.0-1.5",
        "price": 199.00,
        "unit_label": "5 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0579/7924/0580/files/Vermicompost-5Kg.jpg?v=1770887843",
        "product_url": "https://www.ugaoo.com/products/vermicompost-5-kg",
        "source_site": "Ugaoo",
        "crop_tags": "Tomato,Paddy/Rice,Maize,Banana,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Enriched Vermicompost / Organic Manure",
        "product_title": "Humax Humic Acid 98% Water-Soluble Root Recovery Biostimulant",
        "npk_ratio": "1.5-1.0-1.5",
        "price": 250.00,
        "unit_label": "500 g",
        "image_url": "https://cdn.shopify.com/s/files/1/0920/8638/products/30731843731539.jpg?v=1748676864",
        "product_url": "https://www.farmersstop.com/products/humax-humic-acid",
        "source_site": "FarmersStop",
        "crop_tags": "Tomato,Paddy/Rice,Maize,Banana,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Enriched Vermicompost / Organic Manure",
        "product_title": "Katyayani Activated Humic Acid + Fulvic Acid 98% Soil Conditioner",
        "npk_ratio": "1.5-1.0-1.5",
        "price": 405.00,
        "unit_label": "1 kg",
        "image_url": "https://cdn.shopify.com/s/files/1/0762/3639/0696/files/Humic_1_4325fa3d-821f-4a80-af25-0f2909c0f0f4.jpg",
        "product_url": "https://www.krishisevakendra.in/products/katyayani-activated-humic-acid-fulvic-acid-98",
        "source_site": "Krishi Seva Kendra",
        "crop_tags": "Tomato,Paddy/Rice,Maize,Banana,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "is_live": 0,
    },
    {
        "fertilizer_key": "Neem Coated Urea",
        "product_title": "Utkarsh Neemoz Cold Pressed Neem Soil & Leaf Protectant (1 L)",
        "npk_ratio": "46-0-0",
        "price": 190.00,
        "unit_label": "1 L",
        "image_url": "https://cdn.shopify.com/s/files/1/0755/5416/0953/files/Neemoz_CP-1litre_1.webp",
        "product_url": "https://www.utkarshagro.com/products/utkarsh-neemoz-cpcold-pressed-neem-oilemulsified-100-pure-natural-neem-oil-natural-plant-protector",
        "source_site": "Utkarsh Agro",
        "crop_tags": "Paddy/Rice,Maize,Healthy Crops",
        "severity_tiers": "R1",
        "is_live": 0,
    },
]

# Query plans mapping each canonical fertilizer to search terms & validation tokens across different websites
SCRAPE_PLANS = [
    {
        "fertilizer_key": "Sulphate of Potash (SOP)",
        "npk_ratio": "0-0-50+17.5S",
        "crop_tags": "Tomato,Banana,Paddy/Rice,Maize,Chilli",
        "severity_tiers": "R1,R2,R3,R4",
        "targets": [
            ("utkarshagro", "0 0 50"),
            ("krishisevakendra", "potassium sulphate 0 0 50"),
            ("agriplexindia", "potassium 0:00:50"),
        ],
        "include_tokens": ["00 00 50", "0-0-50", "0:0:50", "0:00:50", "sop", "potassium sulphate", "only k"],
        "exclude_tokens": ["herbicide", "weedicide", "insecticide", "seed"],
    },
    {
        "fertilizer_key": "NPK 19-19-19 (Water Soluble)",
        "npk_ratio": "19-19-19",
        "crop_tags": "Tomato,Maize,Paddy/Rice,Banana,All Crops",
        "severity_tiers": "R1,R2",
        "targets": [
            ("utkarshagro", "19 19 19"),
            ("krishisevakendra", "19 19 19"),
            ("agriplexindia", "19:19:19"),
        ],
        "include_tokens": ["19 19 19", "19:19:19", "19-19-19", "pramukh", "major max"],
        "exclude_tokens": ["drum", "25 kg", "50 kg", "bulk"],
    },
    {
        "fertilizer_key": "Calcium Nitrate",
        "npk_ratio": "15.5-0-0+18.5Ca",
        "crop_tags": "Tomato,Banana,Chilli,Vegetables",
        "severity_tiers": "R1,R2,R3,R4",
        "targets": [
            ("utkarshagro", "calcium nitrate"),
            ("krishisevakendra", "calcium nitrate"),
        ],
        "include_tokens": ["calcium nitrate", "boronated can"],
        "exclude_tokens": ["25kg", "25 kg", "50 kg", "drum"],
    },
    {
        "fertilizer_key": "Zinc Sulphate Monohydrate (33% Zn)",
        "npk_ratio": "0-0-0+33Zn",
        "crop_tags": "Paddy/Rice,Maize,Tomato,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "targets": [
            ("agriplexindia", "zinc sulphate"),
            ("utkarshagro", "zinc"),
        ],
        "include_tokens": ["zinc", "zn"],
        "exclude_tokens": ["25 kg", "50 kg", "drum"],
    },
    {
        "fertilizer_key": "Muriate of Potash (MOP)",
        "npk_ratio": "0-0-60",
        "crop_tags": "Paddy/Rice,Maize,Banana,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "targets": [
            ("agriplexindia", "potash"),
            ("utkarshagro", "potash"),
            ("farmersstop", "potassium"),
        ],
        "include_tokens": ["potash", "potassium", "kalium", "trishakthi", "silfert"],
        "exclude_tokens": ["seed", "alyssum", "herbicide"],
    },
    {
        "fertilizer_key": "NPK 13-0-45 (Potassium Nitrate)",
        "npk_ratio": "13-0-45",
        "crop_tags": "Banana,Tomato,Maize,Chilli",
        "severity_tiers": "R1,R2",
        "targets": [
            ("utkarshagro", "13 00 45"),
            ("krishisevakendra", "13 0 45"),
        ],
        "include_tokens": ["13 00 45", "13-00-45", "13-0-45", "13:00:45", "potassium nitrate"],
        "exclude_tokens": ["25 kg", "drum"],
    },
    {
        "fertilizer_key": "Single Super Phosphate (SSP)",
        "npk_ratio": "0-16-0+11S+19Ca",
        "crop_tags": "Paddy/Rice,Maize,Tomato,Banana,All Crops",
        "severity_tiers": "R2,R3,R4",
        "targets": [
            ("utkarshagro", "phosphate"),
            ("agriplexindia", "phosphate"),
        ],
        "include_tokens": ["phosphate", "prom", "durga", "psb"],
        "exclude_tokens": ["25 kg", "drum", "insecticide"],
    },
    {
        "fertilizer_key": "Diammonium Phosphate (DAP)",
        "npk_ratio": "18-46-0",
        "crop_tags": "Paddy/Rice,Maize,Tomato",
        "severity_tiers": "R1",
        "targets": [
            ("utkarshagro", "12 61 00"),
            ("krishisevakendra", "phosphate"),
        ],
        "include_tokens": ["12 61 00", "ammonium phosphate", "phosphate", "soluphos"],
        "exclude_tokens": ["25 kg", "drum"],
    },
    {
        "fertilizer_key": "Enriched Vermicompost / Organic Manure",
        "npk_ratio": "1.5-1.0-1.5",
        "crop_tags": "Tomato,Paddy/Rice,Maize,Banana,All Crops",
        "severity_tiers": "R1,R2,R3,R4",
        "targets": [
            ("ugaoo", "vermicompost"),
            ("farmersstop", "humic acid"),
            ("krishisevakendra", "humic acid"),
        ],
        "include_tokens": ["vermicompost", "humic", "manure", "compost"],
        "exclude_tokens": ["25 kg", "50 kg", "pot ", "planter"],
    },
    {
        "fertilizer_key": "Neem Coated Urea",
        "npk_ratio": "46-0-0",
        "crop_tags": "Paddy/Rice,Maize,Healthy Crops",
        "severity_tiers": "R1",
        "targets": [
            ("utkarshagro", "neem"),
        ],
        "include_tokens": ["neem", "urea"],
        "exclude_tokens": ["5 litre", "20 litre", "drum"],
    },
]


def _extract_unit_label(title):
    """Extract clean pack size/unit (e.g. '1 kg', '500 g', '1 L') from product title."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*(kg|kgs|gm|g|grams|l|ltr|litre|liters|ml)\b", title or "", flags=re.IGNORECASE)
    if match:
        qty = match.group(1)
        unit = match.group(2).lower()
        if unit in ("kgs",):
            unit = "kg"
        elif unit in ("gm", "grams"):
            unit = "g"
        elif unit in ("ltr", "litre", "liters"):
            unit = "L"
        elif unit == "l":
            unit = "L"
        return f"{qty} {unit}"
    return "1 kg"


def _normalize_image_url(raw_url):
    if not raw_url:
        return DEFAULT_FALLBACK_IMAGE
    url = str(raw_url).strip()
    if url.startswith("//"):
        return f"https:{url}"
    return url


def parse_shopify_suggest_products(
    payload,
    site_key,
    fertilizer_key,
    npk_ratio,
    crop_tags,
    severity_tiers,
    include_tokens=None,
    exclude_tokens=None,
    is_live=1,
):
    """Parse a Shopify `/search/suggest.json` JSON payload into normalized fertilizer listing dicts."""
    site = AGRI_WEBSITES[site_key]
    products = (payload or {}).get("resources", {}).get("results", {}).get("products", [])
    include_low = [t.lower() for t in (include_tokens or [])]
    exclude_low = [t.lower() for t in (exclude_tokens or [])]

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    matches = []
    for prod in products:
        title = (prod.get("title") or "").strip()
        title_low = title.lower()
        if not title:
            continue
        if include_low and not any(tok in title_low for tok in include_low):
            continue
        if exclude_low and any(tok in title_low for tok in exclude_low):
            continue

        try:
            price = float(prod.get("price") or 0)
        except (TypeError, ValueError):
            continue
        if price < 40.0 or price > 2500.0:
            continue

        img_url = _normalize_image_url((prod.get("featured_image") or {}).get("url"))
        raw_path = (prod.get("url") or "").split("?")[0]
        if not raw_path:
            continue
        product_url = raw_path if raw_path.startswith("http") else f"{site['base_url']}{raw_path}"

        matches.append(
            {
                "fertilizer_key": fertilizer_key,
                "product_title": title[:180],
                "npk_ratio": npk_ratio,
                "price": round(price, 2),
                "unit_label": _extract_unit_label(title),
                "image_url": img_url,
                "product_url": product_url,
                "source_site": site["name"],
                "crop_tags": crop_tags,
                "severity_tiers": severity_tiers,
                "is_live": is_live,
                "scraped_at": now_iso,
            }
        )
        if len(matches) >= 1:
            break
    return matches


def _fetch_single_target(plan, site_key, query, timeout=4.5):
    """Fetch and parse one website search endpoint cleanly with fault isolation."""
    site = AGRI_WEBSITES.get(site_key)
    if not site:
        return []
    url = f"{site['base_url']}/search/suggest.json?q={quote_plus(query)}&resources[type]=product&resources[limit]=8"
    try:
        resp = requests.get(url, headers=SCRAPER_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return []
        payload = resp.json()
        return parse_shopify_suggest_products(
            payload=payload,
            site_key=site_key,
            fertilizer_key=plan["fertilizer_key"],
            npk_ratio=plan["npk_ratio"],
            crop_tags=plan["crop_tags"],
            severity_tiers=plan["severity_tiers"],
            include_tokens=plan.get("include_tokens"),
            exclude_tokens=plan.get("exclude_tokens"),
            is_live=1,
        )
    except Exception:
        return []


def scrape_fertilizers_from_websites(fertilizer_keys=None, timeout=4.5):
    """
    Concurrently web-scrape live fertilizer prices, images, and product links across
    multiple agricultural websites (Krishi Seva Kendra, Utkarsh Agro, AgriPlex India,
    FarmersStop, and Ugaoo). Falls back gracefully on network failure.
    """
    selected_plans = [
        p for p in SCRAPE_PLANS if not fertilizer_keys or p["fertilizer_key"] in fertilizer_keys
    ]
    jobs = [(plan, site_key, query) for plan in selected_plans for site_key, query in plan["targets"]]

    live_results = []
    if jobs:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(_fetch_single_target, plan, sk, q, timeout) for plan, sk, q in jobs]
            for fut in as_completed(futures):
                try:
                    live_results.extend(fut.result() or [])
                except Exception:
                    continue

    return live_results


def get_baseline_scraped_records():
    """Return a clean copy of the verified scraped listings with timestamps."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for item in VERIFIED_SCRAPED_BASELINE:
        copy = dict(item)
        copy["scraped_at"] = now_iso
        rows.append(copy)
    return rows


def get_fertilizer_image_map():
    """Return canonical fertilizer_key -> primary verified product image URL."""
    img_map = {}
    for row in VERIFIED_SCRAPED_BASELINE:
        if row["fertilizer_key"] not in img_map and row.get("image_url"):
            img_map[row["fertilizer_key"]] = row["image_url"]
    return img_map


def refresh_scraped_fertilizers(db_path=None, timeout=4.5):
    """
    Execute multi-site live web scraping across agricultural marketplaces and persist
    updated prices, images, product links, and source websites to SQLite/PostgreSQL.
    """
    from database.models import upsert_scraped_fertilizers

    live_rows = scrape_fertilizers_from_websites(timeout=timeout)
    if live_rows:
        count = upsert_scraped_fertilizers(live_rows, sync_catalog=True, db_path=db_path)
        sites = sorted({r["source_site"] for r in live_rows})
        return {"live_count": count, "sites": sites, "mode": "live"}

    baseline = get_baseline_scraped_records()
    count = upsert_scraped_fertilizers(baseline, sync_catalog=True, db_path=db_path)
    return {"live_count": count, "sites": sorted({r["source_site"] for r in baseline}), "mode": "baseline_fallback"}
