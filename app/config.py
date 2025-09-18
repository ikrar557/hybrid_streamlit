"""
Configuration file for the Sales Prediction App
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
ROOT_DIR = BASE_DIR.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
UTILS_DIR = BASE_DIR / "utils"

# Model files
MODEL_FILE = MODELS_DIR / "hybrid_rf_svm_model.pkl"
PERFORMANCE_FILE = MODELS_DIR / "model_performance.pkl"
ENCODERS_FILE = MODELS_DIR / "encoders.pkl"
SCALERS_FILE = MODELS_DIR / "scalers.pkl"

# Data files
ORIGINAL_DATA_FILE = ROOT_DIR / "REKAP_KAS_JAN_DES_Preprocessed.csv"
SAMPLE_DATA_FILE = DATA_DIR / "sample_data.csv"

# App configuration
APP_CONFIG = {
    "page_title": "Sistem Prediksi Penjualan",
    "page_icon": "📊",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# Model configuration
MODEL_CONFIG = {
    "feature_columns": ['BULAN', 'HARI', 'NAMA BARANG', 'NAMA CUSTOMER', 'SALES', 'HARGA'],
    "target_column": 'JML',
    "categorical_columns": ['NAMA BARANG', 'NAMA CUSTOMER'],
    "numerical_columns": ['BULAN', 'HARI', 'SALES', 'HARGA']
}

# UI Labels in Bahasa Indonesia
UI_LABELS = {
    "months": {
        1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
        5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus", 
        9: "September", 10: "Oktober", 11: "November", 12: "Desember"
    },
    "days": {
        1: "Senin", 2: "Selasa", 3: "Rabu", 4: "Kamis",
        5: "Jumat", 6: "Sabtu", 7: "Minggu"
    },
    "sales_names": {
        1: "Sales A", 2: "Sales B", 3: "Sales C", 
        4: "Sales D", 5: "Sales E"
    }
}

# Create directories if they don't exist
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)