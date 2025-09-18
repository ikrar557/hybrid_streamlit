"""
Main Streamlit application for Hybrid RF + SVM Sales Prediction
"""

import streamlit as st
import sys
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add current directory to Python path
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

# Import configuration and utilities
import config
from utils.model_handler import ModelHandler
from utils.data_handler import DataHandler
from utils.ui_helpers import create_sidebar_navigation

# Import page modules
from pages.single_prediction import show_single_prediction_page
from pages.batch_prediction import show_batch_prediction_page
from pages.trend_analysis import show_trend_analysis_page
from pages.about_model import show_about_model_page

APP_CONFIG = config.APP_CONFIG

def initialize_app():
    """Initialize Streamlit app configuration"""
    st.set_page_config(**APP_CONFIG)
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    
    .metric-container {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #007bff;
    }
    
    .success-box {
        background: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

def display_header():
    """Display application header"""
    st.markdown("""
    <div class="main-header">
        <h1>🛒 Sistem Prediksi Penjualan Hybrid RF + SVM</h1>
        <p>Prediksi penjualan akurat menggunakan kombinasi Random Forest dan Support Vector Machine</p>
    </div>
    """, unsafe_allow_html=True)

def initialize_handlers():
    """Initialize model and data handlers"""
    
    # Initialize handlers with error handling
    try:
        model_handler = ModelHandler()
        data_handler = DataHandler()
        
        return model_handler, data_handler
        
    except Exception as e:
        st.error(f"❌ Error initializing application: {str(e)}")
        st.info("""
        💡 **Troubleshooting:**
        1. Pastikan model telah dilatih dengan menjalankan `train_model.py`
        2. Periksa keberadaan file `hybrid_rf_svm_model.pkl`
        3. Pastikan data `REKAP_KAS_JAN_DES_Preprocessed.csv` tersedia
        """)
        st.stop()

def main():
    """Main application function"""
    
    # Initialize app
    initialize_app()
    
    # Display header
    display_header()
    
    # Initialize handlers
    model_handler, data_handler = initialize_handlers()
    
    # Create navigation
    selected_page = create_sidebar_navigation()
    
    # Display app info in sidebar
    display_sidebar_info(model_handler)
    
    # Route to appropriate page
    if selected_page == "single_prediction":
        show_single_prediction_page(model_handler, data_handler)
    elif selected_page == "batch_prediction":
        show_batch_prediction_page(model_handler, data_handler)
    elif selected_page == "trend_analysis":
        show_trend_analysis_page(model_handler, data_handler)
    elif selected_page == "about_model":
        show_about_model_page(model_handler, data_handler)

def display_sidebar_info(model_handler):
    """Display application info in sidebar"""
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Status Aplikasi")
    
    # Model status
    if model_handler.is_model_ready():
        st.sidebar.success("✅ Model siap digunakan")
        
        # Performance metrics if available
        performance = model_handler.get_performance_metrics()
        if performance:
            # Handle both old and new performance structure
            if isinstance(performance, dict):
                if 'hybrid' in performance:
                    # New structure
                    r2_score = performance['hybrid'].get('r2', 0)
                elif 'r2' in performance:
                    # Old structure
                    r2_score = performance['r2']
                else:
                    r2_score = 0
                
                st.sidebar.metric("R² Score", f"{r2_score:.3f}")
    else:
        st.sidebar.error("❌ Model tidak siap")
    
    # Quick stats
    st.sidebar.markdown("### 🔧 Info Teknis")
    st.sidebar.info("""
    **Model**: Hybrid RF + SVM
    
    **Fitur**: 6 input features
    
    **Output**: Prediksi penjualan
    
    **Update**: Real-time prediction
    """)
    
    # Help section
    st.sidebar.markdown("### 💡 Bantuan")
    with st.sidebar.expander("📖 Cara Penggunaan"):
        st.markdown("""
        1. **Prediksi Tunggal**: Input manual untuk satu produk
        2. **Prediksi Batch**: Upload CSV untuk multiple prediksi
        3. **Analisis Tren**: Simulasi berbagai skenario bisnis
        4. **Tentang Model**: Informasi detail model dan performa
        """)
    
    with st.sidebar.expander("🚨 Troubleshooting"):
        st.markdown("""
        **Jika terjadi error:**
        - Pastikan format input sesuai template
        - Periksa koneksi dan refresh halaman
        - Hubungi admin jika masalah berlanjut
        """)

if __name__ == "__main__":
    main()