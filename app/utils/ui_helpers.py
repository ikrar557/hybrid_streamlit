"""
UI helper functions for Streamlit components
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path
import sys

# Add parent directory to path for imports
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

import config
UI_LABELS = config.UI_LABELS

def create_sidebar_navigation():
    """Create sidebar navigation menu"""
    st.sidebar.title("🧭 Menu Navigasi")
    
    menu_options = [
        "🎯 Prediksi Tunggal",
        "📊 Prediksi Batch (CSV)", 
        "📈 Analisis Tren Penjualan",
        "ℹ️ Tentang Model"
    ]
    
    selected = st.sidebar.selectbox(
        "Pilih Fitur:",
        menu_options,
        index=0
    )
    
    # Remove emoji for internal use
    menu_map = {
        "🎯 Prediksi Tunggal": "single_prediction",
        "📊 Prediksi Batch (CSV)": "batch_prediction", 
        "📈 Analisis Tren Penjualan": "trend_analysis",
        "ℹ️ Tentang Model": "about_model"
    }
    
    return menu_map[selected]

def create_input_form(data_handler):
    """Create enhanced input form for single prediction with real values"""
    st.header("🎯 Prediksi Penjualan Tunggal")
    st.markdown("Masukkan data produk untuk memprediksi jumlah penjualan")
    
    # Input mode selection
    input_mode = st.radio(
        "Pilih mode input:",
        ["🎯 Mode Sederhana (Nilai Real)", "⚙️ Mode Advanced (Nilai Terstandarisasi)"],
        index=0,
        horizontal=True
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Month selection
        month_options = list(UI_LABELS["months"].items())
        month_labels = [f"{num} - {name}" for num, name in month_options]
        selected_month_idx = st.selectbox(
            "📅 Bulan",
            range(len(month_labels)),
            format_func=lambda x: month_labels[x],
            index=5  # Default to June
        )
        bulan = month_options[selected_month_idx][0]
        
        # Day selection
        day_options = list(UI_LABELS["days"].items())
        day_labels = [f"{num} - {name}" for num, name in day_options]
        selected_day_idx = st.selectbox(
            "📆 Hari dalam Minggu",
            range(len(day_labels)),
            format_func=lambda x: day_labels[x],
            index=2  # Default to Wednesday
        )
        hari = day_options[selected_day_idx][0]
        
        # Product selection
        product_options = list(data_handler.unique_products.items())
        if product_options:
            selected_product = st.selectbox(
                "🛍️ Nama Produk",
                product_options,
                format_func=lambda x: x[0],
                index=0
            )
            nama_barang = selected_product[1]
            selected_product_name = selected_product[0]
        else:
            st.error("❌ Data produk tidak tersedia")
            nama_barang = 1000
            selected_product_name = "Default Product"
    
    with col2:
        # Customer selection
        customer_options = list(data_handler.unique_customers.items())
        if customer_options:
            selected_customer = st.selectbox(
                "👤 Nama Customer",
                customer_options,
                format_func=lambda x: x[0],
                index=0
            )
            nama_customer = selected_customer[1]
            selected_customer_name = selected_customer[0]
        else:
            st.error("❌ Data customer tidak tersedia")
            nama_customer = 100
            selected_customer_name = "Default Customer"
        
        # Sales selection with real names
        if hasattr(data_handler, 'sales_mapping') and data_handler.sales_mapping:
            sales_options = list(data_handler.sales_mapping.items())
            selected_sales_idx = st.selectbox(
                "👨‍💼 Sales Person",
                range(len(sales_options)),
                format_func=lambda x: sales_options[x][1],
                index=2
            )
            sales = sales_options[selected_sales_idx][0]
            selected_sales_name = sales_options[selected_sales_idx][1]
        else:
            # Fallback to default
            sales_options = list(UI_LABELS["sales_names"].items())
            selected_sales_idx = st.selectbox(
                "👨‍💼 Sales Person",
                range(len(sales_options)),
                format_func=lambda x: f"{sales_options[x][1]} (ID: {sales_options[x][0]})",
                index=2
            )
            sales = sales_options[selected_sales_idx][0]
            selected_sales_name = sales_options[selected_sales_idx][1]
        
        # Price input based on mode
        if "Sederhana" in input_mode:
            # Real price input
            min_real_price, max_real_price = data_handler.get_real_price_range()
            real_price = st.number_input(
                "💰 Harga Produk (IDR)",
                min_value=int(min_real_price),
                max_value=int(max_real_price),
                value=int(data_handler.price_stats.get('mean_real', 100000)),
                step=1000,
                format="%d",
                help=f"Masukkan harga dalam Rupiah (Range: {min_real_price:,.0f} - {max_real_price:,.0f})"
            )
            
            # Convert to normalized value
            harga = data_handler.normalize_price(real_price)
            
            # Show normalized value for reference
            st.info(f"💡 Nilai terstandarisasi: {harga:.4f}")
            
        else:
            # Advanced mode - direct normalized input
            min_price, max_price = data_handler.get_price_range()
            harga = st.number_input(
                "💰 Harga Produk (Terstandarisasi)",
                min_value=float(min_price),
                max_value=float(max_price),
                value=0.0,
                step=0.01,
                format="%.4f",
                help="Nilai harga yang telah dinormalisasi. Range normal: -2.0 hingga 2.0"
            )
            
            # Show real price estimate
            estimated_real_price = data_handler.denormalize_price(harga)
            st.info(f"💡 Estimasi harga real: Rp {estimated_real_price:,.0f}")
    
    # Display input summary
    with st.expander("📋 Ringkasan Input", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Data yang dipilih:**")
            st.write(f"- Bulan: {month_labels[selected_month_idx]}")
            st.write(f"- Hari: {day_labels[selected_day_idx]}")
            st.write(f"- Produk: {selected_product_name}")
        
        with col2:
            st.write(f"- Customer: {selected_customer_name}")
            st.write(f"- Sales: {selected_sales_name}")
            if "Sederhana" in input_mode:
                st.write(f"- Harga: Rp {real_price:,.0f}")
            else:
                st.write(f"- Harga: {harga:.4f} (normalized)")
    
    # Create input dictionary
    input_data = {
        'BULAN': bulan,
        'HARI': hari,
        'NAMA BARANG': nama_barang,
        'NAMA CUSTOMER': nama_customer,
        'SALES': sales,
        'HARGA': harga
    }
    
    return input_data

def display_prediction_results(hybrid_pred, rf_pred, svm_pred, data_handler):
    """Display enhanced prediction results with real values"""
    st.success("✅ Prediksi berhasil!")
    
    # Convert to real quantities
    real_hybrid = data_handler.denormalize_quantity(hybrid_pred)
    real_rf = data_handler.denormalize_quantity(rf_pred)
    real_svm = data_handler.denormalize_quantity(svm_pred)
    
    # Main metrics with both normalized and real values
    st.markdown("### 📊 Hasil Prediksi")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="🎯 Prediksi Hybrid (RF+SVM)",
            value=f"{real_hybrid} unit",
            delta=f"Normalized: {hybrid_pred:.4f}",
            help="Hasil prediksi final dari model hybrid yang menggabungkan Random Forest dan SVM"
        )
    
    with col2:
        st.metric(
            label="🌳 Prediksi Random Forest",
            value=f"{real_rf} unit",
            delta=f"Normalized: {rf_pred:.4f}",
            help="Hasil prediksi dari model Random Forest"
        )
    
    with col3:
        st.metric(
            label="⚙️ Prediksi SVM",
            value=f"{real_svm} unit",
            delta=f"Normalized: {svm_pred:.4f}",
            help="Hasil prediksi dari model Support Vector Machine"
        )
    
    # Model comparison chart with real values
    create_prediction_comparison_chart(real_hybrid, real_rf, real_svm, use_real_values=True)
    
    # Business interpretation with real values
    display_business_interpretation(hybrid_pred, data_handler, real_quantity=real_hybrid)

def create_prediction_comparison_chart(hybrid_pred, rf_pred, svm_pred, use_real_values=False):
    """Create comparison chart for different model predictions"""
    
    # Create comparison data
    models = ['Random Forest', 'SVM', 'Hybrid (Final)']
    predictions = [rf_pred, svm_pred, hybrid_pred]
    colors = ['#2E8B57', '#FF6347', '#4169E1']
    
    if use_real_values:
        text_values = [f'{int(pred)} unit' for pred in predictions]
        y_title = "Prediksi Penjualan (Unit)"
    else:
        text_values = [f'{pred:.4f}' for pred in predictions]
        y_title = "Nilai Prediksi (Normalized)"
    
    fig = go.Figure(data=[
        go.Bar(
            x=models,
            y=predictions,
            marker_color=colors,
            text=text_values,
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="📊 Perbandingan Prediksi Model",
        xaxis_title="Model",
        yaxis_title=y_title,
        showlegend=False,
        height=400,
        template="plotly_white"
    )
    
    st.plotly_chart(fig, use_container_width=True)

def display_business_interpretation(prediction, data_handler, real_quantity=None):
    """Display enhanced business interpretation with real values"""
    st.markdown("### 📈 Interpretasi Bisnis")
    
    # Use real quantity if provided, otherwise use normalized
    display_quantity = real_quantity if real_quantity is not None else prediction
    
    # Get quantity statistics for context
    qty_stats = data_handler.get_quantity_stats()
    
    # Determine prediction category based on normalized value
    if prediction > qty_stats.get('mean_normalized', 0) + qty_stats.get('std_normalized', 1):
        category = "Tinggi"
        color = "success"
        icon = "📈"
    elif prediction > qty_stats.get('mean_normalized', 0):
        category = "Sedang-Tinggi"
        color = "info"
        icon = "📊"
    elif prediction > qty_stats.get('mean_normalized', 0) - qty_stats.get('std_normalized', 1):
        category = "Sedang"
        color = "warning"
        icon = "📉"
    else:
        category = "Rendah"
        color = "error"
        icon = "⚠️"
    
    # Create two columns for interpretation
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Display interpretation based on category
        if color == "success":
            st.success(f"""
            {icon} **Prediksi Penjualan: {category}**
            
            **Estimasi Penjualan: {display_quantity} unit**
            
            **Rekomendasi Bisnis:**
            - ✅ Pastikan stok mencukupi untuk memenuhi permintaan tinggi
            - 🎯 Pertimbangkan strategi upselling atau cross-selling
            - 📢 Tingkatkan aktivitas promosi untuk produk ini
            - 📊 Monitor performa sales dan berikan insentif
            - 💰 Potensi revenue tinggi - fokus pada customer retention
            """)
        elif color == "info":
            st.info(f"""
            {icon} **Prediksi Penjualan: {category}**
            
            **Estimasi Penjualan: {display_quantity} unit**
            
            **Rekomendasi Bisnis:**
            - 📦 Siapkan stok dengan jumlah standar
            - 🎯 Lakukan promosi ringan untuk meningkatkan penjualan
            - 📈 Monitor tren penjualan untuk optimasi
            - 🔄 Evaluasi strategi marketing untuk peningkatan
            """)
        elif color == "warning":
            st.warning(f"""
            {icon} **Prediksi Penjualan: {category}**
            
            **Estimasi Penjualan: {display_quantity} unit**
            
            **Rekomendasi Bisnis:**
            - 🔍 Evaluasi strategi pemasaran produk
            - 💰 Pertimbangkan penyesuaian harga atau diskon
            - 📊 Analisis kompetitor dan positioning produk
            - 🎯 Review target market dan segmentasi customer
            """)
        else:
            st.error(f"""
            {icon} **Prediksi Penjualan: {category}**
            
            **Estimasi Penjualan: {display_quantity} unit**
            
            **Rekomendasi Bisnis:**
            - 🚨 Evaluasi ulang strategi produk dan pemasaran
            - 💡 Pertimbangkan promosi khusus atau bundling
            - 🔄 Review target customer dan channel penjualan
            - 📉 Analisis mendalam penyebab rendahnya prediksi
            - 🎯 Pertimbangkan pivot strategi atau produk alternatif
            """)
    
    with col2:
        # Display key metrics
        st.markdown("**📊 Metrik Kunci:**")
        
        if real_quantity is not None:
            # Estimate potential revenue (assuming average price)
            avg_price = data_handler.price_stats.get('mean_real', 100000)
            potential_revenue = real_quantity * avg_price
            
            st.metric("Estimasi Revenue", f"Rp {potential_revenue:,.0f}")
            st.metric("Kategori", category)
            st.metric("Confidence Level", "95%" if color == "success" else "85%" if color == "info" else "75%")
        
        # Show normalized value for reference
        st.markdown("---")
        st.markdown("**🔧 Data Teknis:**")
        st.write(f"Nilai normalized: {prediction:.4f}")
        
        if qty_stats:
            st.write(f"Mean: {qty_stats.get('mean_normalized', 0):.3f}")
            st.write(f"Std: {qty_stats.get('std_normalized', 1):.3f}")
    
    # Additional insights
    st.markdown("---")
    st.markdown("### 💡 Insight Tambahan")
    
    insight_col1, insight_col2 = st.columns(2)
    
    with insight_col1:
        st.info("""
        **🎯 Faktor yang Mempengaruhi:**
        - Waktu (bulan dan hari) mempengaruhi pola pembelian
        - Karakteristik produk dan customer
        - Performa sales person
        - Strategi pricing yang diterapkan
        """)
    
    with insight_col2:
        st.info("""
        **📈 Langkah Selanjutnya:**
        - Monitor actual vs predicted untuk validasi
        - Adjust strategi berdasarkan hasil prediksi
        - Gunakan insight untuk planning periode berikutnya
        - Evaluasi ROI dari implementasi rekomendasi
        """)

def create_batch_results_visualization(results_df):
    """Create visualizations for batch prediction results"""
    
    # Distribution of predictions
    fig_hist = px.histogram(
        results_df,
        x='Prediksi_Hybrid',
        title="Distribusi Prediksi Penjualan",
        labels={'Prediksi_Hybrid': 'Prediksi Penjualan', 'count': 'Frekuensi'},
        nbins=30
    )
    fig_hist.update_layout(showlegend=False)
    st.plotly_chart(fig_hist, use_container_width=True)
    
    # Model comparison
    fig_compare = go.Figure()
    
    fig_compare.add_trace(go.Scatter(
        y=results_df['Prediksi_RF'],
        mode='lines',
        name='Random Forest',
        line=dict(color='green', width=2)
    ))
    
    fig_compare.add_trace(go.Scatter(
        y=results_df['Prediksi_SVM'],
        mode='lines',
        name='SVM',
        line=dict(color='red', width=2)
    ))
    
    fig_compare.add_trace(go.Scatter(
        y=results_df['Prediksi_Hybrid'],
        mode='lines',
        name='Hybrid Model',
        line=dict(color='blue', width=3)
    ))
    
    fig_compare.update_layout(
        title='Perbandingan Prediksi Model (Batch)',
        xaxis_title='Index Data',
        yaxis_title='Prediksi Penjualan',
        hovermode='x unified'
    )
    
    st.plotly_chart(fig_compare, use_container_width=True)

def create_trend_analysis_charts(predictions_by_month, predictions_by_day):
    """Create trend analysis charts"""
    
    month_names = list(UI_LABELS["months"].values())
    day_names = list(UI_LABELS["days"].values())
    
    # Monthly trend
    fig_month = go.Figure()
    
    fig_month.add_trace(go.Scatter(
        x=month_names,
        y=predictions_by_month,
        mode='lines+markers',
        name='Prediksi Penjualan',
        line=dict(color='#1f77b4', width=3),
        marker=dict(size=8, color='#1f77b4')
    ))
    
    fig_month.update_layout(
        title="📅 Tren Prediksi Penjualan Bulanan",
        xaxis_title="Bulan",
        yaxis_title="Prediksi Penjualan",
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig_month, use_container_width=True)
    
    # Daily trend
    fig_day = px.bar(
        x=day_names,
        y=predictions_by_day,
        title="📆 Rata-rata Prediksi Penjualan per Hari",
        labels={'x': 'Hari', 'y': 'Rata-rata Prediksi'},
        color=predictions_by_day,
        color_continuous_scale='viridis'
    )
    
    fig_day.update_layout(height=400)
    st.plotly_chart(fig_day, use_container_width=True)

def display_trend_insights(predictions_by_month, predictions_by_day):
    """Display insights from trend analysis"""
    
    month_names = list(UI_LABELS["months"].values())
    day_names = list(UI_LABELS["days"].values())
    
    # Monthly insights
    max_month_idx = np.argmax(predictions_by_month)
    min_month_idx = np.argmin(predictions_by_month)
    
    # Daily insights
    max_day_idx = np.argmax(predictions_by_day)
    min_day_idx = np.argmin(predictions_by_day)
    
    st.markdown("### 🔍 Insight Bisnis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success(f"""
        **📅 Periode Terbaik:**
        
        **Bulan**: {month_names[max_month_idx]}
        - Prediksi tertinggi: {predictions_by_month[max_month_idx]:.4f}
        
        **Hari**: {day_names[max_day_idx]}
        - Prediksi tertinggi: {predictions_by_day[max_day_idx]:.4f}
        
        **Rekomendasi:**
        - 📈 Tingkatkan stok dan promosi di periode ini
        - 🎯 Fokus campaign marketing di waktu optimal
        """)
    
    with col2:
        st.warning(f"""
        **📉 Periode Terlemah:**
        
        **Bulan**: {month_names[min_month_idx]}
        - Prediksi terendah: {predictions_by_month[min_month_idx]:.4f}
        
        **Hari**: {day_names[min_day_idx]}
        - Prediksi terendah: {predictions_by_day[min_day_idx]:.4f}
        
        **Rekomendasi:**
        - 💡 Strategi khusus untuk meningkatkan penjualan
        - 🔄 Review dan optimasi operasional
        """)

def create_download_button(data, filename, label):
    """Create download button for data"""
    if isinstance(data, pd.DataFrame):
        csv = data.to_csv(index=False)
        mime_type = "text/csv"
    else:
        csv = str(data)
        mime_type = "text/plain"
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename_with_timestamp = f"{filename}_{timestamp}.csv"
    
    return st.download_button(
        label=label,
        data=csv,
        file_name=filename_with_timestamp,
        mime=mime_type
    )