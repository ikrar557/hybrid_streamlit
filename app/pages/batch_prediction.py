"""
Batch prediction page
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path for imports
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

from utils.ui_helpers import create_batch_results_visualization, create_download_button

def show_batch_prediction_page(model_handler, data_handler):
    """Display batch prediction page with raw data support"""
    
    if not model_handler.is_model_ready():
        st.error("❌ Model belum siap. Pastikan model telah dilatih dengan benar.")
        return
    
    # Initialize raw data processor
    from utils.raw_data_processor import RawDataProcessor
    raw_processor = RawDataProcessor()
    
    st.header("📊 Prediksi Batch dari File CSV")
    st.markdown("Upload file CSV dengan data penjualan dalam format asli (seperti data transaksi)")
    
    # Template section
    st.markdown("### 📋 Template File CSV (Format Data Asli)")
    st.markdown("Gunakan format yang sama dengan data transaksi penjualan Anda:")
    
    # Create and display raw template
    template_data = raw_processor.create_raw_template()
    st.dataframe(template_data, use_container_width=True)
    
    # Download template button
    csv_template = template_data.to_csv(index=False)
    st.download_button(
        label="📥 Download Template CSV",
        data=csv_template,
        file_name="template_data_penjualan.csv",
        mime="text/csv",
        help="Template dengan format data penjualan asli - nama produk, customer, harga dalam IDR"
    )
    
    # Show expected format
    st.markdown("### 📝 Format Data yang Diharapkan")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **Kolom Wajib:**
        - `TANGGAL`: Tanggal transaksi (YYYY-MM-DD)
        - `NAMA BARANG`: Nama produk asli
        - `NAMA CUSTOMER`: Nama customer/toko
        - `JML`: Jumlah unit terjual
        - `HARGA`: Harga satuan dalam IDR
        - `SALES`: Nama sales person
        """)
    
    with col2:
        st.info("""
        **Kolom Opsional:**
        - `METIODE PEMBAYARAN`: Metode pembayaran
        - `TOTAL`: Total nilai transaksi
        
        **Catatan:**
        - Harga dalam Rupiah (contoh: 150000)
        - Tanggal format: 2024-01-15 00:00:00
        - Nama produk dan customer sesuai asli
        """)
    
    # Show sample from actual data
    st.markdown("### 💡 Contoh Data Asli")
    sample_data = {
        'TANGGAL': ['2024-01-15 00:00:00', '2024-01-16 00:00:00'],
        'NAMA BARANG': ['LAPTOP ASUS X441BA', 'PRINTER CANON IP2770'],
        'NAMA CUSTOMER': ['TOKO KOMPUTER JAYA', 'CV MAJU BERSAMA'],
        'JML': [2.0, 1.0],
        'HARGA': [4500000.0, 850000.0],
        'SALES': ['DANNY', 'ANDI']
    }
    st.dataframe(pd.DataFrame(sample_data), use_container_width=True)
    
    st.markdown("---")
    
    # File upload section
    st.markdown("### 📁 Upload File Data Penjualan")
    
    uploaded_file = st.file_uploader(
        "Pilih file CSV data penjualan",
        type=['csv'],
        help="File CSV dengan format data transaksi asli (TANGGAL, NAMA BARANG, NAMA CUSTOMER, JML, HARGA, SALES)"
    )
    
    if uploaded_file is not None:
        try:
            # Read uploaded file
            df = pd.read_csv(uploaded_file)
            
            st.success(f"✅ File berhasil diupload! Total data: {len(df)} baris")
            
            # Display preview
            st.markdown("### 👀 Preview Data Asli")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Process raw CSV
            processed_df, error_msg = raw_processor.process_raw_csv(df)
            
            if error_msg:
                st.error(f"❌ Error memproses file: {error_msg}")
                st.info("💡 Pastikan file CSV memiliki kolom yang diperlukan sesuai template.")
                
                # Show what columns are available vs required
                st.markdown("**Kolom yang tersedia:**")
                st.write(list(df.columns))
                st.markdown("**Kolom yang diperlukan:**")
                st.write(['TANGGAL', 'NAMA BARANG', 'NAMA CUSTOMER', 'JML', 'HARGA', 'SALES'])
                return
            
            # Data statistics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Transaksi", len(df))
            with col2:
                st.metric("Data Berhasil Diproses", len(processed_df))
            with col3:
                success_rate = (len(processed_df) / len(df)) * 100
                st.metric("Success Rate", f"{success_rate:.1f}%")
            
            # Show processing summary
            encoders_summary = raw_processor.get_encoders_summary()
            
            st.markdown("### 🔄 Ringkasan Pemrosesan Data")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.info(f"""
                **Produk Unik**: {encoders_summary['products']}
                
                Contoh: {', '.join(encoders_summary['sample_products'][:3])}...
                """)
            
            with col2:
                st.info(f"""
                **Customer Unik**: {encoders_summary['customers']}
                
                Contoh: {', '.join(encoders_summary['sample_customers'][:3])}...
                """)
            
            with col3:
                st.info(f"""
                **Sales Person**: {len(encoders_summary['sales_mapping'])}
                
                Mapping: {', '.join(encoders_summary['sales_mapping'].values())}
                """)
            
            # Prediction button
            st.markdown("---")
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                predict_button = st.button(
                    "🚀 Jalankan Prediksi Batch",
                    type="primary",
                    use_container_width=True
                )
            
            if predict_button:
                run_raw_batch_prediction(processed_df, df, model_handler, raw_processor)
                
        except Exception as e:
            st.error(f"❌ Error membaca file: {str(e)}")
            st.info("💡 Pastikan file CSV dalam format yang benar dan tidak corrupt.")
            
            # Show detailed error for debugging
            with st.expander("🔧 Detail Error (untuk debugging)"):
                st.code(str(e))

def create_template_data(data_handler):
    """Create template data for download"""
    
    # Get sample values
    products = list(data_handler.unique_products.values())[:5]
    customers = list(data_handler.unique_customers.values())[:5]
    
    template_data = {
        'BULAN': [1, 2, 3, 6, 12],
        'HARI': [1, 2, 3, 5, 7],
        'NAMA BARANG': products,
        'NAMA CUSTOMER': customers,
        'SALES': [1, 2, 3, 4, 5],
        'HARGA': [0.1, -0.2, 0.5, -0.1, 0.3]
    }
    
    return pd.DataFrame(template_data)

def run_batch_prediction(df, model_handler, data_handler):
    """Run batch prediction and display results"""
    
    try:
        with st.spinner("🤖 Memproses prediksi batch..."):
            # Make predictions
            hybrid_pred, rf_pred, svm_pred = model_handler.predict_batch(df)
            
            # Create results dataframe
            results_df = df.copy()
            results_df['Prediksi_Hybrid'] = hybrid_pred
            results_df['Prediksi_RF'] = rf_pred
            results_df['Prediksi_SVM'] = svm_pred
            
        st.success("✅ Prediksi batch selesai!")
        
        # Display results
        st.markdown("### 📊 Hasil Prediksi")
        st.dataframe(results_df, use_container_width=True)
        
        # Summary statistics
        display_batch_statistics(hybrid_pred, rf_pred, svm_pred)
        
        # Visualizations
        st.markdown("### 📈 Visualisasi Hasil")
        create_batch_results_visualization(results_df)
        
        # Download results
        st.markdown("### 📥 Download Hasil")
        create_download_button(
            results_df,
            "hasil_prediksi_batch",
            "📥 Download Hasil Prediksi (CSV)"
        )
        
        # Business insights
        display_batch_insights(results_df, data_handler)
        
    except Exception as e:
        st.error(f"❌ Error dalam prediksi batch: {str(e)}")

def display_batch_statistics(hybrid_pred, rf_pred, svm_pred):
    """Display batch prediction statistics"""
    
    st.markdown("### 📊 Statistik Ringkasan")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Rata-rata Hybrid", f"{np.mean(hybrid_pred):.4f}")
        st.metric("Std Dev Hybrid", f"{np.std(hybrid_pred):.4f}")
    
    with col2:
        st.metric("Prediksi Tertinggi", f"{np.max(hybrid_pred):.4f}")
        st.metric("Prediksi Terendah", f"{np.min(hybrid_pred):.4f}")
    
    with col3:
        st.metric("Rata-rata RF", f"{np.mean(rf_pred):.4f}")
        st.metric("Rata-rata SVM", f"{np.mean(svm_pred):.4f}")
    
    with col4:
        # Calculate correlation between models
        correlation_rf_svm = np.corrcoef(rf_pred, svm_pred)[0, 1]
        st.metric("Korelasi RF-SVM", f"{correlation_rf_svm:.3f}")
        
        # Count positive predictions
        positive_predictions = np.sum(hybrid_pred > 0)
        st.metric("Prediksi Positif", f"{positive_predictions}")

def display_batch_insights(results_df, data_handler):
    """Display business insights from batch predictions"""
    
    st.markdown("### 🔍 Insight Bisnis")
    
    # Group by month
    if 'BULAN' in results_df.columns:
        monthly_avg = results_df.groupby('BULAN')['Prediksi_Hybrid'].mean().sort_values(ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**📅 Performa per Bulan (Top 5):**")
            for month, avg_pred in monthly_avg.head().items():
                month_name = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
                             7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des"}.get(month, str(month))
                st.write(f"- {month_name}: {avg_pred:.4f}")
        
        with col2:
            st.markdown("**📅 Performa per Bulan (Bottom 5):**")
            for month, avg_pred in monthly_avg.tail().items():
                month_name = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
                             7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des"}.get(month, str(month))
                st.write(f"- {month_name}: {avg_pred:.4f}")
    
    # Group by sales
    if 'SALES' in results_df.columns:
        sales_avg = results_df.groupby('SALES')['Prediksi_Hybrid'].mean().sort_values(ascending=False)
        
        st.markdown("**👨‍💼 Performa per Sales:**")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("*Top Performers:*")
            for sales_id, avg_pred in sales_avg.head(3).items():
                sales_name = {1: "Sales A", 2: "Sales B", 3: "Sales C", 4: "Sales D", 5: "Sales E"}.get(sales_id, f"Sales {sales_id}")
                st.write(f"- {sales_name}: {avg_pred:.4f}")
        
        with col2:
            st.markdown("*Perlu Improvement:*")
            for sales_id, avg_pred in sales_avg.tail(2).items():
                sales_name = {1: "Sales A", 2: "Sales B", 3: "Sales C", 4: "Sales D", 5: "Sales E"}.get(sales_id, f"Sales {sales_id}")
                st.write(f"- {sales_name}: {avg_pred:.4f}")
    
    # Recommendations
    st.markdown("### 💡 Rekomendasi Strategis")
    
    high_pred_count = len(results_df[results_df['Prediksi_Hybrid'] > results_df['Prediksi_Hybrid'].mean()])
    total_count = len(results_df)
    high_pred_percentage = (high_pred_count / total_count) * 100
    
    if high_pred_percentage > 60:
        st.success(f"""
        **📈 Outlook Positif ({high_pred_percentage:.1f}% prediksi di atas rata-rata)**
        
        - Siapkan inventory yang cukup untuk memenuhi demand
        - Pertimbangkan ekspansi atau peningkatan kapasitas
        - Fokus pada customer retention dan upselling
        """)
    elif high_pred_percentage > 40:
        st.info(f"""
        **📊 Outlook Moderat ({high_pred_percentage:.1f}% prediksi di atas rata-rata)**
        
        - Maintain inventory level yang stabil
        - Identifikasi produk/customer dengan potensi tinggi
        - Optimasi strategi marketing untuk segmen tertentu
        """)
    else:
        st.warning(f"""
        **📉 Perlu Perhatian ({high_pred_percentage:.1f}% prediksi di atas rata-rata)**
        
        - Review strategi produk dan pricing
        - Tingkatkan aktivitas promosi dan marketing
        - Analisis kompetitor dan market positioning
        """)

def run_raw_batch_prediction(processed_df, original_df, model_handler, raw_processor):
    """Run batch prediction with real values and display results"""
    
    try:
        with st.spinner("🤖 Memproses prediksi batch..."):
            # Make predictions
            model_features = ['BULAN', 'HARI', 'NAMA BARANG', 'NAMA CUSTOMER', 'SALES', 'HARGA']
            prediction_data = processed_df[model_features]
            
            hybrid_pred, rf_pred, svm_pred = model_handler.predict_batch(prediction_data)
            
            # Add predictions to processed dataframe
            processed_df['Prediksi_Hybrid'] = hybrid_pred
            processed_df['Prediksi_RF'] = rf_pred
            processed_df['Prediksi_SVM'] = svm_pred
            
            # Format results with original data context
            results_df = raw_processor.format_prediction_results(processed_df)
            
        st.success("✅ Prediksi batch selesai!")
        
        st.success("✅ Prediksi batch selesai!")
        
        # Display results
        st.markdown("### 📊 Hasil Prediksi Penjualan")
        st.dataframe(results_df, use_container_width=True)
        
        # Summary statistics
        display_raw_batch_statistics(results_df)
        
        # Visualizations
        st.markdown("### 📈 Visualisasi dan Analisis")
        create_raw_batch_visualizations(results_df)
        
        # Business insights
        insights = raw_processor.get_business_insights(results_df)
        display_raw_business_insights(insights, results_df)
        
        # Download results
        st.markdown("### 📥 Download Hasil")
        
        # Add metadata to results
        download_df = results_df.copy()
        download_df['Timestamp_Prediksi'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        download_df['Model_Version'] = 'Hybrid_RF_SVM_v1.0'
        download_df['Confidence_Level'] = '95%'
        
        csv_result = download_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Hasil Prediksi Lengkap (CSV)",
            data=csv_result,
            file_name=f"prediksi_penjualan_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            help="Download hasil prediksi dengan data asli dan prediksi dalam format lengkap"
        )
        
    except Exception as e:
        st.error(f"❌ Error dalam prediksi batch: {str(e)}")

def display_real_batch_statistics(results_df, real_handler):
    """Display batch prediction statistics with real values"""
    
    st.markdown("### 📊 Statistik Ringkasan")
    
    if 'Prediksi_Unit' in results_df.columns:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_units = results_df['Prediksi_Unit'].mean()
            st.metric("Rata-rata Unit", f"{avg_units:.0f}")
        
        with col2:
            total_units = results_df['Prediksi_Unit'].sum()
            st.metric("Total Unit", f"{total_units:.0f}")
        
        with col3:
            max_units = results_df['Prediksi_Unit'].max()
            st.metric("Unit Tertinggi", f"{max_units:.0f}")
        
        with col4:
            if 'Estimasi_Revenue' in results_df.columns:
                total_revenue = results_df['Estimasi_Revenue'].sum()
                st.metric("Total Revenue", f"Rp {total_revenue:,.0f}")

def create_real_batch_visualizations(results_df, real_handler):
    """Create visualizations for batch results with real values"""
    
    import plotly.express as px
    import plotly.graph_objects as go
    
    if 'Prediksi_Unit' not in results_df.columns:
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribution of predictions
        fig_hist = px.histogram(
            results_df,
            x='Prediksi_Unit',
            title="Distribusi Prediksi Penjualan (Unit)",
            labels={'Prediksi_Unit': 'Prediksi Unit', 'count': 'Frekuensi'},
            nbins=20
        )
        fig_hist.update_layout(showlegend=False)
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        # Revenue distribution
        if 'Estimasi_Revenue' in results_df.columns:
            fig_revenue = px.histogram(
                results_df,
                x='Estimasi_Revenue',
                title="Distribusi Estimasi Revenue",
                labels={'Estimasi_Revenue': 'Revenue (IDR)', 'count': 'Frekuensi'},
                nbins=20
            )
            fig_revenue.update_layout(showlegend=False)
            st.plotly_chart(fig_revenue, use_container_width=True)
    
    # Category analysis if available
    if '_original' in results_df.columns:
        category_data = []
        for idx, row in results_df.iterrows():
            if '_original' in row and row['_original']:
                orig = row['_original']
                if orig['product_name'] in real_handler.real_products:
                    category = real_handler.real_products[orig['product_name']]['category']
                    category_data.append({
                        'Kategori': category,
                        'Prediksi_Unit': row.get('Prediksi_Unit', 0),
                        'Revenue': row.get('Estimasi_Revenue', 0)
                    })
        
        if category_data:
            category_df = pd.DataFrame(category_data)
            category_summary = category_df.groupby('Kategori').agg({
                'Prediksi_Unit': 'sum',
                'Revenue': 'sum'
            }).reset_index()
            
            fig_category = px.bar(
                category_summary,
                x='Kategori',
                y='Prediksi_Unit',
                title="Total Prediksi per Kategori Produk",
                labels={'Prediksi_Unit': 'Total Unit', 'Kategori': 'Kategori Produk'}
            )
            st.plotly_chart(fig_category, use_container_width=True)

def display_real_batch_insights(results_df, real_handler):
    """Display business insights from batch predictions with real context"""
    
    st.markdown("### 💡 Insight Bisnis")
    
    if 'Prediksi_Unit' not in results_df.columns:
        return
    
    # Overall performance
    total_units = results_df['Prediksi_Unit'].sum()
    avg_units = results_df['Prediksi_Unit'].mean()
    high_performers = len(results_df[results_df['Prediksi_Unit'] >= 20])
    low_performers = len(results_df[results_df['Prediksi_Unit'] < 5])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success(f"""
        **📈 Performa Keseluruhan:**
        
        - Total prediksi: {total_units:.0f} unit
        - Rata-rata per item: {avg_units:.1f} unit
        - Produk high-performer: {high_performers} items
        - Produk perlu perhatian: {low_performers} items
        """)
    
    with col2:
        # Category insights
        if '_original' in results_df.columns:
            category_performance = {}
            for idx, row in results_df.iterrows():
                if '_original' in row and row['_original']:
                    orig = row['_original']
                    if orig['product_name'] in real_handler.real_products:
                        category = real_handler.real_products[orig['product_name']]['category']
                        if category not in category_performance:
                            category_performance[category] = []
                        category_performance[category].append(row.get('Prediksi_Unit', 0))
            
            if category_performance:
                best_category = max(category_performance.keys(), 
                                  key=lambda x: sum(category_performance[x]))
                best_avg = np.mean(category_performance[best_category])
                
                st.info(f"""
                **🏆 Kategori Terbaik: {best_category}**
                
                - Rata-rata prediksi: {best_avg:.1f} unit
                - Total items: {len(category_performance[best_category])}
                - Rekomendasi: Focus inventory dan marketing
                """)
    
    # Recommendations
    st.markdown("### 🎯 Rekomendasi Strategis")
    
    high_pred_percentage = (high_performers / len(results_df)) * 100
    
    if high_pred_percentage > 60:
        st.success(f"""
        **📈 Outlook Sangat Positif ({high_pred_percentage:.1f}% produk high-performer)**
        
        **Rekomendasi:**
        - 📦 Tingkatkan inventory untuk produk high-performer
        - 🎯 Fokus marketing campaign pada kategori terbaik
        - 💰 Pertimbangkan ekspansi produk serupa
        - 🤝 Strengthen relationship dengan customer potensial
        """)
    elif high_pred_percentage > 30:
        st.info(f"""
        **📊 Outlook Moderat ({high_pred_percentage:.1f}% produk high-performer)**
        
        **Rekomendasi:**
        - 🔍 Analisis lebih dalam produk low-performer
        - 💡 Optimasi pricing dan promosi
        - 📈 Test marketing strategy untuk improvement
        - 🎯 Segmentasi customer lebih spesifik
        """)
    else:
        st.warning(f"""
        **⚠️ Perlu Perhatian Khusus ({high_pred_percentage:.1f}% produk high-performer)**
        
        **Rekomendasi:**
        - 🚨 Review menyeluruh portfolio produk
        - 💰 Evaluasi strategi pricing
        - 🔄 Pertimbangkan pivot atau diversifikasi
        - 📊 Riset market dan kompetitor mendalam
        """)

def create_template_data(data_handler):
    """Create template data (legacy function for compatibility)"""
    template_data = {
        'BULAN': [1, 2, 3],
        'HARI': [1, 2, 3],
        'NAMA BARANG': [1000, 1001, 1002],
        'NAMA CUSTOMER': [100, 101, 102],
        'SALES': [1, 2, 3],
        'HARGA': [0.1, 0.2, 0.3]
    }
    
    return pd.DataFrame(template_data)

def display_raw_batch_statistics(results_df):
    """Display statistics for raw batch predictions"""
    
    st.markdown("### 📊 Statistik Prediksi")
    
    if len(results_df) == 0:
        st.warning("Tidak ada data untuk ditampilkan")
        return
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if 'Qty Prediksi' in results_df.columns:
            avg_qty = results_df['Qty Prediksi'].mean()
            st.metric("Rata-rata Qty Prediksi", f"{avg_qty:.1f} unit")
    
    with col2:
        if 'Qty Prediksi' in results_df.columns:
            total_qty = results_df['Qty Prediksi'].sum()
            st.metric("Total Qty Prediksi", f"{total_qty:.0f} unit")
    
    with col3:
        if 'Qty Aktual' in results_df.columns:
            avg_actual = results_df['Qty Aktual'].mean()
            st.metric("Rata-rata Qty Aktual", f"{avg_actual:.1f} unit")
    
    with col4:
        if 'Akurasi' in results_df.columns:
            # Extract accuracy values
            accuracies = []
            for acc_str in results_df['Akurasi']:
                try:
                    acc_val = float(str(acc_str).replace('%', ''))
                    accuracies.append(acc_val)
                except:
                    pass
            
            if accuracies:
                avg_accuracy = np.mean(accuracies)
                st.metric("Rata-rata Akurasi", f"{avg_accuracy:.1f}%")

def create_raw_batch_visualizations(results_df):
    """Create visualizations for raw batch results"""
    
    import plotly.express as px
    import plotly.graph_objects as go
    
    if len(results_df) == 0:
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Actual vs Predicted scatter plot
        if 'Qty Aktual' in results_df.columns and 'Qty Prediksi' in results_df.columns:
            fig_scatter = px.scatter(
                results_df,
                x='Qty Aktual',
                y='Qty Prediksi',
                title="Perbandingan Qty Aktual vs Prediksi",
                labels={'Qty Aktual': 'Quantity Aktual', 'Qty Prediksi': 'Quantity Prediksi'},
                hover_data=['Nama Produk', 'Nama Customer'] if 'Nama Produk' in results_df.columns else None
            )
            
            # Add perfect prediction line
            max_val = max(results_df['Qty Aktual'].max(), results_df['Qty Prediksi'].max())
            fig_scatter.add_trace(go.Scatter(
                x=[0, max_val],
                y=[0, max_val],
                mode='lines',
                name='Perfect Prediction',
                line=dict(dash='dash', color='red')
            ))
            
            st.plotly_chart(fig_scatter, use_container_width=True)
    
    with col2:
        # Revenue prediction distribution
        if 'Revenue Prediksi' in results_df.columns:
            # Extract numeric values from revenue strings
            revenue_values = []
            for rev_str in results_df['Revenue Prediksi']:
                try:
                    # Remove 'Rp' and commas, convert to float
                    rev_val = float(str(rev_str).replace('Rp ', '').replace(',', ''))
                    revenue_values.append(rev_val)
                except:
                    revenue_values.append(0)
            
            if revenue_values:
                fig_revenue = px.histogram(
                    x=revenue_values,
                    title="Distribusi Revenue Prediksi",
                    labels={'x': 'Revenue (IDR)', 'y': 'Frekuensi'},
                    nbins=20
                )
                st.plotly_chart(fig_revenue, use_container_width=True)
    
    # Top products by predicted quantity
    if 'Nama Produk' in results_df.columns and 'Qty Prediksi' in results_df.columns:
        product_summary = results_df.groupby('Nama Produk')['Qty Prediksi'].sum().sort_values(ascending=False).head(10)
        
        if len(product_summary) > 0:
            fig_products = px.bar(
                x=product_summary.values,
                y=product_summary.index,
                orientation='h',
                title="Top 10 Produk berdasarkan Total Prediksi Qty",
                labels={'x': 'Total Qty Prediksi', 'y': 'Nama Produk'}
            )
            fig_products.update_layout(height=400)
            st.plotly_chart(fig_products, use_container_width=True)

def display_raw_business_insights(insights, results_df):
    """Display business insights for raw data predictions"""
    
    st.markdown("### 💡 Insight Bisnis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success(f"""
        **📊 Ringkasan Performa:**
        
        - Total transaksi dianalisis: {insights.get('total_items', 0)}
        - Rata-rata akurasi prediksi: {insights.get('avg_accuracy', 0):.1f}%
        - Produk high-performer: {len(insights.get('high_performers', []))}
        - Produk perlu perhatian: {len(insights.get('underperformers', []))}
        """)
        
        # Top customers
        if insights.get('customer_insights', {}).get('top_customers'):
            st.markdown("**🏆 Top 3 Customer (by predicted qty):**")
            top_customers = list(insights['customer_insights']['top_customers'].items())[:3]
            for customer, qty in top_customers:
                st.write(f"- {customer}: {qty:.0f} unit")
    
    with col2:
        # High performers
        if insights.get('high_performers'):
            st.info(f"""
            **📈 Produk High-Performer:**
            
            {', '.join(insights['high_performers'][:5])}
            
            **Rekomendasi:**
            - Pastikan stok mencukupi
            - Fokus promosi pada produk ini
            - Analisis faktor sukses untuk replikasi
            """)
        
        # Sales performance
        if insights.get('sales_insights', {}).get('top_sales'):
            st.markdown("**👨‍💼 Performa Sales (by predicted qty):**")
            top_sales = list(insights['sales_insights']['top_sales'].items())[:3]
            for sales, qty in top_sales:
                st.write(f"- {sales}: {qty:.0f} unit")
    
    # Recommendations based on accuracy
    avg_accuracy = insights.get('avg_accuracy', 0)
    
    if avg_accuracy >= 80:
        st.success(f"""
        **🎉 Model Performa Excellent (Akurasi: {avg_accuracy:.1f}%)**
        
        **Rekomendasi Strategis:**
        - Model dapat diandalkan untuk perencanaan inventory
        - Gunakan prediksi untuk optimasi stok dan purchasing
        - Implementasikan automated reordering berdasarkan prediksi
        - Monitor terus untuk maintain performa
        """)
    elif avg_accuracy >= 60:
        st.info(f"""
        **👍 Model Performa Good (Akurasi: {avg_accuracy:.1f}%)**
        
        **Rekomendasi Strategis:**
        - Model cukup baik untuk guidance bisnis
        - Kombinasikan dengan business judgment
        - Focus improvement pada produk dengan akurasi rendah
        - Regular retraining dengan data terbaru
        """)
    else:
        st.warning(f"""
        **⚠️ Model Perlu Improvement (Akurasi: {avg_accuracy:.1f}%)**
        
        **Rekomendasi Strategis:**
        - Review kualitas data input
        - Pertimbangkan feature engineering tambahan
        - Analisis outliers dan data anomali
        - Konsultasi dengan domain expert untuk insight
        """)

def run_real_batch_prediction(processed_df, original_df, model_handler, real_handler):
    """Legacy function for compatibility"""
    # This is kept for backward compatibility but redirects to raw processor
    from utils.raw_data_processor import RawDataProcessor
    raw_processor = RawDataProcessor()
    return run_raw_batch_prediction(processed_df, original_df, model_handler, raw_processor)