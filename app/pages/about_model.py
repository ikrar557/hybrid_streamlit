"""
About model page
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def show_about_model_page(model_handler, data_handler):
    """Display about model page"""
    
    st.header("ℹ️ Tentang Model Hybrid RF + SVM")
    
    # Model overview
    display_model_overview()
    
    # Performance metrics
    if model_handler.is_model_ready():
        display_performance_metrics(model_handler)
        
        # Feature importance
        display_feature_importance(model_handler)
        
        # Model architecture
        display_model_architecture(model_handler)
    
    # Business applications
    display_business_applications()
    
    # Technical details
    display_technical_details()
    
    # Limitations and recommendations
    display_limitations_and_recommendations()

def display_model_overview():
    """Display model overview section"""
    
    st.markdown("""
    ### 🎯 Tujuan Model
    
    Model prediksi penjualan Hybrid RF + SVM dikembangkan untuk membantu bisnis dalam:
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **📊 Perencanaan Strategis:**
        - Prediksi demand untuk inventory planning
        - Forecasting penjualan jangka pendek-menengah
        - Optimasi alokasi sumber daya
        - Risk management untuk overstock/stockout
        """)
    
    with col2:
        st.info("""
        **💼 Operasional Bisnis:**
        - Strategi pricing dan promosi
        - Performance evaluation sales team
        - Customer segmentation dan targeting
        - Market trend analysis
        """)

def display_performance_metrics(model_handler):
    """Display model performance metrics"""
    
    st.markdown("### 📊 Performa Model")
    
    performance = model_handler.get_performance_metrics()
    
    if performance:
        # Handle both old and new performance structure
        if isinstance(performance, dict) and 'hybrid' in performance:
            # New structure with separate model metrics
            hybrid_perf = performance.get('hybrid', {})
            rf_perf = performance.get('rf', {})
            svm_perf = performance.get('svm', {})
            
            # Display hybrid model metrics (main metrics)
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Mean Squared Error",
                    f"{hybrid_perf.get('mse', 0):.6f}",
                    help="Rata-rata kuadrat error prediksi. Semakin kecil semakin baik."
                )
            
            with col2:
                st.metric(
                    "Root Mean Squared Error", 
                    f"{hybrid_perf.get('rmse', 0):.6f}",
                    help="Akar dari MSE. Menunjukkan error dalam unit yang sama dengan target."
                )
            
            with col3:
                st.metric(
                    "R² Score (Hybrid)",
                    f"{hybrid_perf.get('r2', 0):.6f}",
                    help="Koefisien determinasi model hybrid. Nilai mendekati 1 menunjukkan model yang baik."
                )
            
            with col4:
                # Calculate accuracy percentage
                accuracy_pct = hybrid_perf.get('r2', 0) * 100
                st.metric(
                    "Akurasi Model",
                    f"{accuracy_pct:.2f}%",
                    help="Persentase akurasi berdasarkan R² score."
                )
            
            # Display individual model performance
            st.markdown("#### 📊 Performa Model Individual")
            col1, col2 = st.columns(2)
            
            with col1:
                st.info(f"""
                **🌳 Random Forest:**
                - R² Score: {rf_perf.get('r2', 0):.4f}
                - MSE: {rf_perf.get('mse', 0):.6f}
                """)
            
            with col2:
                st.info(f"""
                **⚙️ Support Vector Machine:**
                - R² Score: {svm_perf.get('r2', 0):.4f}
                - MSE: {svm_perf.get('mse', 0):.6f}
                """)
            
            r2_score = hybrid_perf.get('r2', 0)
            
        else:
            # Old structure
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Mean Squared Error",
                    f"{performance.get('mse', 0):.6f}",
                    help="Rata-rata kuadrat error prediksi. Semakin kecil semakin baik."
                )
            
            with col2:
                st.metric(
                    "Root Mean Squared Error", 
                    f"{performance.get('rmse', 0):.6f}",
                    help="Akar dari MSE. Menunjukkan error dalam unit yang sama dengan target."
                )
            
            with col3:
                st.metric(
                    "R² Score",
                    f"{performance.get('r2', 0):.6f}",
                    help="Koefisien determinasi. Nilai mendekati 1 menunjukkan model yang baik."
                )
            
            with col4:
                # Calculate accuracy percentage
                accuracy_pct = performance.get('r2', 0) * 100
                st.metric(
                    "Akurasi Model",
                    f"{accuracy_pct:.2f}%",
                    help="Persentase akurasi berdasarkan R² score."
                )
            
            r2_score = performance.get('r2', 0)
        
        # Performance interpretation
        if r2_score > 0.9:
            st.success("🎉 **Performa Excellent**: Model memiliki akurasi sangat tinggi dan dapat diandalkan untuk prediksi bisnis.")
        elif r2_score > 0.8:
            st.info("👍 **Performa Good**: Model memiliki akurasi baik dan cocok untuk sebagian besar use case bisnis.")
        elif r2_score > 0.7:
            st.warning("⚠️ **Performa Fair**: Model cukup baik namun perlu monitoring dan improvement berkala.")
        else:
            st.error("❌ **Performa Poor**: Model perlu retraining atau review arsitektur.")
    
    else:
        st.warning("⚠️ Data performa model tidak tersedia.")

def display_feature_importance(model_handler):
    """Display feature importance from Random Forest"""
    
    st.markdown("### 🔍 Pentingnya Fitur (Feature Importance)")
    
    feature_importance = model_handler.get_feature_importance()
    
    if feature_importance is not None:
        # Create feature importance chart
        fig = px.bar(
            feature_importance,
            x='importance',
            y='feature',
            orientation='h',
            title="Tingkat Pentingnya Setiap Fitur dalam Prediksi",
            labels={'importance': 'Tingkat Pentingnya', 'feature': 'Fitur'},
            color='importance',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance insights
        top_feature = feature_importance.iloc[0]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.success(f"""
            **🏆 Fitur Paling Penting:**
            
            - **{top_feature['feature']}**
            - Importance: {top_feature['importance']:.4f}
            
            Fitur ini memiliki pengaruh terbesar terhadap prediksi penjualan.
            """)
        
        with col2:
            st.info("""
            **💡 Interpretasi Feature Importance:**
            
            - Nilai tinggi = fitur sangat berpengaruh
            - Fokus optimasi pada fitur dengan importance tinggi
            - Monitor perubahan importance dari waktu ke waktu
            """)
        
        # Feature importance table
        st.markdown("**📋 Detail Feature Importance:**")
        st.dataframe(feature_importance, use_container_width=True)
    
    else:
        st.warning("⚠️ Data feature importance tidak tersedia.")

def display_model_architecture(model_handler):
    """Display model architecture details"""
    
    st.markdown("### 🏗️ Arsitektur Model")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **🔧 Komponen Model:**
        
        1. **Random Forest Regressor**
           - Ensemble dari multiple decision trees
           - Robust terhadap overfitting
           - Dapat menangani non-linear relationships
        
        2. **Support Vector Regression (SVR)**
           - Menggunakan RBF kernel
           - Efektif untuk high-dimensional data
           - Robust terhadap outliers
        
        3. **Linear Regression (Hybrid Layer)**
           - Menggabungkan prediksi RF dan SVM
           - Optimasi bobot untuk setiap base model
           - Menghasilkan prediksi final
        """)
    
    with col2:
        # Create architecture diagram using plotly
        fig = go.Figure()
        
        # Add boxes for each component
        fig.add_shape(type="rect", x0=0, y0=3, x1=2, y1=4, 
                     fillcolor="lightgreen", line=dict(color="green"))
        fig.add_annotation(x=1, y=3.5, text="Random Forest", showarrow=False, font=dict(size=12))
        
        fig.add_shape(type="rect", x0=0, y0=1, x1=2, y1=2,
                     fillcolor="lightcoral", line=dict(color="red"))
        fig.add_annotation(x=1, y=1.5, text="SVM", showarrow=False, font=dict(size=12))
        
        fig.add_shape(type="rect", x0=3, y0=2, x1=5, y1=3,
                     fillcolor="lightblue", line=dict(color="blue"))
        fig.add_annotation(x=4, y=2.5, text="Hybrid Model", showarrow=False, font=dict(size=12))
        
        # Add arrows
        fig.add_annotation(x=2.5, y=3.2, ax=2, ay=3.5, arrowhead=2, arrowsize=1, arrowwidth=2)
        fig.add_annotation(x=2.5, y=1.8, ax=2, ay=1.5, arrowhead=2, arrowsize=1, arrowwidth=2)
        
        fig.update_layout(
            title="Alur Arsitektur Model Hybrid",
            xaxis=dict(range=[-0.5, 5.5], showgrid=False, showticklabels=False),
            yaxis=dict(range=[0.5, 4.5], showgrid=False, showticklabels=False),
            height=300,
            showlegend=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Model parameters
    model_info = model_handler.get_model_info()
    if model_info:
        st.markdown("### ⚙️ Parameter Model")
        
        with st.expander("🌳 Random Forest Parameters"):
            rf_params = model_info['rf_params']
            for param, value in rf_params.items():
                st.write(f"- **{param}**: {value}")
        
        with st.expander("⚙️ SVM Parameters"):
            svm_params = model_info['svm_params']
            for param, value in svm_params.items():
                st.write(f"- **{param}**: {value}")

def display_business_applications():
    """Display business applications section"""
    
    st.markdown("### 🎯 Aplikasi Bisnis")
    
    tab1, tab2, tab3 = st.tabs(["🛒 Retail & E-commerce", "🏭 Manufacturing", "📦 FMCG"])
    
    with tab1:
        st.markdown("""
        **Retail & E-commerce Applications:**
        
        - **Inventory Management**: Prediksi demand untuk optimasi stok
        - **Dynamic Pricing**: Strategi harga berdasarkan prediksi penjualan
        - **Seasonal Planning**: Persiapan untuk peak season dan low season
        - **Product Recommendation**: Identifikasi produk dengan potensi tinggi
        - **Customer Segmentation**: Targeting berdasarkan pola pembelian
        - **Promotional Planning**: Timing dan intensitas promosi optimal
        """)
    
    with tab2:
        st.markdown("""
        **Manufacturing Applications:**
        
        - **Production Planning**: Perencanaan produksi berdasarkan forecast
        - **Supply Chain Optimization**: Koordinasi dengan supplier
        - **Capacity Planning**: Alokasi resource dan kapasitas produksi
        - **Quality Control**: Prediksi demand untuk produk berkualitas tinggi
        - **Distribution Strategy**: Optimasi jalur distribusi
        - **Raw Material Planning**: Procurement berdasarkan prediksi
        """)
    
    with tab3:
        st.markdown("""
        **FMCG (Fast Moving Consumer Goods) Applications:**
        
        - **Market Penetration**: Strategi penetrasi pasar baru
        - **Channel Performance**: Evaluasi performa setiap channel
        - **Promotional Effectiveness**: ROI dari aktivitas promosi
        - **Brand Portfolio**: Optimasi portfolio produk
        - **Trade Marketing**: Strategi untuk modern trade vs traditional
        - **Launch Planning**: Prediksi sukses produk baru
        """)

def display_technical_details():
    """Display technical implementation details"""
    
    st.markdown("### 🔬 Detail Teknis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **📊 Data Processing:**
        
        - **Feature Engineering**: Encoding kategorikal, scaling numerical
        - **Data Validation**: Handling missing values dan outliers
        - **Cross-validation**: K-fold validation untuk model evaluation
        - **Feature Selection**: Importance-based feature selection
        """)
        
        st.markdown("""
        **🤖 Model Training:**
        
        - **Ensemble Method**: Bagging untuk Random Forest
        - **Kernel Method**: RBF kernel untuk SVM
        - **Hyperparameter Tuning**: Grid search untuk optimal parameters
        - **Model Validation**: Train/validation/test split
        """)
    
    with col2:
        st.markdown("""
        **⚡ Performance Optimization:**
        
        - **Parallel Processing**: Multi-threading untuk training
        - **Memory Management**: Efficient data loading dan processing
        - **Model Compression**: Optimized model serialization
        - **Prediction Speed**: Fast inference untuk real-time prediction
        """)
        
        st.markdown("""
        **🔒 Production Considerations:**
        
        - **Model Versioning**: Tracking model versions
        - **A/B Testing**: Gradual rollout untuk model baru
        - **Monitoring**: Performance monitoring di production
        - **Fallback Strategy**: Backup model untuk edge cases
        """)

def display_limitations_and_recommendations():
    """Display model limitations and recommendations"""
    
    st.markdown("### ⚠️ Limitasi dan Rekomendasi")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.warning("""
        **🚨 Limitasi Model:**
        
        - **Data Dependency**: Performa bergantung pada kualitas data training
        - **Temporal Drift**: Model performance dapat menurun seiring waktu
        - **Market Changes**: Tidak dapat memprediksi perubahan pasar drastis
        - **External Factors**: Tidak mempertimbangkan faktor eksternal (ekonomi, politik)
        - **Seasonal Variations**: Mungkin tidak menangkap pola seasonal yang kompleks
        - **New Products**: Performa terbatas untuk produk baru tanpa historical data
        """)
    
    with col2:
        st.success("""
        **💡 Rekomendasi Best Practices:**
        
        - **Regular Retraining**: Update model setiap 3-6 bulan dengan data terbaru
        - **Data Quality**: Maintain data quality dan consistency
        - **Feature Engineering**: Continuous improvement pada feature engineering
        - **Domain Expertise**: Kombinasikan dengan business knowledge
        - **Ensemble Approach**: Gunakan multiple models untuk robustness
        - **Monitoring**: Implement real-time monitoring untuk model drift
        """)
    
    st.markdown("### 🔄 Maintenance Schedule")
    
    maintenance_schedule = pd.DataFrame({
        'Aktivitas': [
            'Data Quality Check',
            'Performance Monitoring', 
            'Feature Importance Review',
            'Model Retraining',
            'Hyperparameter Tuning',
            'Business Rule Update'
        ],
        'Frekuensi': [
            'Mingguan',
            'Harian',
            'Bulanan', 
            'Quarterly',
            'Semi-annual',
            'As needed'
        ],
        'Deskripsi': [
            'Validasi kualitas data input',
            'Monitor accuracy dan drift',
            'Analisis perubahan feature importance',
            'Retrain dengan data terbaru',
            'Optimasi parameter model',
            'Update business logic sesuai kebutuhan'
        ]
    })
    
    st.dataframe(maintenance_schedule, use_container_width=True)
    
    st.info("""
    **📞 Support & Feedback:**
    
    Untuk pertanyaan teknis, request fitur baru, atau melaporkan issues:
    - Dokumentasikan use case dan expected behavior
    - Sertakan sample data jika memungkinkan
    - Berikan feedback untuk continuous improvement
    """)