"""
Trend analysis page
"""

import streamlit as st
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path for imports
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

from utils.ui_helpers import create_trend_analysis_charts, display_trend_insights
import config
UI_LABELS = config.UI_LABELS

def show_trend_analysis_page(model_handler, data_handler):
    """Display trend analysis page"""
    
    if not model_handler.is_model_ready():
        st.error("❌ Model belum siap. Pastikan model telah dilatih dengan benar.")
        return
    
    st.header("📈 Analisis Tren Penjualan")
    st.markdown("Simulasi dan analisis tren penjualan berdasarkan berbagai skenario bisnis")
    
    # Configuration section
    st.markdown("### ⚙️ Konfigurasi Analisis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**📦 Parameter Produk:**")
        
        # Product selection
        product_options = list(data_handler.unique_products.items())
        selected_product = st.selectbox(
            "Produk untuk Analisis",
            product_options,
            format_func=lambda x: x[0],
            index=0,
            key="trend_product"
        )
        
        # Customer selection
        customer_options = list(data_handler.unique_customers.items())
        selected_customer = st.selectbox(
            "Customer untuk Analisis",
            customer_options,
            format_func=lambda x: x[0],
            index=0,
            key="trend_customer"
        )
    
    with col2:
        st.markdown("**👨‍💼 Parameter Sales:**")
        
        # Sales selection
        sales_options = list(UI_LABELS["sales_names"].items())
        selected_sales_idx = st.selectbox(
            "Sales Person",
            range(len(sales_options)),
            format_func=lambda x: f"{sales_options[x][1]} (ID: {sales_options[x][0]})",
            index=2,
            key="trend_sales"
        )
        
        # Price input
        min_price, max_price = data_handler.get_price_range()
        selected_price = st.number_input(
            "Harga untuk Analisis",
            min_value=float(min_price),
            max_value=float(max_price),
            value=0.0,
            step=0.01,
            format="%.4f",
            key="trend_price"
        )
    
    # Analysis type selection
    st.markdown("### 📊 Jenis Analisis")
    
    analysis_type = st.radio(
        "Pilih jenis analisis yang ingin dilakukan:",
        [
            "📅 Analisis Tren Bulanan & Harian",
            "🔄 Analisis Sensitivitas Harga",
            "👥 Perbandingan Performa Sales",
            "📈 Simulasi Skenario Bisnis"
        ],
        index=0
    )
    
    # Run analysis button
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        analyze_button = st.button(
            "🔍 Jalankan Analisis Tren",
            type="primary",
            use_container_width=True
        )
    
    if analyze_button:
        run_trend_analysis(
            analysis_type,
            selected_product[1],
            selected_customer[1],
            sales_options[selected_sales_idx][0],
            selected_price,
            model_handler,
            data_handler
        )

def run_trend_analysis(analysis_type, product_id, customer_id, sales_id, price, model_handler, data_handler):
    """Run the selected trend analysis"""
    
    with st.spinner("🤖 Sedang menganalisis tren..."):
        
        if "Bulanan & Harian" in analysis_type:
            run_monthly_daily_analysis(product_id, customer_id, sales_id, price, model_handler, data_handler)
        
        elif "Sensitivitas Harga" in analysis_type:
            run_price_sensitivity_analysis(product_id, customer_id, sales_id, model_handler, data_handler)
        
        elif "Performa Sales" in analysis_type:
            run_sales_performance_analysis(product_id, customer_id, price, model_handler, data_handler)
        
        elif "Skenario Bisnis" in analysis_type:
            run_business_scenario_analysis(product_id, customer_id, sales_id, price, model_handler, data_handler)

def run_monthly_daily_analysis(product_id, customer_id, sales_id, price, model_handler, data_handler):
    """Run monthly and daily trend analysis"""
    
    st.markdown("### 📅 Analisis Tren Bulanan & Harian")
    
    # Monthly analysis
    months = list(range(1, 13))
    predictions_by_month = []
    
    for month in months:
        # Average prediction for all days in the week
        month_predictions = []
        for day in range(1, 8):
            input_data = {
                'BULAN': month,
                'HARI': day,
                'NAMA BARANG': product_id,
                'NAMA CUSTOMER': customer_id,
                'SALES': sales_id,
                'HARGA': price
            }
            pred, _, _ = model_handler.predict_single(input_data)
            month_predictions.append(pred)
        
        avg_prediction = np.mean(month_predictions)
        predictions_by_month.append(avg_prediction)
    
    # Daily analysis
    predictions_by_day = []
    for day in range(1, 8):
        # Average prediction for all months
        day_predictions = []
        for month in range(1, 13):
            input_data = {
                'BULAN': month,
                'HARI': day,
                'NAMA BARANG': product_id,
                'NAMA CUSTOMER': customer_id,
                'SALES': sales_id,
                'HARGA': price
            }
            pred, _, _ = model_handler.predict_single(input_data)
            day_predictions.append(pred)
        
        avg_prediction = np.mean(day_predictions)
        predictions_by_day.append(avg_prediction)
    
    # Create visualizations
    create_trend_analysis_charts(predictions_by_month, predictions_by_day)
    
    # Display insights
    display_trend_insights(predictions_by_month, predictions_by_day)

def run_price_sensitivity_analysis(product_id, customer_id, sales_id, model_handler, data_handler):
    """Run price sensitivity analysis"""
    
    st.markdown("### 💰 Analisis Sensitivitas Harga")
    
    # Create price range
    min_price, max_price = data_handler.get_price_range()
    price_range = np.linspace(min_price, max_price, 20)
    
    predictions_by_price = []
    
    for price in price_range:
        # Use average month and day
        input_data = {
            'BULAN': 6,  # Mid year
            'HARI': 3,   # Mid week
            'NAMA BARANG': product_id,
            'NAMA CUSTOMER': customer_id,
            'SALES': sales_id,
            'HARGA': price
        }
        pred, _, _ = model_handler.predict_single(input_data)
        predictions_by_price.append(pred)
    
    # Create price sensitivity chart
    import plotly.graph_objects as go
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=price_range,
        y=predictions_by_price,
        mode='lines+markers',
        name='Prediksi vs Harga',
        line=dict(color='#FF6B6B', width=3),
        marker=dict(size=6)
    ))
    
    fig.update_layout(
        title="💰 Sensitivitas Prediksi Penjualan terhadap Harga",
        xaxis_title="Harga (Terstandarisasi)",
        yaxis_title="Prediksi Penjualan",
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Price insights
    optimal_price_idx = np.argmax(predictions_by_price)
    optimal_price = price_range[optimal_price_idx]
    max_prediction = predictions_by_price[optimal_price_idx]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success(f"""
        **🎯 Harga Optimal:**
        
        - Harga: {optimal_price:.4f}
        - Prediksi Maksimal: {max_prediction:.4f}
        
        **Rekomendasi:**
        - Set harga di sekitar nilai optimal
        - Monitor elastisitas harga secara berkala
        """)
    
    with col2:
        # Calculate price elasticity
        price_elasticity = np.corrcoef(price_range, predictions_by_price)[0, 1]
        
        if price_elasticity > 0:
            elasticity_desc = "Positif (Harga ↑ → Penjualan ↑)"
            elasticity_color = "success"
        else:
            elasticity_desc = "Negatif (Harga ↑ → Penjualan ↓)"
            elasticity_color = "warning"
        
        if elasticity_color == "success":
            st.success(f"""
            **📈 Elastisitas Harga:**
            
            - Korelasi: {price_elasticity:.3f}
            - Tipe: {elasticity_desc}
            
            **Insight:**
            - Produk premium atau luxury
            - Harga tinggi meningkatkan perceived value
            """)
        else:
            st.warning(f"""
            **📉 Elastisitas Harga:**
            
            - Korelasi: {price_elasticity:.3f}
            - Tipe: {elasticity_desc}
            
            **Insight:**
            - Produk price-sensitive
            - Pertimbangkan strategi competitive pricing
            """)

def run_sales_performance_analysis(product_id, customer_id, price, model_handler, data_handler):
    """Run sales performance comparison analysis"""
    
    st.markdown("### 👥 Analisis Perbandingan Performa Sales")
    
    sales_ids = list(range(1, 6))
    sales_names = list(UI_LABELS["sales_names"].values())
    
    predictions_by_sales = []
    
    for sales_id in sales_ids:
        # Average prediction across months and days
        sales_predictions = []
        for month in range(1, 13):
            for day in range(1, 8):
                input_data = {
                    'BULAN': month,
                    'HARI': day,
                    'NAMA BARANG': product_id,
                    'NAMA CUSTOMER': customer_id,
                    'SALES': sales_id,
                    'HARGA': price
                }
                pred, _, _ = model_handler.predict_single(input_data)
                sales_predictions.append(pred)
        
        avg_prediction = np.mean(sales_predictions)
        predictions_by_sales.append(avg_prediction)
    
    # Create sales performance chart
    import plotly.express as px
    
    fig = px.bar(
        x=sales_names,
        y=predictions_by_sales,
        title="👨‍💼 Perbandingan Performa Sales",
        labels={'x': 'Sales Person', 'y': 'Rata-rata Prediksi Penjualan'},
        color=predictions_by_sales,
        color_continuous_scale='RdYlGn'
    )
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Sales performance insights
    best_sales_idx = np.argmax(predictions_by_sales)
    worst_sales_idx = np.argmin(predictions_by_sales)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.success(f"""
        **🏆 Top Performer:**
        
        - Sales: {sales_names[best_sales_idx]}
        - Rata-rata Prediksi: {predictions_by_sales[best_sales_idx]:.4f}
        
        **Rekomendasi:**
        - Pelajari best practices dari top performer
        - Berikan reward dan recognition
        - Jadikan mentor untuk sales lain
        """)
    
    with col2:
        st.warning(f"""
        **📈 Perlu Improvement:**
        
        - Sales: {sales_names[worst_sales_idx]}
        - Rata-rata Prediksi: {predictions_by_sales[worst_sales_idx]:.4f}
        
        **Rekomendasi:**
        - Berikan training dan coaching
        - Analisis gap dalam skill atau territory
        - Set target improvement yang realistis
        """)

def run_business_scenario_analysis(product_id, customer_id, sales_id, price, model_handler, data_handler):
    """Run business scenario analysis"""
    
    st.markdown("### 📈 Simulasi Skenario Bisnis")
    
    # Define scenarios
    scenarios = {
        "Baseline": {"price_mult": 1.0, "desc": "Kondisi normal saat ini"},
        "Promosi 10%": {"price_mult": 0.9, "desc": "Diskon 10% dari harga normal"},
        "Promosi 20%": {"price_mult": 0.8, "desc": "Diskon 20% dari harga normal"},
        "Premium +15%": {"price_mult": 1.15, "desc": "Harga premium +15%"},
        "Premium +30%": {"price_mult": 1.3, "desc": "Harga premium +30%"}
    }
    
    scenario_results = {}
    
    for scenario_name, scenario_config in scenarios.items():
        adjusted_price = price * scenario_config["price_mult"]
        
        # Calculate average prediction for the scenario
        scenario_predictions = []
        for month in [3, 6, 9, 12]:  # Quarterly sampling
            for day in [2, 4, 6]:  # Sample days
                input_data = {
                    'BULAN': month,
                    'HARI': day,
                    'NAMA BARANG': product_id,
                    'NAMA CUSTOMER': customer_id,
                    'SALES': sales_id,
                    'HARGA': adjusted_price
                }
                pred, _, _ = model_handler.predict_single(input_data)
                scenario_predictions.append(pred)
        
        avg_prediction = np.mean(scenario_predictions)
        scenario_results[scenario_name] = {
            'prediction': avg_prediction,
            'price': adjusted_price,
            'description': scenario_config["desc"]
        }
    
    # Create scenario comparison chart
    import plotly.graph_objects as go
    
    scenario_names = list(scenario_results.keys())
    scenario_predictions = [result['prediction'] for result in scenario_results.values()]
    scenario_colors = ['#3498db', '#2ecc71', '#27ae60', '#e74c3c', '#c0392b']
    
    fig = go.Figure(data=[
        go.Bar(
            x=scenario_names,
            y=scenario_predictions,
            marker_color=scenario_colors,
            text=[f'{pred:.4f}' for pred in scenario_predictions],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="📊 Perbandingan Skenario Bisnis",
        xaxis_title="Skenario",
        yaxis_title="Prediksi Penjualan",
        showlegend=False,
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Scenario insights
    best_scenario = max(scenario_results.items(), key=lambda x: x[1]['prediction'])
    baseline_prediction = scenario_results['Baseline']['prediction']
    
    st.markdown("### 💡 Rekomendasi Skenario")
    
    col1, col2 = st.columns(2)
    
    with col1:
        improvement = ((best_scenario[1]['prediction'] - baseline_prediction) / baseline_prediction) * 100
        
        st.success(f"""
        **🎯 Skenario Terbaik: {best_scenario[0]}**
        
        - Prediksi: {best_scenario[1]['prediction']:.4f}
        - Improvement: {improvement:+.1f}% vs Baseline
        - {best_scenario[1]['description']}
        
        **Rekomendasi:**
        - Implementasikan skenario ini untuk hasil optimal
        """)
    
    with col2:
        st.info("""
        **📋 Ringkasan Semua Skenario:**
        """)
        
        for name, result in scenario_results.items():
            change = ((result['prediction'] - baseline_prediction) / baseline_prediction) * 100
            st.write(f"- **{name}**: {result['prediction']:.4f} ({change:+.1f}%)")
        
        st.markdown("""
        **💡 Insight:**
        - Monitor dampak perubahan harga terhadap penjualan
        - Pertimbangkan elastisitas dan margin profit
        - Test skenario secara bertahap di market
        """)