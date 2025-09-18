"""
Raw data processor for handling original CSV format with real product names, prices, etc.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import re
from pathlib import Path
import sys

# Add parent directory to path for imports
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

class RawDataProcessor:
    """
    Processes raw CSV data with real product names, customer names, and prices
    """
    
    def __init__(self):
        self.product_encoder = {}
        self.customer_encoder = {}
        self.sales_encoder = {}
        self.price_stats = {}
        self.quantity_stats = {}
        
        # Initialize encoders
        self.initialize_encoders()
    
    def initialize_encoders(self):
        """Initialize encoders for categorical data"""
        
        # Sales person mapping (from the data we can see)
        self.sales_names = {
            'DANNY': 1,
            'ANDI': 2, 
            'SARI': 3,
            'BUDI': 4,
            'MAYA': 5
        }
        
        # Reverse mapping
        self.sales_id_to_name = {v: k for k, v in self.sales_names.items()}
    
    def extract_date_features(self, date_str):
        """Extract month and day from date string"""
        try:
            if pd.isna(date_str):
                return 1, 1  # Default values
            
            # Parse date
            if isinstance(date_str, str):
                date_obj = pd.to_datetime(date_str)
            else:
                date_obj = date_str
            
            month = date_obj.month
            day_of_week = date_obj.weekday() + 1  # Monday = 1, Sunday = 7
            
            return month, day_of_week
            
        except Exception:
            return 1, 1  # Default values if parsing fails
    
    def encode_product(self, product_name):
        """Encode product name to numerical ID"""
        if pd.isna(product_name):
            return 1000  # Default
        
        product_name = str(product_name).strip().upper()
        
        if product_name not in self.product_encoder:
            # Assign new ID starting from 1000
            new_id = 1000 + len(self.product_encoder)
            self.product_encoder[product_name] = new_id
        
        return self.product_encoder[product_name]
    
    def encode_customer(self, customer_name):
        """Encode customer name to numerical ID"""
        if pd.isna(customer_name):
            return 100  # Default
        
        customer_name = str(customer_name).strip().upper()
        
        if customer_name not in self.customer_encoder:
            # Assign new ID starting from 100
            new_id = 100 + len(self.customer_encoder)
            self.customer_encoder[customer_name] = new_id
        
        return self.customer_encoder[customer_name]
    
    def encode_sales(self, sales_name):
        """Encode sales person name to numerical ID"""
        if pd.isna(sales_name):
            return 1  # Default
        
        sales_name = str(sales_name).strip().upper()
        
        # Check if it matches known sales names
        for name, id_val in self.sales_names.items():
            if name in sales_name:
                return id_val
        
        # If not found, assign based on hash for consistency
        return (hash(sales_name) % 5) + 1
    
    def normalize_price(self, price):
        """Normalize price to model format"""
        if pd.isna(price) or price <= 0:
            return 0.0
        
        # Log transformation to handle wide price range
        log_price = np.log(price)
        
        # Normalize based on typical Indonesian product prices
        # Mean log price around 11 (exp(11) ≈ 60k IDR)
        # Std around 1.5
        mean_log = 11.0
        std_log = 1.5
        
        normalized = (log_price - mean_log) / std_log
        return np.clip(normalized, -3, 3)  # Clip to reasonable range
    
    def denormalize_price(self, normalized_price):
        """Convert normalized price back to IDR"""
        mean_log = 11.0
        std_log = 1.5
        
        log_price = (normalized_price * std_log) + mean_log
        real_price = np.exp(log_price)
        
        return max(1000, int(real_price))  # Minimum 1k IDR
    
    def normalize_quantity(self, quantity):
        """Normalize quantity to model format"""
        if pd.isna(quantity) or quantity <= 0:
            return 0.0
        
        # Log transformation for quantity
        log_qty = np.log(quantity + 1)  # +1 to handle qty=1
        
        # Normalize (typical quantities 1-10, log range 0-2.3)
        mean_log = 1.0
        std_log = 0.8
        
        normalized = (log_qty - mean_log) / std_log
        return np.clip(normalized, -2, 3)
    
    def denormalize_quantity(self, normalized_quantity):
        """Convert normalized quantity back to real units"""
        mean_log = 1.0
        std_log = 0.8
        
        log_qty = (normalized_quantity * std_log) + mean_log
        real_qty = np.exp(log_qty) - 1
        
        return max(1, int(real_qty))
    
    def process_raw_csv(self, df):
        """Process raw CSV and convert to model format"""
        
        # Expected columns in raw CSV
        required_columns = ['TANGGAL', 'NAMA BARANG', 'NAMA CUSTOMER', 'JML', 'HARGA', 'SALES']
        
        # Check if required columns exist
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            return None, f"Kolom yang hilang: {missing_cols}"
        
        processed_data = []
        errors = []
        
        for idx, row in df.iterrows():
            try:
                # Extract date features
                month, day = self.extract_date_features(row['TANGGAL'])
                
                # Encode categorical variables
                product_id = self.encode_product(row['NAMA BARANG'])
                customer_id = self.encode_customer(row['NAMA CUSTOMER'])
                sales_id = self.encode_sales(row['SALES'])
                
                # Normalize numerical variables
                normalized_price = self.normalize_price(row['HARGA'])
                normalized_quantity = self.normalize_quantity(row['JML'])
                
                # Create model input
                model_input = {
                    'BULAN': month,
                    'HARI': day,
                    'NAMA BARANG': product_id,
                    'NAMA CUSTOMER': customer_id,
                    'SALES': sales_id,
                    'HARGA': normalized_price,
                    # Store original data for reference
                    '_original': {
                        'tanggal': row['TANGGAL'],
                        'product_name': row['NAMA BARANG'],
                        'customer_name': row['NAMA CUSTOMER'],
                        'sales_name': row['SALES'],
                        'price': row['HARGA'],
                        'quantity_actual': row['JML'],
                        'quantity_normalized': normalized_quantity
                    }
                }
                
                processed_data.append(model_input)
                
            except Exception as e:
                errors.append(f"Baris {idx + 1}: {str(e)}")
        
        if errors and len(errors) > len(df) * 0.1:  # If more than 10% errors
            return None, f"Terlalu banyak error: {'; '.join(errors[:5])}"
        
        return pd.DataFrame(processed_data), None
    
    def create_raw_template(self):
        """Create template with raw data format"""
        
        template_data = {
            'TANGGAL': [
                '2024-01-15 00:00:00',
                '2024-02-20 00:00:00', 
                '2024-03-10 00:00:00',
                '2024-04-05 00:00:00',
                '2024-05-12 00:00:00'
            ],
            'NAMA BARANG': [
                'LAPTOP ASUS X441BA',
                'PRINTER CANON IP2770',
                'MOUSE LOGITECH B100',
                'KEYBOARD GENIUS KB-110',
                'FLASHDISK SANDISK 16GB'
            ],
            'NAMA CUSTOMER': [
                'TOKO KOMPUTER JAYA',
                'CV MAJU BERSAMA',
                'WARUNG NET SEJAHTERA',
                'SEKOLAH DASAR NEGERI 1',
                'KANTOR DESA SUKAMAJU'
            ],
            'METIODE PEMBAYARAN': [
                'TF BCA',
                'TUNAI',
                'BG MANDIRI',
                'TF BNI',
                'TUNAI'
            ],
            'JML': [2.0, 1.0, 5.0, 3.0, 10.0],
            'HARGA': [4500000.0, 850000.0, 75000.0, 125000.0, 45000.0],
            'TOTAL': [9000000, 850000, 375000, 375000, 450000],
            'SALES': ['DANNY', 'ANDI', 'SARI', 'BUDI', 'MAYA']
        }
        
        return pd.DataFrame(template_data)
    
    def format_prediction_results(self, predictions_df):
        """Format prediction results with original data context"""
        
        results = predictions_df.copy()
        
        # Add real value columns
        display_data = []
        
        for idx, row in results.iterrows():
            if '_original' in row and row['_original']:
                orig = row['_original']
                
                # Denormalize prediction to real quantity
                predicted_qty = self.denormalize_quantity(row.get('Prediksi_Hybrid', 0))
                actual_qty = orig.get('quantity_actual', 0)
                
                # Calculate revenue
                price = orig.get('price', 0)
                predicted_revenue = predicted_qty * price
                
                display_row = {
                    'Tanggal': orig.get('tanggal', ''),
                    'Nama Produk': orig.get('product_name', ''),
                    'Nama Customer': orig.get('customer_name', ''),
                    'Sales': orig.get('sales_name', ''),
                    'Harga Satuan': f"Rp {price:,.0f}",
                    'Qty Aktual': int(actual_qty),
                    'Qty Prediksi': predicted_qty,
                    'Revenue Prediksi': f"Rp {predicted_revenue:,.0f}",
                    'Selisih Qty': predicted_qty - actual_qty,
                    'Akurasi': f"{(1 - abs(predicted_qty - actual_qty) / max(actual_qty, 1)) * 100:.1f}%"
                }
                
                display_data.append(display_row)
        
        return pd.DataFrame(display_data)
    
    def get_business_insights(self, results_df):
        """Generate business insights from prediction results"""
        
        if len(results_df) == 0:
            return {}
        
        insights = {
            'total_items': len(results_df),
            'avg_accuracy': 0,
            'high_performers': [],
            'underperformers': [],
            'category_insights': {},
            'customer_insights': {},
            'sales_insights': {}
        }
        
        # Calculate accuracy metrics
        if 'Akurasi' in results_df.columns:
            accuracies = []
            for acc_str in results_df['Akurasi']:
                try:
                    acc_val = float(acc_str.replace('%', ''))
                    accuracies.append(acc_val)
                except:
                    pass
            
            if accuracies:
                insights['avg_accuracy'] = np.mean(accuracies)
        
        # Identify high performers and underperformers
        if 'Qty Prediksi' in results_df.columns:
            high_threshold = results_df['Qty Prediksi'].quantile(0.8)
            low_threshold = results_df['Qty Prediksi'].quantile(0.2)
            
            insights['high_performers'] = results_df[
                results_df['Qty Prediksi'] >= high_threshold
            ]['Nama Produk'].tolist()
            
            insights['underperformers'] = results_df[
                results_df['Qty Prediksi'] <= low_threshold
            ]['Nama Produk'].tolist()
        
        # Customer insights
        if 'Nama Customer' in results_df.columns and 'Qty Prediksi' in results_df.columns:
            customer_performance = results_df.groupby('Nama Customer')['Qty Prediksi'].sum().sort_values(ascending=False)
            insights['customer_insights'] = {
                'top_customers': customer_performance.head(5).to_dict(),
                'total_customers': len(customer_performance)
            }
        
        # Sales insights
        if 'Sales' in results_df.columns and 'Qty Prediksi' in results_df.columns:
            sales_performance = results_df.groupby('Sales')['Qty Prediksi'].sum().sort_values(ascending=False)
            insights['sales_insights'] = {
                'top_sales': sales_performance.head(5).to_dict(),
                'total_sales': len(sales_performance)
            }
        
        return insights
    
    def get_encoders_summary(self):
        """Get summary of encoders for reference"""
        return {
            'products': len(self.product_encoder),
            'customers': len(self.customer_encoder),
            'sales_mapping': self.sales_id_to_name,
            'sample_products': list(self.product_encoder.keys())[:10],
            'sample_customers': list(self.customer_encoder.keys())[:10]
        }