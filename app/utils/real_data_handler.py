"""
Real data handler for user-friendly interface with actual product names, prices, etc.
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import streamlit as st
import sys

# Add parent directory to path for imports
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

import config

class RealDataHandler:
    """
    Handles real-world data conversion for user-friendly interface
    """
    
    def __init__(self):
        self.load_mappings()
        self.create_real_data_mappings()
    
    def load_mappings(self):
        """Load existing mappings or create defaults"""
        try:
            mappings_file = config.MODELS_DIR / "data_mappings.pkl"
            if mappings_file.exists():
                with open(mappings_file, 'rb') as f:
                    mappings = pickle.load(f)
                
                self.encoded_mappings = mappings
            else:
                self.encoded_mappings = {}
                
        except Exception as e:
            st.warning(f"Could not load mappings: {e}")
            self.encoded_mappings = {}
    
    def create_real_data_mappings(self):
        """Create real-world product and customer mappings"""
        
        # Real product catalog (Indonesian products)
        self.real_products = {
            "Beras Premium 5kg": {"category": "Sembako", "price_range": (45000, 65000)},
            "Minyak Goreng 2L": {"category": "Sembako", "price_range": (28000, 35000)},
            "Gula Pasir 1kg": {"category": "Sembako", "price_range": (12000, 15000)},
            "Tepung Terigu 1kg": {"category": "Sembako", "price_range": (8000, 12000)},
            "Kopi Bubuk 200g": {"category": "Minuman", "price_range": (15000, 25000)},
            "Teh Celup 25pcs": {"category": "Minuman", "price_range": (8000, 12000)},
            "Susu UHT 1L": {"category": "Minuman", "price_range": (15000, 20000)},
            "Roti Tawar": {"category": "Makanan", "price_range": (8000, 15000)},
            "Telur Ayam 1kg": {"category": "Protein", "price_range": (25000, 30000)},
            "Daging Ayam 1kg": {"category": "Protein", "price_range": (35000, 45000)},
            "Ikan Segar 1kg": {"category": "Protein", "price_range": (40000, 60000)},
            "Sabun Mandi": {"category": "Kebersihan", "price_range": (5000, 15000)},
            "Shampo 200ml": {"category": "Kebersihan", "price_range": (12000, 25000)},
            "Pasta Gigi": {"category": "Kebersihan", "price_range": (8000, 18000)},
            "Deterjen 1kg": {"category": "Kebersihan", "price_range": (15000, 25000)},
            "Snack Keripik": {"category": "Snack", "price_range": (5000, 15000)},
            "Biskuit Kaleng": {"category": "Snack", "price_range": (20000, 35000)},
            "Permen Assorted": {"category": "Snack", "price_range": (3000, 8000)},
            "Air Mineral 600ml": {"category": "Minuman", "price_range": (3000, 5000)},
            "Soft Drink 330ml": {"category": "Minuman", "price_range": (5000, 8000)},
        }
        
        # Real customer types (Indonesian business context)
        self.real_customers = {
            "Toko Sari Rasa": {"type": "Toko Kelontong", "location": "Jakarta", "size": "Kecil"},
            "Warung Bu Siti": {"type": "Warung", "location": "Bandung", "size": "Kecil"},
            "Minimarket Berkah": {"type": "Minimarket", "location": "Surabaya", "size": "Sedang"},
            "Supermarket Maju": {"type": "Supermarket", "location": "Medan", "size": "Besar"},
            "Toko Sembako Jaya": {"type": "Toko Kelontong", "location": "Makassar", "size": "Sedang"},
            "Warung Pak Budi": {"type": "Warung", "location": "Yogyakarta", "size": "Kecil"},
            "Mart Keluarga": {"type": "Minimarket", "location": "Semarang", "size": "Sedang"},
            "Toko Serba Ada": {"type": "Toko Kelontong", "location": "Palembang", "size": "Sedang"},
            "Warung Ibu Ani": {"type": "Warung", "location": "Denpasar", "size": "Kecil"},
            "Supermarket Sejahtera": {"type": "Supermarket", "location": "Balikpapan", "size": "Besar"},
            "Toko Murah Meriah": {"type": "Toko Kelontong", "location": "Pontianak", "size": "Kecil"},
            "Minimarket Ceria": {"type": "Minimarket", "location": "Manado", "size": "Sedang"},
            "Warung Mama": {"type": "Warung", "location": "Ambon", "size": "Kecil"},
            "Toko Lengkap": {"type": "Toko Kelontong", "location": "Jayapura", "size": "Sedang"},
            "Supermarket Modern": {"type": "Supermarket", "location": "Batam", "size": "Besar"},
        }
        
        # Sales person mapping (Indonesian names)
        self.real_sales = {
            1: {"name": "Andi Pratama", "region": "Jakarta & Sekitarnya", "experience": "Senior"},
            2: {"name": "Sari Dewi", "region": "Jawa Barat", "experience": "Senior"},
            3: {"name": "Budi Santoso", "region": "Jawa Timur", "experience": "Mid-Level"},
            4: {"name": "Maya Sari", "region": "Sumatera", "experience": "Junior"},
            5: {"name": "Rizki Ramadan", "region": "Indonesia Timur", "experience": "Mid-Level"},
        }
        
        # Create mappings to encoded values
        self.create_encoded_mappings()
    
    def create_encoded_mappings(self):
        """Create mappings between real names and encoded values"""
        
        # Product mappings (real name -> encoded ID)
        self.product_name_to_id = {}
        self.product_id_to_name = {}
        
        product_names = list(self.real_products.keys())
        for i, name in enumerate(product_names):
            encoded_id = 1000 + i  # Start from 1000
            self.product_name_to_id[name] = encoded_id
            self.product_id_to_name[encoded_id] = name
        
        # Customer mappings (real name -> encoded ID)
        self.customer_name_to_id = {}
        self.customer_id_to_name = {}
        
        customer_names = list(self.real_customers.keys())
        for i, name in enumerate(customer_names):
            encoded_id = 100 + i  # Start from 100
            self.customer_name_to_id[name] = encoded_id
            self.customer_id_to_name[encoded_id] = name
    
    def get_product_options(self):
        """Get product options for dropdown"""
        return list(self.real_products.keys())
    
    def get_customer_options(self):
        """Get customer options for dropdown"""
        return list(self.real_customers.keys())
    
    def get_sales_options(self):
        """Get sales options for dropdown"""
        return [(id, info["name"] + f" - {info['region']}") for id, info in self.real_sales.items()]
    
    def get_product_price_range(self, product_name):
        """Get price range for a specific product"""
        if product_name in self.real_products:
            return self.real_products[product_name]["price_range"]
        return (10000, 100000)  # Default range
    
    def normalize_price(self, real_price):
        """Convert real price to normalized value for model"""
        # Simple normalization: (price - mean) / std
        # Based on typical Indonesian product prices
        mean_price = 20000  # 20k IDR average
        std_price = 15000   # 15k IDR standard deviation
        
        normalized = (real_price - mean_price) / std_price
        return np.clip(normalized, -3, 3)  # Clip to reasonable range
    
    def denormalize_price(self, normalized_price):
        """Convert normalized price back to real value"""
        mean_price = 20000
        std_price = 15000
        
        real_price = (normalized_price * std_price) + mean_price
        return max(1000, int(real_price))  # Minimum 1k IDR
    
    def denormalize_quantity(self, normalized_quantity):
        """Convert normalized quantity to real units"""
        # Typical sales quantities in Indonesian retail
        mean_qty = 15  # 15 units average
        std_qty = 10   # 10 units standard deviation
        
        real_qty = (normalized_quantity * std_qty) + mean_qty
        return max(1, int(real_qty))  # Minimum 1 unit
    
    def prepare_model_input(self, real_input):
        """Convert real input to model format"""
        model_input = {}
        
        # Direct mappings
        model_input['BULAN'] = real_input['bulan']
        model_input['HARI'] = real_input['hari']
        model_input['SALES'] = real_input['sales_id']
        
        # Convert product name to ID
        product_name = real_input['product_name']
        model_input['NAMA BARANG'] = self.product_name_to_id.get(product_name, 1000)
        
        # Convert customer name to ID
        customer_name = real_input['customer_name']
        model_input['NAMA CUSTOMER'] = self.customer_name_to_id.get(customer_name, 100)
        
        # Convert real price to normalized
        real_price = real_input['price']
        model_input['HARGA'] = self.normalize_price(real_price)
        
        return model_input
    
    def create_real_template_data(self):
        """Create template with real values for CSV download"""
        
        template_data = []
        
        # Sample data with real values
        sample_products = list(self.real_products.keys())[:5]
        sample_customers = list(self.real_customers.keys())[:5]
        
        months = ["Januari", "Februari", "Maret", "April", "Mei"]
        days = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]
        
        for i in range(5):
            product_name = sample_products[i]
            customer_name = sample_customers[i]
            price_range = self.get_product_price_range(product_name)
            sample_price = (price_range[0] + price_range[1]) // 2
            
            template_data.append({
                'Bulan': months[i],
                'Hari': days[i],
                'Nama Produk': product_name,
                'Nama Customer': customer_name,
                'Sales Person': self.real_sales[i+1]["name"],
                'Harga (IDR)': sample_price,
                'Kategori Produk': self.real_products[product_name]["category"],
                'Tipe Customer': self.real_customers[customer_name]["type"],
                'Lokasi': self.real_customers[customer_name]["location"]
            })
        
        return pd.DataFrame(template_data)
    
    def process_real_csv(self, df):
        """Process CSV with real values and convert to model format"""
        
        # Expected columns in real CSV
        expected_columns = {
            'Bulan': 'bulan_name',
            'Hari': 'hari_name', 
            'Nama Produk': 'product_name',
            'Nama Customer': 'customer_name',
            'Sales Person': 'sales_name',
            'Harga (IDR)': 'price'
        }
        
        # Check if columns exist
        missing_cols = [col for col in expected_columns.keys() if col not in df.columns]
        if missing_cols:
            return None, f"Kolom yang hilang: {missing_cols}"
        
        processed_data = []
        errors = []
        
        for idx, row in df.iterrows():
            try:
                # Convert month name to number
                month_mapping = {
                    'Januari': 1, 'Februari': 2, 'Maret': 3, 'April': 4,
                    'Mei': 5, 'Juni': 6, 'Juli': 7, 'Agustus': 8,
                    'September': 9, 'Oktober': 10, 'November': 11, 'Desember': 12
                }
                
                bulan = month_mapping.get(row['Bulan'], 1)
                
                # Convert day name to number
                day_mapping = {
                    'Senin': 1, 'Selasa': 2, 'Rabu': 3, 'Kamis': 4,
                    'Jumat': 5, 'Sabtu': 6, 'Minggu': 7
                }
                
                hari = day_mapping.get(row['Hari'], 1)
                
                # Find sales ID by name
                sales_id = 1  # Default
                for sid, sinfo in self.real_sales.items():
                    if sinfo["name"] in str(row['Sales Person']):
                        sales_id = sid
                        break
                
                # Prepare real input
                real_input = {
                    'bulan': bulan,
                    'hari': hari,
                    'product_name': row['Nama Produk'],
                    'customer_name': row['Nama Customer'],
                    'sales_id': sales_id,
                    'price': float(row['Harga (IDR)'])
                }
                
                # Convert to model format
                model_input = self.prepare_model_input(real_input)
                
                # Add original data for reference
                model_input['_original'] = real_input
                
                processed_data.append(model_input)
                
            except Exception as e:
                errors.append(f"Baris {idx + 1}: {str(e)}")
        
        if errors:
            return None, f"Errors: {'; '.join(errors[:5])}"  # Show first 5 errors
        
        return pd.DataFrame(processed_data), None
    
    def format_prediction_results(self, predictions_df, original_df=None):
        """Format prediction results with real values"""
        
        results = predictions_df.copy()
        
        # Add real value columns
        if '_original' in results.columns:
            # Extract original data
            for idx, row in results.iterrows():
                if '_original' in row and row['_original']:
                    orig = row['_original']
                    results.loc[idx, 'Bulan_Real'] = orig['bulan']
                    results.loc[idx, 'Produk_Real'] = orig['product_name']
                    results.loc[idx, 'Customer_Real'] = orig['customer_name']
                    results.loc[idx, 'Harga_Real'] = f"Rp {orig['price']:,.0f}"
        
        # Convert predictions to real quantities
        if 'Prediksi_Hybrid' in results.columns:
            results['Prediksi_Unit'] = results['Prediksi_Hybrid'].apply(self.denormalize_quantity)
            results['Estimasi_Revenue'] = results.apply(
                lambda row: row['Prediksi_Unit'] * row.get('_original', {}).get('price', 20000) 
                if '_original' in row and row['_original'] else row['Prediksi_Unit'] * 20000, 
                axis=1
            )
            results['Estimasi_Revenue_Formatted'] = results['Estimasi_Revenue'].apply(
                lambda x: f"Rp {x:,.0f}"
            )
        
        return results
    
    def get_business_insights(self, prediction_value, product_name, customer_name):
        """Get business insights based on prediction and context"""
        
        real_quantity = self.denormalize_quantity(prediction_value)
        
        # Get product and customer context
        product_info = self.real_products.get(product_name, {})
        customer_info = self.real_customers.get(customer_name, {})
        
        category = product_info.get("category", "Unknown")
        customer_type = customer_info.get("type", "Unknown")
        customer_size = customer_info.get("size", "Unknown")
        
        # Generate contextual insights
        insights = {
            "quantity": real_quantity,
            "category": category,
            "customer_type": customer_type,
            "customer_size": customer_size,
            "recommendations": []
        }
        
        # Category-specific recommendations
        if category == "Sembako":
            if real_quantity > 20:
                insights["recommendations"].append("Produk sembako dengan demand tinggi - pastikan stok selalu tersedia")
            elif real_quantity < 5:
                insights["recommendations"].append("Demand rendah untuk sembako - review harga dan kualitas")
        
        elif category == "Snack":
            if real_quantity > 15:
                insights["recommendations"].append("Snack populer - pertimbangkan promosi bundling")
            else:
                insights["recommendations"].append("Snack kurang diminati - coba variasi rasa atau kemasan")
        
        # Customer type recommendations
        if customer_type == "Supermarket" and real_quantity < 10:
            insights["recommendations"].append("Supermarket biasanya order dalam jumlah besar - ada masalah dengan produk/harga?")
        
        elif customer_type == "Warung" and real_quantity > 25:
            insights["recommendations"].append("Warung dengan demand tinggi - berikan diskon volume untuk loyalitas")
        
        return insights