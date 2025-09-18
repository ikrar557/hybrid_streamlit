"""
Enhanced data handling utilities with real-world value support
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import streamlit as st
import sys
import os

# Add parent directory to path for imports
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

import config
MODEL_CONFIG = config.MODEL_CONFIG
MODELS_DIR = config.MODELS_DIR

class DataHandler:
    """
    Enhanced data handler with real-world value mapping support
    """
    
    def __init__(self):
        self.feature_columns = MODEL_CONFIG['feature_columns']
        self.categorical_columns = MODEL_CONFIG['categorical_columns']
        self.numerical_columns = MODEL_CONFIG['numerical_columns']
        
        # Load mappings and data
        self.load_data_mappings()
        self.load_original_data()
    
    def load_data_mappings(self):
        """Load data mappings for real-world interface"""
        try:
            mappings_file = MODELS_DIR / "data_mappings.pkl"
            if mappings_file.exists():
                with open(mappings_file, 'rb') as f:
                    mappings = pickle.load(f)
                
                self.product_id_to_name = mappings.get('product_id_to_name', {})
                self.product_name_to_id = mappings.get('product_name_to_id', {})
                self.customer_id_to_name = mappings.get('customer_id_to_name', {})
                self.customer_name_to_id = mappings.get('customer_name_to_id', {})
                self.sales_mapping = mappings.get('sales_mapping', {})
                self.price_stats = mappings.get('price_stats', {})
                self.quantity_stats = mappings.get('quantity_stats', {})
                
                print("✅ Data mappings loaded successfully")
            else:
                self.create_default_mappings()
                
        except Exception as e:
            st.warning(f"⚠️ Could not load data mappings: {e}")
            self.create_default_mappings()
    
    def create_default_mappings(self):
        """Create default mappings if none exist"""
        print("📝 Creating default mappings...")
        
        # Default product mappings
        self.product_name_to_id = {f"Produk_{i+1:03d}": 1000 + i for i in range(50)}
        self.product_id_to_name = {v: k for k, v in self.product_name_to_id.items()}
        
        # Default customer mappings
        self.customer_name_to_id = {f"Customer_{i+1:03d}": 100 + i for i in range(30)}
        self.customer_id_to_name = {v: k for k, v in self.customer_name_to_id.items()}
        
        # Default sales mapping
        self.sales_mapping = {
            1: "Sales A - Jakarta",
            2: "Sales B - Bandung", 
            3: "Sales C - Surabaya",
            4: "Sales D - Medan",
            5: "Sales E - Makassar"
        }
        
        # Default price stats
        self.price_stats = {
            'min_normalized': -2.0,
            'max_normalized': 2.0,
            'mean_normalized': 0.0,
            'min_real': 10000,
            'max_real': 500000,
            'mean_real': 100000
        }
        
        # Default quantity stats
        self.quantity_stats = {
            'min_normalized': -2.0,
            'max_normalized': 2.0,
            'mean_normalized': 0.0,
            'min_real': 1,
            'max_real': 100,
            'mean_real': 20
        }
    
    def load_original_data(self):
        """Load original data for reference"""
        try:
            original_data_file = Path(__file__).parent.parent.parent / "REKAP_KAS_JAN_DES_Preprocessed.csv"
            if original_data_file.exists():
                self.original_data = pd.read_csv(original_data_file)
            else:
                self.original_data = None
                
        except Exception as e:
            st.warning(f"⚠️ Could not load original data: {e}")
            self.original_data = None
    
    @property
    def unique_products(self):
        """Get unique products as name->id mapping"""
        return self.product_name_to_id
    
    @property
    def unique_customers(self):
        """Get unique customers as name->id mapping"""
        return self.customer_name_to_id
    
    def load_encoders_scalers(self):
        """Load existing encoders and scalers"""
        try:
            if ENCODERS_FILE.exists():
                with open(ENCODERS_FILE, 'rb') as f:
                    self.label_encoders = pickle.load(f)
            
            if SCALERS_FILE.exists():
                with open(SCALERS_FILE, 'rb') as f:
                    self.scaler = pickle.load(f)
                    
        except Exception as e:
            st.warning(f"Tidak dapat memuat encoder/scaler: {e}")
    
    def create_encoders_scalers(self):
        """Create and save encoders and scalers from original data"""
        if self.original_data is None:
            return False
        
        try:
            # Create label encoders for categorical columns
            for col in self.categorical_columns:
                if col in self.original_data.columns:
                    le = LabelEncoder()
                    # Fit on original values (we need to reverse this)
                    unique_vals = self.original_data[col].unique()
                    le.fit(unique_vals)
                    self.label_encoders[col] = le
            
            # Create scaler for numerical features
            numerical_data = self.original_data[self.numerical_columns]
            self.scaler = StandardScaler()
            self.scaler.fit(numerical_data)
            
            # Save encoders and scalers
            self.save_encoders_scalers()
            return True
            
        except Exception as e:
            st.error(f"Error creating encoders/scalers: {e}")
            return False
    
    def save_encoders_scalers(self):
        """Save encoders and scalers to files"""
        try:
            with open(ENCODERS_FILE, 'wb') as f:
                pickle.dump(self.label_encoders, f)
            
            with open(SCALERS_FILE, 'wb') as f:
                pickle.dump(self.scaler, f)
                
        except Exception as e:
            st.error(f"Error saving encoders/scalers: {e}")
    
    def encode_input(self, input_dict):
        """
        Convert real values to encoded/scaled values for model prediction
        """
        try:
            # Create dataframe from input
            df = pd.DataFrame([input_dict])
            
            # For categorical columns, use the encoded values directly
            # (since we're working with already encoded data)
            
            # For numerical columns, we may need to scale
            processed_data = df.copy()
            
            # Convert to the format expected by the model
            feature_data = processed_data[self.feature_columns]
            
            return feature_data
            
        except Exception as e:
            st.error(f"Error encoding input: {e}")
            return None
    
    def decode_output(self, prediction_value):
        """
        Convert scaled prediction back to real value
        """
        # For now, return as is since we need more info about the target scaling
        # In a real implementation, you'd reverse the target scaling here
        return prediction_value
    
    def get_price_range(self):
        """Get price range from original data"""
        if self.original_data is not None:
            min_price = self.original_data['HARGA'].min()
            max_price = self.original_data['HARGA'].max()
            return min_price, max_price
        return -2.0, 2.0  # Default range for normalized data
    
    def get_quantity_stats(self):
        """Get quantity statistics from original data"""
        if self.original_data is not None:
            stats = {
                'min': self.original_data['JML'].min(),
                'max': self.original_data['JML'].max(),
                'mean': self.original_data['JML'].mean(),
                'std': self.original_data['JML'].std()
            }
            return stats
        return {'min': -2, 'max': 2, 'mean': 0, 'std': 1}
    
    def create_sample_data(self, n_samples=100):
        """Create sample data for batch prediction demo"""
        if self.original_data is not None:
            # Sample from original data
            sample = self.original_data.sample(n=min(n_samples, len(self.original_data)))
            return sample[self.feature_columns]
        
        # Create dummy sample data
        np.random.seed(42)
        sample_data = {
            'BULAN': np.random.randint(1, 13, n_samples),
            'HARI': np.random.randint(1, 8, n_samples),
            'NAMA BARANG': np.random.choice(list(self.unique_products.values()), n_samples),
            'NAMA CUSTOMER': np.random.choice(list(self.unique_customers.values()), n_samples),
            'SALES': np.random.randint(1, 6, n_samples),
            'HARGA': np.random.uniform(-1, 1, n_samples)
        }
        
        return pd.DataFrame(sample_data)    
 
    def get_product_name(self, product_id):
        """Convert product ID to readable name"""
        return self.product_id_to_name.get(product_id, f"Produk_ID_{product_id}")
    
    def get_customer_name(self, customer_id):
        """Convert customer ID to readable name"""
        return self.customer_id_to_name.get(customer_id, f"Customer_ID_{customer_id}")
    
    def get_sales_name(self, sales_id):
        """Convert sales ID to readable name"""
        return self.sales_mapping.get(sales_id, f"Sales_{sales_id}")
    
    def normalize_price(self, real_price):
        """Convert real price to normalized value"""
        if not self.price_stats:
            return 0.0
        
        # Simple normalization based on range
        min_real = self.price_stats['min_real']
        max_real = self.price_stats['max_real']
        min_norm = self.price_stats['min_normalized']
        max_norm = self.price_stats['max_normalized']
        
        # Linear scaling
        normalized = min_norm + (real_price - min_real) * (max_norm - min_norm) / (max_real - min_real)
        return np.clip(normalized, min_norm, max_norm)
    
    def denormalize_price(self, normalized_price):
        """Convert normalized price to real value"""
        if not self.price_stats:
            return 100000  # Default price
        
        min_real = self.price_stats['min_real']
        max_real = self.price_stats['max_real']
        min_norm = self.price_stats['min_normalized']
        max_norm = self.price_stats['max_normalized']
        
        # Reverse linear scaling
        real_price = min_real + (normalized_price - min_norm) * (max_real - min_real) / (max_norm - min_norm)
        return max(min_real, min(max_real, real_price))
    
    def denormalize_quantity(self, normalized_quantity):
        """Convert normalized quantity to real value"""
        if not self.quantity_stats:
            return max(1, int(normalized_quantity * 20))  # Default scaling
        
        min_real = self.quantity_stats['min_real']
        max_real = self.quantity_stats['max_real']
        min_norm = self.quantity_stats['min_normalized']
        max_norm = self.quantity_stats['max_normalized']
        
        # Reverse linear scaling
        real_quantity = min_real + (normalized_quantity - min_norm) * (max_real - min_real) / (max_norm - min_norm)
        return max(min_real, int(real_quantity))
    
    def prepare_input_for_model(self, input_dict):
        """Prepare user input for model prediction"""
        # Input dict should contain the encoded values already
        # This method ensures proper format and order
        
        model_input = {}
        for col in self.feature_columns:
            if col in input_dict:
                model_input[col] = input_dict[col]
            else:
                # Set default values if missing
                if col == 'BULAN':
                    model_input[col] = 6  # Mid year
                elif col == 'HARI':
                    model_input[col] = 3  # Mid week
                elif col == 'SALES':
                    model_input[col] = 3  # Default sales
                else:
                    model_input[col] = 0
        
        return model_input
    
    def get_price_range(self):
        """Get price range for input validation"""
        if self.price_stats:
            return self.price_stats['min_normalized'], self.price_stats['max_normalized']
        return -2.0, 2.0
    
    def get_real_price_range(self):
        """Get real price range for user input"""
        if self.price_stats:
            return self.price_stats['min_real'], self.price_stats['max_real']
        return 10000, 500000
    
    def get_quantity_stats(self):
        """Get quantity statistics"""
        return self.quantity_stats
    
    def create_sample_data(self, n_samples=100):
        """Create sample data for batch prediction demo"""
        if self.original_data is not None and len(self.original_data) > 0:
            # Sample from original data
            sample = self.original_data.sample(n=min(n_samples, len(self.original_data)))
            return sample[self.feature_columns]
        
        # Create synthetic sample data
        np.random.seed(42)
        
        # Get available products and customers
        available_products = list(self.product_name_to_id.values())[:10]
        available_customers = list(self.customer_name_to_id.values())[:10]
        
        sample_data = {
            'BULAN': np.random.randint(1, 13, n_samples),
            'HARI': np.random.randint(1, 8, n_samples),
            'NAMA BARANG': np.random.choice(available_products, n_samples),
            'NAMA CUSTOMER': np.random.choice(available_customers, n_samples),
            'SALES': np.random.randint(1, 6, n_samples),
            'HARGA': np.random.uniform(
                self.price_stats.get('min_normalized', -1),
                self.price_stats.get('max_normalized', 1),
                n_samples
            )
        }
        
        return pd.DataFrame(sample_data)
    
    def validate_input_data(self, df):
        """Validate input data format and values"""
        errors = []
        warnings = []
        
        # Check required columns
        missing_cols = [col for col in self.feature_columns if col not in df.columns]
        if missing_cols:
            errors.append(f"Kolom yang hilang: {missing_cols}")
        
        # Check data types and ranges
        if 'BULAN' in df.columns:
            invalid_months = df[(df['BULAN'] < 1) | (df['BULAN'] > 12)]
            if len(invalid_months) > 0:
                errors.append(f"Nilai BULAN tidak valid (harus 1-12): {len(invalid_months)} baris")
        
        if 'HARI' in df.columns:
            invalid_days = df[(df['HARI'] < 1) | (df['HARI'] > 7)]
            if len(invalid_days) > 0:
                errors.append(f"Nilai HARI tidak valid (harus 1-7): {len(invalid_days)} baris")
        
        if 'SALES' in df.columns:
            invalid_sales = df[(df['SALES'] < 1) | (df['SALES'] > 5)]
            if len(invalid_sales) > 0:
                errors.append(f"Nilai SALES tidak valid (harus 1-5): {len(invalid_sales)} baris")
        
        # Check for missing values
        missing_values = df[self.feature_columns].isnull().sum()
        if missing_values.sum() > 0:
            warnings.append(f"Data kosong ditemukan: {missing_values.to_dict()}")
        
        return errors, warnings
    
    def get_feature_descriptions(self):
        """Get descriptions for each feature"""
        descriptions = {
            'BULAN': 'Bulan dalam tahun (1=Januari, 12=Desember)',
            'HARI': 'Hari dalam minggu (1=Senin, 7=Minggu)',
            'NAMA BARANG': 'Kode produk (pilih dari dropdown)',
            'NAMA CUSTOMER': 'Kode customer (pilih dari dropdown)',
            'SALES': 'ID sales person (1-5)',
            'HARGA': 'Harga produk (dalam format terstandarisasi)'
        }
        return descriptions