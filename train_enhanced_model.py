"""
Enhanced training script for Hybrid RF + SVM with proper encoding/decoding
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class EnhancedModelTrainer:
    """
    Enhanced trainer that creates proper encoders for real-world usage
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self.feature_columns = ['BULAN', 'HARI', 'NAMA BARANG', 'NAMA CUSTOMER', 'SALES', 'HARGA']
        self.categorical_columns = ['NAMA BARANG', 'NAMA CUSTOMER']
        self.numerical_columns = ['BULAN', 'HARI', 'SALES', 'HARGA']
        
        # Create sample mappings for demo (in real scenario, use actual data)
        self.create_sample_mappings()
    
    def create_sample_mappings(self):
        """Create sample product and customer mappings for demo"""
        
        # Sample product names (in real scenario, load from database)
        self.product_names = {
            f"Produk_{i+1:03d}": 1000 + i for i in range(100)
        }
        
        # Sample customer names (in real scenario, load from database)
        self.customer_names = {
            f"Customer_{i+1:03d}": 100 + i for i in range(50)
        }
        
        # Sales person mapping
        self.sales_mapping = {
            1: "Sales A - Jakarta",
            2: "Sales B - Bandung", 
            3: "Sales C - Surabaya",
            4: "Sales D - Medan",
            5: "Sales E - Makassar"
        }
    
    def load_and_prepare_data(self):
        """Load and prepare data with proper encoding"""
        print("📊 Memuat dan mempersiapkan data...")
        
        try:
            # Load preprocessed data
            df = pd.read_csv('REKAP_KAS_JAN_DES_Preprocessed.csv')
            print(f"✅ Data berhasil dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
            
            # For demo purposes, we'll work with the already encoded data
            # but create reverse mappings for user-friendly interface
            
            # Prepare features and target
            X = df[self.feature_columns].copy()
            y = df['JML'].copy()
            
            # Create sample real-world data for demonstration
            self.create_sample_real_data(X, y)
            
            return X, y
            
        except FileNotFoundError:
            print("❌ File data tidak ditemukan: REKAP_KAS_JAN_DES_Preprocessed.csv")
            raise
    
    def create_sample_real_data(self, X, y):
        """Create sample real-world data mappings"""
        
        # Create reverse mappings for products and customers
        unique_products = sorted(X['NAMA BARANG'].unique())
        unique_customers = sorted(X['NAMA CUSTOMER'].unique())
        
        # Map encoded values to real names
        self.product_id_to_name = {}
        self.product_name_to_id = {}
        
        for i, encoded_id in enumerate(unique_products[:len(self.product_names)]):
            product_name = list(self.product_names.keys())[i % len(self.product_names)]
            self.product_id_to_name[encoded_id] = product_name
            self.product_name_to_id[product_name] = encoded_id
        
        self.customer_id_to_name = {}
        self.customer_name_to_id = {}
        
        for i, encoded_id in enumerate(unique_customers[:len(self.customer_names)]):
            customer_name = list(self.customer_names.keys())[i % len(self.customer_names)]
            self.customer_id_to_name[encoded_id] = customer_name
            self.customer_name_to_id[customer_name] = encoded_id
        
        # Create price mapping (denormalize for user input)
        self.price_stats = {
            'min_normalized': X['HARGA'].min(),
            'max_normalized': X['HARGA'].max(),
            'mean_normalized': X['HARGA'].mean(),
            'std_normalized': X['HARGA'].std(),
            # Simulate real price range
            'min_real': 10000,  # 10k IDR
            'max_real': 500000,  # 500k IDR
            'mean_real': 100000,  # 100k IDR
        }
        
        # Create quantity mapping (denormalize target)
        self.quantity_stats = {
            'min_normalized': y.min(),
            'max_normalized': y.max(),
            'mean_normalized': y.mean(),
            'std_normalized': y.std(),
            # Simulate real quantity range
            'min_real': 1,
            'max_real': 100,
            'mean_real': 20,
        }
    
    def train_models(self, X, y):
        """Train the hybrid model"""
        print("🤖 Memulai training model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"📚 Data training: {X_train.shape[0]} sampel")
        print(f"🧪 Data testing: {X_test.shape[0]} sampel")
        
        # Scale features (data already scaled, but we keep the scaler for consistency)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train Random Forest
        print("🌳 Training Random Forest...")
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train_scaled, y_train)
        
        # Train SVM
        print("⚙️ Training SVM...")
        svm_model = SVR(kernel='rbf')
        svm_model.fit(X_train_scaled, y_train)
        
        # Create hybrid model
        print("🔗 Membuat model hybrid...")
        y_pred_rf = rf_model.predict(X_test_scaled)
        y_pred_svm = svm_model.predict(X_test_scaled)
        
        X_combined = np.column_stack((y_pred_rf, y_pred_svm))
        hybrid_model = LinearRegression()
        hybrid_model.fit(X_combined, y_test)
        
        # Final predictions
        y_pred_hybrid = hybrid_model.predict(X_combined)
        
        # Evaluate model
        performance = self.evaluate_model(y_test, y_pred_hybrid, y_pred_rf, y_pred_svm)
        
        return rf_model, svm_model, hybrid_model, performance
    
    def evaluate_model(self, y_test, y_pred_hybrid, y_pred_rf, y_pred_svm):
        """Evaluate model performance"""
        print("📊 Evaluasi model...")
        
        # Hybrid model metrics
        mse_hybrid = mean_squared_error(y_test, y_pred_hybrid)
        rmse_hybrid = np.sqrt(mse_hybrid)
        r2_hybrid = r2_score(y_test, y_pred_hybrid)
        
        # Individual model metrics
        mse_rf = mean_squared_error(y_test, y_pred_rf)
        r2_rf = r2_score(y_test, y_pred_rf)
        
        mse_svm = mean_squared_error(y_test, y_pred_svm)
        r2_svm = r2_score(y_test, y_pred_svm)
        
        performance = {
            'hybrid': {
                'mse': mse_hybrid,
                'rmse': rmse_hybrid,
                'r2': r2_hybrid
            },
            'rf': {
                'mse': mse_rf,
                'r2': r2_rf
            },
            'svm': {
                'mse': mse_svm,
                'r2': r2_svm
            }
        }
        
        print(f"📈 Hybrid - MSE: {mse_hybrid:.6f}, RMSE: {rmse_hybrid:.6f}, R²: {r2_hybrid:.6f}")
        print(f"📈 RF - MSE: {mse_rf:.6f}, R²: {r2_rf:.6f}")
        print(f"📈 SVM - MSE: {mse_svm:.6f}, R²: {r2_svm:.6f}")
        
        return performance
    
    def save_models_and_mappings(self, rf_model, svm_model, hybrid_model, performance):
        """Save models and all necessary mappings"""
        print("💾 Menyimpan model dan mappings...")
        
        # Create models directory
        import os
        os.makedirs('app/models', exist_ok=True)
        os.makedirs('app/data', exist_ok=True)
        
        # Save main model components
        model_components = {
            'rf_model': rf_model,
            'svm_model': svm_model,
            'hybrid_model': hybrid_model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'target_column': 'JML'
        }
        
        with open('app/models/hybrid_rf_svm_model.pkl', 'wb') as f:
            pickle.dump(model_components, f)
        
        # Save performance metrics
        with open('app/models/model_performance.pkl', 'wb') as f:
            pickle.dump(performance, f)
        
        # Save mappings for real-world interface
        mappings = {
            'product_id_to_name': self.product_id_to_name,
            'product_name_to_id': self.product_name_to_id,
            'customer_id_to_name': self.customer_id_to_name,
            'customer_name_to_id': self.customer_name_to_id,
            'sales_mapping': self.sales_mapping,
            'price_stats': self.price_stats,
            'quantity_stats': self.quantity_stats
        }
        
        with open('app/models/data_mappings.pkl', 'wb') as f:
            pickle.dump(mappings, f)
        
        # Create sample data for templates
        sample_data = self.create_sample_template_data()
        sample_data.to_csv('app/data/sample_data.csv', index=False)
        
        print("✅ Model disimpan: app/models/hybrid_rf_svm_model.pkl")
        print("✅ Performa disimpan: app/models/model_performance.pkl")
        print("✅ Mappings disimpan: app/models/data_mappings.pkl")
        print("✅ Sample data disimpan: app/data/sample_data.csv")
    
    def create_sample_template_data(self):
        """Create sample data for CSV templates"""
        
        # Get some sample mappings
        sample_products = list(self.product_name_to_id.items())[:5]
        sample_customers = list(self.customer_name_to_id.items())[:5]
        
        template_data = []
        
        for i in range(10):
            product_name, product_id = sample_products[i % len(sample_products)]
            customer_name, customer_id = sample_customers[i % len(sample_customers)]
            
            template_data.append({
                'BULAN': (i % 12) + 1,
                'HARI': (i % 7) + 1,
                'NAMA BARANG': product_id,
                'NAMA CUSTOMER': customer_id,
                'SALES': (i % 5) + 1,
                'HARGA': np.random.uniform(self.price_stats['min_normalized'], 
                                         self.price_stats['max_normalized']),
                'NAMA_BARANG_REAL': product_name,
                'NAMA_CUSTOMER_REAL': customer_name,
                'HARGA_REAL': np.random.uniform(50000, 200000)  # Sample real prices
            })
        
        return pd.DataFrame(template_data)
    
    def run_training(self):
        """Main training pipeline"""
        print("=" * 60)
        print("🚀 ENHANCED HYBRID RF + SVM MODEL TRAINING")
        print("=" * 60)
        
        try:
            # Load and prepare data
            X, y = self.load_and_prepare_data()
            
            # Train models
            rf_model, svm_model, hybrid_model, performance = self.train_models(X, y)
            
            # Save everything
            self.save_models_and_mappings(rf_model, svm_model, hybrid_model, performance)
            
            print("\n" + "=" * 60)
            print("🎉 TRAINING SELESAI!")
            print("✅ Model siap digunakan dengan interface user-friendly")
            print("🌐 Jalankan aplikasi: streamlit run app/main.py")
            print("=" * 60)
            
            return True
            
        except Exception as e:
            print(f"\n❌ Error during training: {e}")
            return False

def main():
    """Main function"""
    trainer = EnhancedModelTrainer()
    success = trainer.run_training()
    
    if success:
        print("\n🎯 Next Steps:")
        print("1. cd app")
        print("2. streamlit run main.py")
        print("3. Enjoy the enhanced user-friendly interface!")
    else:
        print("\n❌ Training failed. Please check the error messages above.")

if __name__ == "__main__":
    main()