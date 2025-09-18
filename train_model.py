"""
Script untuk training model Hybrid RF + SVM
Versi Python dari notebook Hybrid_RF_SVM.ipynb
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data():
    """Memuat dan memproses data"""
    print("📊 Memuat data...")
    
    try:
        df = pd.read_csv('REKAP_KAS_JAN_DES_Preprocessed.csv')
        print(f"✅ Data berhasil dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
        
        # Definisi fitur dan target
        X = df[['BULAN', 'HARI', 'NAMA BARANG', 'NAMA CUSTOMER', 'SALES', 'HARGA']]
        y = df['JML']
        
        print(f"📈 Fitur: {X.shape[1]} kolom")
        print(f"🎯 Target: {y.name}")
        
        return X, y
        
    except FileNotFoundError:
        print("❌ File data tidak ditemukan: REKAP_KAS_JAN_DES_Preprocessed.csv")
        raise
    except Exception as e:
        print(f"❌ Error memuat data: {e}")
        raise

def split_and_scale_data(X, y):
    """Split data dan scaling"""
    print("🔄 Memisahkan data training dan testing...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"📚 Data training: {X_train.shape[0]} sampel")
    print(f"🧪 Data testing: {X_test.shape[0]} sampel")
    
    # Scaling
    print("⚖️  Melakukan standardisasi fitur...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_models(X_train_scaled, y_train):
    """Training model RF dan SVM"""
    print("🤖 Memulai training model...")
    
    # Random Forest
    print("🌳 Training Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    print("✅ Random Forest selesai")
    
    # SVM
    print("⚙️  Training SVM...")
    svm_model = SVR(kernel='rbf')
    svm_model.fit(X_train_scaled, y_train)
    print("✅ SVM selesai")
    
    return rf_model, svm_model

def create_hybrid_model(rf_model, svm_model, X_test_scaled, y_test):
    """Membuat model hybrid"""
    print("🔗 Membuat model hybrid...")
    
    # Prediksi dengan model base
    y_pred_rf = rf_model.predict(X_test_scaled)
    y_pred_svm = svm_model.predict(X_test_scaled)
    
    # Gabungkan prediksi
    X_combined = np.column_stack((y_pred_rf, y_pred_svm))
    
    # Training hybrid model
    hybrid_model = LinearRegression()
    hybrid_model.fit(X_combined, y_test)
    
    # Prediksi final
    y_pred_hybrid = hybrid_model.predict(X_combined)
    
    print("✅ Model hybrid selesai")
    
    return hybrid_model, y_pred_hybrid, y_pred_rf, y_pred_svm

def evaluate_model(y_test, y_pred_hybrid):
    """Evaluasi performa model"""
    print("📊 Evaluasi model...")
    
    mse_hybrid = mean_squared_error(y_test, y_pred_hybrid)
    rmse_hybrid = np.sqrt(mse_hybrid)
    r2_hybrid = r2_score(y_test, y_pred_hybrid)
    
    print(f"📈 Mean Squared Error: {mse_hybrid:.6f}")
    print(f"📈 Root Mean Squared Error: {rmse_hybrid:.6f}")
    print(f"📈 R² Score: {r2_hybrid:.6f}")
    
    return {
        'mse': mse_hybrid,
        'rmse': rmse_hybrid,
        'r2': r2_hybrid
    }

def save_models(rf_model, svm_model, hybrid_model, scaler, performance_metrics):
    """Simpan model dan komponen"""
    print("💾 Menyimpan model...")
    
    # Simpan komponen model
    model_components = {
        'rf_model': rf_model,
        'svm_model': svm_model,
        'hybrid_model': hybrid_model,
        'scaler': scaler,
        'feature_columns': ['BULAN', 'HARI', 'NAMA BARANG', 'NAMA CUSTOMER', 'SALES', 'HARGA'],
        'target_column': 'JML'
    }
    
    with open('hybrid_rf_svm_model.pkl', 'wb') as f:
        pickle.dump(model_components, f)
    
    print("✅ Model disimpan: hybrid_rf_svm_model.pkl")
    
    # Simpan performa
    with open('model_performance.pkl', 'wb') as f:
        pickle.dump(performance_metrics, f)
    
    print("✅ Performa disimpan: model_performance.pkl")

def main():
    """Fungsi utama training"""
    print("=" * 60)
    print("🚀 HYBRID RF + SVM MODEL TRAINING")
    print("=" * 60)
    
    try:
        # 1. Load dan preprocess data
        X, y = load_and_preprocess_data()
        
        # 2. Split dan scale data
        X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale_data(X, y)
        
        # 3. Training model base
        rf_model, svm_model = train_models(X_train_scaled, y_train)
        
        # 4. Buat hybrid model
        hybrid_model, y_pred_hybrid, y_pred_rf, y_pred_svm = create_hybrid_model(
            rf_model, svm_model, X_test_scaled, y_test
        )
        
        # 5. Evaluasi
        performance_metrics = evaluate_model(y_test, y_pred_hybrid)
        
        # 6. Simpan model
        save_models(rf_model, svm_model, hybrid_model, scaler, performance_metrics)
        
        print("\n" + "=" * 60)
        print("🎉 TRAINING SELESAI!")
        print("✅ Model siap digunakan untuk prediksi")
        print("🌐 Jalankan aplikasi Streamlit dengan: streamlit run app/main.py")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        raise

if __name__ == "__main__":
    main()