"""
Script untuk menjalankan training model dan menyimpan file yang diperlukan
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

def train_and_save_model():
    """
    Melatih model hybrid RF+SVM dan menyimpan komponen yang diperlukan
    """
    print("Memuat data...")
    df = pd.read_csv('REKAP_KAS_JAN_DES_Preprocessed.csv')
    
    # Prepare features and target
    X = df[['BULAN', 'HARI', 'NAMA BARANG', 'NAMA CUSTOMER', 'SALES', 'HARGA']]
    y = df['JML']
    
    print("Membagi data training dan testing...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    print("Melakukan scaling data...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    print("Melatih Random Forest...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    y_pred_rf = rf_model.predict(X_test_scaled)
    
    # Train SVM
    print("Melatih SVM...")
    svm_model = SVR(kernel='rbf')
    svm_model.fit(X_train_scaled, y_train)
    y_pred_svm = svm_model.predict(X_test_scaled)
    
    # Train Hybrid Model
    print("Melatih Hybrid Model...")
    X_combined = np.column_stack((y_pred_rf, y_pred_svm))
    hybrid_model = LinearRegression()
    hybrid_model.fit(X_combined, y_test)
    y_pred_hybrid = hybrid_model.predict(X_combined)
    
    # Calculate performance metrics
    mse_hybrid = mean_squared_error(y_test, y_pred_hybrid)
    rmse_hybrid = np.sqrt(mse_hybrid)
    r2_hybrid = r2_score(y_test, y_pred_hybrid)
    
    print(f"Performance Metrics:")
    print(f"MSE: {mse_hybrid:.6f}")
    print(f"RMSE: {rmse_hybrid:.6f}")
    print(f"R²: {r2_hybrid:.6f}")
    
    # Save model components
    print("Menyimpan komponen model...")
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
    
    # Save performance metrics
    performance_metrics = {
        'mse': mse_hybrid,
        'rmse': rmse_hybrid,
        'r2': r2_hybrid
    }
    
    with open('model_performance.pkl', 'wb') as f:
        pickle.dump(performance_metrics, f)
    
    print("✅ Model berhasil disimpan!")
    print("File yang dibuat:")
    print("- hybrid_rf_svm_model.pkl")
    print("- model_performance.pkl")
    
    return model_components, performance_metrics

if __name__ == "__main__":
    train_and_save_model()