#!/usr/bin/env python3
"""
Script untuk menjalankan training model dan aplikasi Streamlit
"""

import subprocess
import sys
import os
from pathlib import Path

def run_training():
    """Menjalankan training model dari notebook"""
    print("🚀 Memulai training model...")
    
    try:
        # Convert notebook to Python script and run
        result = subprocess.run([
            'jupyter', 'nbconvert', '--to', 'python', '--execute', 
            'Hybrid_RF_SVM.ipynb', '--output', 'temp_training'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Training model berhasil!")
            # Clean up temporary file
            if os.path.exists('temp_training.py'):
                os.remove('temp_training.py')
        else:
            print("❌ Training gagal:")
            print(result.stderr)
            return False
            
    except FileNotFoundError:
        print("⚠️  Jupyter tidak ditemukan. Mencoba menjalankan dengan Python...")
        
        # Alternative: run Python script directly if available
        if os.path.exists('run_training.py'):
            result = subprocess.run([sys.executable, 'run_training.py'], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print("✅ Training model berhasil!")
            else:
                print("❌ Training gagal:")
                print(result.stderr)
                return False
        else:
            print("❌ File training tidak ditemukan. Jalankan notebook secara manual.")
            return False
    
    return True

def check_model_files():
    """Cek apakah file model sudah tersedia"""
    model_file = Path('hybrid_rf_svm_model.pkl')
    performance_file = Path('model_performance.pkl')
    
    if model_file.exists() and performance_file.exists():
        print("✅ File model ditemukan!")
        return True
    else:
        print("⚠️  File model tidak ditemukan.")
        return False

def run_streamlit():
    """Menjalankan aplikasi Streamlit"""
    print("🌐 Memulai aplikasi Streamlit...")
    
    try:
        os.chdir('app')
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', 'main.py'])
    except KeyboardInterrupt:
        print("\n👋 Aplikasi dihentikan oleh user.")
    except Exception as e:
        print(f"❌ Error menjalankan Streamlit: {e}")

def main():
    """Fungsi utama"""
    print("=" * 50)
    print("🤖 HYBRID RF + SVM SALES PREDICTION")
    print("=" * 50)
    
    # Cek apakah model sudah ada
    if not check_model_files():
        print("\n📚 Model belum tersedia. Memulai training...")
        if not run_training():
            print("❌ Training gagal. Silakan jalankan notebook secara manual.")
            return
    
    print("\n🎯 Semua file model tersedia!")
    print("🚀 Memulai aplikasi Streamlit...")
    print("\n📝 Instruksi:")
    print("1. Aplikasi akan terbuka di browser")
    print("2. Gunakan sidebar untuk navigasi")
    print("3. Tekan Ctrl+C untuk menghentikan")
    print("\n" + "=" * 50)
    
    run_streamlit()

if __name__ == "__main__":
    main()