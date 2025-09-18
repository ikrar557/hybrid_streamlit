# Aplikasi Prediksi Penjualan Hybrid RF + SVM

Aplikasi web berbasis Streamlit untuk prediksi penjualan menggunakan model Hybrid Random Forest + Support Vector Machine.

## Fitur Utama

### 🎯 Prediksi Tunggal
- Input manual untuk prediksi satu produk
- Hasil prediksi dari 3 model (RF, SVM, Hybrid)
- Interpretasi bisnis dan rekomendasi

### 📊 Prediksi Batch
- Upload file CSV untuk prediksi massal
- Template CSV tersedia untuk download
- Visualisasi distribusi hasil prediksi
- Export hasil ke CSV

### 📈 Analisis Tren
- Simulasi tren penjualan bulanan
- Analisis pola penjualan per hari
- Insight bisnis untuk optimasi strategi
- Visualisasi interaktif dengan Plotly

### ℹ️ Informasi Model
- Penjelasan arsitektur model
- Performa dan metrik evaluasi
- Use cases dan limitasi
- Panduan maintenance

## Instalasi dan Menjalankan

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Pastikan model sudah dilatih:**
   - Jalankan notebook `Hybrid_RF_SVM.ipynb` terlebih dahulu
   - File `hybrid_rf_svm_model.pkl` harus tersedia di direktori parent

3. **Jalankan aplikasi:**
   ```bash
   streamlit run main.py
   ```

4. **Akses aplikasi:**
   - Buka browser dan kunjungi `http://localhost:8501`

## Struktur Input Data

Model memerlukan 6 fitur input:

| Kolom | Deskripsi | Tipe | Range |
|-------|-----------|------|-------|
| BULAN | Bulan dalam tahun | Integer | 1-12 |
| HARI | Hari dalam minggu | Integer | 1-7 |
| NAMA BARANG | Kode produk (encoded) | Integer | Varies |
| NAMA CUSTOMER | Kode customer (encoded) | Integer | Varies |
| SALES | ID sales person | Integer | 1-5 |
| HARGA | Harga terstandarisasi | Float | Standardized |

## Interpretasi Hasil

- **Prediksi Hybrid**: Hasil final dari kombinasi RF + SVM
- **Prediksi RF**: Hasil dari Random Forest
- **Prediksi SVM**: Hasil dari Support Vector Machine

Nilai prediksi dalam format terstandarisasi. Untuk interpretasi bisnis, gunakan fitur analisis yang tersedia dalam aplikasi.

## Teknologi yang Digunakan

- **Streamlit**: Framework web app
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing
- **Scikit-learn**: Machine learning models
- **Plotly**: Interactive visualizations
- **Pickle**: Model serialization

## Kontribusi

Untuk pengembangan lebih lanjut:
1. Fork repository
2. Buat feature branch
3. Commit changes
4. Push ke branch
5. Create Pull Request

## Lisensi

MIT License - Silakan gunakan untuk keperluan komersial dan non-komersial.