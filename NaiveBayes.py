# =============================================================================
# ALGORITMA NAIVE BAYES UNTUK PREDIKSI
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load_sample_data():
    """Membuat sample data untuk testing"""
    data = {
        'Jenis_Kelamin': ['Laki-laki', 'Perempuan', 'Laki-laki', 'Perempuan', 'Laki-laki', 
                         'Perempuan', 'Laki-laki', 'Perempuan', 'Laki-laki', 'Perempuan'],
        'Usia': [25, 30, 35, 28, 40, 32, 29, 31, 36, 27],
        'Profesi': ['Pegawai', 'Wiraswasta', 'Pegawai', 'Profesional', 'Wiraswasta',
                   'Pegawai', 'Profesional', 'Wiraswasta', 'Pegawai', 'Profesional'],
        'Status_Pernikahan': ['Menikah', 'Belum Menikah', 'Menikah', 'Belum Menikah', 'Menikah',
                             'Belum Menikah', 'Menikah', 'Belum Menikah', 'Menikah', 'Belum Menikah'],
        'Tipe_Residen': ['Urban', 'Suburban', 'Urban', 'Rural', 'Suburban',
                        'Urban', 'Rural', 'Suburban', 'Urban', 'Rural'],
        'Pengeluaran_Bulanan': [5000000, 7500000, 6000000, 8000000, 5500000,
                              7000000, 6500000, 7200000, 5800000, 7800000],
        'Skor_Kepuasan_Hidup': [7, 8, 6, 9, 7, 8, 6, 9, 7, 8],
        'Target_Kepuasan': ['Tinggi', 'Tinggi', 'Rendah', 'Tinggi', 'Rendah',
                           'Tinggi', 'Rendah', 'Tinggi', 'Rendah', 'Tinggi']
    }
    return pd.DataFrame(data)

def prepare_data_for_ml(df):
    """Mempersiapkan data untuk machine learning"""
    print("Mempersiapkan data untuk machine learning...")
    
    # Memilih fitur
    features = df[[
        'Jenis_Kelamin', 'Usia', 'Profesi', 'Status_Pernikahan', 
        'Tipe_Residen', 'Pengeluaran_Bulanan', 'Skor_Kepuasan_Hidup'
    ]].copy()
    
    # Memisahkan target
    target = df['Target_Kepuasan'].copy()
    
    # Label encoding untuk fitur kategorikal
    label_encoders = {}
    categorical_columns = ['Jenis_Kelamin', 'Profesi', 'Status_Pernikahan', 'Tipe_Residen']
    
    for column in categorical_columns:
        le = LabelEncoder()
        features[column] = le.fit_transform(features[column].astype(str))
        label_encoders[column] = le
        print(f"Encoded {column}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # Label encoding untuk target
    target_encoder = LabelEncoder()
    target_encoded = target_encoder.fit_transform(target)
    print(f"Encoded target: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")
    
    return features, target_encoded, label_encoders, target_encoder

def train_naive_bayes(features, target):
    """Melatih model Naive Bayes"""
    print("\nMelatih model Naive Bayes...")
    
    # Split data training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.3, random_state=42, stratify=target
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    
    # Train Naive Bayes model
    model = GaussianNB()
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAkurasi Model: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Rendah', 'Tinggi']))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    return model, X_test, y_test, y_pred

def make_prediction(model, label_encoders, target_encoder):
    """Membuat prediksi baru"""
    print("\n" + "="*50)
    print("MEMBUAT PREDIKSI BARU")
    print("="*50)
    
    # Sample data untuk prediksi
    new_data = {
        'Jenis_Kelamin': 'Laki-laki',
        'Usia': 33,
        'Profesi': 'Pegawai',
        'Status_Pernikahan': 'Menikah',
        'Tipe_Residen': 'Urban',
        'Pengeluaran_Bulanan': 6200000,
        'Skor_Kepuasan_Hidup': 7
    }
    
    print("Data untuk prediksi:")
    for key, value in new_data.items():
        print(f"  {key}: {value}")
    
    # Preprocess new data
    new_df = pd.DataFrame([new_data])
    
    # Encode categorical features
    for column in ['Jenis_Kelamin', 'Profesi', 'Status_Pernikahan', 'Tipe_Residen']:
        le = label_encoders[column]
        # Handle unseen labels
        if new_data[column] in le.classes_:
            new_df[column] = le.transform([new_data[column]])[0]
        else:
            # Default to first class if unseen
            new_df[column] = 0
            print(f"Warning: Kategori '{new_data[column]}' tidak dikenali untuk '{column}'")
    
    # Make prediction
    prediction_encoded = model.predict(new_df)
    prediction_proba = model.predict_proba(new_df)
    
    # Decode prediction
    prediction_original = target_encoder.inverse_transform(prediction_encoded)[0]
    
    print(f"\nHasil Prediksi: {prediction_original}")
    print(f"Probabilitas: {prediction_proba[0]}")
    print(f"  - Probabilitas Rendah: {prediction_proba[0][0]:.4f}")
    print(f"  - Probabilitas Tinggi: {prediction_proba[0][1]:.4f}")
    
    return prediction_original, prediction_proba

def main():
    """Fungsi utama untuk menjalankan algoritma Naive Bayes"""
    print("== ALGORITMA NAIVE BAYES UNTUK PREDIKSI ==")
    print("MENJALANKAN ALGORITMA NAIVE BAYES...")
    
    try:
        # Load data
        df = load_sample_data()
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        print("\nSample data:")
        print(df.head())
        
        # Prepare data for ML
        features, target, label_encoders, target_encoder = prepare_data_for_ml(df)
        
        # Train model
        model, X_test, y_test, y_pred = train_naive_bayes(features, target)
        
        # Make prediction
        prediction, probabilities = make_prediction(model, label_encoders, target_encoder)
        
        results = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'prediction': prediction,
            'probabilities': probabilities,
            'label_encoders': label_encoders,
            'target_encoder': target_encoder
        }
        
        print("\n" + "="*50)
        print("ALGORITMA BERHASIL DIJALANKAN!")
        print("="*50)
        
        return results
        
    except Exception as e:
        print(f"\nERROR: Terjadi kesalahan dalam menjalankan algoritma")
        print(f"Detail error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

# Main execution
if __name__ == "__main__":
    # Menjalankan algoritma Naive Bayes
    nb_results = main()
    
    if nb_results:
        print(f"\nRingkasan Hasil:")
        print(f"- Akurasi Model: {nb_results['accuracy']:.4f}")
        print(f"- Prediksi Contoh: {nb_results['prediction']}")
        print(f"- Model siap digunakan untuk prediksi lebih lanjut")
    else:
        print("\nAlgoritma gagal dijalankan. Silakan periksa kode dan data Anda.")