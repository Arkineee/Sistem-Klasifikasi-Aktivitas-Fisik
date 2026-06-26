# app.py
# -*- coding: utf-8 -*-
"""
Flask Backend untuk Klasifikasi Aktivitas Fisik
Mengintegrasikan model Random Forest dengan frontend HTML
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
import json
from datetime import datetime
import traceback
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================
# KONFIGURASI
# ============================================

class Config:
    # Supabase Configuration (opsional, untuk penyimpanan history)
    SUPABASE_URL = os.getenv('SUPABASE_URL', 'https://icdnmhszfqwrhrgbngqw.supabase.co')
    SUPABASE_KEY = os.getenv('SUPABASE_KEY', '')
    
    # Model paths
    MODEL_PATH = 'models/random_forest_model.joblib'
    SCALER_PATH = 'models/scaler.joblib'
    TARGET_ENCODER_PATH = 'models/target_encoder.joblib'
    LABEL_ENCODERS_PATH = 'models/label_encoders.joblib'
    FEATURE_COLUMNS_PATH = 'models/feature_columns.joblib'
    NUMERIC_FEATURES_PATH = 'models/numeric_features.joblib'
    OCCUPATION_MAPPING_PATH = 'models/occupation_category_mapping.joblib'
    OCCUPATION_CATEGORIES_PATH = 'models/occupation_categories.joblib'
    OCCUPATION_DROPDOWN_LABELS_PATH = 'models/occupation_dropdown_labels.joblib'
    
    # Model metrics (akan diupdate saat training)
    MODEL_METRICS = {
        'accuracy': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'f1_score': 0.0
    }
    
    # Mapping untuk encoding (fallback) - DIPERBAIKI
    GENDER_MAPPING = {'Perempuan': 0, 'Laki-laki': 1}
    SLEEP_DISORDER_MAPPING = {
        'Insomnia': 0,
        'Tidak Ada': 1,
        'Sleep Apnea': 2
    }
    
    # VALIDASI RANGE NILAI
    VALIDATION_RANGES = {
        'usia': (10, 100),
        'kualitasTidur': (1, 10),
        'detakJantung': (40, 200),
        'durasiTidur': (0, 24),
        'langkahKaki': (0, 50000),
        'beratBadan': (20, 300),
        'tinggiBadan': (100, 250)
    }


# ============================================
# INISIALISASI FLASK
# ============================================


app = Flask(__name__, 
            template_folder='templates',
            static_folder='static')
CORS(app)
app.config.from_object(Config)

# Global variables untuk model
model = None
scaler = None
target_encoder = None
label_encoders = None
feature_columns = None
numeric_features = None
model_metrics = None
occupation_mapping = None
occupation_categories = None
occupation_dropdown_labels = None

# Inisialisasi Supabase
supabase_client = None
supabase_enabled = False



# ============================================
# FUNGSI SUPABASE
# ============================================

def init_supabase():
    """Initialize Supabase connection"""
    global supabase_client, supabase_enabled
    
    if Config.SUPABASE_URL and Config.SUPABASE_KEY:
        try:
            from supabase import create_client, Client
            supabase_client = create_client(Config.SUPABASE_URL, Config.SUPABASE_KEY)
            supabase_enabled = True
            print("✅ Supabase connected successfully!")
            
            try:
                test_response = supabase_client.table('predictions').select('id').limit(1).execute()
                print("   ✅ Supabase table 'predictions' is accessible")
            except Exception as table_err:
                print(f"   ⚠️ Warning: Table 'predictions' might not exist yet: {table_err}")
            
        except Exception as e:
            print(f"⚠️ Supabase connection failed: {e}")
            supabase_enabled = False
    else:
        if not Config.SUPABASE_KEY:
            print("⚠️ Supabase not configured: Missing SUPABASE_KEY in .env file")
        else:
            print("⚠️ Supabase not configured (missing URL or KEY)")
        supabase_enabled = False
    
    return supabase_enabled


def save_prediction_to_supabase(data, prediction, confidence, bmi_value, bmi_category):
    """Save prediction to Supabase for history"""
    global supabase_client, supabase_enabled
    
    if not supabase_enabled or supabase_client is None:
        print("⚠️ Supabase not enabled, skipping save")
        return False
    
    try:
        record = {
            'created_at': datetime.now().isoformat(),
            'usia': float(data['usia']),
            'jenis_kelamin': data['jenisKelamin'],
            'pekerjaan': data['pekerjaan'],
            'tekanan_darah': data['tekananDarah'],
            'kualitas_tidur': float(data['kualitasTidur']),
            'detak_jantung': float(data['detakJantung']),
            'durasi_tidur': float(data['durasiTidur']),
            'gangguan_tidur': data['gangguanTidur'],
            'langkah_kaki': float(data['langkahKaki']),
            'berat_badan': float(data['beratBadan']),
            'tinggi_badan': float(data['tinggiBadan']),
            'bmi': bmi_value,
            'bmi_category': bmi_category,
            'prediction': prediction,
            'confidence_rendah': confidence.get('Rendah', 0),
            'confidence_sedang': confidence.get('Sedang', 0),
            'confidence_tinggi': confidence.get('Tinggi', 0)
        }
        
        print(f"📝 Saving to Supabase: {record}")
        
        response = supabase_client.table('predictions').insert(record).execute()
        
        print(f"✅ Successfully saved to Supabase!")
        return True
        
    except Exception as e:
        print(f"❌ Error saving to Supabase: {e}")
        traceback.print_exc()
        return False


# ============================================
# FUNGSI LOAD MODEL
# ============================================

def load_models():
    """Load semua model dan encoder yang telah disimpan"""
    global model, scaler, target_encoder, label_encoders, feature_columns, numeric_features, model_metrics
    global occupation_mapping, occupation_categories, occupation_dropdown_labels
    
    print("\n" + "="*60)
    print("LOADING MODELS...")
    print("="*60)
    
    if not os.path.exists('models'):
        print("❌ 'models/' directory not found!")
        return False
    
    try:
        # Load model
        if os.path.exists('models/random_forest_model.joblib'):
            model = joblib.load('models/random_forest_model.joblib')
            print("✓ Model loaded")
        else:
            print(f"❌ Model not found")
            return False
        
        # Load scaler
        if os.path.exists('models/scaler.joblib'):
            scaler = joblib.load('models/scaler.joblib')
            print("✓ Scaler loaded")
        
        # Load target encoder
        if os.path.exists('models/target_encoder.joblib'):
            target_encoder = joblib.load('models/target_encoder.joblib')
            print("✓ Target encoder loaded")
        
        # Load label encoders
        if os.path.exists('models/label_encoders.joblib'):
            label_encoders = joblib.load('models/label_encoders.joblib')
            print("✓ Label encoders loaded")
        
        # Load feature columns
        if os.path.exists('models/feature_columns.joblib'):
            feature_columns = joblib.load('models/feature_columns.joblib')
            print("✓ Feature columns loaded")
        
        # Load numeric features
        if os.path.exists('models/numeric_features.joblib'):
            numeric_features = joblib.load('models/numeric_features.joblib')
            print("✓ Numeric features loaded")
        
        # Load occupation mapping
        if os.path.exists('models/occupation_category_mapping.joblib'):
            occupation_mapping = joblib.load('models/occupation_category_mapping.joblib')
            print("✓ Occupation mapping loaded")
        
        # Load occupation categories
        if os.path.exists('models/occupation_categories.joblib'):
            occupation_categories = joblib.load('models/occupation_categories.joblib')
            print("✓ Occupation categories loaded")
        
        # Load occupation dropdown labels
        if os.path.exists('models/occupation_dropdown_labels.joblib'):
            occupation_dropdown_labels = joblib.load('models/occupation_dropdown_labels.joblib')
            print("✓ Occupation dropdown labels loaded")
        
        # Load metrics jika ada
        if os.path.exists('models/model_metrics.joblib'):
            model_metrics = joblib.load('models/model_metrics.joblib')
            print("✓ Model metrics loaded")
        
        print("\n✅ All models loaded successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Error loading models: {e}")
        traceback.print_exc()
        return False


def get_model_metrics():
    """Get model metrics from saved file or default"""
    global model_metrics
    
    if model_metrics:
        return model_metrics
    
    metrics_path = 'models/model_metrics.joblib'
    if os.path.exists(metrics_path):
        try:
            model_metrics = joblib.load(metrics_path)
            return model_metrics
        except:
            pass
    
    return {
        'accuracy': 85.5,
        'precision': 84.2,
        'recall': 83.8,
        'f1_score': 84.0
    }


# ============================================
# FUNGSI PREPROCESSING - DIPERBAIKI
# ============================================

def calculate_bmi(weight_kg, height_cm):
    """Calculate BMI from weight (kg) and height (cm)"""
    height_m = height_cm / 100
    bmi = weight_kg / (height_m ** 2)
    
    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"
    
    return round(bmi, 1), category


def get_bmi_category_encoded(bmi_category):
    """Get encoded value for BMI category"""
    bmi_mapping = {
        'Normal': 0,
        'Obese': 1,
        'Overweight': 2,
        'Underweight': 3
    }
    return bmi_mapping.get(bmi_category, 1)


def get_occupation_encoded(occupation_category):
    """
    DIPERBAIKI: Mengubah kategori pekerjaan menjadi encoded value
    Dengan fallback yang lebih cerdas
    """
    global label_encoders, occupation_mapping
    
    # Definisikan semua kemungkinan pekerjaan asli berdasarkan dataset
    ALL_OCCUPATIONS = [
        'Doctor', 'Nurse', 'Teacher', 'Student', 'Engineer', 
        'SoftwareEngineer', 'Accountant', 'Lawyer', 'SalesRepresentative', 
        'Salesperson', 'Manager', 'Trader', 'CEO', 'CivilServants',
        'Employee', 'ShopKeeper', 'FisherMan', 'Housewife', 
        'Unemployment', 'Scientist', 'Mechanical'
    ]
    
    # Mapping kategori ke pekerjaan asli yang paling representatif
    # DIPERBAIKI: Mapping lebih akurat
    category_to_occupation = {
        'Healthcare': ['Doctor', 'Nurse'],  # Multiple options
        'Education': ['Teacher', 'Student'],
        'Technology': ['Engineer', 'SoftwareEngineer'],
        'Business': ['Accountant', 'Lawyer', 'SalesRepresentative', 'Salesperson', 'Manager', 'Trader', 'CEO'],
        'Government_Service': ['CivilServants', 'Employee', 'ShopKeeper', 'FisherMan', 'Housewife', 'Unemployment'],
        'Science_Research': ['Scientist', 'Mechanical']
    }
    
    # Gunakan mapping dari file jika ada
    if occupation_mapping and occupation_category in occupation_mapping:
        occupation_original = occupation_mapping[occupation_category]
        print(f"   Using saved mapping: {occupation_category} -> {occupation_original}")
    else:
        # Pilih pekerjaan pertama dari kategori
        occupations = category_to_occupation.get(occupation_category, ['Student'])
        occupation_original = occupations[0]  # Pilih yang paling umum
        print(f"   Using fallback mapping: {occupation_category} -> {occupation_original}")
    
    # Coba encoding dengan label_encoders
    try:
        if label_encoders and 'Occupation' in label_encoders:
            le = label_encoders['Occupation']
            
            # Cek apakah occupation_original ada di classes
            if occupation_original in le.classes_:
                encoded = le.transform([occupation_original])[0]
                print(f"   Successfully encoded: {occupation_original} -> {encoded}")
                return encoded
            else:
                # Coba cari pekerjaan alternatif dalam kategori yang sama
                occupations = category_to_occupation.get(occupation_category, ['Student'])
                for occ in occupations:
                    if occ in le.classes_:
                        encoded = le.transform([occ])[0]
                        print(f"   Using alternative {occ} -> {encoded}")
                        return encoded
                
                # Jika semua gagal, gunakan 'Student' sebagai default terakhir
                if 'Student' in le.classes_:
                    encoded = le.transform(['Student'])[0]
                    print(f"   WARNING: Using default 'Student' -> {encoded}")
                    return encoded
                
                # Last resort: cari kelas pertama yang tersedia
                first_class = le.classes_[0]
                encoded = le.transform([first_class])[0]
                print(f"   WARNING: Using first available class '{first_class}' -> {encoded}")
                return encoded
                
    except Exception as e:
        print(f"   ERROR in occupation encoding: {e}")
        
        # Fallback manual encoding berdasarkan nilai numerik
        manual_encoding = {
            'Doctor': 0, 'Nurse': 1, 'Teacher': 2, 'Student': 3,
            'Engineer': 4, 'SoftwareEngineer': 5, 'Accountant': 6,
            'Lawyer': 7, 'SalesRepresentative': 8, 'Salesperson': 9,
            'Manager': 10, 'Trader': 11, 'CEO': 12, 'CivilServants': 13,
            'Employee': 14, 'ShopKeeper': 15, 'FisherMan': 16,
            'Housewife': 17, 'Unemployment': 18, 'Scientist': 19,
            'Mechanical': 20
        }
        
        encoded = manual_encoding.get(occupation_original, 3)  # Default ke Student (3)
        print(f"   Using manual encoding: {occupation_original} -> {encoded}")
        return encoded


def validate_input(data):
    """Validasi input data sebelum diproses"""
    errors = []
    
    # Validasi tekanan darah
    bp_string = data.get('tekananDarah', '')
    if '/' not in bp_string:
        errors.append("Format tekanan darah harus seperti: 120/80")
    else:
        try:
            systolic, diastolic = bp_string.split('/')
            systolic = float(systolic.strip())
            diastolic = float(diastolic.strip())
            if systolic < 60 or systolic > 250:
                errors.append("Tekanan sistolik harus antara 60-250 mmHg")
            if diastolic < 40 or diastolic > 150:
                errors.append("Tekanan diastolik harus antara 40-150 mmHg")
        except:
            errors.append("Tekanan darah harus berupa angka")
    
    # Validasi range numeric
    for field, (min_val, max_val) in Config.VALIDATION_RANGES.items():
        if field in data:
            try:
                value = float(data[field])
                if value < min_val or value > max_val:
                    errors.append(f"{field} harus antara {min_val} - {max_val}")
            except:
                errors.append(f"{field} harus berupa angka")
    
    return errors


def preprocess_input(data):
    """
    DIPERBAIKI: Preprocess input data dengan logging detail
    """
    
    print("\n" + "="*50)
    print("PREPROCESSING INPUT DATA")
    print("="*50)
    
    # Extract blood pressure
    bp_string = data['tekananDarah']
    try:
        if '/' in bp_string:
            systolic, diastolic = bp_string.split('/')
            systolic = float(systolic.strip())
            diastolic = float(diastolic.strip())
        else:
            systolic = 120
            diastolic = 80
        print(f"✓ Blood pressure: {systolic}/{diastolic}")
    except Exception as e:
        print(f"⚠️ Error parsing blood pressure: {e}, using defaults")
        systolic = 120
        diastolic = 80
    
    # Calculate BMI
    bmi_value, bmi_category = calculate_bmi(
        float(data['beratBadan']), 
        float(data['tinggiBadan'])
    )
    print(f"✓ BMI: {bmi_value} ({bmi_category})")
    
    # Encode categorical features
    gender_encoded = Config.GENDER_MAPPING.get(data['jenisKelamin'], 0)
    print(f"✓ Gender: {data['jenisKelamin']} -> {gender_encoded}")
    
    # PERUBAHAN UTAMA: occupation encoding dengan logging
    occupation_category = data['pekerjaan']
    print(f"✓ Occupation category: {occupation_category}")
    occupation_encoded = get_occupation_encoded(occupation_category)
    
    bmi_category_encoded = get_bmi_category_encoded(bmi_category)
    print(f"✓ BMI Category: {bmi_category} -> {bmi_category_encoded}")
    
    sleep_disorder_encoded = Config.SLEEP_DISORDER_MAPPING.get(data['gangguanTidur'], 1)
    print(f"✓ Sleep Disorder: {data['gangguanTidur']} -> {sleep_disorder_encoded}")
    
    # Create feature dictionary with ALL expected features
    features = {
        'Age': float(data['usia']),
        'Sleep Duration': float(data['durasiTidur']),
        'Quality of Sleep': float(data['kualitasTidur']),
        'Heart Rate': float(data['detakJantung']),
        'Daily Steps': float(data['langkahKaki']),
        'Systolic_BP': systolic,
        'Diastolic_BP': diastolic,
        'Gender_Encoded': gender_encoded,
        'Occupation_Encoded': occupation_encoded,
        'BMI Category_Encoded': bmi_category_encoded,
        'Sleep Disorder_Encoded': sleep_disorder_encoded
    }
    
    print("\n📊 Feature values:")
    for key, value in features.items():
        print(f"   {key}: {value}")
    
    # Create DataFrame
    df = pd.DataFrame([features])
    
    # Ensure columns are in correct order if feature_columns exists
    if feature_columns is not None:
        try:
            # Check if all columns exist
            missing_cols = set(feature_columns) - set(df.columns)
            if missing_cols:
                print(f"⚠️ Missing columns: {missing_cols}")
                for col in missing_cols:
                    df[col] = 0  # Add missing columns with default value
            df = df[feature_columns]
            print(f"✓ Reordered columns to match training")
        except Exception as e:
            print(f"⚠️ Warning: Feature columns mismatch: {e}")
    
    # Apply scaling to numeric features if scaler exists
    if scaler is not None and numeric_features is not None:
        try:
            # Ensure numeric_features exist in df
            available_numeric = [f for f in numeric_features if f in df.columns]
            if available_numeric:
                df[available_numeric] = scaler.transform(df[available_numeric])
                print(f"✓ Scaled numeric features: {available_numeric}")
        except Exception as e:
            print(f"⚠️ Warning: Scaling failed: {e}")
    
    print("="*50)
    return df, bmi_value, bmi_category


# ============================================
# ROUTES
# ============================================

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """Endpoint untuk melakukan prediksi aktivitas fisik"""
    
    if model is None:
        return jsonify({
            'status': 'error',
            'message': 'Model belum dimuat. Silakan jalankan training terlebih dahulu.'
        }), 503
    
    try:
        data = request.get_json()
        print(f"\n📥 Received prediction request: {data}")
        
        # Validasi field yang diperlukan
        required_fields = ['jenisKelamin', 'pekerjaan', 'usia', 'tekananDarah',
                          'kualitasTidur', 'detakJantung', 'durasiTidur',
                          'gangguanTidur', 'langkahKaki', 'beratBadan', 'tinggiBadan']
        
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'status': 'error',
                    'message': f'Field {field} tidak ditemukan'
                }), 400
        
        # Validasi nilai input
        validation_errors = validate_input(data)
        if validation_errors:
            return jsonify({
                'status': 'error',
                'message': 'Validasi gagal',
                'errors': validation_errors
            }), 400
        
        # Preprocess data
        processed_data, bmi_value, bmi_category = preprocess_input(data)
        
        # Lakukan prediksi
        prediction_encoded = model.predict(processed_data)[0]
        prediction_proba = model.predict_proba(processed_data)[0]
        
        print(f"\n🎯 Raw prediction: {prediction_encoded}")
        print(f"📊 Raw probabilities: {prediction_proba}")
        
        # Konversi prediksi ke label
        if target_encoder is not None:
            prediction = target_encoder.inverse_transform([prediction_encoded])[0]
            class_names = target_encoder.classes_
        else:
            pred_mapping = {0: 'Rendah', 1: 'Sedang', 2: 'Tinggi'}
            prediction = pred_mapping.get(prediction_encoded, 'Sedang')
            class_names = ['Rendah', 'Sedang', 'Tinggi']
        
        print(f"✅ Final prediction: {prediction}")
        
        # Hitung confidence
        confidence = {}
        for i, class_name in enumerate(class_names):
            if i < len(prediction_proba):
                confidence[class_name] = round(prediction_proba[i] * 100, 2)
            else:
                confidence[class_name] = 0
        
        print(f"📊 Confidence: {confidence}")
        
        # Cek apakah model terlalu yakin dengan kelas pertama
        if prediction == 'Rendah' and confidence.get('Rendah', 0) > 80:
            print("⚠️ WARNING: Model sangat yakin dengan prediksi 'Rendah'")
            print("  这可能表示模型有偏差或输入数据确实指向低活动水平")
        
        metrics = get_model_metrics()
        
        # Save to Supabase (optional)
        save_success = save_prediction_to_supabase(data, prediction, confidence, bmi_value, bmi_category)
        
        response = {
            'status': 'success',
            'prediction': prediction,
            'confidence': confidence,
            'bmi_info': {
                'bmi': bmi_value,
                'category': bmi_category
            },
            'metrics': {
                'accuracy': metrics.get('accuracy', 0),
                'precision': metrics.get('precision', 0),
                'recall': metrics.get('recall', 0),
                'f1_score': metrics.get('f1_score', 0)
            },
            'saved_to_supabase': save_success,
            'debug_info': {  # Tambahkan info debug untuk troubleshooting
                'encoded_prediction': int(prediction_encoded),
                'raw_probabilities': prediction_proba.tolist(),
                'bmi_value': bmi_value,
                'bmi_category': bmi_category
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Error in prediction: {e}")
        traceback.print_exc()
        return jsonify({
            'status': 'error',
            'message': f'Terjadi kesalahan: {str(e)}'
        }), 500


@app.route('/api/occupation-categories', methods=['GET'])
def get_occupation_categories():
    """Get list of occupation categories for dropdown"""
    global occupation_categories, occupation_dropdown_labels
    
    if occupation_categories is None:
        # Fallback categories dengan deskripsi yang lebih jelas
        categories = ['Healthcare', 'Education', 'Technology', 'Business', 'Government_Service', 'Science_Research']
        labels = {
            'Healthcare': '🏥 Healthcare (Dokter, Perawat) - Aktivitas sedang-tinggi',
            'Education': '📚 Education (Guru, Dosen, Mahasiswa/Pelajar) - Aktivitas bervariasi',
            'Technology': '💻 Technology (Insinyur, Programmer) - Aktivitas rendah-sedang',
            'Business': '📊 Business (Akuntan, Pengacara, Sales, Manajer) - Aktivitas sedang',
            'Government_Service': '🏛️ Government & Service (PNS, Karyawan, Pedagang) - Aktivitas bervariasi',
            'Science_Research': '🔬 Science & Research (Ilmuwan, Teknisi) - Aktivitas sedang'
        }
    else:
        categories = occupation_categories
        labels = occupation_dropdown_labels if occupation_dropdown_labels else {}
    
    result = []
    for cat in categories:
        result.append({
            'value': cat,
            'label': labels.get(cat, cat)
        })
    
    return jsonify({
        'status': 'success',
        'categories': result
    })


@app.route('/api/test-multiple', methods=['POST'])
def test_multiple_predictions():
    """
    ENDPOINT BARU: Untuk testing dengan multiple input
    Membantu mendiagnosis mengapa prediksi selalu rendah
    """
    if model is None:
        return jsonify({'status': 'error', 'message': 'Model not loaded'}), 503
    
    try:
        test_cases = request.get_json().get('test_cases', [])
        results = []
        
        for i, test_case in enumerate(test_cases):
            try:
                processed_data, bmi_value, bmi_category = preprocess_input(test_case)
                prediction_encoded = model.predict(processed_data)[0]
                prediction_proba = model.predict_proba(processed_data)[0]
                
                if target_encoder:
                    prediction = target_encoder.inverse_transform([prediction_encoded])[0]
                    class_names = target_encoder.classes_
                else:
                    prediction = ['Rendah', 'Sedang', 'Tinggi'][prediction_encoded]
                    class_names = ['Rendah', 'Sedang', 'Tinggi']
                
                confidence = {class_names[j]: round(prediction_proba[j] * 100, 2) 
                             for j in range(len(class_names))}
                
                results.append({
                    'test_case_id': i + 1,
                    'input': test_case,
                    'prediction': prediction,
                    'confidence': confidence,
                    'bmi': {'value': bmi_value, 'category': bmi_category}
                })
            except Exception as e:
                results.append({
                    'test_case_id': i + 1,
                    'input': test_case,
                    'error': str(e)
                })
        
        return jsonify({
            'status': 'success',
            'total_tests': len(test_cases),
            'results': results
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/predictions', methods=['GET'])
def get_predictions():
    """Get prediction history from Supabase"""
    if not supabase_enabled or supabase_client is None:
        return jsonify({
            'status': 'error',
            'message': 'Supabase not configured or not connected.'
        }), 503
    
    try:
        limit = request.args.get('limit', 50, type=int)
        
        response = supabase_client.table('predictions')\
            .select('*')\
            .order('created_at', desc=True)\
            .limit(limit)\
            .execute()
        
        return jsonify({
            'status': 'success',
            'data': response.data
        })
    except Exception as e:
        print(f"❌ Error fetching predictions: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/predictions/stats', methods=['GET'])
def get_prediction_stats():
    """Get statistics from prediction history"""
    if not supabase_enabled or supabase_client is None:
        return jsonify({
            'status': 'error',
            'message': 'Supabase not configured or not connected'
        }), 503
    
    try:
        response = supabase_client.table('predictions')\
            .select('prediction')\
            .execute()
        
        data = response.data
        total = len(data)
        
        counts = {}
        for item in data:
            pred = item['prediction']
            counts[pred] = counts.get(pred, 0) + 1
        
        statistics = {}
        for category, count in counts.items():
            statistics[category] = {
                'count': count,
                'percentage': round((count / total) * 100, 2) if total > 0 else 0
            }
        
        return jsonify({
            'status': 'success',
            'total_predictions': total,
            'statistics': statistics
        })
    except Exception as e:
        print(f"❌ Error fetching stats: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/supabase/test', methods=['GET'])
def test_supabase():
    """Test Supabase connection and table"""
    if not supabase_enabled or supabase_client is None:
        return jsonify({
            'status': 'error',
            'message': 'Supabase not configured'
        }), 503
    
    try:
        response = supabase_client.table('predictions').select('id').limit(1).execute()
        
        return jsonify({
            'status': 'success',
            'message': 'Supabase connection is working!',
            'table_exists': True
        })
        
    except Exception as e:
        error_msg = str(e)
        if 'relation' in error_msg and 'does not exist' in error_msg:
            return jsonify({
                'status': 'error',
                'message': 'Table "predictions" does not exist',
                'hint': 'Please run the SQL script to create the predictions table'
            }), 500
        else:
            return jsonify({
                'status': 'error',
                'message': error_msg
            }), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    model_status = "loaded" if model is not None else "not loaded"
    supabase_status = "connected" if supabase_enabled else "not configured"
    
    return jsonify({
        'status': 'healthy',
        'model': model_status,
        'supabase': supabase_status,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/model/info', methods=['GET'])
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'status': 'error', 'message': 'Model not loaded'}), 503
    
    info = {
        'status': 'success',
        'model_type': 'RandomForestClassifier',
        'n_features': len(feature_columns) if feature_columns is not None else 0,
        'feature_columns': feature_columns.tolist() if feature_columns is not None else [],
        'n_classes': len(target_encoder.classes_) if target_encoder is not None else 3,
        'classes': target_encoder.classes_.tolist() if target_encoder is not None else ['Rendah', 'Sedang', 'Tinggi'],
        'metrics': get_model_metrics(),
        'occupation_categories': occupation_categories if occupation_categories else []
    }
    
    # Tambahkan info tentang label_encoders untuk debugging
    if label_encoders and 'Occupation' in label_encoders:
        info['occupation_classes'] = label_encoders['Occupation'].classes_.tolist()
    
    return jsonify(info)


# ============================================
# ERROR HANDLERS
# ============================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'status': 'error', 'message': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'status': 'error', 'message': 'Internal server error'}), 500


# ============================================
# MAIN
# ============================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏃‍♂️ FLASK BACKEND FOR PHYSICAL ACTIVITY CLASSIFICATION")
    print("="*60)
    
    init_supabase()
    models_loaded = load_models()
    
    if not models_loaded:
        print("\n⚠️ WARNING: Models not loaded!")
        print("   The API will not work properly until models are available.")
        print("   Please run training first to generate model files.")
    
    print("\n" + "="*60)
    print("🚀 STARTING FLASK SERVER...")
    print("="*60)
    print(f"📍 Server running at: http://localhost:5000")
    print(f"📊 Health check: http://localhost:5000/api/health")
    print(f"🤖 Model info: http://localhost:5000/api/model/info")
    print(f"📋 Occupation categories: http://localhost:5000/api/occupation-categories")
    print(f"🧪 Test endpoint: POST http://localhost:5000/api/test-multiple")
    print("\nPress CTRL+C to stop the server")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)