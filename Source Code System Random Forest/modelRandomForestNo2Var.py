# ============================================
# 1. MOUNT GOOGLE DRIVE
# ============================================
from google.colab import drive
drive.mount('/content/drive')

# ============================================
# 2. TENTUKAN PATH FILE DATASET
# ============================================
DATASET_PATH = '/content/drive/MyDrive/dataset/Dataset Kaggle Mentah (406) - Copy.csv'  # <-- GANTI DENGAN PATH ANDA

import os
if os.path.exists(DATASET_PATH):
    print(f"✅ Dataset ditemukan di: {DATASET_PATH}")
else:
    print(f"❌ Dataset TIDAK ditemukan di: {DATASET_PATH}")
    print("Silakan cek dan perbaiki path DATASET_PATH di atas!")

# ============================================
# 3. INSTALL & IMPORT LIBRARY
# ============================================
!pip install -q scikit-learn pandas numpy matplotlib seaborn joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold, learning_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc, RocCurveDisplay)
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 4. LOAD DATASET DARI GOOGLE DRIVE
# ============================================
print("\n" + "="*60)
print("1. LOAD DATASET DARI GOOGLE DRIVE")
print("="*60)

df = pd.read_csv(DATASET_PATH, sep=';')
print(f"✓ Berhasil load file: {DATASET_PATH}")
print(f"✓ Jumlah data: {len(df)}")
print(f"✓ Jumlah fitur: {len(df.columns)}")
print("\n5 data pertama:")
print(df.head())

# ============================================
# 5. PREPROCESSING DATA
# ============================================
print("\n" + "="*60)
print("2. PREPROCESSING DATA")
print("="*60)

# Bersihkan nilai yang aneh
df = df[(df['Age'] >= 5) & (df['Age'] <= 100)]

# Perbaiki nilai kategori yang tidak konsisten
df['Gender'] = df['Gender'].astype(str).str.strip()
df['Gender'] = df['Gender'].replace({'FemaleMale': 'Female'})

df['BMI Category'] = df['BMI Category'].astype(str).str.strip()
df['BMI Category'] = df['BMI Category'].replace({'Normal Weight': 'Normal'})

# Bersihkan Occupation - hapus spasi
df['Occupation'] = df['Occupation'].astype(str).str.strip()
df['Occupation'] = df['Occupation'].str.replace(' ', '')

# Daily Steps - pastikan numerik
df['Daily Steps'] = df['Daily Steps'].astype(str).str.replace('.', '').str.replace(',', '')
df['Daily Steps'] = pd.to_numeric(df['Daily Steps'], errors='coerce')
df = df.dropna(subset=['Daily Steps'])

# Ekstrak Blood Pressure menjadi 2 kolom
def extract_bp(bp):
    try:
        if isinstance(bp, str):
            bp = bp.replace(' ', '')
            if '/' in bp:
                systolic, diastolic = bp.split('/')
                return int(systolic), int(diastolic)
    except:
        pass
    return np.nan, np.nan

df['Systolic_BP'] = df['Blood Pressure'].apply(lambda x: extract_bp(x)[0])
df['Diastolic_BP'] = df['Blood Pressure'].apply(lambda x: extract_bp(x)[1])
df = df.drop('Blood Pressure', axis=1)
df = df.dropna(subset=['Systolic_BP', 'Diastolic_BP'])

# Konversi Physical Activity Level menjadi 3 kategori (Target)
def categorize_activity(level):
    if level <= 40:
        return 'Rendah'
    elif level <= 70:
        return 'Sedang'
    else:
        return 'Tinggi'

df['Activity_Category'] = df['Physical Activity Level'].apply(categorize_activity)

print("\n✅ Distribusi kategori aktivitas fisik:")
print(df['Activity_Category'].value_counts())
print(f"\nPersentase:\n{df['Activity_Category'].value_counts(normalize=True) * 100}")

# ============================================
# 6. FEATURE ENGINEERING
# ============================================
print("\n" + "="*60)
print("3. FEATURE ENGINEERING")
print("="*60)

# Encode fitur kategorikal
categorical_features = ['Gender', 'Occupation', 'BMI Category']
label_encoders = {}

for col in categorical_features:
    le = LabelEncoder()
    df[col + '_Encoded'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
    print(f"✓ {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ============================================
# 6a. OCCUPATION CATEGORY MAPPING (untuk frontend)
# ============================================
print("\n" + "="*60)
print("3a. OCCUPATION CATEGORY MAPPING (untuk frontend)")
print("="*60)

# Mapping kategori dropdown ke pekerjaan asli (default)
OCCUPATION_CATEGORY_MAPPING = {
    'Healthcare': 'Doctor',           # Doctor, Nurse
    'Education': 'Teacher',            # Teacher, Student
    'Technology': 'Engineer',          # SoftwareEngineer, Engineer
    'Business': 'Accountant',          # Accountant, Lawyer, SalesRepresentative, Salesperson, Manager, Trader, CEO
    'Government_Service': 'Employee',  # CivilServants, Employee, ShopKeeper, FisherMan, Housewife, Unemployment
    'Science_Research': 'Scientist'    # Scientist, Mechanical
}

# Mapping detail (untuk dokumentasi)
occupation_detail_mapping = {
    'Healthcare': ['Doctor', 'Nurse'],
    'Education': ['Teacher', 'Student'],
    'Technology': ['SoftwareEngineer', 'Engineer'],
    'Business': ['Accountant', 'Lawyer', 'SalesRepresentative', 'Salesperson', 'Manager', 'Trader', 'CEO'],
    'Government_Service': ['CivilServants', 'Employee', 'ShopKeeper', 'FisherMan', 'Housewife', 'Unemployment'],
    'Science_Research': ['Scientist', 'Mechanical']
}

# Label untuk dropdown
OCCUPATION_DROPDOWN_LABELS = {
    'Healthcare': '🏥 Healthcare (Dokter, Perawat)',
    'Education': '📚 Education (Guru, Dosen, Mahasiswa/Pelajar)',
    'Technology': '💻 Technology (Insinyur, Programmer)',
    'Business': '📊 Business (Akuntan, Pengacara, Sales, Manajer, Trader, CEO)',
    'Government_Service': '🏛️ Government & Service (PNS, Karyawan, Pedagang, Nelayan, IRT, Pengangguran)',
    'Science_Research': '🔬 Science & Research (Ilmuwan, Teknisi Mekanik)'
}

print("📋 Mapping Kategori Pekerjaan -> Pekerjaan Asli:")
for category, jobs in occupation_detail_mapping.items():
    print(f"   {category}: {', '.join(jobs)}")
    print(f"      → Default encoding: {OCCUPATION_CATEGORY_MAPPING.get(category, 'Student')}")

# Pilih fitur untuk model (tanpa Quality of Sleep dan Sleep Disorder)
feature_columns = [
    'Age',
    'Sleep Duration',
    'Heart Rate',
    'Daily Steps',
    'Systolic_BP',
    'Diastolic_BP',
    'Gender_Encoded',
    'Occupation_Encoded',
    'BMI Category_Encoded'
]

X = df[feature_columns]
y = df['Activity_Category']

# Encode target
target_encoder = LabelEncoder()
y_encoded = target_encoder.fit_transform(y)
print(f"\n✓ Target classes: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")

# Daftar fitur numerik (tanpa Quality of Sleep)
numeric_features = ['Age', 'Sleep Duration', 'Heart Rate',
                    'Daily Steps', 'Systolic_BP', 'Diastolic_BP']

print(f"\n✓ Jumlah fitur setelah encoding: {X.shape[1]}")
print(f"✓ Fitur yang digunakan: {list(X.columns)}")

# ============================================
# 7. SPLIT DATA (80% TRAIN, 20% TEST)
# ============================================
print("\n" + "="*60)
print("4. SPLIT DATA (80% TRAIN, 20% TEST)")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Normalisasi fitur numerik setelah split
scaler = StandardScaler()
X_train = X_train.copy()
X_test = X_test.copy()
X_train[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test[numeric_features] = scaler.transform(X_test[numeric_features])

print(f"✓ Data training: {len(X_train)} sampel")
print(f"✓ Data testing: {len(X_test)} sampel")
print(f"✓ Distribusi target train: {np.bincount(y_train)}")
print(f"✓ Distribusi target test: {np.bincount(y_test)}")

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ============================================
# 8. BUILD RANDOM FOREST MODEL
# ============================================
print("\n" + "="*60)
print("5. RANDOM FOREST MODEL")
print("="*60)

# Model dasar
rf_default = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=4,
    random_state=42,
    class_weight='balanced'
)

rf_default.fit(X_train, y_train)
y_pred_default = rf_default.predict(X_test)

# Hyperparameter Tuning
print("\n⏳ Melakukan Hyperparameter Tuning...")
param_grid = {
    'n_estimators': [200],
    'max_depth': [4],
    'min_samples_split': [15],
    'min_samples_leaf': [5]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight='balanced'),
    param_grid,
    cv=kfold,
    scoring='accuracy',
    n_jobs=-1,
    verbose=0
)

grid_search.fit(X_train, y_train)
print(f"✓ Parameter terbaik: {grid_search.best_params_}")
print(f"✓ Best CV Score: {grid_search.best_score_:.4f}")

# Model terbaik
rf_best = grid_search.best_estimator_
y_pred_best = rf_best.predict(X_test)

# ============================================
# 9. EVALUASI MODEL
# ============================================
print("\n" + "="*60)
print("6. EVALUASI MODEL")
print("="*60)

def evaluate_model(y_true, y_pred, model_name):
    print(f"\n--- {model_name} ---")
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')

    print(f"✅ Accuracy : {accuracy:.4f}")
    print(f"✅ Precision: {precision:.4f}")
    print(f"✅ Recall   : {recall:.4f}")
    print(f"✅ F1-Score : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred,
                                target_names=target_encoder.classes_))

    return accuracy, precision, recall, f1

# Evaluasi kedua model
acc_default, prec_default, rec_default, f1_default = evaluate_model(
    y_test, y_pred_default, "RANDOM FOREST DEFAULT"
)

acc_best, prec_best, rec_best, f1_best = evaluate_model(
    y_test, y_pred_best, "RANDOM FOREST OPTIMIZED"
)

# ============================================
# 10. CONFUSION MATRIX
# ============================================
print("\n" + "="*60)
print("7. CONFUSION MATRIX")
print("="*60)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Default
cm_default = confusion_matrix(y_test, y_pred_default)
sns.heatmap(cm_default, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_encoder.classes_,
            yticklabels=target_encoder.classes_, ax=axes[0])
axes[0].set_title('Confusion Matrix - Random Forest Default', fontsize=12)
axes[0].set_xlabel('Prediksi')
axes[0].set_ylabel('Aktual')

# Best
cm_best = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm_best, annot=True, fmt='d', cmap='Greens',
            xticklabels=target_encoder.classes_,
            yticklabels=target_encoder.classes_, ax=axes[1])
axes[1].set_title('Confusion Matrix - Random Forest Optimized', fontsize=12)
axes[1].set_xlabel('Prediksi')
axes[1].set_ylabel('Aktual')

plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()

# ============================================
# 11. ROC CURVE & OVERFITTING DETECTION
# ============================================
print("\n" + "="*60)
print("8. ROC CURVE & LEARNING CURVE (Overfitting Detection)")
print("="*60)

# Binarize target untuk multiclass ROC
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
n_classes = 3

# Predict probabilities
y_pred_proba = rf_best.predict_proba(X_test)

# Compute ROC curve and ROC area for each class
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot ROC curves
plt.figure(figsize=(10, 8))
colors = ['blue', 'red', 'green']
class_names = target_encoder.classes_

for i, color, class_name in zip(range(n_classes), colors, class_names):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'ROC curve of {class_name} (AUC = {roc_auc[i]:.2f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
plt.title('ROC Curves - Random Forest (Multiclass)', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves_multiclass.png', dpi=150)
plt.show()

# Micro-average ROC curve
fpr_micro, tpr_micro, _ = roc_curve(y_test_bin.ravel(), y_pred_proba.ravel())
roc_auc_micro = auc(fpr_micro, tpr_micro)

plt.figure(figsize=(8, 6))
plt.plot(fpr_micro, tpr_micro, color='darkorange', lw=2,
         label=f'Micro-average ROC curve (AUC = {roc_auc_micro:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('Micro-average ROC Curve - Random Forest', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve_micro_average.png', dpi=150)
plt.show()

# Learning Curve untuk deteksi overfitting
print("\n⏳ Menghitung Learning Curve...")

train_sizes, train_scores, test_scores = learning_curve(
    rf_best, X_train, y_train,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='accuracy',
    verbose=0
)

train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

# Plot learning curve
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score', linewidth=2)
plt.plot(train_sizes, test_mean, 'o-', color='red', label='Cross-Validation Score', linewidth=2)

# Add standard deviation bands
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                 alpha=0.2, color='blue')
plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std,
                 alpha=0.2, color='red')

plt.xlabel('Training Examples', fontsize=12)
plt.ylabel('Accuracy Score', fontsize=12)
plt.title('Learning Curve - Random Forest', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.ylim([0.5, 1.05])

# Add text annotation for overfitting analysis
gap_final = train_mean[-1] - test_mean[-1]
if gap_final > 0.1:
    overfitting_status = "⚠️ Potensi Overfitting Detected!"
    status_color = 'red'
elif gap_final > 0.05:
    overfitting_status = "🟡 Moderate Overfitting"
    status_color = 'orange'
else:
    overfitting_status = "✅ No Significant Overfitting"
    status_color = 'green'

plt.text(0.05, 0.05, f'Training-CV Gap: {gap_final:.3f}\n{overfitting_status}',
         transform=plt.gca().transAxes, fontsize=10,
         bbox=dict(boxstyle="round,pad=0.3", facecolor=status_color, alpha=0.7),
         verticalalignment='bottom')

plt.tight_layout()
plt.savefig('learning_curve.png', dpi=150)
plt.show()

# Analisis overfitting lebih detail
print("\n" + "="*60)
print("9. ANALISIS OVERFITTING DETAIL")
print("="*60)

# Bandingkan performa train vs test
y_train_pred = rf_best.predict(X_train)
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_pred_best)

train_f1 = f1_score(y_train, y_train_pred, average='macro')
test_f1 = f1_score(y_test, y_pred_best, average='macro')

print(f"\n🔍 Perbandingan Performa Train vs Test:")
print(f"   Training Accuracy : {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"   Testing Accuracy  : {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"   Gap Accuracy      : {train_accuracy - test_accuracy:.4f}")

print(f"\n   Training F1-Score : {train_f1:.4f} ({train_f1*100:.2f}%)")
print(f"   Testing F1-Score  : {test_f1:.4f} ({test_f1*100:.2f}%)")
print(f"   Gap F1-Score      : {train_f1 - test_f1:.4f}")

# Analisis berdasarkan learning curve
print(f"\n📈 Learning Curve Analysis:")
print(f"   Final Training Score    : {train_mean[-1]:.4f}")
print(f"   Final CV Score          : {test_mean[-1]:.4f}")
print(f"   Train-CV Gap            : {gap_final:.4f}")

if gap_final > 0.1:
    print(f"\n   ⚠️  KESIMPULAN: Model menunjukkan OVERFITTING (gap > 0.1)")
    print(f"      💡 Rekomendasi:")
    print(f"         - Kurangi kompleksitas model (max_depth, n_estimators)")
    print(f"         - Tambah regularization (min_samples_split, min_samples_leaf)")
    print(f"         - Tambah data training jika memungkinkan")
elif gap_final > 0.05:
    print(f"\n   🟡 KESIMPULAN: Model menunjukkan OVERFITTING RINGAN (gap 0.05-0.1)")
    print(f"      💡 Model masih acceptable, tapi perlu monitoring")
else:
    print(f"\n   ✅ KESIMPULAN: Model GOOD FIT (gap < 0.05)")
    print(f"      💡 Model menunjukkan performa yang stabil dan generalisasi baik!")

# Plot ROC per kelas
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, (class_name, color) in enumerate(zip(class_names, colors)):
    RocCurveDisplay.from_predictions(
        y_test_bin[:, i],
        y_pred_proba[:, i],
        name=f"{class_name} (AUC = {roc_auc[i]:.2f})",
        color=color,
        ax=axes[i],
    )
    axes[i].plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    axes[i].set_title(f'ROC Curve - {class_name}', fontsize=12, fontweight='bold')
    axes[i].set_xlabel('False Positive Rate')
    axes[i].set_ylabel('True Positive Rate')
    axes[i].grid(alpha=0.3)
    axes[i].legend(loc='lower right')

plt.tight_layout()
plt.savefig('roc_curves_per_class.png', dpi=150)
plt.show()

# ============================================
# 12. FEATURE IMPORTANCE
# ============================================
print("\n" + "="*60)
print("10. FEATURE IMPORTANCE")
print("="*60)

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_best.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance.to_string(index=False))

# Plot
plt.figure(figsize=(10, 6))
colors_imp = plt.cm.RdYlGn_r(feature_importance['Importance'] / max(feature_importance['Importance']))
plt.barh(feature_importance['Feature'], feature_importance['Importance'], color=colors_imp)
plt.xlabel('Importance Score', fontsize=12)
plt.title('Feature Importance - Random Forest', fontsize=14)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()

# ============================================
# 13. CROSS-VALIDATION
# ============================================
print("\n" + "="*60)
print("11. STRATIFIED K-FOLD CROSS-VALIDATION (5-FOLD)")
print("="*60)

cv_preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features)
    ],
    remainder='passthrough'
)

rf_cv_model = Pipeline(steps=[
    ('preprocess', cv_preprocessor),
    ('model', RandomForestClassifier(
        **grid_search.best_params_,
        random_state=42,
        class_weight='balanced'
    ))
])

cv_scores = cross_val_score(
    rf_cv_model,
    X,
    y_encoded,
    cv=kfold,
    scoring='accuracy'
)

cv_f1_scores = cross_val_score(
    rf_cv_model,
    X,
    y_encoded,
    cv=kfold,
    scoring='f1_macro'
)

print(f"✓ CV Accuracy Scores: {cv_scores}")
print(f"✓ Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
print(f"✓ CV F1-Macro Scores: {cv_f1_scores}")
print(f"✓ Mean CV F1-Macro: {cv_f1_scores.mean():.4f} (+/- {cv_f1_scores.std() * 2:.4f})")

# ============================================
# 14. SAVE MODEL KE GOOGLE DRIVE
# ============================================
print("\n" + "="*60)
print("12. MENYIMPAN MODEL KE GOOGLE DRIVE")
print("="*60)

save_path = '/content/drive/MyDrive/ModelRandomForestPalingBaru/'
os.makedirs(save_path, exist_ok=True)
print(f"📁 Folder tujuan: {save_path}")

print("\n⏳ Menyimpan model...")

# Model Random Forest
joblib.dump(rf_best, save_path + 'random_forest_model.joblib')
print("  ✓ random_forest_model.joblib")

# Scaler
joblib.dump(scaler, save_path + 'scaler.joblib')
print("  ✓ scaler.joblib")

# Target Encoder
joblib.dump(target_encoder, save_path + 'target_encoder.joblib')
print("  ✓ target_encoder.joblib")

# Label Encoders untuk fitur kategorikal
joblib.dump(label_encoders, save_path + 'label_encoders.joblib')
print("  ✓ label_encoders.joblib")

# Simpan juga feature columns
feature_columns_list = X.columns.tolist()
joblib.dump(feature_columns_list, save_path + 'feature_columns.joblib')
print("  ✓ feature_columns.joblib")

# Simpan numeric features
joblib.dump(numeric_features, save_path + 'numeric_features.joblib')
print("  ✓ numeric_features.joblib")

# Simpan hasil analisis overfitting
overfitting_results = {
    'train_accuracy': train_accuracy,
    'test_accuracy': test_accuracy,
    'train_f1': train_f1,
    'test_f1': test_f1,
    'gap_accuracy': train_accuracy - test_accuracy,
    'gap_f1': train_f1 - test_f1,
    'roc_auc_micro': roc_auc_micro,
    'learning_curve_gap': gap_final,
    'overfitting_status': overfitting_status,
    'per_class_auc': roc_auc
}
joblib.dump(overfitting_results, save_path + 'overfitting_analysis.joblib')
print("  ✓ overfitting_analysis.joblib")

# ============================================
# 14a. SIMPAN OCCUPATION MAPPING UNTUK BACKEND
# ============================================
print("\n⏳ Menyimpan occupation mapping untuk backend...")

joblib.dump(OCCUPATION_CATEGORY_MAPPING, save_path + 'occupation_category_mapping.joblib')
print("  ✓ occupation_category_mapping.joblib")

joblib.dump(occupation_detail_mapping, save_path + 'occupation_detail_mapping.joblib')
print("  ✓ occupation_detail_mapping.joblib")

joblib.dump(OCCUPATION_DROPDOWN_LABELS, save_path + 'occupation_dropdown_labels.joblib')
print("  ✓ occupation_dropdown_labels.joblib")

# Simpan daftar kategori dropdown
occupation_categories = list(OCCUPATION_CATEGORY_MAPPING.keys())
joblib.dump(occupation_categories, save_path + 'occupation_categories.joblib')
print("  ✓ occupation_categories.joblib")

print("\n" + "="*60)
print("✅ VERIFIKASI FILE TERSIMPAN")
print("="*60)

saved_files = os.listdir(save_path)
print(f"\n📁 Isi folder {save_path}:")
for file in saved_files:
    file_size = os.path.getsize(save_path + file) / 1024
    print(f"   📄 {file} ({file_size:.2f} KB)")

# ============================================
# 15. TEST LOAD MODEL
# ============================================
print("\n" + "="*60)
print("13. TEST LOAD MODEL (Verifikasi)")
print("="*60)

test_model = joblib.load(save_path + 'random_forest_model.joblib')
test_scaler = joblib.load(save_path + 'scaler.joblib')
test_target_encoder = joblib.load(save_path + 'target_encoder.joblib')
test_occupation_mapping = joblib.load(save_path + 'occupation_category_mapping.joblib')

sample_data = pd.DataFrame({
    'Age': [30],
    'Sleep Duration': [7],
    'Heart Rate': [70],
    'Daily Steps': [7000],
    'Systolic_BP': [120],
    'Diastolic_BP': [80],
    'Gender_Encoded': [0],
    'Occupation_Encoded': [5],  # encoding untuk Accountant (default Business)
    'BMI Category_Encoded': [1]
})

sample_data[numeric_features] = test_scaler.transform(sample_data[numeric_features])
test_pred = test_model.predict(sample_data)
test_class = test_target_encoder.inverse_transform(test_pred)[0]

print(f"✓ Model berhasil di-load ulang!")
print(f"🔮 Hasil prediksi test: {test_class}")
print(f"📋 Occupation mapping tersedia: {list(test_occupation_mapping.keys())}")

# ============================================
# 16. RINGKASAN HASIL
# ============================================
print("\n" + "="*60)
print("📊 RINGKASAN HASIL KLASIFIKASI")
print("="*60)
print(f"""
┌─────────────────────────────────────────────────┐
│             METRIK EVALUASI                      │
├─────────────────────────────────────────────────┤
│  📈 Accuracy  : {acc_best:.4f} ({acc_best*100:.2f}%)                    │
│  📈 Precision : {prec_best:.4f} ({prec_best*100:.2f}%)                    │
│  📈 Recall    : {rec_best:.4f} ({rec_best*100:.2f}%)                    │
│  📈 F1-Score  : {f1_best:.4f} ({f1_best*100:.2f}%)                    │
├─────────────────────────────────────────────────┤
│  📊 CV Accuracy Mean : {cv_scores.mean():.4f} ({cv_scores.mean()*100:.2f}%)          │
│  📊 CV F1-Macro Mean : {cv_f1_scores.mean():.4f} ({cv_f1_scores.mean()*100:.2f}%)          │
│  📊 ROC-AUC (Micro)  : {roc_auc_micro:.4f} ({roc_auc_micro*100:.2f}%)                    │
├─────────────────────────────────────────────────┤
│  🎯 Overfitting Status: {overfitting_status:<32} │
│  📈 Train-Test Gap   : {gap_final:.4f}                                         │
└─────────────────────────────────────────────────┘

🎯 Kategori Aktivitas Fisik:
  ⚪ Rendah  : ≤ 30
  🟡 Sedang  : 31 - 60
  🟢 Tinggi  : > 60

📁 MODEL TERSIMPAN DI GOOGLE DRIVE:
   {save_path}

📄 File yang tersimpan:
   - random_forest_model.joblib
   - scaler.joblib
   - target_encoder.joblib
   - label_encoders.joblib
   - feature_columns.joblib
   - numeric_features.joblib
   - overfitting_analysis.joblib
   - occupation_category_mapping.joblib
   - occupation_detail_mapping.joblib
   - occupation_dropdown_labels.joblib
   - occupation_categories.joblib
""")

print("="*60)
print("✅ PROSES SELESAI! ✅")
print("="*60)