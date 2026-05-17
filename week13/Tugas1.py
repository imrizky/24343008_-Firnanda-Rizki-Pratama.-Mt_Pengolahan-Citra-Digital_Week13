import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn import svm
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.decomposition import PCA
from skimage.feature import hog # Untuk ekstraksi fitur citra

# ==========================================
# 1. LOAD DATASET CITRA ( MNIST 1000 sampel)
# ==========================================
print("Loading MNIST dataset...")
X_raw, y_raw = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
# Ambil sampel 1000 gambar agar running tidak terlalu lama
X_raw, y_raw = X_raw[:1000], y_raw[:1000] 

# ==========================================
# 2. EKSTRAKSI FITUR (Contoh: HOG)
# ==========================================
print("Extracting HOG features...")
X_features = []
for img in X_raw:
    # Reshape kembali ke bentuk gambar 28x28
    img_2d = img.reshape(28, 28)
    # Ekstrak HOG
    features = hog(img_2d, orientations=9, pixels_per_cell=(8, 8), 
                   cells_per_block=(2, 2), visualize=False)
    X_features.append(features)

X_features = np.array(X_features)

# Split data (Stratified otomatis jika y adalah klasifikasi)
X_train, X_test, y_train, y_test = train_test_split(
    X_features, y_raw, test_size=0.3, random_state=42, stratify=y_raw
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 3. TUNING KNN (GridSearchCV)
# ==========================================
print("\nTuning KNN...")
knn_param_grid = {
    'n_neighbors': [1, 3, 5, 7, 9, 11],
    'metric': ['euclidean', 'manhattan', 'minkowski']
}
knn_grid = GridSearchCV(KNeighborsClassifier(), knn_param_grid, cv=5, scoring='accuracy')

start_time = time.time()
knn_grid.fit(X_train_scaled, y_train)
knn_train_time = time.time() - start_time

# ==========================================
# 4. TUNING SVM (GridSearchCV)
# ==========================================
print("Tuning SVM...")
svm_param_grid = [
    {'kernel': ['linear'], 'C': [0.1, 1, 10, 100]},
    {'kernel': ['rbf', 'poly'], 'C': [0.1, 1, 10, 100], 'gamma': [0.001, 0.01, 0.1, 1]}
]
svm_grid = GridSearchCV(svm.SVC(probability=True, random_state=42), svm_param_grid, cv=5, scoring='accuracy')

start_time = time.time()
svm_grid.fit(X_train_scaled, y_train)
svm_train_time = time.time() - start_time

# ==========================================
# 5. EVALUASI DAN WAKTU INFERENCE
# ==========================================
best_knn = knn_grid.best_estimator_
best_svm = svm_grid.best_estimator_

print(f"\nBest KNN: {knn_grid.best_params_}")
print(f"Best SVM: {svm_grid.best_params_}")

# Inference KNN
start_time = time.time()
y_pred_knn = best_knn.predict(X_test_scaled)
knn_inf_time = time.time() - start_time

# Inference SVM
start_time = time.time()
y_pred_svm = best_svm.predict(X_test_scaled)
svm_inf_time = time.time() - start_time

# Cetak Laporan Performa Lengkap (Accuracy, Precision, Recall, F1)
print("\n=== PERFORMA BEST KNN ===")
print(classification_report(y_test, y_pred_knn))
print(f"Training Time: {knn_train_time:.4f}s | Inference Time: {knn_inf_time:.4f}s")

print("\n=== PERFORMA BEST SVM ===")
print(classification_report(y_test, y_pred_svm))
print(f"Training Time: {svm_train_time:.4f}s | Inference Time: {svm_inf_time:.4f}s")

# ==========================================
# 6. VISUALISASI CONFUSION MATRIX
# ==========================================
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ConfusionMatrixDisplay.from_estimator(best_knn, X_test_scaled, y_test, ax=ax[0], cmap='Blues')
ax[0].set_title("Confusion Matrix - KNN")

ConfusionMatrixDisplay.from_estimator(best_svm, X_test_scaled, y_test, ax=ax[1], cmap='Reds')
ax[1].set_title("Confusion Matrix - SVM")
plt.tight_layout()
plt.show()

# Note: Untuk PCA Decision Boundary dan Learning Curve silakan ditambahkan 
# menggunakan modul `PCA` dan `learning_curve` sesuai kebutuhan laporanmu.