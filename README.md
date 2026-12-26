# 🍅 TomatoGuard
### Klasifikasi Penyakit Daun Tomat Menggunakan Deep Learning dan Grad-CAM

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://USERNAME-tomatoguard.streamlit.app)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.16+](https://img.shields.io/badge/TensorFlow-2.16+-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-red?logo=streamlit)](https://streamlit.io/)

<div align="center">

<!-- AUTO:badges -->
<img src="https://img.shields.io/badge/Best%20Accuracy-96.4%25-brightgreen" alt="Best Accuracy"> <img src="https://img.shields.io/badge/Models-4%20%2B%20Ensemble-blue" alt="Models"> <img src="https://img.shields.io/badge/Classes-10-purple" alt="Classes"> <img src="https://img.shields.io/badge/Images-11.000-orange" alt="Images">
<!-- /AUTO:badges -->

</div>

---

## 📋 Daftar Isi
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Arsitektur Model](#️-arsitektur-model)
- [Perbandingan Performa](#-perbandingan-performa)
- [Performa per Kelas](#-performa-per-kelas)
- [Analisis Error](#-analisis-error)
- [Perbandingan Menyeluruh](#-perbandingan-menyeluruh)
- [Fitur Web](#-fitur-web)
- [Instalasi](#-instalasi)
- [Penggunaan](#-penggunaan)
- [Deployment](#-deployment)
- [Live Demo](#-live-demo)
- [Struktur Proyek](#-struktur-proyek)
- [Teknologi](#️-teknologi)

---

## 🎯 Overview

TomatoGuard adalah sistem klasifikasi **penyakit daun tomat** berbasis deep learning yang mengenali **10 kondisi daun** (9 penyakit + daun sehat) dari satu foto. Proyek ini membandingkan **empat arsitektur** (Custom CNN, MobileNetV2, ResNet50, dan InceptionV3) serta ensemble-nya. Setiap prediksi dijelaskan dengan **Grad-CAM** sehingga terlihat bagian daun mana yang dipakai model untuk memutuskan.

### 🌱 Latar Belakang
Tomat adalah komoditas hortikultura penting, tetapi produktivitasnya mudah turun karena penyakit daun seperti *late blight*, *early blight*, bercak bakteri, dan virus keriting kuning. Petani biasanya mengenali penyakit secara visual, padahal beberapa gejala terlihat mirip (misalnya *early blight* dan *target spot* sama-sama memiliki cincin konsentris). Kesalahan diagnosis berarti penanganan yang salah.

### 🎯 Tujuan
1. Membangun model klasifikasi citra untuk 10 kondisi daun tomat.
2. Membandingkan CNN yang dilatih dari nol dengan tiga model *transfer learning* berdasarkan accuracy, precision, recall, F1-score, waktu inferensi, dan ukuran model.
3. Menambahkan **Explainable AI (Grad-CAM)** agar keputusan model bisa dipahami.
4. Men-deploy model sebagai **Streamlit** dengan tampilan web custom (HTML, CSS, JavaScript) sebagai *custom component* yang bisa diakses publik.

### 🎓 Konteks Akademik
- **Mata kuliah:** Praktikum Machine Learning
- **Institusi:** Laboratorium Informatika, Universitas Muhammadiyah Malang
- **Jenis proyek:** Ujian Akhir Praktikum (UAP), Kelas B

### 🌟 Highlight Proyek
- Empat model deep learning: 1 dari nol + 3 transfer learning
- Ensemble (rata-rata probabilitas) sebagai *accuracy improvement*
- Grad-CAM interaktif untuk setiap model
- Analisis error lengkap: pasangan kelas tertukar, confidence, contoh salah klasifikasi
- README terisi otomatis dari hasil training (`scripts/fill_readme.py`)

---

## 📊 Dataset

### Informasi Dataset
- **Sumber:** [Hugging Face · Project-AgML/tomato_leaf_disease](https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease)
- **Sumber asli:** [Kaggle · kaustubhb999/tomatoleaf](https://www.kaggle.com/datasets/kaustubhb999/tomatoleaf) (turunan PlantVillage)
- **Lisensi:** CC0-1.0 (domain publik)
- **Jumlah:** 11.000 gambar RGB, 256×256 piksel (di-*resize* ke 224×224 untuk training)
- **Kelas (10):** Bacterial Spot, Early Blight, Healthy, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Tomato Mosaic Virus, Tomato Yellow Leaf Curl Virus
- **Split:** stratified 70% train / 15% validasi / 15% test

### Distribusi Kelas
<!-- AUTO:dataset -->
| Kelas | Nama Indonesia | Train | Validasi | Test | Total |
|---|---|---|---|---|---|
| **Bacterial Spot** | Bercak Bakteri | 770 | 165 | 165 | 1100 |
| **Early Blight** | Bercak Kering (Early Blight) | 770 | 165 | 165 | 1100 |
| **Healthy** | Daun Sehat | 770 | 165 | 165 | 1100 |
| **Late Blight** | Busuk Daun (Late Blight) | 770 | 165 | 165 | 1100 |
| **Leaf Mold** | Jamur Daun (Leaf Mold) | 770 | 165 | 165 | 1100 |
| **Septoria Leaf Spot** | Bercak Daun Septoria | 770 | 165 | 165 | 1100 |
| **Spider Mites Two-spotted Spider Mite** | Tungau Laba-laba | 770 | 165 | 165 | 1100 |
| **Target Spot** | Bercak Target | 770 | 165 | 165 | 1100 |
| **Tomato Mosaic Virus** | Virus Mosaik Tomat | 770 | 165 | 165 | 1100 |
| **Tomato Yellow Leaf Curl Virus** | Virus Keriting Kuning (TYLCV) | 770 | 165 | 165 | 1100 |
| **Total** | | **7700** | **1650** | **1650** | **11000** |

```
Bercak Bakteri         ██████████████████████████████ 10.0%
Bercak Kering (Early B ██████████████████████████████ 10.0%
Daun Sehat             ██████████████████████████████ 10.0%
Busuk Daun (Late Bligh ██████████████████████████████ 10.0%
Jamur Daun (Leaf Mold) ██████████████████████████████ 10.0%
Bercak Daun Septoria   ██████████████████████████████ 10.0%
Tungau Laba-laba       ██████████████████████████████ 10.0%
Bercak Target          ██████████████████████████████ 10.0%
Virus Mosaik Tomat     ██████████████████████████████ 10.0%
Virus Keriting Kuning  ██████████████████████████████ 10.0%
```

![Distribusi kelas](static/results/class_distribution.png)

![Contoh gambar per kelas](static/results/sample_images.png)
<!-- /AUTO:dataset -->

### ⚖️ Augmentasi & Keseimbangan Kelas
- Dataset **seimbang** (1.100 gambar per kelas), sehingga *class weight* bernilai 1.0 untuk semua kelas.
- Jumlah data sudah di atas syarat minimum (5.000 gambar), jadi **tidak ada augmentasi offline** yang menambah jumlah file. Batas rasio augmentasi 1:4 tetap aman.
- **Augmentasi online** diterapkan acak di setiap epoch: flip horizontal/vertikal, rotasi ±15%, zoom ±15%, kontras ±15%, dan kecerahan ±10%.

---

## 🏗️ Arsitektur Model

Semua model memakai input **224×224×3** dan output **Dense(10, softmax)**, dengan loss *categorical crossentropy* + *label smoothing* 0.1, optimizer Adam, serta callback EarlyStopping, ReduceLROnPlateau, dan ModelCheckpoint (val_accuracy terbaik).

### 1️⃣ Custom CNN (Convolutional Neural Network)

**Arsitektur:**
```
Input (224×224×3), skala [0, 1]
    ↓
Blok 1: [Conv2D(32, 3×3) → BatchNorm → ReLU] ×2 → MaxPool → Dropout(0.25)
    ↓
Blok 2: [Conv2D(64, 3×3) → BatchNorm → ReLU] ×2 → MaxPool → Dropout(0.25)
    ↓
Blok 3: [Conv2D(128, 3×3) → BatchNorm → ReLU] ×2 → MaxPool → Dropout(0.25)
    ↓
Blok 4: [Conv2D(256, 3×3) → BatchNorm → ReLU] ×2      ← layer Grad-CAM: cnn_last_relu (28×28)
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, ReLU, L2) → Dropout(0.5)
    ↓
Dense(10, softmax)
```

**Ciri utama:**
- 4 blok konvolusi dengan filter bertambah (32 → 64 → 128 → 256), masing-masing 2 lapis Conv
- Batch Normalization setelah setiap Conv, regularisasi L2 (1e-4)
- Global Average Pooling untuk mengurangi overfitting
- Total parameter: **±1,24 juta**, semuanya dilatih dari nol

**Konfigurasi training:**
- Optimizer: Adam (lr = 1e-3), batch size 32
- Epoch: maks. 30 (EarlyStopping patience 6)

---

### 2️⃣ MobileNetV2 (Arsitektur Mobile yang Efisien)

**Arsitektur:**
```
MobileNetV2 (pretrained ImageNet, input [-1, 1])
    ↓   layer Grad-CAM: out_relu (7×7×1280)
GlobalAveragePooling2D
    ↓
Dropout(0.3)
    ↓
Dense(10, softmax)
```

**Strategi transfer learning:**
- **Tahap 1:** backbone dibekukan, head dilatih (maks. 8 epoch, lr 1e-3)
- **Tahap 2:** *fine-tuning* mulai `block_13_expand` (blok 13–16 + Conv terakhir), maks. 12 epoch, lr 1e-5, BatchNorm tetap beku
- Total parameter: **±2,27 juta**

**Keunggulan:** *depthwise separable convolution* + *inverted residual* membuatnya ringan dan cepat, cocok untuk perangkat mobile/edge.

---

### 3️⃣ ResNet50 (Residual Network)

**Arsitektur:**
```
ResNet50 (pretrained ImageNet, RGB→BGR + mean subtraction)
    ↓   layer Grad-CAM: conv5_block3_out (7×7×2048)
GlobalAveragePooling2D
    ↓
Dropout(0.3)
    ↓
Dense(10, softmax)
```

**Strategi transfer learning:**
- **Tahap 1:** backbone dibekukan, head dilatih (maks. 8 epoch, lr 1e-3)
- **Tahap 2:** *fine-tuning* stage `conv5` (mulai `conv5_block1_1_conv`), maks. 12 epoch, lr 1e-5
- Total parameter: **±23,6 juta**

**Keunggulan:** *residual (skip) connection* memungkinkan jaringan sangat dalam tanpa masalah *vanishing gradient*.

---

### 4️⃣ InceptionV3

**Arsitektur:**
```
InceptionV3 (pretrained ImageNet, input [-1, 1])
    ↓   layer Grad-CAM: mixed10 (5×5×2048)
GlobalAveragePooling2D
    ↓
Dropout(0.3)
    ↓
Dense(10, softmax)
```

**Strategi transfer learning:**
- **Tahap 1:** backbone dibekukan, head dilatih (maks. 8 epoch, lr 1e-3)
- **Tahap 2:** *fine-tuning* blok `mixed9` dan `mixed10` (setelah `mixed8`), maks. 12 epoch, lr 1e-5
- Total parameter: **±21,8 juta**

**Keunggulan:** modul Inception memproses beberapa ukuran filter (1×1, 3×3, 5×5 terfaktorisasi) secara paralel, sehingga bisa menangkap bercak kecil maupun area lesi besar sekaligus.

---

### 5️⃣ Ensemble
Rata-rata probabilitas keempat model. Ensemble biasanya menaikkan stabilitas karena kesalahan tiap model berbeda-beda, dengan biaya waktu inferensi gabungan semua model.

### 🔍 Grad-CAM
Gradien skor kelas terhadap feature map konvolusi terakhir dirata-ratakan per channel menjadi bobot, lalu dijumlahkan dengan bobot tersebut, dilewatkan ke ReLU, dan dinormalisasi. Hasilnya adalah peta panas area yang paling memengaruhi prediksi.

---

## 📊 Perbandingan Performa

### 🏆 Hasil pada Test Set
<!-- AUTO:overall -->
| Model | Accuracy | Precision | Recall | F1 (macro) | Parameter | Trainable (akhir) | Ukuran | Inferensi | Epoch |
|---|---|---|---|---|---|---|---|---|---|
| Custom CNN | 84.2% | 87.2% | 84.2% | 84.7% | 1.24 M | 1.24 M | 5.1 MB | 2.04 ms | 19 |
| MobileNetV2 | 90.0% | 90.7% | 90.0% | 89.9% | 2.27 M | 1.68 M | 9.7 MB | 4.89 ms | 20 |
| **ResNet50** 🏆 | **96.4%** | 96.5% | 96.4% | **96.4%** | 23.61 M | 14.97 M | 95.1 MB | 6.53 ms | 20 |
| InceptionV3 | 90.5% | 90.8% | 90.5% | 90.4% | 21.82 M | 11.13 M | 88.4 MB | 24.84 ms | 20 |
| Ensemble (rata-rata) | 96.2% | 96.3% | 96.2% | 96.2% | - | - | - | 38.31 ms | - |

```
Accuracy (test set)
ResNet50              ███████████████████████████████████████ 96.4%
Ensemble (rata-rata)  ██████████████████████████████████████ 96.2%
InceptionV3           ████████████████████████████████████ 90.5%
MobileNetV2           ████████████████████████████████████ 90.0%
Custom CNN            ██████████████████████████████████ 84.2%
```

![Perbandingan metrik](static/results/model_comparison.png)
<!-- /AUTO:overall -->

### 📈 Kurva Accuracy & Loss
<!-- AUTO:curves -->
#### Custom CNN
![Kurva training Custom CNN](static/results/curves_cnn.png)

#### MobileNetV2
![Kurva training MobileNetV2](static/results/curves_mobilenetv2.png)

#### ResNet50
![Kurva training ResNet50](static/results/curves_resnet50.png)

#### InceptionV3
![Kurva training InceptionV3](static/results/curves_inceptionv3.png)
<!-- /AUTO:curves -->

---

## 🎯 Performa per Kelas
<!-- AUTO:perclass -->
![F1 per kelas](static/results/f1_per_class.png)

### 1. Bercak Bakteri (`Bacterial Spot`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 0.894 | 0.976 | 0.933 | 165 |
| MobileNetV2 | 0.876 | 0.945 | 0.910 | 165 |
| **ResNet50** | 0.969 | 0.958 | **0.963** | 165 |
| InceptionV3 | 0.875 | 0.933 | 0.903 | 165 |
| Ensemble (rata-rata) | 0.942 | 0.982 | 0.961 | 165 |

**Terbaik: ResNet50**  (F1 0.963)

### 2. Bercak Kering (Early Blight) (`Early Blight`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 0.938 | 0.739 | 0.827 | 165 |
| MobileNetV2 | 0.964 | 0.642 | 0.771 | 165 |
| **ResNet50** | 0.986 | 0.861 | **0.919** | 165 |
| InceptionV3 | 0.923 | 0.727 | 0.814 | 165 |
| Ensemble (rata-rata) | 1.000 | 0.830 | 0.907 | 165 |

**Terbaik: ResNet50**  (F1 0.919)

### 3. Daun Sehat (`Healthy`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 0.577 | 1.000 | 0.732 | 165 |
| MobileNetV2 | 0.931 | 0.982 | 0.956 | 165 |
| ResNet50 | 0.927 | 1.000 | 0.962 | 165 |
| InceptionV3 | 0.941 | 0.970 | 0.955 | 165 |
| **Ensemble (rata-rata)** | 0.932 | 1.000 | **0.965** | 165 |

**Terbaik: Ensemble (rata-rata)**  (F1 0.965)

### 4. Busuk Daun (Late Blight) (`Late Blight`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 0.904 | 0.855 | 0.879 | 165 |
| MobileNetV2 | 0.902 | 0.891 | 0.896 | 165 |
| ResNet50 | 0.953 | 0.976 | 0.964 | 165 |
| InceptionV3 | 0.834 | 0.915 | 0.873 | 165 |
| **Ensemble (rata-rata)** | 0.948 | 0.988 | **0.967** | 165 |

**Terbaik: Ensemble (rata-rata)**  (F1 0.967)

### 5. Jamur Daun (Leaf Mold) (`Leaf Mold`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 0.978 | 0.824 | 0.895 | 165 |
| MobileNetV2 | 0.872 | 0.909 | 0.890 | 165 |
| ResNet50 | 0.982 | 0.970 | 0.976 | 165 |
| InceptionV3 | 0.961 | 0.897 | 0.928 | 165 |
| **Ensemble (rata-rata)** | 0.994 | 0.970 | **0.982** | 165 |

**Terbaik: Ensemble (rata-rata)**  (F1 0.982)

### 6. Bercak Daun Septoria (`Septoria Leaf Spot`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 0.963 | 0.782 | 0.863 | 165 |
| MobileNetV2 | 0.898 | 0.903 | 0.900 | 165 |
| **ResNet50** | 0.970 | 0.988 | **0.979** | 165 |
| InceptionV3 | 0.896 | 0.885 | 0.890 | 165 |
| Ensemble (rata-rata) | 0.970 | 0.976 | 0.973 | 165 |

**Terbaik: ResNet50**  (F1 0.979)

### 7. Tungau Laba-laba (`Spider Mites Two-spotted Spider Mite`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 0.778 | 0.745 | 0.762 | 165 |
| MobileNetV2 | 0.894 | 0.921 | 0.907 | 165 |
| **ResNet50** | 0.959 | 0.994 | **0.976** | 165 |
| InceptionV3 | 0.852 | 0.939 | 0.893 | 165 |
| Ensemble (rata-rata) | 0.958 | 0.976 | 0.967 | 165 |

**Terbaik: ResNet50**  (F1 0.976)

### 8. Bercak Target (`Target Spot`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 0.693 | 0.739 | 0.716 | 165 |
| MobileNetV2 | 0.755 | 0.933 | 0.835 | 165 |
| **ResNet50** | 0.906 | 0.933 | **0.919** | 165 |
| InceptionV3 | 0.815 | 0.855 | 0.834 | 165 |
| Ensemble (rata-rata) | 0.891 | 0.939 | 0.914 | 165 |

**Terbaik: ResNet50**  (F1 0.919)

### 9. Virus Mosaik Tomat (`Tomato Mosaic Virus`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 1.000 | 0.891 | 0.942 | 165 |
| MobileNetV2 | 1.000 | 0.921 | 0.959 | 165 |
| **ResNet50** | 1.000 | 1.000 | **1.000** | 165 |
| InceptionV3 | 0.988 | 0.982 | 0.985 | 165 |
| Ensemble (rata-rata) | 1.000 | 1.000 | 1.000 | 165 |

**Terbaik: ResNet50** (F1 1.000)

### 10. Virus Keriting Kuning (TYLCV) (`Tomato Yellow Leaf Curl Virus`)

| Model | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Custom CNN | 0.993 | 0.867 | 0.926 | 165 |
| MobileNetV2 | 0.975 | 0.952 | 0.963 | 165 |
| **ResNet50** | 1.000 | 0.964 | **0.981** | 165 |
| InceptionV3 | 0.994 | 0.945 | 0.969 | 165 |
| Ensemble (rata-rata) | 1.000 | 0.958 | 0.978 | 165 |

**Terbaik: ResNet50**  (F1 0.981)
<!-- /AUTO:perclass -->

---

## 🔍 Analisis Error

Untuk setiap model dianalisis:
- **Pola kesalahan:** pasangan kelas yang paling sering tertukar, persentasenya terhadap error kelas aktual, dan rata-rata confidence.
- **Analisis confidence:** rata-rata confidence saat benar vs salah. *Gap* yang besar berarti model "tahu saat ia ragu".
- **Tingkat confidence error:** rendah (<0.6), sedang (0.6–0.8), tinggi (≥0.8). Error dengan confidence tinggi menandakan kesalahan sistematis.

<!-- AUTO:error -->
### Custom CNN

#### Pola kesalahan (pasangan kelas tertukar)

| Aktual | Prediksi | Jumlah | % dari error kelas aktual | Rata-rata confidence |
|---|---|---|---|---|
| Target Spot | Healthy | 37 | 86.0% | 0.696 |
| Spider Mites Two-spotted Spider Mite | Healthy | 28 | 66.7% | 0.704 |
| Early Blight | Target Spot | 19 | 44.2% | 0.529 |
| Septoria Leaf Spot | Healthy | 18 | 50.0% | 0.747 |
| Spider Mites Two-spotted Spider Mite | Target Spot | 14 | 33.3% | 0.611 |
| Tomato Yellow Leaf Curl Virus | Spider Mites Two-spotted Spider Mite | 12 | 54.5% | 0.588 |

#### Analisis confidence

- Total error: **261** dari 1650 gambar test
- Confidence prediksi benar: **0.800**
- Confidence prediksi salah: **0.583**
- **Gap confidence: 0.217**

| Tingkat confidence | Jumlah error | Persentase |
|---|---|---|
| rendah (<0.6) | 147 | 56.3% |
| sedang (0.6-0.8) | 72 | 27.6% |
| tinggi (>=0.8) | 42 | 16.1% |

ℹ️ 16.1% error terjadi dengan confidence tinggi (≥0.8).

#### Confusion matrix
![Confusion matrix Custom CNN](static/results/cm_cnn.png)

#### Visualisasi analisis error
![Analisis error Custom CNN](static/results/error_analysis_cnn.png)

#### Contoh salah klasifikasi
![Contoh salah klasifikasi Custom CNN](static/results/misclassified_cnn.png)

---

### MobileNetV2

#### Pola kesalahan (pasangan kelas tertukar)

| Aktual | Prediksi | Jumlah | % dari error kelas aktual | Rata-rata confidence |
|---|---|---|---|---|
| Early Blight | Target Spot | 24 | 40.7% | 0.534 |
| Early Blight | Leaf Mold | 9 | 15.3% | 0.417 |
| Early Blight | Septoria Leaf Spot | 9 | 15.3% | 0.442 |
| Early Blight | Late Blight | 9 | 15.3% | 0.649 |
| Spider Mites Two-spotted Spider Mite | Target Spot | 8 | 61.5% | 0.485 |
| Late Blight | Leaf Mold | 7 | 38.9% | 0.474 |

#### Analisis confidence

- Total error: **165** dari 1650 gambar test
- Confidence prediksi benar: **0.806**
- Confidence prediksi salah: **0.491**
- **Gap confidence: 0.315**

| Tingkat confidence | Jumlah error | Persentase |
|---|---|---|
| rendah (<0.6) | 127 | 77.0% |
| sedang (0.6-0.8) | 29 | 17.6% |
| tinggi (>=0.8) | 9 | 5.5% |

ℹ️ 5.5% error terjadi dengan confidence tinggi (≥0.8).

#### Confusion matrix
![Confusion matrix MobileNetV2](static/results/cm_mobilenetv2.png)

#### Visualisasi analisis error
![Analisis error MobileNetV2](static/results/error_analysis_mobilenetv2.png)

#### Contoh salah klasifikasi
![Contoh salah klasifikasi MobileNetV2](static/results/misclassified_mobilenetv2.png)

---

### ResNet50 (Model Terbaik)

#### Pola kesalahan (pasangan kelas tertukar)

| Aktual | Prediksi | Jumlah | % dari error kelas aktual | Rata-rata confidence |
|---|---|---|---|---|
| Early Blight | Target Spot | 10 | 43.5% | 0.544 |
| Target Spot | Healthy | 6 | 54.5% | 0.554 |
| Early Blight | Late Blight | 5 | 21.7% | 0.581 |
| Target Spot | Spider Mites Two-spotted Spider Mite | 3 | 27.3% | 0.445 |
| Tomato Yellow Leaf Curl Virus | Bacterial Spot | 3 | 50.0% | 0.703 |
| Early Blight | Bacterial Spot | 2 | 8.7% | 0.392 |

#### Analisis confidence

- Total error: **59** dari 1650 gambar test
- Confidence prediksi benar: **0.849**
- Confidence prediksi salah: **0.518**
- **Gap confidence: 0.331**

| Tingkat confidence | Jumlah error | Persentase |
|---|---|---|
| rendah (<0.6) | 47 | 79.7% |
| sedang (0.6-0.8) | 8 | 13.6% |
| tinggi (>=0.8) | 4 | 6.8% |

ℹ️ 6.8% error terjadi dengan confidence tinggi (≥0.8).

#### Confusion matrix
![Confusion matrix ResNet50](static/results/cm_resnet50.png)

#### Visualisasi analisis error
![Analisis error ResNet50](static/results/error_analysis_resnet50.png)

#### Contoh salah klasifikasi
![Contoh salah klasifikasi ResNet50](static/results/misclassified_resnet50.png)

---

### InceptionV3

#### Pola kesalahan (pasangan kelas tertukar)

| Aktual | Prediksi | Jumlah | % dari error kelas aktual | Rata-rata confidence |
|---|---|---|---|---|
| Early Blight | Late Blight | 14 | 31.1% | 0.488 |
| Early Blight | Target Spot | 12 | 26.7% | 0.539 |
| Target Spot | Spider Mites Two-spotted Spider Mite | 8 | 33.3% | 0.444 |
| Early Blight | Bacterial Spot | 6 | 13.3% | 0.502 |
| Target Spot | Healthy | 6 | 25.0% | 0.443 |
| Spider Mites Two-spotted Spider Mite | Target Spot | 6 | 60.0% | 0.575 |

#### Analisis confidence

- Total error: **157** dari 1650 gambar test
- Confidence prediksi benar: **0.798**
- Confidence prediksi salah: **0.472**
- **Gap confidence: 0.326**

| Tingkat confidence | Jumlah error | Persentase |
|---|---|---|
| rendah (<0.6) | 129 | 82.2% |
| sedang (0.6-0.8) | 22 | 14.0% |
| tinggi (>=0.8) | 6 | 3.8% |

ℹ️ 3.8% error terjadi dengan confidence tinggi (≥0.8).

#### Confusion matrix
![Confusion matrix InceptionV3](static/results/cm_inceptionv3.png)

#### Visualisasi analisis error
![Analisis error InceptionV3](static/results/error_analysis_inceptionv3.png)

#### Contoh salah klasifikasi
![Contoh salah klasifikasi InceptionV3](static/results/misclassified_inceptionv3.png)

---

### Ensemble (rata-rata)

#### Pola kesalahan (pasangan kelas tertukar)

| Aktual | Prediksi | Jumlah | % dari error kelas aktual | Rata-rata confidence |
|---|---|---|---|---|
| Early Blight | Target Spot | 14 | 50.0% | 0.449 |
| Early Blight | Late Blight | 6 | 21.4% | 0.524 |
| Target Spot | Healthy | 6 | 60.0% | 0.484 |
| Tomato Yellow Leaf Curl Virus | Bacterial Spot | 6 | 85.7% | 0.471 |
| Early Blight | Spider Mites Two-spotted Spider Mite | 3 | 10.7% | 0.283 |
| Early Blight | Septoria Leaf Spot | 3 | 10.7% | 0.387 |

#### Analisis confidence

- Total error: **63** dari 1650 gambar test
- Confidence prediksi benar: **0.775**
- Confidence prediksi salah: **0.430**
- **Gap confidence: 0.345**

| Tingkat confidence | Jumlah error | Persentase |
|---|---|---|
| rendah (<0.6) | 57 | 90.5% |
| sedang (0.6-0.8) | 5 | 7.9% |
| tinggi (>=0.8) | 1 | 1.6% |

ℹ️ 1.6% error terjadi dengan confidence tinggi (≥0.8).

#### Confusion matrix
![Confusion matrix Ensemble (rata-rata)](static/results/cm_ensemble.png)

#### Visualisasi analisis error
![Analisis error Ensemble (rata-rata)](static/results/error_analysis_ensemble.png)
<!-- /AUTO:error -->

### Grad-CAM pada Contoh Test Set
![Grad-CAM](static/results/gradcam_examples.png)

---

## 📊 Perbandingan Menyeluruh

### Kelebihan & Kekurangan (berdasarkan hasil)
<!-- AUTO:strengths -->
| Model |  Kelebihan (dari hasil) | Kekurangan (dari hasil) |
|---|---|---|
| **Custom CNN** | • Peringkat F1 #4 (84.7%)<br>• Terbaik di Virus Mosaik Tomat (F1 0.94)<br>• Inferensi tercepat (2.0 ms)<br>• Ukuran terkecil (5.1 MB)<br>• Gap confidence 0.217 | • Terlemah di Bercak Target (F1 0.72) |
| **MobileNetV2** | • Peringkat F1 #3 (89.9%)<br>• Terbaik di Virus Keriting Kuning (TYLCV) (F1 0.96)<br>• Gap confidence 0.315 | • Terlemah di Bercak Kering (Early Blight) (F1 0.77)<br>• Inferensi 2.4× lebih lambat dari Custom CNN |
| **ResNet50** | • Peringkat F1 #1 (96.4%)<br>• Terbaik di Virus Mosaik Tomat (F1 1.00)<br>• Gap confidence 0.331 | • Terlemah di Bercak Kering (Early Blight) (F1 0.92)<br>• Inferensi 3.2× lebih lambat dari Custom CNN<br>• Ukuran besar (95 MB) |
| **InceptionV3** | • Peringkat F1 #2 (90.4%)<br>• Terbaik di Virus Mosaik Tomat (F1 0.98)<br>• Gap confidence 0.326 | • Terlemah di Bercak Kering (Early Blight) (F1 0.81)<br>• Inferensi 12.2× lebih lambat dari Custom CNN<br>• Ukuran besar (88 MB) |
<!-- /AUTO:strengths -->

### Karakteristik Arsitektur

| Model | Jenis | Parameter |  Cocok untuk |
|---|---|---|---|
| **Custom CNN** | Dari nol | ±1,2 juta | Pembanding (*baseline*), perangkat dengan sumber daya terbatas |
| **MobileNetV2** | Transfer learning | ±2,3 juta | Aplikasi mobile, *edge device*, inferensi real-time |
| **ResNet50** | Transfer learning | ±23,6 juta | Server dengan sumber daya cukup, fitur yang dalam |
| **InceptionV3** | Transfer learning | ±21,8 juta | Objek dengan skala bervariasi (bercak kecil–besar) |
| **Ensemble** | Gabungan 4 model | ±49 juta | Saat akurasi & stabilitas lebih penting dari kecepatan |

### 📝 Ringkasan Analisis
<!-- AUTO:summary -->
1. **ResNet50** adalah model tunggal terbaik dengan F1 macro **96.40%**, selisih 5.96 poin dari InceptionV3.
2. Transfer learning (ResNet50) unggul **11.67 poin** F1 dibanding Custom CNN yang dilatih dari nol.
3. Model tercepat adalah **Custom CNN** (2.04 ms/gambar), dan yang terkecil adalah **Custom CNN** (5.1 MB).
4. Ensemble menghasilkan F1 **96.15%** (-0.25 poin dari model tunggal terbaik).
5. Kelas tersulit untuk model terbaik adalah **Bercak Kering (Early Blight)** (F1 0.919).
6. Kesalahan paling sering pada model terbaik: **Early Blight → Target Spot** (10 gambar).
<!-- /AUTO:summary -->

**Keterbatasan:** foto PlantVillage diambil dengan latar seragam, sehingga akurasi pada foto lapangan (latar ramai, banyak daun, cahaya tidak merata) bisa lebih rendah.

---

## 🎨 Fitur Web

### 🖼️ Diagnosis dari Foto
- Unggah foto dengan klik, *drag & drop*, atau *paste*, atau pilih **contoh dari dataset**
- Pilih model: **Custom CNN, MobileNetV2, ResNet50, InceptionV3, atau Ensemble**
- Hasil berupa label penyakit, tingkat keyakinan (ring chart), dan **5 kemungkinan teratas**
- Peringatan otomatis bila keyakinan rendah (<50%)
- **Gejala khas & saran penanganan** untuk tiap penyakit
- Riwayat prediksi dalam satu sesi

### 🔥 Grad-CAM Interaktif
- Peta panas di atas foto dengan **slider transparansi**
- Tab per model saat memakai Ensemble
- Info area fokus dan prediksi masing-masing model

### 📊 Dashboard Perbandingan Model
- Tabel metrik semua model (model terbaik ditandai)
- Grafik metrik keseluruhan, **F1 per kelas**, dan **kurva akurasi validasi**
- **Confusion matrix interaktif** (hover untuk detail) per model
- Ringkasan analisis otomatis

### 📚 Panduan Penyakit
- Kartu 10 kondisi daun dengan foto, nama latin, tingkat bahaya, gejala, dan penanganan

### 📱 Responsif
Tampilan menyesuaikan desktop, tablet, dan ponsel.

---

## 🚀 Instalasi

### Prasyarat
- Python 3.10–3.12
- RAM 4 GB+ (memuat 4 model)
- GPU opsional (disarankan untuk training, misalnya Google Colab T4)

### Langkah 1: Clone repository
```bash
git clone https://github.com/USERNAME/tomatoguard-streamlit.git
cd tomatoguard-streamlit
```

### Langkah 2: Install dependensi
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

### Langkah 3: Training model
Pilih salah satu dari tiga cara berikut:

**A. Notebook (Google Colab, GPU T4)**: `notebook/TomatoGuard_Training.ipynb`
1. Buka di Colab, lalu pilih **Runtime → Change runtime type → T4 GPU** dan **Run all**.
2. Unduh `artifacts.zip` di akhir notebook (cadangannya juga tersimpan di Google Drive).
3. Pindahkan isinya ke proyek:
   ```bash
   python scripts/import_artifacts.py path/ke/artifacts.zip
   ```

**B. Script `train.py` lewat terminal (VS Code), dengan resume otomatis**

Hasil langsung masuk ke folder yang benar. Kalau proses **terputus** (Ctrl+C, laptop mati, Colab reset), cukup jalankan **perintah yang sama lagi**: model yang sudah selesai dilewati dan model yang sedang dilatih **dilanjutkan dari epoch terakhir**.

```bash
pip install -r requirements-train.txt
python train.py                                    # 4 model, default epoch
python train.py --epochs-head 5 --epochs-ft 8 --epochs-cnn 20   # versi lebih cepat
python train.py --models cnn mobilenetv2           # hanya sebagian model
python train.py --retrain resnet50                 # latih ulang model tertentu dari nol
```

Progres disimpan di `models/_progress/` (folder ini tidak ikut di-commit). Log lengkap tersimpan di `static/results/training_log.txt`.

> ⚠️ Di laptop tanpa GPU NVIDIA, training 4 model bisa memakan **beberapa jam**. Biarkan laptop menyala dan tercolok listrik, lalu matikan mode sleep. Kalau terputus, tinggal jalankan ulang.

**C. `train.py` di Colab + Google Drive** (GPU gratis, progres aman walau Colab terputus)

Upload folder proyek ke Google Drive, lalu jalankan di Colab:
```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/tomatoguard-streamlit
!pip -q install datasets
!python train.py --data-dir /content/data
```
Model, progres, dan grafik tersimpan langsung di Drive. Kalau Colab terputus, jalankan ulang **sel yang sama**, dan training lanjut dari epoch terakhir. `--data-dir /content/data` membuat gambar training dibaca dari disk lokal Colab yang jauh lebih cepat daripada Drive. Setelah reset, folder ini otomatis dibuat ulang dalam beberapa menit.

> Estimasi waktu di Colab T4 sekitar 60–90 menit untuk keempat model.

### Langkah 4: Isi README otomatis
```bash
python scripts/fill_readme.py
```
Semua tabel hasil, performa per kelas, analisis error, dan grafik di README akan terisi dari `models/metrics.json`.

---

## 💻 Penggunaan

### Menjalankan secara lokal
```bash
streamlit run app.py
```
Buka `http://localhost:8501` di browser.

### Alur pemakaian
1. Pilih model di bagian **Diagnosis** (default: Ensemble).
2. Unggah foto daun tomat, atau klik salah satu **contoh**.
3. Klik **Analisis daun**.
4. Lihat hasil, geser slider **Grad-CAM**, dan baca saran penanganannya.
5. Buka bagian **Model** untuk membandingkan performa keempat model.

### Arsitektur Web
Halaman web dibuat sendiri dengan HTML, CSS, dan JavaScript (folder `frontend/`), lalu ditampilkan **layar penuh** oleh Streamlit sebagai *custom component*. Elemen bawaan Streamlit disembunyikan sehingga yang terlihat hanya web custom.

```
Browser ── frontend/ (HTML/CSS/JS) di dalam Streamlit custom component
   │   bridge.js → setComponentValue({ gambar, model })
   ▼
app.py (Streamlit) ──► inference.py
                        ├─ preprocessing 224×224 (sesuai tiap model)
                        ├─ Custom CNN / MobileNetV2 / ResNet50 / InceptionV3 / ensemble
                        └─ Grad-CAM ──► dikirim balik ke halaman (args.result)
```

---

## 🌐 Deployment

### Streamlit Community Cloud (gratis)
1. Push repo ke GitHub dengan **Git LFS** (file model ResNet50 dan InceptionV3 berukuran sekitar 90 MB):
   ```bash
   git lfs install
   git lfs track "*.keras"
   git add .gitattributes && git add .
   git commit -m "TomatoGuard: model + web"
   git push origin main
   ```
2. Buka [share.streamlit.io](https://share.streamlit.io), login dengan GitHub, lalu klik **Create app → Deploy a public app from GitHub**.
3. Isi **Repository** `USERNAME/tomatoguard-streamlit`, **Branch** `main`, dan **Main file path** `app.py`.
4. Di **Advanced settings**, pilih **Python 3.11**, lalu klik **Deploy**. Instalasi TensorFlow memakan waktu sekitar 3–5 menit.
5. Salin URL `https://....streamlit.app` ke bagian **Live Demo** dan ke spreadsheet.

---

## 🌐 Live Demo

### 🎉 Coba Sekarang!
Akses aplikasi di: **[TomatoGuard](https://USERNAME-tomatoguard.streamlit.app)** ← ganti setelah deploy

### Fitur Demo
- 4 model + ensemble
- Grad-CAM interaktif
- Dashboard perbandingan model
- Tanpa instalasi

---

## 📁 Struktur Proyek
```
tomatoguard-streamlit/
│
├── app.py                      # Aplikasi Streamlit: menampilkan web custom + prediksi
├── inference.py                # Load model, prediksi, Grad-CAM
├── disease_info.py             # Nama Indonesia, gejala & penanganan tiap kelas
├── train.py                    # Training 4 model sekali jalan
│
├── notebook/
│   └── TomatoGuard_Training.ipynb
│
├── frontend/                   # Tampilan web custom
│   ├── index.html              #   struktur halaman
│   ├── style.css               #   desain & responsif
│   ├── main.js                 #   logika interaktif & grafik
│   ├── bridge.js               #   komunikasi ke Streamlit (custom component)
│   ├── logo.svg
│   └── vendor/chart.umd.min.js
│
├── models/                     # Hasil training
│   ├── cnn_tomato.keras
│   ├── mobilenetv2_tomato.keras
│   ├── resnet50_tomato.keras
│   ├── inceptionv3_tomato.keras
│   ├── metrics.json
│   └── class_names.json
│
├── static/
│   ├── samples/                # 1 foto contoh per kelas
│   └── results/                # Grafik evaluasi (dipakai README)
│
├── scripts/
│   ├── import_artifacts.py     # Pindahkan artifacts.zip dari Colab ke folder proyek
│   └── fill_readme.py          # Isi otomatis tabel hasil di README
│
├── .streamlit/config.toml      # Pengaturan Streamlit
├── requirements.txt
├── requirements-train.txt
└── README.md
```

---

## 🛠️ Teknologi

- **Deep learning:** ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-orange?logo=tensorflow) ![Keras](https://img.shields.io/badge/Keras-3-red?logo=keras)
- **Pemrosesan data:** ![NumPy](https://img.shields.io/badge/NumPy-blue?logo=numpy) ![Pandas](https://img.shields.io/badge/Pandas-darkblue?logo=pandas) ![OpenCV](https://img.shields.io/badge/OpenCV-green?logo=opencv) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
- **Visualisasi (training):** ![Matplotlib](https://img.shields.io/badge/Matplotlib-blue) ![Seaborn](https://img.shields.io/badge/Seaborn-lightblue)
- **Web:** ![HTML5](https://img.shields.io/badge/HTML5-E34F26?logo=html5&logoColor=white) ![CSS3](https://img.shields.io/badge/CSS3-1572B6?logo=css3&logoColor=white) ![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black) ![Chart.js](https://img.shields.io/badge/Chart.js-4.4-FF6384?logo=chartdotjs&logoColor=white)
- **App framework:** ![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-red?logo=streamlit) (custom component)
- **Deployment:** ![Streamlit Cloud](https://img.shields.io/badge/Streamlit-Community%20Cloud-FF4B4B?logo=streamlit&logoColor=white)

---

## 📈 Pengembangan Selanjutnya
1. **Data lapangan:** menambah foto dengan latar alami agar model lebih tangguh di kebun.
2. **Deteksi multi-daun:** object detection (mis. YOLO) untuk foto berisi banyak daun.
3. **TensorFlow Lite:** konversi MobileNetV2 untuk aplikasi Android offline.
4. **Kalibrasi confidence:** *temperature scaling* agar confidence lebih jujur.
5. **Ensemble berbobot:** bobot tiap model berdasarkan performa validasi.

---

## 📚 Referensi

### Dataset
- Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv:1511.08060 (PlantVillage).
- Project AgML. *tomato_leaf_disease*. Hugging Face Datasets.

### Arsitektur Model
- Sandler, M., et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
- He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
- Szegedy, C., et al. (2016). *Rethinking the Inception Architecture for Computer Vision*. CVPR.
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.

---

## 👥 Kontributor
- **Fatimatus Zahroh** (202310370311271), Kelas B
  - Training & evaluasi model
  - Pengembangan web
  - Dokumentasi

---


## 📊 Quick Stats

<div align="center">

<!-- AUTO:quickstats -->
| Metrik | Nilai |
|---|---|
| 🎯 Akurasi terbaik | 96.4% (ResNet50) |
| 🏆 F1 macro terbaik | 0.964 (ResNet50) |
| 📦 Model dilatih | 4 + ensemble |
| 🍃 Kelas | 10 |
| 📸 Gambar test | 1.650 |
| ⚡ Inferensi tercepat | 2.0 ms (Custom CNN) |
<!-- /AUTO:quickstats -->

</div>

---

<div align="center">

**Dibuat untuk Ujian Akhir Praktikum Machine Learning · Universitas Muhammadiyah Malang · 2026**

</div>
