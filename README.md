# SPK Pemilihan Pola Gaya Hidup Sehat untuk Meningkatkan Performa Akademik Mahasiswa
# EduFit

Sistem Pendukung Keputusan (SPK) terintegrasi **Data Mining** untuk memetakan pola kebiasaan harian mahasiswa dan merekomendasikan profil gaya hidup paling optimal dalam mendukung capaian akademik (IPK dan ketepatan waktu tugas).

---

## Identitas Kelompok
**Program Studi Informatika — Fakultas Teknologi Cerdas**  
**Universitas Kristen Krida Wacana (UKRIDA) — 2026**

| Nama Lengkap | NIM | Angkatan |
| :--- | :--- | :---: |
| Christian Gunawan Kusnandar | `412025036` | 2025 |
| Enrico Abner Setiawan | `412025015` | 2025 |
| Christine Stevania Yolido | `412024036` | 2024 |
| Immanuel Jose Setiawan | `412024031` | 2024 |
| Claudio Jose Karmila | `412024028` | 2024 |

---

## Metode yang Dipilih & Alasan Pemilihan

Proyek ini mengintegrasikan dua pendekatan secara berurutan (*pipeline*):
1. **Data Mining — K-Means Clustering (*Unsupervised Learning*):**
   * **Alasan:** Data kuesioner primer mahasiswa tidak memiliki label kategori awal (*ground truth*). K-Means digunakan untuk mengelompokkan sebaran kebiasaan alami mahasiswa ($C_1, C_2, C_3$) menjadi $k=3$ cluster utama. Titik pusat kelompok (*centroid*) dari hasil clustering ini diangkat sebagai **Daftar Alternatif ($A_1, A_2, A_3$)** secara objektif (*data-driven*) untuk diproses pada tahap SPK.
2. **Sistem Pendukung Keputusan — Simple Additive Weighting (SAW):**
   * **Alasan:** Metode SAW sangat tepat untuk permasalahan *Multi-Criteria Decision Making* (MCDM) karena memiliki formulasi penjumlahan terbobot yang transparan, mampu menangani perbedaan skala kriteria melalui normalisasi, serta bobot kriterianya ($W$) dapat dihitung langsung dari rata-rata persepsi tingkat kepentingan responden.

---

## Arti Setiap Kriteria

Seluruh indikator kuesioner (skala 1–5) diagregasikan menjadi 4 kriteria utama:

| Kode | Nama Kriteria | Indikator Penyusun | Tipe Kriteria |
| :---: | :--- | :--- | :---: |
| **C1** | **Kondisi Jasmani** | Durasi tidur harian, frekuensi olahraga, keteraturan makan, frekuensi melewatkan makan (*inverted*), kelelahan fisik (*inverted*). | **Benefit** |
| **C2** | **Kondisi Mental** | Tingkat stres harian, kecemasan, kesulitan konsentrasi, kewalahan tugas, sulit beristirahat *(diubah ke arah positif via Inverted Scale)*. | **Cost / Benefit (Inverted)** |
| **C3** | **Pola Belajar** | Durasi belajar mandiri, konsistensi jadwal belajar, kebiasaan belajar mepet deadline (*inverted*), kebiasaan menunda tugas (*inverted*). | **Benefit** |
| **C4** | **Performa Akademik** | Indeks Prestasi Kumulatif (IPK) dan persentase ketepatan waktu pengumpulan tugas. | **Benefit** |

---

## Rumus Utama & Tahapan Algoritma

### 1. Tahapan Algoritma (CRISP-DM Pipeline)
1. **Data Understanding:** Eksplorasi struktur dataset mentah kuesioner ($N \ge 37$ responden), pengecekan *missing values*, dan distribusi demografi.
2. **Data Preprocessing:** Penghapusan identitas pribadi (privasi), penghapusan duplikat, *ordinal mapping* (skala 1–5), *inverted scale* untuk indikator negatif, agregasi skor kriteria ($C_1 - C_4$), serta pengecekan *outlier* menggunakan metode IQR.
3. **Modeling Data Mining (K-Means):** Standarisasi fitur ($C_1, C_2, C_3$) menggunakan `StandardScaler`, penentuan $k=3$ via *Elbow Method* & *Silhouette Score*, serta ekstraksi matriks *centroid*.
4. **Pemeringkatan SPK (SAW):** Ekstraksi bobot data-driven ($W$), normalisasi matriks keputusan ($R$), dan kalkulasi nilai preferensi akhir ($V_i$).
5. **Evaluation & Deployment:** Validasi kualitas cluster (*Silhouette Score* & *Davies-Bouldin Index*), uji korelasi terhadap $C_4$, *Sensitivity Analysis* pada 4 skenario bobot, serta deployment antarmuka web berbasis **Streamlit**.

### 2. Rumus Matematis Utama
* **Pembalik Skala Indikator Negatif (*Inverted Scale*):**
  $$x_{\text{baru}} = 6 - x_{\text{lama}}$$
* **Normalisasi Matriks SAW (Tipe Benefit):**
  $$r_{ij} = \frac{x_{ij}}{\max_i(x_{ij})}$$
* **Normalisasi Bobot Kriteria ($\sum w_j = 1$):**
  $$w_j = \frac{\bar{y}_j}{\sum_{k=1}^{n} \bar{y}_k}$$
* **Nilai Preferensi Akhir SAW ($V_i$):**
  $$V_i = \sum_{j=1}^{n} w_j \cdot r_{ij}$$

---

## Interpretasi Hasil SPK

Berdasarkan hasil ekstraksi *centroid* K-Means dan pemeringkatan SAW:
1. **Peringkat 1 — Profil Optimal (*Balanced Healthy Lifestyle*):** Kelompok mahasiswa dengan keseimbangan skor jasmani, stabilitas mental, dan konsistensi pola belajar yang tinggi, yang terbukti menghasilkan capaian performa akademik ($C_4$) tertinggi. Profil ini menjadi **rekomendasi utama** sistem.
2. **Peringkat 2 — Profil Sedang (*Moderate / Casual Learner*):** Kelompok mayoritas mahasiswa yang memiliki kondisi fisik dan mental cukup baik, namun skor konsistensi pola belajarnya masih rendah (cenderung menunda tugas). Rekomendasi difokuskan pada perbaikan manajemen waktu belajar.
3. **Peringkat 3 — Profil Rentan / Buruk (*High Stress / Burnout Vulnerable*):** Kelompok mahasiswa dengan skor jasmani dan kondisi mental terendah akibat kurang tidur dan tingginya tekanan stres. Membutuhkan intervensi perbaikan pola istirahat dan manajemen stres.

---

## Struktur Direktori Proyek

```text
Data Mining-SPK/
├── Data/
│   ├── Clean/
│   │   ├── data_clean.csv
│   │   ├── hasil_transformasi.csv
│   │   ├── hasil_skor_kriteria.csv
│   │   ├── hasil_clustering_kmeans.csv
│   │   ├── centroid_alternatif_spk.csv
|   |   ├── evaluasi_sensitivitas_saw.csv
|   |   ├── evaluasi_profil_cluster.csv
│   │   └── hasil_ranking_saw.csv
│   └── Raw/
│       └── data_responden.csv
├── Notebooks/
│   ├── Data_Understanding.ipynb
│   ├── Data_Preprocessing.ipynb
│   ├── Modeling_K-Means.ipynb
│   ├── Metode_SPK_SAW.ipynb
│   └── Evaluation.ipynb
├── app.py
├── model_studisehat.joblib
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan Aplikasi Secara Lokal

*Notes : Buka terminal dengan menekan tombol ctrl + ` (backtick/disebelah angka 1  pada keyboard) secara bersamaan*

1. **Clone repository dibawah ini**

    git clone https://github.com/sanjo1708/DataMining-SPK/tree/main

    Setelah melakukan Clone silakan jalankan perintah berikut ini :

    cd "Data Mining-SPK"

2. **Menginstall seluruh library yang dibutuhkan**

    Jika sudah menjalankan perintah pada nomor 1, silakah anda install seluruh library dengan cara berikut ini :

    pip install -r requirements.txt 

3. **Menjalankan aplikasi program**

    Setelah library sudah terinstall silakan anda menjalankan perintah di terminal untuk membukan streamlit secara lokal :

    streamlit run app.py

