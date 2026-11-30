import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib
import numpy as np

# Konfigurasi Halaman (Mobile-friendly layout)
st.set_page_config(page_title="EduFit", page_icon="🎓", layout="centered")

# Styling UI: Latar abu-abu lembut + Card putih + Kotak metrik biru es
st.markdown("""
<style>
    /* 1. Latar belakang halaman luar (adaptif Light & Dark mode) */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background-color: var(--secondary-background-color) !important;
    }
    [data-testid="stHeader"] {
        background-color: transparent !important;
    }

    /* 2. Bar navigasi tab atas */
    [data-testid="stTabs"] [role="tablist"] {
        background-color: var(--background-color) !important;
        padding: 6px 14px 0 14px !important;
        border-radius: 12px !important;
        border: 1px solid rgba(128, 128, 128, 0.25) !important;
        margin-bottom: 6px !important;
    }

    /* 3. Background di dalam Card utama (putih di Light mode, gelap pekat di Dark mode) */
    [class*="st-key-card_"] {
        background-color: var(--background-color) !important;
        border-radius: 14px !important;
        border: 1px solid rgba(128, 128, 128, 0.25) !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08) !important;
        padding: 1rem 1.2rem !important;
    }

    /* 4. Kotak metrik di dalam Card (biru transparan biar beda dari card luar) */
    [data-testid="stMetric"] {
        background-color: rgba(46, 134, 171, 0.11) !important;
        border-radius: 10px !important;
        padding: 12px 16px !important;
        border: 1px solid rgba(46, 134, 171, 0.32) !important;
    }

    /* Styling tombol utama & download */
    div.stFormSubmitButton > button, div.stDownloadButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1rem !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    return joblib.load("model_studisehat.joblib")

artifacts = load_artifacts()

def hitung_spk_dan_klaster(c1, c2, c3, c4):
    kriteria = np.array([c1, c2, c3, c4], dtype=float)
    
    # 1. Normalisasi SAW (semua kriteria bersifat Benefit)
    max_vals = np.array(artifacts["saw_max_values"], dtype=float)
    weights = np.array(artifacts["saw_weights"], dtype=float)
    
    r_norm = np.clip(kriteria / max_vals, 0, 1)
    skor_saw = float(np.sum(r_norm * weights))
    
    # 2. Prediksi Klaster K-Means menggunakan fitur C1-C3
    fitur_kmeans = np.array([[c1, c2, c3]], dtype=float)
    if "scaler" in artifacts and artifacts["scaler"] is not None:
        fitur_kmeans = artifacts["scaler"].transform(fitur_kmeans)
        
    raw_id = int(artifacts["kmeans_model"].predict(fitur_kmeans)[0])
    label_klaster = artifacts["cluster_labels"][raw_id]

    # Urutkan nomor klaster 1-3 dari profil paling optimal ke paling butuh perhatian
    urutan_klaster = {
        1: 1,  # Optimal & Seimbang
        0: 2,  # Kurang Konsisten Belajar
        2: 3   # Rentan Stres & Kurang Istirahat
    }
    cluster_id = urutan_klaster[raw_id]
    
    return skor_saw, r_norm, cluster_id, label_klaster

# Inisialisasi Session State
if 'hitung' not in st.session_state:
    st.session_state.hitung = False

# Navigasi 3 Tab
tab1, tab2, tab3 = st.tabs(["🏠 Beranda", "📝 Kuesioner", "📊 Hasil SPK"])

# ==========================================
# LAYAR 1: BERANDA / DASHBOARD
# ==========================================
with tab1:
    with st.container(border=True, key="card_beranda_header"):
        st.title("Halo, Mahasiswa! 👋")
        st.caption('"Keseimbangan fisik dan mental adalah kunci keberhasilan akademik."')

    with st.container(border=True, key="card_beranda_skor"):
        st.subheader("Skor SPK Terkini")
        col1, col2 = st.columns(2)

        if st.session_state.hitung:
            skor_tampil = f"{st.session_state.skor_saw:.2f}"
            delta_skor = "Terhitung"
            status_tampil = f"Klaster {st.session_state.cluster_id}"
            delta_status = st.session_state.label_klaster
        else:
            skor_tampil = "-"
            delta_skor = None
            status_tampil = "Belum diisi"
            delta_status = None

        col1.metric(label="Skor Preferensi SAW", value=skor_tampil, delta=delta_skor)
        col2.metric(label="Status Profil", value=status_tampil, delta=delta_status)

    with st.container(border=True, key="card_beranda_bobot"):
        st.write("📊 **Distribusi Bobot Kriteria (Metode SAW)**")
        w = artifacts["saw_weights"]

        st.write(f"C1 - Kualitas Gaya Hidup (Benefit): {w[0]*100:.1f}%")
        st.progress(float(w[0]))

        st.write(f"C2 - Kondisi Mental (Benefit): {w[1]*100:.1f}%")
        st.progress(float(w[1]))

        st.write(f"C3 - Pola Belajar (Benefit): {w[2]*100:.1f}%")
        st.progress(float(w[2]))

        st.write(f"C4 - Performa Akademik (Benefit): {w[3]*100:.1f}%")
        st.progress(float(w[3]))

# ==========================================
# LAYAR 2: KUESIONER PENILAIAN (SESUAI G-FORM)
# ==========================================
with tab2:
    with st.container(border=True, key="card_kuesioner_intro"):
        st.subheader("📝 Kuesioner Gaya Hidup & Akademik")
        st.write("Pilih jawaban yang paling menggambarkan kondisi dan pengalaman Anda saat ini.")

    # Kamus pemetaan kategori sesuai Google Form & notebook Colab
    sleep_map = {
        "Kurang dari 4 jam": 1,
        "4-5 jam": 2,
        "5-6 jam": 3,
        "6-8 jam": 4,
        "Lebih dari 8 jam": 3
    }
    exercise_map = {
        "Tidak pernah": 1,
        "1 kali": 2,
        "2 kali": 3,
        "3 kali": 4,
        "4 kali atau lebih": 5
    }
    study_duration_map = {
        "Kurang dari 30 menit": 1,
        "30-60 menit": 2,
        "1-2 jam": 3,
        "lebih dari 3 jam": 5
    }
    gpa_map = {
        "Belum memiliki IPK": None,
        "Dibawah 2,00": 1,
        "2,00 - 2,49": 2,
        "2,50 - 2,99": 3,
        "3,00 - 3,49": 4,
        "3,50 - 4,00": 5
    }
    ontime_map = {
        "Kurang dari 50%": 1,
        "50-59%": 2,
        "60-69%": 3,
        "70-79%": 4,
        "80-89%": 5,
        "90-100%": 5
    }

    skala_likert = [1, 2, 3, 4, 5]

    with st.form("form_kuesioner", border=False):
        # --- C1: KUALITAS GAYA HIDUP ---
        with st.container(border=True, key="card_kuesioner_c1"):
            st.markdown("#### 🏃 C1 — Kualitas Gaya Hidup")
            st.caption(
                "Bagian ini mengukur durasi tidur, aktivitas olahraga, dan pola makan mahasiswa "
                "untuk mengetahui gambaran pola gaya hidup sehari-hari."
            )

            q_sleep = st.radio(
                "1. Rata-rata berapa jam Anda tidur dalam sehari? *",
                list(sleep_map.keys()),
                index=None
            )
            q_exercise = st.radio(
                "2. Dalam satu minggu, berapa kali Anda melakukan aktivitas olahraga minimal 30 menit? *",
                list(exercise_map.keys()),
                index=None
            )
            q_meals = st.radio(
                "3. Seberapa teratur Anda makan dalam sehari? * (1 = Sangat tidak teratur, 5 = Sangat Teratur)",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_skip = st.radio(
                "4. Dalam satu minggu, seberapa sering Anda melewatkan waktu makan karena kuliah, tugas, atau aktivitas lainnya? * (1 = Tidak Pernah, 5 = Sangat Sering)",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_fatigue = st.radio(
                "5. Seberapa sering Anda merasa kelelahan secara fisik ketika menjalani aktivitas kuliah? * (1 = Tidak Pernah, 5 = Sangat Sering)",
                skala_likert,
                horizontal=True,
                index=None
            )

        # --- C2: KONDISI MENTAL ---
        with st.container(border=True, key="card_kuesioner_c2"):
            st.markdown("#### 🧠 C2 — Kondisi Mental")
            st.caption(
                "Bagian ini mengukur kondisi mental mahasiswa dalam menjalani aktivitas akademik, seperti tingkat stres, "
                "kecemasan, kesulitan berkonsentrasi, rasa kewalahan terhadap tugas, serta kesulitan beristirahat akibat tuntutan perkuliahan.\n\n"
                "**Skala 1–5:** 1 = Tidak pernah | 2 = Jarang | 3 = Kadang-kadang | 4 = Sering | 5 = Sangat sering"
            )

            q_stress = st.radio(
                "6. Seberapa sering Anda merasa stres akibat tuntutan akademik? *",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_anxiety = st.radio(
                "7. Seberapa sering Anda merasa cemas ketika menghadapi tugas atau ujian? *",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_concentration = st.radio(
                "8. Seberapa sering Anda merasa kesulitan berkonsentrasi karena tekanan atau pikiran yang mengganggu? *",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_overwhelmed = st.radio(
                "9. Seberapa sering Anda merasa kewalahan dengan jumlah tugas atau kegiatan kuliah? *",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_rest = st.radio(
                "10. Seberapa sering Anda merasa sulit beristirahat karena memikirkan tugas atau kegiatan akademik? *",
                skala_likert,
                horizontal=True,
                index=None
            )

        # --- C3: POLA BELAJAR ---
        with st.container(border=True, key="card_kuesioner_c3"):
            st.markdown("#### 📚 C3 — Pola Belajar")
            st.caption(
                "Bagian ini mengukur pola belajar mahasiswa, seperti durasi belajar mandiri, konsistensi jadwal belajar, "
                "kebiasaan belajar menjelang deadline atau ujian, serta kecenderungan menunda pengerjaan tugas.\n\n"
                "**Skala Konsistensi:** 1 = Sangat Tidak Konsisten | 2 = Tidak Konsisten | 3 = Cukup Konsisten | 4 = Konsisten | 5 = Sangat Konsisten\n\n"
                "**Skala Frekuensi:** 1 = Tidak Pernah | 2 = Jarang | 3 = Kadang-kadang | 4 = Sering | 5 = Sangat Sering"
            )

            q_study_dur = st.radio(
                "11. Dalam sehari, rata-rata berapa lama Anda belajar secara mandiri di luar jam kuliah? *",
                list(study_duration_map.keys()),
                index=None
            )
            q_study_cons = st.radio(
                "12. Seberapa konsisten Anda memiliki jadwal belajar mandiri? * (1 = Sangat tidak konsisten, 5 = Sangat konsisten)",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_study_dl = st.radio(
                "13. Seberapa sering Anda belajar hanya ketika mendekati deadline atau ujian? * (1 = Tidak pernah, 5 = Sangat sering)",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_task_dl = st.radio(
                "14. Seberapa sering Anda mengerjakan tugas hanya ketika mendekati deadline? * (1 = Tidak pernah, 5 = Sangat sering)",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_procrast = st.radio(
                "15. Seberapa sering Anda menunda pengerjaan tugas atau kegiatan belajar? * (1 = Tidak pernah, 5 = Sangat sering)",
                skala_likert,
                horizontal=True,
                index=None
            )

        # --- C4: PERFORMA AKADEMIK ---
        with st.container(border=True, key="card_kuesioner_c4"):
            st.markdown("#### 🎓 C4 — Performa Akademik")
            st.caption(
                "Bagian ini mengukur gambaran performa akademik mahasiswa berdasarkan IPK, ketepatan waktu dalam mengumpulkan tugas, "
                "kemampuan menyelesaikan tugas sesuai target, serta faktor yang dapat memengaruhi keterlambatan tugas.\n\n"
                "**Skala Frekuensi:** 1 = Tidak Pernah | 2 = Jarang | 3 = Kadang-kadang | 4 = Sering | 5 = Sangat Sering"
            )

            q_gpa = st.radio(
                "16. Berapa IPK Anda saat ini? *",
                list(gpa_map.keys()),
                index=None
            )
            q_ontime = st.radio(
                "17. Sejauh ini, kira-kira berapa persen tugas yang Anda kumpulkan tepat waktu? *",
                list(ontime_map.keys()),
                index=None
            )
            q_target = st.radio(
                "18. Seberapa sering Anda berhasil menyelesaikan tugas sesuai target yang telah Anda tentukan? * (1 = Tidak pernah, 5 = Sangat sering)",
                skala_likert,
                horizontal=True,
                index=None
            )
            q_late_reason = st.radio(
                "19. Seberapa sering keterlambatan tugas terjadi karena kelelahan, stres, atau kurang fokus? * (1 = Tidak pernah, 5 = Sangat sering)",
                skala_likert,
                horizontal=True,
                index=None
            )

        submitted = st.form_submit_button("Hitung Skor & Analisis Profil", use_container_width=True, type="primary")

    if submitted:
        semua_jawaban = [
            q_sleep, q_exercise, q_meals, q_skip, q_fatigue,
            q_stress, q_anxiety, q_concentration, q_overwhelmed, q_rest,
            q_study_dur, q_study_cons, q_study_dl, q_task_dl, q_procrast,
            q_gpa, q_ontime, q_target, q_late_reason
        ]

        if any(j is None for j in semua_jawaban):
            st.warning("⚠️ Masih ada pertanyaan bertanda (*) yang belum diisi. Lengkapi nomor 1–19 dulu ya!")
        else:
            # Rata-rata C1 (reverse scoring pada skip & fatigue)
            c1 = np.mean([
                sleep_map[q_sleep],
                exercise_map[q_exercise],
                q_meals,
                6 - q_skip,
                6 - q_fatigue
            ])

            # Rata-rata C2 (seluruh indikator negatif di-reverse score)
            c2 = np.mean([
                6 - q_stress,
                6 - q_anxiety,
                6 - q_concentration,
                6 - q_overwhelmed,
                6 - q_rest
            ])

            # Rata-rata C3 (reverse scoring pada belajar/tugas dekat deadline & menunda)
            c3 = np.mean([
                study_duration_map[q_study_dur],
                q_study_cons,
                6 - q_study_dl,
                6 - q_task_dl,
                6 - q_procrast
            ])

            # Rata-rata C4 (jika 'Belum memiliki IPK', dihitung dari 3 indikator lainnya)
            c4_indikator = [
                ontime_map[q_ontime],
                q_target,
                6 - q_late_reason
            ]
            if gpa_map[q_gpa] is not None:
                c4_indikator.append(gpa_map[q_gpa])
            c4 = np.mean(c4_indikator)

            skor_saw, r_norm, cluster_id, label_klaster = hitung_spk_dan_klaster(c1, c2, c3, c4)

            st.session_state.hitung = True
            st.session_state.skor_saw = skor_saw
            st.session_state.r_norm = r_norm
            st.session_state.cluster_id = cluster_id
            st.session_state.label_klaster = label_klaster
            st.session_state.nilai_kriteria = [float(c1), float(c2), float(c3), float(c4)]

            st.toast("✅ Data berhasil diproses! Cek tab Beranda atau Hasil SPK.")
            st.rerun()

# ==========================================
# LAYAR 3: HASIL SPK & REKOMENDASI
# ==========================================
with tab3:
    if not st.session_state.hitung:
        with st.container(border=True, key="card_hasil_empty"):
            st.subheader("📊 Hasil Analisis SPK & Profil Klaster")
            st.info("Belum ada data yang dihitung. Silakan isi form di tab **Kuesioner** dulu ya!")
    else:
        skor = st.session_state.skor_saw
        r_norm = st.session_state.r_norm
        cluster_id = st.session_state.cluster_id
        label_klaster = st.session_state.label_klaster
        nilai_asli = st.session_state.nilai_kriteria

        if skor >= 0.80:
            kategori_saw = "Sangat Baik (Pertahankan)"
        elif skor >= 0.60:
            kategori_saw = "Cukup Baik (Perlu Optimasi)"
        else:
            kategori_saw = "Perlu Perhatian Khusus"

        with st.container(border=True, key="card_hasil_skor"):
            st.subheader("📊 Hasil Analisis SPK & Profil Klaster")
            col1, col2 = st.columns(2)
            col1.metric("Skor Akhir SAW", f"{skor:.2f}", kategori_saw)
            col2.metric("Klaster K-Means", f"Klaster {cluster_id}", label_klaster)

        with st.container(border=True, key="card_hasil_grafik"):
            st.write("**Profil Normalisasi Kriteria (C1 - C4)**")
            kriteria_labels = [
                "C1: Kualitas Gaya Hidup",
                "C2: Kondisi Mental",
                "C3: Pola Belajar",
                "C4: Performa Akademik"
            ]

            fig = go.Figure(
                data=[
                    go.Bar(
                        x=kriteria_labels,
                        y=r_norm,
                        text=[f"{val:.2f}" for val in r_norm],
                        textposition="auto",
                        marker_color=["#2E86AB", "#A23B72", "#F18F01", "#06A77D"]
                    )
                ]
            )
            fig.update_layout(
                yaxis=dict(title="Nilai Normalisasi (0 - 1)", range=[0, 1.1]),
                xaxis=dict(title=""),
                height=340,
                margin=dict(l=20, r=20, t=20, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig, use_container_width=True)

        with st.container(border=True, key="card_hasil_rekomendasi"):
            st.write("**💡 Rekomendasi Tindakan Personal**")

            rekomendasi_klaster = {
                1: "Pertahankan ritme istirahat dan jadwal belajarmu yang udah seimbang. Kamu bisa mulai nambah target akademik atau kegiatan pengembangan diri.",
                2: "Tingkatkan konsistensi jam belajar mandiri di luar kelas dan bikin jadwal prioritas tugas mingguan biar nggak keteteran.",
                3: "Fokus perbaiki kualitas tidur dan manajemen stres harian. Kurangi begadang deket tenggat tugas biar performa kuliah tetap stabil."
            }

            saran_utama = rekomendasi_klaster.get(
                cluster_id,
                "Jaga keseimbangan antara waktu istirahat, aktivitas fisik, dan jadwal belajar harian."
            )
            st.success(f"**Fokus Utama ({label_klaster}):** {saran_utama}")

            idx_terendah = int(np.argmin(r_norm))
            saran_spesifik = [
                "Aspek **Kualitas Gaya Hidup (C1)** paling rendah — coba atur jam tidur 6–8 jam, jaga pola makan teratur, dan olahraga minimal 2–3 kali seminggu.",
                "Aspek **Kondisi Mental (C2)** paling rendah — luangkan waktu istirahat sejenak dari beban tugas dan kelola stres sebelum menumpuk.",
                "Aspek **Pola Belajar (C3)** paling rendah — biasakan belajar rutin di luar jam kuliah dan cicil tugas lebih awal sebelum mendekati deadline.",
                "Aspek **Performa Akademik (C4)** paling rendah — evaluasi target pengerjaan tugas dan manfaatkan sesi diskusi atau konsultasi dosen."
            ]
            st.warning(f"**Prioritas Perbaikan:** {saran_spesifik[idx_terendah]}")

            ringkasan_teks = (
                f"LAPORAN HASIL ANALISIS EDUFIT SPK\n"
                f"=================================\n"
                f"Skor Preferensi SAW : {skor:.4f} ({kategori_saw})\n"
                f"Profil Klaster      : Klaster {cluster_id} - {label_klaster}\n\n"
                f"Rincian Skor Kriteria (Skala 1-5):\n"
                f"- C1 Kualitas Gaya Hidup  : {nilai_asli[0]:.2f} (Normalisasi: {r_norm[0]:.2f})\n"
                f"- C2 Kondisi Mental       : {nilai_asli[1]:.2f} (Normalisasi: {r_norm[1]:.2f})\n"
                f"- C3 Pola Belajar         : {nilai_asli[2]:.2f} (Normalisasi: {r_norm[2]:.2f})\n"
                f"- C4 Performa Akademik    : {nilai_asli[3]:.2f} (Normalisasi: {r_norm[3]:.2f})\n\n"
                f"Rekomendasi Utama:\n{saran_utama}\n"
            )

            st.download_button(
                label="📥 Unduh Ringkasan Hasil (.txt)",
                data=ringkasan_teks,
                file_name="hasil_analisis_edufit.txt",
                mime="text/plain",
                use_container_width=True
            )