import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_terbaik_pindah_kerja.joblib"
META_PATH = BASE_DIR / "model_metadata.json"

FEATURE_DESCRIPTIONS = {
    "kode_kota": "Kode wilayah kota domisili peserta (sudah diseragamkan ke huruf kapital).",
    "indeks_pembangunan_kota": "Indeks pembangunan kota tempat tinggal peserta (skala 0.0 hingga 1.0).",
    "jenis_kelamin": "Jenis kelamin peserta ('Tidak Diketahui' jika tidak diisi).",
    "pengalaman_relevan": "Apakah peserta memiliki pengalaman kerja yang relevan ('Ada' / 'Tidak ada').",
    "status_kuliah": "Status perkuliahan peserta saat ini.",
    "pendidikan": "Jenjang pendidikan terakhir peserta (SD, SMA, S1, S2, S3).",
    "jurusan": "Bidang jurusan pendidikan peserta.",
    "lama_pengalaman_thn": "Total lama pengalaman kerja dalam tahun (0 = <1 tahun, 21 = >20 tahun).",
    "ukuran_perusahaan": "Skala jumlah karyawan di perusahaan tempat bekerja saat ini.",
    "tipe_perusahaan": "Jenis institusi/perusahaan tempat bekerja saat ini.",
    "jeda_pindah_kerja_thn": "Selisih tahun antara pekerjaan sebelumnya dan saat ini (0 = Belum pernah, 5 = >4 tahun).",
    "jam_pelatihan": "Total jam pelatihan yang diselesaikan (maksimal 336 jam setelah pembatasan outlier).",
    "sumber_info": "Kanal informasi tempat peserta mengetahui program pelatihan.",
    "skor_tes_awal": "Nilai skor tes awal peserta (skala 0 hingga 100).",
    "jumlah_modul_selesai": "Jumlah modul pelatihan yang telah diselesaikan.",
    "skor_kepuasan_kerja": "Skor kepuasan kerja peserta pada pekerjaan saat ini (skala 0 hingga 100).",
    "persentase_kenaikan_gaji": "Persentase kenaikan gaji terakhir peserta (%).",
    "jarak_rumah_ke_kantor_km": "Jarak tempuh rumah ke kantor dalam kilometer.",
    "kegiatan_ekstrakurikuler": "Aktivitas ekstrakurikuler yang diikuti peserta.",
    "akses_lamaran_linkedin": "Frekuensi peserta mengakses lowongan/lamaran kerja di LinkedIn.",
    "estimasi_gaji_bulanan_juta": "Perkiraan gaji bulanan peserta dalam satuan juta Rupiah.",
    "sertifikasi_it": "Sertifikasi bidang IT yang dimiliki peserta.",
}


@st.cache_resource
def load_model_and_metadata():
    """Memuat pipeline model terbaik dan metadata konfigurasi form."""
    if not MODEL_PATH.exists() or not META_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def clamp_default(val: float, low: float, high: float) -> float:
    return float(max(low, min(high, val)))


def build_choices(raw_choices: list, allow_unknown: bool = True) -> list:
    choices = [str(c) for c in raw_choices]
    if allow_unknown and "Tidak Diketahui" not in choices:
        choices.append("Tidak Diketahui")
    return choices


def default_choice_index(choices: list, preferred: list) -> int:
    for item in preferred:
        if item in choices:
            return choices.index(item)
    return 0


def render_prediction_tab(model, metadata: dict):
    st.subheader("Form Input Profil Peserta Pelatihan")
    st.caption(
        "Isi 22 fitur yang digunakan oleh model terbaik. Nilai awal (default) menggunakan median numerik dan kategori umum."
    )

    num_ranges = metadata["numeric_ranges"]
    cat_choices = metadata["categorical_choices"]

    exp_labels = {0: "< 1 tahun (0)", **{i: f"{i} tahun" for i in range(1, 21)}, 21: "> 20 tahun (21)"}
    gap_labels = {0: "Belum pernah (0)", 1: "1 tahun", 2: "2 tahun", 3: "3 tahun", 4: "4 tahun", 5: "> 4 tahun (5)"}

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**1. Profil & Pendidikan**")
            kota_opts = build_choices(cat_choices.get("kode_kota", ["K103"]), allow_unknown=False)
            kode_kota = st.selectbox(
                "Kode Kota",
                kota_opts,
                index=default_choice_index(kota_opts, ["K103", "K21"]),
            )

            r_kota = num_ranges["indeks_pembangunan_kota"]
            indeks_pembangunan_kota = st.slider(
                "Indeks Pembangunan Kota (0 - 1)",
                min_value=0.0,
                max_value=1.0,
                value=clamp_default(r_kota["median"], 0.0, 1.0),
                step=0.01,
            )

            jk_opts = build_choices(cat_choices.get("jenis_kelamin", ["Laki-laki", "Perempuan"]))
            jenis_kelamin = st.selectbox(
                "Jenis Kelamin",
                jk_opts,
                index=default_choice_index(jk_opts, ["Laki-laki"]),
            )

            pend_opts = build_choices(cat_choices.get("pendidikan", ["S1", "S2", "SMA", "S3", "SD"]))
            pendidikan = st.selectbox(
                "Pendidikan Terakhir",
                pend_opts,
                index=default_choice_index(pend_opts, ["S1"]),
            )

            jur_opts = build_choices(cat_choices.get("jurusan", ["STEM", "Humaniora", "Bisnis"]))
            jurusan = st.selectbox(
                "Jurusan",
                jur_opts,
                index=default_choice_index(jur_opts, ["STEM"]),
            )

            kul_opts = build_choices(cat_choices.get("status_kuliah", ["Tidak kuliah", "Kuliah penuh waktu"]))
            status_kuliah = st.selectbox(
                "Status Kuliah",
                kul_opts,
                index=default_choice_index(kul_opts, ["Tidak kuliah"]),
            )

            ekskul_opts = build_choices(cat_choices.get("kegiatan_ekstrakurikuler", ["Tidak Ada"]), allow_unknown=False)
            kegiatan_ekstrakurikuler = st.selectbox(
                "Kegiatan Ekstrakurikuler",
                ekskul_opts,
                index=default_choice_index(ekskul_opts, ["Relawan", "Tidak Ada"]),
            )

        with col2:
            st.markdown("**2. Pengalaman & Kondisi Kerja**")
            peng_opts = build_choices(cat_choices.get("pengalaman_relevan", ["Ada", "Tidak ada"]), allow_unknown=False)
            pengalaman_relevan = st.selectbox(
                "Pengalaman Relevan",
                peng_opts,
                index=default_choice_index(peng_opts, ["Ada"]),
            )

            default_exp = int(round(clamp_default(num_ranges["lama_pengalaman_thn"]["median"], 0, 21)))
            lama_pengalaman_thn = float(
                st.selectbox(
                    "Lama Pengalaman Kerja",
                    options=list(range(0, 22)),
                    index=default_exp,
                    format_func=lambda x: exp_labels[x],
                )
            )

            default_gap = int(round(clamp_default(num_ranges["jeda_pindah_kerja_thn"]["median"], 0, 5)))
            jeda_pindah_kerja_thn = float(
                st.selectbox(
                    "Jeda Pindah Kerja Sebelumnya",
                    options=list(range(0, 6)),
                    index=default_gap,
                    format_func=lambda x: gap_labels[x],
                )
            )

            uk_opts = build_choices(cat_choices.get("ukuran_perusahaan", ["50-99", "100-500"]))
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan",
                uk_opts,
                index=default_choice_index(uk_opts, ["50-99"]),
            )

            tipe_opts = build_choices(cat_choices.get("tipe_perusahaan", ["Swasta (PT)"]))
            tipe_perusahaan = st.selectbox(
                "Tipe Perusahaan",
                tipe_opts,
                index=default_choice_index(tipe_opts, ["Swasta (PT)"]),
            )

            r_gaji = num_ranges["estimasi_gaji_bulanan_juta"]
            estimasi_gaji_bulanan_juta = st.number_input(
                "Estimasi Gaji Bulanan (Juta Rp)",
                min_value=0.0,
                max_value=float(max(100.0, r_gaji["max"])),
                value=round(r_gaji["median"], 2),
                step=0.5,
            )

            r_naik = num_ranges["persentase_kenaikan_gaji"]
            persentase_kenaikan_gaji = st.number_input(
                "Persentase Kenaikan Gaji (%)",
                min_value=float(min(0.0, r_naik["min"])),
                max_value=float(max(100.0, r_naik["max"])),
                value=round(r_naik["median"], 2),
                step=0.5,
            )

            r_puas = num_ranges["skor_kepuasan_kerja"]
            skor_kepuasan_kerja = st.slider(
                "Skor Kepuasan Kerja (0 - 100)",
                min_value=0.0,
                max_value=100.0,
                value=clamp_default(r_puas["median"], 0.0, 100.0),
                step=0.5,
            )

            r_jarak = num_ranges["jarak_rumah_ke_kantor_km"]
            jarak_rumah_ke_kantor_km = st.number_input(
                "Jarak Rumah ke Kantor (km)",
                min_value=0.0,
                max_value=float(max(150.0, r_jarak["max"])),
                value=round(r_jarak["median"], 1),
                step=1.0,
            )

        with col3:
            st.markdown("**3. Pelatihan & Pencarian Kerja**")
            r_jam = num_ranges["jam_pelatihan"]
            jam_pelatihan = st.number_input(
                "Jam Pelatihan (maks 336 jam)",
                min_value=0.0,
                max_value=336.0,
                value=clamp_default(r_jam["median"], 0.0, 336.0),
                step=1.0,
            )

            r_mod = num_ranges["jumlah_modul_selesai"]
            jumlah_modul_selesai = st.number_input(
                "Jumlah Modul Selesai",
                min_value=0,
                max_value=int(max(50, r_mod["max"])),
                value=int(round(r_mod["median"])),
                step=1,
            )

            r_tes = num_ranges["skor_tes_awal"]
            skor_tes_awal = st.slider(
                "Skor Tes Awal (0 - 100)",
                min_value=0.0,
                max_value=100.0,
                value=clamp_default(r_tes["median"], 0.0, 100.0),
                step=0.5,
            )

            sert_opts = build_choices(cat_choices.get("sertifikasi_it", ["Tidak Ada"]), allow_unknown=False)
            sertifikasi_it = st.selectbox(
                "Sertifikasi IT",
                sert_opts,
                index=default_choice_index(sert_opts, ["Tidak Ada"]),
            )

            info_opts = build_choices(cat_choices.get("sumber_info", ["LinkedIn"]))
            sumber_info = st.selectbox(
                "Sumber Info Program",
                info_opts,
                index=default_choice_index(info_opts, ["LinkedIn"]),
            )

            li_opts = build_choices(
                cat_choices.get("akses_lamaran_linkedin", ["Tidak Pernah", "Kadang", "Sering"]),
                allow_unknown=False,
            )
            akses_lamaran_linkedin = st.selectbox(
                "Frekuensi Akses Lamaran LinkedIn",
                li_opts,
                index=default_choice_index(li_opts, ["Tidak Pernah"]),
            )

        submitted = st.form_submit_button("Prediksi Keinginan Pindah Kerja", type="primary", width="stretch")

    if submitted:
        input_row = {
            "kode_kota": kode_kota,
            "indeks_pembangunan_kota": indeks_pembangunan_kota,
            "jenis_kelamin": jenis_kelamin,
            "pengalaman_relevan": pengalaman_relevan,
            "status_kuliah": status_kuliah,
            "pendidikan": pendidikan,
            "jurusan": jurusan,
            "lama_pengalaman_thn": lama_pengalaman_thn,
            "ukuran_perusahaan": ukuran_perusahaan,
            "tipe_perusahaan": tipe_perusahaan,
            "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
            "jam_pelatihan": jam_pelatihan,
            "sumber_info": sumber_info,
            "skor_tes_awal": skor_tes_awal,
            "jumlah_modul_selesai": jumlah_modul_selesai,
            "skor_kepuasan_kerja": skor_kepuasan_kerja,
            "persentase_kenaikan_gaji": persentase_kenaikan_gaji,
            "jarak_rumah_ke_kantor_km": jarak_rumah_ke_kantor_km,
            "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
            "akses_lamaran_linkedin": akses_lamaran_linkedin,
            "estimasi_gaji_bulanan_juta": estimasi_gaji_bulanan_juta,
            "sertifikasi_it": sertifikasi_it,
        }
        ordered_cols = metadata["feature_columns"]
        input_df = pd.DataFrame([input_row])[ordered_cols]

        pred_class = int(model.predict(input_df)[0])
        pred_proba = model.predict_proba(input_df)[0]
        prob_stay = float(pred_proba[0])
        prob_leave = float(pred_proba[1])

        st.divider()
        st.subheader("Hasil Prediksi")

        res_c1, res_c2, res_c3 = st.columns(3)
        res_c1.metric(
            "Keputusan Model",
            "Ingin Pindah Kerja (1)" if pred_class == 1 else "Tidak Ingin Pindah (0)",
        )
        res_c2.metric("Probabilitas Tidak Pindah (0)", f"{prob_stay * 100:.2f}%")
        res_c3.metric("Probabilitas Ingin Pindah (1)", f"{prob_leave * 100:.2f}%")

        st.progress(prob_leave, text=f"Skor kecenderungan pindah kerja: {prob_leave * 100:.2f}%")

        if pred_class == 1:
            st.warning(
                "Peserta diprediksi berpotensi ingin pindah kerja (kelas 1). "
                "Disarankan evaluasi faktor kepuasan kerja, frekuensi akses lamaran LinkedIn, dan tawaran kompensasi."
            )
        else:
            st.success(
                "Peserta diprediksi tidak ingin pindah kerja (kelas 0) dan berpotensi bertahan setelah pelatihan."
            )

        with st.expander("Lihat Data Input yang Diproses Pipeline"):
            display_input = input_df.T.rename(columns={0: "Nilai Input"})
            display_input["Nilai Input"] = display_input["Nilai Input"].astype(str)
            st.dataframe(display_input, width="stretch")


def render_evaluation_tab(model, metadata: dict):
    st.subheader("Perbandingan Performa 9 Model (3 Kategori x 3 Skenario)")
    metrics_df = pd.DataFrame(metadata["metrics_summary"])

    st.dataframe(
        metrics_df.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}",
        }),
        width="stretch",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(data=metrics_df, x="Model", y="F1-Score", hue="Skenario", ax=axes[0], palette="Set2")
    axes[0].set_title("Perbandingan F1-Score (Kelas 1)", fontweight="bold")
    axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", rotation=10)

    sns.barplot(data=metrics_df, x="Model", y="Accuracy", hue="Skenario", ax=axes[1], palette="Set2")
    axes[1].set_title("Perbandingan Accuracy", fontweight="bold")
    axes[1].set_ylim(0, 1.0)
    axes[1].tick_params(axis="x", rotation=10)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    clf = model.named_steps["clf"]
    prep = model.named_steps["prep"]
    if hasattr(clf, "feature_importances_"):
        st.subheader(f"15 Fitur Paling Berpengaruh ({metadata['best_model_name']} - Tuned)")
        feat_names = prep.get_feature_names_out()
        feat_imp = (
            pd.DataFrame({"Fitur": feat_names, "Importance": clf.feature_importances_})
            .sort_values("Importance", ascending=False)
            .head(15)
        )

        fig_imp, ax_imp = plt.subplots(figsize=(10, 5.5))
        sns.barplot(
            data=feat_imp,
            x="Importance",
            y="Fitur",
            hue="Fitur",
            palette="magma",
            legend=False,
            ax=ax_imp,
        )
        ax_imp.set_title("Top 15 Feature Importance", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_imp)
        plt.close(fig_imp)

        st.dataframe(feat_imp.reset_index(drop=True), width="stretch")


def render_documentation_tab(metadata: dict):
    st.subheader("Penjelasan Pipeline & Fitur Model")
    st.markdown(
        """
        **Alur Pipeline Prediksi (`Pipeline(prep + clf)` tanpa `SMOTE` saat inferensi):**
        1. **Jalur Numerik (10 fitur):** `SimpleImputer(strategy="median")` untuk mengisi nilai kosong tanpa terpengaruh outlier, lalu `StandardScaler()` untuk menyeragamkan skala fitur.
        2. **Jalur Kategorikal (12 fitur):** `SimpleImputer(strategy="constant", fill_value="Tidak Diketahui")` agar data kosong bernilai tinggi tidak dipaksa menjadi modus, lalu `OneHotEncoder(min_frequency=20, handle_unknown="ignore")` menjadi kolom biner.
        3. **Pelatihan vs Inferensi:** `SMOTE` hanya dijalankan di dalam `ImbPipeline` pada data latih untuk menangani ketimpangan kelas (`~3:1`), sedangkan model yang disimpan untuk deployment tidak menyertakan `SMOTE`.
        4. **4 Kolom yang Dihapus saat Cleaning:** `id_peserta` (ID unik), `tanggal_daftar` (administratif), `kode_departemen_asal` (14.944 nilai acak), dan `sudah_ajukan_resign` (mencegah *data leakage*).
        """
    )

    desc_rows = [
        {
            "Nama Fitur": col,
            "Tipe di Pipeline": "Numerik" if col in metadata["numeric_columns"] else "Kategorikal",
            "Keterangan": FEATURE_DESCRIPTIONS.get(col, "-"),
        }
        for col in metadata["feature_columns"]
    ]
    st.dataframe(pd.DataFrame(desc_rows), width="stretch")


def main():
    st.title("Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
    st.write("Aplikasi deployment UAS Bengkel Koding Data Science menggunakan pipeline terbaik hasil hyperparameter tuning.")

    model, metadata = load_model_and_metadata()
    if model is None or metadata is None:
        st.error(
            "File `model_terbaik_pindah_kerja.joblib` atau `model_metadata.json` belum ditemukan di direktori aplikasi. "
            "Jalankan notebook hingga sel terakhir atau simpan kedua file tersebut sejajar dengan `app.py`."
        )
        st.stop()

    tuned_rows = [r for r in metadata["metrics_summary"] if r["Skenario"] == "Hyperparameter Tuning"]
    best_row = max(tuned_rows, key=lambda r: (r["F1-Score"], r["Accuracy"])) if tuned_rows else None

    with st.sidebar:
        st.header("Ringkasan Model")
        st.write(f"**Model Terbaik:** {metadata['best_model_name']} (Tuned)")
        if best_row:
            st.metric("F1-Score (Kelas 1)", f"{best_row['F1-Score']:.4f}")
            st.metric("Accuracy", f"{best_row['Accuracy']:.4f}")
            st.metric("Precision (Kelas 1)", f"{best_row['Precision']:.4f}")
            st.metric("Recall (Kelas 1)", f"{best_row['Recall']:.4f}")
        st.caption(
            f"Jumlah fitur masukan: {len(metadata['feature_columns'])} "
            f"({len(metadata['numeric_columns'])} numerik, {len(metadata['categorical_columns'])} kategorikal)."
        )

    tab1, tab2, tab3 = st.tabs([
        "Prediksi Peserta",
        "Perbandingan 9 Model & Feature Importance",
        "Penjelasan Fitur & Pipeline",
    ])
    with tab1:
        render_prediction_tab(model, metadata)
    with tab2:
        render_evaluation_tab(model, metadata)
    with tab3:
        render_documentation_tab(metadata)


if __name__ == "__main__":
    main()
