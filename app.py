import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Heart Disease Prediction — IS411 Group 5
# Model artifact format: {"pipeline": fitted sklearn Pipeline,
#                         "features": list[str]}
# ---------------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="❤️",
    layout="centered",
)

MODEL_PATH = "heart_model.joblib"

@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or "pipeline" not in artifact or "features" not in artifact:
        raise ValueError(
            "Format model tidak sesuai. Artifact harus berisi 'pipeline' dan 'features'."
        )
    return artifact["pipeline"], list(artifact["features"])


def make_model_input(values: dict, expected_features: list[str]) -> pd.DataFrame:
    """Build the exact raw feature columns and derived features used in the notebook."""
    row = dict(values)

    # Keep the notebook's feature engineering identical.
    sleep_hours = row.pop("SLEEP_HOURS")
    sleep_hours = float(np.clip(sleep_hours, 3, 14))
    row["SLEEP_ABNORMAL"] = (
        float(sleep_hours < 6 or sleep_hours > 9)
    )

    row["BP_CHOL_BOTH"] = float(row["HIGH_BP"] * row["HIGH_CHOL"])
    row["AGE_X_CARDIO_RISK"] = float(row["AGE"] * row["CARDIO_RISK_COUNT"])

    missing = [feature for feature in expected_features if feature not in row]
    if missing:
        raise ValueError(
            "Input aplikasi belum mencakup fitur model berikut: "
            + ", ".join(missing)
        )

    # Preserve the feature order saved alongside the fitted pipeline.
    return pd.DataFrame(
        [[row[feature] for feature in expected_features]],
        columns=expected_features,
    )


# Nilai yang dikirim ke model -> label yang ditampilkan (sesuai florida_heart_clean.csv)
SEX_OPTIONS = {"Male": "Laki-laki", "Female": "Perempuan"}
RACE_OPTIONS = {
    "White": "Kulit putih, non-Hispanik",
    "Black": "Kulit hitam, non-Hispanik",
    "AmerIndian": "Indian Amerika / Penduduk asli Alaska, non-Hispanik",
    "Asian": "Asia, non-Hispanik",
    "NHPI": "Penduduk asli Hawaii / Kepulauan Pasifik, non-Hispanik",
    "Other": "Ras lain, non-Hispanik",
    "Multiracial": "Multiras, non-Hispanik",
    "Hispanic": "Hispanik",
}
SMOKING_OPTIONS = {"Never": "Tidak pernah merokok", "Former": "Mantan perokok", "Current": "Perokok aktif"}
INCOME_OPTIONS = {1: "1 (terendah)", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7 (tertinggi)"}
GEN_HEALTH_OPTIONS = {1: "Prima", 2: "Sangat baik", 3: "Baik", 4: "Cukup", 5: "Buruk"}
DIABETES_OPTIONS = {0: "Tidak", 1: "Pradiabetes / borderline", 2: "Ya"}


def coded_select(label, options, default):
    keys = list(options)
    return st.selectbox(label, keys, index=keys.index(default), format_func=options.get)


def yes_no(label):
    return st.selectbox(label, [0, 1], format_func=lambda x: "Ya" if x else "Tidak")


st.title("Heart Disease Prediction")

try:
    pipeline, FEATURES = load_model()
except FileNotFoundError:
    st.error(
        "`heart_model.joblib` tidak ditemukan. Upload file model hasil cell Deployment "
        "dari notebook ke folder yang sama dengan `app.py` di GitHub."
    )
    st.stop()
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()

with st.form("prediction_form"):
    st.subheader("Profil responden")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Usia", min_value=18, max_value=100, value=45, step=1)
        sex = coded_select("Jenis Kelamin", SEX_OPTIONS, "Male")
        race = coded_select("Ras/Etnis", RACE_OPTIONS, "White")
        smoking = coded_select("Status Merokok", SMOKING_OPTIONS, "Never")
        income = coded_select("Tingkat Pendapatan Rumah Tangga", INCOME_OPTIONS, 5)
        gen_health = coded_select("Kesehatan Umum", GEN_HEALTH_OPTIONS, 3)
        diabetes = coded_select("Diabetes", DIABETES_OPTIONS, 0)
    with col2:
        sleep_hours = st.number_input("Waktu Tidur", min_value=0.0, max_value=24.0,
                                      value=7.0, step=0.5, help="Rata-rata jam tidur per hari.")
        phys_unhealthy_days = st.number_input(
            "Jumlah Hari Kesehatan Fisik Buruk", min_value=0.0, max_value=30.0, value=0.0, step=1.0,
            help="Dalam 30 hari terakhir.",
        )
        poor_health_days_total = st.number_input(
            "Total Hari Kesehatan Buruk", min_value=0.0, max_value=30.0, value=0.0, step=1.0,
            help="Dalam 30 hari terakhir.",
        )
        comorbidity_count = st.number_input(
            "Jumlah Penyakit Penyerta", min_value=0, max_value=20, value=0, step=1
        )
        cardio_risk_count = st.number_input(
            "Jumlah Faktor Risiko Jantung", min_value=0, max_value=20, value=0, step=1
        )

    st.subheader("Kondisi kesehatan")
    col3, col4 = st.columns(2)
    with col3:
        high_bp = yes_no("Tekanan Darah Tinggi")
        high_chol = yes_no("Kolesterol Tinggi")
        phys_active = yes_no("Aktif Secara Fisik")
        has_insurance = yes_no("Memiliki Asuransi Kesehatan")
        checkup_past_year = yes_no("Pemeriksaan Kesehatan dalam Setahun Terakhir")
        diff_walking = yes_no("Kesulitan Berjalan")
    with col4:
        copd = yes_no("PPOK (Penyakit Paru Obstruktif Kronis)")
        kidney_disease = yes_no("Penyakit Ginjal")
        depression = yes_no("Depresi")
        arthritis = yes_no("Artritis")
        cancer_ever = yes_no("Pernah Menderita Kanker")

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    input_values = {
        "AGE": age,
        "SEX": sex,
        "RACE": race,
        "SMOKING": smoking,
        "INCOME": income,
        "GEN_HEALTH": gen_health,
        "DIABETES": diabetes,
        "SLEEP_HOURS": sleep_hours,
        "PHYS_UNHEALTHY_DAYS": phys_unhealthy_days,
        "POOR_HEALTH_DAYS_TOTAL": poor_health_days_total,
        "COMORBIDITY_COUNT": comorbidity_count,
        "CARDIO_RISK_COUNT": cardio_risk_count,
        "HIGH_BP": high_bp,
        "HIGH_CHOL": high_chol,
        "PHYS_ACTIVE": phys_active,
        "HAS_INSURANCE": has_insurance,
        "CHECKUP_PAST_YEAR": checkup_past_year,
        "DIFF_WALKING": diff_walking,
        "COPD": copd,
        "KIDNEY_DISEASE": kidney_disease,
        "DEPRESSION": depression,
        "ARTHRITIS": arthritis,
        "CANCER_EVER": cancer_ever,
    }

    try:
        model_input = make_model_input(input_values, FEATURES)
        probability = float(pipeline.predict_proba(model_input)[0, 1])
        prediction = int(probability >= 0.5)

        st.divider()
        st.subheader("Hasil prediksi")

        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Model score", f"{probability * 100:.1f}%")
        metric_col2.metric("Predicted class", "Heart Disease" if prediction else "No Heart Disease")

        if prediction == 1:
            st.warning(
                "Model mengklasifikasikan input ke kelas HEART_DISEASE = 1."
            )
        else:
            st.success(
                "Model mengklasifikasikan input ke kelas HEART_DISEASE = 0."
            )

        st.caption(
            "Batas klasifikasi menggunakan threshold 0.50. Model score bukan "
            "probabilitas klinis yang tervalidasi dan hasil ini bukan diagnosis "
            "atau pengganti konsultasi tenaga kesehatan."
        )

        with st.expander("Lihat data yang dikirim ke model"):
            st.dataframe(model_input, use_container_width=True)

    except Exception as exc:
        st.error(f"Tidak dapat membuat prediksi: {exc}")
