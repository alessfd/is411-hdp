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


st.title("Heart Disease Prediction")
st.caption("IS411 Data Modelling — Kelompok 5")
st.write(
    "Aplikasi demonstrasi untuk memperkirakan kemungkinan kelas "
    "`HEART_DISEASE` berdasarkan fitur kesehatan dan gaya hidup."
)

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

st.info(
    "Pilih jawaban berdasarkan label yang tersedia. Aplikasi akan "
    "mengubah pilihan tersebut menjadi kode numerik yang dibutuhkan model."
)

with st.form("prediction_form"):
    st.subheader("Profil responden")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("AGE", min_value=18, max_value=100, value=45, step=1,
                              help="Usia dalam tahun, sesuai kolom AGE pada dataset.")
        sex_options = {"Laki-laki": 1, "Perempuan": 2}
        sex_label = st.selectbox("Jenis kelamin", list(sex_options))
        sex = sex_options[sex_label]

        race_options = {
            "White, non-Hispanic": 1,
            "Black, non-Hispanic": 2,
            "American Indian / Alaska Native": 3,
            "Asian": 4,
            "Native Hawaiian / Pacific Islander": 5,
            "Other race, non-Hispanic": 6,
            "Multiracial, non-Hispanic": 7,
            "Hispanic": 8,
            "Tidak diketahui / tidak menjawab": 9,
        }
        race_label = st.selectbox("Ras / etnis", list(race_options))
        race = race_options[race_label]

        smoking_options = {"Tidak": 0, "Ya": 1}
        smoking_label = st.selectbox("Pernah merokok 100+ batang seumur hidup?", list(smoking_options))
        smoking = smoking_options[smoking_label]

        income_options = {
            "Kurang dari $10.000": 1,
            "$10.000–$14.999": 2,
            "$15.000–$19.999": 3,
            "$20.000–$24.999": 4,
            "$25.000–$34.999": 5,
            "$35.000–$49.999": 6,
            "$50.000–$74.999": 7,
            "$75.000 atau lebih": 8,
            "Tidak tahu": 77,
            "Tidak menjawab": 99,
        }
        income_label = st.selectbox("Pendapatan rumah tangga tahunan", list(income_options), index=4)
        income = income_options[income_label]

        health_options = {
            "Sangat baik": 1,
            "Baik sekali": 2,
            "Baik": 3,
            "Cukup": 4,
            "Buruk": 5,
            "Tidak tahu": 7,
            "Tidak menjawab": 9,
        }
        health_label = st.selectbox("Kondisi kesehatan secara umum", list(health_options), index=2)
        gen_health = health_options[health_label]

        diabetes_options = {"Tidak": 0, "Ya": 1}
        diabetes_label = st.selectbox("Diabetes", list(diabetes_options))
        diabetes = diabetes_options[diabetes_label]
    with col2:
        sleep_hours = st.number_input("SLEEP_HOURS", min_value=0.0, max_value=24.0,
                                      value=7.0, step=0.5)
        phys_unhealthy_days = st.number_input(
            "PHYS_UNHEALTHY_DAYS", min_value=0.0, max_value=30.0, value=0.0, step=1.0
        )
        poor_health_days_total = st.number_input(
            "POOR_HEALTH_DAYS_TOTAL", min_value=0.0, max_value=30.0, value=0.0, step=1.0
        )
        comorbidity_count = st.number_input(
            "COMORBIDITY_COUNT", min_value=0, max_value=20, value=0, step=1
        )
        cardio_risk_count = st.number_input(
            "CARDIO_RISK_COUNT", min_value=0, max_value=20, value=0, step=1
        )

    st.subheader("Kondisi kesehatan")
    yes_no_help = "Gunakan 1 untuk Ya dan 0 untuk Tidak, sesuai pengkodean dataset."
    col3, col4 = st.columns(2)
    with col3:
        high_bp = st.selectbox("HIGH_BP", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
        high_chol = st.selectbox("HIGH_CHOL", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
        phys_active = st.selectbox("PHYS_ACTIVE", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
        has_insurance = st.selectbox("HAS_INSURANCE", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
        checkup_past_year = st.selectbox("CHECKUP_PAST_YEAR", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
        diff_walking = st.selectbox("DIFF_WALKING", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
    with col4:
        copd = st.selectbox("COPD", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
        kidney_disease = st.selectbox("KIDNEY_DISEASE", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
        depression = st.selectbox("DEPRESSION", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
        arthritis = st.selectbox("ARTHRITIS", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)
        cancer_ever = st.selectbox("CANCER_EVER", [0, 1], format_func=lambda x: "Tidak (0)" if x == 0 else "Ya (1)", help=yes_no_help)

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

st.divider()
st.caption(
    "Educational project only · Model trained on the Florida BRFSS-derived dataset · "
    "Not intended for medical diagnosis."
)
