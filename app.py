import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# Heart Disease Prediction — IS411 Group 5
# Model artifact: {"pipeline": fitted sklearn Pipeline,
#                  "features": list[str]}
# ---------------------------------------------------------

st.set_page_config(
    page_title="Prediksi Penyakit Jantung",
    page_icon="❤️",
    layout="centered",
)

MODEL_PATH = "heart_model.joblib"


@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)

    if (
        not isinstance(artifact, dict)
        or "pipeline" not in artifact
        or "features" not in artifact
    ):
        raise ValueError(
            "Format model tidak sesuai. Artifact harus berisi "
            "'pipeline' dan 'features'."
        )

    return artifact["pipeline"], list(artifact["features"])


def make_model_input(values: dict, expected_features: list[str]) -> pd.DataFrame:
    """Build model features using the same feature engineering as the notebook."""
    row = dict(values)

    # Sleep abnormality
    sleep_hours = float(np.clip(row.pop("SLEEP_HOURS"), 3, 14))
    row["SLEEP_ABNORMAL"] = float(sleep_hours < 6 or sleep_hours > 9)

    # Total unhealthy days
    row["POOR_HEALTH_DAYS_TOTAL"] = (
        row["PHYS_UNHEALTHY_DAYS"] + row["MENT_UNHEALTHY_DAYS"]
    )

    # Comorbidity count: six conditions
    row["COMORBIDITY_COUNT"] = sum(
        row[name]
        for name in (
            "ASTHMA",
            "COPD",
            "KIDNEY_DISEASE",
            "DEPRESSION",
            "ARTHRITIS",
            "CANCER_EVER",
        )
    )

    # Cardiovascular risk count: six factors
    row["CARDIO_RISK_COUNT"] = sum([
        row["HIGH_BP"],
        row["HIGH_CHOL"],
        int(row["DIABETES"] == 2),
        int(row["SMOKING"] == "Current"),
        int(row["BMI"] >= 30),
        int(row["PHYS_ACTIVE"] == 0),
    ])

    # Interaction features
    row["BP_CHOL_BOTH"] = float(row["HIGH_BP"] * row["HIGH_CHOL"])
    row["AGE_X_CARDIO_RISK"] = float(
        row["AGE"] * row["CARDIO_RISK_COUNT"]
    )

    missing = [
        feature
        for feature in expected_features
        if feature not in row
    ]

    if missing:
        raise ValueError(
            "Input aplikasi belum mencakup fitur model berikut: "
            + ", ".join(missing)
        )

    # Preserve the exact feature order used during training
    return pd.DataFrame(
        [[row[feature] for feature in expected_features]],
        columns=expected_features,
    )


# ---------------------------------------------------------
# Display labels and model values
# ---------------------------------------------------------

SEX_OPTIONS = {
    "Male": "Laki-laki",
    "Female": "Perempuan",
}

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

SMOKING_OPTIONS = {
    "Never": "Tidak pernah merokok",
    "Former": "Mantan perokok",
    "Current": "Perokok aktif",
}

INCOME_OPTIONS = {
    1: "Kurang dari US$15.000 per tahun",
    2: "US$15.000 – kurang dari US$25.000",
    3: "US$25.000 – kurang dari US$35.000",
    4: "US$35.000 – kurang dari US$50.000",
    5: "US$50.000 – kurang dari US$100.000",
    6: "US$100.000 – kurang dari US$200.000",
    7: "US$200.000 atau lebih",
}

GEN_HEALTH_OPTIONS = {
    1: "Prima",
    2: "Sangat baik",
    3: "Baik",
    4: "Cukup",
    5: "Buruk",
}

DIABETES_OPTIONS = {
    0: "Tidak",
    1: "Pradiabetes / borderline",
    2: "Ya",
}


def coded_select(label, options, default):
    keys = list(options)

    return st.selectbox(
        label,
        keys,
        index=keys.index(default),
        format_func=options.get,
    )


def yes_no(label, help_text=None):
    return st.selectbox(
        label,
        [0, 1],
        format_func=lambda value: "Ya" if value else "Tidak",
        help=help_text,
    )


# ---------------------------------------------------------
# Application
# ---------------------------------------------------------

st.title("Prediksi Penyakit Jantung")
st.caption(
    "Aplikasi prediksi berbasis data survei kesehatan BRFSS Florida."
)

try:
    pipeline, FEATURES = load_model()

except FileNotFoundError:
    st.error(
        "`heart_model.joblib` tidak ditemukan. Letakkan file model hasil "
        "deployment notebook di folder yang sama dengan `app.py`."
    )
    st.stop()

except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()


with st.form("prediction_form"):

    st.subheader("Profil responden")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Usia",
            min_value=18,
            max_value=100,
            value=45,
            step=1,
        )

        sex = coded_select(
            "Jenis kelamin",
            SEX_OPTIONS,
            "Male",
        )

        race = coded_select(
            "Ras / etnis",
            RACE_OPTIONS,
            "White",
        )

        smoking = coded_select(
            "Status merokok",
            SMOKING_OPTIONS,
            "Never",
        )

        income = coded_select(
            "Pendapatan rumah tangga per tahun",
            INCOME_OPTIONS,
            5,
        )

        gen_health = coded_select(
            "Kondisi kesehatan umum",
            GEN_HEALTH_OPTIONS,
            3,
        )

        diabetes = coded_select(
            "Diabetes",
            DIABETES_OPTIONS,
            0,
        )

    with col2:
        sleep_hours = st.number_input(
            "Rata-rata waktu tidur (jam per hari)",
            min_value=0.0,
            max_value=24.0,
            value=7.0,
            step=0.5,
        )

        bmi = st.number_input(
            "Indeks massa tubuh (BMI)",
            min_value=10.0,
            max_value=70.0,
            value=25.0,
            step=0.1,
            help=(
                "BMI digunakan untuk menghitung faktor risiko obesitas "
                "(BMI 30 atau lebih)."
            ),
        )

        phys_unhealthy_days = st.number_input(
            "Hari dengan kesehatan fisik buruk",
            min_value=0,
            max_value=30,
            value=0,
            step=1,
            help="Jumlah hari dalam 30 hari terakhir.",
        )

        ment_unhealthy_days = st.number_input(
            "Hari dengan kesehatan mental buruk",
            min_value=0,
            max_value=30,
            value=0,
            step=1,
            help="Jumlah hari dalam 30 hari terakhir.",
        )

    st.subheader("Kondisi kesehatan")

    col3, col4 = st.columns(2)

    with col3:
        high_bp = yes_no("Tekanan darah tinggi")
        high_chol = yes_no("Kolesterol tinggi")
        phys_active = yes_no("Aktif secara fisik")
        has_insurance = yes_no("Memiliki asuransi kesehatan")

        checkup_past_year = yes_no(
            "Pemeriksaan kesehatan dalam setahun terakhir"
        )

        diff_walking = yes_no(
            "Mengalami kesulitan berjalan"
        )

    with col4:
        asthma = yes_no("Asma")
        copd = yes_no(
            "PPOK (penyakit paru obstruktif kronis)"
        )
        kidney_disease = yes_no("Penyakit ginjal")
        depression = yes_no("Depresi")
        arthritis = yes_no("Artritis")
        cancer_ever = yes_no("Pernah menderita kanker")

    submitted = st.form_submit_button(
        "Prediksi",
        type="primary",
        use_container_width=True,
    )


# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------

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
        "BMI": bmi,

        "PHYS_UNHEALTHY_DAYS": phys_unhealthy_days,
        "MENT_UNHEALTHY_DAYS": ment_unhealthy_days,

        "HIGH_BP": high_bp,
        "HIGH_CHOL": high_chol,
        "PHYS_ACTIVE": phys_active,

        "HAS_INSURANCE": has_insurance,
        "CHECKUP_PAST_YEAR": checkup_past_year,
        "DIFF_WALKING": diff_walking,

        "ASTHMA": asthma,
        "COPD": copd,
        "KIDNEY_DISEASE": kidney_disease,
        "DEPRESSION": depression,
        "ARTHRITIS": arthritis,
        "CANCER_EVER": cancer_ever,
    }

    try:
        model_input = make_model_input(
            input_values,
            FEATURES,
        )

        score = float(
            pipeline.predict_proba(model_input)[0, 1]
        )

        prediction = int(score >= 0.5)

        st.divider()
        st.subheader("Hasil prediksi")

        result_col1, result_col2 = st.columns(2)

        result_col1.metric(
            "Skor model",
            f"{score * 100:.1f}%",
        )

        result_col2.metric(
            "Hasil klasifikasi",
            "Positif" if prediction else "Negatif",
        )

        if prediction:
            st.warning(
                "Model mengklasifikasikan responden ke kelas positif "
                "penyakit jantung."
            )
        else:
            st.success(
                "Model mengklasifikasikan responden ke kelas negatif "
                "penyakit jantung."
            )

        st.caption(
            "Skor merupakan keluaran model berdasarkan pola pada data "
            "pelatihan, bukan probabilitas klinis yang tervalidasi. "
            "Hasil ini bukan diagnosis medis dan tidak menggantikan "
            "konsultasi dengan tenaga kesehatan."
        )

        with st.expander(
            "Lihat ringkasan fitur yang dikirim ke model"
        ):
            st.dataframe(
                model_input,
                use_container_width=True,
            )

    except Exception as exc:
        st.error(
            f"Tidak dapat membuat prediksi: {exc}"
        )