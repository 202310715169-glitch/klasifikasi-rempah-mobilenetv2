
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="SpiceVision | Klasifikasi Rempah",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. CUSTOM CSS DAN FONT INTER
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
}

.block-container {
    max-width: 1050px;
    padding-top: 1.8rem;
    padding-bottom: 1rem;
}

.main-title {
    font-size: 32px;
    font-weight: 700;
    margin-bottom: 2px;
    color: var(--text-color);
    letter-spacing: -1px;
}

.subtitle {
    color: var(--secondary-text-color);
    font-size: 14px;
    margin-bottom: 22px;
    font-weight: 400;
}

.result-card {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.20);
    border-radius: 16px;
    padding: 25px;
    min-height: 260px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.result-label {
    color: var(--secondary-text-color);
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1px;
}

.result-name {
    font-size: 30px;
    font-weight: 700;
    margin-top: 12px;
    margin-bottom: 20px;
    color: #2EAD70;
    text-transform: capitalize;
}

.prob-label {
    color: var(--secondary-text-color);
    font-size: 13px;
    font-weight: 400;
}

.prob-value {
    font-size: 38px;
    font-weight: 700;
    margin-top: 3px;
    color: var(--text-color);
}

.footer {
    text-align: center;
    color: var(--secondary-text-color);
    font-size: 12px;
    margin-top: 28px;
    font-weight: 400;
}

div.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 45px;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
}

[data-testid="stFileUploader"] {
    font-family: 'Inter', sans-serif;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. MEMUAT MODEL DAN NAMA KELAS
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "mobilenetv2_rempah_terbaik.keras"
    )


@st.cache_data
def load_class_names():
    with open("class_names.json", "r") as file:
        return json.load(file)


model = load_model()
class_names = load_class_names()


# ==========================================
# 4. HEADER APLIKASI
# ==========================================

st.markdown(
    '<div class="main-title">🌿 SpiceVision</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Klasifikasi Citra Rempah-Rempah Indonesia '
    'menggunakan Transfer Learning MobileNetV2.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 5. UPLOAD GAMBAR
# ==========================================

st.markdown("#### Unggah Gambar Rempah")

uploaded_file = st.file_uploader(
    "Pilih gambar rempah-rempah",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)


# ==========================================
# 6. TAMPILAN GAMBAR DAN HASIL PREDIKSI
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col_image, col_result = st.columns(
        [1, 1],
        gap="large"
    )

    with col_image:

        st.markdown("#### Gambar yang Diunggah")

        st.image(
            image,
            width=350
        )

        st.caption(
            f"Nama file: {uploaded_file.name}"
        )

    with col_result:

        st.markdown("#### Hasil Klasifikasi")

        if st.button(
            "🔍 Prediksi Gambar",
            type="primary"
        ):

            with st.spinner("Sedang melakukan klasifikasi..."):

                # Preprocessing gambar
                image_resized = image.resize((224, 224))

                image_array = np.array(image_resized)
                image_array = np.expand_dims(
                    image_array,
                    axis=0
                )

                image_array = preprocess_input(
                    image_array.astype(np.float32)
                )

                # Prediksi model
                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

                # Mengambil kelas dengan probabilitas tertinggi
                predicted_index = int(np.argmax(predictions))

                predicted_class = class_names[predicted_index]

                probability = float(
                    predictions[predicted_index] * 100
                )

                # Menyimpan hasil prediksi
                st.session_state["predicted_class"] = predicted_class
                st.session_state["probability"] = probability

        # Menampilkan hasil prediksi
        if "predicted_class" in st.session_state:

            predicted_class = st.session_state["predicted_class"]
            probability = st.session_state["probability"]

            st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">
                        HASIL PREDIKSI
                    </div>

                    <div class="result-name">
                        {predicted_class}
                    </div>

                    <div class="prob-label">
                        Probabilitas Prediksi Tertinggi
                    </div>

                    <div class="prob-value">
                        {probability:.2f}%
                    </div>
                </div>
            """, unsafe_allow_html=True)

        else:

            st.info(
                "Klik tombol Prediksi Gambar untuk "
                "mengetahui jenis rempah."
            )

else:

    st.info(
        "Silakan unggah gambar rempah-rempah "
        "untuk memulai klasifikasi."
    )


# ==========================================
# 7. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    SpiceVision | Klasifikasi Rempah-Rempah Indonesia
    <br>
    Transfer Learning MobileNetV2
</div>
""", unsafe_allow_html=True)
