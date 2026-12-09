
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Konfigurasi halaman
st.set_page_config(
    page_title="Klasifikasi Rempah Indonesia",
    page_icon="🌿",
    layout="centered"
)

# Judul aplikasi
st.title("🌿 Klasifikasi Citra Rempah-Rempah Indonesia")
st.write(
    "Aplikasi klasifikasi citra rempah-rempah Indonesia "
    "menggunakan Transfer Learning MobileNetV2."
)

# Memuat model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "mobilenetv2_rempah_terbaik.keras"
    )

# Memuat nama kelas
@st.cache_data
def load_class_names():
    with open("class_names.json", "r") as file:
        return json.load(file)

model = load_model()
class_names = load_class_names()

# Upload gambar
st.subheader("Unggah Gambar Rempah")

uploaded_file = st.file_uploader(
    "Pilih gambar rempah-rempah",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Gambar yang diunggah",
        use_container_width=True
    )

    if st.button("Prediksi Gambar", type="primary"):

        # Preprocessing gambar
        image_resized = image.resize((224, 224))

        image_array = np.array(image_resized)
        image_array = np.expand_dims(image_array, axis=0)

        image_array = preprocess_input(
            image_array.astype(np.float32)
        )

        # Prediksi model
        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        # Hasil prediksi
        predicted_index = np.argmax(predictions)
        predicted_class = class_names[predicted_index]
        probability = predictions[predicted_index] * 100

        st.success("Prediksi berhasil dilakukan!")

        st.subheader("Hasil Klasifikasi")
        st.markdown(f"### 🌱 {predicted_class.title()}")

        st.metric(
            label="Probabilitas Prediksi Tertinggi",
            value=f"{probability:.2f}%"
        )

        # Distribusi probabilitas seluruh kelas
        st.subheader("Distribusi Probabilitas")

        probability_data = {
            "Rempah": [name.title() for name in class_names],
            "Probabilitas (%)": predictions * 100
        }

        st.bar_chart(
            probability_data,
            x="Rempah",
            y="Probabilitas (%)",
            horizontal=True
        )