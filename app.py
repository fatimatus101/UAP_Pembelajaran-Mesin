"""TomatoGuard — aplikasi Streamlit dengan tampilan web custom.

Jalankan:  streamlit run app.py   ->  http://localhost:8501
Model    :  Custom CNN, MobileNetV2, ResNet50, InceptionV3 (+ ensemble)

Halaman di folder frontend/ (HTML/CSS/JS) ditampilkan layar penuh sebagai
Streamlit custom component. Prediksi + Grad-CAM dijalankan oleh inference.py.
"""
import base64

import streamlit as st
import streamlit.components.v1 as components

import inference as inf

st.set_page_config(page_title="TomatoGuard — Deteksi Penyakit Daun Tomat", layout="wide", initial_sidebar_state="collapsed")

# Sembunyikan elemen bawaan Streamlit agar yang terlihat hanya web custom
st.markdown("""
<style>
  header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"],
  [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none !important; }
  html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main { overflow: hidden !important; }
  .block-container, [data-testid="stMainBlockContainer"] { padding: 0 !important; max-width: 100% !important; }
  [data-testid="stVerticalBlock"] { gap: 0 !important; }
  [data-testid="stElementContainer"]:has(style) { display: none !important; }
  iframe { display: block; border: 0; width: 100%; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_predictor():
    return inf.Predictor()


@st.cache_data(show_spinner=False)
def page_data():
    return {"classes": inf.classes_info(), "samples": inf.list_samples(as_data_uri=True),
            "metrics": inf.load_metrics(), "models": inf.model_files_available()}


tomatoguard = components.declare_component("tomatoguard", path=str(inf.FRONTEND_DIR))

# Proses permintaan prediksi terbaru dari halaman web (dikirim bridge.js lewat setComponentValue)
req = st.session_state.get("tomatoguard")
if isinstance(req, dict) and req.get("id") and req["id"] != st.session_state.get("last_request_id"):
    st.session_state["last_request_id"] = req["id"]
    try:
        raw = base64.b64decode(str(req.get("image", "")).split(",", 1)[-1])
        result = get_predictor().predict(inf.read_image_bytes(raw), str(req.get("model", "ensemble")))
    except ValueError as e:
        result = {"error": str(e)}
    except Exception as e:  # jangan sampai halaman menunggu tanpa pesan
        result = {"error": f"Terjadi kesalahan saat memproses gambar: {e}"}
    st.session_state["last_result"] = {"id": req["id"], **result}

tomatoguard(data=page_data(), result=st.session_state.get("last_result"),
            key="tomatoguard", default=None, height=900)

# Muat model setelah halaman tampil, supaya prediksi pertama tidak menunggu lama
get_predictor().load()
