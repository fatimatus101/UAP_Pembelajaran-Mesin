"""Logika model: membaca metadata, memuat 4 model, prediksi + Grad-CAM.

Isi: membaca metadata (class_names, metrics), memuat model, prediksi + Grad-CAM,
dan menyiapkan data kelas/contoh gambar untuk halaman web.
"""
import base64
import json
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from disease_info import match_info

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
SAMPLE_DIR = BASE_DIR / "static" / "samples"
FRONTEND_DIR = BASE_DIR / "frontend"
DISPLAY_SIZE = 384
LOW_CONFIDENCE = 0.50
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MODEL_CFG = {
    "cnn": {"file": "cnn_tomato.keras", "display": "Custom CNN", "last_conv": "cnn_last_relu"},
    "mobilenetv2": {"file": "mobilenetv2_tomato.keras", "display": "MobileNetV2", "last_conv": "out_relu"},
    "resnet50": {"file": "resnet50_tomato.keras", "display": "ResNet50", "last_conv": "conv5_block3_out"},
    "inceptionv3": {"file": "inceptionv3_tomato.keras", "display": "InceptionV3", "last_conv": "mixed10"},
}


def model_files_available():
    """Model yang file-nya ada (tanpa memuat TensorFlow), sesuai urutan MODEL_CFG."""
    return [k for k, cfg in MODEL_CFG.items() if (MODEL_DIR / cfg["file"]).exists()]


# ---------------------------------------------------------------- metadata
def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def load_class_names():
    return _load_json(MODEL_DIR / "class_names.json", [])


def load_metrics():
    return _load_json(MODEL_DIR / "metrics.json", None)


def image_size():
    return int((load_metrics() or {}).get("image_size", 224))


def classes_info():
    return [{"index": i, "class": c, **match_info(c)} for i, c in enumerate(load_class_names())]


def list_samples(as_data_uri=False):
    """Contoh gambar per kelas. Flask memakai URL /static/..., Streamlit memakai data URI."""
    names = load_class_names()
    items = []
    if not SAMPLE_DIR.exists():
        return items
    for p in sorted(SAMPLE_DIR.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        idx = int(p.stem.split("_", 1)[0]) if p.stem[:2].isdigit() else None
        name = names[idx] if idx is not None and idx < len(names) else p.stem
        if as_data_uri:
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            url = f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
        else:
            url = f"/static/samples/{p.name}"
        items.append({"url": url, "class": name, "nama": match_info(name)["nama"]})
    return items


# ---------------------------------------------------------------- model
class Predictor:
    """Memuat model sekali (thread-safe) lalu dipakai untuk semua permintaan."""

    def __init__(self):
        self._lock = threading.Lock()
        self.grad_models = None
        self.preprocess = None
        self.class_names = load_class_names()
        self.img_size = image_size()

    def load(self):
        with self._lock:
            if self.grad_models is not None:
                return self
            import keras

            self.preprocess = {
                "cnn": lambda x: x / 255.0,
                "mobilenetv2": keras.applications.mobilenet_v2.preprocess_input,
                "resnet50": keras.applications.resnet50.preprocess_input,
                "inceptionv3": keras.applications.inception_v3.preprocess_input,
            }
            grad_models = {}
            for key, cfg in MODEL_CFG.items():
                path = MODEL_DIR / cfg["file"]
                if not path.exists():
                    print(f"[TomatoGuard] model belum ada: {path.name}")
                    continue
                model = keras.models.load_model(path, compile=False)
                gm = keras.Model(model.input, [model.get_layer(cfg["last_conv"]).output, model.output])
                gm(np.zeros((1, self.img_size, self.img_size, 3), np.float32), training=False)  # warm-up
                grad_models[key] = gm
                print(f"[TomatoGuard] model dimuat: {cfg['display']}")
            self.grad_models = grad_models
            return self

    @property
    def available(self):
        return list(self.grad_models or {})

    def _gradcam(self, key, batch, class_idx=None):
        import tensorflow as tf

        with tf.GradientTape() as tape:
            conv_out, preds = self.grad_models[key](batch, training=False)
            idx = int(tf.argmax(preds[0])) if class_idx is None else class_idx
            score = preds[:, idx]
        grads = tape.gradient(score, conv_out)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1)).numpy()
        return preds[0].numpy(), cam / (cam.max() + 1e-8)

    def predict(self, rgb: np.ndarray, choice: str = "ensemble") -> dict:
        """rgb: array uint8 (H, W, 3). Raise ValueError untuk input/model yang tidak valid."""
        self.load()
        if not self.grad_models:
            raise ValueError("Model belum dimuat. Letakkan file .keras di folder models/.")
        choice = (choice or "ensemble").lower()
        keys = self.available if choice == "ensemble" else [choice]
        if any(k not in self.grad_models for k in keys):
            raise ValueError(f"Model '{choice}' tidak tersedia.")

        names = self.class_names
        size = self.img_size
        # resize mengikuti pipeline training (bilinear, langsung ke ukuran input)
        resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        display = cv2.resize(rgb, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_AREA)

        t0 = time.perf_counter()
        batches = {k: self.preprocess[k](resized[None, ...].copy()) for k in keys}
        probs_k, cams = {}, {}
        for k in keys:
            probs_k[k], cams[k] = self._gradcam(k, batches[k])
        probs = np.mean(list(probs_k.values()), axis=0)
        best = int(np.argmax(probs))
        for k in keys:  # Grad-CAM dihitung terhadap kelas hasil akhir
            if int(np.argmax(probs_k[k])) != best:
                _, cams[k] = self._gradcam(k, batches[k], class_idx=best)
        elapsed = (time.perf_counter() - t0) * 1000

        best_name = names[best]
        top = np.argsort(probs)[::-1][:5]
        return {
            "model": choice,
            "model_display": (f"Ensemble ({len(keys)} model)" if choice == "ensemble" else MODEL_CFG[choice]["display"]),
            "prediction": {"class": best_name, "confidence": round(float(probs[best]), 4), **match_info(best_name)},
            "low_confidence": bool(probs[best] < LOW_CONFIDENCE),
            "top": [{"class": names[i], "nama": match_info(names[i])["nama"], "prob": round(float(probs[i]), 4)}
                    for i in top],
            "original": to_b64(display),
            "gradcam": {
                k: {"display": MODEL_CFG[k]["display"],
                    "heatmap": to_b64(colorize(cams[k], DISPLAY_SIZE)),
                    "focus": round(float((cams[k] > 0.5).mean()), 4),  # porsi area dengan aktivasi kuat
                    "prediction": names[int(np.argmax(probs_k[k]))],
                    "confidence": round(float(np.max(probs_k[k])), 4)}
                for k in keys
            },
            "inference_ms": round(elapsed, 1),
        }


# ---------------------------------------------------------------- helpers
def to_b64(img_rgb: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def colorize(cam: np.ndarray, size: int) -> np.ndarray:
    heat = np.clip(cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC), 0, 1)
    return cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[..., ::-1].copy()


def read_image_bytes(raw: bytes) -> np.ndarray:
    import io
    from PIL import Image, ImageOps

    try:
        img = Image.open(io.BytesIO(raw))
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
    except Exception:
        raise ValueError("File bukan gambar yang valid.")
