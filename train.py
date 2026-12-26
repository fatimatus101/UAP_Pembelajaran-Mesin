"""TomatoGuard — training sekali jalan (versi script dari notebook).

Melatih 4 model (Custom CNN, MobileNetV2, ResNet50, InceptionV3) + ensemble.
Hasil langsung tersimpan ke folder proyek:
  models/          -> *_tomato.keras, metrics.json, class_names.json
  static/samples/  -> 1 foto contoh per kelas (galeri & tombol "coba contoh" di web)
  static/results/  -> grafik evaluasi (untuk README & laporan) + training_log.txt

Pemakaian:
  python train.py                                 # default
  python train.py --epochs-head 5 --epochs-ft 8 --epochs-cnn 20
  python train.py --models cnn mobilenetv2        # hanya sebagian model
  python train.py --retrain resnet50              # latih ulang model tertentu dari nol

RESUME OTOMATIS: kalau proses terputus (Ctrl+C, laptop mati, Colab reset), jalankan
perintah yang sama lagi. Model yang sudah selesai dilewati, model yang sedang dilatih
dilanjutkan dari epoch terakhir. Progres ada di folder models/_progress/.

Di Google Colab (disarankan, pakai GPU T4):
  !git clone https://github.com/USERNAME/REPO.git
  %cd REPO
  !pip -q install datasets
  !python train.py
"""
import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path
import matplotlib
matplotlib.use("Agg")                      # tanpa jendela grafik, langsung simpan ke file

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Training 4 model untuk TomatoGuard")
parser.add_argument("--epochs-head", type=int, default=8, help="transfer learning tahap 1 (feature extraction)")
parser.add_argument("--epochs-ft", type=int, default=12, help="transfer learning tahap 2 (fine-tuning)")
parser.add_argument("--epochs-cnn", type=int, default=30, help="epoch maksimum Custom CNN")
parser.add_argument("--batch", type=int, default=32)
parser.add_argument("--img-size", type=int, default=224)
parser.add_argument("--models", nargs="+", default=["cnn", "mobilenetv2", "resnet50", "inceptionv3"],
                    choices=["cnn", "mobilenetv2", "resnet50", "inceptionv3"])
parser.add_argument("--data-dir", default=str(ROOT / "data"), help="folder sementara untuk gambar hasil split")
parser.add_argument("--keep-data", action="store_true", help="jangan hapus folder data setelah selesai")
parser.add_argument("--retrain", nargs="*", default=None, metavar="MODEL",
                    help="latih ulang dari nol: --retrain (semua) atau --retrain resnet50 cnn")
args = parser.parse_args()

MODEL_DIR  = ROOT / "models"
SAMPLE_DIR = ROOT / "static" / "samples"
RESULT_DIR = ROOT / "static" / "results"
for _d in (MODEL_DIR, SAMPLE_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

LOG_FILE = open(RESULT_DIR / "training_log.txt", "a", encoding="utf-8")   # append: log tetap ada saat resume
def log(*a, **kw):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    LOG_FILE.write(msg + "\n"); LOG_FILE.flush()

def section(title):
    log("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)

import time as _time
T_START = _time.time()
log(f"\n##### Mulai: {_time.strftime('%Y-%m-%d %H:%M:%S')} #####")
import os, json, time, random, shutil, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

IMG_SIZE    = args.img_size
BATCH       = args.batch
EPOCHS_HEAD = args.epochs_head     # transfer learning tahap 1: hanya head yang dilatih
EPOCHS_FT   = args.epochs_ft    # transfer learning tahap 2: fine-tuning blok terakhir backbone
EPOCHS_CNN  = args.epochs_cnn    # Custom CNN (dari nol, dengan EarlyStopping)
DATA_DIR    = args.data_dir

log("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
log("GPU:", tf.config.list_physical_devices("GPU"))

section("1. Load dataset")

from datasets import load_dataset

ds = load_dataset("Project-AgML/tomato_leaf_disease", split="train")
CLASS_NAMES = ds.features["label"].names
NUM_CLASSES = len(CLASS_NAMES)
labels_all  = np.array(ds["label"])

log(ds)
log("Jumlah kelas:", NUM_CLASSES)
for i, c in enumerate(CLASS_NAMES):
    log(f"{i:2d}. {c:45s} {np.sum(labels_all == i)} gambar")

section("2. EDA")

counts = pd.Series(labels_all).value_counts().sort_index()
counts.index = CLASS_NAMES

plt.figure(figsize=(10, 4.5))
sns.barplot(x=counts.values, y=counts.index, color="#15803D")
plt.title("Distribusi Kelas Dataset Daun Tomat")
plt.xlabel("Jumlah gambar"); plt.ylabel("")
plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/class_distribution.png", dpi=150); plt.close('all')

# Contoh 1 gambar per kelas (juga disimpan untuk galeri & tombol "coba contoh" di web)
def slugify(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

first_idx = {c: int(np.where(labels_all == c)[0][0]) for c in range(NUM_CLASSES)}
fig, axes = plt.subplots(2, 5, figsize=(16, 7))
for ax, (c, idx) in zip(axes.ravel(), first_idx.items()):
    img = ds[idx]["image"].convert("RGB")
    img.save(f"{SAMPLE_DIR}/{c:02d}_{slugify(CLASS_NAMES[c])}.jpg", quality=92)
    ax.imshow(img); ax.set_title(CLASS_NAMES[c], fontsize=10); ax.axis("off")
plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/sample_images.png", dpi=120); plt.close('all')
log("Ukuran gambar:", ds[0]["image"].size)

section("3. Split stratified 70/15/15")

idx_all = np.arange(len(ds))
idx_train, idx_tmp = train_test_split(idx_all, test_size=0.30, stratify=labels_all, random_state=SEED)
idx_val, idx_test  = train_test_split(idx_tmp, test_size=0.50, stratify=labels_all[idx_tmp], random_state=SEED)
SPLITS = {"train": idx_train, "val": idx_val, "test": idx_test}
SPLIT_COUNTS = {CLASS_NAMES[c]: {s: int(np.sum(labels_all[v] == c)) for s, v in SPLITS.items()} for c in range(NUM_CLASSES)}

# Split disimpan sekali; saat dijalankan ulang (resume) langsung dipakai lagi
marker = os.path.join(DATA_DIR, "split_ok.json")
if os.path.exists(marker) and json.load(open(marker)) == SPLIT_COUNTS:
    log(f"Folder data sudah ada & cocok, dipakai ulang: {DATA_DIR}")
else:
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    for split, idxs in SPLITS.items():
        for c in range(NUM_CLASSES):
            os.makedirs(f"{DATA_DIR}/{split}/{c:02d}_{slugify(CLASS_NAMES[c])}", exist_ok=True)
        sub = ds.select(idxs.tolist())
        for j, ex in enumerate(sub):
            c = ex["label"]
            ex["image"].convert("RGB").save(f"{DATA_DIR}/{split}/{c:02d}_{slugify(CLASS_NAMES[c])}/{j:05d}.jpg", quality=95)
        log(f"{split:5s}: {len(idxs)} gambar")
    json.dump(SPLIT_COUNTS, open(marker, "w"))
log(pd.DataFrame(SPLIT_COUNTS).T.to_string())

section("4. Pipeline tf.data")

def load_split(split, shuffle):
    return keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/{split}", labels="inferred", label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH,
        shuffle=shuffle, seed=SEED)

raw_train, raw_val, raw_test = load_split("train", True), load_split("val", False), load_split("test", False)
assert [n.split("_", 1)[0] for n in raw_train.class_names] == [f"{i:02d}" for i in range(NUM_CLASSES)]

augment = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
    layers.RandomBrightness(0.1, value_range=(0, 255)),
], name="augment")

PREPROCESS = {
    "cnn":         lambda x: x / 255.0,                                   # skala ke [0, 1]
    "mobilenetv2": keras.applications.mobilenet_v2.preprocess_input,      # skala ke [-1, 1]
    "resnet50":    keras.applications.resnet50.preprocess_input,          # RGB->BGR + mean subtraction
    "inceptionv3": keras.applications.inception_v3.preprocess_input,      # skala ke [-1, 1]
}
AUTOTUNE = tf.data.AUTOTUNE

def make_ds(raw, model_key, training):
    pre = PREPROCESS[model_key]
    def _map(x, y):
        if training:
            x = augment(x, training=True)
        return pre(x), tf.one_hot(y, NUM_CLASSES)
    return raw.map(_map, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

y_train = labels_all[idx_train]
cw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y_train)
CLASS_WEIGHT = {i: float(w) for i, w in enumerate(cw)}
log("Class weight:", {CLASS_NAMES[i]: round(w, 3) for i, w in CLASS_WEIGHT.items()})

section("5. Arsitektur model")

def build_custom_cnn():
    reg = keras.regularizers.l2(1e-4)
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = inputs
    for i, f in enumerate([32, 64, 128, 256], start=1):
        x = layers.Conv2D(f, 3, padding="same", kernel_regularizer=reg, name=f"conv{i}a")(x)
        x = layers.BatchNormalization(name=f"bn{i}a")(x)
        x = layers.Activation("relu", name=f"relu{i}a")(x)
        x = layers.Conv2D(f, 3, padding="same", kernel_regularizer=reg, name=f"conv{i}b")(x)
        x = layers.BatchNormalization(name=f"bn{i}b")(x)
        x = layers.Activation("relu", name="cnn_last_relu" if i == 4 else f"relu{i}b")(x)
        if i < 4:
            x = layers.MaxPooling2D(name=f"pool{i}")(x)
            x = layers.Dropout(0.25, name=f"drop{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=reg, name="fc1")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="cnn"), None

MODEL_CFG = {
    "cnn":         dict(display="Custom CNN",  kind="scratch",  last_conv="cnn_last_relu"),
    "mobilenetv2": dict(display="MobileNetV2", kind="transfer", last_conv="out_relu",
                        fn=keras.applications.MobileNetV2, unfreeze_from="block_13_expand"),
    "resnet50":    dict(display="ResNet50",    kind="transfer", last_conv="conv5_block3_out",
                        fn=keras.applications.ResNet50, unfreeze_from="conv5_block1_1_conv"),
    "inceptionv3": dict(display="InceptionV3", kind="transfer", last_conv="mixed10",
                        fn=keras.applications.InceptionV3, unfreeze_after="mixed8"),
}
MODEL_CFG = {k: v for k, v in MODEL_CFG.items() if k in args.models}
KEYS = list(MODEL_CFG)                 # model tunggal
ALL_KEYS = KEYS + ["ensemble"]          # + ensemble
DISPLAY = {k: v["display"] for k, v in MODEL_CFG.items()} | {"ensemble": "Ensemble (rata-rata)"}
PALETTE = {"cnn": "#7c3aed", "mobilenetv2": "#15803D", "resnet50": "#e4572e", "inceptionv3": "#0284c7", "ensemble": "#64748b"}

def build_model(key):
    cfg = MODEL_CFG[key]
    if cfg["kind"] == "scratch":
        return build_custom_cnn()
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    base = cfg["fn"](include_top=False, weights="imagenet", input_tensor=inputs)
    base.trainable = False
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name=key), base

def unfreeze(base, cfg):
    base.trainable = True
    names = [l.name for l in base.layers]
    start = names.index(cfg["unfreeze_from"]) if "unfreeze_from" in cfg else names.index(cfg["unfreeze_after"]) + 1
    for i, l in enumerate(base.layers):
        l.trainable = i >= start and not isinstance(l, layers.BatchNormalization)

def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                  metrics=["accuracy"])

def count_trainable(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))

# Ringkasan arsitektur
for k in KEYS:
    m, _ = build_model(k)
    log(f"{DISPLAY[k]:12s} total params: {m.count_params()/1e6:6.2f} M | layer: {len(m.layers)}")
    del m
keras.backend.clear_session()

# ---------------- training dengan RESUME otomatis ----------------
# Progres disimpan di models/_progress/<model>/ :
#   - *_backup/           : bobot + optimizer + epoch terakhir (BackupAndRestore)
#   - *_history.csv       : riwayat per epoch (CSVLogger)
#   - phase1_done.weights.h5 : tahap 1 selesai (transfer learning)
#   - done.json           : model selesai -> dilewati saat dijalankan ulang
for _g in tf.config.list_physical_devices("GPU"):
    try: tf.config.experimental.set_memory_growth(_g, True)
    except Exception: pass

PROGRESS_DIR = MODEL_DIR / "_progress"
HIST_KEYS = ["loss", "val_loss", "accuracy", "val_accuracy"]
RETRAIN = set(KEYS) if args.retrain == [] else set(args.retrain or [])

def _read_hist(csv):
    if not csv.exists() or csv.stat().st_size == 0:
        return {k: [] for k in HIST_KEYS}
    df = pd.read_csv(csv).drop_duplicates("epoch", keep="last").sort_values("epoch")
    return {k: df[k].astype(float).tolist() for k in HIST_KEYS}

def _fit(model, tr, va, key, phase, epochs, initial_epoch, best, patience):
    pdir = PROGRESS_DIR / key
    csv = pdir / f"{phase}_history.csv"
    prev = _read_hist(csv)["val_accuracy"]
    if prev:
        log(f"  ↻ Melanjutkan {DISPLAY[key]} {phase} (sudah {len(prev)} epoch)")
        best = max([b for b in [best] if b is not None] + prev)
    ckpt = f"{MODEL_DIR}/{key}_tomato.keras"
    cbs = [
        keras.callbacks.BackupAndRestore(str(pdir / f"{phase}_backup")),
        keras.callbacks.CSVLogger(str(csv), append=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True,
                                        initial_value_threshold=best),
    ]
    model.fit(tr, validation_data=va, epochs=epochs, initial_epoch=initial_epoch,
              class_weight=CLASS_WEIGHT, callbacks=cbs, verbose=2)
    return _read_hist(csv)

def train(key):
    cfg = MODEL_CFG[key]
    pdir = PROGRESS_DIR / key
    meta_file = pdir / "config.json"
    if key in RETRAIN and pdir.exists():
        shutil.rmtree(pdir)
        log(f"  ✗ Progres lama {DISPLAY[key]} dihapus (--retrain)")
    elif meta_file.exists() and json.loads(meta_file.read_text()).get("img_size") != IMG_SIZE:
        shutil.rmtree(pdir)
        log(f"  ✗ Ukuran input berbeda dari progres sebelumnya, {DISPLAY[key]} dilatih ulang")
    pdir.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps({"img_size": IMG_SIZE}))
    ckpt = f"{MODEL_DIR}/{key}_tomato.keras"
    done = pdir / "done.json"
    if done.exists() and os.path.exists(ckpt):
        info = json.loads(done.read_text())
        model = keras.models.load_model(ckpt, compile=False)
        if tuple(model.input_shape[1:3]) == (IMG_SIZE, IMG_SIZE):
            log(f"  ✓ {DISPLAY[key]} sudah selesai sebelumnya, dimuat dari {ckpt}")
            return model, info["history"], info["train_time"], info["trainable"]
        log(f"  ✗ {DISPLAY[key]} tersimpan dengan input {model.input_shape[1:3]}, bukan {IMG_SIZE}: dilatih ulang")
        shutil.rmtree(pdir); pdir.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(json.dumps({"img_size": IMG_SIZE}))

    time_file = pdir / "time.json"
    spent = json.loads(time_file.read_text())["seconds"] if time_file.exists() else 0.0
    t0 = time.time()
    model, base = build_model(key)
    tr, va = make_ds(raw_train, key, True), make_ds(raw_val, key, False)
    try:
        if cfg["kind"] == "scratch":
            compile_model(model, 1e-3)
            trainable = count_trainable(model)
            hist = _fit(model, tr, va, key, "main", EPOCHS_CNN, 0, None, 6)
            hist["fine_tune_start"] = None
        else:
            compile_model(model, 1e-3)
            p1 = pdir / "phase1_done.weights.h5"
            if p1.exists():
                model.load_weights(str(p1))
                log(f"  ✓ Tahap 1 {DISPLAY[key]} sudah selesai sebelumnya, dilewati")
            else:
                _fit(model, tr, va, key, "phase1", EPOCHS_HEAD, 0, None, 4)
                model.save_weights(str(p1))
            h1 = _read_hist(pdir / "phase1_history.csv")
            n1 = len(h1["loss"])
            unfreeze(base, cfg)
            compile_model(model, 1e-5)
            trainable = count_trainable(model)
            log(f"Trainable params setelah unfreeze: {trainable:,}")
            h2 = _fit(model, tr, va, key, "phase2", n1 + EPOCHS_FT, n1, max(h1["val_accuracy"]), 4)
            hist = {k: h1[k] + h2[k] for k in HIST_KEYS}
            hist["fine_tune_start"] = n1
    finally:
        time_file.write_text(json.dumps({"seconds": spent + time.time() - t0}))
    train_time = spent + time.time() - t0
    model = keras.models.load_model(ckpt, compile=False)   # bobot terbaik
    model.save(ckpt)   # simpan ulang tanpa state optimizer -> file jauh lebih kecil
    done.write_text(json.dumps({"history": hist, "train_time": train_time, "trainable": int(trainable)}))
    for b in pdir.glob("*_backup"):
        shutil.rmtree(b, ignore_errors=True)
    return model, hist, train_time, trainable

MODELS, HISTORY, TRAIN_TIME, TRAINABLE = {}, {}, {}, {}

def run(key):
    log("=" * 70 + f"\nTraining {DISPLAY[key]}\n" + "=" * 70)
    MODELS[key], HISTORY[key], TRAIN_TIME[key], TRAINABLE[key] = train(key)
    log(f"Waktu training {DISPLAY[key]}: {TRAIN_TIME[key]/60:.1f} menit")

if "cnn" in MODEL_CFG:
    run("cnn")

if "mobilenetv2" in MODEL_CFG:
    run("mobilenetv2")

if "resnet50" in MODEL_CFG:
    run("resnet50")

if "inceptionv3" in MODEL_CFG:
    run("inceptionv3")

section("7. Kurva training")

def plot_curves(key, axes):
    h = HISTORY[key]; ft = h["fine_tune_start"]
    for ax, (m, title) in zip(axes, [("accuracy", "Accuracy"), ("loss", "Loss")]):
        ax.plot(h[m], label="train"); ax.plot(h[f"val_{m}"], label="validation")
        if ft:
            ax.axvline(ft - 0.5, ls="--", c="gray", label="mulai fine-tuning")
        ax.set_title(f"{DISPLAY[key]} — {title}"); ax.set_xlabel("epoch"); ax.legend()

# satu gambar per model (dipakai README)
for key in KEYS:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    plot_curves(key, axes)
    plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/curves_{key}.png", dpi=130); plt.close()

# gabungan semua model
fig, axes = plt.subplots(len(KEYS), 2, figsize=(14, 4.2 * len(KEYS)), squeeze=False)
for r, key in enumerate(KEYS):
    plot_curves(key, axes[r])
plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/training_curves.png", dpi=120); plt.close('all')

section("8. Evaluasi test set")

y_test = np.concatenate([y.numpy() for _, y in raw_test])
PROBS, INFER_MS = {}, {}
for key, model in MODELS.items():
    te = make_ds(raw_test, key, False)
    model.predict(te.take(1), verbose=0)                      # warm-up
    t0 = time.time()
    PROBS[key] = model.predict(te, verbose=0)
    INFER_MS[key] = (time.time() - t0) / len(y_test) * 1000

PROBS["ensemble"] = np.mean([PROBS[k] for k in KEYS], axis=0)
INFER_MS["ensemble"] = sum(INFER_MS[k] for k in KEYS)

def summarize(key):
    y_pred = PROBS[key].argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    pc_p, pc_r, pc_f, pc_s = precision_recall_fscore_support(y_test, y_pred, zero_division=0)
    single = key in MODELS
    return {
        "display": DISPLAY[key],
        "kind": MODEL_CFG[key]["kind"] if single else "ensemble",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": p, "recall_macro": r, "f1_macro": f,
        "f1_weighted": precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)[2],
        "inference_ms_per_image": INFER_MS[key],
        "params_million": MODELS[key].count_params() / 1e6 if single else None,
        "trainable_params_million": TRAINABLE[key] / 1e6 if single else None,
        "size_mb": os.path.getsize(f"{MODEL_DIR}/{key}_tomato.keras") / 1e6 if single else None,
        "train_minutes": TRAIN_TIME[key] / 60 if single else None,
        "epochs": len(HISTORY[key]["loss"]) if single else None,
        "per_class": {CLASS_NAMES[i]: {"precision": float(pc_p[i]), "recall": float(pc_r[i]),
                                       "f1": float(pc_f[i]), "support": int(pc_s[i])} for i in range(NUM_CLASSES)},
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=range(NUM_CLASSES)).tolist(),
    }

SUMMARY = {k: summarize(k) for k in ALL_KEYS}
table = pd.DataFrame({v["display"]: {
    "Accuracy": v["accuracy"], "Precision (macro)": v["precision_macro"],
    "Recall (macro)": v["recall_macro"], "F1 (macro)": v["f1_macro"],
    "Inferensi (ms/gambar)": v["inference_ms_per_image"],
    "Parameter (juta)": v["params_million"], "Ukuran (MB)": v["size_mb"],
} for v in SUMMARY.values()}).T
log("\n" + table.round(4).to_string())

for key in ALL_KEYS:
    log("=" * 70, "\n", DISPLAY[key])
    log(classification_report(y_test, PROBS[key].argmax(1), target_names=CLASS_NAMES, digits=4, zero_division=0))

def plot_cm(key, ax):
    cm = np.array(SUMMARY[key]["confusion_matrix"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax.set_title(f"{DISPLAY[key]} — acc {SUMMARY[key]['accuracy']:.4f}")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.tick_params(axis="x", rotation=60); ax.tick_params(axis="y", rotation=0)

# per model (dipakai README & web)
for key in ALL_KEYS:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    plot_cm(key, ax)
    plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/cm_{key}.png", dpi=130); plt.close()

# gabungan
fig, axes = plt.subplots(2, 3, figsize=(27, 16))
for ax, key in zip(axes.ravel(), ALL_KEYS):
    plot_cm(key, ax)
for ax in axes.ravel()[len(ALL_KEYS):]: ax.axis("off")
plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/confusion_matrices.png", dpi=100); plt.close('all')

metric_cols = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
colors = [PALETTE[k] for k in ALL_KEYS]
ax = table[metric_cols].T.plot(kind="bar", figsize=(13, 5.5), color=colors)
lo = table[metric_cols].values.min()
ax.set_ylim(max(0, lo - 0.05), 1.0); ax.set_title("Perbandingan Metrik pada Test Set")
ax.tick_params(axis="x", rotation=0); ax.legend(loc="lower right", fontsize=9)
for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=7)
plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/model_comparison.png", dpi=150); plt.close('all')

# F1 per kelas
f1_df = pd.DataFrame({DISPLAY[k]: [SUMMARY[k]["per_class"][c]["f1"] for c in CLASS_NAMES] for k in ALL_KEYS}, index=CLASS_NAMES)
f1_df.plot(kind="barh", figsize=(11, 9), color=colors)
plt.xlim(max(0, f1_df.values.min() - 0.05), 1.0); plt.title("F1-score per Kelas"); plt.tight_layout()
plt.savefig(f"{RESULT_DIR}/f1_per_class.png", dpi=150); plt.close('all')

section("9. Analisis error")

def error_analysis(key, top_n=6):
    probs = PROBS[key]
    y_pred, conf = probs.argmax(1), probs.max(1)
    wrong = y_pred != y_test
    rows = []
    for t in range(NUM_CLASSES):
        err_t = wrong & (y_test == t)
        for p in range(NUM_CLASSES):
            m = err_t & (y_pred == p)
            if m.sum():
                rows.append({"Aktual": CLASS_NAMES[t], "Prediksi": CLASS_NAMES[p], "Jumlah": int(m.sum()),
                             "% error kelas aktual": round(100 * m.sum() / err_t.sum(), 1),
                             "Rata-rata confidence": round(float(conf[m].mean()), 3)})
    pairs = pd.DataFrame(rows, columns=["Aktual", "Prediksi", "Jumlah", "% error kelas aktual", "Rata-rata confidence"])
    pairs = pairs.sort_values("Jumlah", ascending=False).head(top_n).reset_index(drop=True)
    c_ok = float(conf[~wrong].mean()) if (~wrong).any() else float("nan")
    c_err = float(conf[wrong].mean()) if wrong.any() else float("nan")
    bins = {"rendah (<0.6)": int((wrong & (conf < 0.6)).sum()),
            "sedang (0.6-0.8)": int((wrong & (conf >= 0.6) & (conf < 0.8)).sum()),
            "tinggi (>=0.8)": int((wrong & (conf >= 0.8)).sum())}
    return {"total_error": int(wrong.sum()), "confidence_benar": c_ok, "confidence_salah": c_err,
            "gap": c_ok - c_err, "tingkat_error": bins, "pasangan_tertukar": pairs.to_dict("records")}, pairs

for key in ALL_KEYS:
    ea, pairs = error_analysis(key)
    SUMMARY[key]["error_analysis"] = ea          # ikut tersimpan ke metrics.json
    log("=" * 70)
    log(f"{DISPLAY[key]} — total error: {ea['total_error']} dari {len(y_test)} gambar test")
    log(f"  Confidence rata-rata  benar: {ea['confidence_benar']:.3f} | salah: {ea['confidence_salah']:.3f} | gap: {ea['gap']:.3f}")
    total = max(ea["total_error"], 1)
    log("  Tingkat confidence pada error: " + ", ".join(f"{k} = {v} ({100 * v / total:.1f}%)" for k, v in ea["tingkat_error"].items()))
    log(pairs.to_string() if len(pairs) else "  Tidak ada error.")

# Grafik analisis error per model: distribusi confidence + tingkat confidence error
for key in ALL_KEYS:
    probs = PROBS[key]; conf = probs.max(1); wrong = probs.argmax(1) != y_test
    ea = SUMMARY[key]["error_analysis"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3), gridspec_kw={"width_ratios": [1.6, 1]})
    axes[0].hist(conf[~wrong], bins=20, range=(0, 1), alpha=0.75, color="#15803D", label=f"benar ({(~wrong).sum()})")
    axes[0].hist(conf[wrong], bins=20, range=(0, 1), alpha=0.85, color="#e4572e", label=f"salah ({wrong.sum()})")
    axes[0].axvline(0.6, ls=":", c="gray"); axes[0].axvline(0.8, ls=":", c="gray")
    axes[0].set_yscale("log"); axes[0].set_xlabel("confidence"); axes[0].set_ylabel("jumlah gambar (log)")
    axes[0].set_title(f"{DISPLAY[key]} — distribusi confidence"); axes[0].legend()
    lv = ea["tingkat_error"]
    axes[1].bar(list(lv.keys()), list(lv.values()), color=["#fbbf24", "#f97316", "#dc2626"])
    for i, v in enumerate(lv.values()): axes[1].text(i, v, str(v), ha="center", va="bottom")
    axes[1].set_title("Tingkat confidence pada error"); axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/error_analysis_{key}.png", dpi=130)
    plt.close('all')

section("9b. Contoh salah prediksi")

def collect_images(indices):
    need, imgs = set(int(i) for i in indices), {}
    if not need:
        return imgs
    for i, (x, _) in enumerate(raw_test.unbatch()):       # urutan sama dengan y_test (shuffle=False)
        if i in need:
            imgs[i] = x.numpy().astype("uint8")
            if len(imgs) == len(need):
                break
    return imgs

for key in KEYS:
    probs = PROBS[key]; y_pred, conf = probs.argmax(1), probs.max(1)
    wrong_idx = np.where(y_pred != y_test)[0]
    wrong_idx = wrong_idx[np.argsort(-conf[wrong_idx])][:8]
    if len(wrong_idx) == 0:
        log(f"{DISPLAY[key]} tidak membuat kesalahan pada test set."); continue
    imgs = collect_images(wrong_idx)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6), squeeze=False)
    for ax in axes.ravel(): ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong_idx):
        ax.imshow(imgs[i])
        ax.set_title(f"Aktual: {CLASS_NAMES[y_test[i]]}\nPrediksi: {CLASS_NAMES[y_pred[i]]}\nconf {conf[i]:.2f}",
                     fontsize=9, color="#b91c1c")
    plt.suptitle(f"Contoh salah prediksi — {DISPLAY[key]} (urut confidence tertinggi)", fontsize=13)
    plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/misclassified_{key}.png", dpi=110); plt.close('all')

section("10. Grad-CAM")

import cv2

def gradcam(model, img_pre, last_conv, class_idx=None):
    grad_model = keras.Model(model.input, [model.get_layer(last_conv).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_pre, training=False)
        if class_idx is None:
            class_idx = int(tf.argmax(preds[0]))
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, class_idx, preds[0].numpy()

def overlay(img_uint8, cam, alpha=0.45):
    heat = cv2.resize(cam, (img_uint8.shape[1], img_uint8.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[..., ::-1]
    return cv2.addWeighted(img_uint8, 1 - alpha, heat, alpha, 0)

xb, yb = next(iter(raw_test.shuffle(64, seed=7).take(1)))
n = min(6, int(xb.shape[0]))
fig, axes = plt.subplots(1 + len(KEYS), n, figsize=(3.1 * n, 3.3 * (1 + len(KEYS))), squeeze=False)
for i in range(n):
    img = xb[i].numpy().astype("uint8")
    axes[0, i].imshow(img); axes[0, i].set_title(f"Aktual:\n{CLASS_NAMES[int(yb[i])]}", fontsize=9)
    for r, key in enumerate(KEYS, start=1):
        pre = np.asarray(PREPROCESS[key](xb[i:i+1].numpy().copy()))
        cam, c, p = gradcam(MODELS[key], pre, MODEL_CFG[key]["last_conv"])
        axes[r, i].imshow(overlay(img, cam))
        ok = "✓" if c == int(yb[i]) else "✗"
        axes[r, i].set_title(f"{DISPLAY[key]} {ok}\n{CLASS_NAMES[c]} ({p[c]:.2f})", fontsize=8)
for ax in axes.ravel(): ax.axis("off")
plt.tight_layout(); plt.savefig(f"{RESULT_DIR}/gradcam_examples.png", dpi=110); plt.close('all')

section("11. Simpan metrics.json")

def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, float) and np.isnan(o): return None
    return o

best_single = max(KEYS, key=lambda k: SUMMARY[k]["f1_macro"])
metrics = clean({
    "project": "TomatoGuard",
    "tensorflow_version": tf.__version__,
    "image_size": IMG_SIZE,
    "class_names": CLASS_NAMES,
    "model_order": ALL_KEYS,
    "dataset": {
        "name": "Project-AgML/tomato_leaf_disease",
        "url": "https://huggingface.co/datasets/Project-AgML/tomato_leaf_disease",
        "original_source": "https://www.kaggle.com/datasets/kaustubhb999/tomatoleaf",
        "license": "CC0-1.0",
        "total_images": int(len(ds)),
        "class_counts": {CLASS_NAMES[i]: int(np.sum(labels_all == i)) for i in range(NUM_CLASSES)},
        "split": {k: int(len(v)) for k, v in SPLITS.items()},
        "split_per_class": SPLIT_COUNTS,
    },
    "training": {"epochs_head": EPOCHS_HEAD, "epochs_finetune": EPOCHS_FT, "epochs_cnn": EPOCHS_CNN,
                 "batch_size": BATCH, "label_smoothing": 0.1,
                 "augmentation": "flip, rotation 0.15, zoom 0.15, contrast 0.15, brightness 0.1 (online)"},
    "history": HISTORY,
    "best_single_model": best_single,
    "models": SUMMARY,
})
with open(f"{MODEL_DIR}/metrics.json", "w") as f: json.dump(metrics, f, indent=2)
with open(f"{MODEL_DIR}/class_names.json", "w") as f: json.dump(CLASS_NAMES, f, indent=2)

log("Model terbaik (single):", DISPLAY[best_single])

section("12. Tabel ringkas")

log("| Model | Accuracy | Precision | Recall | F1 (macro) | Inferensi (ms/img) | Parameter | Ukuran |")
log("|---|---|---|---|---|---|---|---|")
for k, v in SUMMARY.items():
    params = f"{v['params_million']:.2f} M" if v["params_million"] else "-"
    size = f"{v['size_mb']:.1f} MB" if v["size_mb"] else "-"
    log(f"| {v['display']} | {v['accuracy']:.4f} | {v['precision_macro']:.4f} | {v['recall_macro']:.4f} | "
          f"{v['f1_macro']:.4f} | {v['inference_ms_per_image']:.2f} | {params} | {size} |")
log("\nTabel lengkap untuk README dibuat otomatis dengan:  python scripts/fill_readme.py")

import shutil as _sh
if not args.keep_data:
    _sh.rmtree(DATA_DIR, ignore_errors=True)
log(f"\nSelesai dalam {(_time.time() - T_START) / 60:.1f} menit.")
log(f"Model & metrics : {MODEL_DIR}")
log(f"Foto contoh     : {SAMPLE_DIR}")
log(f"Grafik          : {RESULT_DIR}")
log("Langkah berikutnya: python scripts/fill_readme.py  lalu jalankan web.")
LOG_FILE.close()
