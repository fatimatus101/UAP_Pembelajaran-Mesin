"""Isi otomatis tabel & grafik hasil training ke README.md.

Pemakaian (setelah training selesai dan models/metrics.json sudah ada):
    python scripts/fill_readme.py

Script ini mengganti isi di antara penanda berikut di README.md:
    <!-- AUTO:nama --> ... <!-- /AUTO:nama -->
Bagian lain README tidak disentuh, jadi aman dijalankan berulang kali.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from disease_info import match_info  # noqa: E402

README = ROOT / "README.md"
METRICS = ROOT / "models" / "metrics.json"
RESULTS = "static/results"


def pct(v, d=1):
    return "-" if v is None else f"{v * 100:.{d}f}%"


def num(v, fmt):
    return "-" if v is None else format(v, fmt)


def img(name, alt):
    return f"![{alt}]({RESULTS}/{name})" if (ROOT / RESULTS / name).exists() else f"_(gambar `{name}` belum ada)_"


def bar(v, width=40):
    return "█" * max(1, round(v * width))


def main():
    if not METRICS.exists():
        sys.exit("models/metrics.json belum ada. Jalankan training (notebook atau train.py) dulu.")
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    models = m["models"]
    order = [k for k in m.get("model_order", list(models)) if k in models]
    singles = [k for k in order if k != "ensemble"]
    classes = m["class_names"]
    ds = m["dataset"]
    best = max(singles, key=lambda k: models[k]["f1_macro"])
    best_all = max(order, key=lambda k: models[k]["f1_macro"])
    name = lambda k: models[k]["display"]
    nama = lambda c: match_info(c)["nama"]

    S = {}

    # ---------------------------------------------------------- badges
    S["badges"] = (
        f'<img src="https://img.shields.io/badge/Best%20Accuracy-{models[best_all]["accuracy"] * 100:.1f}%25-brightgreen" alt="Best Accuracy"> '
        f'<img src="https://img.shields.io/badge/Models-{len(singles)}%20%2B%20Ensemble-blue" alt="Models"> '
        f'<img src="https://img.shields.io/badge/Classes-{len(classes)}-purple" alt="Classes"> '
        f'<img src="https://img.shields.io/badge/Images-{ds["total_images"]:,}-orange" alt="Images">'.replace(",", ".")
    )

    # ---------------------------------------------------------- dataset
    spc = ds.get("split_per_class")
    rows = ["| Kelas | Nama Indonesia | Train | Validasi | Test | Total |", "|---|---|---|---|---|---|"]
    for c in classes:
        tot = ds["class_counts"][c]
        tr, va, te = (spc[c]["train"], spc[c]["val"], spc[c]["test"]) if spc else ("-", "-", "-")
        rows.append(f"| **{c}** | {nama(c)} | {tr} | {va} | {te} | {tot} |")
    sp = ds["split"]
    rows.append(f"| **Total** | | **{sp['train']}** | **{sp['val']}** | **{sp['test']}** | **{ds['total_images']}** |")
    total = ds["total_images"]
    chart = "\n".join(f"{nama(c)[:22]:<23}{bar(ds['class_counts'][c] / max(ds['class_counts'].values()), 30)} "
                      f"{ds['class_counts'][c] / total * 100:.1f}%" for c in classes)
    S["dataset"] = "\n".join(rows) + f"\n\n```\n{chart}\n```\n\n{img('class_distribution.png', 'Distribusi kelas')}\n\n{img('sample_images.png', 'Contoh gambar per kelas')}"

    # ---------------------------------------------------------- overall
    rows = ["| Model | Accuracy | Precision | Recall | F1 (macro) | Parameter | Trainable (akhir) | Ukuran | Inferensi | Epoch |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for k in order:
        v = models[k]
        b = "**" if k == best_all else ""
        rows.append(f"| {b}{name(k)}{b}{' 🏆' if k == best_all else ''} | {b}{pct(v['accuracy'])}{b} | {pct(v['precision_macro'])} | "
                    f"{pct(v['recall_macro'])} | {b}{pct(v['f1_macro'])}{b} | {num(v.get('params_million'), '.2f')}{' M' if v.get('params_million') else ''} | "
                    f"{num(v.get('trainable_params_million'), '.2f')}{' M' if v.get('trainable_params_million') else ''} | "
                    f"{num(v.get('size_mb'), '.1f')}{' MB' if v.get('size_mb') else ''} | {v['inference_ms_per_image']:.2f} ms | {v.get('epochs') or '-'} |")
    acc_chart = "\n".join(f"{name(k):<22}{bar(models[k]['accuracy'])} {pct(models[k]['accuracy'])}"
                          for k in sorted(order, key=lambda k: -models[k]["accuracy"]))
    S["overall"] = "\n".join(rows) + f"\n\n```\nAccuracy (test set)\n{acc_chart}\n```\n\n{img('model_comparison.png', 'Perbandingan metrik')}"

    # ---------------------------------------------------------- curves
    parts = []
    for k in singles:
        parts.append(f"#### {name(k)}\n{img(f'curves_{k}.png', f'Kurva training {name(k)}')}")
    S["curves"] = "\n\n".join(parts)

    # ---------------------------------------------------------- per class
    parts = []
    for i, c in enumerate(classes, start=1):
        rows = [f"### {i}. {nama(c)} (`{c}`)", "", "| Model | Precision | Recall | F1-Score | Support |", "|---|---|---|---|---|"]
        win = max(order, key=lambda k: models[k]["per_class"][c]["f1"])
        for k in order:
            pc = models[k]["per_class"][c]
            b = "**" if k == win else ""
            rows.append(f"| {b}{name(k)}{b} | {pc['precision']:.3f} | {pc['recall']:.3f} | {b}{pc['f1']:.3f}{b} | {pc['support']} |")
        rows.append(f"\n**Terbaik: {name(win)}** ✅ (F1 {models[win]['per_class'][c]['f1']:.3f})")
        parts.append("\n".join(rows))
    S["perclass"] = f"{img('f1_per_class.png', 'F1 per kelas')}\n\n" + "\n\n".join(parts)

    # ---------------------------------------------------------- error analysis
    parts = []
    for k in order:
        ea = models[k].get("error_analysis")
        title = f"### {name(k)}{' (Model Terbaik)' if k == best else ''}"
        if not ea:
            parts.append(title + "\n\n_Analisis error belum tersedia._")
            continue
        rows = [title, "", "#### Pola kesalahan (pasangan kelas tertukar)", "",
                "| Aktual | Prediksi | Jumlah | % dari error kelas aktual | Rata-rata confidence |", "|---|---|---|---|---|"]
        for p in ea["pasangan_tertukar"]:
            rows.append(f"| {p['Aktual']} | {p['Prediksi']} | {p['Jumlah']} | {p['% error kelas aktual']}% | {p['Rata-rata confidence']:.3f} |")
        if not ea["pasangan_tertukar"]:
            rows.append("| - | - | 0 | - | - |")
        tot = max(ea["total_error"], 1)
        lv = ea["tingkat_error"]
        rows += ["", "#### Analisis confidence", "",
                 f"- Total error: **{ea['total_error']}** dari {sp['test']} gambar test",
                 f"- Confidence prediksi benar: **{num(ea['confidence_benar'], '.3f')}**",
                 f"- Confidence prediksi salah: **{num(ea['confidence_salah'], '.3f')}**",
                 f"- **Gap confidence: {num(ea['gap'], '.3f')}**",
                 "", "| Tingkat confidence | Jumlah error | Persentase |", "|---|---|---|"]
        for lbl, v in lv.items():
            rows.append(f"| {lbl} | {v} | {v / tot * 100:.1f}% |")
        hi = lv.get("tinggi (>=0.8)", 0) / tot * 100
        if ea["total_error"]:
            rows.append(f"\n{'⚠️' if hi >= 30 else 'ℹ️'} {hi:.1f}% error terjadi dengan confidence tinggi (≥0.8)"
                        f"{', menandakan pola salah klasifikasi yang sistematis.' if hi >= 30 else '.'}")
        rows += ["", f"#### Confusion matrix\n{img(f'cm_{k}.png', f'Confusion matrix {name(k)}')}",
                 "", f"#### Visualisasi analisis error\n{img(f'error_analysis_{k}.png', f'Analisis error {name(k)}')}"]
        if k != "ensemble":
            rows += ["", f"#### Contoh salah klasifikasi\n{img(f'misclassified_{k}.png', f'Contoh salah klasifikasi {name(k)}')}"]
        parts.append("\n".join(rows))
    S["error"] = "\n\n---\n\n".join(parts)

    # ---------------------------------------------------------- strengths & weaknesses (berbasis angka)
    rank = sorted(singles, key=lambda k: -models[k]["f1_macro"])
    fastest = min(singles, key=lambda k: models[k]["inference_ms_per_image"])
    smallest = min((k for k in singles if models[k].get("size_mb")), key=lambda k: models[k]["size_mb"], default=None)
    rows = ["| Model | ✅ Kelebihan (dari hasil) | ⚠️ Kekurangan (dari hasil) |", "|---|---|---|"]
    for k in singles:
        v = models[k]
        weak_c, weak_v = min(v["per_class"].items(), key=lambda kv: kv[1]["f1"])
        strong_c, strong_v = max(v["per_class"].items(), key=lambda kv: kv[1]["f1"])
        plus = [f"Peringkat F1 #{rank.index(k) + 1} ({pct(v['f1_macro'])})", f"Terbaik di {nama(strong_c)} (F1 {strong_v['f1']:.2f})"]
        minus = [f"Terlemah di {nama(weak_c)} (F1 {weak_v['f1']:.2f})"]
        if k == fastest:
            plus.append(f"Inferensi tercepat ({v['inference_ms_per_image']:.1f} ms)")
        else:
            minus.append(f"Inferensi {v['inference_ms_per_image'] / models[fastest]['inference_ms_per_image']:.1f}× lebih lambat dari {name(fastest)}")
        if smallest and k == smallest:
            plus.append(f"Ukuran terkecil ({v['size_mb']:.1f} MB)")
        elif v.get("size_mb") and v["size_mb"] > 50:
            minus.append(f"Ukuran besar ({v['size_mb']:.0f} MB)")
        ea = v.get("error_analysis") or {}
        if ea.get("gap") is not None:
            (plus if ea["gap"] >= 0.15 else minus).append(f"Gap confidence {ea['gap']:.3f}")
        rows.append(f"| **{name(k)}** | {'<br>'.join('• ' + x for x in plus)} | {'<br>'.join('• ' + x for x in minus)} |")
    S["strengths"] = "\n".join(rows)

    # ---------------------------------------------------------- summary
    win, run = models[rank[0]], models[rank[1]] if len(rank) > 1 else None
    pts = [f"**{win['display']}** adalah model tunggal terbaik dengan F1 macro **{pct(win['f1_macro'], 2)}**"
           + (f", selisih {((win['f1_macro'] - run['f1_macro']) * 100):.2f} poin dari {run['display']}." if run else ".")]
    if "cnn" in singles and len(singles) > 1:
        bt = next(k for k in rank if k != "cnn")
        d = (models[bt]["f1_macro"] - models["cnn"]["f1_macro"]) * 100
        pts.append(f"Transfer learning ({name(bt)}) {'unggul' if d >= 0 else 'tertinggal'} **{abs(d):.2f} poin** F1 dibanding Custom CNN yang dilatih dari nol.")
    pts.append(f"Model tercepat adalah **{name(fastest)}** ({models[fastest]['inference_ms_per_image']:.2f} ms/gambar)"
               + (f", dan yang terkecil adalah **{name(smallest)}** ({models[smallest]['size_mb']:.1f} MB)." if smallest else "."))
    if "ensemble" in models:
        g = (models["ensemble"]["f1_macro"] - win["f1_macro"]) * 100
        pts.append(f"Ensemble menghasilkan F1 **{pct(models['ensemble']['f1_macro'], 2)}** ({'+' if g >= 0 else ''}{g:.2f} poin dari model tunggal terbaik).")
    weak_c, weak_v = min(models[rank[0]]["per_class"].items(), key=lambda kv: kv[1]["f1"])
    pts.append(f"Kelas tersulit untuk model terbaik adalah **{nama(weak_c)}** (F1 {weak_v['f1']:.3f}).")
    ea = models[rank[0]].get("error_analysis") or {}
    if ea.get("pasangan_tertukar"):
        p = ea["pasangan_tertukar"][0]
        pts.append(f"Kesalahan paling sering pada model terbaik: **{p['Aktual']} → {p['Prediksi']}** ({p['Jumlah']} gambar).")
    S["summary"] = "\n".join(f"{i}. {t}" for i, t in enumerate(pts, start=1))

    # ---------------------------------------------------------- quick stats
    S["quickstats"] = "\n".join([
        "| Metrik | Nilai |", "|---|---|",
        f"| 🎯 Akurasi terbaik | {pct(models[best_all]['accuracy'])} ({name(best_all)}) |",
        f"| 🏆 F1 macro terbaik | {models[best_all]['f1_macro']:.3f} ({name(best_all)}) |",
        f"| 📦 Model dilatih | {len(singles)} + ensemble |",
        f"| 🍃 Kelas | {len(classes)} |",
        f"| 📸 Gambar test | {sp['test']:,} |".replace(",", "."),
        f"| ⚡ Inferensi tercepat | {models[fastest]['inference_ms_per_image']:.1f} ms ({name(fastest)}) |",
    ])

    # ---------------------------------------------------------- tulis
    text = README.read_text(encoding="utf-8")
    filled = []
    for key, content in S.items():
        pat = re.compile(rf"(<!-- AUTO:{key} -->)(.*?)(<!-- /AUTO:{key} -->)", re.S)
        if pat.search(text):
            text = pat.sub(lambda mt: f"{mt.group(1)}\n{content}\n{mt.group(3)}", text)
            filled.append(key)
    README.write_text(text, encoding="utf-8")
    print("README.md diperbarui. Bagian terisi:", ", ".join(filled))
    print("Jangan lupa ganti USERNAME, link live demo, dan NIM secara manual.")


if __name__ == "__main__":
    main()
