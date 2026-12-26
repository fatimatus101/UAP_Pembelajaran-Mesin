"""Salin hasil training dari Colab (artifacts.zip) ke folder proyek.

Pemakaian:
    python scripts/import_artifacts.py path/ke/artifacts.zip

Isi zip  ->  tujuan
  artifacts/models/*   ->  models/          (file .keras, metrics.json, class_names.json)
  artifacts/samples/*  ->  static/samples/  (contoh gambar per kelas untuk web)
  artifacts/results/*  ->  static/results/  (grafik untuk README & laporan)
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGETS = {"models": ROOT / "models", "samples": ROOT / "static" / "samples", "results": ROOT / "static" / "results"}


def main(zip_path: str) -> None:
    copied = {k: 0 for k in TARGETS}
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if info.is_dir() or len(parts) < 3 or parts[-2] not in TARGETS:
                continue
            dest = TARGETS[parts[-2]] / parts[-1]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(info))
            copied[parts[-2]] += 1
    for k, n in copied.items():
        print(f"{k:8s}: {n} file -> {TARGETS[k].relative_to(ROOT)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
