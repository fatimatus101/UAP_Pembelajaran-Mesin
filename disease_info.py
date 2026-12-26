"""Informasi singkat tiap kelas penyakit daun tomat (Bahasa Indonesia).

Kunci dicocokkan ke nama kelas dari dataset lewat `match_info()` sehingga tetap
bekerja walaupun penulisan nama kelas sedikit berbeda (spasi, huruf besar, dll).
Rekomendasi bersifat umum; untuk dosis pestisida selalu ikuti label produk
atau anjuran penyuluh pertanian setempat.
"""
import re

DISEASES = {
    "healthy": {
        "nama": "Daun Sehat",
        "latin": "-",
        "penyebab": "Tidak ada gejala penyakit.",
        "tingkat": "aman",
        "gejala": [
            "Warna hijau merata tanpa bercak",
            "Permukaan daun mulus, tidak menggulung",
        ],
        "penanganan": [
            "Pertahankan penyiraman di pangkal tanaman, bukan di daun",
            "Beri jarak tanam agar sirkulasi udara baik",
            "Pantau daun bagian bawah secara rutin",
        ],
    },
    "bacterial_spot": {
        "nama": "Bercak Bakteri",
        "latin": "Xanthomonas spp.",
        "penyebab": "Bakteri",
        "tingkat": "sedang",
        "gejala": [
            "Bercak kecil gelap, tampak basah, sering dikelilingi halo kuning",
            "Bercak dapat menyatu sehingga daun menguning dan rontok",
        ],
        "penanganan": [
            "Buang dan musnahkan daun yang terinfeksi",
            "Hindari penyiraman dari atas daun dan bekerja saat daun basah",
            "Gunakan benih sehat dan lakukan rotasi tanaman",
            "Bakterisida berbahan tembaga sesuai label dapat membantu pencegahan",
        ],
    },
    "early_blight": {
        "nama": "Bercak Kering (Early Blight)",
        "latin": "Alternaria solani",
        "penyebab": "Jamur",
        "tingkat": "sedang",
        "gejala": [
            "Bercak cokelat dengan cincin konsentris seperti papan target",
            "Biasanya muncul dulu pada daun tua di bagian bawah",
        ],
        "penanganan": [
            "Pangkas daun bawah yang terinfeksi",
            "Beri mulsa agar percikan tanah tidak mengenai daun",
            "Rotasi tanaman, hindari menanam terung-terungan berturut-turut",
            "Fungisida protektan sesuai anjuran penyuluh",
        ],
    },
    "late_blight": {
        "nama": "Busuk Daun (Late Blight)",
        "latin": "Phytophthora infestans",
        "penyebab": "Oomycete (mirip jamur)",
        "tingkat": "tinggi",
        "gejala": [
            "Bercak besar tidak beraturan, hijau keabu-abuan tampak berminyak",
            "Lapisan putih seperti kapas di balik daun saat lembap",
            "Menyebar sangat cepat pada cuaca dingin dan basah",
        ],
        "penanganan": [
            "Segera cabut dan musnahkan tanaman yang parah (jangan dikompos)",
            "Perbaiki jarak tanam dan drainase",
            "Aplikasikan fungisida sistemik/protektan sesuai label",
        ],
    },
    "leaf_mold": {
        "nama": "Jamur Daun (Leaf Mold)",
        "latin": "Passalora fulva (Fulvia fulva)",
        "penyebab": "Jamur",
        "tingkat": "sedang",
        "gejala": [
            "Bercak kuning pucat di permukaan atas daun",
            "Lapisan beludru hijau zaitun keabuan di permukaan bawah",
        ],
        "penanganan": [
            "Turunkan kelembapan, terutama di greenhouse",
            "Tingkatkan ventilasi dan jarak tanam",
            "Buang daun terinfeksi; gunakan varietas tahan bila ada",
        ],
    },
    "septoria_leaf_spot": {
        "nama": "Bercak Daun Septoria",
        "latin": "Septoria lycopersici",
        "penyebab": "Jamur",
        "tingkat": "sedang",
        "gejala": [
            "Banyak bercak bulat kecil, tepi gelap dan tengah abu-abu",
            "Kadang terlihat titik hitam kecil di tengah bercak",
        ],
        "penanganan": [
            "Buang daun bawah yang terinfeksi",
            "Beri mulsa dan hindari penyiraman dari atas",
            "Bersihkan sisa tanaman setelah panen",
            "Fungisida sesuai anjuran bila serangan meluas",
        ],
    },
    "spider_mites": {
        "nama": "Tungau Laba-laba",
        "latin": "Tetranychus urticae",
        "penyebab": "Hama (tungau)",
        "tingkat": "sedang",
        "gejala": [
            "Bintik-bintik kecil kuning/putih pada daun",
            "Daun menguning, mengering, kadang ada jaring halus",
        ],
        "penanganan": [
            "Semprot balik daun dengan air untuk mengurangi populasi",
            "Gunakan sabun insektisida atau minyak nimba",
            "Akarisida bila serangan berat, sesuai label",
        ],
    },
    "target_spot": {
        "nama": "Bercak Target",
        "latin": "Corynespora cassiicola",
        "penyebab": "Jamur",
        "tingkat": "sedang",
        "gejala": [
            "Bercak cokelat dengan cincin konsentris dan tepi kekuningan",
            "Bercak dapat melebar dan menyebabkan daun gugur",
        ],
        "penanganan": [
            "Perbaiki sirkulasi udara dengan pemangkasan",
            "Buang sisa tanaman terinfeksi",
            "Fungisida sesuai anjuran penyuluh",
        ],
    },
    "mosaic_virus": {
        "nama": "Virus Mosaik Tomat",
        "latin": "Tomato mosaic virus (ToMV)",
        "penyebab": "Virus",
        "tingkat": "tinggi",
        "gejala": [
            "Pola mosaik belang hijau muda dan hijau tua",
            "Daun keriput atau berubah bentuk, pertumbuhan terhambat",
        ],
        "penanganan": [
            "Tidak ada obat; cabut dan musnahkan tanaman terinfeksi",
            "Cuci tangan dan sterilkan alat setelah menyentuh tanaman sakit",
            "Gunakan benih sehat dan varietas tahan",
        ],
    },
    "yellow_leaf_curl_virus": {
        "nama": "Virus Keriting Kuning (TYLCV)",
        "latin": "Tomato yellow leaf curl virus",
        "penyebab": "Virus, ditularkan kutu kebul (Bemisia tabaci)",
        "tingkat": "tinggi",
        "gejala": [
            "Daun menggulung ke atas dan menguning di bagian tepi",
            "Tanaman kerdil, bunga rontok, buah sedikit",
        ],
        "penanganan": [
            "Kendalikan kutu kebul (perangkap kuning, insektisida sesuai label)",
            "Cabut tanaman terinfeksi untuk mencegah penularan",
            "Gunakan kelambu/net di persemaian dan varietas tahan",
        ],
    },
}

# urutan penting: pola yang lebih spesifik dicek lebih dulu
_PATTERNS = [
    ("yellowleafcurl", "yellow_leaf_curl_virus"),
    ("mosaic", "mosaic_virus"),
    ("spider", "spider_mites"),
    ("septoria", "septoria_leaf_spot"),
    ("bacterial", "bacterial_spot"),
    ("earlyblight", "early_blight"),
    ("lateblight", "late_blight"),
    ("leafmold", "leaf_mold"),
    ("targetspot", "target_spot"),
    ("healthy", "healthy"),
]


def match_info(class_name: str) -> dict:
    key = re.sub(r"[^a-z]", "", class_name.lower())
    for pattern, info_key in _PATTERNS:
        if pattern in key:
            return {"key": info_key, **DISEASES[info_key]}
    return {"key": "unknown", "nama": class_name, "latin": "-", "penyebab": "-",
            "tingkat": "sedang", "gejala": [], "penanganan": []}
