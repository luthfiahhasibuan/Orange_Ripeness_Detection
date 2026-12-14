
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"

KATEGORI = ["Mentah", "Sedang", "Matang"]

st.set_page_config(
    page_title="Citrus AI | Orange Detector",
    page_icon="🍊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CSS

def load_css():
    css_path = Path(__file__).parent / "style.css"

    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )


load_css()


# MODEL

@st.cache_resource(show_spinner="Memuat model AI...")
def muat_model():
    return YOLO(str(MODEL_PATH))


def ke_kategori(nama_kelas):
    nama = nama_kelas.lower().replace("_", " ").replace("-", " ")

    if any(k in nama for k in ("sedang", "setengah", "half", "semi")):
        return "Sedang"

    if any(k in nama for k in ("mentah", "belum", "unripe", "raw")):
        return "Mentah"

    if any(k in nama for k in ("matang", "ripe")):
        return "Matang"

    return None


# SIDEBAR

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-icon">🍊</div>
            <div>
                <h2>Citrus AI</h2>
                <p>Orange Detection System</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### ⚙️ Pengaturan Deteksi")

    conf = st.slider(
        "Batas Confidence",
        0.05, 0.95, 0.50, 0.05,
        help="Deteksi dengan confidence di bawah nilai ini tidak ditampilkan."
    )

    st.markdown(
        """
        <div class="sidebar-info">
            <p class="info-title">Panduan Kematangan</p>
            <div class="guide-item">
                <span class="guide-dot green"></span>
                <span>Mentah</span>
                <small>Hijau</small>
            </div>
            <div class="guide-item">
                <span class="guide-dot yellow"></span>
                <span>Sedang</span>
                <small>Hijau + Oranye</small>
            </div>
            <div class="guide-item">
                <span class="guide-dot orange"></span>
                <span>Matang</span>
                <small>Oranye</small>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        """
        <div class="sidebar-footer">
            <p>POWERED BY</p>
            <strong>YOLO Object Detection</strong>
            <small>AI-based Orange Ripeness Classification</small>
        </div>
        """,
        unsafe_allow_html=True
    )

# HEADER

st.markdown(
    """
    <div class="hero">
        <div class="hero-content">
            <div class="eyebrow">✦ AI-POWERED IMAGE ANALYSIS</div>
            <h1>Orange Ripeness<br><span>Detection System</span></h1>
            <p>
                Sistem deteksi otomatis untuk mengidentifikasi tingkat
                kematangan jeruk menggunakan teknologi Artificial Intelligence.
            </p>
            <div class="hero-tags">
                <span>● Mentah</span>
                <span>● Sedang</span>
                <span>● Matang</span>
            </div>
        </div>
        <div class="hero-fruit">🍊</div>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("<div class='section-heading'>01 / INPUT GAMBAR</div>", unsafe_allow_html=True)

st.markdown(
    "<p class='section-description'>Pilih sumber gambar yang ingin dianalisis oleh sistem.</p>",
    unsafe_allow_html=True
)

# INPUT GAMBAR

tab_upload, tab_kamera = st.tabs(
    ["📁  Upload Gambar", "📷  Ambil Foto"]
)

with tab_upload:
    file_upload = st.file_uploader(
        "Unggah gambar jeruk",
        type=["jpg", "jpeg", "png", "webp"],
        help="Format yang didukung: JPG, JPEG, PNG, dan WEBP."
    )

    if file_upload is None:
        st.markdown(
            """
            <div class="upload-hint">
                <div class="upload-icon">↑</div>
                <strong>Upload gambar jeruk</strong>
                <p>Pilih gambar dari perangkat untuk memulai deteksi.</p>
                <small>JPG · JPEG · PNG · WEBP</small>
            </div>
            """,
            unsafe_allow_html=True
        )

with tab_kamera:
    aktif = st.toggle("Aktifkan kamera")
    foto = st.camera_input("Arahkan kamera ke objek jeruk") if aktif else None


# PEMROSESAN GAMBAR

sumber = foto or file_upload

if sumber is None:
    st.markdown(
        """
        <div class="empty-state">
            <div>🍊</div>
            <h3>Menunggu gambar</h3>
            <p>Silakan upload gambar atau ambil foto menggunakan kamera.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.stop()


try:
    gambar = ImageOps.exif_transpose(
        Image.open(sumber)
    ).convert("RGB")

except Exception:
    st.error("Gambar tidak dapat dibaca. Silakan gunakan file lain.")
    st.stop()


if not MODEL_PATH.exists():
    st.error(
        "File model best.pt tidak ditemukan. "
        "Letakkan file tersebut di folder yang sama dengan app.py."
    )
    st.stop()


model = muat_model()


# DETEKSI

st.markdown("<div class='section-heading'>02 / ANALISIS AI</div>", unsafe_allow_html=True)

with st.spinner("AI sedang menganalisis gambar jeruk..."):
    hasil = model.predict(
        gambar,
        conf=conf,
        verbose=False
    )[0]


gambar_hasil = Image.fromarray(
    hasil.plot()[..., ::-1]
)


# PERHITUNGAN

jumlah = dict.fromkeys(KATEGORI, 0)
rincian = []

for nomor, box in enumerate(hasil.boxes, start=1):
    nama = hasil.names[int(box.cls)]
    kategori = ke_kategori(nama)

    if kategori:
        jumlah[kategori] += 1

    rincian.append({
        "No": nomor,
        "Kategori": kategori or nama,
        "Confidence": f"{float(box.conf):.1%}"
    })


total = len(rincian)


# HASIL DETEKSI

st.markdown("<div class='section-heading'>03 / HASIL DETEKSI</div>", unsafe_allow_html=True)

st.markdown(
    "<p class='section-description'>Berikut hasil identifikasi objek berdasarkan gambar yang diberikan.</p>",
    unsafe_allow_html=True
)

col_gambar, col_ringkasan = st.columns([1.35, 1], gap="large")


with col_gambar:
    st.markdown(
        """
        <div class="result-title">
            <span>🖼️</span> Visualisasi Deteksi
        </div>
        """,
        unsafe_allow_html=True
    )

    st.image(
        gambar_hasil,
        width="stretch"
    )


with col_ringkasan:
    st.markdown(
        """
        <div class="result-title">
            <span>📊</span> Ringkasan Deteksi
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="total-card">
            <p>TOTAL OBJEK TERDETEKSI</p>
            <h1>{total}</h1>
            <small>Objek jeruk berhasil diidentifikasi</small>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="category-card raw-card">
            <div>
                <span class="category-icon">🟢</span>
                <strong>Jeruk Mentah</strong>
            </div>
            <h2>{jumlah["Mentah"]}</h2>
        </div>

        <div class="category-card medium-card">
            <div>
                <span class="category-icon">🟡</span>
                <strong>Jeruk Sedang</strong>
            </div>
            <h2>{jumlah["Sedang"]}</h2>
        </div>

        <div class="category-card ripe-card">
            <div>
                <span class="category-icon">🟠</span>
                <strong>Jeruk Matang</strong>
            </div>
            <h2>{jumlah["Matang"]}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )


# TABEL RINCIAN

st.markdown("<div class='section-heading'>04 / RINCIAN OBJEK</div>", unsafe_allow_html=True)

if rincian:

    st.markdown(
        "<p class='section-description'>Informasi setiap objek jeruk yang berhasil dideteksi.</p>",
        unsafe_allow_html=True
    )

    st.dataframe(
        rincian,
        hide_index=True,
        width="stretch",
        column_config={
            "No": st.column_config.NumberColumn("No.", width="small"),
            "Kategori": st.column_config.TextColumn("Kategori"),
            "Confidence": st.column_config.TextColumn("Confidence")
        }
    )

    buffer = BytesIO()
    gambar_hasil.save(buffer, format="PNG")

    st.download_button(
        label="⬇️  Unduh Hasil Deteksi",
        data=buffer.getvalue(),
        file_name="hasil_deteksi.png",
        mime="image/png",
        width="stretch"
    )

else:
    st.warning(
        "Tidak ada jeruk terdeteksi. "
        "Coba turunkan batas confidence atau gunakan foto yang lebih terang."
    )

# Validais kelas model 

tak_dikenal = [
    n for n in model.names.values()
    if ke_kategori(n) is None
]

if tak_dikenal:
    st.warning(
        f"Nama kelas model belum dikenali: {', '.join(tak_dikenal)}. "
        "Silakan sesuaikan fungsi ke_kategori()."
    )

st.markdown(
    """
    <div class="app-footer">
        <div>🍊 <strong>Citrus AI</strong></div>
        <p>Orange Ripeness Detection System · Powered by YOLO</p>
    </div>
    """,
    unsafe_allow_html=True
)
