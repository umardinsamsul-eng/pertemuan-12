import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
from tensorflow import keras

st.set_page_config(
    page_title='BatikLens · Klasifikasi Motif Batik',
    page_icon='❖',
    layout='wide',
    initial_sidebar_state='collapsed',
)

# --- Pola SVG Batik Kawung (data URI, jalan offline tanpa file eksternal) ---
SVG_KAWUNG_BG = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='64' height='64' viewBox='0 0 64 64'%3E"
    "%3Cg fill='none' stroke='%239C6B3B' stroke-opacity='0.09' stroke-width='1.1'%3E"
    "%3Cellipse cx='32' cy='16' rx='7' ry='14'/%3E"
    "%3Cellipse cx='32' cy='48' rx='7' ry='14'/%3E"
    "%3Cellipse cx='16' cy='32' rx='14' ry='7'/%3E"
    "%3Cellipse cx='48' cy='32' rx='14' ry='7'/%3E"
    "%3Ccircle cx='32' cy='32' r='3.5' fill='%239C6B3B' fill-opacity='0.08'/%3E"
    "%3C/g%3E%3C/svg%3E"
)

SVG_KAWUNG_GOLD = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='72' height='72' viewBox='0 0 72 72'%3E"
    "%3Cg fill='none' stroke='%23E3BA72' stroke-opacity='0.14' stroke-width='1.2'%3E"
    "%3Cellipse cx='36' cy='18' rx='8' ry='16'/%3E"
    "%3Cellipse cx='36' cy='54' rx='8' ry='16'/%3E"
    "%3Cellipse cx='18' cy='36' rx='16' ry='8'/%3E"
    "%3Cellipse cx='54' cy='36' rx='16' ry='8'/%3E"
    "%3Ccircle cx='36' cy='36' r='3.5' fill='%23E3BA72' fill-opacity='0.18'/%3E"
    "%3C/g%3E%3C/svg%3E"
)

st.markdown(
    f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
.stApp {{
    background-color: #FAF6F0;
    background-image: url("{SVG_KAWUNG_BG}");
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: #241710;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
footer {{ visibility: hidden; }}
.block-container {{
    max-width: 1120px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}}
.hero {{
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 85% 20%, rgba(212, 163, 89, 0.28), transparent 45%),
        url("{SVG_KAWUNG_GOLD}"),
        linear-gradient(135deg, #1B100B 0%, #331D13 55%, #4A2919 100%);
    border-radius: 24px;
    padding: 2.5rem 2.7rem;
    border: 1px solid rgba(212, 163, 89, 0.42);
    box-shadow: 0 22px 48px rgba(27, 16, 11, 0.24);
    margin-bottom: 1.8rem;
    color: #FAF3E8;
}}
.hero-eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.76rem;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: #E3BA72;
    font-weight: 600;
    margin-bottom: 0.7rem;
}}
.hero h1 {{
    font-family: 'Playfair Display', serif;
    font-size: clamp(2.1rem, 4vw, 3.1rem);
    font-weight: 700;
    line-height: 1.12;
    margin: 0 0 0.65rem 0;
    color: #FFF9F0;
}}
.hero h1 span {{
    color: #E3BA72;
    font-style: italic;
    font-weight: 500;
}}
.hero-sub {{
    max-width: 620px;
    font-size: 0.98rem;
    line-height: 1.6;
    color: #E5D4C0;
    margin: 0 0 1.4rem 0;
}}
.stat-strip {{ display: flex; flex-wrap: wrap; gap: 0.65rem; }}
.stat-chip {{
    background: rgba(255, 249, 240, 0.09);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(227, 186, 114, 0.3);
    padding: 0.38rem 0.9rem;
    border-radius: 999px;
    font-size: 0.82rem;
    color: #F7EBDA;
    font-weight: 500;
}}
.stat-chip strong {{ color: #E3BA72; font-weight: 700; }}
.divider-batik {{
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin: 1.6rem 0 1.1rem 0;
    color: #8D5524;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}}
.divider-batik::before, .divider-batik::after {{
    content: "";
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(141, 85, 36, 0.4), transparent);
}}
[data-testid="stFileUploader"] {{
    background: #FFFFFF;
    border: 1.5px dashed #C79A5A;
    border-radius: 18px;
    padding: 1rem 1.25rem;
    box-shadow: 0 6px 22px rgba(45, 26, 17, 0.06);
}}
[data-testid="stFileUploader"]:hover {{
    border-color: #8C4A27;
    box-shadow: 0 10px 28px rgba(45, 26, 17, 0.1);
}}
.motif-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.1rem;
    margin-top: 0.7rem;
}}
@media (max-width: 820px) {{
    .motif-grid {{ grid-template-columns: 1fr; }}
}}
.motif-card {{
    background: #FFFFFF;
    border: 1px solid #E9DEC9;
    border-radius: 20px;
    overflow: hidden;
    box-shadow: 0 8px 24px rgba(36, 23, 16, 0.06);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}}
.motif-card:hover {{
    transform: translateY(-4px);
    box-shadow: 0 14px 32px rgba(36, 23, 16, 0.12);
}}
.motif-art {{
    height: 112px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-bottom: 1px solid rgba(212, 163, 89, 0.25);
}}
.motif-body {{ padding: 1.15rem 1.25rem 1.25rem 1.25rem; }}
.motif-origin {{
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    font-weight: 700;
    color: #9C6B3B;
    margin-bottom: 0.25rem;
}}
.motif-name {{
    font-family: 'Playfair Display', serif;
    font-size: 1.38rem;
    font-weight: 700;
    color: #241710;
    margin: 0 0 0.4rem 0;
}}
.motif-desc {{
    font-size: 0.87rem;
    line-height: 1.55;
    color: #5C473A;
    margin: 0;
}}
.preview-meta {{
    background: #241710;
    color: #F4E6D3;
    padding: 0.55rem 0.9rem;
    border-radius: 10px;
    font-size: 0.8rem;
    text-align: center;
    margin-top: 0.55rem;
    border: 1px solid rgba(227, 186, 114, 0.25);
}}
[data-testid="stImage"] img {{
    border-radius: 18px;
    border: 3px solid #FFFFFF;
    box-shadow: 0 12px 32px rgba(27, 16, 11, 0.18);
}}
.result-panel {{
    background: #FFFFFF;
    border: 1px solid #E5D7C3;
    border-top: 4px solid #C89B3C;
    border-radius: 22px;
    padding: 1.8rem 2rem;
    box-shadow: 0 14px 36px rgba(36, 23, 16, 0.08);
    margin-bottom: 1.1rem;
}}
.result-label {{
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    color: #9C6B3B;
    font-weight: 700;
}}
.result-heading {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin: 0.35rem 0 0.7rem 0;
}}
.result-motif {{
    font-family: 'Playfair Display', serif;
    font-size: 2.55rem;
    font-weight: 700;
    color: #21140E;
    line-height: 1.05;
    margin: 0;
}}
.conf-badge {{
    display: inline-block;
    padding: 0.36rem 0.9rem;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 700;
}}
.conf-high {{ background: #E7F5EC; color: #166534; border: 1px solid #BBF7D0; }}
.conf-mid  {{ background: #FEF6E0; color: #9A5B00; border: 1px solid #FDE68A; }}
.conf-low  {{ background: #FDECEA; color: #9F1D1D; border: 1px solid #FECACA; }}
.result-origin {{
    font-size: 0.84rem;
    font-weight: 600;
    color: #8D5524;
    margin-bottom: 0.65rem;
}}
.result-desc {{
    font-size: 0.95rem;
    line-height: 1.6;
    color: #4E3C31;
    margin: 0 0 1.3rem 0;
    padding-bottom: 1.15rem;
    border-bottom: 1px solid #EFE5D8;
}}
.prob-title {{
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    color: #7A5C46;
    font-weight: 700;
    margin-bottom: 0.85rem;
}}
.prob-item {{ margin-bottom: 0.9rem; }}
.prob-top {{
    display: flex;
    justify-content: space-between;
    font-size: 0.92rem;
    font-weight: 600;
    color: #241710;
    margin-bottom: 0.32rem;
}}
.prob-track {{
    width: 100%;
    height: 12px;
    background: #F2E9DE;
    border-radius: 999px;
    overflow: hidden;
}}
.prob-fill {{ height: 100%; border-radius: 999px; }}
.analysis-note {{
    font-size: 0.8rem;
    color: #7A5C46;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    font-weight: 700;
    margin-bottom: 0.65rem;
}}
.footnote {{
    text-align: center;
    color: #8B7360;
    font-size: 0.8rem;
    margin-top: 2.2rem;
    letter-spacing: 0.04em;
}}
</style>""",
    unsafe_allow_html=True,
)

# --- Data Referensi Motif Batik ---
INFO_MOTIF = {
    'kawung': {
        'asal': 'Yogyakarta & Solo',
        'warna_solid': '#8D5524',
        'warna': 'linear-gradient(90deg, #6E3F1B, #C89B3C)',
        'bg': '#2C1B11',
        'deskripsi': 'Empat bulatan lonjong menyerupai buah aren yang tersusun simetris, melambangkan keseimbangan, kesucian, dan keadilan.',
        'svg': (
            '<svg width="88" height="88" viewBox="0 0 88 88" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<ellipse cx="44" cy="22" rx="11" ry="20" stroke="#E3BA72" stroke-width="2" fill="rgba(227,186,114,0.14)"/>'
            '<ellipse cx="44" cy="66" rx="11" ry="20" stroke="#E3BA72" stroke-width="2" fill="rgba(227,186,114,0.14)"/>'
            '<ellipse cx="22" cy="44" rx="20" ry="11" stroke="#E3BA72" stroke-width="2" fill="rgba(227,186,114,0.14)"/>'
            '<ellipse cx="66" cy="44" rx="20" ry="11" stroke="#E3BA72" stroke-width="2" fill="rgba(227,186,114,0.14)"/>'
            '<circle cx="44" cy="44" r="6" fill="#E3BA72"/></svg>'
        ),
    },
    'megamendung': {
        'asal': 'Cirebon, Jawa Barat',
        'warna_solid': '#1F8A99',
        'warna': 'linear-gradient(90deg, #115E6B, #38BDF8)',
        'bg': '#0E3540',
        'deskripsi': 'Bentuk awan bergaris lengkung berlapis dengan gradasi warna tegas, melambangkan kesabaran, keteduhan, dan kejernihan hati.',
        'svg': (
            '<svg width="118" height="72" viewBox="0 0 118 72" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M12 50 C12 36, 26 28, 36 33 C42 18, 68 14, 78 28 C94 24, 108 35, 106 50 Z" stroke="#7DD3FC" stroke-width="2.2" fill="rgba(125,211,252,0.12)"/>'
            '<path d="M22 50 C22 41, 32 35, 40 39 C45 27, 65 25, 73 35 C85 32, 95 40, 94 50" stroke="#38BDF8" stroke-width="1.8"/>'
            '<path d="M34 50 C34 45, 41 42, 48 44 C52 36, 65 36, 70 43 C77 41, 83 45, 82 50" stroke="#E0F2FE" stroke-width="1.5"/></svg>'
        ),
    },
    'parang': {
        'asal': 'Keraton Jawa',
        'warna_solid': '#3A2E39',
        'warna': 'linear-gradient(90deg, #3A2E39, #A3714C)',
        'bg': '#2A1F29',
        'deskripsi': 'Jajaran garis miring diagonal menyerupai huruf S yang tak terputus, melambangkan keteguhan hati dan semangat pantang menyerah.',
        'svg': (
            '<svg width="110" height="76" viewBox="0 0 110 76" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M10 64 C24 44, 34 32, 48 12" stroke="#E3BA72" stroke-width="3.2" stroke-linecap="round"/>'
            '<path d="M32 64 C46 44, 56 32, 70 12" stroke="#D49A6A" stroke-width="3.2" stroke-linecap="round"/>'
            '<path d="M54 64 C68 44, 78 32, 92 12" stroke="#E3BA72" stroke-width="3.2" stroke-linecap="round"/>'
            '<circle cx="29" cy="38" r="3" fill="#F5DFB0"/>'
            '<circle cx="51" cy="38" r="3" fill="#F5DFB0"/>'
            '<circle cx="73" cy="38" r="3" fill="#F5DFB0"/></svg>'
        ),
    },
}


@st.cache_resource
def muat_model():
    model = keras.models.load_model('model_batik.keras')
    with open('info_model.json') as f:
        info = json.load(f)
    return model, info


model, info = muat_model()
KELAS, IMG_SIZE = info['kelas'], tuple(info['img_size'])

# --- HERO HEADER ---
daftar_kelas_label = ' · '.join(k.capitalize() for k in KELAS)
hero_html = (
    '<div class="hero">'
    '<div class="hero-eyebrow">❖ Warisan Nusantara × Computer Vision</div>'
    '<h1>Batik<span>Lens</span></h1>'
    '<p class="hero-sub">Kenali motif batik tradisional secara instan dari foto kain maupun ilustrasi menggunakan jaringan saraf konvolusional (CNN).</p>'
    '<div class="stat-strip">'
    f'<span class="stat-chip"><strong>{len(KELAS)}</strong> Kelas Motif: {daftar_kelas_label}</span>'
    f'<span class="stat-chip">Akurasi Uji: <strong>{info["akurasi_uji"]:.1%}</strong></span>'
    f'<span class="stat-chip">Input: <strong>{IMG_SIZE[0]}×{IMG_SIZE[1]} px</strong></span>'
    '</div></div>'
)
st.markdown(hero_html, unsafe_allow_html=True)

# --- AREA UPLOAD ---
st.markdown('<div class="divider-batik">❖ Unggah Gambar Batik ❖</div>', unsafe_allow_html=True)
file = st.file_uploader(
    'Pilih atau seret file gambar batik (JPG, JPEG, PNG)',
    type=['jpg', 'jpeg', 'png'],
    label_visibility='collapsed',
)

# --- LANDING SHOWCASE (sebelum upload) ---
if file is None:
    st.markdown('<div class="divider-batik">❖ Koleksi Motif yang Dikenali ❖</div>', unsafe_allow_html=True)
    kartu_html = []
    for k in KELAS:
        meta = INFO_MOTIF.get(k, INFO_MOTIF['kawung'])
        kartu_html.append(
            '<div class="motif-card">'
            f'<div class="motif-art" style="background: {meta["bg"]};">{meta["svg"]}</div>'
            '<div class="motif-body">'
            f'<div class="motif-origin">{meta["asal"]}</div>'
            f'<div class="motif-name">{k.capitalize()}</div>'
            f'<p class="motif-desc">{meta["deskripsi"]}</p>'
            '</div></div>'
        )
    st.markdown(f'<div class="motif-grid">{"".join(kartu_html)}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="footnote">❖ Tip: gunakan foto motif yang terang, fokus, dan tidak terlalu jauh agar prediksi lebih akurat ❖</div>',
        unsafe_allow_html=True,
    )
    st.stop()

# --- PROSES PREDIKSI ---
gambar = Image.open(file).convert('RGB')
input_model = np.expand_dims(np.array(gambar.resize(IMG_SIZE), dtype='float32'), 0)

with st.spinner('Menganalisis pola motif batik...'):
    peluang = model.predict(input_model, verbose=0)[0]

hasil = (
    pd.DataFrame({'Kelas': KELAS, 'Peluang': peluang})
    .sort_values('Peluang', ascending=False)
    .reset_index(drop=True)
)
kelas_pred = hasil.iloc[0]['Kelas']
yakin = float(hasil.iloc[0]['Peluang'])
meta_pred = INFO_MOTIF.get(kelas_pred, INFO_MOTIF['kawung'])

if yakin >= 0.75:
    badge_cls, badge_txt = 'conf-high', f'Keyakinan Tinggi · {yakin:.1%}'
elif yakin >= 0.60:
    badge_cls, badge_txt = 'conf-mid', f'Keyakinan Sedang · {yakin:.1%}'
else:
    badge_cls, badge_txt = 'conf-low', f'Keyakinan Rendah · {yakin:.1%}'

# --- TAMPILAN HASIL UTAMA ---
st.markdown('<div class="divider-batik">❖ Hasil Identifikasi ❖</div>', unsafe_allow_html=True)
kiri, kanan = st.columns([0.95, 1.2], gap='large')

with kiri:
    st.image(gambar, use_container_width=True)
    st.markdown(
        f'<div class="preview-meta">Resolusi asli <strong>{gambar.size[0]}×{gambar.size[1]} px</strong> · Diproses di <strong>{IMG_SIZE[0]}×{IMG_SIZE[1]} px</strong></div>',
        unsafe_allow_html=True,
    )

with kanan:
    bar_html = []
    for _, row in hasil.iterrows():
        nama = row['Kelas']
        nilai = float(row['Peluang'])
        grad = INFO_MOTIF.get(nama, INFO_MOTIF['kawung'])['warna']
        bar_html.append(
            '<div class="prob-item">'
            f'<div class="prob-top"><span>{nama.capitalize()}</span><span>{nilai:.2%}</span></div>'
            f'<div class="prob-track"><div class="prob-fill" style="width: {nilai * 100:.2f}%; background: {grad};"></div></div>'
            '</div>'
        )

    panel_html = (
        '<div class="result-panel">'
        '<div class="result-label">Prediksi Motif Utama</div>'
        '<div class="result-heading">'
        f'<div class="result-motif">{kelas_pred.capitalize()}</div>'
        f'<span class="conf-badge {badge_cls}">{badge_txt}</span>'
        '</div>'
        f'<div class="result-origin">Asal motif: {meta_pred["asal"]}</div>'
        f'<p class="result-desc">{meta_pred["deskripsi"]}</p>'
        '<div class="prob-title">Distribusi Peluang Kelas</div>'
        f'{"".join(bar_html)}'
        '</div>'
    )
    st.markdown(panel_html, unsafe_allow_html=True)

    if yakin < 0.60:
        st.warning('Keyakinan model masih rendah. Coba gambar motif lain yang lebih dekat, terang, atau tambahkan variasi data latih.')

# --- ANALISIS PROBABILITAS (Grafik Batang + Tabel) ---
st.markdown('<div class="divider-batik">❖ Analisis Peluang Setiap Kelas ❖</div>', unsafe_allow_html=True)

kol_grafik, kol_tabel = st.columns([1.25, 1], gap='large')

with kol_grafik:
    st.markdown('<div class="analysis-note">Visualisasi Perbandingan Peluang</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FAF6F0')

    label_x = [k.capitalize() for k in hasil['Kelas']]
    nilai_y = [float(p) * 100 for p in hasil['Peluang']]
    warna_bar = [INFO_MOTIF.get(k, INFO_MOTIF['kawung'])['warna_solid'] for k in hasil['Kelas']]

    batang = ax.bar(label_x, nilai_y, color=warna_bar, width=0.56, zorder=3, edgecolor='#FFFFFF', linewidth=1.2)
    ax.bar_label(batang, fmt='%.2f%%', padding=6, fontsize=10, fontweight='bold', color='#241710')
    ax.set_ylim(0, 112)
    ax.set_ylabel('Peluang (%)', fontsize=10, color='#5C473A', fontweight='bold')
    ax.tick_params(axis='x', labelsize=10.5, colors='#241710')
    ax.tick_params(axis='y', labelsize=9, colors='#5C473A')
    ax.grid(axis='y', linestyle='--', alpha=0.45, color='#C79A5A', zorder=0)
    for sisi in ['top', 'right']:
        ax.spines[sisi].set_visible(False)
    for sisi in ['left', 'bottom']:
        ax.spines[sisi].set_color('#D8C7B2')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with kol_tabel:
    st.markdown('<div class="analysis-note">Tabel Detail Probabilitas</div>', unsafe_allow_html=True)
    tabel_tampil = hasil.copy()
    tabel_tampil['Kelas'] = tabel_tampil['Kelas'].str.capitalize()
    st.dataframe(
        tabel_tampil.style.format({'Peluang': '{:.2%}'}),
        hide_index=True,
        use_container_width=True,
    )

    if len(hasil) >= 2:
        selisih = (float(hasil.iloc[0]['Peluang']) - float(hasil.iloc[1]['Peluang'])) * 100
        status_singkat = (
            f"Prediksi teratas (**{hasil.iloc[0]['Kelas'].capitalize()}**) unggul **{selisih:.2f}%** "
            f"dari peringkat kedua (**{hasil.iloc[1]['Kelas'].capitalize()}**)."
        )
        st.caption(status_singkat)

st.markdown(
    '<div class="footnote">❖ BatikLens · Model CNN TensorFlow/Keras · Nuansa Kawung & Sogan Nusantara ❖</div>',
    unsafe_allow_html=True,
)
