import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sqlite3
import plotly.graph_objects as go
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Sistem Prediksi Produksi Buah Kelapa",
    page_icon="🥥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .stApp { background-color: #FFFFFF; }
    section[data-testid="stSidebar"] {
        background-color: #F4F6F9;
        border-right: 1px solid #E5E7EB;
    }
    .input-label {
        font-size: 14px;
        font-weight: 600;
        color: #1F2937;
        margin-bottom: 4px;
        margin-top: 8px;
    }
    .unit-text {
        font-size: 14px;
        color: #4B5563;
        padding-top: 8px;
        font-weight: 500;
    }
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }
    .metric-label {
        font-size: 13px;
        color: #6B7280;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 30px;
        font-weight: 700;
        color: #111827;
        margin-bottom: 10px;
        line-height: 1.1;
    }
    .pill-green {
        display: inline-block;
        background-color: #ECFDF5;
        color: #059669;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
    }
    .pill-amber {
        display: inline-block;
        background-color: #FFFBEB;
        color: #D97706;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
    }
    .pill-gray {
        display: inline-block;
        background-color: #F3F4F6;
        color: #4B5563;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 600;
    }
    .formula-box {
        background-color: #EFF6FF;
        border: 1px solid #DBEAFE;
        border-radius: 10px;
        padding: 12px 14px;
        margin-top: 16px;
    }
    .formula-title {
        font-size: 13px;
        font-weight: 600;
        color: #1D4ED8;
        margin-bottom: 8px;
    }
    .formula-code {
        background-color: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 6px;
        padding: 8px 10px;
        font-family: monospace;
        font-size: 12px;
        color: #1E3A8A;
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)

# --- DATABASE SQLITE ---
DB_FILE = "riwayat_kelapa.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS riwayat (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            waktu TEXT,
            curah_hujan REAL,
            suhu REAL,
            hasil_prediksi REAL
        )
    """)
    conn.commit()
    conn.close()

def tambah_riwayat(curah_hujan, suhu, hasil):
    conn = sqlite3.connect(DB_FILE)
    waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "INSERT INTO riwayat (waktu, curah_hujan, suhu, hasil_prediksi) VALUES (?, ?, ?, ?)",
        (waktu, curah_hujan, suhu, hasil)
    )
    conn.commit()
    conn.close()

def ambil_riwayat():
    conn = sqlite3.connect(DB_FILE)
    df_r = pd.read_sql_query("SELECT * FROM riwayat ORDER BY id DESC", conn)
    conn.close()
    return df_r

def hapus_satu_riwayat(id_row):
    conn = sqlite3.connect(DB_FILE)
    conn.execute("DELETE FROM riwayat WHERE id = ?", (id_row,))
    conn.commit()
    conn.close()

def hapus_semua_riwayat():
    conn = sqlite3.connect(DB_FILE)
    conn.execute("DELETE FROM riwayat")
    conn.commit()
    conn.close()

init_db()

# --- LOAD MODEL & DATASET ---
@st.cache_resource
def load_model():
    return joblib.load("model_kelapa.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("data_coconut_clean_2var.csv")

model = load_model()
df = load_data()

# Evaluasi model pada data uji (20%)
X = df[["Rainfall", "Temperature"]]
y = df["yeilds"]
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_pred_test = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
r2 = r2_score(y_test, y_pred_test)

b0 = model.intercept_
b1, b2 = model.coef_[0], model.coef_[1]

# --- SINKRONISASI INPUT ANGKA & SLIDER ---
if "rain_num" not in st.session_state:
    st.session_state.rain_num = 2650
if "rain_slider" not in st.session_state:
    st.session_state.rain_slider = 2650
if "temp_num" not in st.session_state:
    st.session_state.temp_num = 32.2
if "temp_slider" not in st.session_state:
    st.session_state.temp_slider = 32.2

def sync_rain_from_num():
    st.session_state.rain_slider = st.session_state.rain_num

def sync_rain_from_slider():
    st.session_state.rain_num = st.session_state.rain_slider

def sync_temp_from_num():
    st.session_state.temp_slider = st.session_state.temp_num

def sync_temp_from_slider():
    st.session_state.temp_num = st.session_state.temp_slider

# --- SIDEBAR INPUT ---
with st.sidebar:
    st.markdown("### ⚙️ Parameter Input")
    st.caption("Masukkan nilai kondisi iklim untuk memprediksi estimasi produksi buah kelapa.")

    # Input 1: Curah Hujan (Kotak Angka + Satuan + Slider)
    st.markdown('<div class="input-label">Curah Hujan / Rainfall (mm)</div>', unsafe_allow_html=True)
    r_col1, r_col2 = st.columns([4, 1])
    with r_col1:
        st.number_input(
            "Curah Hujan",
            min_value=100,
            max_value=5000,
            step=10,
            key="rain_num",
            on_change=sync_rain_from_num,
            label_visibility="collapsed"
        )
    with r_col2:
        st.markdown('<div class="unit-text">mm</div>', unsafe_allow_html=True)

    st.slider(
        "Slider Curah Hujan",
        min_value=100,
        max_value=5000,
        step=10,
        key="rain_slider",
        on_change=sync_rain_from_slider,
        label_visibility="collapsed"
    )

    # Input 2: Suhu Rata-rata (Kotak Angka + Satuan + Slider)
    st.markdown('<div class="input-label">Suhu Rata-rata / Temperature (°C)</div>', unsafe_allow_html=True)
    t_col1, t_col2 = st.columns([4, 1])
    with t_col1:
        st.number_input(
            "Suhu Rata-rata",
            min_value=15.0,
            max_value=45.0,
            step=0.1,
            format="%.1f",
            key="temp_num",
            on_change=sync_temp_from_num,
            label_visibility="collapsed"
        )
    with t_col2:
        st.markdown('<div class="unit-text">°C</div>', unsafe_allow_html=True)

    st.slider(
        "Slider Suhu",
        min_value=15.0,
        max_value=45.0,
        step=0.1,
        key="temp_slider",
        on_change=sync_temp_from_slider,
        label_visibility="collapsed"
    )

    curah_hujan = st.session_state.rain_num
    suhu = st.session_state.temp_num

    input_df = pd.DataFrame({"Rainfall": [curah_hujan], "Temperature": [suhu]})
    hasil_prediksi = max(0.0, float(model.predict(input_df)[0]))

    st.write("")
    if st.button("📊 Prediksi & Simpan", type="primary", use_container_width=True):
        tambah_riwayat(curah_hujan, suhu, hasil_prediksi)
        st.success("Berhasil disimpan ke riwayat!")

    st.markdown(f"""
    <div class="formula-box">
        <div class="formula-title">ℹ️ Persamaan Regresi</div>
        <div class="formula-code">
            Yield = {b0:.4f} {b1:+.4f} * Rainfall {b2:+.4f} * Temperature
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size: 12px; color: #4B5563; line-height: 1.6;">
        <div style="font-weight: 600; color: #111827; margin-bottom: 4px;">👤 Identitas Proyek</div>
        <div><b>Nama:</b> Mhd. Aidil Ikhsan</div>
        <div><b>NIM:</b> 230170126</div>
        <div><b>Mata Kuliah:</b> Rekayasa Perangkat Lunak</div>
        <div><b>Prodi:</b> Teknik Informatika - Unimal</div>
    </div>
    """, unsafe_allow_html=True)


# --- HEADER (TANPA TOP BAR MODEL AKTIF) ---
st.markdown("## 🥥 Sistem Prediksi Produksi Buah Kelapa")
st.caption("Berdasarkan Curah Hujan & Suhu Rata-rata")

# --- 3 KARTU METRIK ---
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Estimasi Produksi (Yield)</div>
        <div class="metric-value">{hasil_prediksi:,.2f}</div>
        <span class="pill-green">{curah_hujan} mm · {suhu:.1f} °C</span>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">R² Score (Data Uji)</div>
        <div class="metric-value">{r2:.4f}</div>
        <span class="pill-amber">Mendekati 0</span>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">RMSE (Root Mean Squared Error)</div>
        <div class="metric-value">{rmse:,.2f}</div>
        <span class="pill-gray">MAE: {mae:,.2f}</span>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# --- TABS ---
df_riwayat = ambil_riwayat()
tab1, tab2, tab3 = st.tabs([
    "📈 Grafik Prediksi",
    f"📂 Riwayat Prediksi ({len(df_riwayat)})",
    "📊 Evaluasi Model"
])

with tab1:
    st.markdown("#### Sebaran Data Sampel Kelapa & Titik Prediksi")

    # Pilihan sumbu X (Curah Hujan atau Suhu)
    pilih_sumbu = st.radio(
        "Pilih Variabel Sumbu X:",
        ["Curah Hujan (mm)", "Suhu Rata-rata (°C)"],
        horizontal=True
    )

    df_plot = df[df["yeilds"] <= 105000]
    if len(df_plot) > 80:
        df_plot = df_plot.sample(80, random_state=42)

    if pilih_sumbu == "Curah Hujan (mm)":
        st.caption("Perbandingan Curah Hujan (mm) terhadap Produksi (Yield). Titik merah menunjukkan hasil prediksi dari input saat ini.")
        x_data = df_plot["Rainfall"]
        x_line = np.linspace(100, 4000, 50)
        y_line = b0 + b1 * x_line + b2 * suhu
        x_pred = curah_hujan
        x_title = "Curah Hujan / Rainfall (mm)"
        line_name = "Garis Regresi (Suhu Saat Ini)"
        hover_sample = "Curah Hujan: %{x:.1f} mm<br>Produksi: %{y:,.0f}<extra></extra>"
        hover_pred = "<b>Prediksi Saat Ini</b><br>Curah Hujan: %{x} mm<br>Estimasi: %{y:,.2f}<extra></extra>"
    else:
        st.caption("Perbandingan Suhu Rata-rata (°C) terhadap Produksi (Yield). Titik merah menunjukkan hasil prediksi dari input saat ini.")
        x_data = df_plot["Temperature"]
        x_line = np.linspace(15, 45, 50)
        y_line = b0 + b1 * curah_hujan + b2 * x_line
        x_pred = suhu
        x_title = "Suhu Rata-rata / Temperature (°C)"
        line_name = "Garis Regresi (Curah Hujan Saat Ini)"
        hover_sample = "Suhu: %{x:.1f} °C<br>Produksi: %{y:,.0f}<extra></extra>"
        hover_pred = "<b>Prediksi Saat Ini</b><br>Suhu: %{x:.1f} °C<br>Estimasi: %{y:,.2f}<extra></extra>"

    fig = go.Figure()

    # 1. Titik sampel biru
    fig.add_trace(go.Scatter(
        x=x_data,
        y=df_plot["yeilds"],
        mode="markers",
        name="Data Sampel Kelapa",
        marker=dict(
            size=9,
            color="rgba(59, 130, 246, 0.55)",
            line=dict(color="#2563EB", width=1.2)
        ),
        hovertemplate=hover_sample
    ))

    # 2. Garis regresi putus-putus
    fig.add_trace(go.Scatter(
        x=x_line,
        y=y_line,
        mode="lines",
        name=line_name,
        line=dict(color="rgba(239, 68, 68, 0.65)", width=2, dash="dash"),
        hoverinfo="skip"
    ))

    # 3. Titik prediksi saat ini (merah besar)
    fig.add_trace(go.Scatter(
        x=[x_pred],
        y=[hasil_prediksi],
        mode="markers",
        name="Prediksi Input Saat Ini",
        marker=dict(
            size=15,
            color="#EF4444",
            line=dict(color="#FFFFFF", width=2)
        ),
        hovertemplate=hover_pred
    ))

    fig.update_layout(
        height=460,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=20, r=20, t=50, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5
        ),
        xaxis=dict(
            title=x_title,
            showgrid=True,
            gridcolor="#F3F4F6",
            zeroline=False
        ),
        yaxis=dict(
            title="Produksi Buah Kelapa (Yield)",
            range=[0, 105000],
            showgrid=True,
            gridcolor="#F3F4F6",
            zeroline=False
        )
    )

    st.plotly_chart(fig, use_container_width=True)


with tab2:
    st.markdown("#### Data Riwayat Prediksi")
    if df_riwayat.empty:
        st.info("Belum ada riwayat tersimpan. Klik tombol **Prediksi & Simpan** di sidebar.")
    else:
        st.dataframe(df_riwayat, use_container_width=True, hide_index=True)

        col_a, col_b, col_c = st.columns([2, 1, 1])
        with col_a:
            id_hapus = st.selectbox("Pilih ID untuk dihapus:", df_riwayat["id"].tolist())
        with col_b:
            st.write("")
            st.write("")
            if st.button("Hapus ID Terpilih", use_container_width=True):
                hapus_satu_riwayat(id_hapus)
                st.rerun()
        with col_c:
            st.write("")
            st.write("")
            if st.button("Hapus Semua", use_container_width=True):
                hapus_semua_riwayat()
                st.rerun()

        st.download_button(
            label="⬇️ Unduh Riwayat (.csv)",
            data=df_riwayat.to_csv(index=False).encode("utf-8"),
            file_name="riwayat_prediksi_kelapa.csv",
            mime="text/csv"
        )

with tab3:
    total_data = len(df)
    n_test = len(X_test)
    n_train = total_data - n_test

    # Format angka ribuan dengan titik
    total_str = f"{total_data:,}".replace(",", ".")
    train_str = f"{n_train:,}".replace(",", ".")
    test_str = f"{n_test:,}".replace(",", ".")

    st.markdown("""
    <style>
        .eval-card {
            background-color: #F4F6F9;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 16px;
        }
        .eval-card-label {
            font-size: 13px;
            color: #4B5563;
            margin-bottom: 6px;
        }
        .eval-card-value {
            font-size: 24px;
            font-weight: 700;
            color: #111827;
        }
        .eval-table-box {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            overflow: hidden;
            margin-bottom: 20px;
        }
        .eval-table-header {
            background-color: #F8FAFC;
            padding: 14px 20px;
            font-size: 15px;
            font-weight: 600;
            color: #111827;
            border-bottom: 1px solid #E5E7EB;
        }
        .eval-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        }
        .eval-table th {
            text-align: left;
            padding: 12px 20px;
            font-weight: 600;
            color: #4B5563;
            border-bottom: 1px solid #E5E7EB;
            background-color: #FFFFFF;
        }
        .eval-table th.num, .eval-table td.num {
            text-align: right;
        }
        .eval-table td {
            padding: 14px 20px;
            border-bottom: 1px solid #F3F4F6;
            color: #111827;
        }
        .eval-table tr:last-child td {
            border-bottom: none;
        }
        .eval-table td.param {
            font-weight: 600;
            color: #1F2937;
        }
        .eval-table td.num {
            font-family: monospace;
            font-size: 14px;
            color: #111827;
        }
        .eval-table td.desc {
            color: #4B5563;
        }
        .eval-note {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-radius: 10px;
            padding: 16px 20px;
            color: #92400E;
            font-size: 13.5px;
            line-height: 1.6;
        }
    </style>
    """, unsafe_allow_html=True)

    # 3 Kartu sejajar ke samping (tanpa kalimat kecil baris ke-3)
    e1, e2, e3 = st.columns(3)
    with e1:
        st.markdown(f"""
        <div class="eval-card">
            <div class="eval-card-label">Total Dataset Bersih</div>
            <div class="eval-card-value">{total_str} Baris</div>
        </div>
        """, unsafe_allow_html=True)
    with e2:
        st.markdown(f"""
        <div class="eval-card">
            <div class="eval-card-label">Data Latih (Training)</div>
            <div class="eval-card-value">80% ({train_str} Baris)</div>
        </div>
        """, unsafe_allow_html=True)
    with e3:
        st.markdown(f"""
        <div class="eval-card">
            <div class="eval-card-label">Data Uji (Testing)</div>
            <div class="eval-card-value">20% ({test_str} Baris)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="eval-table-box">
        <div class="eval-table-header">Parameter &amp; Metrik Evaluasi Multiple Linear Regression</div>
        <table class="eval-table">
            <thead>
                <tr>
                    <th>Parameter / Metrik</th>
                    <th class="num">Nilai</th>
                    <th>Keterangan</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td class="param">Intercept (&beta;&#8320;)</td>
                    <td class="num">{b0:.4f}</td>
                    <td class="desc">Nilai dasar produksi saat X&#8321; = 0 dan X&#8322; = 0</td>
                </tr>
                <tr>
                    <td class="param">Koefisien Rainfall (&beta;&#8321;)</td>
                    <td class="num">{b1:.4f}</td>
                    <td class="desc">Perubahan produksi per kenaikan 1 mm curah hujan</td>
                </tr>
                <tr>
                    <td class="param">Koefisien Temperature (&beta;&#8322;)</td>
                    <td class="num">{b2:.4f}</td>
                    <td class="desc">Perubahan produksi per kenaikan 1 &deg;C suhu</td>
                </tr>
                <tr>
                    <td class="param">MAE (Mean Absolute Error)</td>
                    <td class="num">{mae:.2f}</td>
                    <td class="desc">Rata-rata selisih absolut prediksi pada data uji</td>
                </tr>
                <tr>
                    <td class="param">RMSE (Root Mean Squared Error)</td>
                    <td class="num">{rmse:.2f}</td>
                    <td class="desc">Akar rata-rata kuadrat error pada data uji</td>
                </tr>
                <tr>
                    <td class="param">R&sup2; Score (Koefisien Determinasi)</td>
                    <td class="num">{r2:.4f}</td>
                    <td class="desc">Variasi produksi yang dijelaskan 2 variabel iklim</td>
                </tr>
            </tbody>
        </table>
    </div>

    <div class="eval-note">
        <b>Catatan Analisis:</b> Nilai R&sup2; pada data uji mendekati 0 karena pemodelan sengaja dibatasi hanya pada 2 variabel iklim
        (Curah Hujan dan Suhu Rata-rata) tanpa menyertakan variabel lain. Pada dataset publik yang digunakan, variasi hasil panen (yield) sangat ekstrem akibat perbedaan skala kebun, 
        sehingga hubungan linear murni dari 2 variabel iklim saja tidak cukup kuat untuk menjelaskan seluruh variasi produksi.
    </div>
    """.replace(",", "."), unsafe_allow_html=True)
