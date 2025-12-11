import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Konfigurasi halaman
st.set_page_config(
    page_title="Simulasi Pertumbuhan Netflix",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk tampilan lebih menarik
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #e50914 0%, #b81d24 100%);
        padding: 20px;
        border-radius: 15px;
        margin-bottom: 25px;
        box-shadow: 0 8px 32px rgba(229, 9, 20, 0.3);
    }
    
    .main-header h1 {
        color: white;
        text-align: center;
        font-size: 2.5rem;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        color: #f5f5f5;
        text-align: center;
        font-size: 1.1rem;
        margin-top: 10px;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(145deg, #1e3a5f 0%, #0d2137 100%);
        padding: 20px;
        border-radius: 15px;
        border-left: 4px solid #e50914;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        margin: 10px 0;
    }
    
    .metric-card h3 {
        color: #a0a0a0;
        font-size: 0.9rem;
        margin-bottom: 5px;
    }
    
    .metric-card h2 {
        color: #ffffff;
        font-size: 1.8rem;
        margin: 0;
    }
    
    /* Info box */
    .info-box {
        background: linear-gradient(145deg, #2d4a6f 0%, #1a3a5c 100%);
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #3d5a80;
        margin: 15px 0;
    }
    
    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, #e50914 0%, transparent 100%);
        padding: 10px 20px;
        border-radius: 8px;
        margin: 20px 0 15px 0;
    }
    
    .section-header h2 {
        color: white;
        margin: 0;
        font-size: 1.3rem;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f3460 100%);
    }
    
    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom divider */
    .custom-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent 0%, #e50914 50%, transparent 100%);
        margin: 25px 0;
    }
    
    /* Parameter display */
    .param-display {
        background: rgba(229, 9, 20, 0.1);
        border: 1px solid #e50914;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Header utama
st.markdown("""
<div class="main-header">
    <h1>🎬 Netflix Subscriber Growth Simulation</h1>
    <p>Analisis Pertumbuhan Subscriber Menggunakan Metode Euler & Model Logistik</p>
</div>
""", unsafe_allow_html=True)

# Fungsi model logistik
def logistic_growth(y, r, K):
    """
    Fungsi model pertumbuhan logistik.
    dy/dt = r * y * (1 - y/K)
    """
    return r * y * (1 - y / K)

# Fungsi Metode Euler
def euler_method(t0, y0, h, duration, r, K):
    """
    Implementasi Metode Euler untuk menyelesaikan ODE.
    y_{n+1} = y_n + h * f(t_n, y_n)
    """
    n_steps = int(duration / h)
    t_values = np.zeros(n_steps + 1)
    y_values = np.zeros(n_steps + 1)
    
    t_values[0] = t0
    y_values[0] = y0
    
    for n in range(n_steps):
        f_n = logistic_growth(y_values[n], r, K)
        y_values[n + 1] = y_values[n] + h * f_n
        t_values[n + 1] = t_values[n] + h
    
    return t_values, y_values

# Fungsi MSE
def calculate_mse(actual, predicted):
    """Menghitung Mean Squared Error"""
    return np.mean((actual - predicted) ** 2)

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("Netflix-Subscriptions.csv")
    df["Time Period"] = pd.to_datetime(df["Time Period"], format="%d/%m/%Y")
    df["Time_Numeric"] = np.arange(len(df))
    return df

try:
    df = load_data()
    y0 = df["Subscribers"].iloc[0]
    
    # Sidebar untuk input parameter
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h1 style="color: #e50914; font-size: 2rem;">🎬 NETFLIX</h1>
        <p style="color: #808080; font-size: 0.9rem;">Simulation Parameters</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.sidebar.markdown("---")
    
    st.sidebar.markdown("### 📊 Model Logistik")
    
    r = st.sidebar.slider(
        "🔄 Laju Pertumbuhan (r)",
        min_value=0.01,
        max_value=0.50,
        value=0.20,
        step=0.01,
        help="Laju pertumbuhan intrinsik populasi"
    )
    
    K = st.sidebar.slider(
        "📈 Kapasitas Maksimum (K) Juta",
        min_value=250,
        max_value=500,
        value=350,
        step=10,
        help="Carrying capacity (batas maksimum subscriber)"
    ) * 1e6
    
    st.sidebar.markdown("### ⚙️ Metode Euler")
    
    h = st.sidebar.slider(
        "📐 Step Size (h)",
        min_value=0.1,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Ukuran langkah untuk metode Euler"
    )
    
    # Jalankan simulasi
    duration = len(df) - 1
    t_euler, y_euler = euler_method(0, y0, h, duration, r, K)
    
    # Interpolasi untuk MSE (jika h != 1)
    y_euler_interp = np.interp(df["Time_Numeric"].values, t_euler, y_euler)
    
    # Hitung MSE
    mse = calculate_mse(df["Subscribers"].values, y_euler_interp)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((df["Subscribers"].values - y_euler_interp) / df["Subscribers"].values)) * 100
    
    # Metrik Error dengan styling
    st.markdown("""
    <div class="section-header">
        <h2>📊 Metrik Error Real-Time</h2>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>📉 Mean Squared Error</h3>
            <h2 style="color: #e50914;">{mse:.2e}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>📊 Root MSE</h3>
            <h2 style="color: #00d4aa;">{rmse:,.0f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3>📈 MAPE</h3>
            <h2 style="color: #ffd700;">{mape:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        accuracy = 100 - mape
        color = "#00d4aa" if accuracy > 90 else "#ffd700" if accuracy > 80 else "#e50914"
        st.markdown(f"""
        <div class="metric-card">
            <h3>🎯 Akurasi Model</h3>
            <h2 style="color: {color};">{accuracy:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Visualisasi dengan Plotly
    st.markdown("""
    <div class="section-header">
        <h2>📈 Visualisasi Interaktif</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # Buat grafik dengan Plotly
    fig = go.Figure()
    
    # Data Asli Netflix
    fig.add_trace(go.Scatter(
        x=df["Time_Numeric"],
        y=df["Subscribers"]/1e6,
        mode='lines+markers',
        name='📊 Data Asli Netflix',
        line=dict(color='#e50914', width=3),
        marker=dict(size=10, symbol='circle', 
                   line=dict(color='white', width=2)),
        hovertemplate='<b>Periode:</b> %{x}<br><b>Subscribers:</b> %{y:.2f} Juta<extra></extra>'
    ))
    
    # Simulasi Euler
    fig.add_trace(go.Scatter(
        x=t_euler,
        y=y_euler/1e6,
        mode='lines',
        name='🔮 Simulasi Euler',
        line=dict(color='#00d4aa', width=3, dash='dash'),
        hovertemplate='<b>Periode:</b> %{x:.1f}<br><b>Prediksi:</b> %{y:.2f} Juta<extra></extra>'
    ))
    
    # Layout styling
    fig.update_layout(
        title=dict(
            text='<b>Pertumbuhan Subscriber Netflix (2013-2023)</b>',
            font=dict(size=20, color='white'),
            x=0.5
        ),
        xaxis=dict(
            title=dict(text='Periode (Kuartal ke-n)', font=dict(size=14, color='#a0a0a0')),
            tickfont=dict(color='#a0a0a0'),
            gridcolor='rgba(255,255,255,0.1)',
            showgrid=True
        ),
        yaxis=dict(
            title=dict(text='Subscribers (Juta)', font=dict(size=14, color='#a0a0a0')),
            tickfont=dict(color='#a0a0a0'),
            gridcolor='rgba(255,255,255,0.1)',
            showgrid=True
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color='white', size=12),
            bgcolor='rgba(0,0,0,0.3)'
        ),
        hovermode='x unified',
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Parameter Display
    st.markdown("""
    <div class="section-header">
        <h2>⚙️ Parameter Simulasi Aktif</h2>
    </div>
    """, unsafe_allow_html=True)
    
    param_col1, param_col2, param_col3, param_col4 = st.columns(4)
    
    with param_col1:
        st.markdown(f"""
        <div class="param-display" style="text-align: center;">
            <h4 style="color: #a0a0a0; margin: 0;">Nilai Awal (y₀)</h4>
            <h2 style="color: #e50914; margin: 5px 0;">{y0/1e6:.2f} Juta</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with param_col2:
        st.markdown(f"""
        <div class="param-display" style="text-align: center;">
            <h4 style="color: #a0a0a0; margin: 0;">Laju Pertumbuhan (r)</h4>
            <h2 style="color: #00d4aa; margin: 5px 0;">{r:.3f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with param_col3:
        st.markdown(f"""
        <div class="param-display" style="text-align: center;">
            <h4 style="color: #a0a0a0; margin: 0;">Kapasitas (K)</h4>
            <h2 style="color: #ffd700; margin: 5px 0;">{K/1e6:.0f} Juta</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with param_col4:
        st.markdown(f"""
        <div class="param-display" style="text-align: center;">
            <h4 style="color: #a0a0a0; margin: 0;">Step Size (h)</h4>
            <h2 style="color: #64b5f6; margin: 5px 0;">{h:.1f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Data Tables dengan tabs
    st.markdown("""
    <div class="section-header">
        <h2>📋 Data & Hasil Simulasi</h2>
    </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["📊 Data Asli", "🔮 Hasil Simulasi", "📈 Perbandingan"])
    
    with tab1:
        df_display = df[["Time Period", "Subscribers"]].copy()
        df_display["Subscribers (Juta)"] = df_display["Subscribers"] / 1e6
        df_display["Time Period"] = df_display["Time Period"].dt.strftime("%B %Y")
        st.dataframe(
            df_display[["Time Period", "Subscribers (Juta)"]].rename(
                columns={"Time Period": "📅 Periode", "Subscribers (Juta)": "👥 Subscribers (Juta)"}
            ).style.format({"👥 Subscribers (Juta)": "{:.2f}"}),
            use_container_width=True,
            height=400
        )
    
    with tab2:
        sim_df = pd.DataFrame({
            "📅 Periode ke-": [int(t) for t in t_euler],
            "🔮 Prediksi (Juta)": y_euler / 1e6
        })
        st.dataframe(
            sim_df.style.format({"🔮 Prediksi (Juta)": "{:.2f}"}),
            use_container_width=True, 
            height=400
        )
    
    with tab3:
        comparison_df = pd.DataFrame({
            "📅 Periode": df["Time Period"].dt.strftime("%B %Y"),
            "📊 Data Asli (Juta)": df["Subscribers"] / 1e6,
            "🔮 Simulasi (Juta)": y_euler_interp / 1e6,
            "📉 Error (Juta)": (df["Subscribers"].values - y_euler_interp) / 1e6,
            "📊 Error (%)": ((df["Subscribers"].values - y_euler_interp) / df["Subscribers"].values * 100)
        })
        st.dataframe(
            comparison_df.style.format({
                "📊 Data Asli (Juta)": "{:.2f}",
                "🔮 Simulasi (Juta)": "{:.2f}",
                "📉 Error (Juta)": "{:.2f}",
                "📊 Error (%)": "{:.2f}"
            }),
            use_container_width=True,
            height=400
        )
    
    # Sidebar info tambahan
    st.sidebar.markdown("---")
    
    st.sidebar.markdown("### 📖 Formula")
    st.sidebar.latex(r"\frac{dy}{dt} = r \cdot y \cdot \left(1 - \frac{y}{K}\right)")
    st.sidebar.caption("Model Pertumbuhan Logistik")
    
    st.sidebar.latex(r"y_{n+1} = y_n + h \cdot f(t_n, y_n)")
    st.sidebar.caption("Metode Euler")
    
    st.sidebar.markdown("---")
    
    st.sidebar.markdown("### ℹ️ Info Dataset")
    st.sidebar.info(f"""
    📅 **Rentang:** Q2 2013 - Q3 2023
    
    📊 **Total Data:** {len(df)} periode
    
    📈 **Pertumbuhan:** {((df['Subscribers'].iloc[-1] - df['Subscribers'].iloc[0]) / df['Subscribers'].iloc[0] * 100):.1f}%
    
    👥 **Max Subscriber:** {df['Subscribers'].max()/1e6:.1f} Juta
    """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 20px; color: #808080;">
        <p>🎬 Netflix Subscriber Growth Simulation | Tugas Akhir 9</p>
        <p style="font-size: 0.8rem;">Dibuat dengan ❤️ menggunakan Streamlit & Python</p>
    </div>
    """, unsafe_allow_html=True)

except FileNotFoundError:
    st.error("❌ File Netflix-Subscriptions.csv tidak ditemukan!")
    st.markdown("""
    <div class="info-box">
        <h3 style="color: #e50914;">📁 Cara Mengatasi:</h3>
        <ol style="color: #a0a0a0;">
            <li>Pastikan file <b>Netflix-Subscriptions.csv</b> ada di direktori yang sama dengan <b>app.py</b></li>
            <li>Atau upload file menggunakan file uploader di bawah</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("📤 Upload Netflix-Subscriptions.csv", type=['csv'])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success("✅ File berhasil diupload! Refresh halaman untuk melihat hasil.")
        st.dataframe(df.head())
