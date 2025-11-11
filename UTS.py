import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style untuk visualisasi modern
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Load data
df = pd.read_csv('DP.Proyek1 - Sheet 1.csv', encoding='utf-8')

# Data cleaning
df['Jumlah Investasi'] = pd.to_numeric(df['Jumlah Investasi'].astype(str).str.replace(',', ''), errors='coerce')
df['luas_tanah'] = pd.to_numeric(df['luas_tanah'].astype(str).str.replace(',', ''), errors='coerce')

# 1. VISUALISASI DATA INVESTASI
print("=== VISUALISASI DATA INVESTASI ===")

def visualisasi_investasi():
    """Visualisasi komprehensif data investasi"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Distribusi Investasi per Skala Usaha',
            'Top 10 Perusahaan dengan Investasi Tertinggi',
            'Investasi per Sektor Pembina',
            'Trend Investasi per Kategori Risiko'
        ),
        specs=[
            [{"type": "bar"}, {"type": "bar"}],
            [{"type": "bar"}, {"type": "box"}]
        ]
    )
    
    # Chart 1: Investasi per Skala Usaha
    investasi_skala = df.groupby('Uraian Skala Usaha')['Jumlah Investasi'].sum().sort_values(ascending=False)
    fig.add_trace(
        go.Bar(x=investasi_skala.index, y=investasi_skala.values, name='Investasi per Skala'),
        row=1, col=1
    )
    
    # Chart 2: Top 10 Perusahaan
    top_perusahaan = df.groupby('Nama Perusahaan')['Jumlah Investasi'].sum().nlargest(10)
    fig.add_trace(
        go.Bar(x=top_perusahaan.index, y=top_perusahaan.values, name='Top Perusahaan'),
        row=1, col=2
    )
    
    # Chart 3: Investasi per Sektor
    investasi_sektor = df.groupby('KL/Sektor Pembina')['Jumlah Investasi'].sum().nlargest(8)
    fig.add_trace(
        go.Bar(x=investasi_sektor.index, y=investasi_sektor.values, name='Per Sektor'),
        row=2, col=1
    )
    
    # Chart 4: Boxplot per Risiko
    fig.add_trace(
        go.Box(x=df['Uraian Risiko Proyek'], y=df['Jumlah Investasi'], name='Distribusi Risiko'),
        row=2, col=2
    )
    
    fig.update_layout(
        height=800,
        title_text="DASHBOARD ANALISIS INVESTASI",
        showlegend=False
    )
    
    fig.show()
    
    # Additional metrics
    print(f"\nMETRIK INVESTASI:")
    print(f"Total Investasi: Rp {df['Jumlah Investasi'].sum():,}")
    print(f"Rata-rata Investasi: Rp {df['Jumlah Investasi'].mean():,}")
    print(f"Investasi Tertinggi: Rp {df['Jumlah Investasi'].max():,}")
    print(f"Median Investasi: Rp {df['Jumlah Investasi'].median():,}")
    
    return investasi_skala, top_perusahaan

# 2. VISUALISASI DATA PROYEK PER KECAMATAN
print("\n=== VISUALISASI DATA PROYEK PER KECAMATAN ===")

def visualisasi_kecamatan():
    """Visualisasi distribusi proyek per kecamatan"""
    # Data preparation
    kecamatan_data = df['kecamatan_usaha'].value_counts().head(15)
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Distribusi Proyek per Kecamatan (Top 15)',
            'Persentase Proyek per Kecamatan',
            'Heatmap Kepadatan Proyek',
            'Trend Pertumbuhan Proyek per Area'
        ),
        specs=[
            [{"type": "bar"}, {"type": "pie"}],
            [{"type": "heatmap"}, {"type": "scatter"}]
        ]
    )
    
    # Chart 1: Bar chart
    fig.add_trace(
        go.Bar(x=kecamatan_data.index, y=kecamatan_data.values, 
               marker_color='lightblue', name='Jumlah Proyek'),
        row=1, col=1
    )
    
    # Chart 2: Pie chart
    fig.add_trace(
        go.Pie(labels=kecamatan_data.index, values=kecamatan_data.values, 
               name='Persentase'),
        row=1, col=2
    )
    
    # Chart 3: Heatmap preparation (simulated)
    heatmap_data = pd.crosstab(df['kecamatan_usaha'], df['Uraian Skala Usaha']).head(10)
    fig.add_trace(
        go.Heatmap(z=heatmap_data.values,
                  x=heatmap_data.columns,
                  y=heatmap_data.index,
                  colorscale='Blues',
                  name='Kepadatan'),
        row=2, col=1
    )
    
    # Chart 4: Scatter plot (investasi vs jumlah proyek)
    kecamatan_investasi = df.groupby('kecamatan_usaha').agg({
        'Jumlah Investasi': 'sum',
        'No.': 'count'
    }).rename(columns={'No.': 'Jumlah_Proyek'}).nlargest(10, 'Jumlah_Proyek')
    
    fig.add_trace(
        go.Scatter(x=kecamatan_investasi['Jumlah_Proyek'], 
                  y=kecamatan_investasi['Jumlah Investasi'],
                  mode='markers+text',
                  text=kecamatan_investasi.index,
                  textposition='top center',
                  marker=dict(size=15, color='red'),
                  name='Investasi vs Proyek'),
        row=2, col=2
    )
    
    fig.update_layout(
        height=800,
        title_text="DASHBOARD DISTRIBUSI PROYEK PER KECAMATAN",
        showlegend=False
    )
    
    fig.show()
    
    print(f"\nMETRIK KECAMATAN:")
    print(f"Total Kecamatan: {df['kecamatan_usaha'].nunique()}")
    print(f"Kecamatan dengan Proyek Terbanyak: {kecamatan_data.index[0]} ({kecamatan_data.iloc[0]} proyek)")
    print(f"Rata-rata Proyek per Kecamatan: {kecamatan_data.mean():.1f}")
    
    return kecamatan_data

# 3. VISUALISASI DATA POTENSI EKONOMI
print("\n=== VISUALISASI DATA POTENSI EKONOMI ===")

def visualisasi_potensi_ekonomi():
    """Visualisasi potensi ekonomi berdasarkan berbagai indikator"""
    
    # Data preparation
    potensi_data = df.groupby('KL/Sektor Pembina').agg({
        'Jumlah Investasi': 'sum',
        'TKI': 'sum',
        'No.': 'count',
        'luas_tanah': 'sum'
    }).rename(columns={'No.': 'Jumlah_Proyek'}).nlargest(10, 'Jumlah Investasi')
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Potensi Investasi per Sektor',
            'Penyerapan Tenaga Kerja per Sektor',
            'Kepadatan Investasi vs Tenaga Kerja',
            'Efisiensi Investasi per Sektor'
        ),
        specs=[
            [{"type": "bar"}, {"type": "bar"}],
            [{"type": "scatter"}, {"type": "bar"}]
        ]
    )
    
    # Chart 1: Potensi Investasi
    fig.add_trace(
        go.Bar(x=potensi_data.index, y=potensi_data['Jumlah Investasi'],
               name='Total Investasi', marker_color='green'),
        row=1, col=1
    )
    
    # Chart 2: Penyerapan Tenaga Kerja
    fig.add_trace(
        go.Bar(x=potensi_data.index, y=potensi_data['TKI'],
               name='Tenaga Kerja', marker_color='blue'),
        row=1, col=2
    )
    
    # Chart 3: Scatter plot - Efisiensi Investasi
    potensi_data['Investasi_per_TKI'] = potensi_data['Jumlah Investasi'] / potensi_data['TKI']
    fig.add_trace(
        go.Scatter(x=potensi_data['Jumlah Investasi'], 
                  y=potensi_data['TKI'],
                  mode='markers+text',
                  text=potensi_data.index,
                  textposition='top center',
                  marker=dict(
                      size=potensi_data['Jumlah_Proyek']*2,
                      color=potensi_data['Investasi_per_TKI'],
                      colorscale='Viridis',
                      showscale=True
                  ),
                  name='Efisiensi'),
        row=2, col=1
    )
    
    # Chart 4: Efisiensi per Sektor
    fig.add_trace(
        go.Bar(x=potensi_data.index, y=potensi_data['Investasi_per_TKI'],
               name='Investasi per TKI', marker_color='purple'),
        row=2, col=2
    )
    
    fig.update_layout(
        height=800,
        title_text="DASHBOARD POTENSI EKONOMI",
        showlegend=False
    )
    
    fig.show()
    
    # Economic indicators
    print(f"\nINDIKATOR POTENSI EKONOMI:")
    print(f"Total Investasi: Rp {df['Jumlah Investasi'].sum():,}")
    print(f"Total Tenaga Kerja: {df['TKI'].sum()} orang")
    print(f"Rata-rata Investasi per Tenaga Kerja: Rp {df['Jumlah Investasi'].sum()/df['TKI'].sum():,.0f}")
    print(f"Sektor dengan Investasi Tertinggi: {potensi_data.index[0]}")
    print(f"Sektor dengan Penyerapan TK Tertinggi: {potensi_data.nlargest(1, 'TKI').index[0]}")
    
    return potensi_data

# Jalankan semua visualisasi
print("MENJALANKAN SEMUA VISUALISASI...")
investasi_results = visualisasi_investasi()
kecamatan_results = visualisasi_kecamatan()
potensi_results = visualisasi_potensi_ekonomi()

print("\n=== VISUALISASI SELESAI ===")