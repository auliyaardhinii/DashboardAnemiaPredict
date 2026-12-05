from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from models import LAB, AGE, FEATURES, MODEL_ORDER, NAMES, tambah_fitur, predict_bundle

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Anemia | Dashboard Penelitian', page_icon='🩸',layout='wide')
COLORS={'Tidak Anemia':'#256B59','Anemia':'#8A0B24'}
@st.cache_data
def read(name): return pd.read_csv(ROOT/name)
@st.cache_resource
def load(name): return joblib.load(ROOT/('rf_model.joblib' if name=='RF' else f'model_{name}.joblib'))
def exists(name): return (ROOT/name).is_file()
def chart(fig):
    fig.update_layout(template='plotly_white',margin=dict(l=12,r=12,t=35,b=12),legend_title_text='',font_color='#44343A',colorway=['#8A0B24','#B44B60','#E4A1AA','#5E1325','#256B59','#92717C'])
    st.plotly_chart(fig,use_container_width=True)
def status(p): return 'Anemia' if p==1 else 'Tidak Anemia'
def count_chart(df,x,y='Jumlah',color=None):
    chart(px.bar(df,x=x,y=y,color=color,barmode='group',text_auto=True,color_discrete_map=COLORS,color_discrete_sequence=['#8A0B24','#C87688']))

# Panduan pengguna (hanya tampilan; tidak mengubah fitur atau model prediksi).
FEATURE_GUIDE = {
    'RBC': ('Red Blood Cell (eritrosit)', 'Jumlah sel darah merah yang membantu membawa oksigen ke jaringan tubuh.', 'Input · 10⁶/µL'),
    'HGB': ('Hemoglobin', 'Kadar protein dalam sel darah merah yang mengikat dan membawa oksigen.', 'Input · g/dL'),
    'MCV': ('Mean Corpuscular Volume', 'Ukuran atau volume rata-rata satu sel darah merah.', 'Input · fL'),
    'PCV': ('Packed Cell Volume (hematokrit)', 'Persentase volume darah yang ditempati sel darah merah.', 'Input · %'),
    'MCH': ('Mean Corpuscular Hemoglobin', 'Jumlah rata-rata hemoglobin dalam satu sel darah merah.', 'Otomatis · HGB / RBC × 10 (pg)'),
    'MCHC': ('Mean Corpuscular Hemoglobin Concentration', 'Konsentrasi rata-rata hemoglobin di dalam sel darah merah.', 'Otomatis · HGB / PCV × 100 (g/dL)'),
    'Mentzer': ('Mentzer Index (indeks Mentzer)', 'Perbandingan ukuran rata-rata dengan jumlah sel darah merah; membantu menggambarkan karakteristik sel darah merah.', 'Otomatis · MCV / RBC'),
    'logPLT': ('Transformasi logaritmik trombosit', 'Jumlah trombosit (keping darah yang membantu pembekuan) diubah ke skala logaritmik agar rentang nilai lebih terkendali.', 'Otomatis · ln(1 + PLT)'),
    'logWBC': ('Transformasi logaritmik leukosit', 'Jumlah sel darah putih yang berperan dalam pertahanan tubuh diubah ke skala logaritmik.', 'Otomatis · ln(1 + WBC)'),
    'logUmur': ('Transformasi logaritmik usia', 'Usia total dalam bulan diubah ke skala logaritmik untuk mengurangi rentang nilai.', 'Otomatis · ln(1 + usia dalam bulan)'),
    'JK': ('Jenis kelamin', 'Kode jenis kelamin yang digunakan oleh model: 0 = perempuan, 1 = laki-laki.', 'Input dikodekan menjadi 0 atau 1'),
    'G_Balita': ('Kelompok balita', 'Bernilai 1 jika usia di bawah 5 tahun, dan 0 jika bukan kelompok tersebut.', 'Otomatis · 0 atau 1'),
    'G_Anak': ('Kelompok anak', 'Bernilai 1 jika usia 5 hingga kurang dari 12 tahun, dan 0 jika bukan kelompok tersebut.', 'Otomatis · 0 atau 1'),
    'G_Remaja': ('Kelompok remaja', 'Bernilai 1 jika usia 12 hingga kurang dari 15 tahun, dan 0 jika bukan kelompok tersebut.', 'Otomatis · 0 atau 1'),
    'G_DewasaL': ('Kelompok dewasa laki-laki', 'Bernilai 1 jika pasien laki-laki berusia 15 tahun ke atas, dan 0 jika bukan kelompok tersebut.', 'Otomatis · 0 atau 1'),
}

INPUT_HELP = {
    'WBC': 'White Blood Cell (leukosit): jumlah sel darah putih, yang membantu pertahanan tubuh. Masukkan nilai dalam 10³/µL.',
    'RBC': 'Red Blood Cell (eritrosit): jumlah sel darah merah. Masukkan nilai dalam 10⁶/µL.',
    'HGB': 'Hemoglobin: kadar protein pembawa oksigen dalam darah. Masukkan nilai dalam g/dL.',
    'MCV': 'Mean Corpuscular Volume: ukuran rata-rata sel darah merah. Masukkan nilai dalam fL.',
    'PCV': 'Packed Cell Volume (hematokrit/HCT): persentase volume sel darah merah dalam darah. Masukkan nilai dalam persen, misalnya 36, bukan 0,36.',
    'PLT': 'Platelet (trombosit): jumlah keping darah yang berperan dalam pembekuan darah. Masukkan nilai dalam 10³/µL.',
}

def show_feature_guide():
    st.write('Model menggunakan 15 fitur dari data pemeriksaan darah, usia, dan jenis kelamin. Beberapa fitur berasal langsung dari input, sedangkan fitur lainnya dihitung atau dikodekan otomatis oleh sistem.')
    rows = []
    for code in FEATURES:
        name, desc, source = FEATURE_GUIDE.get(code, (code, 'Deskripsi belum tersedia.', '—'))
        rows.append({'Kode': code, 'Nama / kepanjangan': name, 'Penjelasan': desc, 'Sumber / perhitungan': source})
    st.markdown('| Kode | Nama / kepanjangan | Penjelasan | Sumber / perhitungan |\n|---|---|---|---|\n' + '\n'.join(f"| {r['Kode']} | {r['Nama / kepanjangan']} | {r['Penjelasan']} | {r['Sumber / perhitungan']} |" for r in rows))
    st.caption('Kelompok usia mengikuti aturan pada kode penelitian, bukan kategori usia universal. Perempuan berusia 15 tahun ke atas adalah kategori pembanding: keempat fitur G_ bernilai 0. ln adalah logaritma natural. Pengguna tidak perlu menghitung fitur turunan sendiri.')

# Logo disematkan dari gambar yang diberikan, sehingga tidak memerlukan file gambar terpisah.
TELKOM_LOGO = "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"
RSIM_LOGO = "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"

st.markdown("""
<style>
.stApp {background:#fff;color:#292327;}
[data-testid="stHeader"] {background:rgba(255,255,255,.94);}
[data-testid="stMainBlockContainer"], .main .block-container {max-width:1240px;padding-top:4.8rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {background:linear-gradient(160deg,#50000b 0%,#79091b 100%);}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:3.1rem;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] label span {color:#fff!important;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color:#fff!important;}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {gap:.45rem;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:.18rem 0;}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {background-color:#fff;border-color:#fff;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) > div:first-child {background:#a51632;border-color:#a51632;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) > div:first-child > div {background:#fff;}
[data-testid="stSidebarCollapseButton"] button,[data-testid="stSidebarCollapseButton"] svg {color:#fff!important;}
.stMain h1,.stMain h2,.stMain h3,.main h1,.main h2,.main h3 {color:#8a0b24;}
.anemia-header {display:flex;align-items:center;gap:18px;background:linear-gradient(105deg,#55000c,#830b22);border-radius:13px;padding:18px 22px;margin-bottom:34px;color:#fff;box-shadow:0 5px 16px #4e001b1c;}
.anemia-logos {display:flex;align-items:center;gap:15px;flex-shrink:0;}
.anemia-logo {width:62px;height:76px;background:#fff;border-radius:9px;display:flex;align-items:center;justify-content:center;padding:5px;box-sizing:border-box;}
.anemia-logo img {width:100%;height:100%;object-fit:contain;}
.anemia-header-title {font-size:clamp(16px,2vw,25px);line-height:1.25;font-weight:750;margin:0 0 6px;color:white;}
.anemia-header-sub {font-size:13px;color:#fff;line-height:1.5;}
.sidebar-menu {font-weight:750;font-size:19px;color:#fff;margin-bottom:12px;}
.sidebar-note {margin-top:64px;font-size:14px;line-height:1.65;color:#e5b7bd;}
.sidebar-note strong {color:#fff;font-size:16px;display:block;margin:13px 0;}
.sidebar-foot {font-size:12px;color:#e5b7bd;margin-top:24px;line-height:1.55;}
[data-testid="stNumberInput"] [data-baseweb="input"], [data-testid="stSelectbox"] [data-baseweb="select"] > div {background:#fdf2f4;border-color:#e5cbd1;color:#292327;}
[data-testid="stNumberInput"] button {background:#fdf2f4;color:#4b202a;}
[data-testid="stNumberInput"] input {background:#fdf2f4;color:#292327;}
[data-testid="stBaseButton-primary"], button[kind="primary"], button[kind="primaryFormSubmit"] {background:#8a0b24!important;border-color:#8a0b24!important;color:#fff!important;}
[data-testid="stBaseButton-primary"]:hover,button[kind="primaryFormSubmit"]:hover {background:#650719!important;}
[data-testid="stProgress"] [role="progressbar"] > div {background:#8a0b24!important;}
[data-testid="stMetricLabel"] p {white-space:normal!important;overflow:visible!important;text-overflow:clip!important;}
[data-testid="stMetric"] {border:1px solid #ecd9dd;border-radius:10px;background:#fffafb;padding:12px;}
.result-empty {background:#fff4f5;border:1px solid #efd2d8;border-radius:14px;text-align:center;padding:36px 20px;color:#8a0b24;}
.result-empty .plus {font-size:46px;line-height:1.3;font-weight:400;}
.result-empty .hint {font-size:20px;font-weight:700;margin:12px 0;}
.result-empty .desc {font-size:13px;color:#786b70;line-height:1.6;}
.result-card {border-radius:14px;border:1px solid #eac8d0;padding:24px 18px;text-align:center;background:#fff3f5;color:#8a0b24;margin-bottom:15px;}
.result-card.good {background:#edf7f1;color:#226b4d;border-color:#c2dfd0;}
.result-card .r-label {font-size:13px;font-weight:600;letter-spacing:.02em;}
.result-card .r-title {font-size:30px;font-weight:750;line-height:1.3;margin:10px 0;}
.result-card .r-score {font-size:16px;font-weight:600;}
[data-testid="stCaptionContainer"] {color:#75666c;}
@media(max-width:640px){.anemia-header{gap:12px;padding:14px;margin-bottom:20px;}.anemia-logos{gap:7px;}.anemia-logo{width:40px;height:51px;}.anemia-header-sub{font-size:11px;}.anemia-header-title{font-size:16px;}}
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="sidebar-menu">MENU DASHBOARD</div>',unsafe_allow_html=True)
page=st.sidebar.radio('Menu dashboard',['Prediksi Pasien','Prediksi 10 Model','Performa Model','Informasi Dataset','Tentang'],label_visibility='collapsed')
st.sidebar.markdown('<div class="sidebar-note">Model prediksi utama<strong>Random Forest (RF)</strong>Dipilih berdasarkan hasil evaluasi terbaik pada eksperimen hold-out.</div><div class="sidebar-foot">Prototipe penelitian, bukan alat diagnosis klinis.</div>',unsafe_allow_html=True)
st.markdown(f"""<div class="anemia-header"><div class="anemia-logos"><div class="anemia-logo"><img alt="Telkom University" src="data:image/png;base64,{TELKOM_LOGO}"></div><div class="anemia-logo"><img alt="RSU Al Islam Mawardi" src="data:image/png;base64,{RSIM_LOGO}"></div></div><div><div class="anemia-header-title">DASHBOARD PREDIKSI KLASIFIKASI ANEMIA</div><div class="anemia-header-sub">RSU Al Islam Mawardi Krian · Telkom University · Machine Learning</div></div></div>""",unsafe_allow_html=True)

if page=='Informasi Dataset':
    st.title('Informasi Dataset')
    st.caption('Karakteristik data penelitian sebelum resampling • statistik deskriptif')
    stats=read('statistics.csv').rename(columns={'Unnamed: 0':'Fitur'}); gender=read('gender.csv'); cls=read('class_counts.csv')
    n=int(cls.Jumlah.sum()); a=int(cls.loc[cls.Status=='Anemia','Jumlah'].iloc[0])
    cols=st.columns(4)
    with cols[0]:
        st.metric('Jumlah data', f'{n:,}'.replace(',', '.'))
    with cols[1]:
        st.metric('Anemia', str(a))
        st.caption(f'{a/n:.2%}'.replace('.', ',') + ' dari total data')
    with cols[2]:
        st.metric('Tidak Anemia', str(n-a))
        st.caption(f'{(n-a)/n:.2%}'.replace('.', ',') + ' dari total data')
    with cols[3]:
        st.metric('Fitur model', '15')
    c1,c2=st.columns(2)
    with c1:
        st.subheader('Distribusi status anemia'); chart(px.pie(cls,names='Status',values='Jumlah',hole=.55,color='Status',color_discrete_map=COLORS))
    with c2:
        st.subheader('Distribusi jenis kelamin'); count_chart(gender,'Jenis Kelamin')
    st.subheader('Ringkasan distribusi hematologi dan usia')
    st.caption('Box plot ringkasan menggunakan Q1, median, Q3 dan rentang min–maks (bukan whisker 1,5 IQR). Tidak merekonstruksi observasi individual.')
    opts=stats[stats.Fitur!='JK'].Fitur.tolist(); features=st.multiselect('Parameter yang ditampilkan',opts,default=opts)
    for i in range(0,len(features),2):
        for col,f in zip(st.columns(2),features[i:i+2]):
            with col:
                r=stats.set_index('Fitur').loc[f]; fig=go.Figure(go.Box(name=f,q1=[r['25%']],median=[r['50%']],q3=[r['75%']],lowerfence=[r['min']],upperfence=[r['max']],mean=[r['mean']],boxmean=True,marker_color='#8A0B24'))
                fig.update_layout(title=f,height=250,showlegend=False); chart(fig)
    st.dataframe(stats.round(3),hide_index=True,use_container_width=True)
    st.caption('JK: 0 = perempuan, 1 = laki-laki. Nilai ekstrem pada CSV asli dipertahankan; perlu audit kualitas data, bukan otomatis dibuang.')
    if exists('dataset_aggregates.json'):
        d=json.loads((ROOT/'dataset_aggregates.json').read_text())
        st.subheader('Kelompok usia dan status anemia')
        c1,c2=st.columns(2)
        with c1: count_chart(pd.DataFrame(d['age_groups']),'Kelompok usia',color='Status')
        with c2: count_chart(pd.DataFrame(d['gender_class']),'Jenis Kelamin',color='Status')
        st.subheader('Histogram parameter menurut status anemia')
        f=st.selectbox('Pilih parameter',list(d['histograms']))
        h=pd.DataFrame(d['histograms'][f]); fig=px.bar(h,x='Interval',y='Jumlah',color='Status',barmode='group',color_discrete_map=COLORS); fig.update_xaxes(tickangle=-45); chart(fig)
        st.subheader('Statistik per kelas')
        st.dataframe(pd.DataFrame(d['class_stats']).round(3),hide_index=True,use_container_width=True)
        st.subheader('Korelasi Pearson antar fitur')
        corr=pd.DataFrame(d['correlation']); chart(px.imshow(corr,range_color=[-1,1],color_continuous_scale='RdBu_r',text_auto='.2f',aspect='auto'))
        st.subheader('Audit kualitas data'); st.dataframe(pd.DataFrame(d['audit']),hide_index=True,use_container_width=True)
        st.caption('Histogram dan tabulasi silang: sel kecil (<5) disembunyikan; jumlah yang tampak dapat lebih kecil daripada total. Audit ini menggunakan data setelah cleaning.')
    else:
        st.info('Grafik histogram, kelompok usia, tabulasi silang, statistik per kelas, korelasi dan audit tambahan akan muncul setelah ekspor agregat dari Colab. CSV awal tidak memuat distribusi per baris.')
elif page=='Performa Model':
    st.title('Komparasi Performa Model'); st.caption('Hasil historis dari CSV eksperimen asli, bukan skor prediksi pasien baru.')
    if exists('export_verification.csv'):
        with st.expander('Verifikasi Model  ekspor vs hasil historis (90:10, Tanpa)'):
            st.dataframe(read('export_verification.csv').round(4),hide_index=True,use_container_width=True)
            st.caption('Selisih bukan perubahan CSV historis; model pembanding dilatih kembali dengan konfigurasi notebook. Periksa sebelum pelaporan.')
    with st.expander('Panduan membaca metrik evaluasi'):
        st.markdown("""
- **Akurasi:** persentase seluruh prediksi yang benar.
- **Precision (presisi):** seberapa tepat prediksi untuk suatu kelas.
- **Recall:** seberapa banyak data dari suatu kelas yang berhasil dikenali model.
- **F1-Score:** ukuran keseimbangan antara precision dan recall.
- **AUC (Area Under the ROC Curve):** kemampuan model membedakan kelas anemia dan tidak anemia pada berbagai ambang keputusan.
- **Akurasi SD:** simpangan baku akurasi antar putaran K-Fold; nilai yang lebih kecil menunjukkan akurasi yang lebih konsisten antar putaran.
        """)
        st.caption('Nilai historis ini menggambarkan hasil eksperimen pada dataset penelitian, bukan jaminan ketepatan diagnosis pasien baru.')
    t1,t2,t3=st.tabs(['Hold-out','Stratified K-Fold','Confusion matrix RF'])
    for tab,kind,key in [(t1,'holdout.csv','Split'),(t2,'kfold.csv','K')]:
        with tab:
            if kind == 'holdout.csv':
                with st.expander('Apa itu Hold-out dan bagaimana cara kerjanya?', expanded=True):
                    st.write('Hold-out adalah cara menguji kemampuan model dengan membagi data menjadi dua bagian: data latih untuk mempelajari pola dan data uji untuk menilai prediksi pada data yang tidak digunakan dalam pelatihan.')
                    st.markdown('**Contoh pembagian 80:20:** 80% data digunakan untuk melatih model dan 20% sisanya digunakan untuk menguji model.')
                    st.markdown('<div style="display:flex;height:36px;border-radius:7px;overflow:hidden;margin:8px 0"><div style="width:80%;background:#8a0b24;color:white;display:flex;align-items:center;justify-content:center;font-size:13px">80% Data latih</div><div style="width:20%;background:#efd1d8;color:#571426;display:flex;align-items:center;justify-content:center;font-size:13px">20% Uji</div></div>', unsafe_allow_html=True)
                    st.caption('Ilustrasi pembagian data. Pilih Split di bawah untuk melihat hasil skenario penelitian yang tersedia.')
            else:
                with st.expander('Apa itu Stratified K-Fold dan bagaimana cara kerjanya?', expanded=True):
                    st.write('Stratified K-Fold membagi data menjadi K kelompok dengan menjaga proporsi anemia dan tidak anemia agar relatif sama di setiap kelompok. Model dilatih dan diuji berulang kali; setiap kelompok mendapat giliran sebagai data uji.')
                    st.markdown('**Contoh K = 5:** dalam setiap putaran, empat kelompok menjadi data latih dan satu kelompok menjadi data uji. Hasil kelima putaran dirata-ratakan.')
                    for i in range(5):
                        cells = ''.join(f'<div style="flex:1;background:{"#efd1d8" if j == i else "#8a0b24"};color:{"#571426" if j == i else "white"};text-align:center;border-radius:4px;padding:4px;font-size:12px">{"Uji" if j == i else "Latih"}</div>' for j in range(5))
                        st.markdown(f'<div style="display:flex;gap:5px;align-items:center;margin:4px 0"><div style="width:85px;font-size:12px">Putaran {i+1}</div>{cells}</div>', unsafe_allow_html=True)
                    st.caption('Ilustrasi K = 5. Evaluasi berulang membantu melihat konsistensi model dibandingkan hanya satu pembagian data.')
            df=read(kind); c1,c2,c3=st.columns(3)
            sp=c1.selectbox(key,df[key].unique(),key=kind+'s'); tk=c2.selectbox('Teknik',df.Teknik.unique(),key=kind+'t'); metric=c3.selectbox('Metrik',['Akurasi','Precision','Recall','F1','AUC'],key=kind+'m')
            v=df[(df[key]==sp)&(df.Teknik==tk)].sort_values(metric,ascending=False); best=v.iloc[0]
            st.metric('Tertinggi pada filter',f"{best[metric]:.2f}%",NAMES.get(best.Model,best.Model)); chart(px.bar(v,x='Model',y=metric,text_auto='.2f',color='Model',range_y=[0,105])); st.dataframe(v.drop(columns=['index'],errors='ignore').round(3),hide_index=True,use_container_width=True)
            st.download_button('Unduh hasil terfilter',v.to_csv(index=False),file_name=kind,key=kind+'d')
    with t3:
        with st.expander('Apa itu Confusion Matrix dan bagaimana cara membacanya?', expanded=True):
            st.write('Confusion Matrix adalah tabel yang membandingkan status anemia pada label data (aktual) dengan hasil prediksi model. Tabel ini menunjukkan jumlah prediksi yang benar dan salah.')
            st.markdown("""
| Status aktual | Prediksi Tidak Anemia | Prediksi Anemia |
|---|---|---|
| Tidak Anemia | **TN** – benar | **FP** – salah |
| Anemia | **FN** – salah | **TP** – benar |

- **TN (True Negative):** data tidak anemia diprediksi tidak anemia.
- **FP (False Positive):** data tidak anemia diprediksi anemia.
- **FN (False Negative):** data anemia diprediksi tidak anemia; kasus anemia tidak terdeteksi model.
- **TP (True Positive):** data anemia diprediksi anemia.
            """)
            st.caption('Pada grafik, baris menunjukkan label aktual dan kolom menunjukkan prediksi. Angka TN dan TP adalah prediksi benar, sedangkan FP dan FN adalah prediksi salah. Warna yang lebih pekat menunjukkan jumlah data yang lebih besar.')
        df=read('cm_random_forest.csv'); c1,c2=st.columns(2); sp=c1.selectbox('Split RF',df.Split.unique()); tk=c2.selectbox('Teknik RF',df.Teknik.unique()); r=df[(df.Split==sp)&(df.Teknik==tk)].iloc[0]
        chart(px.imshow([[r.TN,r.FP],[r.FN,r.TP]],x=['Tidak Anemia','Anemia'],y=['Tidak Anemia','Anemia'],labels={'x':'Prediksi','y':'Aktual','color':'Jumlah'},text_auto=True,color_continuous_scale='Reds',aspect='auto'))
        if exists('cm_all_models.csv'):
            st.subheader('Confusion matrix semua model'); m=st.selectbox('Model pembanding',MODEL_ORDER); allcm=read('cm_all_models.csv'); r=allcm[(allcm.Split==sp)&(allcm.Teknik==tk)&(allcm.Model==m)]
            if len(r):
                r=r.iloc[0]; chart(px.imshow([[r.TN,r.FP],[r.FN,r.TP]],x=['Tidak Anemia','Anemia'],y=['Tidak Anemia','Anemia'],labels={'x':'Prediksi','y':'Aktual'},text_auto=True,color_continuous_scale='Reds'))
elif page in ('Prediksi Pasien','Prediksi 10 Model'):
    model_menu = page == 'Prediksi 10 Model'
    st.title('Prediksi Status Anemia — 10 Model' if model_menu else 'Prediksi Status Anemia Pasien')
    st.write('Masukkan hasil pemeriksaan hematologi pasien. Sistem akan memproses fitur turunan secara otomatis dan '+('menampilkan hasil model yang dipilih. Random Forest tetap menjadi model utama penelitian.' if model_menu else 'menghasilkan prediksi menggunakan model Random Forest terbaik dari eksperimen.'))
    available=[m for m in MODEL_ORDER if exists('rf_model.joblib' if m=='RF' else f'model_{m}.joblib')]
    if model_menu:
        st.progress(len(available)/10,text=f'{len(available)}/10 model klasifikasi tersedia')
        if len(available)<10: st.warning('Model yang belum diekspor tidak dapat melakukan prediksi. Jalankan sel ekspor di notebook Colab.')
        choice=st.selectbox('Pilih model klasifikasi', MODEL_ORDER+['ALL'], format_func=lambda m: 'Semua Model (10 Model)' if m=='ALL' else NAMES[m]+(' (RF) — Model Utama' if m=='RF' else ''), key='chosen_prediction_model')
        st.caption('Pilih satu model untuk prediksi individual atau Semua Model untuk membandingkan hasilnya.')
    else:
        choice='RF'
    all_models=choice=='ALL'
    selected=MODEL_ORDER if all_models else [choice]
    left,right=st.columns([1.22,0.88],gap='large')
    with left:
        st.subheader('Input data pasien')
        st.caption('Gunakan nilai dan satuan dari hasil pemeriksaan darah. Arahkan kursor atau ketuk ikon bantuan pada setiap input untuk membaca artinya.')
        with st.form('patient_all' if model_menu else 'patient_rf'):
            a,b=st.columns(2)
            years=a.number_input('Usia (tahun)',0,120,25,help='Usia pasien dalam tahun penuh.'); months=b.number_input('Tambahan usia (bulan)',0,11,0,help='Sisa bulan setelah tahun penuh. Contoh: 25 tahun 6 bulan, isi 25 dan 6.')
            sex=st.selectbox('Jenis kelamin',['Perempuan','Laki-laki'],help='Jenis kelamin pasien. Sistem menggunakan kode 0 untuk perempuan dan 1 untuk laki-laki.')
            st.markdown('**Parameter hematologi**')
            a,b=st.columns(2)
            wbc=a.number_input('WBC (10³/µL)',min_value=0.01,value=8.0,step=.1,format='%.2f',help=INPUT_HELP['WBC']); rbc=b.number_input('RBC (10⁶/µL)',min_value=.01,value=4.5,step=.1,format='%.2f',help=INPUT_HELP['RBC'])
            a,b=st.columns(2)
            hgb=a.number_input('HGB (g/dL)',min_value=.01,value=12.0,step=.1,format='%.2f',help=INPUT_HELP['HGB']); mcv=b.number_input('MCV (fL)',min_value=.01,value=80.0,step=.1,format='%.2f',help=INPUT_HELP['MCV'])
            a,b=st.columns(2)
            pcv=a.number_input('PCV (%)',min_value=.01,value=36.0,step=.1,format='%.2f',help=INPUT_HELP['PCV']); plt=b.number_input('PLT (10³/µL)',min_value=.01,value=250.0,step=1.0,format='%.2f',help=INPUT_HELP['PLT'])
            run=st.form_submit_button('Prediksi semua model' if all_models else ('Prediksi dengan '+NAMES[choice] if model_menu else 'Prediksi status anemia'),type='primary',use_container_width=True)
    rf=None; individual=None; results=[]; raw=None; flags=[]; age=years*12+months
    with right:
        st.subheader('Hasil prediksi'+(' utama' if all_models else ''))
        if not run:
            st.markdown('<div class="result-empty"><div class="plus">+</div><div class="hint">Hasil prediksi akan tampil di sini</div><div class="desc">Lengkapi data hematologi, lalu tekan tombol prediksi.</div></div>',unsafe_allow_html=True)
        elif age<6:
            st.error('Usia di bawah 6 bulan tidak termasuk cakupan data penelitian. Prediksi tidak dijalankan.')
        else:
            raw=pd.DataFrame([dict(zip(LAB,[wbc,rbc,hgb,mcv,pcv,plt]))|{AGE:age,'JK':int(sex=='Laki-laki')}])
            bounds={'HGB':(2,25),'RBC':(.5,9),'MCV':(40,130),'PCV':(5,70),'WBC':(.3,100),'PLT':(5,1500)}
            flags=[f for f,(lo,hi) in bounds.items() if not lo<=raw[f].iloc[0]<=hi]
            if flags or age>1121: st.warning('Input di luar rentang audit penelitian atau usia di atas maksimum dataset: '+', '.join(flags+(['Usia'] if age>1121 else []))+'. Interpretasi sangat terbatas.')
            for name in selected:
                row={'Model':NAMES[name],'Peran':'Utama' if name=='RF' else 'Pembanding','Hasil':'Belum tersedia','Skor kelas 1':None,'Jenis skor':'—','Skenario':'—'}
                if name in available:
                    try:
                        bundle=load(name); p,s,k=predict_bundle(bundle,raw,name)
                        row.update({'Hasil':status(p),'Skor kelas 1':round(s,4),'Jenis skor':k,'Skenario':f"{bundle['split']} / {bundle['technique']}"})
                        if name=='RF': rf=(p,s,bundle)
                        if not all_models: individual=(name,p,s,k,bundle)
                    except Exception as e:
                        row['Hasil']='Gagal memuat/prediksi'; st.warning(f'{NAMES[name]}: {type(e).__name__}. Periksa versi paket dan file model.')
                results.append(row)
            if rf:
                p,s,bundle=rf
                st.markdown(f'<div class="result-card {"good" if not p else ""}"><div class="r-label">RANDOM FOREST (RF) · MODEL UTAMA</div><div class="r-title">{status(p)}</div><div class="r-score">Proporsi suara kelas hasil: {(s if p else 1-s):.2%}</div></div>',unsafe_allow_html=True)
                c1,c2=st.columns(2); c1.metric('Anemia',f'{s:.1%}'); c2.metric('Tidak Anemia',f'{1-s:.1%}')
                st.metric('Akurasi uji historis',f"{bundle['accuracy']:.2f}%")
                st.caption(f"Model RF asli • split {bundle['split']} • {bundle['technique']}. Suara model bukan probabilitas klinis terkalibrasi.")
            elif individual is not None:
                name,p,s,k,bundle=individual
                st.markdown(f'<div class="result-card {"good" if not p else ""}"><div class="r-label">{NAMES[name].upper()} · MODEL PEMBANDING</div><div class="r-title">{status(p)}</div><div class="r-score">Hasil prediksi model terpilih</div></div>',unsafe_allow_html=True)
                st.metric(k, f'{s:.4f}' if 'Margin' in k else f'{s:.2%}')
                st.caption(f"Split {bundle['split']} • {bundle['technique']}. Skor model bukan probabilitas klinis terkalibrasi. Random Forest tetap model utama penelitian.")
            elif all_models:
                st.error('Hasil utama tidak tersedia; model pembanding tidak menggantikan Random Forest.')
            else:
                st.error('Hasil model terpilih tidak tersedia. Periksa file model dan versi library.')
    if raw is not None:
        if all_models:
            st.subheader('Perbandingan hasil 10 model')
            out=pd.DataFrame(results); st.dataframe(out,hide_index=True,use_container_width=True)
            valid=out[out.Hasil.isin(COLORS)]; counts=valid.Hasil.value_counts().rename_axis('Status').reset_index(name='Jumlah')
            if len(valid): count_chart(counts,'Status',color='Status'); st.caption(f'{len(valid)} model berhasil. Jumlah suara hanya perbandingan, bukan keputusan akhir atau ensemble.')
            st.caption('Skor SVM berupa margin; skor ELM/KELM berupa transformasi skor; CNN berupa sigmoid. Skala tidak sebanding dan bukan tingkat kepastian klinis.')
            st.download_button('Unduh perbandingan (CSV)',out.to_csv(index=False),'prediksi_anemia.csv')
        with st.expander('15 fitur hasil transformasi'):
            st.dataframe(tambah_fitur(raw)[FEATURES].round(4),hide_index=True,use_container_width=True)
            st.caption('Keterangan setiap kode fitur dapat dilihat pada panduan di bawah.')
    with st.expander('Panduan 15 fitur model dan cara membacanya'):
        show_feature_guide()
    st.info('Aplikasi merupakan prototipe klasifikasi penelitian. Label dan HGB berkaitan erat; performa tinggi tidak membuktikan kemampuan diagnosis mandiri. Konsultasikan hasil klinis dengan tenaga kesehatan.')
else:
    st.title('Tentang Dashboard')
    st.write('Dashboard prediksi klasifikasi anemia merupakan prototipe penelitian yang menggunakan data pemeriksaan hematologi RSU Al Islam Mawardi Krian dan dikembangkan dalam lingkup penelitian Sains Data, Telkom University.')
    st.subheader('Tujuan dashboard')
    st.write('Menyajikan karakteristik dataset, hasil evaluasi model, serta prediksi status anemia menggunakan parameter hematologi dan demografi.')
    st.subheader('Model penelitian')
    st.dataframe(pd.DataFrame({'Model':[NAMES[m] for m in MODEL_ORDER],'Peran':['Utama']+['Pembanding']*(len(MODEL_ORDER)-1)}),hide_index=True,use_container_width=True)
    st.subheader('Deskripsi 15 fitur model')
    show_feature_guide()
    st.info('Dashboard ditujukan untuk demonstrasi penelitian, bukan alat diagnosis klinis atau pengganti pemeriksaan tenaga kesehatan.')
