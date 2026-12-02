# Dashboard klasifikasi anemia — revisi

## Kondisi paket awal
RF asli (90:10, tanpa resampling) dipertahankan byte-for-byte. CSV asli dipertahankan. Paket berisi aplikasi baru karena `dashboard_export.zip` tidak berisi `app.py`. Data kelas 822/890 berasal dari output tersimpan notebook penelitian. Grafik distribusi kelas, gender, dan box plot ringkasan tersedia langsung. Sembilan model dan statistik agregat tambahan belum tersedia sampai proses ekspor di Colab dijalankan dengan dataset asli. Tidak ada hasil prediksi buatan.

## A. Lengkapi artefak di Colab
1. Buka notebook penelitian `KOMPARASI_10_MODEL_PREDIKSI_ANEMIA_NB.ipynb` yang memiliki bagian 1–7 (atau notebook revisi dengan sel ekspor yang disertakan). Jika memakai runtime baru, jalankan `%pip install scikit-learn==1.6.1` di awal, restart session, lalu unggah dataset Excel asli dan jalankan bagian 1–7. Jangan menimpa dataset atau label. Periksa `import sklearn; print(sklearn.__version__)` = 1.6.1.
2. Jika variabel `df`, `BEST`, `DSPLIT`, `FITUR_PLUS`, `y_all`, `PRED_HO` masih ada di runtime versi 1.6.1, tidak perlu mengulang bagian 1–7.
3. Unggah ZIP awal `dashboard_anemia_revisi.zip` ke Colab dan jalankan sel berikut setelah bagian 7 (atau jalankan sel terakhir notebook revisi):

```python
from pathlib import Path
from zipfile import ZipFile
from google.colab import files
uploaded = files.upload()  # pilih dashboard_anemia_revisi.zip
zname = next(iter(uploaded))
out = Path('/content/dashboard_revisi')
out.mkdir(exist_ok=True)
with ZipFile(zname) as z:
    z.extractall(out)
exec(compile((out/'export_colab.py').read_text(), str(out/'export_colab.py'), 'exec'), globals())
```

4. ZIP `dashboard_revisi_lengkap.zip` akan dihasilkan jika semua pemeriksaan berhasil. RF tidak dilatih kembali. Model pembanding dilatih kembali menggunakan `BEST['90:10']` dan data latih standardisasi asli tanpa resampling. CNN memakai bobot asli hasil refit dengan inferensi NumPy yang diperiksa terhadap TensorFlow/Keras sebelum ekspor, agar deployment ringan. Cek `export_verification.csv` (akurasi ekspor vs CSV historis dan kecocokan prediksi dengan run notebook). Jika ada perbedaan yang material, jangan mengklaim hasil lama sebagai hasil model baru; telusuri seed, versi, parameter dan dataset.
5. Jika validasi statistik/scaler/RF gagal, gunakan dataset dan versi notebook yang tepat; jangan hapus assertion untuk memaksa ekspor. Jika model belum tersedia, dashboard menampilkannya sebagai belum tersedia.

## B. Uji lokal (Windows, Python 3.11/3.12 dianjurkan)
Ekstrak ZIP lengkap, buka terminal di folder tersebut:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Cek tiga menu; pada Prediksi Anemia pastikan 10/10 tersedia, masukkan contoh input bukan data pasien sungguhan, klik Prediksi semua model. Cek RF tampil utama, tabel 10 hasil tidak gagal, histogram dan korelasi tampil pada Informasi Dataset.

## C. Update repo GitHub dan Streamlit
- Backup/commit versi lama terlebih dahulu. Pastikan repo **private**, akses Streamlit dibatasi, serta izin rumah sakit mencakup deployment artefak. Jangan upload Excel pasien, notebook berisi keluaran individu, secrets, atau identitas. KELM menyimpan matriks fitur data latih dan SVM menyimpan support vectors; model bukan otomatis anonim. Agregat juga harus ditinjau untuk risiko pengungkapan (sel kecil disembunyikan, bukan jaminan anonimitas). Jika izin belum ada, jalankan lokal saja.
- Ekstrak ZIP lengkap. Copy isi ZIP (termasuk `.streamlit` dan `.gitignore`) ke folder yang sama dengan entrypoint lama di repo. Jika nama entrypoint lama berbeda, ganti nama `app.py` menjadi nama itu atau sesuaikan deployment. Jangan memasukkan folder ZIP sebagai folder tambahan secara tidak sengaja.
- GitHub Desktop: buka repo lama, pilih branch yang digunakan Streamlit, copy file, cek Changes, commit `Update anemia dashboard - 10 models`, Push origin. Alternatif terminal: `git status`, `git add app.py models.py requirements.txt .streamlit .gitignore README.md *.csv *.json *.joblib` (sesuaikan nama entrypoint), `git commit -m "Update anemia dashboard - 10 models"`, `git push`.
- Atau GitHub web: Add file > Upload files, upload file hasil ekstrak, commit pada branch yang benar (file konfigurasi tersembunyi bisa dibuat manual bila tidak ikut). Periksa path file yang lama.
- Streamlit Community Cloud mendeteksi commit dan dependency update; URL app lama tetap selama repo/branch/entrypoint sama. Jika belum berubah buka Manage app > Reboot app. Periksa log apabila gagal. Jika versi Python app lama tidak kompatibel, catat subdomain, repo, branch, entrypoint, secrets dan redeploy dengan Python 3.12 sesuai dokumentasi; perubahan Python tidak bisa in-place.

Referensi: https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app ; https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python

## Interpretasi
RF utama bukan voting 10 model. Skor kelas 1 antar model tidak sebanding (SVM margin, RF proporsi suara, ELM/KELM sigmoid dari margin, CNN sigmoid). Bukan probabilitas klinis terkalibrasi. HGB terkait erat dengan label, sehingga akurasi tinggi tidak menyatakan validitas diagnosis klinis independen. Prototipe untuk penelitian, bukan pengganti diagnosis dokter.
