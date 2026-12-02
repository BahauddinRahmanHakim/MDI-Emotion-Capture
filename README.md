# Webapp RAF-DB untuk Vercel Hobby

Versi ini mempertahankan unggah foto, webcam live, Capture & Prediksi, tujuh skor ekspresi, Grad-CAM, dan unduhan PNG. Backend FastAPI memakai **LiteRT**. Konversi dilakukan sekali dari bobot Custom CNN yang sama.

## 1. Konversi model hasil ekspor

1. Buka `Ekspor_RAFDB_LiteRT_Colab.ipynb` di Google Colab.
2. Jalankan sel secara berurutan. Jika bobot belum ada di runtime, unggah [rafdb_emotion_cnn.keras](https://chatgpt.com/library?file_id=libfile_d5b4c947f45481918cef0b49a63bea3b&account_id=personal).
3. Notebook memeriksa bahwa logits, kelas prediksi, dan Grad-CAM hasil konversi sesuai dengan model Keras pada input uji. Setelah pemeriksaan berhasil, unduh `rafdb_emotion_cnn.tflite`.
4. Simpan file tersebut di `models/rafdb_emotion_cnn.tflite`. Metadata sudah tersedia di folder tersebut.

Notebook menggunakan TensorFlow saat konversi di Colab. Vercel memasang runtime dari `requirements.txt` yang disertakan.

## 2. Ganti kode di repo GitHub

Salin **isi folder `RAFDB_WebApp_Vercel`** hasil ekstrak ke folder project di repo GitHub. Jika mengganti versi sebelumnya, pastikan `requirements.txt`, `app/main.py`, `app/model.py`, `static/`, dan berkas konfigurasi di root repo menggunakan versi ini. Tambahkan model `.tflite` dan metadata ke commit yang sama.

```text
app/main.py
app/model.py
static/index.html
static/app.js
static/styles.css
models/rafdb_emotion_cnn.tflite
models/rafdb_metadata.json
requirements.txt
.python-version
.vercelignore
vercel.json
```

ZIP dan file `.keras` dipakai sebagai sumber penyiapan dan dapat disimpan di luar repo. Jika repo lama punya `pyproject.toml`, `uv.lock`, atau konfigurasi instalasi terpisah dari paket ini, periksa bahwa TensorFlow tidak ikut dipasang oleh konfigurasi tersebut.

## 3. Deploy di Vercel

1. Pada project Vercel yang tersambung ke GitHub, pastikan **Root Directory** menunjuk ke folder yang berisi `requirements.txt` dan `app/`.
2. Push commit, lalu buka deployment yang memakai commit baru. File `.python-version` memilih Python 3.12.
3. Cek log build untuk memastikan dependency `ai-edge-litert` terpasang.
4. Buka `/api/status` pada URL deploy. Respons harus memuat `"ready": true`.
5. Uji unggahan foto dan **Capture & Prediksi**, lalu cek unduhan PNG.

Unggahan dibatasi hingga 4 MB. Foto anotasi diperkecil hingga maksimal 800 piksel pada sisi terpanjang untuk menjaga ukuran respons. Prediksi live dapat diaktifkan lewat checkbox, sementara unduhan hasil dan Grad-CAM tersedia dari analisis foto atau capture.

[Panduan FastAPI di Vercel](https://vercel.com/docs/frameworks/backend/fastapi) · [Batas Vercel Functions](https://vercel.com/docs/functions/limitations) · [Konversi model TensorFlow ke LiteRT](https://developers.google.com/edge/litert/conversion/tensorflow/convert_tf)
